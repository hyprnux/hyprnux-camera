//! How the GPU reaches the frames (service specification 2.4, F18): the
//! capture lane of the raw buffers and the output lane of the relay's
//! buffers.
//!
//! - **Capture lanes**, tried in order at each start: L0a imports the
//!   capture buffers the kernel exported (EXPBUF, read-only dma-bufs) once
//!   per start, so the GPU reads the frames with no copy; L1 maps them and
//!   copies each frame on the CPU into a staging memfd the GPU imported
//!   once (a counted copy). L0b (the GPU's own dma-bufs queued by fd) needs
//!   a GPU export the gpu crate does not have, and L0c (a read-only host
//!   mapping imported) is refused by i915 (S1 measured it), so neither is
//!   tried yet.
//! - **Output lanes**: O0a imports the relay's udmabuf, O0b a read-write
//!   device mapping of its memfd; the ISP's last pass writes there, so no
//!   output frame is copied (S1: both exact).

use std::collections::VecDeque;

use hyprnux_camera_stack_gpu::{ComputeDevice, GpuError, ImportMemoryType, ImportedBuffer};
use hyprnux_camera_stack_proto::{AddBuffers, Layout, MemoryKind, RefuseReason, SlotId, SlotSet};
use hyprnux_camera_stack_uapi::{store_fence, DeviceMapping, DmaBuf, MappedMemfd, SealedMemfd};

use crate::stream::{refuse, same_pages, Refusal};

/// The capture lane a stream runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureLane {
    /// The exported capture buffers imported as dma-bufs.
    L0a,
    /// The capture buffers mapped and copied into a staging buffer.
    L1,
}

impl CaptureLane {
    pub fn name(self) -> &'static str {
        match self {
            Self::L0a => "L0a (exported dma-bufs imported, no copy)",
            Self::L1 => "L1 (mapped, one CPU copy per frame)",
        }
    }
}

/// Which capture lanes a start may use (`--capture-lane`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LanePolicy {
    /// L0a, then L1 when L0a is refused.
    #[default]
    Ladder,
    /// L1 only.
    L1,
}

impl LanePolicy {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "ladder" => Some(Self::Ladder),
            "l1" => Some(Self::L1),
            _ => None,
        }
    }
}

/// One of the relay's buffers: its memfd mapped once, its udmabuf.
pub struct OutputSlot {
    pub id: SlotId,
    pub mapping: MappedMemfd,
    pub udmabuf: Option<DmaBuf>,
    /// The relay holds it (between FrameReady and ReleaseBuffer).
    pub held: bool,
}

/// The relay's buffers of one stream, checked whole (as the virtual
/// pipeline checks them) and mapped once.
pub struct OutputRing {
    pub slots: Vec<OutputSlot>,
    /// Free slots (indices into `slots`), the longest free first.
    free: VecDeque<usize>,
}

impl OutputRing {
    /// Validates the relay's buffers whole, or refuses them whole: the
    /// memory kind and slots of OpenStream, each memfd sealed and big
    /// enough, each udmabuf one of exactly that memfd.
    pub fn load(
        add: AddBuffers,
        layout: &Layout,
        memory: MemoryKind,
        slots: SlotSet,
    ) -> Result<Self, Refusal> {
        let invalid = |why: String| refuse(RefuseReason::InvalidBuffers, why);
        if add.memory() != memory || add.slots() != slots {
            return Err(invalid(format!(
                "{:?} slots {:#04x}, opened {:?} slots {:#04x}",
                add.memory(),
                add.slots().bits(),
                memory,
                slots.bits()
            )));
        }
        let size = u64::from(layout.buffer_size());
        let largest = u64::from(Layout::MAX_SLOT_BYTES);
        let mut ring = Vec::with_capacity(slots.count());
        for buffer in add.into_buffers() {
            let number = buffer.slot.index();
            let memfd = SealedMemfd::adopt(buffer.memfd, size..=largest)
                .map_err(|error| invalid(format!("slot {number} memfd: {error}")))?;
            let udmabuf = buffer
                .udmabuf
                .map(DmaBuf::adopt_udmabuf)
                .transpose()
                .map_err(|error| invalid(format!("slot {number} udmabuf: {error}")))?;
            let mapping = memfd
                .into_mapped()
                .map_err(|error| invalid(format!("slot {number} map: {error}")))?;
            if let Some(udmabuf) = &udmabuf {
                same_pages(&mapping, udmabuf, number)
                    .map_err(|why| invalid(format!("slot {number} udmabuf: {why}")))?;
                // The stamps went through the CPU caches: written back, so
                // no dirty line lands over the GPU's bytes later.
                let _ = mapping.write_back(0..64);
                store_fence();
            }
            ring.push(OutputSlot {
                id: buffer.slot,
                mapping,
                udmabuf,
                held: false,
            });
        }
        let free = (0..ring.len()).collect();
        Ok(Self { slots: ring, free })
    }

    /// Takes the longest-free slot off the free list.
    pub fn take(&mut self) -> Option<usize> {
        let index = self.free.pop_front()?;
        if let Some(slot) = self.slots.get_mut(index) {
            slot.held = true;
        }
        Some(index)
    }

    /// The slot goes back first (a FrameReady that could not go).
    pub fn untake(&mut self, index: usize) {
        if let Some(slot) = self.slots.get_mut(index) {
            slot.held = false;
            self.free.push_front(index);
        }
    }

    /// ReleaseBuffer: a slot the relay does not hold is ignored (the
    /// notification crossed a reload).
    pub fn release(&mut self, id: SlotId) {
        if let Some(index) = self.slots.iter().position(|s| s.id == id && s.held) {
            self.slots[index].held = false;
            self.free.push_back(index);
        }
    }

    /// Every slot back with the daemon (after a stop, the relay's holds
    /// end with the stream).
    pub fn reset(&mut self) {
        for slot in &mut self.slots {
            slot.held = false;
        }
        self.free = (0..self.slots.len()).collect();
    }
}

/// The output lane of a ring: O0a when every slot has a udmabuf.
pub fn output_lane(ring: &OutputRing) -> &'static str {
    if ring.slots.iter().all(|s| s.udmabuf.is_some()) {
        "O0a (the relay's udmabufs imported)"
    } else {
        "O0b (the relay's memfds mapped for the device)"
    }
}

/// The device mappings the O0b lane imports (none on O0a): made before the
/// imports, which borrow them.
pub fn output_mappings(ring: &OutputRing) -> Result<Vec<Option<DeviceMapping>>, String> {
    ring.slots
        .iter()
        .map(|slot| match slot.udmabuf {
            Some(_) => Ok(None),
            None => slot
                .mapping
                .memfd()
                .map_for_device()
                .map(Some)
                .map_err(|error| format!("slot {} device mapping: {error}", slot.id.index())),
        })
        .collect()
}

/// Imports every output slot once: its udmabuf (O0a) or its device
/// mapping (O0b).
pub fn import_outputs<'d>(
    device: &'d ComputeDevice<'d>,
    ring: &OutputRing,
    mappings: &'d [Option<DeviceMapping>],
) -> Result<Vec<ImportedBuffer<'d>>, String> {
    ring.slots
        .iter()
        .zip(mappings)
        .map(|(slot, mapping)| {
            let imported: Result<ImportedBuffer<'d>, GpuError> = match (&slot.udmabuf, mapping) {
                (Some(udmabuf), _) => device.import_dma_buf(udmabuf, ImportMemoryType::Lowest),
                (None, Some(mapping)) => {
                    device.import_host_mapping(mapping, ImportMemoryType::Lowest)
                }
                (None, None) => return Err(format!("slot {} has no lane", slot.id.index())),
            };
            imported.map_err(|error| format!("output slot {} import: {error}", slot.id.index()))
        })
        .collect()
}

/// The L1 lane's staging buffer: a sealed memfd the CPU fills (its
/// mapping) and the GPU reads (its device mapping, imported once). The two
/// halves are separate so the import can borrow one while the other is
/// written.
pub fn staging(bytes: u64) -> Result<(MappedMemfd, DeviceMapping), String> {
    let page = 4096;
    let size = bytes.div_ceil(page) * page;
    let memfd = SealedMemfd::create(c"hyprnux-camera-l1-staging", size)
        .map_err(|error| format!("L1 staging memfd: {error}"))?;
    let device = memfd
        .map_for_device()
        .map_err(|error| format!("L1 staging device mapping: {error}"))?;
    let cpu = memfd
        .into_mapped()
        .map_err(|error| format!("L1 staging mapping: {error}"))?;
    Ok((cpu, device))
}

/// Copies the first `len` bytes read by `load` (64-bit words at byte
/// offsets) into the staging buffer, then writes them back from the CPU
/// caches for the GPU. Returns the bytes copied.
pub fn fill_staging(
    cpu: &mut MappedMemfd,
    len: usize,
    load: impl Fn(usize) -> Option<u64>,
) -> usize {
    let bytes = cpu.as_mut_slice();
    let len = len.min(bytes.len());
    let mut copied = 0;
    let (chunks, _) = bytes[..len].as_chunks_mut::<8>();
    for (offset, chunk) in (0..len).step_by(8).zip(chunks) {
        let Some(word) = load(offset) else { break };
        *chunk = word.to_le_bytes();
        copied += 8;
    }
    let _ = cpu.write_back(0..copied);
    store_fence();
    copied
}
