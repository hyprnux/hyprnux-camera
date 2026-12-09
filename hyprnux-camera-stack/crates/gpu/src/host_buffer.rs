//! Storage buffers the device owns. Three are host-visible and persistently
//! mapped:
//! - [`HostReadBuffer`]: per-line (or per-word) results the GPU writes and the
//!   CPU reads back. It never holds frame bytes. Its memory type is
//!   HOST_COHERENT where one exists (HOST_CACHED too when available, for fast
//!   reads).
//! - [`FrameCopyBuffer`]: the L1 lane of the fallback ladder (design §2). The
//!   CPU copies a whole frame into it, and the GPU reads it there. It is the
//!   one place in the stack where frame bytes are copied, and every copy is
//!   counted in the device's memory ledger, beside the frame-sized allocation
//!   the buffer itself is.
//! - [`PassBuffer`] in its host-visible kinds: the parameter blocks the CPU
//!   writes and the statistics it reads back of a [`crate::KernelPass`]
//!   ([`BufferMemory`]). The fourth kind, device-local and never mapped, is
//!   the passes' scratch between dispatches.
//!
//! On a memory type that is not HOST_COHERENT, the CPU invalidates the mapped
//! range before reading and flushes it after writing, as Vulkan requires.
//! Mapping happens in this module only, so the ledger's tests can hold every
//! mapped allocation to these two uses.

use std::ptr::NonNull;

use ash::vk;
use hyprnux_camera_stack_uapi::{store_fence, store_non_temporal};
use serde::Serialize;

use crate::error::{failed, Stage};
use crate::ledger::AllocationKind;
use crate::{ComputeDevice, GpuError};

/// Memory property sets tried in order for a readback buffer.
const READBACK_PREFERENCES: [vk::MemoryPropertyFlags; 3] = [
    vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
            | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw()
            | vk::MemoryPropertyFlags::HOST_CACHED.as_raw(),
    ),
    vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
            | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
    ),
    vk::MemoryPropertyFlags::HOST_VISIBLE,
];

/// Memory property sets tried in order for a buffer the CPU writes and the
/// GPU reads: coherent (often write-combined) first.
const UPLOAD_PREFERENCES: [vk::MemoryPropertyFlags; 2] = [
    vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
            | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
    ),
    vk::MemoryPropertyFlags::HOST_VISIBLE,
];

/// Memory property sets tried in order for a buffer only the GPU touches.
const DEVICE_PREFERENCES: [vk::MemoryPropertyFlags; 2] = [
    vk::MemoryPropertyFlags::DEVICE_LOCAL,
    vk::MemoryPropertyFlags::empty(),
];

/// The usage of the buffers here, except a kernel pass's clearable ones
/// ([`crate::KernelPass`] adds what `vkCmdFillBuffer` needs): no transfer
/// usage, so no copy command can use one.
const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::STORAGE_BUFFER;

/// A storage buffer bound to host-visible memory of its own, mapped from
/// creation to drop.
struct MappedBuffer<'d> {
    device: &'d ComputeDevice<'d>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bytes: NonNull<u8>,
    size: u64,
    coherent: bool,
    memory_type_index: u32,
}

impl<'d> MappedBuffer<'d> {
    /// A buffer of `size` bytes in the first memory type that has one of
    /// `preferences`, tried in order; `what` names it in errors.
    fn new(
        device: &'d ComputeDevice<'d>,
        size: u64,
        preferences: &[vk::MemoryPropertyFlags],
        what: &'static str,
    ) -> Result<Self, GpuError> {
        Self::with_usage(device, size, USAGE, preferences, what)
    }

    /// As [`Self::new`], with `usage` instead of storage alone.
    fn with_usage(
        device: &'d ComputeDevice<'d>,
        size: u64,
        usage: vk::BufferUsageFlags,
        preferences: &[vk::MemoryPropertyFlags],
        what: &'static str,
    ) -> Result<Self, GpuError> {
        let create_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the device is alive and `create_info` lives across the call.
        let buffer = unsafe { device.raw().create_buffer(&create_info, None) }
            .map_err(failed(Stage::Allocation, "vkCreateBuffer"))?;
        // From here on, a failure drops `this`, which destroys the buffer and
        // frees whatever memory was allocated.
        let mut this = Self {
            device,
            buffer,
            memory: vk::DeviceMemory::null(),
            bytes: NonNull::dangling(),
            size,
            coherent: false,
            memory_type_index: 0,
        };
        // SAFETY: the buffer belongs to this device.
        let requirements = unsafe { device.raw().get_buffer_memory_requirements(buffer) };
        let memory_type_index = device
            .memory_type(requirements.memory_type_bits, preferences)
            .ok_or(GpuError::NoHostMemory(what))?;
        let allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index);
        // SAFETY: the device is alive and `allocate_info`, with no chain,
        // lives across the call.
        this.memory = unsafe { device.allocate(&allocate_info, AllocationKind::Owned) }
            .map_err(failed(Stage::Allocation, "vkAllocateMemory"))?;
        this.memory_type_index = memory_type_index;
        this.coherent = device
            .memory_type_flags(memory_type_index)
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        // SAFETY: buffer and memory belong to this device; the type was picked
        // from the buffer's allowed types and offset 0 meets any alignment.
        unsafe { device.raw().bind_buffer_memory(buffer, this.memory, 0) }
            .map_err(failed(Stage::Allocation, "vkBindBufferMemory"))?;
        // SAFETY: the memory is host-visible and not mapped yet; the whole
        // range is mapped once and stays mapped until it is freed.
        let pointer = unsafe {
            device
                .raw()
                .map_memory(this.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map_err(failed(Stage::Allocation, "vkMapMemory"))?;
        this.bytes = NonNull::new(pointer.cast::<u8>()).ok_or(GpuError::NoHostMemory(what))?;
        Ok(this)
    }

    /// Makes the CPU's writes to the mapping available to the device; nothing
    /// to do on a coherent type.
    fn flush(&self) -> Result<(), GpuError> {
        if !self.coherent {
            let range = self.whole_range();
            // SAFETY: the range covers the mapped memory of this device.
            unsafe { self.device.raw().flush_mapped_memory_ranges(&[range]) }
                .map_err(failed(Stage::Dispatch, "vkFlushMappedMemoryRanges"))?;
        }
        Ok(())
    }

    /// Makes the device's writes visible to the CPU's reads of the mapping;
    /// nothing to do on a coherent type.
    fn invalidate(&self) -> Result<(), GpuError> {
        if !self.coherent {
            let range = self.whole_range();
            // SAFETY: the range covers the mapped memory of this device.
            unsafe { self.device.raw().invalidate_mapped_memory_ranges(&[range]) }
                .map_err(failed(Stage::Dispatch, "vkInvalidateMappedMemoryRanges"))?;
        }
        Ok(())
    }

    fn whole_range(&self) -> vk::MappedMemoryRange<'static> {
        vk::MappedMemoryRange::default()
            .memory(self.memory)
            .offset(0)
            .size(vk::WHOLE_SIZE)
    }
}

impl Drop for MappedBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: the owner of this buffer drops it only once no submission
        // using it is pending (a pass waits for the queue to be idle before
        // its own buffers drop, and borrows the buffers it reads). Freeing the
        // memory unmaps it; a null buffer (a construction that failed
        // half-way) is ignored by Vulkan, and `free` skips a null memory.
        unsafe {
            self.device.raw().destroy_buffer(self.buffer, None);
            self.device.free(self.memory, AllocationKind::Owned);
        }
    }
}

/// Where a [`crate::KernelPass`]'s own buffer lives, and which side of the
/// pass touches it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BufferMemory {
    /// Device-local, never mapped: written and read by the GPU only.
    Device,
    /// Host-visible, coherent where possible: the CPU writes it (parameters,
    /// tables), the GPU reads it.
    HostWrite,
    /// Host-visible, coherent and cached where possible: the GPU writes it
    /// (statistics, results), the CPU reads it back and may write it too
    /// (a header before the frame).
    HostRead,
}

/// A device-local buffer with memory of its own, never mapped.
struct DeviceBuffer<'d> {
    device: &'d ComputeDevice<'d>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

impl<'d> DeviceBuffer<'d> {
    fn new(
        device: &'d ComputeDevice<'d>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, GpuError> {
        let create_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: the device is alive and `create_info` lives across the call.
        let buffer = unsafe { device.raw().create_buffer(&create_info, None) }
            .map_err(failed(Stage::Allocation, "vkCreateBuffer"))?;
        // A failure from here on drops `this`, which destroys the buffer.
        let mut this = Self {
            device,
            buffer,
            memory: vk::DeviceMemory::null(),
        };
        // SAFETY: the buffer belongs to this device.
        let requirements = unsafe { device.raw().get_buffer_memory_requirements(buffer) };
        let memory_type_index = device
            .memory_type(requirements.memory_type_bits, &DEVICE_PREFERENCES)
            .ok_or(GpuError::NoHostMemory("device buffer"))?;
        let allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index);
        // SAFETY: the device is alive and `allocate_info`, with no chain,
        // lives across the call.
        this.memory = unsafe { device.allocate(&allocate_info, AllocationKind::Owned) }
            .map_err(failed(Stage::Allocation, "vkAllocateMemory"))?;
        // SAFETY: buffer and memory belong to this device; the type was picked
        // from the buffer's allowed types and offset 0 meets any alignment.
        unsafe { device.raw().bind_buffer_memory(buffer, this.memory, 0) }
            .map_err(failed(Stage::Allocation, "vkBindBufferMemory"))?;
        Ok(this)
    }
}

impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: as for `MappedBuffer`: the pass that owns the buffer drops it
        // only once no submission using it is pending.
        unsafe {
            self.device.raw().destroy_buffer(self.buffer, None);
            self.device.free(self.memory, AllocationKind::Owned);
        }
    }
}

enum PassStorage<'d> {
    Device(DeviceBuffer<'d>),
    Mapped(MappedBuffer<'d>),
}

/// A storage buffer of `u32` words owned by a kernel pass, of one
/// [`BufferMemory`] kind. Host access is refused on a device-local buffer;
/// the pass refuses it on a buffer its in-flight submission uses.
pub(crate) struct PassBuffer<'d> {
    storage: PassStorage<'d>,
    words: usize,
    memory: BufferMemory,
}

impl<'d> PassBuffer<'d> {
    /// A buffer of `words` words of `memory`, with `usage` (storage, plus a
    /// clear's transfer destination when the pass asks for it).
    pub fn new(
        device: &'d ComputeDevice<'d>,
        words: usize,
        memory: BufferMemory,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, GpuError> {
        let size = u64::try_from(words)
            .ok()
            .and_then(|words| words.checked_mul(4))
            .filter(|&size| size > 0)
            .ok_or(GpuError::PassRefused(
                "a buffer of no words or of more than 2^62",
            ))?;
        let storage = match memory {
            BufferMemory::Device => PassStorage::Device(DeviceBuffer::new(device, size, usage)?),
            BufferMemory::HostWrite => PassStorage::Mapped(MappedBuffer::with_usage(
                device,
                size,
                usage,
                &UPLOAD_PREFERENCES,
                "parameter buffer",
            )?),
            BufferMemory::HostRead => PassStorage::Mapped(MappedBuffer::with_usage(
                device,
                size,
                usage,
                &READBACK_PREFERENCES,
                "readback buffer",
            )?),
        };
        Ok(Self {
            storage,
            words,
            memory,
        })
    }

    pub fn buffer(&self) -> vk::Buffer {
        match &self.storage {
            PassStorage::Device(device) => device.buffer,
            PassStorage::Mapped(mapped) => mapped.buffer,
        }
    }

    pub fn words(&self) -> usize {
        self.words
    }

    pub fn memory(&self) -> BufferMemory {
        self.memory
    }

    /// The mapping and the word range `first..first + len`, checked.
    fn mapped_range(
        &self,
        first: usize,
        len: usize,
    ) -> Result<(&MappedBuffer<'d>, std::ops::Range<usize>), GpuError> {
        let PassStorage::Mapped(mapped) = &self.storage else {
            return Err(GpuError::PassRefused(
                "host access to a device-local buffer",
            ));
        };
        let end = first
            .checked_add(len)
            .filter(|&end| end <= self.words)
            .ok_or(GpuError::PassRefused(
                "a host access beyond the buffer's words",
            ))?;
        Ok((mapped, first..end))
    }

    /// Writes `words` from word `first` on. Called only while no
    /// submission that uses the buffer is pending (the pass checks it).
    pub fn write(&self, first: usize, words: &[u32]) -> Result<(), GpuError> {
        let (mapped, range) = self.mapped_range(first, words.len())?;
        // SAFETY: the mapping holds at least `self.words` words (the
        // allocation is at least the buffer size), aligned (maps are aligned
        // to minMemoryMapAlignment, at least 64 bytes); the range was checked
        // against it; no other view of the mapping exists during this call
        // (the type is neither Send nor Sync, and no method returns one), and
        // no GPU access is pending (the caller's contract).
        let all = unsafe {
            std::slice::from_raw_parts_mut(mapped.bytes.cast::<u32>().as_ptr(), self.words)
        };
        all[range].copy_from_slice(words);
        mapped.flush()
    }

    /// Reads the words from `first` on into `out`, after the submission that
    /// wrote them completed and made them visible to the host.
    pub fn read(&self, first: usize, out: &mut [u32]) -> Result<(), GpuError> {
        let (mapped, range) = self.mapped_range(first, out.len())?;
        mapped.invalidate()?;
        // SAFETY: as in `write`; the GPU is done with the buffer, so the words
        // are not changing, and the slice does not outlive this call.
        let all =
            unsafe { std::slice::from_raw_parts(mapped.bytes.cast::<u32>().as_ptr(), self.words) };
        out.copy_from_slice(&all[range]);
        Ok(())
    }
}

/// A mapped storage buffer of `u32` words the GPU writes and the CPU reads.
pub(crate) struct HostReadBuffer<'d> {
    mapped: MappedBuffer<'d>,
    len: usize,
}

impl<'d> HostReadBuffer<'d> {
    /// A buffer of `len` words, mapped for its whole life.
    pub fn new(device: &'d ComputeDevice<'d>, len: usize) -> Result<Self, GpuError> {
        let size = u64::try_from(len * 4).map_err(|_| GpuError::NoHostMemory("result buffer"))?;
        Ok(Self {
            mapped: MappedBuffer::new(device, size, &READBACK_PREFERENCES, "result buffer")?,
            len,
        })
    }

    pub fn buffer(&self) -> vk::Buffer {
        self.mapped.buffer
    }

    pub fn memory_type_index(&self) -> u32 {
        self.mapped.memory_type_index
    }

    pub fn coherent(&self) -> bool {
        self.mapped.coherent
    }

    /// Sets every word to `word`. Called only while no submission that
    /// writes the buffer is pending.
    pub fn fill(&mut self, word: u32) -> Result<(), GpuError> {
        // SAFETY: the mapping holds at least `len` words (the allocation is at
        // least the buffer size), suitably aligned (maps are aligned to
        // minMemoryMapAlignment, at least 64 bytes); `&mut self` excludes any
        // other view of it, and no GPU write is pending (the caller's
        // contract).
        let words = unsafe {
            std::slice::from_raw_parts_mut(self.mapped.bytes.cast::<u32>().as_ptr(), self.len)
        };
        words.fill(word);
        self.mapped.flush()
    }

    /// Copies the words into `out`. Called only after the submission that
    /// wrote them has completed and made them visible to the host.
    pub fn read_into(&self, out: &mut Vec<u32>) -> Result<(), GpuError> {
        self.mapped.invalidate()?;
        // SAFETY: as in `fill`; the GPU is done with the buffer (the caller's
        // contract), so the words are not changing, and the slice does not
        // outlive this call.
        let words = unsafe {
            std::slice::from_raw_parts(self.mapped.bytes.cast::<u32>().as_ptr(), self.len)
        };
        out.clear();
        out.extend_from_slice(words);
        Ok(())
    }
}

/// The memory an L1 frame buffer lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CopyMemory {
    /// A HOST_VISIBLE | HOST_COHERENT type: no flush after the copy. On i915
    /// the driver maps it write-combined [deduced from the driver's memory
    /// type list, not traced], so the CPU's stores bypass its caches.
    Coherent,
    /// A HOST_VISIBLE | HOST_CACHED type: the copy lands in the CPU caches,
    /// and when the type is not also HOST_COHERENT the range is flushed with
    /// vkFlushMappedMemoryRanges after the copy.
    Cached,
}

impl CopyMemory {
    fn preference(self) -> vk::MemoryPropertyFlags {
        match self {
            Self::Coherent => {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
            }
            Self::Cached => {
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED
            }
        }
    }
}

/// How the CPU copies a frame into an L1 buffer. Both end with SFENCE, so a
/// copy is timed until its stores are globally visible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CopyMethod {
    /// `copy_from_slice`: the C library's memcpy.
    Plain,
    /// 16-byte non-temporal stores (MOVNTDQ) for the aligned middle, ordinary
    /// stores written back for the unaligned head and tail.
    NonTemporal,
}

/// How an L1 buffer was made, for reports.
#[derive(Debug, Clone, Serialize)]
pub struct CopyBufferFacts {
    pub size_bytes: u64,
    pub usage: Vec<String>,
    /// The raw usage flags, which [`Self::storage_only`] tests.
    #[serde(skip)]
    pub usage_flags: vk::BufferUsageFlags,
    /// The VkBuffer handle, as a number: the pass reports the handle bound to
    /// its input binding, so a report shows that the kernel reads this buffer.
    pub buffer_handle: u64,
    pub memory_choice: CopyMemory,
    pub memory_type_index: u32,
    pub memory_type_flags: Vec<String>,
    /// The memory type is HOST_COHERENT; otherwise each copy is flushed.
    pub coherent: bool,
}

impl CopyBufferFacts {
    /// The buffer has STORAGE_BUFFER usage and nothing else.
    pub fn storage_only(&self) -> bool {
        self.usage_flags == USAGE
    }
}

/// The L1 lane's input slot: a frame-sized storage buffer the device owns and
/// the CPU copies each frame into.
///
/// It is neither `Send` nor `Sync` (it holds the mapping's address), so one
/// thread copies into it, one copy at a time.
pub struct FrameCopyBuffer<'d> {
    mapped: MappedBuffer<'d>,
    facts: CopyBufferFacts,
}

impl<'d> FrameCopyBuffer<'d> {
    /// A buffer of exactly `size` bytes (one frame) in `memory`; a device
    /// with no such memory type is refused.
    pub fn new(
        device: &'d ComputeDevice<'d>,
        size: u64,
        memory: CopyMemory,
    ) -> Result<Self, GpuError> {
        let mapped = MappedBuffer::new(device, size, &[memory.preference()], "frame copy")?;
        let facts = CopyBufferFacts {
            size_bytes: size,
            usage: crate::flag_names(USAGE),
            usage_flags: USAGE,
            buffer_handle: vk::Handle::as_raw(mapped.buffer),
            memory_choice: memory,
            memory_type_index: mapped.memory_type_index,
            memory_type_flags: crate::flag_names(
                device.memory_type_flags(mapped.memory_type_index),
            ),
            coherent: mapped.coherent,
        };
        Ok(Self { mapped, facts })
    }

    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.mapped.buffer
    }

    /// The size of the buffer: one frame.
    pub fn size(&self) -> u64 {
        self.mapped.size
    }

    pub fn facts(&self) -> &CopyBufferFacts {
        &self.facts
    }

    /// Copies `frame`, which must be exactly the buffer's size, into the
    /// buffer with `method`, fences, flushes on a type that is not coherent,
    /// and counts one frame copy in the device's ledger.
    ///
    /// Called only while no submission that reads this buffer is pending
    /// (the pass's one frame in flight was completed): the GPU would
    /// otherwise read a frame half overwritten.
    pub fn copy_frame(&self, frame: &[u8], method: CopyMethod) -> Result<(), GpuError> {
        let bytes = frame.len() as u64;
        if bytes != self.mapped.size {
            return Err(GpuError::CopySize {
                frame_bytes: bytes,
                buffer_bytes: self.mapped.size,
            });
        }
        // SAFETY: the mapping holds at least `size` bytes (the allocation is
        // at least the buffer size) and lives as long as `self`. No other
        // reference to these bytes exists: the type hands out none, it is not
        // `Sync`, and the slice does not outlive this call. The GPU is not
        // reading them (the caller's contract).
        let target =
            unsafe { std::slice::from_raw_parts_mut(self.mapped.bytes.as_ptr(), frame.len()) };
        match method {
            CopyMethod::Plain => target.copy_from_slice(frame),
            CopyMethod::NonTemporal => {
                // Refused only for unequal lengths, which were checked above.
                if !store_non_temporal(target, frame) {
                    return Err(GpuError::CopySize {
                        frame_bytes: bytes,
                        buffer_bytes: self.mapped.size,
                    });
                }
            }
        }
        store_fence();
        self.mapped.flush()?;
        self.mapped.device.count_frame_copy(bytes);
        Ok(())
    }
}
