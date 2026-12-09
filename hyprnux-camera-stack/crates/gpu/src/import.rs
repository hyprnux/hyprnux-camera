//! Import of a dma-buf, or of the pages behind a host mapping, as a storage
//! buffer, in place: the GPU reads the pages themselves, with no staging
//! buffer and no copy. These are the two input lanes ([`ImportKind`]): the
//! dma-buf lane (L0a, and O0a on the output side) and the host-pointer lane
//! (L0c, and O0b), which S3 runs through the same bench as S1.
//!
//! The buffer is created with VkExternalMemoryBufferCreateInfo for the handle
//! type and STORAGE_BUFFER usage only. Its memory is imported from a duplicate
//! of the fd (a successful import owns the fd it is given), with the dma-buf's
//! size as the allocation size, a memory type allowed both by the handle and
//! by the buffer, and a dedicated allocation when the driver requires or
//! prefers one. Any refusal is an error: there is no fallback to a copy here.
//!
//! The memory type is a choice ([`ImportMemoryType`]): by default the lowest
//! index allowed, which on i915 is a HOST_COHERENT type without HOST_CACHED,
//! for both lanes. The import never maps the memory, so the type's host flags
//! change only what the driver does with the pages' caching on the GPU side;
//! the S1 X2 experiment measures that.

use std::ffi::c_void;
use std::os::fd::{AsFd, AsRawFd, IntoRawFd};

use ash::vk;
use hyprnux_camera_stack_uapi::video::BufferMapping;
use hyprnux_camera_stack_uapi::{DeviceMapping, DmaBuf};
use serde::Serialize;

use crate::error::{failed, import_refused, Stage};
use crate::ledger::AllocationKind;
use crate::{ComputeDevice, GpuError, ImportKind};

/// Which memory type an import uses, among those both the handle and the
/// buffer allow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ImportMemoryType {
    /// The lowest index allowed.
    Lowest,
    /// This index, refused unless it is allowed.
    Index(u32),
}

/// A host mapping the host-pointer lane imports: the pages of a whole
/// mapping, which outlives the import (the import borrows it).
///
/// Sealed: only the stack's two mapping types implement it, so the address
/// and length always describe a live mapping the type owns.
/// - [`DeviceMapping`]: a sealed memfd mapped read-write, whose bytes Rust
///   code never touches (lanes L0c of the paced fake, and O0b).
/// - [`BufferMapping`]: a capture buffer (V4L2 MMAP, or a dma-buf) mapped
///   read-only, the capture crate's L0c fallback. The GPU only reads it: a
///   kernel that writes an import made from it is a bug, and the driver may
///   refuse the import of read-only pages outright (an error, never a copy).
pub trait HostMapping: sealed::Sealed {
    /// The start of the mapping.
    fn host_ptr(&self) -> *mut c_void;
    /// The mapped length in bytes.
    fn host_len(&self) -> usize;
    /// Whether the process mapped it without write access.
    fn read_only(&self) -> bool;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for hyprnux_camera_stack_uapi::DeviceMapping {}
    impl Sealed for hyprnux_camera_stack_uapi::video::BufferMapping {}
}

impl HostMapping for DeviceMapping {
    fn host_ptr(&self) -> *mut c_void {
        self.as_ptr()
    }

    fn host_len(&self) -> usize {
        self.len()
    }

    fn read_only(&self) -> bool {
        false
    }
}

impl HostMapping for BufferMapping {
    fn host_ptr(&self) -> *mut c_void {
        // Vulkan takes a `void *` for the import; the pages stay read-only
        // (PROT_READ) and only a GPU read goes through it.
        self.as_ptr().cast_mut()
    }

    fn host_len(&self) -> usize {
        self.len()
    }

    fn read_only(&self) -> bool {
        true
    }
}

/// A dma-buf (or host mapping) bound to a storage buffer.
pub struct ImportedBuffer<'d> {
    device: &'d ComputeDevice<'d>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    kind: AllocationKind,
    facts: ImportFacts,
    /// Imported from a read-only host mapping ([`HostMapping::read_only`]).
    read_only: bool,
}

/// How an import was made, for reports.
#[derive(Debug, Clone, Serialize)]
pub struct ImportFacts {
    /// The lane: what was imported.
    pub kind: ImportKind,
    /// `DMA_BUF_EXT` or `HOST_ALLOCATION_EXT`.
    pub handle_type: String,
    pub size_bytes: u64,
    pub usage: Vec<String>,
    /// The raw usage flags, which [`Self::storage_only`] tests.
    #[serde(skip)]
    pub usage_flags: vk::BufferUsageFlags,
    /// The VkBuffer handle, as a number: the pass reports the handle bound to
    /// its input binding, so a report shows that the kernel reads this import.
    pub buffer_handle: u64,
    /// From `vkGetMemoryFdPropertiesKHR` (or the host-pointer query).
    pub handle_memory_type_bits: u32,
    /// From the buffer's memory requirements.
    pub buffer_memory_type_bits: u32,
    pub memory_type_choice: ImportMemoryType,
    pub memory_type_index: u32,
    pub memory_type_flags: Vec<String>,
    pub dedicated_required: bool,
    pub dedicated_preferred: bool,
    pub dedicated_used: bool,
}

impl ImportFacts {
    /// The buffer has STORAGE_BUFFER usage and nothing else: no transfer
    /// usage, so no copy command can use it.
    pub fn storage_only(&self) -> bool {
        self.usage_flags == USAGE
    }
}

const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::STORAGE_BUFFER;

impl ImportedBuffer<'_> {
    pub(crate) fn buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// The size of the buffer, which is the dma-buf's size.
    pub fn size(&self) -> u64 {
        self.facts.size_bytes
    }

    pub fn facts(&self) -> &ImportFacts {
        &self.facts
    }

    /// Imported from a read-only host mapping: the GPU may read it, never
    /// write it, so it is an input only (an ISP output refuses it).
    pub fn read_only(&self) -> bool {
        self.read_only
    }
}

/// What an import needs to know about its handle.
struct Handle<'a> {
    handle_type: vk::ExternalMemoryHandleTypeFlags,
    size: u64,
    memory_type_bits: u32,
    /// Chains the handle's import structure and allocates.
    source: Source<'a>,
}

enum Source<'a> {
    DmaBuf(&'a DmaBuf),
    /// The mapping's start and whether it is read-only (its length is the
    /// handle's size).
    Host(*mut c_void, bool),
}

impl Source<'_> {
    fn kind(&self) -> ImportKind {
        match self {
            Self::DmaBuf(_) => ImportKind::DmaBuf,
            Self::Host(..) => ImportKind::HostPointer,
        }
    }

    fn read_only(&self) -> bool {
        matches!(self, Self::Host(_, true))
    }
}

impl<'i> ComputeDevice<'i> {
    /// Imports `dma_buf` as a storage buffer over its pages.
    pub fn import_dma_buf<'d>(
        &'d self,
        dma_buf: &DmaBuf,
        memory_type: ImportMemoryType,
    ) -> Result<ImportedBuffer<'d>, GpuError>
    where
        'i: 'd,
    {
        let handle = Handle {
            handle_type: vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            size: dma_buf.size()?,
            memory_type_bits: self.dma_buf_memory_type_bits(dma_buf.as_fd())?,
            source: Source::DmaBuf(dma_buf),
        };
        self.import(handle, memory_type)
    }

    /// Imports the pages of `mapping` as a storage buffer
    /// (VK_EXT_external_memory_host): the host-pointer lane. The mapping's
    /// address and size must be multiples of minImportedHostPointerAlignment
    /// (a page on i915), which a whole-memfd mapping and a whole capture
    /// buffer's mapping are. The import borrows the mapping: it cannot
    /// outlive it. A read-only mapping ([`BufferMapping`]) gives a read-only
    /// import ([`ImportedBuffer::read_only`]).
    pub fn import_host_mapping<'d, M: HostMapping>(
        &'d self,
        mapping: &'d M,
        memory_type: ImportMemoryType,
    ) -> Result<ImportedBuffer<'d>, GpuError>
    where
        'i: 'd,
    {
        let (Some(loader), Some(alignment)) =
            (self.memory_host(), self.facts().host_pointer_alignment)
        else {
            return Err(GpuError::HostImportUnavailable(
                "VK_EXT_external_memory_host is not enabled".into(),
            ));
        };
        let size = mapping.host_len() as u64;
        let address = mapping.host_ptr() as u64;
        if alignment == 0 || !address.is_multiple_of(alignment) || !size.is_multiple_of(alignment) {
            return Err(GpuError::HostImportUnavailable(format!(
                "address {address:#x} and size {size} must be multiples of {alignment}"
            )));
        }
        let handle_type = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut properties = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: the extension is enabled on this device, the pointer is the
        // start of a live mapping (borrowed for 'd) and the output structure
        // is a local.
        unsafe {
            (loader.fp().get_memory_host_pointer_properties_ext)(
                self.raw().handle(),
                handle_type,
                mapping.host_ptr(),
                &mut properties,
            )
        }
        .result()
        .map_err(failed(
            Stage::DeviceQuery,
            "vkGetMemoryHostPointerPropertiesEXT",
        ))?;
        let handle = Handle {
            handle_type,
            size,
            memory_type_bits: properties.memory_type_bits,
            source: Source::Host(mapping.host_ptr(), mapping.read_only()),
        };
        self.import(handle, memory_type)
    }

    fn import<'d>(
        &'d self,
        handle: Handle<'_>,
        memory_type: ImportMemoryType,
    ) -> Result<ImportedBuffer<'d>, GpuError>
    where
        'i: 'd,
    {
        let mut external =
            vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle.handle_type);
        let create_info = vk::BufferCreateInfo::default()
            .size(handle.size)
            .usage(USAGE)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        // SAFETY: the device is alive and `create_info` points to locals that
        // live across the call.
        let buffer = unsafe { self.raw().create_buffer(&create_info, None) }
            .map_err(failed(Stage::Allocation, "vkCreateBuffer"))?;
        let kind = AllocationKind::Imported(handle.source.kind());
        let read_only = handle.source.read_only();
        match self.bind_imported_memory(buffer, &handle, memory_type) {
            Ok((memory, facts)) => Ok(ImportedBuffer {
                device: self,
                buffer,
                memory,
                kind,
                facts,
                read_only,
            }),
            Err(error) => {
                // SAFETY: the buffer was created above, has no memory bound
                // and is used by nothing.
                unsafe { self.raw().destroy_buffer(buffer, None) };
                Err(error)
            }
        }
    }

    fn bind_imported_memory(
        &self,
        buffer: vk::Buffer,
        handle: &Handle<'_>,
        choice: ImportMemoryType,
    ) -> Result<(vk::DeviceMemory, ImportFacts), GpuError> {
        let size = handle.size;
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let requirements = {
            let mut requirements2 = vk::MemoryRequirements2::default().push_next(&mut dedicated);
            let info = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
            // SAFETY: the buffer belongs to this device; the output chain holds
            // a core 1.1 structure.
            unsafe {
                self.raw()
                    .get_buffer_memory_requirements2(&info, &mut requirements2)
            };
            requirements2.memory_requirements
        };
        if requirements.size > size {
            return Err(GpuError::ImportRefused(format!(
                "the buffer needs {} bytes, the handle has {size}",
                requirements.size
            )));
        }
        let allowed = handle.memory_type_bits & requirements.memory_type_bits;
        let memory_type_index = choose_memory_type(allowed, choice)?;
        let dedicated_required = dedicated.requires_dedicated_allocation != vk::FALSE;
        let dedicated_preferred = dedicated.prefers_dedicated_allocation != vk::FALSE;
        let dedicated_used = dedicated_required || dedicated_preferred;
        let kind = AllocationKind::Imported(handle.source.kind());

        let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
        let allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(size)
            .memory_type_index(memory_type_index);
        let memory = match handle.source {
            Source::DmaBuf(dma_buf) => {
                let fd = dma_buf
                    .as_fd()
                    .try_clone_to_owned()
                    .map_err(GpuError::DuplicateFd)?;
                let mut import = vk::ImportMemoryFdInfoKHR::default()
                    .handle_type(handle.handle_type)
                    .fd(fd.as_raw_fd());
                let mut info = allocate_info.push_next(&mut import);
                if dedicated_used {
                    info = info.push_next(&mut dedicated_info);
                }
                // SAFETY: `info` points to locals alive for the call; the fd
                // is a dma-buf of `size` bytes whose memory types were just
                // queried. On failure the fd stays ours and is closed when
                // `fd` drops.
                let memory = unsafe { self.allocate(&info, kind) }
                    .map_err(import_refused("vkAllocateMemory"))?;
                // The successful import owns the fd now; it must not be
                // closed here.
                let _owned_by_vulkan = fd.into_raw_fd();
                memory
            }
            Source::Host(pointer, _) => {
                let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
                    .handle_type(handle.handle_type)
                    .host_pointer(pointer);
                let mut info = allocate_info.push_next(&mut import);
                if dedicated_used {
                    info = info.push_next(&mut dedicated_info);
                }
                // SAFETY: `info` points to locals alive for the call; the
                // pointer starts a live mapping of `size` bytes, aligned as
                // the device asks (checked by the caller), which the import
                // borrows for its whole life.
                unsafe { self.allocate(&info, kind) }.map_err(import_refused("vkAllocateMemory"))?
            }
        };

        // SAFETY: buffer and memory belong to this device, the memory type is
        // one the buffer allows, and offset 0 meets any alignment.
        if let Err(result) = unsafe { self.raw().bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: the memory was allocated above and is bound to nothing.
            unsafe { self.free(memory, kind) };
            return Err(import_refused("vkBindBufferMemory")(result));
        }
        let facts = ImportFacts {
            kind: handle.source.kind(),
            handle_type: format!("{:?}", handle.handle_type),
            size_bytes: size,
            usage: crate::flag_names(USAGE),
            usage_flags: USAGE,
            buffer_handle: vk::Handle::as_raw(buffer),
            handle_memory_type_bits: handle.memory_type_bits,
            buffer_memory_type_bits: requirements.memory_type_bits,
            memory_type_choice: choice,
            memory_type_index,
            memory_type_flags: crate::flag_names(self.memory_type_flags(memory_type_index)),
            dedicated_required,
            dedicated_preferred,
            dedicated_used,
        };
        Ok((memory, facts))
    }
}

/// The memory type `choice` names among the `allowed` bits.
fn choose_memory_type(allowed: u32, choice: ImportMemoryType) -> Result<u32, GpuError> {
    match choice {
        _ if allowed == 0 => Err(GpuError::ImportRefused(
            "no memory type is allowed both for the handle and for the buffer".into(),
        )),
        ImportMemoryType::Lowest => Ok(allowed.trailing_zeros()),
        ImportMemoryType::Index(index) if index < 32 && allowed & (1 << index) != 0 => Ok(index),
        ImportMemoryType::Index(index) => Err(GpuError::MemoryTypeNotAllowed { index, allowed }),
    }
}

impl Drop for ImportedBuffer<'_> {
    fn drop(&mut self) {
        // SAFETY: the passes that record this buffer borrow it, so no command
        // buffer that uses it is pending once they are gone (a pass waits for
        // the queue to drain when it drops). Each handle is destroyed once.
        unsafe {
            self.device.raw().destroy_buffer(self.buffer, None);
            self.device.free(self.memory, self.kind);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_memory_type_is_chosen_among_the_allowed_ones() {
        assert_eq!(
            choose_memory_type(0b0110, ImportMemoryType::Lowest).unwrap(),
            1
        );
        assert_eq!(
            choose_memory_type(0b0110, ImportMemoryType::Index(2)).unwrap(),
            2
        );
        assert!(matches!(
            choose_memory_type(0b0110, ImportMemoryType::Index(0)),
            Err(GpuError::MemoryTypeNotAllowed {
                index: 0,
                allowed: 0b0110
            })
        ));
        assert!(matches!(
            choose_memory_type(0b0110, ImportMemoryType::Index(40)),
            Err(GpuError::MemoryTypeNotAllowed { .. })
        ));
        assert!(matches!(
            choose_memory_type(0, ImportMemoryType::Lowest),
            Err(GpuError::ImportRefused(_))
        ));
    }
}
