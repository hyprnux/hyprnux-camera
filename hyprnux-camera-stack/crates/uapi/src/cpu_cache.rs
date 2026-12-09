//! CPU cache maintenance for buffers a device may read or write without
//! snooping the CPU caches.
//!
//! The contract the stack keeps on x86:
//! - a CPU producer of a buffer a device reads writes its lines back to
//!   memory (CLFLUSHOPT, or CLFLUSH where the processor lacks it), or writes
//!   them with non-temporal stores, then fences, inside its write bracket and
//!   before the submission that reads them;
//! - a CPU reader of a buffer a device wrote evicts its own copies of the
//!   written lines after the device is done and before it reads them;
//! - a CPU writer of a buffer a device will write leaves none of its lines
//!   dirty there: it writes them back before the submission.
//!
//! The DMA_BUF_IOCTL_SYNC bracket does not do it for a udmabuf on x86
//! [measured, i915 on Arrow Lake]: S1 with the bracket alone fails, and the
//! X8 reverse bench reads stale lines (older stamps) after the GPU's writes
//! unless the reader evicts them first, and reads CPU sentinels over the GPU's
//! writes when the writer left them dirty. Neither the memory type of the
//! import (HOST_COHERENT or HOST_CACHED) changes it. The cause is deduced,
//! not traced: the x86 DMA API treats every device as coherent, so udmabuf's
//! begin/end_cpu_access do no cache maintenance, and i915 lets a GPU that
//! shares no last-level cache with the CPU access imported dma-buf pages
//! without snooping. A host-pointer import (VK_EXT_external_memory_host) of
//! the same pages needs no write-back for the GPU to read the CPU's stores
//! [measured, X7, and S3: 300/300 frames in 6 runs with no udmabuf, no bracket
//! and no write-back]; the GPU-writes direction of that lane is S2's.

use std::arch::asm;
use std::arch::x86_64::{__cpuid, __cpuid_count, __m128i, _mm_clflush, _mm_loadu_si128};
use std::sync::OnceLock;

/// The instruction that writes cache lines back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteBack {
    Clflushopt,
    Clflush,
}

impl WriteBack {
    pub fn name(self) -> &'static str {
        match self {
            Self::Clflushopt => "clflushopt",
            Self::Clflush => "clflush",
        }
    }
}

/// What CPUID says about the caches, read once per process: CPUID serialises
/// the core, so it is never run per call.
struct CpuCache {
    line: usize,
    method: WriteBack,
}

fn cpu_cache() -> &'static CpuCache {
    static CACHE: OnceLock<CpuCache> = OnceLock::new();
    CACHE.get_or_init(|| {
        // Leaf 1, EBX bits 15..8: the CLFLUSH line size in units of 8 bytes.
        let reported = ((__cpuid(1).ebx >> 8) & 0xFF) as usize * 8;
        // Leaf 7, EBX bit 23: CLFLUSHOPT.
        let clflushopt = __cpuid(0).eax >= 7 && __cpuid_count(7, 0).ebx & (1 << 23) != 0;
        CpuCache {
            line: if reported == 0 { 64 } else { reported },
            method: if clflushopt {
                WriteBack::Clflushopt
            } else {
                WriteBack::Clflush
            },
        }
    })
}

/// The cache-line size CLFLUSH works on; 64 when the processor reports none.
pub fn cache_line_bytes() -> usize {
    cpu_cache().line
}

/// The instruction [`write_back_range`] uses on this processor.
pub fn write_back_instruction() -> WriteBack {
    cpu_cache().method
}

/// SFENCE: orders every earlier store, CLFLUSHOPT and non-temporal store
/// before the stores that follow (the DMA_BUF_IOCTL_SYNC END and the
/// submission).
pub fn store_fence() {
    // SAFETY: SFENCE has no operand and changes no memory.
    unsafe { asm!("sfence", options(nostack, preserves_flags)) };
}

/// Writes back to memory, and evicts, every cache line that overlaps
/// `[start, start + len)`. It does not fence: the caller runs
/// [`store_fence`] once after its last write-back.
///
/// # Safety
///
/// `[start, start + len)` lies inside one live mapping or allocation of this
/// process. (A cache line never crosses a page, so every line that overlaps
/// the range is mapped too.)
pub(crate) unsafe fn write_back_range(start: *const u8, len: usize) -> WriteBack {
    let cache = cpu_cache();
    if len == 0 {
        return cache.method;
    }
    let first = start as usize & !(cache.line - 1);
    let end = start as usize + len;
    for address in (first..end).step_by(cache.line) {
        // A pointer with `start`'s provenance, moved to the line's address.
        let pointer = start.wrapping_add(address.wrapping_sub(start as usize));
        match cache.method {
            // SAFETY: CLFLUSHOPT is present (CPUID) and the line lies in the
            // caller's mapping (this function's contract). It changes no
            // contents: it writes a dirty line back and evicts it.
            WriteBack::Clflushopt => unsafe {
                asm!("clflushopt [{0}]", in(reg) pointer, options(nostack, preserves_flags));
            },
            // SAFETY: CLFLUSH is part of SSE2, which every x86-64 processor
            // has; the line is in the caller's mapping as above.
            WriteBack::Clflush => unsafe { _mm_clflush(pointer) },
        }
    }
    cache.method
}

/// Copies `src` into `dst` (the same length) so that nothing of it stays in
/// the CPU caches: non-temporal 16-byte stores (MOVNTDQ) for the 16-byte
/// aligned middle of `dst`, ordinary stores for its unaligned head and tail,
/// whose cache lines are then written back. It does not fence: the caller
/// runs [`store_fence`] once after its last copy. `false` when the lengths
/// differ, and nothing is written.
pub fn store_non_temporal(dst: &mut [u8], src: &[u8]) -> bool {
    if dst.len() != src.len() {
        return false;
    }
    let misalignment = dst.as_ptr() as usize % 16;
    let head = if misalignment == 0 {
        0
    } else {
        (16 - misalignment).min(dst.len())
    };
    let middle = (dst.len() - head) / 16 * 16;
    let (dst_head, rest) = dst.split_at_mut(head);
    let (dst_middle, dst_tail) = rest.split_at_mut(middle);
    let (src_head, rest) = src.split_at(head);
    let (src_middle, src_tail) = rest.split_at(middle);

    dst_head.copy_from_slice(src_head);
    dst_tail.copy_from_slice(src_tail);
    let base = dst_middle.as_mut_ptr();
    for (index, chunk) in src_middle.as_chunks::<16>().0.iter().enumerate() {
        // SAFETY: `chunk` is 16 readable bytes; the unaligned load has no
        // alignment requirement.
        let value = unsafe { _mm_loadu_si128(chunk.as_ptr().cast::<__m128i>()) };
        // `index * 16` stays inside `dst_middle`, whose start is 16-byte
        // aligned (the head was split off for that).
        let target = base.wrapping_add(index * 16);
        // SAFETY: `target` is 16-byte aligned and 16 writable bytes of
        // `dst_middle`, borrowed mutably for this call. MOVNTDQ is SSE2.
        unsafe {
            asm!(
                "movntdq [{0}], {1}",
                in(reg) target,
                in(xmm_reg) value,
                options(nostack, preserves_flags)
            );
        }
    }
    // SAFETY: both ranges are inside `dst`, a live mutable borrow.
    unsafe {
        write_back_range(dst_head.as_ptr(), dst_head.len());
        write_back_range(dst_tail.as_ptr(), dst_tail.len());
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_size_is_a_power_of_two() {
        let line = cache_line_bytes();
        assert!(line.is_power_of_two() && line >= 32, "{line}");
    }

    #[test]
    fn write_back_keeps_the_contents() {
        let mut bytes = vec![0u8; 3 * 4096 + 17];
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = (index % 251) as u8;
        }
        let before = bytes.clone();
        // SAFETY: every range is inside `bytes`.
        unsafe {
            write_back_range(bytes.as_ptr(), bytes.len());
            write_back_range(bytes.as_ptr().wrapping_add(5), 1);
            write_back_range(bytes.as_ptr(), 0);
        }
        store_fence();
        assert_eq!(bytes, before);
    }

    /// Every alignment of the destination and every short length: the bytes
    /// land exactly, and nothing outside the destination changes.
    #[test]
    fn non_temporal_stores_copy_exactly() {
        let src: Vec<u8> = (0..200u32).map(|value| (value * 7 + 3) as u8).collect();
        for offset in 0..32 {
            for len in [0, 1, 15, 16, 17, 31, 64, 100, 150] {
                let mut buffer = vec![0xEEu8; 256];
                assert!(store_non_temporal(
                    &mut buffer[offset..offset + len],
                    &src[..len]
                ));
                store_fence();
                assert_eq!(&buffer[offset..offset + len], &src[..len], "{offset} {len}");
                assert!(buffer[..offset].iter().all(|&byte| byte == 0xEE));
                assert!(buffer[offset + len..].iter().all(|&byte| byte == 0xEE));
            }
        }
        let mut short = [0u8; 4];
        assert!(!store_non_temporal(&mut short, &src[..3]));
        assert_eq!(short, [0; 4]);
    }
}
