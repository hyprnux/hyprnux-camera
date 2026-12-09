//! The device memory ledger: every `vkAllocateMemory` of the crate, what it
//! was for, and every frame the CPU copied into device memory.
//!
//! The L0 lanes are zero-copy: the GPU reads, in place, the pages the
//! producer wrote. A copy needs somewhere to copy to, and on the GPU side that
//! is memory the device owns. So the ledger counts each allocation by kind
//! (memory the crate allocated, or memory imported from a dma-buf or a host
//! pointer) with its size, and a bench report proves "no copy" by showing that
//! no owned allocation is as large as a frame (on those lanes the only owned
//! memory is the per-line result buffer), that every import of a run is of
//! its lane's kind ([`ImportKind`]), and that no frame copy was counted.
//!
//! The L1 lane of the fallback ladder copies each frame, on the CPU, into a
//! frame-sized buffer the device owns (`FrameCopyBuffer`, the one place that
//! copies frame bytes). Its copies are counted here, one per frame, with
//! their bytes, so the same report fields show that lane's cost: one
//! frame-sized owned allocation per slot and one counted copy per frame.
//!
//! The tests below hold the sources to that: one function allocates device
//! memory (`ComputeDevice::allocate`), one module maps it (`host_buffer`: the
//! result buffer, the L1 buffer and the kernel passes' parameter and
//! statistics buffers), and no transfer command, transfer usage or raw memory
//! copy appears in any crate that runs on the frame path (`uapi`,
//! `kernel-build`, `gpu`, `isp`, and the bench `tool`). One exemption is
//! named: the kernel pass (`kernel_pass.rs`) zeroes statistics slots with
//! `vkCmdFillBuffer`, which writes a constant and moves no frame bytes, and
//! its clearable buffers carry the transfer-destination usage that the fill
//! requires; no other transfer command or usage is allowed there either.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use serde::Serialize;

/// What an import brings in: the two input lanes of the stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ImportKind {
    /// A dma-buf's pages (VK_EXT_external_memory_dma_buf).
    DmaBuf,
    /// The pages behind a host mapping (VK_EXT_external_memory_host).
    HostPointer,
}

/// What an allocation holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AllocationKind {
    /// Memory the device allocated for the crate (result buffers).
    Owned,
    /// Pages imported from outside (no new memory).
    Imported(ImportKind),
}

/// The counters, updated by `ComputeDevice::allocate`, `free` and
/// `count_frame_copy`.
#[derive(Debug, Default)]
pub(crate) struct MemoryLedger {
    /// The size of every owned allocation, in order.
    owned: Mutex<Vec<u64>>,
    owned_live: AtomicU64,
    imported_dma_buf: AtomicU64,
    imported_host: AtomicU64,
    imported_live: AtomicU64,
    frame_copies: AtomicU64,
    frame_copy_bytes: AtomicU64,
}

/// The ledger at one moment, for reports.
#[derive(Debug, Clone, Default, Serialize)]
pub struct LedgerSnapshot {
    /// The size in bytes of every owned allocation made so far, in order.
    pub owned_allocation_bytes: Vec<u64>,
    /// Owned allocations not freed yet.
    pub owned_live: u64,
    /// Imports of dma-bufs made so far.
    pub imported_dma_buf_allocations: u64,
    /// Imports of host mappings made so far.
    pub imported_host_allocations: u64,
    /// Imports not freed yet.
    pub imported_live: u64,
    /// Frames the CPU copied into device memory (the L1 lane) so far.
    pub frame_copies: u64,
    /// The bytes of those copies.
    pub frame_copy_bytes: u64,
}

impl LedgerSnapshot {
    /// The owned allocations made after `earlier` was taken.
    pub fn owned_since(&self, earlier: &LedgerSnapshot) -> &[u64] {
        self.owned_allocation_bytes
            .get(earlier.owned_allocation_bytes.len()..)
            .unwrap_or_default()
    }

    /// The imports of `kind` made after `earlier` was taken.
    pub fn imports_since(&self, earlier: &LedgerSnapshot, kind: ImportKind) -> u64 {
        let count = |snapshot: &LedgerSnapshot| match kind {
            ImportKind::DmaBuf => snapshot.imported_dma_buf_allocations,
            ImportKind::HostPointer => snapshot.imported_host_allocations,
        };
        count(self).saturating_sub(count(earlier))
    }

    /// The frame copies counted after `earlier` was taken.
    pub fn frame_copies_since(&self, earlier: &LedgerSnapshot) -> u64 {
        self.frame_copies.saturating_sub(earlier.frame_copies)
    }

    /// The bytes of the frame copies counted after `earlier` was taken.
    pub fn frame_copy_bytes_since(&self, earlier: &LedgerSnapshot) -> u64 {
        self.frame_copy_bytes
            .saturating_sub(earlier.frame_copy_bytes)
    }
}

/// How many of `sizes` could hold a frame of `frame_bytes`: a copy of the
/// frame would need one.
pub fn frame_sized(sizes: &[u64], frame_bytes: u64) -> usize {
    sizes.iter().filter(|&&size| size >= frame_bytes).count()
}

impl MemoryLedger {
    pub(crate) fn allocated(&self, kind: AllocationKind, size: u64) {
        match kind {
            AllocationKind::Owned => {
                self.owned_list().push(size);
                self.owned_live.fetch_add(1, Ordering::SeqCst);
            }
            AllocationKind::Imported(kind) => {
                let made = match kind {
                    ImportKind::DmaBuf => &self.imported_dma_buf,
                    ImportKind::HostPointer => &self.imported_host,
                };
                made.fetch_add(1, Ordering::SeqCst);
                self.imported_live.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    pub(crate) fn freed(&self, kind: AllocationKind) {
        let live = match kind {
            AllocationKind::Owned => &self.owned_live,
            AllocationKind::Imported(_) => &self.imported_live,
        };
        live.fetch_sub(1, Ordering::SeqCst);
    }

    /// One frame of `bytes` was copied into device memory.
    pub(crate) fn frame_copied(&self, bytes: u64) {
        self.frame_copies.fetch_add(1, Ordering::SeqCst);
        self.frame_copy_bytes.fetch_add(bytes, Ordering::SeqCst);
    }

    pub(crate) fn snapshot(&self) -> LedgerSnapshot {
        LedgerSnapshot {
            owned_allocation_bytes: self.owned_list().clone(),
            owned_live: self.owned_live.load(Ordering::SeqCst),
            imported_dma_buf_allocations: self.imported_dma_buf.load(Ordering::SeqCst),
            imported_host_allocations: self.imported_host.load(Ordering::SeqCst),
            imported_live: self.imported_live.load(Ordering::SeqCst),
            frame_copies: self.frame_copies.load(Ordering::SeqCst),
            frame_copy_bytes: self.frame_copy_bytes.load(Ordering::SeqCst),
        }
    }

    fn owned_list(&self) -> std::sync::MutexGuard<'_, Vec<u64>> {
        // A panic while the list was held leaves a list of sizes, still valid.
        self.owned
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;

    #[test]
    fn the_ledger_counts_by_kind() {
        let ledger = MemoryLedger::default();
        ledger.allocated(AllocationKind::Owned, 34_816);
        ledger.allocated(AllocationKind::Imported(ImportKind::HostPointer), 4096);
        let before = ledger.snapshot();
        ledger.allocated(AllocationKind::Imported(ImportKind::DmaBuf), 16_850_944);
        ledger.allocated(AllocationKind::Owned, 16_850_944);
        ledger.freed(AllocationKind::Owned);
        ledger.freed(AllocationKind::Imported(ImportKind::HostPointer));
        let after = ledger.snapshot();
        assert_eq!(after.owned_allocation_bytes, [34_816, 16_850_944]);
        assert_eq!(after.owned_since(&before), [16_850_944]);
        assert_eq!(after.owned_live, 1);
        assert_eq!(after.imported_dma_buf_allocations, 1);
        assert_eq!(after.imported_host_allocations, 1);
        assert_eq!(after.imported_live, 1);
        assert_eq!(after.imports_since(&before, ImportKind::DmaBuf), 1);
        assert_eq!(after.imports_since(&before, ImportKind::HostPointer), 0);
        assert_eq!(
            after.imports_since(&LedgerSnapshot::default(), ImportKind::HostPointer),
            1
        );
        assert_eq!(frame_sized(after.owned_since(&before), 16_850_944), 1);
        assert_eq!(frame_sized(&before.owned_allocation_bytes, 10_488_320), 0);
        assert_eq!(after.frame_copies_since(&before), 0);
    }

    #[test]
    fn the_ledger_counts_frame_copies() {
        let ledger = MemoryLedger::default();
        ledger.frame_copied(10_488_320);
        let before = ledger.snapshot();
        for _ in 0..3 {
            ledger.frame_copied(16_850_944);
        }
        let after = ledger.snapshot();
        assert_eq!(after.frame_copies, 4);
        assert_eq!(after.frame_copies_since(&before), 3);
        assert_eq!(after.frame_copy_bytes_since(&before), 3 * 16_850_944);
        assert_eq!(
            after.frame_copy_bytes_since(&LedgerSnapshot::default()),
            10_488_320 + 3 * 16_850_944
        );
        assert_eq!(after.owned_allocation_bytes, Vec::<u64>::new());
    }

    /// Calls and flags a copy or staging path needs, split so that this file
    /// does not match itself.
    const COPY_MARKERS: [[&str; 2]; 9] = [
        ["cmd_copy_", "buffer"],
        ["cmd_copy_", "image"],
        ["cmd_update_", "buffer"],
        ["cmd_blit_", "image"],
        ["cmd_fill_", "buffer"],
        ["TRANSFER_", "SRC"],
        ["TRANSFER_", "DST"],
        ["vkCmd", "Copy"],
        ["copy_non", "overlapping"],
    ];

    /// The one file allowed some markers, and which: the kernel pass's
    /// clear (`vkCmdFillBuffer`, a constant, no frame bytes) and the
    /// transfer-destination usage the fill needs on its clearable buffers.
    const FILL_EXEMPTION: (&str, [[&str; 2]; 2]) = (
        "gpu/src/kernel_pass.rs",
        [["cmd_fill_", "buffer"], ["TRANSFER_", "DST"]],
    );

    fn copy_markers_in(text: &str) -> Vec<String> {
        COPY_MARKERS
            .iter()
            .map(|parts| parts.concat())
            .filter(|marker| text.contains(marker.as_str()))
            .collect()
    }

    /// The markers in `text` that the file at `path` may not carry.
    fn forbidden_markers_in(path: &str, text: &str) -> Vec<String> {
        let (exempt_file, exempt) = FILL_EXEMPTION;
        let allowed: Vec<String> = if path.ends_with(exempt_file) {
            exempt.iter().map(|parts| parts.concat()).collect()
        } else {
            Vec::new()
        };
        copy_markers_in(text)
            .into_iter()
            .filter(|marker| !allowed.contains(marker))
            .collect()
    }

    fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                rust_files(&path, out);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                out.push(path);
            }
        }
    }

    /// The crates scanned: every one on the frame path, and the bench.
    const SCANNED_CRATES: [&str; 5] = ["uapi", "kernel-build", "gpu", "isp", "tool"];

    /// Every `.rs` file of the scanned crates (`src/` and, where one exists,
    /// `build.rs`).
    fn workspace_sources() -> Vec<(String, String)> {
        let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
        let mut paths = Vec::new();
        for name in SCANNED_CRATES {
            rust_files(&crates.join(name).join("src"), &mut paths);
            let build = crates.join(name).join("build.rs");
            if build.is_file() {
                paths.push(build);
            }
        }
        paths
            .into_iter()
            .map(|path| {
                let text = std::fs::read_to_string(&path).unwrap();
                (path.display().to_string(), text)
            })
            .collect()
    }

    fn files_containing(sources: &[(String, String)], needle: &str) -> Vec<String> {
        sources
            .iter()
            .filter(|(_, text)| text.contains(needle))
            .map(|(path, _)| {
                Path::new(path)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect()
    }

    #[test]
    fn no_source_records_a_copy() {
        let sources = workspace_sources();
        assert!(
            sources.len() > 20,
            "the scan found only {} files",
            sources.len()
        );
        for name in SCANNED_CRATES {
            let src = format!("{name}{}src", std::path::MAIN_SEPARATOR);
            assert!(
                sources.iter().any(|(path, _)| path.contains(&src)),
                "no source of {name} was scanned"
            );
        }
        for (path, text) in &sources {
            assert_eq!(
                forbidden_markers_in(path, text),
                Vec::<String>::new(),
                "{path}"
            );
        }
    }

    /// The exemption matches what the kernel pass does (the fill and its
    /// usage, nothing else) and covers that one file: a copy added there is
    /// still caught, and the same text in any other file is refused.
    #[test]
    fn the_fill_exemption_is_live_and_narrow() {
        let sources = workspace_sources();
        let (exempt_file, exempt) = FILL_EXEMPTION;
        let (path, original) = sources
            .iter()
            .find(|(path, _)| path.ends_with(exempt_file))
            .unwrap();
        let exempt: Vec<String> = exempt.iter().map(|parts| parts.concat()).collect();
        assert_eq!(copy_markers_in(original), exempt);
        assert_eq!(forbidden_markers_in(path, original), Vec::<String>::new());
        let injected = format!(
            "{original}\nfn staged() {{ device.{}{}(cb, staging, input, &regions); }}\n",
            COPY_MARKERS[0][0], COPY_MARKERS[0][1]
        );
        assert_eq!(
            forbidden_markers_in(path, &injected),
            [COPY_MARKERS[0].concat()]
        );
        assert_eq!(
            forbidden_markers_in("line_sums_pass.rs", original),
            exempt,
            "the exemption is the kernel pass's alone"
        );
    }

    /// One function allocates device memory and one module maps it, so the
    /// ledger sees every allocation and only the result buffer and the L1
    /// frame buffer are mapped.
    #[test]
    fn device_memory_is_allocated_and_mapped_in_one_place_each() {
        let sources = workspace_sources();
        let allocate = ["allocate_", "memory("].concat();
        let map = ["map_", "memory("].concat();
        assert_eq!(files_containing(&sources, &allocate), ["device.rs"]);
        assert_eq!(files_containing(&sources, &map), ["host_buffer.rs"]);
    }

    /// The scan sees what it guards: a pass module with one copy command
    /// added must be caught.
    #[test]
    fn the_scan_catches_an_added_copy() {
        let sources = workspace_sources();
        let (_, original) = sources
            .iter()
            .find(|(path, _)| path.ends_with("line_sums_pass.rs"))
            .unwrap();
        let injected = format!(
            "{original}\nfn staged() {{ device.{}{}(cb, staging, input, &regions); }}\n",
            COPY_MARKERS[0][0], COPY_MARKERS[0][1]
        );
        assert_ne!(&injected, original);
        assert_eq!(copy_markers_in(&injected), [COPY_MARKERS[0].concat()]);
    }
}
