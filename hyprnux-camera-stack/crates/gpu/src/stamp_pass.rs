//! The X8 reverse bench's pass: the GPU stamps every 64-byte line of an
//! imported buffer with (frame k, line y), so a CPU reader can count the lines
//! it sees stale.
//!
//! Per submission the command buffer of the slot is recorded again (the
//! frame index is a push constant):
//! 1. acquire the slot from VK_QUEUE_FAMILY_FOREIGN_EXT for shader writes;
//! 2. dispatch `kernels/stamp_lines.wgsl`, one invocation per line;
//! 3. release the slot back to FOREIGN, making the shader writes available.
//!
//! Completion and the in-flight token are the [`Submitter`]'s (see `compute`).

use std::time::Duration;

use ash::vk;

use crate::compute::{
    acquire_from_foreign, check_limit, release_to_foreign, ComputePipeline, Submitter,
};
use crate::kernels::STAMP_LINES;
use crate::{ComputeDevice, GpuError, ImportedBuffer, InFlight};

/// Bytes of one stamped line: a cache line.
pub const STAMP_LINE_BYTES: u64 = 64;
/// Words of one stamped line.
pub const STAMP_WORDS_PER_LINE: u32 = 16;
/// Invocations per workgroup of the kernel.
const WORKGROUP: u32 = 64;
/// Bytes of the push constants: frame, lines.
const PUSH_CONSTANT_BYTES: u32 = 8;

/// Word `index` (2..16) of line `line` of frame `frame`: the CPU mirror of
/// the kernel's `stamp_word` (words 0 and 1 are the frame and the line).
pub fn stamp_word(frame: u32, line: u32, index: u32) -> u32 {
    frame.wrapping_mul(0x9E37_79B1)
        ^ line.wrapping_mul(0x85EB_CA77)
        ^ index.wrapping_mul(0xC2B2_AE3D)
}

/// When one stamp completed.
#[derive(Debug, Clone, Copy)]
pub struct StampOutcome {
    pub submit_to_complete: Duration,
    pub gpu_time_ns: Option<f64>,
    pub already_signalled: bool,
}

/// The stamp pipeline bound to a ring of slots.
pub struct StampPass<'d> {
    // Field order is drop order: the submitter drains the queue first.
    submitter: Submitter<'d>,
    pipeline: ComputePipeline<'d>,
    slots: Vec<vk::Buffer>,
    family: u32,
    lines: u32,
}

impl<'d> StampPass<'d> {
    /// A pass stamping `lines` lines of each of `slots`, which stay borrowed
    /// for the life of the pass.
    pub fn new(
        device: &'d ComputeDevice<'d>,
        slots: &'d [ImportedBuffer<'d>],
        lines: u32,
    ) -> Result<Self, GpuError> {
        if slots.is_empty() {
            return Err(GpuError::NoInputs);
        }
        let needed = u64::from(lines) * STAMP_LINE_BYTES;
        for slot in slots {
            if slot.size() < needed {
                return Err(GpuError::Layout(crate::LayoutError::BufferTooSmall {
                    size: slot.size(),
                    needed,
                }));
            }
            check_limit(
                "a storage buffer range",
                slot.size(),
                device.limits().max_storage_buffer_range,
            )?;
        }
        check_limit(
            "a dispatch of stamp workgroups",
            u64::from(lines.div_ceil(WORKGROUP)),
            device.limits().max_compute_work_group_count[0],
        )?;
        let pipeline = ComputePipeline::new(
            device,
            STAMP_LINES,
            1,
            PUSH_CONSTANT_BYTES,
            slots.len(),
            None,
        )?;
        for (index, slot) in slots.iter().enumerate() {
            pipeline.bind(index, &[slot.buffer()]);
        }
        Ok(Self {
            submitter: Submitter::new(device, slots.len())?,
            pipeline,
            slots: slots.iter().map(ImportedBuffer::buffer).collect(),
            family: device.facts().queue_family,
            lines,
        })
    }

    /// Records and submits the stamp of frame `frame` into `slot`. The CPU
    /// must not be writing the slot.
    pub fn submit(&mut self, slot: usize, frame: u32) -> Result<InFlight, GpuError> {
        let buffer = *self.slots.get(slot).ok_or(GpuError::NoSuchSlot {
            slot,
            slots: self.slots.len(),
        })?;
        let acquire = [acquire_from_foreign(
            buffer,
            self.family,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        )];
        let release = [release_to_foreign(
            buffer,
            self.family,
            vk::AccessFlags2::SHADER_STORAGE_WRITE,
        )];
        let push_constants: Vec<u8> = [frame, self.lines]
            .iter()
            .flat_map(|word| word.to_ne_bytes())
            .collect();
        let groups = self.lines.div_ceil(WORKGROUP);
        let pipeline = &self.pipeline;
        let body = |raw: &ash::Device, command_buffer: vk::CommandBuffer| {
            // SAFETY: `record` calls this while the command buffer records;
            // the slot buffer is borrowed for the life of the pass and the
            // pipeline is owned by it; the barriers and push constants match
            // the pipeline layout.
            unsafe {
                raw.cmd_pipeline_barrier2(
                    command_buffer,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&acquire),
                );
                pipeline.record_bind(command_buffer, slot, &push_constants);
                raw.cmd_dispatch(command_buffer, groups, 1, 1);
                raw.cmd_pipeline_barrier2(
                    command_buffer,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&release),
                );
            }
        };
        // SAFETY: the body records only commands on handles that outlive the
        // command buffer (above).
        unsafe { self.submitter.record(slot, body) }?;
        self.submitter.submit(slot)
    }

    /// Waits for `in_flight`, a token of this pass.
    pub fn complete(&mut self, in_flight: InFlight) -> Result<StampOutcome, GpuError> {
        let completed = self.submitter.complete(in_flight)?;
        Ok(StampOutcome {
            submit_to_complete: completed.submit_to_complete,
            gpu_time_ns: completed.gpu_time_ns,
            already_signalled: completed.already_signalled,
        })
    }

    pub fn completion(&self) -> crate::CompletionPath {
        self.submitter.completion()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamp_words_wrap_and_differ() {
        assert_eq!(stamp_word(0, 0, 0), 0);
        assert_eq!(stamp_word(1, 0, 0), 0x9E37_79B1);
        assert_ne!(stamp_word(5, 7, 2), stamp_word(5, 7, 3));
        assert_ne!(stamp_word(5, 7, 15), stamp_word(9, 7, 15));
        // Large operands wrap instead of overflowing.
        let _ = stamp_word(u32::MAX, u32::MAX, 15);
    }
}
