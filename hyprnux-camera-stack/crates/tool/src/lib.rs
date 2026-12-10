//! The library half of the camera-stack tool: the synthetic frames and the
//! benches, kept out of `main.rs` so that they are unit-tested.
//!
//! [`synth`] generates reproducible RAW10 frames, their CPU reference sums and
//! their encodings; [`s1`] runs the zero-copy bench on a render node, through
//! either input lane; [`s3`] runs both lanes alternated in one session and
//! applies the input half of the lane rule; [`x8`] runs the reverse bench (GPU
//! writes, CPU reads); [`s4`] measures the synchronisation contract (sync_file
//! readiness, ordering through a slot's implicit fences, POLLOUT); [`s5`]
//! measures the L1 lane (a CPU copy into device memory) for condition C3;
//! [`timing`] is the timing harness any pass runs through (the ISP's later),
//! and [`s6`] runs the line-sums pass through it as the ISP's stand-in;
//! [`s7`] runs the adapter rule under each Vulkan loader setting, each in a
//! child process, and checks that the Intel GPU renders the same bytes;
//! [`s9`] injects device losses into a stream and checks that it recreates
//! the device, or moves to the CPU lane (L2) at a second loss, losing one
//! frame per loss and leaking nothing. [`isp_quality`] runs the ISP's CPU
//! lane on the synth crate's scenes and scores the stage-1 image-quality
//! indicators; [`isp_sensor`] runs the ISP's sensor domain (S1-S4) on the
//! GPU against that CPU lane, bit for bit, and times it through [`timing`];
//! [`isp_output`] does the same for the whole ISP pass (S1-S8), its output
//! judged with P1's tolerance, and times it and each of its passes, splits it
//! in bands, measures its bytes and a copy kernel's bandwidth, and counts
//! its input copies on both input lanes; [`isp_adapter`] reruns S7's P8
//! with the ISP pass: renderD128 chosen with NVIDIA's ICD visible and the
//! output bytes equal to the Intel-only run's. [`gpu_clients`] reads which
//! other processes use the GPU (and how much) while a stream is timed, and
//! [`ledger`] what our own process costs the machine meanwhile (GPU busy
//! time and memory, CPU time, wake-ups, RSS, GT clock, heat).

#![forbid(unsafe_code)]

use hyprnux_camera_stack_gpu::RenderMinor;

pub mod gpu_clients;
pub mod graph_check;
pub mod isp_adapter;
pub mod isp_floor;
pub mod isp_look;
pub mod isp_output;
pub mod isp_quad;
pub mod isp_quality;
pub mod isp_render;
pub mod isp_route;
pub mod isp_sensor;
pub mod ledger;
pub mod png;
pub mod provider;
pub mod s1;
pub mod s3;
pub mod s4;
pub mod s5;
pub mod s6;
pub mod s7;
pub mod s9;
pub mod sensor_file;
pub mod settings;
pub mod synth;
pub mod timing;
pub mod x8;

/// Bytes of the trial udmabuf of the S0 probe: one frame of the S1 bench's
/// largest variant (unpacked 16-bit, 3856x2176 at a 7744-byte stride).
pub const PROBE_UDMABUF_BYTES: u64 = s1::VARIANTS[0].stride as u64 * s1::HEIGHT as u64;

/// The render node the probe and the benches open: `renderD128`.
pub const DEFAULT_RENDER_MINOR: RenderMinor = RenderMinor::FIRST;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_probe_buffer_is_one_large_frame() {
        assert_eq!(PROBE_UDMABUF_BYTES, 16_850_944);
        assert_eq!(DEFAULT_RENDER_MINOR.get(), 128);
    }
}
