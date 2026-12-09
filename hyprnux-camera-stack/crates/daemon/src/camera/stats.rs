//! What a camera stream counted, and the lines the pass items read at its
//! end (service specification 4: N6 printed, never gated, in S4).
//!
//! System calls are counted where they are made: the capture calls the
//! paced fake counts (DQEVENT, DQBUF, QBUF, epoll_ctl, its real
//! epoll_wait), and the daemon's own sends, reads, epoll_ctl and sync_file
//! reads. Mesa's submit ioctls are not counted (no tracer runs here).

use hyprnux_camera_stack_gpu::LedgerSnapshot;
use hyprnux_camera_stack_uapi::{monotonic_ns, process_cpu_ns, thread_cpu_ns};

use super::lanes::CaptureLane;
use crate::pipeline::{CameraKernel, KernelCounts};

/// The daemon's own system calls on the frame path.
#[derive(Clone, Copy, Debug, Default)]
pub struct Calls {
    /// FrameReady sendmsg.
    pub sends: u64,
    /// The relay's socket read at W1, and at W2 when a frame waits (one
    /// recvmsg at least).
    pub recvs: u64,
    /// The GPU completion fd added to and removed from the event set.
    pub epoll_ctl: u64,
    /// The completion sync_file read (poll and SYNC_IOC_FILE_INFO).
    pub sync_reads: u64,
    /// The sensor's control writes (S_EXT_CTRLS).
    pub set_controls: u64,
}

impl Calls {
    fn total(&self) -> u64 {
        self.sends + self.recvs + self.epoll_ctl + 2 * self.sync_reads + self.set_controls
    }
}

/// One stream's counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counters {
    pub captured: u64,
    pub published: u64,
    /// A frame came while the previous one was still on the GPU.
    pub skipped_in_flight: u64,
    /// Every output slot was held by the relay.
    pub skipped_no_slot: u64,
    /// FrameReady found the relay's socket full.
    pub skipped_socket_full: u64,
    pub buffer_errors: u64,
    /// Frames the ISP ran twice (a corrupt frame repeated).
    pub reruns: u64,
    /// Loop wakes while streaming, and those with a capture (W1) or a GPU
    /// completion (W2).
    pub wakes: u64,
    pub w1: u64,
    pub w2: u64,
    /// GPU time the completions reported, ns, and how many reported one.
    pub gpu_ns: f64,
    pub gpu_frames: u64,
    /// The longest one, ns.
    pub gpu_max_ns: f64,
    /// The stream's first ones, ns.
    pub gpu_first: [f64; 6],
    pub calls: Calls,
}

impl Counters {
    pub fn skipped(&self) -> u64 {
        self.skipped_in_flight + self.skipped_no_slot + self.skipped_socket_full
    }
}

/// The counters at one instant.
#[derive(Clone, Copy, Debug)]
struct Mark {
    mono_ns: u64,
    cpu_ns: u64,
    kernel: Option<KernelCounts>,
    counters: Counters,
}

impl Mark {
    fn now<K: CameraKernel>(kernel: &K, counters: &Counters) -> Self {
        Self {
            mono_ns: monotonic_ns(),
            cpu_ns: process_cpu_ns(),
            kernel: kernel.counts(),
            counters: *counters,
        }
    }
}

/// The measuring window: from the first captured frame to the last
/// published one (the start's setup is outside it).
pub struct Window {
    measure: bool,
    start: Option<Mark>,
    end: Option<Mark>,
    /// Thread CPU of each wake, ns (`--measure-cpu`).
    per_wake: Vec<u64>,
}

impl Window {
    pub fn new(measure: bool) -> Self {
        Self {
            measure,
            start: None,
            end: None,
            per_wake: if measure {
                Vec::with_capacity(1 << 14)
            } else {
                Vec::new()
            },
        }
    }

    /// At a wake's start: the thread's CPU time, when measuring.
    pub fn wake_start(&self) -> Option<u64> {
        self.measure.then(thread_cpu_ns)
    }

    /// At a wake's end.
    pub fn wake_end(&mut self, start: Option<u64>) {
        if let Some(start) = start {
            if self.per_wake.len() < self.per_wake.capacity() {
                self.per_wake.push(thread_cpu_ns().saturating_sub(start));
            }
        }
    }

    pub fn captured<K: CameraKernel>(&mut self, kernel: &K, counters: &Counters) {
        if self.start.is_none() {
            self.start = Some(Mark::now(kernel, counters));
        }
    }

    pub fn published<K: CameraKernel>(&mut self, kernel: &K, counters: &Counters) {
        if self.start.is_some() {
            self.end = Some(Mark::now(kernel, counters));
        }
    }
}

/// The stream's lines at its end: its counters, then N6's measures.
pub fn report(
    name: &str,
    counters: &Counters,
    window: &Window,
    ledger: &LedgerSnapshot,
    lane: CaptureLane,
) {
    eprintln!(
        "camera stream {name}: {} captured, {} frames ready, {} outputs skipped (GPU busy {}, no free slot {}, socket full {}), {} buffer errors, {} reruns; lane {}; GPU ledger: {} dma-buf imports, {} host imports, {} frame copies",
        counters.captured,
        counters.published,
        counters.skipped(),
        counters.skipped_in_flight,
        counters.skipped_no_slot,
        counters.skipped_socket_full,
        counters.buffer_errors,
        counters.reruns,
        lane.name(),
        ledger.imported_dma_buf_allocations,
        ledger.imported_host_allocations,
        ledger.frame_copies
    );
    let (Some(start), Some(end)) = (window.start, window.end) else {
        eprintln!("N6 PRINT {name}: no frame published, nothing measured");
        return;
    };
    let frames = end
        .counters
        .published
        .saturating_sub(start.counters.published);
    if frames == 0 {
        eprintln!("N6 PRINT {name}: one frame published, nothing measured");
        return;
    }
    let per_frame = |value: u64| value as f64 / frames as f64;
    let (paint_ns, epoll_waits, capture_calls) = match (start.kernel, end.kernel) {
        (Some(a), Some(b)) => (
            b.paint_ns.saturating_sub(a.paint_ns),
            Some(b.epoll_waits.saturating_sub(a.epoll_waits)),
            Some(b.capture_calls.saturating_sub(a.capture_calls)),
        ),
        _ => (0, None, None),
    };
    let cpu_ns = end.cpu_ns.saturating_sub(start.cpu_ns);
    let own_cpu_ns = cpu_ns.saturating_sub(paint_ns);
    let wakes = end.counters.wakes.saturating_sub(start.counters.wakes);
    let w1 = end.counters.w1.saturating_sub(start.counters.w1);
    let w2 = end.counters.w2.saturating_sub(start.counters.w2);
    let calls = Calls {
        sends: end.counters.calls.sends - start.counters.calls.sends,
        recvs: end.counters.calls.recvs - start.counters.calls.recvs,
        epoll_ctl: end.counters.calls.epoll_ctl - start.counters.calls.epoll_ctl,
        sync_reads: end.counters.calls.sync_reads - start.counters.calls.sync_reads,
        set_controls: end.counters.calls.set_controls - start.counters.calls.set_controls,
    };
    let counted = calls.total() + epoll_waits.unwrap_or(0) + capture_calls.unwrap_or(0);
    let per_wake = |value: u64| {
        if wakes == 0 {
            0.0
        } else {
            value as f64 / wakes as f64
        }
    };
    let gpu_ms = if counters.gpu_frames == 0 {
        "none reported".to_owned()
    } else {
        format!(
            "{:.3} ms (longest {:.3} ms; the first ones {})",
            counters.gpu_ns / counters.gpu_frames as f64 / 1e6,
            counters.gpu_max_ns / 1e6,
            counters
                .gpu_first
                .iter()
                .take(counters.gpu_frames as usize)
                .map(|ns| format!("{:.1}", ns / 1e6))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    let p99 = if window.per_wake.is_empty() {
        "not measured (no --measure-cpu)".to_owned()
    } else {
        let mut sorted = window.per_wake.clone();
        sorted.sort_unstable();
        let at = (sorted.len() * 99).div_ceil(100).saturating_sub(1);
        format!(
            "{:.3} ms over {} wakes",
            sorted[at.min(sorted.len() - 1)] as f64 / 1e6,
            sorted.len()
        )
    };
    eprintln!(
        "N6 PRINT {name}: {frames} frames over {:.2} s; CPU per frame {:.3} ms (process CPU {:.3} ms minus the fake's paint {:.3} ms); loop wakes per frame {:.2} ({wakes} wakes: {w1} with a capture, {w2} with a GPU completion); epoll_wait per frame {}; counted system calls per wake {:.2} ({counted} in all: capture calls {}, epoll_wait {}, sendmsg {}, recvmsg {}, epoll_ctl {}, sync_file reads {} x2, S_EXT_CTRLS {}; Mesa's submit ioctls not counted); GPU per frame {gpu_ms}; p99 CPU per wake {p99}",
        (end.mono_ns - start.mono_ns) as f64 / 1e9,
        per_frame(own_cpu_ns) / 1e6,
        per_frame(cpu_ns) / 1e6,
        per_frame(paint_ns) / 1e6,
        per_frame(wakes),
        epoll_waits.map_or("not counted".to_owned(), |n| format!("{:.2}", per_frame(n))),
        per_wake(counted),
        capture_calls.map_or("not counted".to_owned(), |n| n.to_string()),
        epoll_waits.map_or("not counted".to_owned(), |n| n.to_string()),
        calls.sends,
        calls.recvs,
        calls.epoll_ctl,
        calls.sync_reads,
        calls.set_controls
    );
}
