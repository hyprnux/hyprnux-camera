//! [`CaptureIo`]: -sensor's [`SensorIo`] over a [`Stream`] on the fake
//! kernel and the GPU stand-in, so `sensor::drive` runs the whole path
//! (graph, stream, events, controls, ledger) against the simulator.
//!
//! The loop is the daemon's in miniature: a start of frame goes out as it
//! is read; a captured buffer goes to the stand-in, and its frame (with the
//! statistics the simulator wrote into that slot) goes out when the
//! stand-in completes, then the slot is queued again. A control call runs
//! inline (D3); its end goes out before anything read after it. Nothing
//! here allocates.

use hyprnux_camera_stack_sensor::ledger::{Applied, CallSpan, ControlBatch, ControlState};
use hyprnux_camera_stack_sensor::{FrameStats, SensorEvent, SensorIo};

use super::{FakeKernel, GPU_TOKEN};
use crate::kernel::{Errno, Kernel, KernelError, Ready, Timestamp};
use crate::stream::{Outcome, Outcomes, StopReason, Stream, MAX_SLOTS};

/// Events read but not yet handed out, at most.
const PENDING: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pending {
    Start(Timestamp),
    /// The stand-in completed this slot.
    Frame(usize),
}

/// What the loop counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IoCounters {
    /// Control calls made (S_EXT_CTRLS after the first start of frame).
    pub calls: u64,
    /// Calls the driver refused.
    pub failed_calls: u64,
    /// Calls started later than D = half the period after the start of
    /// frame handed out last.
    pub starts_after_d: u64,
    /// The latest call start after its start of frame, ns.
    pub max_start_offset_ns: u64,
    /// The most calls between two starts of frame.
    pub max_calls_per_frame: u64,
    /// Buffers in error or short (no frame handed out).
    pub buffer_errors: u64,
    /// Events lost because the pending ring was full.
    pub overflow: u64,
}

/// The sensor stream of a capture [`Stream`] on the fake kernel.
#[derive(Debug)]
pub struct CaptureIo {
    kernel: FakeKernel,
    stream: Stream<FakeKernel>,
    gpu_ns: u64,
    ready: [Ready; 8],
    out: Outcomes,
    pending: [Option<Pending>; PENDING],
    head: usize,
    len: usize,
    /// Per slot, the start-of-frame time of its buffer.
    slot_ts: [Timestamp; MAX_SLOTS],
    call: Option<SensorEvent>,
    stopped: Option<StopReason>,
    last_sof: Option<Timestamp>,
    calls_this_frame: u64,
    last_truth: Option<(u64, ControlState)>,
    counters: IoCounters,
}

impl CaptureIo {
    /// Drives `stream` (started on `kernel`) with a stand-in pass of
    /// `gpu_ns` per buffer.
    pub fn new(kernel: FakeKernel, stream: Stream<FakeKernel>, gpu_ns: u64) -> Self {
        Self {
            kernel,
            stream,
            gpu_ns,
            ready: [Ready::default(); 8],
            out: Outcomes::new(),
            pending: [None; PENDING],
            head: 0,
            len: 0,
            slot_ts: [Timestamp::from_ns(0); MAX_SLOTS],
            call: None,
            stopped: None,
            last_sof: None,
            calls_this_frame: 0,
            last_truth: None,
            counters: IoCounters::default(),
        }
    }

    pub const fn kernel(&self) -> &FakeKernel {
        &self.kernel
    }

    pub const fn stream(&self) -> &Stream<FakeKernel> {
        &self.stream
    }

    pub fn stream_mut(&mut self) -> &mut Stream<FakeKernel> {
        &mut self.stream
    }

    pub const fn counters(&self) -> IoCounters {
        self.counters
    }

    pub const fn stopped(&self) -> Option<StopReason> {
        self.stopped
    }

    /// The simulator's frame handed out last and its controls (truth).
    pub const fn last_truth(&self) -> Option<(u64, ControlState)> {
        self.last_truth
    }

    /// The kernel and the stream back, for the ordered stop.
    pub fn into_parts(self) -> (FakeKernel, Stream<FakeKernel>) {
        (self.kernel, self.stream)
    }

    fn push(&mut self, p: Pending) {
        if self.len == PENDING {
            self.counters.overflow += 1;
            return;
        }
        self.pending[(self.head + self.len) % PENDING] = Some(p);
        self.len += 1;
    }

    fn pop(&mut self) -> Option<Pending> {
        if self.len == 0 {
            return None;
        }
        let p = self.pending[self.head].take();
        self.head = (self.head + 1) % PENDING;
        self.len -= 1;
        p
    }

    /// Takes in what the stream reported.
    fn absorb(&mut self) {
        // On the stack: Outcomes is a fixed array.
        let mut out = std::mem::take(&mut self.out);
        for o in out.iter() {
            match o {
                Outcome::StartOfFrame { ts, .. } => self.push(Pending::Start(ts)),
                Outcome::Captured { slot, done } => {
                    self.slot_ts[slot] = Timestamp::from_ns(done.timestamp_ns);
                    self.kernel.gpu_submit(slot, self.gpu_ns);
                }
                Outcome::BufferError { .. } => self.counters.buffer_errors += 1,
                Outcome::Stopped(reason) => self.stopped = Some(reason),
            }
        }
        out.clear();
        self.out = out;
    }
}

impl SensorIo for CaptureIo {
    type Error = KernelError;

    fn next_event(&mut self, stats: &mut FrameStats) -> Result<SensorEvent, KernelError> {
        loop {
            if let Some(e) = self.call.take() {
                return Ok(e);
            }
            match self.pop() {
                Some(Pending::Start(ts)) => {
                    self.last_sof = Some(ts);
                    self.calls_this_frame = 0;
                    return Ok(SensorEvent::StartOfFrame(ts));
                }
                Some(Pending::Frame(slot)) => {
                    // Read before the slot is queued again.
                    self.kernel.take_stats(slot, stats);
                    self.last_truth = self.kernel.buffer_truth(slot);
                    self.stream.release(&mut self.kernel, slot, &mut self.out);
                    self.absorb();
                    return Ok(SensorEvent::Frame(self.slot_ts[slot]));
                }
                None => {}
            }
            if self.stopped.is_some() {
                return Ok(SensorEvent::End);
            }
            let n = self.kernel.wait(&mut self.ready)?;
            if n == 0 {
                return Ok(SensorEvent::End);
            }
            for i in 0..n {
                let r = self.ready[i];
                if r.token == GPU_TOKEN {
                    while let Some(slot) = self.kernel.gpu_done() {
                        self.push(Pending::Frame(slot));
                    }
                } else {
                    self.stream.on_ready(&mut self.kernel, r, &mut self.out);
                    self.absorb();
                }
            }
        }
    }

    fn now(&self) -> Timestamp {
        self.kernel.now()
    }

    fn submit(&mut self, batch: ControlBatch) -> Result<(), KernelError> {
        let start = self.now();
        if let Some(sof) = self.last_sof {
            let offset = start.ns().saturating_sub(sof.ns());
            let d = self.stream.starts().period_ns() / 2;
            self.counters.starts_after_d += u64::from(offset > d);
            self.counters.max_start_offset_ns = self.counters.max_start_offset_ns.max(offset);
        }
        self.calls_this_frame += 1;
        self.counters.max_calls_per_frame =
            self.counters.max_calls_per_frame.max(self.calls_this_frame);
        self.counters.calls += 1;
        let result = self.stream.set_controls(&mut self.kernel, &batch);
        let span = CallSpan {
            start,
            end: self.now(),
        };
        self.call = Some(match result {
            Ok(()) => SensorEvent::CallDone(span),
            Err(e) => {
                self.counters.failed_calls += 1;
                if e.errno == Errno::NODEV {
                    self.stopped = Some(StopReason::DeviceGone);
                }
                let applied = e.controls.map_or(Applied::Unknown, |c| c.written());
                SensorEvent::CallFailed(span, applied)
            }
        });
        Ok(())
    }
}
