//! The V4L2 stream of one start: its buffers by lane ([`Lane`]: MMAP
//! exported once, DMABUF queued by fd, or MMAP mapped once), frame-start
//! events, and the per-frame path of section 3 of the capture spec.
//!
//! The daemon owns the loop: it waits, then hands each ready source to
//! [`Stream::on_ready`], which reports what happened in [`Outcomes`]. The
//! buffer of frame n is dequeued on the start-of-frame wake of frame n + 1
//! (D2); when it is not done yet (a late buffer, or a frame the ISYS
//! dropped), the capture node is armed once (EPOLLONESHOT) and the next done
//! buffer is dequeued on its own wake. A captured slot goes to the GPU and
//! comes back through [`Stream::release`], which queues it again.
//!
//! Teardown, in order: unsubscribe, STREAMOFF (on a stop), then once every
//! slot is back, [`Stream::close`]: exports and mappings dropped,
//! REQBUFS(0), the imported fds closed, the nodes closed. After a device is gone (ENODEV, HUP), only closes.
//!
//! Nothing on the frame path allocates.

use std::os::fd::{AsFd, OwnedFd};

use hyprnux_camera_stack_uapi::video::{
    BUF_CAP_SUPPORTS_ORPHANED_BUFS, BUF_FLAG_ERROR, BUF_FLAG_TIMESTAMP_MASK,
    BUF_FLAG_TIMESTAMP_MONOTONIC, BUF_FLAG_TSTAMP_SRC_MASK, BUF_FLAG_TSTAMP_SRC_SOE,
};

use hyprnux_camera_stack_sensor::ledger::ControlBatch;

use crate::controls::{self, DriverLimits};
use crate::events::{find_sync_source, FrameStarts, SyncSource};
use crate::graph::{Opened, Path};
use crate::kernel::{Done, Errno, Kernel, KernelError, Memory, Op, Ready, Timestamp};
use crate::trace::Trace;

/// Raw buffers per stream at most (the platform file allows 3..=6).
pub const MAX_SLOTS: usize = 6;
/// Outcomes one ready source can give at most; more are counted, not kept.
pub const MAX_OUTCOMES: usize = 16;

/// How the GPU reaches the raw buffers (F18). The daemon picks the lane at
/// start; the frame path is the same for all three.
#[derive(Debug, Default)]
pub enum Lane {
    /// L0a: MMAP buffers, each exported once, read-only.
    #[default]
    Export,
    /// L0b: DMABUF buffers the GPU exported; slot i is always queued with
    /// fd i, which the stream owns until it closes.
    Import([Option<OwnedFd>; MAX_SLOTS]),
    /// L0c and L1: MMAP buffers, each mapped read-only once; the daemon
    /// reads a slot's mapping while the slot is out.
    Map,
}

/// What a stream start needs besides the configured graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamConfig {
    /// Raw buffers (the platform file's `raw_buffers`, 3..=6).
    pub buffers: u32,
    /// The readout, height × line time: an end-of-frame timestamp minus this
    /// is the start of frame (D12).
    pub readout_ns: u64,
    /// The frame period at start (refined from the events).
    pub period_ns: u64,
    /// The tokens the stream's sources are watched with.
    pub events_token: u64,
    pub capture_token: u64,
    /// The warm-start controls, written once before STREAMON (F22); an
    /// empty batch writes nothing.
    pub warm: ControlBatch,
    /// When no sub-device emits frame_sync, stream anyway: each dequeued
    /// buffer gives its frame's start (F15; the scheduler's window opens at
    /// dequeue). Otherwise such a start is refused.
    pub fallback: bool,
}

/// What a buffer flagged end-of-frame (`V4L2_BUF_FLAG_TSTAMP_SRC_EOF`)
/// stamps: decided once, at the first such buffer whose frame's start the
/// events give (FACTS-GRAPH 3c: the IPU6 flags EOF and stamps the start).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stamps {
    /// No buffer compared yet: taken as end of frame.
    Undecided,
    /// Nearer its frame's start than its end (`diff_ns`: stamp minus
    /// start): the stamp is the start, no readout taken off.
    StartOfFrame { diff_ns: i64 },
    /// Nearer the end: the end of frame, back by the readout.
    EndOfFrame { diff_ns: i64 },
}

impl Stamps {
    /// The nearer of the two readings wins: a start stamp lies within half
    /// a readout of its frame's start. On the real IPU6 the first buffer
    /// after STREAMON stamped 0.22 ms and 1.17 ms before its FRAME_SYNC
    /// (2026-11-19 takes r1, r2), the later ones 0.03..0.32 ms; an end
    /// stamp lies a whole readout (30.464 ms) after.
    fn decide(&mut self, starts: &FrameStarts, done: &Done, readout_ns: u64) {
        if *self != Stamps::Undecided {
            return;
        }
        let Some(start) = starts.start_of(done.sequence) else {
            return;
        };
        let stamp = done.timestamp_ns;
        let diff_ns = if stamp >= start.ns() {
            i64::try_from(stamp - start.ns()).unwrap_or(i64::MAX)
        } else {
            i64::try_from(start.ns() - stamp).map_or(i64::MIN, |d| -d)
        };
        *self = if diff_ns.unsigned_abs() < readout_ns / 2 {
            Stamps::StartOfFrame { diff_ns }
        } else {
            Stamps::EndOfFrame { diff_ns }
        };
    }
}

/// Why a stream stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum StopReason {
    /// The daemon asked.
    #[error("stopped")]
    Asked,
    /// A queue error or a refused call.
    #[error("stream error: {0}")]
    Error(KernelError),
    /// A node went away (ENODEV, HUP, or ERR on a sub-device).
    #[error("device gone")]
    DeviceGone,
    /// The buffers carry no CLOCK_MONOTONIC timestamps (their flags).
    #[error("buffer timestamps are not V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC (flags {flags:#x})")]
    Timestamps { flags: u32 },
}

/// One thing a ready source gave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// A frame started: its time and the event's frame sequence.
    StartOfFrame { ts: Timestamp, frame: u32 },
    /// A buffer for the GPU: give the slot back with [`Stream::release`].
    /// Its timestamp is the start of frame (D12).
    Captured { slot: usize, done: Done },
    /// A buffer in error or short, queued again at once: it has a time for
    /// the frame clock but no statistics.
    BufferError { done: Done },
    /// The stream stopped; finish with [`Stream::close`] once every slot is
    /// back.
    Stopped(StopReason),
}

/// The outcomes of one ready source, in order. A fixed array.
#[derive(Debug, Clone)]
pub struct Outcomes {
    items: [Option<Outcome>; MAX_OUTCOMES],
    len: usize,
    overflow: u64,
}

impl Default for Outcomes {
    fn default() -> Self {
        Self {
            items: [None; MAX_OUTCOMES],
            len: 0,
            overflow: 0,
        }
    }
}

impl Outcomes {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    fn push(&mut self, outcome: Outcome) {
        match self.items.get_mut(self.len) {
            Some(slot) => {
                *slot = Some(outcome);
                self.len += 1;
            }
            None => self.overflow += 1,
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = Outcome> + '_ {
        self.items[..self.len].iter().flatten().copied()
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Outcomes dropped because the array was full, since it was made.
    pub const fn overflow(&self) -> u64 {
        self.overflow
    }
}

/// A refused stream start. Built at start only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum StartError {
    #[error(transparent)]
    Kernel(#[from] KernelError),
    #[error("{wanted} raw buffers asked (3..=6), the capture node granted {granted}")]
    Buffers { wanted: u32, granted: u32 },
    #[error("no sub-device of the path emits frame_sync (CSI2, bridge and sensor tried)")]
    NoFrameSync,
    #[error("lane L0b without an fd for slot {slot}")]
    MissingImport { slot: u32 },
}

/// What the stream counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StreamCounters {
    pub starts_of_frame: u64,
    pub captured: u64,
    /// Buffers in error or short, queued again without a GPU pass.
    pub buffer_errors: u64,
    /// Buffers dequeued on a one-shot wake (late, or after a dropped frame).
    pub one_shot_dequeues: u64,
    /// One-shot arms of the capture node.
    pub arms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    /// Owned by the kernel queue.
    Queued,
    /// With the daemon (the GPU) until released.
    Out,
    /// Neither: before the first QBUF, or after STREAMOFF.
    Idle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Everything but STREAMON done ([`Stream::prepare_with`]).
    Prepared,
    Streaming,
    Stopped,
}

/// One running stream. Dropping it closes everything without the ordered
/// teardown; [`Stream::close`] is the ordered way.
pub struct Stream<K: Kernel> {
    opened: Opened<K>,
    capture_entity: u32,
    sensor_entity: u32,
    limits: Option<DriverLimits>,
    /// An unread control's refused call, until taken.
    given_up: Option<(u32, KernelError)>,
    sync: Option<SyncSource>,
    sync_entity: u32,
    config: StreamConfig,
    count: usize,
    caps: u32,
    slots: [Slot; MAX_SLOTS],
    exports: [Option<K::Export>; MAX_SLOTS],
    mappings: [Option<K::Mapping>; MAX_SLOTS],
    imports: [Option<OwnedFd>; MAX_SLOTS],
    memory: Memory,
    starts: FrameStarts,
    /// The start-of-frame time of the buffer dequeued last.
    last_buffer: Option<Timestamp>,
    /// What a buffer flagged end-of-frame stamps (D12).
    stamps: Stamps,
    flags_checked: bool,
    armed: bool,
    requested: bool,
    on: bool,
    gone: bool,
    phase: Phase,
    counters: StreamCounters,
    trace: Trace,
}

impl<K: Kernel> std::fmt::Debug for Stream<K> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stream")
            .field("phase", &self.phase)
            .field("sync", &self.sync)
            .field("slots", &&self.slots[..self.count])
            .field("counters", &self.counters)
            .finish_non_exhaustive()
    }
}

impl<K: Kernel> Stream<K> {
    /// Starts streaming the configured path on lane L0a (F22): REQBUFS,
    /// EXPBUF each, QBUF each, the frame-sync subscription (D7), the event
    /// source armed, STREAMON. A refused start undoes what it did, in order.
    pub fn start(
        kernel: &mut K,
        opened: Opened<K>,
        path: &Path,
        config: StreamConfig,
        trace: Trace,
    ) -> Result<Self, StartError> {
        Self::start_with(kernel, opened, path, config, Lane::Export, trace)
    }

    /// [`Stream::start`] on `lane`: REQBUFS of its memory, then EXPBUF each
    /// (L0a) or a read-only mapping of each (L0c, L1), then QBUF each, by fd
    /// on L0b.
    pub fn start_with(
        kernel: &mut K,
        opened: Opened<K>,
        path: &Path,
        config: StreamConfig,
        lane: Lane,
        trace: Trace,
    ) -> Result<Self, StartError> {
        let mut stream = Self::prepare_with(kernel, opened, path, config, lane, trace)?;
        stream.stream_on(kernel)?;
        Ok(stream)
    }

    /// [`Stream::start_with`] up to STREAMON, which [`Stream::stream_on`]
    /// does: the caller builds what the frames need (the GPU imports of the
    /// exports, the passes) before the sensor runs, so no frame waits for
    /// it. [`Stream::close`] undoes a prepared stream, in order.
    pub fn prepare_with(
        kernel: &mut K,
        opened: Opened<K>,
        path: &Path,
        config: StreamConfig,
        lane: Lane,
        trace: Trace,
    ) -> Result<Self, StartError> {
        let (memory, imports, map) = match lane {
            Lane::Export => (Memory::Mmap, std::array::from_fn(|_| None), false),
            Lane::Import(fds) => (Memory::Dmabuf, fds, false),
            Lane::Map => (Memory::Mmap, std::array::from_fn(|_| None), true),
        };
        let mut stream = Self {
            opened,
            capture_entity: path.capture.entity,
            sensor_entity: path.sensor.entity,
            limits: None,
            given_up: None,
            sync: None,
            sync_entity: 0,
            config,
            count: 0,
            caps: 0,
            slots: [Slot::Idle; MAX_SLOTS],
            exports: std::array::from_fn(|_| None),
            mappings: std::array::from_fn(|_| None),
            imports,
            memory,
            starts: FrameStarts::new(config.period_ns),
            last_buffer: None,
            stamps: Stamps::Undecided,
            flags_checked: false,
            armed: false,
            requested: false,
            on: false,
            gone: false,
            phase: Phase::Stopped,
            counters: StreamCounters::default(),
            trace,
        };
        match stream.begin(kernel, path, map) {
            Ok(()) => {
                stream.phase = Phase::Prepared;
                Ok(stream)
            }
            Err(e) => {
                stream.note(&e);
                stream.halt(kernel);
                stream.free(kernel);
                Err(e)
            }
        }
    }

    /// STREAMON of a prepared stream; a refusal undoes the start, in order
    /// (the stream is then stopped, with nothing left to close). Nothing on
    /// a stream that is not prepared.
    pub fn stream_on(&mut self, kernel: &mut K) -> Result<(), StartError> {
        if self.phase != Phase::Prepared {
            return Ok(());
        }
        let result = kernel.stream(&self.opened.video, true);
        self.trace
            .record(Op::StreamOn, self.capture_entity, 0, &result);
        match result {
            Ok(()) => {
                self.on = true;
                self.phase = Phase::Streaming;
                Ok(())
            }
            Err(e) => {
                let e = StartError::from(e);
                self.note(&e);
                self.halt(kernel);
                self.free(kernel);
                self.phase = Phase::Stopped;
                Err(e)
            }
        }
    }

    fn note(&mut self, e: &StartError) {
        if let StartError::Kernel(k) = e {
            self.gone |= k.errno == Errno::NODEV;
        }
    }

    fn begin(&mut self, kernel: &mut K, path: &Path, map: bool) -> Result<(), StartError> {
        let wanted = self.config.buffers;
        if !(3..=MAX_SLOTS as u32).contains(&wanted) {
            return Err(StartError::Buffers { wanted, granted: 0 });
        }
        if self.memory == Memory::Dmabuf {
            if let Some(slot) = (0..wanted).find(|&i| self.imports[i as usize].is_none()) {
                return Err(StartError::MissingImport { slot });
            }
        }
        let result = kernel.request_buffers(&self.opened.video, wanted, self.memory);
        self.trace
            .record(Op::RequestBuffers, self.capture_entity, wanted, &result);
        let (granted, caps) = result?;
        self.requested = true;
        self.caps = caps;
        if granted != wanted {
            return Err(StartError::Buffers { wanted, granted });
        }
        self.count = granted as usize;
        for index in 0..granted {
            let i = index as usize;
            if map {
                self.mappings[i] = Some(kernel.map_read_only(&self.opened.video, index)?);
            } else if self.memory == Memory::Mmap {
                self.exports[i] = Some(kernel.export_buffer(&self.opened.video, index)?);
            }
        }
        for index in 0..granted {
            self.queue_slot(kernel, index)?;
            self.slots[index as usize] = Slot::Queued;
        }
        self.limits = Some(DriverLimits::read(
            kernel,
            &self.opened.sensor,
            self.sensor_entity,
            &mut self.trace,
        )?);
        if !self.config.warm.is_empty() {
            let warm = self.config.warm;
            self.set_controls(kernel, &warm)?;
        }
        match find_sync_source(kernel, &self.opened, path, &mut self.trace)? {
            Some(source) => {
                self.sync = Some(source);
                self.sync_entity = source.entity(path);
                kernel.arm_events(source.subdev(&self.opened), self.config.events_token)?;
            }
            None if self.config.fallback => {
                kernel.arm_capture(&self.opened.video, self.config.capture_token)?;
                self.armed = true;
                self.counters.arms += 1;
            }
            None => return Err(StartError::NoFrameSync),
        }
        Ok(())
    }

    /// Writes `batch` to the sensor, inline (D3): one S_EXT_CTRLS, traced.
    /// A refusal carries the kernel's `error_idx` ([`KernelError::controls`];
    /// `written()` says which controls the driver wrote, D11); ENODEV marks
    /// the device gone. A control the driver lacks ([`DriverLimits`]) is
    /// left out of the call, and nothing is called when none is left; a
    /// refusal of a call that left one out says nothing of what was
    /// written (its `error_idx` no longer matches the batch).
    ///
    /// A control the driver did not answer at start ([`controls::Unread`])
    /// goes in a second call of its own, after the others: V4L2 writes a
    /// call all or nothing, so its refusal never holds the others back. A
    /// refusal of that call (but ENODEV) is not the batch's: the control is
    /// no longer written in this stream, and [`Stream::take_given_up`]
    /// gives the refusal once.
    pub fn set_controls(
        &mut self,
        kernel: &mut K,
        batch: &ControlBatch,
    ) -> Result<(), KernelError> {
        let mut encoded = controls::encode(batch, self.opened.format.height);
        let limits = self.limits;
        let left_out = match &limits {
            Some(limits) => encoded.retain(|c| limits.has(c.id())),
            None => 0,
        };
        let unread = |id: u32| limits.is_some_and(|l| l.unread.of(id).is_some());
        let mut alone = encoded;
        alone.retain(|c| unread(c.id()));
        let split = encoded.retain(|c| !unread(c.id()));
        let result = self.write(kernel, &mut encoded, left_out + split > 0);
        if result.is_err() || alone.is_empty() {
            return result;
        }
        match self.write(kernel, &mut alone, true) {
            Err(e) if e.errno == Errno::NODEV => Err(e),
            Err(e) => {
                if let Some(limits) = self.limits.as_mut() {
                    for c in alone.as_slice() {
                        limits.give_up(c.id());
                    }
                }
                if self.given_up.is_none() {
                    let id = alone.as_slice().first().map_or(0, |c| c.id());
                    self.given_up = Some((id, e));
                }
                result
            }
            Ok(()) => result,
        }
    }

    /// One S_EXT_CTRLS of `encoded`, traced; nothing when it is empty.
    /// `partial`: the batch lost controls on the way, so a refusal says
    /// nothing of what was written.
    fn write(
        &mut self,
        kernel: &mut K,
        encoded: &mut controls::Encoded,
        partial: bool,
    ) -> Result<(), KernelError> {
        if encoded.is_empty() {
            return Ok(());
        }
        let mut result = kernel.set_controls(&self.opened.sensor, encoded.as_mut_slice());
        if partial {
            result = result.map_err(|mut e| {
                e.controls = None;
                e
            });
        }
        // The cast is exact: at most 4 controls.
        let count = encoded.len() as u32;
        self.trace
            .record(Op::SetControls, self.sensor_entity, count, &result);
        self.gone |= result.is_err_and(|e| e.errno == Errno::NODEV);
        result
    }

    /// The first refusal of an unread control's own call, once: (its id,
    /// the refusal). The control is no longer written in this stream.
    pub fn take_given_up(&mut self) -> Option<(u32, KernelError)> {
        self.given_up.take()
    }

    /// The driver's control ranges, read at start.
    pub const fn driver_limits(&self) -> Option<DriverLimits> {
        self.limits
    }

    /// What the buffers flagged end-of-frame stamp, as the first one with
    /// a start of frame of its sequence showed.
    pub const fn stamps(&self) -> Stamps {
        self.stamps
    }

    /// The sub-device that emits the starts of frame.
    pub const fn sync_source(&self) -> Option<SyncSource> {
        self.sync
    }

    /// The open nodes (the sensor's controls go through `opened().sensor`).
    pub const fn opened(&self) -> &Opened<K> {
        &self.opened
    }

    pub const fn counters(&self) -> StreamCounters {
        self.counters
    }

    pub const fn starts(&self) -> &FrameStarts {
        &self.starts
    }

    /// The readout and frame period of a line time the frame clock
    /// measured, for the stream already running, no restart: the
    /// next end-of-frame stamp is taken back by the new readout. The
    /// period only seeds the starts of frame until the events have
    /// measured one ([`FrameStarts::seed_period`]).
    pub fn set_timing(&mut self, readout_ns: u64, period_ns: u64) {
        self.config.readout_ns = readout_ns;
        self.config.period_ns = period_ns;
        self.starts.seed_period(period_ns);
    }

    /// The queue's `V4L2_BUF_CAP_*` (REQBUFS).
    pub const fn buffer_caps(&self) -> u32 {
        self.caps
    }

    pub const fn trace(&self) -> &Trace {
        &self.trace
    }

    pub fn trace_mut(&mut self) -> &mut Trace {
        &mut self.trace
    }

    /// The exported buffer of `slot` (the GPU imports each once per start).
    pub fn export(&self, slot: usize) -> Option<&K::Export> {
        self.exports.get(slot).and_then(Option::as_ref)
    }

    /// The read-only mapping of `slot` (lanes L0c and L1), only while the
    /// slot is out: then the bytes are its frame's.
    pub fn mapping(&self, slot: usize) -> Option<&K::Mapping> {
        match self.slots.get(slot) {
            Some(Slot::Out) => self.mappings[slot].as_ref(),
            _ => None,
        }
    }

    /// QBUF of `index`: by its fd on lane L0b, else the MMAP buffer.
    fn queue_slot(&self, kernel: &mut K, index: u32) -> Result<(), KernelError> {
        match self.imports.get(index as usize).and_then(Option::as_ref) {
            Some(fd) => kernel.queue_dmabuf(&self.opened.video, index, fd.as_fd()),
            None => kernel.queue(&self.opened.video, index),
        }
    }

    pub fn streaming(&self) -> bool {
        self.phase == Phase::Streaming
    }

    /// Slots with the daemon (given by `Captured`, not released yet).
    pub fn out(&self) -> usize {
        self.slots.iter().filter(|s| **s == Slot::Out).count()
    }

    /// Slots with the kernel: queued, filling, or filled and not dequeued.
    pub fn queued(&self) -> usize {
        self.slots.iter().filter(|s| **s == Slot::Queued).count()
    }

    /// Handles one ready source of the stream (others are ignored).
    pub fn on_ready(&mut self, kernel: &mut K, ready: Ready, out: &mut Outcomes) {
        if self.phase != Phase::Streaming {
            return;
        }
        let events = ready.token == self.config.events_token;
        let capture = ready.token == self.config.capture_token;
        if !events && !capture {
            return;
        }
        if ready.hang_up || (events && ready.error) {
            self.gone = true;
            return self.stop_with(kernel, StopReason::DeviceGone, out);
        }
        if capture && ready.error {
            let e = KernelError::new(Op::Wait, Errno::IO);
            return self.stop_with(kernel, StopReason::Error(e), out);
        }
        if events {
            self.drain_events(kernel, out);
            if self.phase == Phase::Streaming {
                self.catch_up(kernel, out);
            }
        } else if self.sync.is_none() {
            // Without frame_sync: every done buffer, then armed again.
            self.armed = false;
            while self.phase == Phase::Streaming {
                match kernel.dequeue(&self.opened.video) {
                    Ok(Some(done)) => self.take(kernel, done, out),
                    Ok(None) => return self.arm(kernel, out),
                    Err(e) => return self.fail(kernel, e, out),
                }
            }
        } else {
            self.armed = false;
            match kernel.dequeue(&self.opened.video) {
                Ok(Some(done)) => {
                    self.counters.one_shot_dequeues += 1;
                    self.take(kernel, done, out);
                }
                Ok(None) => {
                    if self.starts.behind(self.last_buffer) {
                        self.arm(kernel, out);
                    }
                }
                Err(e) => self.fail(kernel, e, out),
            }
        }
    }

    /// DQEVENT, again only while the kernel says more are pending.
    fn drain_events(&mut self, kernel: &mut K, out: &mut Outcomes) {
        let Some(source) = self.sync else { return };
        loop {
            match kernel.dequeue_event(source.subdev(&self.opened)) {
                Ok(Some(event)) => {
                    let ts = self.starts.on_event(&event);
                    self.counters.starts_of_frame += 1;
                    out.push(Outcome::StartOfFrame {
                        ts,
                        frame: event.frame_sequence,
                    });
                    if event.pending == 0 {
                        return;
                    }
                }
                Ok(None) => return,
                Err(e) => return self.fail(kernel, e, out),
            }
        }
    }

    /// Dequeues until the buffer of the frame before the latest start is in
    /// hand; arms the capture node once when it is not done yet.
    fn catch_up(&mut self, kernel: &mut K, out: &mut Outcomes) {
        while self.phase == Phase::Streaming && self.starts.behind(self.last_buffer) {
            match kernel.dequeue(&self.opened.video) {
                Ok(Some(done)) => self.take(kernel, done, out),
                Ok(None) => return self.arm(kernel, out),
                Err(e) => return self.fail(kernel, e, out),
            }
        }
    }

    fn arm(&mut self, kernel: &mut K, out: &mut Outcomes) {
        if self.armed {
            return;
        }
        match kernel.arm_capture(&self.opened.video, self.config.capture_token) {
            Ok(()) => {
                self.armed = true;
                self.counters.arms += 1;
            }
            Err(e) => self.fail(kernel, e, out),
        }
    }

    /// One dequeued buffer: checked, then handed out or queued again.
    fn take(&mut self, kernel: &mut K, done: Done, out: &mut Outcomes) {
        if !self.flags_checked {
            if done.flags & BUF_FLAG_TIMESTAMP_MASK != BUF_FLAG_TIMESTAMP_MONOTONIC {
                self.slot_back(done.index);
                let reason = StopReason::Timestamps { flags: done.flags };
                return self.stop_with(kernel, reason, out);
            }
            self.flags_checked = true;
        }
        let index = done.index as usize;
        if index >= self.count || self.slots[index] != Slot::Queued {
            let e = KernelError::new(Op::Dequeue, Errno::INVAL);
            return self.stop_with(kernel, StopReason::Error(e), out);
        }
        let mut done = done;
        if done.flags & BUF_FLAG_TSTAMP_SRC_MASK != BUF_FLAG_TSTAMP_SRC_SOE {
            self.stamps
                .decide(&self.starts, &done, self.config.readout_ns);
            if !matches!(self.stamps, Stamps::StartOfFrame { .. }) {
                // End-of-frame time (D12): back by the readout.
                done.timestamp_ns = done.timestamp_ns.saturating_sub(self.config.readout_ns);
            }
        }
        self.last_buffer = Some(Timestamp::from_ns(done.timestamp_ns));
        if self.sync.is_none() {
            // The buffer's start of frame stands for the missing event.
            self.counters.starts_of_frame += 1;
            out.push(Outcome::StartOfFrame {
                ts: Timestamp::from_ns(done.timestamp_ns),
                frame: done.sequence,
            });
        }
        let format = &self.opened.format;
        let image = u64::from(format.bytesperline) * u64::from(format.height);
        if done.flags & BUF_FLAG_ERROR != 0 || u64::from(done.bytesused) < image {
            self.counters.buffer_errors += 1;
            match self.queue_slot(kernel, done.index) {
                Ok(()) => out.push(Outcome::BufferError { done }),
                Err(e) => {
                    self.slots[index] = Slot::Idle;
                    self.fail(kernel, e, out);
                }
            }
            return;
        }
        self.slots[index] = Slot::Out;
        self.counters.captured += 1;
        out.push(Outcome::Captured { slot: index, done });
    }

    /// A dequeued buffer that is not handed out: the kernel no longer owns
    /// it.
    fn slot_back(&mut self, index: u32) {
        if let Some(slot) = self.slots.get_mut(index as usize) {
            *slot = Slot::Idle;
        }
    }

    /// The GPU is done with `slot`: queued again while streaming.
    pub fn release(&mut self, kernel: &mut K, slot: usize, out: &mut Outcomes) {
        if slot >= self.count || self.slots[slot] != Slot::Out {
            return;
        }
        if self.phase != Phase::Streaming {
            self.slots[slot] = Slot::Idle;
            return;
        }
        // The cast is exact: slot < MAX_SLOTS.
        match self.queue_slot(kernel, slot as u32) {
            Ok(()) => self.slots[slot] = Slot::Queued,
            Err(e) => {
                self.slots[slot] = Slot::Idle;
                self.fail(kernel, e, out);
            }
        }
    }

    /// The daemon stops the stream (suspend, last client gone).
    pub fn stop(&mut self, kernel: &mut K, out: &mut Outcomes) {
        if self.phase == Phase::Streaming {
            self.stop_with(kernel, StopReason::Asked, out);
        }
    }

    fn fail(&mut self, kernel: &mut K, e: KernelError, out: &mut Outcomes) {
        let reason = if e.errno == Errno::NODEV {
            self.gone = true;
            StopReason::DeviceGone
        } else {
            StopReason::Error(e)
        };
        self.stop_with(kernel, reason, out);
    }

    fn stop_with(&mut self, kernel: &mut K, reason: StopReason, out: &mut Outcomes) {
        self.halt(kernel);
        self.phase = Phase::Stopped;
        out.push(Outcome::Stopped(reason));
    }

    /// Unsubscribe, then STREAMOFF (which takes every queued buffer back);
    /// nothing once the device is gone.
    fn halt(&mut self, kernel: &mut K) {
        self.armed = false;
        if let Some(source) = self.sync.take() {
            if !self.gone {
                let result = kernel.unsubscribe_frame_sync(source.subdev(&self.opened));
                self.trace
                    .record(Op::Unsubscribe, self.sync_entity, 0, &result);
                self.gone |= result.is_err_and(|e| e.errno == Errno::NODEV);
            }
        }
        if self.on {
            self.on = false;
            if !self.gone {
                let result = kernel.stream(&self.opened.video, false);
                self.trace
                    .record(Op::StreamOff, self.capture_entity, 0, &result);
                self.gone |= result.is_err_and(|e| e.errno == Errno::NODEV);
            }
        }
        for slot in &mut self.slots {
            if *slot == Slot::Queued {
                *slot = Slot::Idle;
            }
        }
    }

    /// Exports and mappings dropped, then REQBUFS(0): none outlives the
    /// buffers (without ORPHANED_BUFS the kernel would refuse with EBUSY);
    /// then the imported fds closed.
    fn free(&mut self, kernel: &mut K) {
        for export in &mut self.exports {
            drop(export.take());
        }
        for mapping in &mut self.mappings {
            drop(mapping.take());
        }
        if self.requested {
            self.requested = false;
            if !self.gone {
                let result = kernel.request_buffers(&self.opened.video, 0, self.memory);
                self.trace
                    .record(Op::RequestBuffers, self.capture_entity, 0, &result);
            }
        }
        for fd in &mut self.imports {
            drop(fd.take());
        }
    }

    /// Ends a stopped (or prepared, never started) stream once every slot
    /// is back from the GPU: the frame-sync subscription dropped, exports
    /// dropped, buffers freed, the nodes closed. Gives the stream back when
    /// it still streams or a slot is still out (a caller's mistake, hence
    /// the box). Returns the trace.
    pub fn close(mut self, kernel: &mut K) -> Result<Trace, Box<Self>> {
        if self.phase == Phase::Streaming || self.out() > 0 {
            return Err(Box::new(self));
        }
        // A stopped stream is halted already: nothing more is done.
        self.halt(kernel);
        self.free(kernel);
        let trace = std::mem::take(&mut self.trace);
        drop(self);
        Ok(trace)
    }

    /// Whether the queue keeps exported buffers alive after REQBUFS(0).
    pub const fn orphaned_buffers(&self) -> bool {
        self.caps & BUF_CAP_SUPPORTS_ORPHANED_BUFS != 0
    }
}

#[cfg(test)]
mod stamp_tests {
    use super::*;
    use crate::kernel::FrameSync;

    fn done(sequence: u32, timestamp_ns: u64) -> Done {
        Done {
            index: 0,
            flags: 0,
            bytesused: 0,
            sequence,
            timestamp_ns,
        }
    }

    #[test]
    fn the_nearer_reading_wins() {
        const READOUT: u64 = 30_464_000;
        let mut starts = FrameStarts::new(35_000_000);
        starts.on_event(&FrameSync {
            frame_sequence: 0,
            sequence: 0,
            pending: 0,
            timestamp_ns: 1_000_000_000,
            id: 0,
        });
        // The first IPU6 buffer of take r2: 1.17 ms before its start.
        for (stamp, start) in [
            (998_825_622, true),
            (1_000_220_000, true),
            (1_030_464_000, false),
        ] {
            let mut rule = Stamps::Undecided;
            rule.decide(&starts, &done(0, stamp), READOUT);
            assert_eq!(
                matches!(rule, Stamps::StartOfFrame { .. }),
                start,
                "{stamp}: {rule:?}"
            );
        }
        // A frame the events do not reach yet stays undecided.
        let mut rule = Stamps::Undecided;
        rule.decide(&starts, &done(1, 1_035_000_000), READOUT);
        assert_eq!(rule, Stamps::Undecided);
    }
}
