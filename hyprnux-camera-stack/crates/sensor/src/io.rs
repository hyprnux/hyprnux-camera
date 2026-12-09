//! What drives a sensor: the daemon implements [`SensorIo`] over V4L2
//! (frame_sync events, DQBUF and the GPU statistics, the control worker's
//! VIDIOC_S_EXT_CTRLS); [`crate::sim::SimSensor`] implements it without a
//! camera. [`drive`] is the per-event step both run.

use crate::ledger::{Applied, CallSpan, ControlBatch};
use crate::scheduler::{FrameView, SensorControl};
use crate::stats::FrameStats;
use crate::units::{GainCode, Timestamp};

/// What happened next on the sensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensorEvent {
    /// A frame started (frame_sync): its write window opens.
    StartOfFrame(Timestamp),
    /// A frame's buffer and statistics: its start-of-frame timestamp; the
    /// statistics are in the buffer given to [`SensorIo::next_event`]. It
    /// may come before or after the next [`SensorEvent::StartOfFrame`].
    Frame(Timestamp),
    /// The control call submitted last has ended.
    CallDone(CallSpan),
    /// The control call submitted last was refused by the driver (any
    /// errno), having written what [`Applied`] says.
    CallFailed(CallSpan, Applied),
    /// The stream ended.
    End,
}

/// A sensor stream.
pub trait SensorIo {
    type Error: std::error::Error;

    /// Waits for the next event; a [`SensorEvent::Frame`] writes its
    /// statistics into `stats`.
    fn next_event(&mut self, stats: &mut FrameStats) -> Result<SensorEvent, Self::Error>;

    /// The time now, on the clock of the timestamps.
    fn now(&self) -> Timestamp;

    /// Starts one control call; at most one runs at a time.
    fn submit(&mut self, batch: ControlBatch) -> Result<(), Self::Error>;
}

/// What the 3A asks for after a frame: the controls it wants from now on,
/// in the sensor's raw units (clamped to the sensor file by
/// [`SensorControl::request`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Request {
    pub frame_length: u32,
    pub exposure: u32,
    pub analogue_gain: u32,
}

/// The 3A as [`drive`] sees it.
pub trait Controller {
    /// One frame's statistics and the controls it was taken with; `None`
    /// keeps the current request.
    fn on_frame(&mut self, frame: &FrameView, stats: &FrameStats) -> Option<Request>;

    /// The sensor's digital gain code it wants from now on, asked after
    /// each frame ([`SensorControl::set_digital_gain`]); `None` keeps the
    /// code in force.
    fn digital_gain(&self) -> Option<GainCode> {
        None
    }
}

/// What [`drive`] did with one event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// A window opened; the call submitted in it, if any.
    StartOfFrame(Option<ControlBatch>),
    /// A frame was landed (`None`: refused by the clock).
    Frame(Option<FrameView>),
    /// A call ended; the call submitted right after it, if any.
    CallDone(Option<ControlBatch>),
    End,
}

/// Takes one event from `io` through `control` and `controller`.
pub fn drive<I: SensorIo, C: Controller>(
    io: &mut I,
    control: &mut SensorControl,
    controller: &mut C,
    stats: &mut FrameStats,
) -> Result<Step, I::Error> {
    Ok(match io.next_event(stats)? {
        SensorEvent::StartOfFrame(sof) => {
            let batch = control.on_start_of_frame(sof, io.now());
            if let Some(b) = batch {
                io.submit(b)?;
            }
            Step::StartOfFrame(batch)
        }
        SensorEvent::Frame(ts) => {
            let view = control.on_frame(ts);
            if let Some(request) = view.and_then(|v| controller.on_frame(&v, stats)) {
                control.request(request);
            }
            if let Some(code) = controller.digital_gain() {
                control.set_digital_gain(code);
            }
            // A window that opened before this frame landed writes now (the
            // call shows in the ledger, not in the step).
            if let Some(b) = control.on_request_ready(io.now()) {
                io.submit(b)?;
            }
            Step::Frame(view)
        }
        SensorEvent::CallDone(span) => {
            let batch = control.on_call_done(span, io.now());
            if let Some(b) = batch {
                io.submit(b)?;
            }
            Step::CallDone(batch)
        }
        SensorEvent::CallFailed(span, applied) => {
            // What it may not have written goes again at the next window.
            control.on_call_failed(span, applied);
            Step::CallDone(None)
        }
        SensorEvent::End => Step::End,
    })
}
