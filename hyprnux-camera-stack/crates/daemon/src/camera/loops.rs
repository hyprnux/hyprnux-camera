//! The automatic loops inside the daemon (service specification 2.5): the
//! exposure, white-balance and colour loops of the aaa crate, fed by the
//! GPU statistics, writing the sensor through the control scheduler.
//!
//! - **Start**: the loops and the scheduler are built on the sensor file and
//!   the full mode; their first controls are written before STREAMON (the
//!   capture's warm batch). Once the capture runs, the driver's ranges are
//!   read (QUERY_EXT_CTRL, never assumed) and compared with the file; a
//!   driver narrower than the file narrows every request.
//! - **W1** (a start of frame): [`CameraLoops::on_start_of_frame`] opens the
//!   frame's write window; a batch due there is written inline. Each
//!   captured frame gets its tuning before its GPU submit
//!   ([`CameraLoops::tuning_for`]): the white balance and colour matrix in
//!   force, and the digital gain that goes with the controls the ledger
//!   says the frame has, so the frame where new controls land gets their
//!   residual at once.
//! - **W2** (the GPU done): [`CameraLoops::on_frame`] copies the statistics
//!   slot into the loops' [`FrameStats`] (no allocation after the first
//!   frame, but the one line printed when the clock replaces the line
//!   time), lands the frame on the frame clock, runs the loops and gives
//!   the frame's real exposure and gain; it writes nothing. The batch to
//!   write comes from [`CameraLoops::request_ready`], called at the time
//!   of the write (after the FrameReady), which judges the window's
//!   deadline then.
//!
//! [`Proof`] measures N2 and N3 against the paced fake's simulator truth,
//! and the look the frames got (its `LOOK` line).

use std::num::NonZeroU32;

use hyprnux_camera_stack_aaa::ae::Bound;
use hyprnux_camera_stack_aaa::colour::ColourTuning;
use hyprnux_camera_stack_aaa::ladder::Pinned;
use hyprnux_camera_stack_aaa::meter::Metering;
use hyprnux_camera_stack_aaa::{FlashCounter, Loops};
use hyprnux_camera_stack_capture::controls::{
    batch_of, DriverLimits, CID_ANALOGUE_GAIN, CID_EXPOSURE, CID_VBLANK,
};
use hyprnux_camera_stack_capture::kernel::ControlInfo;
use hyprnux_camera_stack_isp::abi::slot_word;
use hyprnux_camera_stack_isp::{FrameControls, Lift, Look, StatsSlot, ToneCurve, Transfer};
use hyprnux_camera_stack_route::{economy_controls_at, Floor, FloorTrack};
use hyprnux_camera_stack_sensor::description::{DigitalGain, Mode};
use hyprnux_camera_stack_sensor::ledger::{
    Applied, CallSpan, Control, ControlBatch, ControlState, ControlWrite,
};
use hyprnux_camera_stack_sensor::settings::CameraSettings;

use super::files::TuningFiles;
use super::line_time::{exposure_cut_note, recalibrated_note};
use hyprnux_camera_stack_sensor::stats::{FrameStats, Zone, HISTOGRAM_BINS, MAX_ROW_PAIRS};
use hyprnux_camera_stack_sensor::units::{FrameIndex, GainCode, LineTime, Rect, Timestamp};
use hyprnux_camera_stack_sensor::{
    Controller, FrameView, Request, SensorControl, SensorDescription,
};

/// Slot flags that keep a frame's statistics from the loops (corrupt,
/// skipped, empty).
const UNUSABLE_FLAGS: u32 = 1 | (1 << 1) | (1 << 3);

/// What a frame is processed with, besides its input.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tuning {
    /// R, Gr, Gb, B.
    pub white_balance: [f32; 4],
    pub digital_gain: f32,
    pub ccm: [[f32; 4]; 3],
    /// The 3A's mid-tone lift, for the tone table.
    pub lift: Lift,
    /// The look of the settings in force: contrast and gamma for the tone
    /// table, saturation for the colour matrix.
    pub look: Look,
    /// The analogue gain the ledger has for the frame (1.0 = the unity
    /// code), times the sensor's digital gain over the driver's default (1
    /// unless `digital-gain = "unity"`): the noise fit is taken at it
    /// (`noise::FrameNoise`).
    pub analogue_gain: f32,
    /// `site-pattern`: the quad field corrects the frame.
    pub site_pattern: bool,
    /// The frame's controls of the settings in force (vibrance,
    /// sharpness, denoise, temporal and its strength).
    pub controls: FrameControls,
    /// The frame's controls of the economy profile
    /// ([`super::look::economy_controls`]) at the detail the gain leaves
    /// ([`CameraLoops::floor`]): the frame carries these in place of
    /// `controls` while the running pass is that profile
    /// ([`super::rebuild::Runs::economy`]).
    pub economy: FrameControls,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            white_balance: [1.0; 4],
            digital_gain: 1.0,
            ccm: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            lift: Lift::NONE,
            look: Look::NEUTRAL,
            analogue_gain: 1.0,
            site_pattern: true,
            controls: FrameControls::default(),
            economy: super::look::economy_controls(&CameraSettings::default()),
        }
    }
}

/// What the loops counted over a stream.
#[derive(Debug, Clone, Copy, Default)]
pub struct LoopCounters {
    /// Frames the clock landed, and those it refused.
    pub landed: u64,
    pub refused: u64,
    /// Frames dropped before the GPU, landed without statistics.
    pub dropped: u64,
    /// Landed frames whose statistics were usable and fed the loops.
    pub fed: u64,
    /// Requests the loops made.
    pub requests: u64,
    /// Control calls written, refused by the driver, and the longest, ns.
    pub calls: u64,
    pub failed: u64,
    pub call_max_ns: u64,
    /// Requests narrowed to the driver's ranges.
    pub narrowed: u64,
    /// Tuning files refused at the stream's start (the files' check, then
    /// the loops').
    pub files_refused: u32,
    /// Times the line time in use was said in the journal: the frame
    /// clock replaced the sensor file's.
    pub line_notes: u64,
}

/// The sensor controls the driver lacks (`QUERY_EXT_CTRL` refused with a
/// permanent answer, [`hyprnux_camera_stack_capture::controls::absent`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Missing {
    pub exposure: bool,
    pub analogue_gain: bool,
    pub vblank: bool,
}

impl Missing {
    /// The controls `limits` says the driver lacks; an unread one (a
    /// passing error) is not missing: it is still written.
    pub const fn of(limits: &DriverLimits) -> Self {
        Self {
            exposure: limits.lacks(CID_EXPOSURE),
            analogue_gain: limits.lacks(CID_ANALOGUE_GAIN),
            vblank: limits.lacks(CID_VBLANK),
        }
    }

    pub const fn any(&self) -> bool {
        self.exposure || self.analogue_gain || self.vblank
    }
}

/// The driver's ranges where they are narrower than the sensor file's.
#[derive(Debug, Clone, Copy)]
struct DriverClamp {
    gain: (u32, u32),
    frame_length: (u32, u32),
    /// Frame length minus the driver's exposure maximum.
    exposure_margin: u32,
}

impl DriverClamp {
    fn apply(&self, request: Request) -> Request {
        let frame_length = request
            .frame_length
            .clamp(self.frame_length.0, self.frame_length.1);
        Request {
            frame_length,
            exposure: request
                .exposure
                .min(frame_length.saturating_sub(self.exposure_margin)),
            analogue_gain: request.analogue_gain.clamp(self.gain.0, self.gain.1),
        }
    }
}

/// The frame W2 landed. The call its request makes is asked for at the
/// write's own time ([`CameraLoops::request_ready`]).
#[derive(Debug, Clone, Copy)]
pub struct Landed {
    pub view: Option<FrameView>,
    /// The frame's real exposure (lines × line time) and total gain.
    pub exposure_ns: u64,
    pub gain_milli: NonZeroU32,
}

/// The loops of one stream and the sensor's control scheduler.
pub struct CameraLoops {
    control: SensorControl,
    loops: Loops,
    mode: Mode,
    stats: Option<Box<FrameStats>>,
    unity: f64,
    /// The sensor's digital gain codes (`digital-gain`).
    digital: DigitalGain,
    /// The driver's digital gain range (`QUERY_EXT_CTRL`), when it has
    /// the control: [`CameraLoops::warm`] then always writes the code.
    digital_range: Option<(i64, i64)>,
    clamp: Option<DriverClamp>,
    /// The newest landed frame and its buffer sequence.
    last_landed: Option<(FrameIndex, u32)>,
    first_sequence: Option<u32>,
    counters: LoopCounters,
    /// The whole-window green level (DN above black) of the last fed
    /// frames, for the end-of-stream line.
    levels: std::collections::VecDeque<f64>,
    /// A settings reload staged and not yet in a frame's tuning.
    reload: Option<Reload>,
    /// The line time last said in the log: the file's at the start, then
    /// each one the frame clock replaced it with.
    noted_line: LineTime,
    /// The clock replaced the line time since the capture was last told
    /// ([`CameraLoops::take_line_timing`]).
    timing_due: bool,
    /// The detail floor the gain of the landed frames imposes, with its
    /// debounce ([`FloorTrack`]).
    floor: FloorTrack,
}

/// A settings reload staged in the loops ([`CameraLoops::stage`]).
#[derive(Debug, Clone, Copy)]
struct Reload {
    /// The buffer sequence landed last when it was staged.
    at: Option<u32>,
    /// The first frame it is staged for.
    from: FrameIndex,
    /// A fed frame at or after `from` landed: the loops took it.
    taken: bool,
}

/// Fed frames the end-of-stream level line covers.
const LEVELS_KEPT: usize = 100;

/// The mean of Gr and Gb over every valid quad of the window, DN above
/// black.
fn green_level(stats: &FrameStats) -> f64 {
    let (mut sum, mut quads) = (0.0, 0.0);
    for zone in stats.zones() {
        let valid = f64::from(zone.valid);
        sum += valid * (zone.mean_dn(1) + zone.mean_dn(2)) / 2.0;
        quads += valid;
    }
    if quads > 0.0 {
        sum / quads
    } else {
        0.0
    }
}

/// The one line that says the driver's line time, (width + HBLANK) /
/// PIXEL_RATE, is not the sensor file's (more than 0.5 % apart); `None` when
/// they agree or the driver did not say. The caller prints it once
/// per stream.
fn line_time_gap_note(limits: &DriverLimits, mode: &Mode) -> Option<String> {
    let gap = limits.line_time_gap(mode)?;
    let (rate, hblank) = (limits.pixel_rate?, limits.hblank?);
    Some(format!(
        "the driver's line time is {:.3} us (({} + {hblank}) pixels at {rate} Hz), the sensor file's {:.3} us ({:+.2} %)",
        gap.driver_ps as f64 / 1e6,
        mode.size().w(),
        gap.file_ps as f64 / 1e6,
        gap.percent()
    ))
}

/// `code` inside the driver's digital gain range `(minimum, maximum)`,
/// noted when it is narrowed; `None` when the range holds no valid code.
fn digital_in(code: GainCode, (minimum, maximum): (i64, i64)) -> Option<GainCode> {
    if minimum > maximum {
        note!("the driver's digital gain range {minimum}..{maximum} is empty: not written");
        return None;
    }
    let inside = i64::from(code.get()).clamp(minimum, maximum);
    let Some(written) = u32::try_from(inside)
        .ok()
        .and_then(|c| GainCode::new(c).ok())
    else {
        note!(
            "the driver's digital gain range {minimum}..{maximum} holds no gain code: not written"
        );
        return None;
    };
    if written != code {
        note!(
            "digital gain code {} outside the driver's {minimum}..{maximum}: {} written",
            code.get(),
            written.get()
        );
    }
    Some(written)
}

impl CameraLoops {
    /// The loops of a stream of `mode` on `sensor`, with the default
    /// settings and no calibration (neutral).
    /// The loops with the stream's tuning files; tuning the loops refuse
    /// (a value outside the sensor file, another sensor's calibration) is
    /// logged and the neutral tuning used.
    pub fn new(
        sensor: &SensorDescription,
        mode: &Mode,
        tuning: TuningFiles,
    ) -> Result<Self, String> {
        let mut files_refused = tuning.refused;
        let loops = match Loops::new(
            sensor,
            mode,
            None,
            None,
            tuning.settings,
            tuning.calibration,
        ) {
            Ok(loops) => loops,
            Err(error) => {
                files_refused += 1;
                note!("tuning refused by the loops ({error}); the neutral tuning");
                Loops::new(sensor, mode, None, None, CameraSettings::default(), None)
                    .map_err(|e| format!("the loops: {e}"))?
            }
        };
        // The settings' digital gain is written before STREAMON with the
        // start controls.
        let control = SensorControl::with_digital_gain(
            sensor,
            mode,
            loops.ae().initial_request(),
            loops.sensor_digital_gain(),
        );
        Ok(Self {
            control,
            loops,
            mode: mode.clone(),
            stats: None,
            unity: f64::from(sensor.analogue_gain().unity().get()),
            digital: *sensor.digital_gain(),
            digital_range: None,
            clamp: None,
            last_landed: None,
            first_sequence: None,
            counters: LoopCounters {
                files_refused,
                ..LoopCounters::default()
            },
            levels: std::collections::VecDeque::with_capacity(LEVELS_KEPT),
            reload: None,
            noted_line: mode.line_time(),
            timing_due: false,
            floor: FloorTrack::new(),
        })
    }

    /// The detail floor the gain imposes on the light path and the economy
    /// profile: moved by the landed frames' gain, a few frames after the
    /// gain crossed a threshold ([`FloorTrack`]).
    pub const fn floor(&self) -> Floor {
        self.floor.floor()
    }

    /// The capture's readout (the frame's rows) and frame period (the
    /// shortest frame) for a line of `line_ps` picoseconds.
    pub fn capture_timing(mode: &Mode, line_ps: u64) -> (u64, u64) {
        (
            u64::from(mode.size().h()) * line_ps / 1000,
            u64::from(mode.frame_length().min().get()) * line_ps / 1000,
        )
    }

    /// Once after the frame clock replaced the line time: the
    /// readout and frame period, ns, of the line time in use, for
    /// `Stream::set_timing` of the running capture; `None` otherwise.
    pub fn take_line_timing(&mut self) -> Option<(u64, u64)> {
        std::mem::take(&mut self.timing_due)
            .then(|| Self::capture_timing(&self.mode, self.noted_line.ps()))
    }

    /// Stages a settings reload (PARITY C.3) for the frame after the newest
    /// landed one: `settings` (the per-frame and table classes) and
    /// `colour` (the calibration class). What the loops refuse is logged
    /// and the rest staged; a manual exposure cut to the measured line is
    /// logged as the one in force is. `false`: nothing was
    /// staged.
    pub fn stage(
        &mut self,
        settings: Option<CameraSettings>,
        colour: Option<ColourTuning>,
    ) -> bool {
        let from = self
            .last_landed
            .map_or(FrameIndex::ZERO, |(frame, _)| frame.plus(1));
        let mut staged = false;
        if let Some(settings) = settings {
            match self.loops.stage_settings(settings, from) {
                Ok(cut) => {
                    staged = true;
                    // `noted_line` is the line time in use in the loops.
                    if let Some(cut) = cut {
                        note!("{}", exposure_cut_note(cut, self.noted_line));
                    }
                }
                Err(error) => {
                    note!("settings refused by the loops ({error}); the settings in force hold")
                }
            }
        }
        if let Some(colour) = colour {
            match self.loops.stage_calibration(colour, from) {
                Ok(()) => staged = true,
                Err(error) => {
                    note!("colour data refused by the loops ({error}); the colour in force holds")
                }
            }
        }
        if staged {
            self.reload = Some(Reload {
                at: self.last_landed.map(|(_, sequence)| sequence),
                from,
                taken: false,
            });
        }
        staged
    }

    /// The buffer sequence landed last.
    pub fn last_sequence(&self) -> Option<u32> {
        self.last_landed.map(|(_, sequence)| sequence)
    }

    /// The stream's colour data and matrix strength (the sensor files),
    /// staged for the first frame; data the loops refuse is logged and the
    /// colour stays neutral.
    pub fn with_colour(mut self, colour: ColourTuning) -> Self {
        if let Err(error) = self.loops.stage_calibration(colour, FrameIndex::ZERO) {
            self.counters.files_refused += 1;
            note!("colour data refused by the loops ({error}); the neutral colour");
        }
        self
    }

    /// Holds the controls the driver of `entity` lacks (read
    /// before the warm batch is built) at the start plan's values: the 3A
    /// moves the others, and with none left the GPU digital gain alone
    /// steers the brightness. No EXPOSURE holds the frame length too (a
    /// new frame length could clamp an exposure the stack cannot see). One
    /// journal line per missing control.
    pub fn with_missing(
        mut self,
        sensor: &SensorDescription,
        entity: &str,
        missing: Missing,
    ) -> Self {
        if !missing.any() {
            return self;
        }
        let start = self.loops.ae().initial_request();
        self.loops.pin(Pinned {
            frame_length: (missing.vblank || missing.exposure).then_some(start.frame_length),
            exposure: missing.exposure.then_some(start.exposure),
            analogue_gain: missing.analogue_gain.then_some(start.analogue_gain),
        });
        let held = self.loops.ae().initial_request();
        self.control = SensorControl::with_digital_gain(
            sensor,
            &self.mode,
            held,
            self.loops.sensor_digital_gain(),
        );
        let line_ps = self.mode.line_time().ps();
        let period_ps = u64::from(held.frame_length) * line_ps;
        if missing.exposure {
            note!(
                "{entity}: no EXPOSURE control: the exposure stays {} lines and the frame length {} lines; the brightness follows the analogue and GPU digital gains",
                held.exposure,
                held.frame_length
            );
        }
        if missing.analogue_gain {
            note!(
                "{entity}: no ANALOGUE_GAIN control: the analogue gain stays code {}; the brightness follows the exposure and the GPU digital gain",
                held.analogue_gain
            );
        }
        if missing.vblank {
            note!(
                "{entity}: no VBLANK control: the frame length stays {} lines, {:.3} frames a second read from it",
                held.frame_length,
                1e12 / period_ps.max(1) as f64
            );
        }
        self
    }

    /// The driver's digital gain range (`QUERY_EXT_CTRL`, read before the
    /// warm batch is built); `None`: the driver has no such control, and
    /// no digital gain is written before STREAMON.
    pub fn with_digital_control(mut self, info: Option<&ControlInfo>) -> Self {
        self.digital_range = info.map(|info| (info.minimum, info.maximum));
        self
    }

    /// The controls written before STREAMON (frame length first), then the
    /// digital gain whenever the driver has the control, inside its range.
    /// The driver keeps the code an earlier stream or daemon process wrote,
    /// so the wanted code is written at every start, the default included.
    pub fn warm(&self) -> ControlBatch {
        let wanted = self.control.wanted();
        let mut batch = batch_of(&wanted);
        let code = self
            .digital_range
            .and_then(|range| digital_in(wanted.digital_gain, range));
        if let Some(code) = code {
            batch.push(ControlWrite::DigitalGain(code));
            Self::digital_written(batch);
        }
        batch
    }

    /// Notes a digital gain write the batch carries: one per stream start,
    /// and one per `digital-gain` change.
    fn digital_written(batch: ControlBatch) {
        if let Some(ControlWrite::DigitalGain(code)) = batch.get(Control::DigitalGain) {
            note!(
                "sensor digital gain written: code {} (digital-gain setting)",
                code.get()
            );
        }
    }

    /// `batch`, its digital gain write noted.
    fn issued(batch: Option<ControlBatch>) -> Option<ControlBatch> {
        if let Some(b) = batch {
            Self::digital_written(b);
        }
        batch
    }

    pub const fn counters(&self) -> LoopCounters {
        self.counters
    }

    /// The driver's ranges read at start: logged, compared with the file;
    /// where the driver is narrower, every request is narrowed to it.
    pub fn driver_limits(
        &mut self,
        sensor: &SensorDescription,
        limits: Option<DriverLimits>,
        digital: Result<ControlInfo, String>,
    ) {
        let Some(limits) = limits else {
            note!("the sensor's control ranges were not read: the file's ranges hold");
            return;
        };
        let height = i64::from(self.mode.size().h());
        let wanted = self.control.wanted();
        let digital = match digital {
            Ok(info) => format!(
                "digital gain {}..{} default {} (the file says default {}, unity {}; wanted {})",
                info.minimum,
                info.maximum,
                info.default_value,
                sensor.digital_gain().driver_default().get(),
                sensor.digital_gain().unity().get(),
                wanted.digital_gain.get()
            ),
            Err(why) => format!("digital gain not readable ({why})"),
        };
        let range = |info: Option<ControlInfo>, id: u32, unit: &str, offset: i64| match info {
            Some(i) => format!("{}..{}{unit}", i.minimum + offset, i.maximum + offset),
            None => match limits.unread.of(id) {
                Some(errno) => format!("not read (errno {}), the file's", errno.raw_os_error()),
                None => "none (no such control)".to_owned(),
            },
        };
        note!(
            "sensor control ranges read from the driver: exposure {}, analogue gain {}, vertical blanking {} (frame length {}), {digital}",
            range(limits.exposure, CID_EXPOSURE, " lines", 0),
            range(limits.analogue_gain, CID_ANALOGUE_GAIN, "", 0),
            range(limits.vblank, CID_VBLANK, "", 0),
            range(limits.vblank, CID_VBLANK, "", height),
        );
        let differences = limits.differences(sensor, &self.mode, wanted.frame_length);
        if differences.ranges() {
            note!("the driver's ranges differ from the sensor file: {differences:?}; the narrower of the two holds");
        }
        // Once per stream, here: the line time is not a range.
        if let Some(line) = line_time_gap_note(&limits, &self.mode) {
            note!("{line}");
        }
        // A control the driver lacks keeps the file's range: the loops
        // hold it ([`CameraLoops::with_missing`]). So does an unread one,
        // which the loops still move.
        let to_u32 = |v: i64| u32::try_from(v.max(0)).unwrap_or(u32::MAX);
        let file_gain = sensor.analogue_gain();
        let file_fl = self.mode.frame_length();
        let start_fl = i64::from(wanted.frame_length.get());
        let file_margin = self.mode.exposure().margin().get();
        self.clamp = Some(DriverClamp {
            gain: limits.analogue_gain.map_or(
                (file_gain.min().get(), file_gain.max().get()),
                |g| {
                    (
                        to_u32(g.minimum).max(file_gain.min().get()),
                        to_u32(g.maximum).min(file_gain.max().get()),
                    )
                },
            ),
            frame_length: limits
                .vblank
                .map_or((file_fl.min().get(), file_fl.max().get()), |v| {
                    (
                        to_u32(v.minimum + height).max(file_fl.min().get()),
                        to_u32(v.maximum + height).min(file_fl.max().get()),
                    )
                }),
            exposure_margin: limits.exposure.map_or(file_margin, |e| {
                to_u32(start_fl - e.maximum).max(file_margin)
            }),
        });
    }

    /// A frame started at `sof`: the batch to write now, if any.
    pub fn on_start_of_frame(&mut self, sof: Timestamp, now: Timestamp) -> Option<ControlBatch> {
        Self::issued(self.control.on_start_of_frame(sof, now))
    }

    /// The call written last ended: `refused` is `None` when the driver
    /// took it, else what it wrote before refusing (D11); the batch to
    /// write right after it, if any.
    pub fn call_done(&mut self, span: CallSpan, refused: Option<Applied>) -> Option<ControlBatch> {
        self.counters.calls += 1;
        self.counters.call_max_ns = self.counters.call_max_ns.max(span.end.ns_since(span.start));
        match refused {
            None => Self::issued(self.control.on_call_done(span, span.end)),
            Some(applied) => {
                self.counters.failed += 1;
                self.control.on_call_failed(span, applied);
                None
            }
        }
    }

    /// The frame of buffer `sequence` on the frame clock (counted from the
    /// newest landed frame).
    fn frame_of(&mut self, sequence: u32) -> FrameIndex {
        match self.last_landed {
            Some((frame, at)) if sequence >= at => frame.plus(u64::from(sequence - at)),
            Some((frame, at)) => frame.minus(u64::from(at - sequence)),
            None => {
                let first = *self.first_sequence.get_or_insert(sequence);
                FrameIndex::new(u64::from(sequence.saturating_sub(first)))
            }
        }
    }

    /// The tuning of the frame in buffer `sequence`, before its GPU submit.
    pub fn tuning_for(&mut self, sequence: u32) -> Tuning {
        let frame = self.frame_of(sequence);
        let state = self.control.ledger().state_at(frame).state;
        let ae = self.loops.ae();
        // Under a lock or manual exposure, brightness is this gain.
        let digital = ae.digital_for(state) * ae.look_gain();
        let output = self.loops.output();
        let lift = super::look::lift_of(output.midtone_lift);
        let [r, g, b] = output.wb_gains;
        let m = self.loops.ccm();
        let row = |i: usize| [m[i][0] as f32, m[i][1] as f32, m[i][2] as f32, 0.0];
        if let Some(Reload {
            at, taken: true, ..
        }) = self.reload.take_if(|reload| reload.taken)
        {
            let at = at.map_or_else(|| "the stream's start".into(), |at| format!("frame {at}"));
            note!("settings reload of {at} in force from frame {sequence}");
        }
        Tuning {
            white_balance: [r as f32, g as f32, g as f32, b as f32],
            digital_gain: digital as f32,
            ccm: [row(0), row(1), row(2)],
            lift,
            look: super::look::look_of(self.loops.settings()),
            analogue_gain: (f64::from(state.analogue_gain.get()) / self.unity
                * self.digital.ratio(state.digital_gain)) as f32,
            site_pattern: self.loops.settings().site_pattern,
            controls: super::look::controls_of(self.loops.settings()),
            economy: economy_controls_at(self.loops.settings(), self.floor.floor()),
        }
    }

    /// The settings in force.
    pub const fn settings(&self) -> &CameraSettings {
        self.loops.settings()
    }

    /// The exposure loop's target, as a share of the sensor's white.
    pub fn target_share(&self) -> f64 {
        self.loops.ae().target_share()
    }

    /// W2 for the frame in buffer `sequence`, taken at `ts`, processed
    /// with `digital` gain, its statistics in `slot` (`stats_on`: the frame
    /// ran S4). Writes nothing: [`Self::request_ready`] gives the call.
    pub fn on_frame(
        &mut self,
        ts: Timestamp,
        sequence: u32,
        digital: f32,
        slot: &StatsSlot,
        stats_on: bool,
    ) -> Landed {
        let view = self.control.on_frame(ts);
        match view {
            Some(view) => {
                self.counters.landed += 1;
                self.last_landed = Some((view.landing.frame, sequence));
                // Once per change of the line time in use, never per frame.
                if let Some(line) =
                    recalibrated_note(&mut self.noted_line, view.line_time, self.mode.line_time())
                {
                    self.counters.line_notes += 1;
                    note!("{line}");
                    // The manual exposure's bound and the capture's
                    // timing follow it.
                    if let Some(cut) = self.loops.line_time_in_use(view.line_time) {
                        note!("{}", exposure_cut_note(cut, view.line_time));
                    }
                    self.timing_due = true;
                }
                let fed = stats_on && copy_stats(slot, &mut self.stats);
                if let (true, Some(stats)) = (fed, self.stats.as_deref()) {
                    self.counters.fed += u64::from(view.usable);
                    if self.levels.len() == LEVELS_KEPT {
                        self.levels.pop_front();
                    }
                    self.levels.push_back(green_level(stats));
                    let request = self.loops.on_frame(&view, stats);
                    // The loops took a staged reload due on this frame.
                    if let Some(reload) = self
                        .reload
                        .as_mut()
                        .filter(|reload| view.landing.frame >= reload.from)
                    {
                        reload.taken = true;
                    }
                    if let Some(request) = request {
                        self.counters.requests += 1;
                        let request = match &self.clamp {
                            Some(clamp) => {
                                let narrowed = clamp.apply(request);
                                self.counters.narrowed += u64::from(narrowed != request);
                                narrowed
                            }
                            None => request,
                        };
                        self.control.request(request);
                    }
                    // `digital-gain`: written with the AE's compensation.
                    if let Some(code) = self.loops.digital_gain() {
                        self.control.set_digital_gain(code);
                    }
                }
            }
            None => self.counters.refused += 1,
        }
        let state = view.map_or(self.control.wanted(), |v| v.controls.state);
        // The gain the smoothing follows (the tuning's): the landed frame's
        // analogue gain over unity times the digital gain's ratio.
        if view.is_some() {
            let followed = f64::from(state.analogue_gain.get()) / self.unity
                * self.digital.ratio(state.digital_gain);
            self.floor.observe(followed);
        }
        // The exposure in ns is counted with the line time in use.
        let line_time = self.control.clock().line_time();
        let gain = f64::from(state.analogue_gain.get()) / self.unity
            * f64::from(digital)
            * self.digital.ratio(state.digital_gain);
        let milli = (gain * 1000.0).round().clamp(1.0, f64::from(u32::MAX)) as u32;
        Landed {
            view,
            exposure_ns: line_time.lines_ns(state.exposure),
            gain_milli: NonZeroU32::new(milli).unwrap_or(NonZeroU32::MIN),
        }
    }

    /// After W2's [`Self::on_frame`], at `now`, the time of the write: the
    /// call to write now, if any. Judged at the write, not at the
    /// statistics: a batch past its window's deadline by then moves whole
    /// to the next start of frame, so nothing is written between D and the
    /// next SOF (design §4, "One write per frame").
    pub fn request_ready(&mut self, now: Timestamp) -> Option<ControlBatch> {
        Self::issued(self.control.on_request_ready(now))
    }

    /// A frame dropped before the GPU (taken at `ts`), landed before the
    /// frame after it: the clock counts every frame (no gap), so the
    /// controls in effect on the next processed frame stay known and its
    /// statistics usable.
    pub fn land_dropped(&mut self, ts: Timestamp) {
        match self.control.on_dropped_frame(ts) {
            Some(_) => self.counters.dropped += 1,
            None => self.counters.refused += 1,
        }
    }

    /// The statistics the loops read last (after a fed frame).
    pub fn stats(&self) -> Option<&FrameStats> {
        self.stats.as_deref()
    }

    /// One line for the stream's end.
    pub fn report(&self) -> String {
        let c = self.counters;
        let s = self.control.counters();
        let wanted = self.control.wanted();
        format!(
            "{} frames landed ({} refused by the clock, {} fed the loops, {} more dropped before the GPU and landed without statistics), {} requests ({} narrowed to the driver), {} control calls ({} refused, longest {:.3} ms; scheduler: {} deferred past the deadline, {} uncertain), last wanted frame length {} exposure {} gain {}; {} tuning files refused at start; line time said {} times",
            c.landed,
            c.refused,
            c.fed,
            c.dropped,
            c.requests,
            c.narrowed,
            c.calls,
            c.failed,
            c.call_max_ns as f64 / 1e6,
            s.deferred,
            s.uncertain,
            wanted.frame_length.get(),
            wanted.exposure.get(),
            wanted.analogue_gain.get(),
            c.files_refused,
            c.line_notes
        ) + &self.levels_line()
    }

    /// The green level of the last fed frames: mean, least, most, the
    /// AE's last distance to its target, and the highlights' hold.
    fn levels_line(&self) -> String {
        let n = self.levels.len();
        if n == 0 {
            return "; no frame fed the loops".to_owned();
        }
        let mean = self.levels.iter().sum::<f64>() / n as f64;
        let least = self.levels.iter().copied().fold(f64::MAX, f64::min);
        let most = self.levels.iter().copied().fold(f64::MIN, f64::max);
        let hold = self.loops.ae().hold();
        let (clipped, lowered, released) = hold.counts();
        let level = hold
            .level()
            .map_or_else(|| "none".to_owned(), |l| format!("{l:.1} DN"));
        let bounds = self.loops.ae().bounds();
        let by = Bound::ALL
            .iter()
            .zip(bounds.frames)
            .map(|(b, n)| format!("{} {n}", b.name()))
            .collect::<Vec<_>>()
            .join(", ");
        let share = bounds.clipped.map_or_else(
            || "none read".to_owned(),
            |(lo, hi)| format!("{:.3} %..{:.3} %", lo * 100.0, hi * 100.0),
        );
        format!(
            "; green level above black over the last {n} fed frames: mean {mean:.1} DN, least {least:.1}, most {most:.1}; AE error {:.3} EV; highlights' hold {level} ({clipped} frames over the clip share, {lowered} set or lowered, {released} released); wanted exposure given by: {by}; clipped share {share}",
            self.loops.ae().error_ev()
        )
    }
}

/// Copies a statistics slot into `out` (made, or made again, when the
/// slot's window or zones change). `false` when the slot is not usable.
pub fn copy_stats(slot: &StatsSlot, out: &mut Option<Box<FrameStats>>) -> bool {
    let words = slot.words();
    let shape = slot.shape();
    let word = |at: usize| words.get(at).copied().unwrap_or(0);
    if word(slot_word::FLAGS) & UNUSABLE_FLAGS != 0 {
        return false;
    }
    let at = slot_word::WINDOW;
    let Ok(window) = Rect::new(word(at), word(at + 1), word(at + 2), word(at + 3)) else {
        return false;
    };
    let fits = out.as_ref().is_some_and(|s| {
        s.window() == window && s.zones_x() == shape.zones_x && s.zones_y() == shape.zones_y
    });
    if !fits {
        match FrameStats::new(window, shape.zones_x, shape.zones_y) {
            Ok(stats) => *out = Some(Box::new(stats)),
            Err(_) => return false,
        }
    }
    let Some(stats) = out.as_deref_mut() else {
        return false;
    };
    let signed = |w: u32| i32::from_ne_bytes(w.to_ne_bytes());
    for (z, zone) in stats.zones[..shape.zones()].iter_mut().enumerate() {
        let at = shape.zone_offset(z);
        *zone = Zone {
            sums: [
                signed(word(at)),
                signed(word(at + 1)),
                signed(word(at + 2)),
                signed(word(at + 3)),
            ],
            valid: word(at + 4),
            clipped: word(at + 5),
            max: word(at + 6),
        };
    }
    let histogram = shape.histogram_offset();
    for (bin, count) in stats.histogram.iter_mut().enumerate().take(HISTOGRAM_BINS) {
        *count = word(histogram + bin);
    }
    let rows = shape.rows_offset();
    let pairs = (shape.row_pairs as usize).min(MAX_ROW_PAIRS as usize);
    for (pair, sum) in stats.rows[..pairs].iter_mut().enumerate() {
        *sum = signed(word(rows + pair));
    }
    let counters = slot_word::COUNTERS;
    stats.quads = word(counters);
    stats.valid_quads = word(counters + 1);
    stats.clipped = [
        word(counters + 2),
        word(counters + 3),
        word(counters + 4),
        word(counters + 5),
    ];
    true
}

/// One frame as the proof records it.
#[derive(Debug, Clone, Copy)]
struct Rec {
    /// The simulator's frame.
    k: u64,
    /// The light, relative (only ratios count: the scene factor is fitted).
    light: f64,
    /// The controls the simulator really applied.
    truth: ControlState,
    /// What the ledger says the frame had, and whether it was usable.
    ledger: ControlState,
    usable: bool,
    /// The digital gain the GPU applied to the frame, and its lift.
    digital: f64,
    lift: Lift,
    /// The metered mid-tones of its statistics.
    mean: Option<f64>,
    /// The share of statistics quads with a clipped sample (worst
    /// channel): the raw frame's clipping, before any gain.
    clipped: f64,
}

impl Rec {
    /// The frame's exposure × analogue gain × digital gain, in unity-gain
    /// lines.
    fn exposure(&self, unity: f64) -> f64 {
        f64::from(self.truth.exposure.get()) * f64::from(self.truth.analogue_gain.get()) / unity
            * self.digital
    }

    /// log2 of the frame's output in the linear domain.
    fn output(&self, unity: f64) -> f64 {
        (self.light * self.exposure(unity)).log2()
    }
}

/// N2 and N3 against the paced fake's simulator truth (the AAA lane's
/// step criteria, fed by the GPU statistics through the whole chain).
pub struct Proof {
    recs: Vec<Rec>,
    meter: Metering,
    unity: f64,
    white: f64,
    /// The exposure loop's target, DN above black.
    target: f64,
    /// Frames between light steps, when the scene steps.
    step_frames: Option<u64>,
}

/// Frames the proof keeps at most (allocated at the stream start).
const PROOF_FRAMES: usize = 4096;
/// Recorded frames the exposure loop has to settle in before the `LOOK`
/// line's steps count (N3 catches a x4 step within 10).
const SETTLE_FRAMES: usize = 60;

impl Proof {
    /// The proof of a stream on `sensor` whose exposure loop aims at
    /// `target_share` of white (the settings at the stream's start).
    pub fn new(sensor: &SensorDescription, step_frames: Option<u64>, target_share: f64) -> Self {
        let white = f64::from(sensor.black_level().white_stats()[1]) / 16.0;
        Self {
            recs: Vec::with_capacity(PROOF_FRAMES),
            meter: Metering::new(None),
            unity: f64::from(sensor.analogue_gain().unity().get()),
            white,
            target: target_share * white,
            step_frames,
        }
    }

    /// One landed frame: its truth `(k, controls)`, its relative light,
    /// the digital gain and lift it got, its view and statistics.
    pub fn record(
        &mut self,
        truth: (u64, ControlState),
        light: f64,
        (digital, lift): (f64, Lift),
        view: &FrameView,
        stats: Option<&FrameStats>,
    ) {
        if self.recs.len() == PROOF_FRAMES {
            return;
        }
        let reading = stats.and_then(|s| self.meter.read(s));
        self.recs.push(Rec {
            k: truth.0,
            light,
            truth: truth.1,
            ledger: view.controls.state,
            usable: view.usable,
            digital,
            lift,
            mean: reading.map(|r| r.mean),
            clipped: reading.map_or(0.0, |r| r.clipped),
        });
    }

    /// The `LOOK` line: what the frames got from the settings' `look`.
    /// Over the fed frames after the first [`SETTLE_FRAMES`] (the last
    /// half when fewer): the metered mid-tones times the digital gain as a
    /// share of white, the same through the frame's lift and look (linear,
    /// before the output transfer) against the loop's target, the lift
    /// and digital gain, the largest share of raw quads with a clipped
    /// sample, and the largest frame-to-frame steps of the exposure
    /// (lines × gains) and of the lift.
    pub fn look_line(&self, name: &str, look: &Look) -> String {
        let fed: Vec<&Rec> = self.recs.iter().filter(|r| r.mean.is_some()).collect();
        let from = if fed.len() > 2 * SETTLE_FRAMES {
            SETTLE_FRAMES
        } else {
            fed.len() / 2
        };
        let settled = &fed[from..];
        let target_share = self.target / self.white;
        let Some(first) = settled.first() else {
            return format!("LOOK {name}: no frame fed the loops");
        };
        let n = settled.len() as f64;
        let mut curve = (
            first.lift,
            ToneCurve::of_look(first.lift, look, Transfer::Linear),
        );
        let (mut metered, mut out, mut digital) = (0.0, 0.0, 0.0);
        let (mut lift_min, mut lift_max, mut clipped) = (f64::MAX, f64::MIN, 0.0f64);
        for r in settled {
            if curve.0 != r.lift {
                curve = (r.lift, ToneCurve::of_look(r.lift, look, Transfer::Linear));
            }
            let share = r.mean.unwrap_or(0.0) * r.digital / self.white;
            metered += share / n;
            out += f64::from(curve.1.at(share.clamp(0.0, 1.0) as f32)) / n;
            digital += r.digital / n;
            lift_min = lift_min.min(r.lift.ev());
            lift_max = lift_max.max(r.lift.ev());
            clipped = clipped.max(r.clipped);
        }
        let step = |f: &dyn Fn(&Rec) -> f64| {
            settled
                .windows(2)
                .map(|w| (f(w[1]) - f(w[0])).abs())
                .fold(0.0, f64::max)
        };
        let exposure_step = step(&|r| r.exposure(self.unity).log2());
        let lift_step = step(&|r| r.lift.ev());
        format!(
            "LOOK {name}: target_share={target_share:.4} out_share={out:.4} error_ev={:+.3} \
             metered_share={metered:.4} lift_ev={:.3} lift_min_ev={lift_min:.3} \
             lift_max_ev={lift_max:.3} digital={digital:.4} raw_clipped_max={clipped:.5} \
             exposure_step_ev={exposure_step:.4} \
             lift_step_ev={lift_step:.4} frames={} from_frame={} (contrast {}, gamma {}, \
             saturation {}, linear before the output transfer)",
            (out / target_share).log2(),
            settled.last().map_or(0.0, |r| r.lift.ev()),
            settled.len(),
            first.k,
            look.contrast(),
            look.gamma(),
            look.saturation()
        )
    }

    /// The N2 line: the simulator's own count of calls that landed on
    /// their intended frame, and the ledger's controls per usable frame
    /// against the truth.
    pub fn n2(&self, name: &str, calls: Option<(u64, u64)>) -> String {
        let usable: Vec<&Rec> = self.recs.iter().filter(|r| r.usable).collect();
        let right = usable.iter().filter(|r| r.ledger == r.truth).count();
        let share = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
        let attributed = share(right as u64, usable.len() as u64);
        let (calls, slipped) = calls.unwrap_or((0, 0));
        let landed = share(calls.saturating_sub(slipped), calls);
        let pass = calls > 0 && landed >= 0.99 && attributed >= 0.99;
        format!(
            "N2 {} {name}: {} of {calls} control writes landed on their intended frame ({:.2} %, the simulator's ledger); the daemon's ledger gave the true controls on {right} of {} usable frames ({:.2} %); {} frames recorded",
            if pass { "PASS" } else { "FAIL" },
            calls.saturating_sub(slipped),
            100.0 * landed,
            usable.len(),
            100.0 * attributed,
            self.recs.len()
        )
    }

    /// The N3 line: every light step whose 60 frames were recorded, caught
    /// within 10 frames (10 frames in a row within ±5 %), overshoot at most
    /// 5 %, and no flashed frame over the whole stream (the flash counter on
    /// the true output).
    pub fn n3(&self, name: &str) -> Option<String> {
        let every = self.step_frames?;
        let recs = &self.recs;
        if recs.len() < 2 {
            return Some(format!("N3 FAIL {name}: no frame recorded"));
        }
        let q = self.errors();
        let mut flash = FlashCounter::new();
        let mut flashed = Vec::new();
        for r in recs {
            if let Some(f) = flash.push(FrameIndex::new(r.k), r.output(self.unity).exp2()) {
                flashed.push(f.get());
            }
        }
        let last = recs.last().map_or(0, |r| r.k);
        let first = recs.first().map_or(0, |r| r.k);
        let mut steps = Vec::new();
        let mut at = (first / every + 1) * every;
        while at + every <= last {
            steps.push((at, step_measure(recs, &q, at, at + every)));
            at += every;
        }
        let caught = |m: &StepMeasure| m.frames.is_some_and(|f| f <= 10);
        let pass = !steps.is_empty()
            && steps.iter().all(|(_, m)| caught(m) && m.overshoot <= 0.05)
            && flashed.is_empty();
        let slowest = steps
            .iter()
            .map(|(_, m)| m.frames.unwrap_or(u64::MAX))
            .max()
            .unwrap_or(u64::MAX);
        let worst = steps
            .iter()
            .map(|(_, m)| m.overshoot)
            .fold(0.0f64, f64::max);
        let failed: Vec<String> = steps
            .iter()
            .filter(|(_, m)| !(caught(m) && m.overshoot <= 0.05))
            .map(|(at, m)| {
                format!(
                    "{at}: {} frames, overshoot {:.2} %",
                    m.frames.map_or("never".to_owned(), |f| f.to_string()),
                    100.0 * m.overshoot
                )
            })
            .collect();
        Some(format!(
            "N3 {} {name}: {} x4 light steps judged (frames {}..{}), the slowest caught after {} frames (10 in a row within ±5 %), the largest overshoot {:.2} %, {} flashed frames {:?}; steps failing: {:?}",
            if pass { "PASS" } else { "FAIL" },
            steps.len(),
            first,
            last,
            if slowest == u64::MAX { "never".to_owned() } else { slowest.to_string() },
            100.0 * worst,
            flashed.len(),
            flashed,
            failed
        ))
    }

    /// q per frame: log2(L / L*), the scene factor the median of
    /// M / (light × E) over the run.
    fn errors(&self) -> Vec<f64> {
        let mut c: Vec<f64> = self
            .recs
            .iter()
            .filter_map(|r| {
                let e = f64::from(r.truth.exposure.get()) * f64::from(r.truth.analogue_gain.get())
                    / self.unity;
                r.mean.map(|m| m / (r.light * e))
            })
            .collect();
        c.sort_by(f64::total_cmp);
        let c = c.get(c.len() / 2).copied().unwrap_or(1.0);
        let offset = (c / self.target).log2();
        self.recs
            .iter()
            .map(|r| r.output(self.unity) + offset)
            .collect()
    }
}

fn within(q: f64) -> bool {
    (q.exp2() - 1.0).abs() <= 0.05
}

struct StepMeasure {
    frames: Option<u64>,
    overshoot: f64,
}

/// The light step at frame `at`, measured up to frame `end` (the AAA
/// lane's suite: converged at the first frame from which 10 frames in a
/// row are within ±5 %; overshoot the largest share past the target).
/// The 10 frames are sensor frames: when the daemon dropped frames before
/// the GPU (a slow GPU), the recorded ones among them count.
fn step_measure(recs: &[Rec], q: &[f64], at: u64, end: u64) -> StepMeasure {
    let idx: Vec<usize> = (0..recs.len())
        .filter(|&i| (at..end).contains(&recs[i].k))
        .collect();
    let Some(&first) = idx.first() else {
        return StepMeasure {
            frames: None,
            overshoot: 0.0,
        };
    };
    let sign = q[first].signum();
    let overshoot = idx
        .iter()
        .map(|&i| sign * (1.0 - q[i].exp2()))
        .fold(0.0, f64::max);
    let frames = idx
        .iter()
        .map(|&i| recs[i].k)
        .find(|&from| {
            from + 10 <= end
                && idx
                    .iter()
                    .filter(|&&j| (from..from + 10).contains(&recs[j].k))
                    .all(|&j| within(q[j]))
        })
        .map(|from| from - at);
    StepMeasure { frames, overshoot }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(c: u32) -> GainCode {
        GainCode::new(c).unwrap()
    }

    #[test]
    fn the_digital_gain_code_inside_the_range_is_written_as_is() {
        assert_eq!(digital_in(code(2560), (1024, 4095)), Some(code(2560)));
        assert_eq!(digital_in(code(1024), (1024, 4095)), Some(code(1024)));
    }

    #[test]
    fn the_digital_gain_code_is_narrowed_to_the_driver_range() {
        assert_eq!(digital_in(code(512), (1024, 4095)), Some(code(1024)));
        assert_eq!(digital_in(code(8000), (1024, 4095)), Some(code(4095)));
    }

    #[test]
    fn a_range_without_a_gain_code_writes_nothing() {
        assert_eq!(digital_in(code(2560), (4095, 1024)), None);
        assert_eq!(digital_in(code(2560), (-8, 0)), None);
    }

    /// N2: only a permanent answer (no range, no passing error) makes a
    /// control missing; an unread one is still driven.
    #[test]
    fn only_a_permanent_answer_makes_a_control_missing() {
        use hyprnux_camera_stack_capture::controls::Unread;
        use hyprnux_camera_stack_capture::kernel::Errno;
        let info = ControlInfo {
            id: CID_VBLANK,
            minimum: 324,
            maximum: 30591,
            step: 1,
            default_value: 324,
            flags: 0,
        };
        let limits = DriverLimits {
            exposure: None,
            analogue_gain: None,
            vblank: Some(info),
            pixel_rate: None,
            hblank: None,
            unread: Unread {
                analogue_gain: Some(Errno::BUSY),
                ..Unread::default()
            },
        };
        let missing = Missing::of(&limits);
        assert_eq!(
            missing,
            Missing {
                exposure: true,
                analogue_gain: false,
                vblank: false,
            }
        );
    }

    /// The line says what the gap is, for a driver at
    /// 320 MHz; nothing when it agrees (the file's own 304 714 285 Hz), when
    /// it is inside the 0.5 % tolerance, or when it did not say.
    #[test]
    fn the_line_time_gap_is_one_line_for_a_driver_off_the_file() {
        use hyprnux_camera_stack_capture::controls::Unread;
        let sensor = SensorDescription::from_yaml(
            std::path::Path::new("ov08x40.yaml"),
            include_bytes!("../../../../data/sensors/ov08x40.yaml"),
        )
        .unwrap();
        let mode = sensor.mode("full").unwrap();
        let limits = |rate, hblank| DriverLimits {
            exposure: None,
            analogue_gain: None,
            vblank: None,
            pixel_rate: rate,
            hblank,
            unread: Unread::default(),
        };
        let line = line_time_gap_note(&limits(Some(320_000_000), Some(410)), mode).unwrap();
        println!("{line}");
        assert_eq!(
            line,
            "the driver's line time is 13.331 us ((3856 + 410) pixels at 320000000 Hz), the sensor file's 14.000 us (-4.78 %)"
        );
        assert!(!line.contains('\n'));
        assert_eq!(
            line_time_gap_note(&limits(Some(304_714_285), Some(410)), mode),
            None
        );
        assert_eq!(
            line_time_gap_note(&limits(Some(303_300_000), Some(410)), mode),
            None
        );
        assert!(line_time_gap_note(&limits(Some(303_000_000), Some(410)), mode).is_some());
        assert_eq!(line_time_gap_note(&limits(None, Some(410)), mode), None);
        assert_eq!(
            line_time_gap_note(&limits(Some(320_000_000), None), mode),
            None
        );
    }

    /// `frames` frames of the stream through [`CameraLoops::on_frame`] on a
    /// scripted clock, no GPU (`stats_on` false: the frames land and the
    /// loops hold): the sensor's true line time is `true_line_ps`, the
    /// sensor file's 14.0 µs. Returns the loops and, per frame, the
    /// exposure in lines the frame had and `exposure_ns` it was given.
    fn stream(true_line_ps: u64, frames: u32) -> (CameraLoops, Vec<(u32, u64)>) {
        stream_with(true_line_ps, frames, None)
    }

    /// [`stream`] with a manual exposure of `manual_us` µs when given.
    fn stream_with(
        true_line_ps: u64,
        frames: u32,
        manual_us: Option<u32>,
    ) -> (CameraLoops, Vec<(u32, u64)>) {
        use hyprnux_camera_stack_isp::{Rect as IspRect, SlotHeader, SlotShape};
        use hyprnux_camera_stack_sensor::settings::{ExposureMode, ExposureUs, GainX};
        let sensor = SensorDescription::from_yaml(
            std::path::Path::new("ov08x40.yaml"),
            include_bytes!("../../../../data/sensors/ov08x40.yaml"),
        )
        .unwrap();
        let mode = sensor.mode("full").unwrap().clone();
        assert_eq!(mode.line_time().ps(), 14_000_000);
        let effective = hyprnux_camera_stack_sensor::config::merge(&[]);
        let mut settings = effective.settings;
        if let Some(us) = manual_us {
            settings.exposure = ExposureMode::Manual {
                exposure_us: ExposureUs::new(us).unwrap(),
                gain: GainX::DEFAULT,
            };
        }
        let tuning = TuningFiles {
            settings,
            calibration: None,
            refused: 0,
            effective,
        };
        let mut loops = CameraLoops::new(&sensor, &mode, tuning).unwrap();
        let shape = SlotShape {
            zones_x: 1,
            zones_y: 1,
            row_pairs: 1,
            phase_sums: false,
        };
        let window = IspRect {
            x: 0,
            y: 0,
            width: 4,
            height: 4,
        };
        let slot = StatsSlot::new(
            shape,
            &SlotHeader {
                frame_index: 0,
                timestamp_ns: 0,
                window,
                gain_grid_id: 0,
            },
        );
        let lines = u64::from(loops.control.wanted().frame_length.get());
        let period_ns = lines * true_line_ps / 1000;
        let mut per_frame = Vec::new();
        for k in 0..frames {
            let ts = Timestamp::from_ns(1_000_000 + u64::from(k) * period_ns);
            let landed = loops.on_frame(ts, k, 1.0, &slot, false);
            let view = landed.view.unwrap();
            per_frame.push((view.controls.state.exposure.get(), landed.exposure_ns));
        }
        (loops, per_frame)
    }

    /// The wiring of W2: a sensor 5 % off the file. Until the
    /// clock has calibrated (8 frames) `exposure_ns` is lines × the file's
    /// 14.0 µs and nothing is said; from frame 7 on it is lines × the
    /// measured 13.3 µs, and the recalibration line comes out once over
    /// 200 frames, not per frame.
    #[test]
    fn on_frame_says_the_measured_line_once_and_counts_the_exposure_with_it() {
        let (loops, per_frame) = stream(13_300_000, 200);
        println!(
            "exposure {} lines: {} ns on frame 0, {} ns on frame 6, {} ns on frame 7, {} ns on frame 199; {}",
            per_frame[0].0,
            per_frame[0].1,
            per_frame[6].1,
            per_frame[7].1,
            per_frame[199].1,
            loops.report()
        );
        for (k, &(lines, ns)) in per_frame.iter().enumerate() {
            let line_ns = if k < 7 { 14_000 } else { 13_300 };
            assert_eq!(ns, u64::from(lines) * line_ns, "frame {k}");
        }
        assert_eq!(loops.counters.line_notes, 1);
        assert_eq!(loops.noted_line.ps(), 13_300_000);
        assert!(loops.report().contains("line time said 1 times"));
    }

    /// The wiring of the hook: a sensor whose true line is 15.8 µs
    /// under a file of 14.0 µs, a manual exposure of 66 584 µs (the file's
    /// 15 fps maximum). Until the clock calibrates the exposure is as set
    /// and the capture is told nothing; from frame 7 it is cut to 66 557 µs
    /// and the capture's readout and period are told once, with the
    /// measured line (the mode's rows, its 2500-line frame) and never again.
    #[test]
    fn on_frame_cuts_the_manual_exposure_and_tells_the_capture_once() {
        let (mut early, _) = stream_with(15_800_000, 7, Some(66_584));
        assert_eq!(early.take_line_timing(), None);
        assert_eq!(early.settings().exposure, manual(66_584));

        let (mut loops, _) = stream_with(15_800_000, 200, Some(66_584));
        assert_eq!(loops.settings().exposure, manual(66_557));
        assert_eq!(loops.counters.line_notes, 1);
        let rows = u64::from(loops.mode.size().h());
        assert_eq!(
            loops.take_line_timing(),
            Some((rows * 15_800, 2500 * 15_800))
        );
        assert_eq!(loops.take_line_timing(), None);

        // A file that is right: nothing cut, nothing told.
        let (mut right, _) = stream_with(14_000_000, 200, Some(66_584));
        assert_eq!(right.settings().exposure, manual(66_584));
        assert_eq!(right.take_line_timing(), None);
    }

    /// The reload path: the clock measured 15.8 µs, the settings
    /// file still says 66 584 µs and the user changes the brightness. The
    /// reload is staged, not refused whole (its exposure is cut like the
    /// one in force, and the cut note is printed); the one in force holds
    /// until the staged set is due on a frame.
    #[test]
    fn a_reload_that_keeps_the_long_exposure_is_staged_and_cut() {
        use hyprnux_camera_stack_sensor::settings::EvComp;
        let (mut loops, _) = stream_with(15_800_000, 200, Some(66_584));
        assert_eq!(loops.settings().exposure, manual(66_557));
        let reload = CameraSettings {
            ev_comp: EvComp::new(0.5).unwrap(),
            exposure: manual(66_584),
            ..*loops.settings()
        };
        assert_ne!(reload.ev_comp, loops.settings().ev_comp);
        assert!(loops.reload.is_none());
        assert!(loops.stage(Some(reload), None), "the reload was refused");
        assert!(loops.reload.is_some());
        assert_eq!(loops.settings().exposure, manual(66_557));
    }

    fn manual(us: u32) -> hyprnux_camera_stack_sensor::settings::ExposureMode {
        use hyprnux_camera_stack_sensor::settings::{ExposureMode, ExposureUs, GainX};
        ExposureMode::Manual {
            exposure_us: ExposureUs::new(us).unwrap(),
            gain: GainX::DEFAULT,
        }
    }

    /// A sensor that matches its file never recalibrates: no line, and
    /// `exposure_ns` stays lines × the file's line time.
    #[test]
    fn on_frame_says_nothing_when_the_file_is_right() {
        let (loops, per_frame) = stream(14_000_000, 200);
        for (k, &(lines, ns)) in per_frame.iter().enumerate() {
            assert_eq!(ns, u64::from(lines) * 14_000, "frame {k}");
        }
        assert_eq!(loops.counters.line_notes, 0);
        assert_eq!(loops.noted_line.ps(), 14_000_000);
    }
}
