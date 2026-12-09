//! The sensor's controls through the seam: a [`ControlBatch`] encoded as
//! `VIDIOC_S_EXT_CTRLS` (F12), and the start-time range read.
//!
//! Frame length is written as VBLANK = frame length − image height,
//! exposure in lines, analogue and digital gain as the sensor's codes;
//! `which` is CUR_VAL (the -uapi call sets it). The digital gain is
//! written only when the settings move it off the driver's default
//! (`digital-gain = "unity"`, or back).

use hyprnux_camera_stack_sensor::description::{Mode, SensorDescription};
use hyprnux_camera_stack_sensor::ledger::{ControlBatch, ControlState, ControlWrite};
use hyprnux_camera_stack_sensor::units::{GainCode, Lines};
use hyprnux_camera_stack_uapi::subdev::{CID_HBLANK, CID_PIXEL_RATE};

use crate::kernel::{ControlInfo, Errno, ExtControl, Kernel, KernelError, Op};
use crate::trace::Trace;

/// `V4L2_CID_EXPOSURE` (user class, lines).
pub const CID_EXPOSURE: u32 = 0x0098_0911;
/// `V4L2_CID_VBLANK` (image-source class, lines).
pub const CID_VBLANK: u32 = 0x009e_0901;
/// `V4L2_CID_ANALOGUE_GAIN` (image-source class, the sensor's code).
pub const CID_ANALOGUE_GAIN: u32 = 0x009e_0903;
/// `V4L2_CID_DIGITAL_GAIN` (image-processing class, the sensor's code):
/// held at the driver default unless the settings ask for unity.
pub const CID_DIGITAL_GAIN: u32 = 0x009f_0905;

/// Controls in one call at most.
pub const MAX_CONTROLS: usize = 4;

/// A batch as the kernel takes it, on the caller's stack.
#[derive(Debug, Clone, Copy, Default)]
pub struct Encoded {
    controls: [ExtControl; MAX_CONTROLS],
    len: usize,
}

impl Encoded {
    pub fn as_slice(&self) -> &[ExtControl] {
        &self.controls[..self.len]
    }

    pub fn as_mut_slice(&mut self) -> &mut [ExtControl] {
        &mut self.controls[..self.len]
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Keeps the controls `keep` takes, in their order; how many it left.
    pub fn retain(&mut self, keep: impl Fn(&ExtControl) -> bool) -> usize {
        let mut len = 0;
        for i in 0..self.len {
            let control = self.controls[i];
            if keep(&control) {
                self.controls[len] = control;
                len += 1;
            }
        }
        let left = self.len - len;
        self.len = len;
        left
    }
}

/// Encodes `batch` in its order; `height` is the image height (VBLANK =
/// frame length − height).
pub fn encode(batch: &ControlBatch, height: u32) -> Encoded {
    let mut out = Encoded::default();
    for write in batch.iter() {
        let (id, value) = match write {
            ControlWrite::FrameLength(l) => (CID_VBLANK, l.get().saturating_sub(height)),
            ControlWrite::Exposure(l) => (CID_EXPOSURE, l.get()),
            ControlWrite::AnalogueGain(g) => (CID_ANALOGUE_GAIN, g.get()),
            ControlWrite::DigitalGain(g) => (CID_DIGITAL_GAIN, g.get()),
        };
        if let Some(slot) = out.controls.get_mut(out.len) {
            // Every value fits: frame lengths, exposures and codes are
            // below 2^31.
            *slot = ExtControl::new(id, i32::try_from(value).unwrap_or(i32::MAX));
            out.len += 1;
        }
    }
    out
}

/// The whole of `state` as one batch (the warm start): frame length first,
/// so the exposure fits the new frame. The digital gain is not in it: the
/// caller adds it when it is not the driver's default ([`ControlBatch::push`]).
pub fn batch_of(state: &ControlState) -> ControlBatch {
    let mut batch = ControlBatch::new();
    batch.push(ControlWrite::FrameLength(state.frame_length));
    batch.push(ControlWrite::Exposure(state.exposure));
    batch.push(ControlWrite::AnalogueGain(state.analogue_gain));
    batch
}

/// The batch `controls` carry, in their order; `None` for an unknown id, a
/// negative or out-of-range value, or a control given twice.
pub fn decode(controls: &[ExtControl], height: u32) -> Option<ControlBatch> {
    let mut batch = ControlBatch::new();
    for c in controls {
        let value = u32::try_from(c.value()).ok()?;
        let write = match c.id() {
            CID_VBLANK => ControlWrite::FrameLength(Lines::new(value.checked_add(height)?).ok()?),
            CID_EXPOSURE => ControlWrite::Exposure(Lines::new(value).ok()?),
            CID_ANALOGUE_GAIN => ControlWrite::AnalogueGain(GainCode::new(value).ok()?),
            CID_DIGITAL_GAIN => ControlWrite::DigitalGain(GainCode::new(value).ok()?),
            _ => return None,
        };
        if !batch.push(write) {
            return None;
        }
    }
    Some(batch)
}

/// The driver's ranges, read once at start (QUERY_EXT_CTRL). `None`: no
/// range read. Either the driver has no such control (a permanent answer,
/// [`absent`]): the loops hold it and no write names it; or the
/// query failed twice with a passing error ([`DriverLimits::unread`]): the
/// control is written all the same, in the sensor file's range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriverLimits {
    pub exposure: Option<ControlInfo>,
    pub analogue_gain: Option<ControlInfo>,
    pub vblank: Option<ControlInfo>,
    /// PIXEL_RATE (Hz) and HBLANK (pixels) with the mode set: the two terms
    /// of the driver's line time ([`DriverLimits::line_time_ps`]). `None`:
    /// the driver lacks the control or did not answer; neither is written
    /// or held, so neither is [`Unread`].
    pub pixel_rate: Option<i64>,
    pub hblank: Option<i64>,
    /// The passing error each unread control gave the second time.
    pub unread: Unread,
}

/// The controls whose query failed twice with a passing error (EBUSY,
/// EIO, EAGAIN...), with that error: neither read nor absent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Unread {
    pub exposure: Option<Errno>,
    pub analogue_gain: Option<Errno>,
    pub vblank: Option<Errno>,
}

impl Unread {
    /// The error control `id` gave, `None` when it was answered (or is
    /// not one of the three).
    pub const fn of(&self, id: u32) -> Option<Errno> {
        match id {
            CID_EXPOSURE => self.exposure,
            CID_ANALOGUE_GAIN => self.analogue_gain,
            CID_VBLANK => self.vblank,
            _ => None,
        }
    }

    /// Each unread control: its V4L2 name and its error, frame length
    /// first.
    pub fn list(&self) -> impl Iterator<Item = (&'static str, Errno)> {
        [
            ("VBLANK", self.vblank),
            ("EXPOSURE", self.exposure),
            ("ANALOGUE_GAIN", self.analogue_gain),
        ]
        .into_iter()
        .filter_map(|(name, errno)| errno.map(|e| (name, e)))
    }
}

/// Whether a refused QUERY_EXT_CTRL means the driver has no such control:
/// EINVAL (V4L2's answer for an unknown control) or ENOTTY (the node has
/// no control handler at all). Both are permanent; ENODEV (the device
/// gone) and any other error are not.
pub fn absent(errno: Errno) -> bool {
    errno == Errno::INVAL || errno == Errno::NOTTY
}

/// Where the driver's ranges differ from the files. The files win (F21);
/// the daemon logs a difference once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LimitDifferences {
    /// The driver's exposure maximum is not the file's at the start frame
    /// length (4992 on a kernel without fix B).
    pub exposure_max: bool,
    pub analogue_gain: bool,
    pub frame_length: bool,
    /// The driver's line time, (width + HBLANK) / PIXEL_RATE, is more than
    /// [`LINE_TIME_TOLERANCE_PERMILLE`] thousandths off the file's (a 320 MHz
    /// pixel rate against the file's 304 714 285 Hz: 4.8 %).
    pub line_time: bool,
}

impl LimitDifferences {
    /// Any difference at all.
    pub const fn any(&self) -> bool {
        self.ranges() || self.line_time
    }

    /// A range differs: the narrower of the two holds. The line time is
    /// not a range.
    pub const fn ranges(&self) -> bool {
        self.exposure_max || self.analogue_gain || self.frame_length
    }
}

/// How far the driver's line time may be from the file's before it is a
/// difference: 0.5 %, in thousandths.
pub const LINE_TIME_TOLERANCE_PERMILLE: u64 = 5;

/// The driver's line time and the file's, when they are more than
/// [`LINE_TIME_TOLERANCE_PERMILLE`] apart ([`DriverLimits::line_time_gap`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineTimeGap {
    pub driver_ps: u64,
    pub file_ps: u64,
}

impl LineTimeGap {
    /// The driver's line time over the file's, in percent, signed (a
    /// faster pixel rate: negative).
    pub fn percent(&self) -> f64 {
        (self.driver_ps as f64 / self.file_ps as f64 - 1.0) * 100.0
    }
}

impl DriverLimits {
    /// Reads the three ranges, then PIXEL_RATE and HBLANK, from the sensor
    /// sub-device; each call is traced on `entity`. A permanent refusal
    /// ([`absent`]) is a control
    /// the driver lacks; ENODEV (the device gone) refuses the read; any
    /// other error asks once more, and a second one leaves the control
    /// unread ([`Unread`]).
    pub fn read<K: Kernel>(
        kernel: &mut K,
        sensor: &K::Subdev,
        entity: u32,
        trace: &mut Trace,
    ) -> Result<Self, KernelError> {
        let mut query = |id| -> Result<(Option<ControlInfo>, Option<Errno>), KernelError> {
            let mut asked = 0;
            loop {
                let result = kernel.query_control(sensor, id);
                trace.record(Op::QueryControl, entity, id, &result);
                asked += 1;
                match result {
                    Ok(info) => return Ok((Some(info), None)),
                    Err(e) if e.errno == Errno::NODEV => return Err(e),
                    Err(e) if absent(e.errno) => return Ok((None, None)),
                    Err(e) if asked == 2 => return Ok((None, Some(e.errno))),
                    Err(_) => {}
                }
            }
        };
        let (exposure, exposure_error) = query(CID_EXPOSURE)?;
        let (analogue_gain, gain_error) = query(CID_ANALOGUE_GAIN)?;
        let (vblank, vblank_error) = query(CID_VBLANK)?;
        // The line time's two terms: read-only, never written, so a
        // control that does not answer only leaves the file's line time.
        let (pixel_rate, _) = query(CID_PIXEL_RATE)?;
        let (hblank, _) = query(CID_HBLANK)?;
        Ok(Self {
            exposure,
            analogue_gain,
            vblank,
            pixel_rate: pixel_rate.map(|i| i.default_value),
            hblank: hblank.map(|i| i.default_value),
            unread: Unread {
                exposure: exposure_error,
                analogue_gain: gain_error,
                vblank: vblank_error,
            },
        })
    }

    /// Whether a write may name control `id`: the frame length, exposure
    /// and analogue gain only when the driver has them or did not answer
    /// ([`Unread`]); any other id (the digital gain is read on its own) is
    /// not judged here.
    pub const fn has(&self, id: u32) -> bool {
        let read = match id {
            CID_EXPOSURE => self.exposure.is_some(),
            CID_ANALOGUE_GAIN => self.analogue_gain.is_some(),
            CID_VBLANK => self.vblank.is_some(),
            _ => true,
        };
        read || self.unread.of(id).is_some()
    }

    /// Whether the driver lacks control `id` (a permanent answer): the
    /// loops hold it.
    pub const fn lacks(&self, id: u32) -> bool {
        !self.has(id)
    }

    /// Stops writing control `id`: its own write was refused
    /// ([`crate::stream::Stream::set_controls`]).
    pub fn give_up(&mut self, id: u32) {
        match id {
            CID_EXPOSURE => self.unread.exposure = None,
            CID_ANALOGUE_GAIN => self.unread.analogue_gain = None,
            CID_VBLANK => self.unread.vblank = None,
            _ => {}
        }
    }

    /// The line time the driver's PIXEL_RATE and HBLANK give for an image
    /// `width` pixels wide, in picoseconds: (width + HBLANK) / PIXEL_RATE.
    /// `None`: either is missing, or the rate is not positive.
    pub fn line_time_ps(&self, width: u32) -> Option<u64> {
        let (rate, hblank) = (self.pixel_rate?, self.hblank?);
        if rate <= 0 || hblank < 0 {
            return None;
        }
        let pixels = i128::from(width) + i128::from(hblank);
        let ps = (pixels * 1_000_000_000_000 + i128::from(rate) / 2) / i128::from(rate);
        u64::try_from(ps).ok()
    }

    /// The driver's line time against the file's `mode`, when they are more
    /// than [`LINE_TIME_TOLERANCE_PERMILLE`] apart; `None`: they agree, or
    /// the driver did not say.
    pub fn line_time_gap(&self, mode: &Mode) -> Option<LineTimeGap> {
        let driver_ps = self.line_time_ps(mode.size().w())?;
        let file_ps = mode.line_time().ps();
        let apart = u128::from(driver_ps.abs_diff(file_ps)) * 1000;
        (apart > u128::from(file_ps) * u128::from(LINE_TIME_TOLERANCE_PERMILLE))
            .then_some(LineTimeGap { driver_ps, file_ps })
    }

    /// Compares with the sensor file and `mode` at `frame_length` lines; a
    /// control the driver lacks differs in nothing.
    pub fn differences(
        &self,
        sensor: &SensorDescription,
        mode: &Mode,
        frame_length: Lines,
    ) -> LimitDifferences {
        let h = i64::from(mode.size().h());
        let fl = mode.frame_length();
        let gain = sensor.analogue_gain();
        let exposure_max = i64::from(mode.exposure().max_for(frame_length).get());
        // Gain and frame length: the driver must take every value the file
        // allows (the file's largest frame length is on its step grid:
        // 32764 under a driver maximum of 32767). Exposure: the maximum
        // itself, which tells whether the driver follows the frame length.
        LimitDifferences {
            exposure_max: self.exposure.is_some_and(|e| e.maximum != exposure_max),
            analogue_gain: self.analogue_gain.is_some_and(|g| {
                g.minimum > i64::from(gain.min().get()) || g.maximum < i64::from(gain.max().get())
            }),
            frame_length: self.vblank.is_some_and(|v| {
                v.minimum + h > i64::from(fl.min().get())
                    || v.maximum + h < i64::from(fl.max().get())
            }),
            line_time: self.line_time_gap(mode).is_some(),
        }
    }
}
