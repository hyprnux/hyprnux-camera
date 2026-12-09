//! The loops of one colour stream together, as the daemon runs them: the
//! exposure loop, the white-balance loop and the colour tables, one
//! [`Controller`] of the sensor.
//!
//! - Structure (the sensor file, the mode, the shown area) is taken at
//!   [`Loops::new`], the stream start, and never changes during a stream:
//!   a new sensor file applies at the next stream start.
//! - Tuning (the settings, the calibration) is validated whole when it is
//!   staged and refused whole with the reason; the set in force stays. A
//!   staged set takes over on the first frame at or after `from`, the
//!   frame of the next start of frame, so a frame's decisions never mix two
//!   sets and no frame is dropped.
//! - After the frame whose statistics it got, the loops give the
//!   parameters of the frames to come ([`Loops::output`], [`Loops::ccm`],
//!   [`Loops::lsc`]): the first frame processed with a staged set is the
//!   one after `from`.
//!
//! - The colour settings of the frames to come, from their set in force:
//!   `temperature` and `tint` multiply the white-balance gains by
//!   2^(±0.5·t) (R against B, warmer above 0; G against R and B, magenta
//!   above 0), renormalised so a grey keeps its luminance through the
//!   matrix in force; `hue` turns every colour about the grey axis, the
//!   turn multiplied into the matrix ([`hue_matrix`]); `red-gain` and
//!   `blue-gain` multiply the red and the blue gain after those, with the
//!   same renormalisation; the six mixes (`mix-rg` to `mix-bg`) make a
//!   matrix ([`mix_matrix`]) that multiplies after the sensor's and before
//!   the hue turn ([`free_matrix`]: hue × mixes × sensor); `awb-clip`
//!   keeps or leaves out the zones that clip. At their defaults nothing is
//!   computed: the frames' numbers are the ones without them, bit for bit.
//!
//! Fixed size after [`Loops::new`]: a frame allocates nothing (staging
//! does, outside the frame path).
//!
//! [`Controller`]: hyprnux_camera_stack_sensor::Controller

use thiserror::Error;

use hyprnux_camera_stack_sensor::calib::LSC_NODES;
use hyprnux_camera_stack_sensor::description::{Mode, SensorDescription};
use hyprnux_camera_stack_sensor::settings::{
    CameraSettings, EvenLight, ExposureClamp, SettingsError,
};
use hyprnux_camera_stack_sensor::stats::{FrameStats, GR, UNITS_PER_DN};
use hyprnux_camera_stack_sensor::units::{FrameIndex, GainCode, LineTime, Rect};
use hyprnux_camera_stack_sensor::{Controller, FrameView, Request};

use crate::ae::{Ae, AeError, WarmStart};
use crate::awb::{ApproxLocus, Awb, LocusTable};
use crate::colour::{free_matrix, hue_matrix, mix_matrix, Colour, ColourTuning, LUMA};

/// Tuning the stream refuses whole.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum TuningError {
    #[error(transparent)]
    Settings(#[from] SettingsError),
    #[error("the colour data is for sensor {calibration}, the stream's is {sensor}")]
    Sensor { calibration: String, sensor: String },
}

/// What the frames to come are processed with, besides the CCM and the
/// shading grids.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Output {
    /// The frame whose statistics gave it.
    pub frame: FrameIndex,
    /// R, G, B white-balance gains (G = 1, unless `temperature` or `tint`
    /// moved them).
    pub wb_gains: [f64; 3],
    /// The white point, when calibrated or set by hand.
    pub mired: Option<f64>,
    pub uncalibrated: bool,
    /// A manual temperature on the approximate locus (no measured one).
    pub approximate: bool,
    /// The tone curve's mid-tone lift (≥ 1; 1 without the guard).
    pub midtone_lift: f64,
    /// `even-light` in force: the tone curve's shoulder reads "strong"
    /// here (the AE treats it as "mild").
    pub even_light: EvenLight,
}

/// Colour tuning ready to take over: its locus's candidates computed, and
/// the approximate locus a manual temperature takes without one.
#[derive(Debug, Clone, PartialEq)]
struct Prepared {
    colour: ColourTuning,
    table: Option<LocusTable>,
    approx: ApproxLocus,
}

impl Prepared {
    fn new(colour: ColourTuning) -> Prepared {
        let table = colour.data.locus().map(LocusTable::new);
        let approx = ApproxLocus::new(&colour.data);
        Prepared {
            colour,
            table,
            approx,
        }
    }
}

/// The white-balance gains × 2^(±0.5·t) for `temperature` t and `tint` τ,
/// renormalised so a grey keeps its luminance through `ccm`; `None` at
/// 0 and 0.
fn shifted(gains: [f64; 3], temperature: f64, tint: f64, ccm: &[[f64; 3]; 3]) -> Option<[f64; 3]> {
    if temperature == 0.0 && tint == 0.0 {
        return None;
    }
    let f = [
        (0.5 * (temperature + tint)).exp2(),
        (-0.5 * tint).exp2(),
        (0.5 * (tint - temperature)).exp2(),
    ];
    let y = luminance_ratio(f, ccm);
    Some(std::array::from_fn(|j| gains[j] * f[j] / y))
}

/// The matrix of `settings`' six mixes, `None` when all are 0.
fn mixes(settings: &CameraSettings) -> Option<[[f64; 3]; 3]> {
    mix_matrix(
        settings.mix_rg.get(),
        settings.mix_rb.get(),
        settings.mix_gr.get(),
        settings.mix_gb.get(),
        settings.mix_br.get(),
        settings.mix_bg.get(),
    )
}

/// A grey (1, 1, 1) after gains `f` is `f`; its luminance after the matrix,
/// L · M · f, against the plain grey's, L · M · 1 (1 when the matrix's rows
/// sum to 1).
fn luminance_ratio(f: [f64; 3], ccm: &[[f64; 3]; 3]) -> f64 {
    let luminance = |v: [f64; 3]| -> f64 {
        (0..3)
            .map(|i| LUMA[i] * (0..3).map(|j| ccm[i][j] * v[j]).sum::<f64>())
            .sum()
    };
    luminance(f) / luminance([1.0; 3])
}

/// The white-balance gains with the red one × `red` and the blue one ×
/// `blue` (`red-gain`, `blue-gain`), renormalised as [`shifted`] does so a
/// grey keeps its luminance through `ccm`; `None` at 1 and 1.
fn scaled(gains: [f64; 3], red: f64, blue: f64, ccm: &[[f64; 3]; 3]) -> Option<[f64; 3]> {
    if red == 1.0 && blue == 1.0 {
        return None;
    }
    let f = [red, 1.0, blue];
    let y = luminance_ratio(f, ccm);
    Some(std::array::from_fn(|j| gains[j] * f[j] / y))
}

/// The loops of one stream.
#[derive(Debug, Clone)]
pub struct Loops {
    sensor: SensorDescription,
    mode: Mode,
    /// The line time in use: the file's, then the one the frame clock
    /// measured ([`Loops::line_time_in_use`]).
    line: LineTime,
    unity: f64,
    ae: Ae,
    awb: Awb,
    colour: Colour,
    settings: CameraSettings,
    calibration: Prepared,
    staged_settings: Option<(CameraSettings, FrameIndex)>,
    staged_calibration: Option<(Prepared, FrameIndex)>,
    output: Output,
    /// The `hue` turn in force (`None` at 0), the six mixes in force
    /// (`None` when all are 0), and the matrix of the frames to come with
    /// them.
    hue: Option<[[f64; 3]; 3]>,
    mix: Option<[[f64; 3]; 3]>,
    ccm: [[f64; 3]; 3],
}

impl Loops {
    /// The loops of a stream of `mode`, metering `shown`, with `settings`
    /// and `colour` in force from its first frame: the sensor's colour
    /// data and the strength of its matrices ([`ColourTuning`]), or a
    /// module's calibration alone (`Option<Calibration>`, its matrices at
    /// full strength).
    pub fn new(
        sensor: &SensorDescription,
        mode: &Mode,
        shown: Option<Rect>,
        warm: Option<WarmStart>,
        settings: CameraSettings,
        colour: impl Into<ColourTuning>,
    ) -> Result<Loops, LoopsError> {
        let colour = colour.into();
        let mut ae = Ae::new(sensor, mode, shown, warm)?;
        settings.fits(sensor, mode).map_err(TuningError::from)?;
        check_sensor(sensor, &colour)?;
        ae.apply(&settings);
        let white = f64::from(sensor.black_level().white_stats()[GR]) / UNITS_PER_DN as f64;
        let calibration = Prepared::new(colour);
        let mut awb = Awb::new(white);
        awb.set_clip(settings.awb_clip);
        let output = Output {
            frame: FrameIndex::ZERO,
            wb_gains: awb.gains(calibration.colour.data.locus()).gains,
            mired: None,
            uncalibrated: calibration.colour.data.locus().is_none(),
            approximate: false,
            midtone_lift: 1.0,
            even_light: settings.even_light,
        };
        let colour = Colour::new();
        let hue = hue_matrix(settings.hue.get());
        let mix = mixes(&settings);
        let ccm = free_matrix(hue, mix, &colour.ccm());
        Ok(Loops {
            sensor: sensor.clone(),
            mode: mode.clone(),
            line: mode.line_time(),
            unity: f64::from(sensor.analogue_gain().unity().get()),
            ae,
            awb,
            colour,
            settings,
            calibration,
            staged_settings: None,
            staged_calibration: None,
            output,
            hue,
            mix,
            ccm,
        })
    }

    /// The sensor's digital gain code the settings in force ask for.
    pub const fn sensor_digital_gain(&self) -> GainCode {
        self.ae.sensor_digital_gain()
    }

    /// Holds the controls the driver lacks ([`Ae::pin`]).
    pub fn pin(&mut self, pinned: crate::ladder::Pinned) {
        self.ae.pin(pinned);
    }

    /// Validates `settings` against the stream's sensor file and stages
    /// them for the frames from `from` on; refused whole, nothing changes.
    /// A manual exposure the sensor file accepts but that no longer fits
    /// the 15 fps frame of the line time in use is cut first, as the one
    /// in force is ([`Loops::line_time_in_use`]), so the rest of
    /// the reload still passes; the cut is returned for the journal,
    /// `None` when nothing was cut. A value the sensor file refuses stays
    /// refused whole.
    pub fn stage_settings(
        &mut self,
        mut settings: CameraSettings,
        from: FrameIndex,
    ) -> Result<Option<ExposureClamp>, TuningError> {
        let cut = match settings.fits(&self.sensor, &self.mode) {
            Ok(()) => settings.clamp_exposure_at(&self.mode, self.line),
            Err(_) => None,
        };
        settings.fits_at(&self.sensor, &self.mode, self.line)?;
        self.staged_settings = Some((settings, from));
        Ok(cut)
    }

    /// The frame clock measured `line`: the manual exposure of
    /// the settings in force, and of a staged set, is checked again with
    /// it, and cut to the largest that fits the 15 fps frame when it no
    /// longer does; a reload is cut the same way from now on
    /// ([`Loops::stage_settings`]). Returns the cut for the journal (the
    /// one in force first); `None` when nothing was cut. No setting file
    /// is touched.
    pub fn line_time_in_use(&mut self, line: LineTime) -> Option<ExposureClamp> {
        self.line = line;
        let mut cut = self.settings.clamp_exposure_at(&self.mode, line);
        if cut.is_some() {
            self.ae.apply(&self.settings);
        }
        if let Some((staged, _)) = self.staged_settings.as_mut() {
            cut = cut.or(staged.clamp_exposure_at(&self.mode, line));
        }
        cut
    }

    /// Stages `colour` (the sensor's colour data and its matrices'
    /// strength, the plan's calibration class: `ccm-*`, `locus-*`,
    /// `ccm-fallback-kelvin`, `shading-*`, `matrix`; or a module's
    /// calibration alone, `None` when its file is gone) for the frames
    /// from `from` on; data for another sensor is refused.
    pub fn stage_calibration(
        &mut self,
        colour: impl Into<ColourTuning>,
        from: FrameIndex,
    ) -> Result<(), TuningError> {
        let colour = colour.into();
        check_sensor(&self.sensor, &colour)?;
        self.staged_calibration = Some((Prepared::new(colour), from));
        Ok(())
    }

    pub const fn settings(&self) -> &CameraSettings {
        &self.settings
    }

    /// The colour data and matrix strength in force.
    pub const fn colour(&self) -> &ColourTuning {
        &self.calibration.colour
    }

    pub const fn ae(&self) -> &Ae {
        &self.ae
    }

    pub const fn output(&self) -> &Output {
        &self.output
    }

    /// The colour matrix of the frames to come, the `hue` turn in it.
    pub const fn ccm(&self) -> [[f64; 3]; 3] {
        self.ccm
    }

    pub const fn lsc(&self) -> &[[f32; LSC_NODES]; 4] {
        self.colour.lsc()
    }

    /// Puts the staged sets due on `frame` in force.
    fn take_staged(&mut self, frame: FrameIndex) {
        if let Some((settings, from)) = self.staged_settings {
            if frame >= from {
                self.settings = settings;
                self.ae.apply(&settings);
                self.awb.set_clip(settings.awb_clip);
                self.hue = hue_matrix(settings.hue.get());
                self.mix = mixes(&settings);
                self.staged_settings = None;
            }
        }
        if self
            .staged_calibration
            .as_ref()
            .is_some_and(|(_, from)| frame >= *from)
        {
            if let Some((prepared, _)) = self.staged_calibration.take() {
                self.calibration = prepared;
                self.awb.restart();
                self.colour.invalidate();
            }
        }
    }
}

/// What [`Loops::new`] refuses.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum LoopsError {
    #[error(transparent)]
    Ae(#[from] AeError),
    #[error(transparent)]
    Tuning(#[from] TuningError),
}

fn check_sensor(sensor: &SensorDescription, colour: &ColourTuning) -> Result<(), TuningError> {
    match colour.data.sensor() {
        Some(name) if name != sensor.name() => Err(TuningError::Sensor {
            calibration: name.to_string(),
            sensor: sensor.name().to_string(),
        }),
        _ => Ok(()),
    }
}

impl Controller for Loops {
    fn on_frame(&mut self, view: &FrameView, stats: &FrameStats) -> Option<Request> {
        self.take_staged(view.landing.frame);
        let request = self.ae.on_frame(view, stats);
        let colour = &self.calibration.colour;
        let locus = colour.data.locus();
        if view.usable {
            let calibrated = locus.zip(self.calibration.table.as_ref());
            self.awb.update_with(
                stats,
                calibrated,
                Some(&self.calibration.approx),
                self.settings.white_balance,
                self.ae.error_ev(),
            );
        }
        let white = self.awb.gains(locus);
        let had = view.controls.state;
        // The total gain counts the sensor's digital gain against the
        // driver's default (× 1 there).
        let gain = f64::from(had.analogue_gain.get()) / self.unity
            * self.ae.digital_gain()
            * self.sensor.digital_gain().ratio(had.digital_gain);
        self.colour.update(colour, white.mired, gain);
        self.ccm = free_matrix(self.hue, self.mix, &self.colour.ccm());
        let s = &self.settings;
        let wb_gains = shifted(white.gains, s.temperature.get(), s.tint.get(), &self.ccm)
            .unwrap_or(white.gains);
        let wb_gains =
            scaled(wb_gains, s.red_gain.get(), s.blue_gain.get(), &self.ccm).unwrap_or(wb_gains);
        self.output = Output {
            frame: view.landing.frame,
            wb_gains,
            mired: white.mired,
            uncalibrated: white.uncalibrated,
            approximate: white.approximate,
            midtone_lift: self.ae.midtone_lift(),
            even_light: s.even_light,
        };
        request
    }

    fn digital_gain(&self) -> Option<GainCode> {
        Some(self.ae.sensor_digital_gain())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use hyprnux_camera_stack_sensor::settings::{MixBg, MixRg};

    use super::*;
    use crate::colour::GENERIC_MATRIX;

    const EYE: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// The luminance of the grey the gains `new` over `old` make, after
    /// the matrix `ccm`, against the plain grey's.
    fn grey_luminance(new: [f64; 3], old: [f64; 3], ccm: &[[f64; 3]; 3]) -> f64 {
        let ratio: [f64; 3] = std::array::from_fn(|j| new[j] / old[j]);
        let out: [f64; 3] =
            std::array::from_fn(|i| (0..3).map(|j| ccm[i][j] * ratio[j]).sum::<f64>());
        (0..3).map(|i| LUMA[i] * out[i]).sum()
    }

    #[test]
    fn six_mixes_at_zero_are_no_matrix_and_any_other_is_a_matrix_of_unit_rows() {
        assert_eq!(mixes(&CameraSettings::default()), None);
        let settings = CameraSettings {
            mix_rg: MixRg::new(0.2).unwrap(),
            mix_bg: MixBg::new(-0.1).unwrap(),
            ..CameraSettings::default()
        };
        let m = mixes(&settings).unwrap();
        // mix-xy is the share of y added to the output x: row x, column y.
        assert_eq!(m[0][1], 0.2);
        assert_eq!(m[2][1], -0.1);
        assert_eq!(m[0][2], 0.0);
        assert_eq!(m[1], [0.0, 1.0, 0.0]);
        for row in m {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-15, "{row:?}");
        }
    }

    #[test]
    fn white_gains_at_one_and_one_are_left_alone() {
        assert_eq!(scaled([1.7, 1.0, 1.9], 1.0, 1.0, &EYE), None);
        assert_eq!(scaled([1.7, 1.0, 1.9], 1.0, 1.0, &GENERIC_MATRIX), None);
    }

    #[test]
    fn the_red_and_blue_gains_multiply_their_white_gain_and_keep_a_grey_s_luminance() {
        let white = [1.7, 1.0, 1.9];
        for ccm in [EYE, GENERIC_MATRIX] {
            for (red, blue) in [(1.25, 1.0), (1.0, 0.8), (1.25, 0.8), (0.5, 2.0)] {
                let out = scaled(white, red, blue, &ccm).unwrap();
                // The luminance of a grey through the matrix is kept.
                let kept = grey_luminance(out, white, &ccm);
                assert!((kept - 1.0).abs() < 1e-4, "{red} {blue}: {kept}");
                // Red and blue keep their ratio to green as asked.
                assert!((out[0] / out[1] / (white[0] / white[1]) - red).abs() < 1e-12);
                assert!((out[2] / out[1] / (white[2] / white[1]) - blue).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn the_luminance_renormalisation_is_the_one_the_temperature_shift_uses() {
        let white = [1.7, 1.0, 1.9];
        // With the identity matrix the ratio is L . f, written out.
        let (red, blue) = (1.25, 0.8);
        let y = LUMA[0] * red + LUMA[1] + LUMA[2] * blue;
        let out = scaled(white, red, blue, &EYE).unwrap();
        let want = [white[0] * red / y, white[1] / y, white[2] * blue / y];
        for (o, w) in out.iter().zip(want) {
            assert!((o - w).abs() < 1e-14, "{out:?} vs {want:?}");
        }
        // `shifted` kept its arithmetic: at t, tau its factors over the ratio.
        let (t, tau): (f64, f64) = (0.4, -0.2);
        let f = [
            (0.5 * (t + tau)).exp2(),
            (-0.5 * tau).exp2(),
            (0.5 * (tau - t)).exp2(),
        ];
        let y = LUMA[0] * f[0] + LUMA[1] * f[1] + LUMA[2] * f[2];
        let out = shifted(white, t, tau, &EYE).unwrap();
        for (j, ((o, w), f)) in out.iter().zip(white).zip(f).enumerate() {
            assert!((o - w * f / y).abs() < 1e-14, "{j}");
        }
        assert_eq!(shifted(white, 0.0, 0.0, &EYE), None);
    }
}
