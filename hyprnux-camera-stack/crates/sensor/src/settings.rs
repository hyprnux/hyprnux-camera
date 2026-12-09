//! What a person (the `config.toml` files, [`crate::config`]) or an
//! application (PipeWire camera properties) may set on a camera: one type,
//! every value a checked newtype, bounded by the sensor file with
//! [`CameraSettings::fits`] before the loops take it. The loops apply it
//! from the frame after the next start of frame.
//!
//! The files name these values by their keys (`brightness`, `exposure-us`,
//! …); [`crate::config::Key`] lists them with their defaults. The Rust names
//! stay those of the code before the files: `ev_comp` is the key
//! `brightness`.

use thiserror::Error;

use crate::description::{FrameLengthRange, GainRange, Mode, SensorDescription};
use crate::units::{LineTime, Lines, RangeError};

fn check(what: &'static str, value: f64, min: f64, max: f64) -> Result<(), RangeError> {
    // NaN fails both comparisons.
    if value >= min && value <= max {
        Ok(())
    } else {
        Err(RangeError {
            what,
            value,
            min,
            max,
        })
    }
}

/// The frame-rate floor of "slow in the dark", fps.
pub const SLOW_FPS: f64 = 15.0;

/// The longest frame at [`SLOW_FPS`] on the mode's frame-length steps, at
/// least the shortest (4760 lines on the OV08X40).
pub fn slow_frame_length(mode: &Mode) -> Lines {
    slow_frame_length_at(mode.frame_length(), mode.line_time())
}

/// [`slow_frame_length`] for a line time other than the file's: the one
/// the frame clock measured.
pub fn slow_frame_length_at(range: FrameLengthRange, line_time: LineTime) -> Lines {
    let lines = 1e9 / (SLOW_FPS * line_time.ps() as f64 / 1000.0);
    let (min, step) = (range.min().get(), range.step().get());
    let above = (lines - f64::from(min)).max(0.0) as u32 / step * step;
    Lines::saturating(min + above).min(range.max())
}

/// Defines a number newtype checked against a closed range.
macro_rules! bounded {
    ($(#[$doc:meta])* $name:ident, $what:literal, $min:literal, $max:literal, $neutral:literal) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
        pub struct $name(f64);

        impl $name {
            pub const MIN: f64 = $min;
            pub const MAX: f64 = $max;
            /// The value that changes nothing.
            pub const NEUTRAL: $name = $name($neutral);

            pub fn new(value: f64) -> Result<$name, RangeError> {
                check($what, value, Self::MIN, Self::MAX).map(|()| $name(value))
            }

            pub const fn get(self) -> f64 {
                self.0
            }
        }
    };
}

bounded!(
    /// Exposure compensation, −2..=2 EV: the file's `brightness`. With
    /// automatic exposure it moves the exposure target by 2^EV; with a
    /// locked or manual exposure it is a digital gain of 2^EV. 0 is the
    /// plain metered exposure; [`EvComp::DEFAULT`], 0.75, is the shipped
    /// look.
    EvComp,
    "brightness (EV)",
    -2.0,
    2.0,
    0.0
);

impl EvComp {
    /// The shipped look's brightness: +0.75 EV.
    pub const DEFAULT: EvComp = EvComp(0.75);
}

bounded!(
    /// The tone curve's contrast, 0..=2, neutral 1.
    Contrast,
    "contrast",
    0.0,
    2.0,
    1.0
);
bounded!(
    /// The tone curve's gamma, 0.1..=10, neutral 2.2.
    Gamma,
    "gamma",
    0.1,
    10.0,
    2.2
);
bounded!(
    /// The colour saturation, 0..=4, neutral 1 (in the colour matrix).
    Saturation,
    "saturation",
    0.0,
    4.0,
    1.0
);

bounded!(
    /// Livens dull colours and spares vivid ones, −1..=2, neutral 0 (a
    /// step after the colour matrix; 0 skips it).
    Vibrance,
    "vibrance",
    -1.0,
    2.0,
    0.0
);
bounded!(
    /// The amount of the luma unsharp step on the full pipeline's tail,
    /// 0..=4, neutral 0 (0 skips the step by a branch).
    Sharpness,
    "sharpness",
    0.0,
    4.0,
    0.0
);
bounded!(
    /// The strength of the spatial denoise (S7), 0..=2: 0 is off, 1
    /// ([`Denoise::DEFAULT`]) today's S7 exactly.
    Denoise,
    "denoise",
    0.0,
    2.0,
    0.0
);

impl Denoise {
    /// Today's spatial denoise, exactly.
    pub const DEFAULT: Denoise = Denoise(1.0);
}

bounded!(
    /// The strength of the noise reduction over time (S6), 0.25..=2,
    /// neutral 1: today's S6 exactly.
    TemporalStrength,
    "temporal strength",
    0.25,
    2.0,
    1.0
);
bounded!(
    /// Cooler (below 0) or warmer (above 0) on top of the white balance,
    /// −1..=1, neutral 0: the gains × 2^(±0.5·t), renormalised.
    Temperature,
    "temperature",
    -1.0,
    1.0,
    0.0
);
bounded!(
    /// Green (below 0) against magenta (above 0) on top of the white
    /// balance, −1..=1, neutral 0: the G gain against R and B, renormalised.
    Tint,
    "tint",
    -1.0,
    1.0,
    0.0
);
bounded!(
    /// A gain on the red white-balance gain, 0.5..=2, neutral 1: the gains
    /// with the red one × it, renormalised like the temperature.
    RedGain,
    "red gain",
    0.5,
    2.0,
    1.0
);
bounded!(
    /// A gain on the blue white-balance gain, 0.5..=2, neutral 1: the gains
    /// with the blue one × it, renormalised like the temperature.
    BlueGain,
    "blue gain",
    0.5,
    2.0,
    1.0
);
bounded!(
    /// The share of green added to the red output (`mix-rg`), −0.5..=0.5,
    /// neutral 0: row r, column g of the free colour matrix.
    MixRg,
    "mix-rg",
    -0.5,
    0.5,
    0.0
);
bounded!(
    /// The share of blue added to the red output (`mix-rb`), −0.5..=0.5,
    /// neutral 0: row r, column b of the free colour matrix.
    MixRb,
    "mix-rb",
    -0.5,
    0.5,
    0.0
);
bounded!(
    /// The share of red added to the green output (`mix-gr`), −0.5..=0.5,
    /// neutral 0: row g, column r of the free colour matrix.
    MixGr,
    "mix-gr",
    -0.5,
    0.5,
    0.0
);
bounded!(
    /// The share of blue added to the green output (`mix-gb`), −0.5..=0.5,
    /// neutral 0: row g, column b of the free colour matrix.
    MixGb,
    "mix-gb",
    -0.5,
    0.5,
    0.0
);
bounded!(
    /// The share of red added to the blue output (`mix-br`), −0.5..=0.5,
    /// neutral 0: row b, column r of the free colour matrix.
    MixBr,
    "mix-br",
    -0.5,
    0.5,
    0.0
);
bounded!(
    /// The share of green added to the blue output (`mix-bg`), −0.5..=0.5,
    /// neutral 0: row b, column g of the free colour matrix.
    MixBg,
    "mix-bg",
    -0.5,
    0.5,
    0.0
);
bounded!(
    /// A turn of every colour about the grey axis, −180..=180°, neutral 0
    /// (a rotation multiplied into the colour matrix).
    Hue,
    "hue (degrees)",
    -180.0,
    180.0,
    0.0
);

/// The share of clipped quads, in percent of the whole frame, above which
/// the exposure goes down: 0.1..=10.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct ClipShare(f64);

impl ClipShare {
    pub const MIN: f64 = 0.1;
    pub const MAX: f64 = 10.0;
    /// Today's guard: 0.5 % of the quads.
    pub const DEFAULT: ClipShare = ClipShare(0.5);

    pub fn new(percent: f64) -> Result<ClipShare, RangeError> {
        check("highlights (%)", percent, Self::MIN, Self::MAX).map(|()| ClipShare(percent))
    }

    /// In percent.
    pub const fn get(self) -> f64 {
        self.0
    }
}

/// The key `highlights`: how much of the frame may burn before the
/// exposure goes down.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Highlights {
    /// No highlight guard.
    Off,
    /// At most this share clips.
    Clip(ClipShare),
}

impl Default for Highlights {
    /// Today's guard, 0.5 %.
    fn default() -> Highlights {
        Highlights::Clip(ClipShare::DEFAULT)
    }
}

/// The key `even-light`: the highlight guard and the mid-tone lift.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EvenLight {
    /// Neither the guard's extra EV nor the lift.
    Off,
    /// Today's guard and lift.
    #[default]
    Mild,
    /// Mild, and a softer shoulder keeps the whites from clipping.
    Strong,
}

/// The key `digital-gain`: the sensor's own digital gain register.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DigitalGain {
    /// As the driver sets it (today's).
    #[default]
    Sensor,
    /// Unity (×1); the analogue gain takes over.
    Unity,
    /// Twice the unity code (×2), brought into the sensor's codes.
    Double,
    /// Four times the unity code (×4), brought into the sensor's codes.
    Quadruple,
}

impl DigitalGain {
    /// The level as a multiple of the unity code: `None` for `Sensor`
    /// (the driver's own code), else 1, 2 or 4.
    pub const fn times(self) -> Option<u32> {
        match self {
            DigitalGain::Sensor => None,
            DigitalGain::Unity => Some(1),
            DigitalGain::Double => Some(2),
            DigitalGain::Quadruple => Some(4),
        }
    }
}

/// The key `reduction`: how a smaller output averages the sensor's pixels.
/// `Auto` is the planner's own choice per size (today's); the others are
/// the planner's modes, as a preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Reduction {
    #[default]
    Auto,
    Block4,
    Footprint,
    DemosaicArea,
    DemosaicCubic,
}

/// The key `min-size`: the smallest size the relay offers to applications.
/// `Off` offers every size of the camera from 320x240 up. The default is
/// 1280x720 ([`MinSize::DEFAULT`]): a browser that asks for 640x480 gets
/// 720p.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MinSize {
    Off,
    At { width: u32, height: u32 },
}

impl Default for MinSize {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl MinSize {
    /// The shipped value, 1280x720.
    pub const DEFAULT: MinSize = MinSize::At {
        width: 1280,
        height: 720,
    };

    /// The smallest and the largest size the relay offers: a minimum is
    /// inside them.
    pub const FLOOR: (u32, u32) = (320, 240);
    pub const CEILING: (u32, u32) = (1920, 1080);

    /// `"off"` or `"<width>x<height>"` (such as `"1280x720"`), inside
    /// [`MinSize::FLOOR`]..=[`MinSize::CEILING`].
    pub fn from_word(word: &str) -> Option<MinSize> {
        if word == "off" {
            return Some(MinSize::Off);
        }
        let (w, h) = word.split_once('x')?;
        let digits =
            |s: &str| !s.is_empty() && s.len() <= 5 && s.bytes().all(|b| b.is_ascii_digit());
        if !digits(w) || !digits(h) {
            return None;
        }
        let (width, height) = (w.parse().ok()?, h.parse().ok()?);
        let inside = (Self::FLOOR.0..=Self::CEILING.0).contains(&width)
            && (Self::FLOOR.1..=Self::CEILING.1).contains(&height);
        inside.then_some(MinSize::At { width, height })
    }

    /// The word of the files.
    pub fn word(self) -> String {
        match self {
            MinSize::Off => "off".into(),
            MinSize::At { width, height } => format!("{width}x{height}"),
        }
    }

    /// `width` x `height` may be offered.
    pub const fn admits(self, width: u32, height: u32) -> bool {
        match self {
            MinSize::Off => true,
            MinSize::At {
                width: w,
                height: h,
            } => width >= w && height >= h,
        }
    }
}

/// A white-balance temperature, 2800..=6500 K.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Kelvin(u32);

impl Kelvin {
    /// The value `manual` takes when no file names one.
    pub const DEFAULT: Kelvin = Kelvin(5000);

    pub fn new(k: u32) -> Result<Kelvin, RangeError> {
        check("white-balance temperature", f64::from(k), 2800.0, 6500.0).map(|()| Kelvin(k))
    }

    pub const fn get(self) -> u32 {
        self.0
    }

    pub fn mired(self) -> f64 {
        1e6 / f64::from(self.0)
    }
}

/// A manual exposure time, 1..=1 000 000 µs; the sensor file bounds it
/// further ([`CameraSettings::fits`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ExposureUs(u32);

impl ExposureUs {
    /// The value `manual` takes when no file names one.
    pub const DEFAULT: ExposureUs = ExposureUs(10_000);

    pub fn new(us: u32) -> Result<ExposureUs, RangeError> {
        check("exposure time (µs)", f64::from(us), 1.0, 1e6).map(|()| ExposureUs(us))
    }

    pub const fn get(self) -> u32 {
        self.0
    }

    /// The nearest whole number of lines of `line`.
    pub fn lines(self, line: LineTime) -> u32 {
        let ps = u64::from(self.0) * 1_000_000;
        let line = line.ps().max(1);
        ((ps + line / 2) / line).min(u64::from(u32::MAX)) as u32
    }
}

/// A manual analogue gain, × unity, 1..=64; the sensor file bounds it
/// further.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct GainX(f64);

impl GainX {
    /// The value `manual` takes when no file names one: unity.
    pub const DEFAULT: GainX = GainX(1.0);

    pub fn new(gain: f64) -> Result<GainX, RangeError> {
        check("gain", gain, 1.0, 64.0).map(|()| GainX(gain))
    }

    pub const fn get(self) -> f64 {
        self.0
    }

    /// The nearest code of `gain` (unclamped).
    pub fn code(self, gain: &GainRange) -> u32 {
        (self.0 * f64::from(gain.unity().get())).round() as u32
    }
}

/// Who sets a value, as the files name it (`exposure`, `white-balance`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Who {
    /// Its loop.
    #[default]
    Auto,
    /// The value in effect stays.
    Lock,
    /// The file's own value.
    Manual,
}

/// Who sets the exposure.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum ExposureMode {
    /// The exposure loop.
    #[default]
    Auto,
    /// The controls in effect stay.
    Lock,
    Manual {
        exposure_us: ExposureUs,
        gain: GainX,
    },
}

/// Who sets the white balance.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum WhiteBalance {
    /// The white-balance loop.
    #[default]
    Auto,
    /// The white point in effect stays.
    Lock,
    Manual {
        kelvin: Kelvin,
    },
}

/// The flicker the exposure avoids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FlickerMode {
    /// 50 Hz mains unless the detector finds 60 Hz.
    #[default]
    Auto,
    Hz50,
    Hz60,
    /// No flicker steps.
    Off,
}

/// The processing preset (TREATMENT.md 1.2). `full` (the multi-pass
/// pipeline offered as a choice) joins only once it shows a gain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Treatment {
    /// The light path where it serves the stream, else, on an NV12 stream
    /// up to 1080p, the economy profile (the full pipeline with the light
    /// path's stages); any other stream (not NV12, or above 1080p) runs the
    /// full treatment with all the settings. The gain raises `detail` on
    /// the light path and the economy profile.
    Light,
    /// The full pipeline, with its spatial denoise.
    #[default]
    Balanced,
}

/// Smoother or sharper (TREATMENT.md 1.3): one choice, so the spatial
/// denoise and the sharpening are never asked together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Detail {
    /// The preset's own: [`Detail::resolve`].
    #[default]
    Auto,
    Smooth,
    Natural,
    Sharp,
}

impl Detail {
    /// The value in force under `treatment`: `Auto` takes the preset's,
    /// natural for light, smooth for balanced. Never `Auto`.
    pub const fn resolve(self, treatment: Treatment) -> Detail {
        match (self, treatment) {
            (Detail::Auto, Treatment::Light) => Detail::Natural,
            (Detail::Auto, Treatment::Balanced) => Detail::Smooth,
            (chosen, _) => chosen,
        }
    }
}

/// The words the files use for a choice: the one table of each, both ways.
macro_rules! words {
    ($name:ident { $($variant:ident = $word:literal),+ $(,)? }) => {
        impl $name {
            /// The word the files use.
            pub const fn word(self) -> &'static str {
                match self {
                    $($name::$variant => $word),+
                }
            }

            /// The value of a word of the files, if it is one.
            pub fn from_word(word: &str) -> Option<$name> {
                match word {
                    $($word => Some($name::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

words!(Treatment {
    Light = "light",
    Balanced = "balanced"
});
words!(Detail {
    Auto = "auto",
    Smooth = "smooth",
    Natural = "natural",
    Sharp = "sharp"
});
words!(Who {
    Auto = "auto",
    Lock = "lock",
    Manual = "manual"
});
words!(FlickerMode {
    Auto = "auto",
    Hz50 = "50",
    Hz60 = "60",
    Off = "off"
});
words!(EvenLight {
    Off = "off",
    Mild = "mild",
    Strong = "strong"
});
words!(DigitalGain {
    Sensor = "sensor",
    Unity = "unity",
    Double = "2x",
    Quadruple = "4x"
});
// The planner's modes in kebab case (`ReductionMode`'s serde names); its
// `demosaic` (a full-size output only) is no reduction.
words!(Reduction {
    Auto = "auto",
    Block4 = "block4",
    Footprint = "footprint",
    DemosaicArea = "demosaic-area",
    DemosaicCubic = "demosaic-cubic"
});

/// What the GPU path runs for a stream (TREATMENT.md 3.1): the preset, its
/// detail resolved (never `Auto`), and the temporal noise reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Processing {
    pub treatment: Treatment,
    pub detail: Detail,
    pub temporal: bool,
}

impl std::fmt::Display for Processing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "treatment {}, detail {}, temporal {}",
            self.treatment.word(),
            self.detail.word(),
            if self.temporal { "on" } else { "off" }
        )
    }
}

/// Everything a person or an application sets on a camera.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraSettings {
    /// The key `brightness`.
    pub ev_comp: EvComp,
    pub exposure: ExposureMode,
    pub white_balance: WhiteBalance,
    pub flicker: FlickerMode,
    /// The frame lengthens down to 15 fps when the light is low.
    pub slow_in_dark: bool,
    /// The processing: the light path or the full pipeline; a change
    /// rebuilds a running stream live.
    pub treatment: Treatment,
    pub detail: Detail,
    /// Noise reduction over time.
    pub temporal: bool,
    pub contrast: Contrast,
    pub gamma: Gamma,
    pub saturation: Saturation,
    // The keys below came after the first picture; each default leaves
    // that picture as it was (the golden test's baseline).
    pub vibrance: Vibrance,
    pub sharpness: Sharpness,
    pub denoise: Denoise,
    pub temporal_strength: TemporalStrength,
    pub temperature: Temperature,
    pub tint: Tint,
    /// The gain on the red white-balance gain (`red-gain`).
    pub red_gain: RedGain,
    /// The gain on the blue white-balance gain (`blue-gain`).
    pub blue_gain: BlueGain,
    /// The six mixes of the free colour matrix; the diagonal is deduced so
    /// that each row sums to 1.
    pub mix_rg: MixRg,
    pub mix_rb: MixRb,
    pub mix_gr: MixGr,
    pub mix_gb: MixGb,
    pub mix_br: MixBr,
    pub mix_bg: MixBg,
    pub hue: Hue,
    /// The white balance leaves the burnt zones out.
    pub awb_clip: bool,
    pub highlights: Highlights,
    pub even_light: EvenLight,
    /// The sensor's 4x4 site pattern is corrected.
    pub site_pattern: bool,
    pub digital_gain: DigitalGain,
    pub reduction: Reduction,
}

impl Default for CameraSettings {
    /// The code defaults, the same as the shipped `config.toml`: 0.75 EV,
    /// automatic exposure and white balance, flicker auto, slow in the dark
    /// on, balanced processing, detail auto, temporal on, contrast, gamma
    /// and saturation neutral; every later key at today's picture.
    fn default() -> CameraSettings {
        CameraSettings {
            ev_comp: EvComp::DEFAULT,
            exposure: ExposureMode::Auto,
            white_balance: WhiteBalance::Auto,
            flicker: FlickerMode::Auto,
            slow_in_dark: true,
            treatment: Treatment::default(),
            detail: Detail::default(),
            temporal: true,
            contrast: Contrast::NEUTRAL,
            gamma: Gamma::NEUTRAL,
            saturation: Saturation::NEUTRAL,
            vibrance: Vibrance::NEUTRAL,
            sharpness: Sharpness::NEUTRAL,
            denoise: Denoise::DEFAULT,
            temporal_strength: TemporalStrength::NEUTRAL,
            temperature: Temperature::NEUTRAL,
            tint: Tint::NEUTRAL,
            red_gain: RedGain::NEUTRAL,
            blue_gain: BlueGain::NEUTRAL,
            mix_rg: MixRg::NEUTRAL,
            mix_rb: MixRb::NEUTRAL,
            mix_gr: MixGr::NEUTRAL,
            mix_gb: MixGb::NEUTRAL,
            mix_br: MixBr::NEUTRAL,
            mix_bg: MixBg::NEUTRAL,
            hue: Hue::NEUTRAL,
            awb_clip: true,
            highlights: Highlights::default(),
            even_light: EvenLight::default(),
            site_pattern: true,
            digital_gain: DigitalGain::default(),
            reduction: Reduction::default(),
        }
    }
}

/// A setting the sensor file does not allow.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum SettingsError {
    #[error("manual exposure {us} µs is {lines} lines; this sensor allows {min}..={max}")]
    Exposure {
        us: u32,
        lines: u32,
        min: u32,
        max: u32,
    },
    #[error("manual gain code {code}; this sensor allows {min}..={max}")]
    Gain { code: u32, min: u32, max: u32 },
}

impl CameraSettings {
    /// The processing a stream starts with: the preset, `detail` resolved.
    pub const fn processing(&self) -> Processing {
        Processing {
            treatment: self.treatment,
            detail: self.detail.resolve(self.treatment),
            temporal: self.temporal,
        }
    }

    /// Checks the values the sensor file bounds: a manual exposure up to
    /// the 15 fps frame's maximum, a manual gain inside the analogue range.
    /// Lines are counted with the sensor file's line time, the only one
    /// there is before the frame clock has measured one.
    pub fn fits(&self, sensor: &SensorDescription, mode: &Mode) -> Result<(), SettingsError> {
        self.fits_at(sensor, mode, mode.line_time())
    }

    /// [`CameraSettings::fits`] with the line time in use `line`: the
    /// manual exposure's bound is the 15 fps frame's maximum at that line
    /// time.
    pub fn fits_at(
        &self,
        sensor: &SensorDescription,
        mode: &Mode,
        line: LineTime,
    ) -> Result<(), SettingsError> {
        let ExposureMode::Manual { exposure_us, gain } = self.exposure else {
            return Ok(());
        };
        let lines = exposure_us.lines(line);
        let range = mode.exposure();
        let (min, max) = (
            range.min().get(),
            range
                .max_for(slow_frame_length_at(mode.frame_length(), line))
                .get(),
        );
        if !(min..=max).contains(&lines) {
            return Err(SettingsError::Exposure {
                us: exposure_us.get(),
                lines,
                min,
                max,
            });
        }
        let g = sensor.analogue_gain();
        let code = gain.code(g);
        let (min, max) = (g.min().get(), g.max().get());
        if !(min..=max).contains(&code) {
            return Err(SettingsError::Gain { code, min, max });
        }
        Ok(())
    }

    /// Once the line time in use is `line` (the frame clock's):
    /// a manual exposure that no longer fits the 15 fps frame is cut to the
    /// largest that does, and the cut is returned; `None` when nothing was
    /// cut. Only this value is changed, never a file.
    pub fn clamp_exposure_at(&mut self, mode: &Mode, line: LineTime) -> Option<ExposureClamp> {
        let ExposureMode::Manual { exposure_us, gain } = self.exposure else {
            return None;
        };
        let max = mode
            .exposure()
            .max_for(slow_frame_length_at(mode.frame_length(), line))
            .get();
        if exposure_us.lines(line) <= max {
            return None;
        }
        // The largest whole number of µs that [`ExposureUs::lines`] still
        // rounds to `max` lines or fewer: below max + 1/2 line.
        let line_ps = line.ps().max(1);
        let below = (u64::from(max) + 1) * line_ps - line_ps / 2 - 1;
        let to = ExposureUs::new(u32::try_from(below / 1_000_000).ok()?).ok()?;
        self.exposure = ExposureMode::Manual {
            exposure_us: to,
            gain,
        };
        Some(ExposureClamp {
            from: exposure_us,
            to,
        })
    }
}

/// A manual exposure cut to the 15 fps frame of the line time in use
/// ([`CameraSettings::clamp_exposure_at`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExposureClamp {
    pub from: ExposureUs,
    pub to: ExposureUs,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_newtypes_hold_their_ranges() {
        assert!(EvComp::new(-2.0).is_ok() && EvComp::new(2.0).is_ok());
        assert!(EvComp::new(2.5).is_err() && EvComp::new(f64::NAN).is_err());
        assert!(Contrast::new(0.0).is_ok() && Contrast::new(2.01).is_err());
        assert!(Gamma::new(0.1).is_ok() && Gamma::new(0.09).is_err());
        assert!(Gamma::new(10.0).is_ok() && Gamma::new(f64::INFINITY).is_err());
        assert!(Saturation::new(4.0).is_ok() && Saturation::new(-0.1).is_err());
        assert!(Kelvin::new(2800).is_ok() && Kelvin::new(7000).is_err());
        assert!(ExposureUs::new(0).is_err() && ExposureUs::new(1_000_000).is_ok());
        assert!(GainX::new(0.5).is_err() && GainX::new(64.0).is_ok());
        assert!(Vibrance::new(-1.0).is_ok() && Vibrance::new(2.0).is_ok());
        assert!(Vibrance::new(-1.01).is_err() && Vibrance::new(2.01).is_err());
        assert!(Sharpness::new(0.0).is_ok() && Sharpness::new(4.0).is_ok());
        assert!(Sharpness::new(-0.1).is_err() && Sharpness::new(4.1).is_err());
        assert!(Denoise::new(0.0).is_ok() && Denoise::new(2.0).is_ok());
        assert!(Denoise::new(2.1).is_err() && Denoise::new(f64::NAN).is_err());
        assert!(TemporalStrength::new(0.25).is_ok() && TemporalStrength::new(2.0).is_ok());
        assert!(TemporalStrength::new(0.24).is_err() && TemporalStrength::new(2.1).is_err());
        assert!(Temperature::new(-1.0).is_ok() && Temperature::new(1.0).is_ok());
        assert!(Temperature::new(-1.1).is_err() && Temperature::new(1.1).is_err());
        assert!(Tint::new(-1.0).is_ok() && Tint::new(1.0).is_ok());
        assert!(Tint::new(-1.1).is_err() && Tint::new(1.1).is_err());
        assert!(Hue::new(-180.0).is_ok() && Hue::new(180.0).is_ok());
        assert!(Hue::new(180.5).is_err() && Hue::new(-181.0).is_err());
        assert!(ClipShare::new(0.1).is_ok() && ClipShare::new(10.0).is_ok());
        assert!(ClipShare::new(0.09).is_err() && ClipShare::new(10.5).is_err());
    }

    #[test]
    fn the_free_colour_newtypes_hold_their_ranges_and_their_neutrals() {
        // The two white gains: 0.5 to 2, neutral 1.
        assert!(RedGain::new(0.5).is_ok() && RedGain::new(2.0).is_ok());
        assert!(RedGain::new(0.49).is_err() && RedGain::new(2.01).is_err());
        assert!(BlueGain::new(0.5).is_ok() && BlueGain::new(2.0).is_ok());
        assert!(BlueGain::new(0.0).is_err() && BlueGain::new(f64::NAN).is_err());
        assert_eq!(
            (RedGain::NEUTRAL.get(), BlueGain::NEUTRAL.get()),
            (1.0, 1.0)
        );
        // The six mixes: -0.5 to 0.5, neutral 0.
        macro_rules! mix_range {
            ($($ty:ident),*) => {$(
                assert!($ty::new(-0.5).is_ok() && $ty::new(0.5).is_ok());
                assert!($ty::new(-0.51).is_err() && $ty::new(0.51).is_err());
                assert!($ty::new(f64::INFINITY).is_err());
                assert_eq!($ty::NEUTRAL.get(), 0.0);
            )*};
        }
        mix_range!(MixRg, MixRb, MixGr, MixGb, MixBr, MixBg);
        // The default settings are all neutral.
        let settings = CameraSettings::default();
        assert_eq!(settings.red_gain, RedGain::NEUTRAL);
        assert_eq!(settings.mix_bg, MixBg::NEUTRAL);
    }

    #[test]
    fn the_four_digital_gain_levels_are_a_word_and_a_multiple_of_the_unity_code() {
        for (word, level, times) in [
            ("sensor", DigitalGain::Sensor, None),
            ("unity", DigitalGain::Unity, Some(1)),
            ("2x", DigitalGain::Double, Some(2)),
            ("4x", DigitalGain::Quadruple, Some(4)),
        ] {
            assert_eq!(DigitalGain::from_word(word), Some(level), "{word}");
            assert_eq!(level.word(), word);
            assert_eq!(level.times(), times, "{word}");
        }
        assert_eq!(DigitalGain::from_word("3x"), None);
        assert_eq!(DigitalGain::from_word("2X"), None);
        assert_eq!(DigitalGain::default(), DigitalGain::Sensor);
    }

    #[test]
    fn min_size_reads_off_or_a_size_inside_the_ladder() {
        assert_eq!(MinSize::from_word("off"), Some(MinSize::Off));
        let hd = MinSize::from_word("1280x720");
        assert_eq!(
            hd,
            Some(MinSize::At {
                width: 1280,
                height: 720
            })
        );
        assert_eq!(hd.map(MinSize::word).as_deref(), Some("1280x720"));
        for good in ["320x240", "1920x1080", "640x480"] {
            assert!(MinSize::from_word(good).is_some(), "{good}");
        }
        for bad in [
            "",
            "on",
            "1280",
            "1280x",
            "x720",
            "1280X720",
            "1280 x 720",
            "+640x480",
            "1921x1080",
            "1920x1081",
            "319x240",
            "320x239",
            "0x0",
            "99999999x1",
        ] {
            assert_eq!(MinSize::from_word(bad), None, "{bad}");
        }
        let hd = hd.unwrap_or_default();
        assert!(hd.admits(1280, 720) && hd.admits(1920, 1080));
        assert!(!hd.admits(854, 480) && !hd.admits(1920, 640));
        assert!(MinSize::Off.admits(320, 240));
    }

    #[test]
    fn every_later_key_defaults_to_the_picture_of_today() {
        let s = CameraSettings::default();
        assert_eq!(
            (s.vibrance.get(), s.sharpness.get(), s.denoise.get()),
            (0.0, 0.0, 1.0)
        );
        assert_eq!(s.temporal_strength.get(), 1.0);
        assert_eq!(
            (s.temperature.get(), s.tint.get(), s.hue.get()),
            (0.0, 0.0, 0.0)
        );
        assert!(s.awb_clip && s.site_pattern);
        assert_eq!(s.highlights, Highlights::Clip(ClipShare::DEFAULT));
        assert_eq!(ClipShare::DEFAULT.get(), 0.5);
        assert_eq!(s.even_light, EvenLight::Mild);
        assert_eq!(s.digital_gain, DigitalGain::Sensor);
        assert_eq!(s.reduction, Reduction::Auto);
        for mode in [
            Reduction::Auto,
            Reduction::Block4,
            Reduction::Footprint,
            Reduction::DemosaicArea,
            Reduction::DemosaicCubic,
        ] {
            assert_eq!(Reduction::from_word(mode.word()), Some(mode));
        }
        assert_eq!(Reduction::from_word("demosaic"), None);
        assert_eq!(Reduction::from_word("even-ceil"), None);
    }

    #[test]
    fn detail_auto_follows_the_preset() {
        assert_eq!(Detail::Auto.resolve(Treatment::Light), Detail::Natural);
        assert_eq!(Detail::Auto.resolve(Treatment::Balanced), Detail::Smooth);
        for chosen in [Detail::Smooth, Detail::Natural, Detail::Sharp] {
            assert_eq!(chosen.resolve(Treatment::Light), chosen);
            assert_eq!(chosen.resolve(Treatment::Balanced), chosen);
        }
    }

    /// The 15 fps frame of a line time other than the file's: the
    /// file's own gives the file's frame, 13.3 µs gives 5012 lines (66.67 ms
    /// is 5012.5 lines, on the steps of 4).
    #[test]
    fn the_slow_frame_follows_the_line_time_it_is_given() {
        let sensor = crate::shipped_ov08x40();
        let mode = &sensor.modes()[0];
        let range = mode.frame_length();
        assert_eq!(
            slow_frame_length_at(range, mode.line_time()),
            slow_frame_length(mode)
        );
        let measured = LineTime::from_ps(13_300_000).unwrap();
        assert_eq!(slow_frame_length_at(range, measured).get(), 5012);
    }

    /// The manual exposure's bound is the 15 fps frame at the line
    /// time in use. 66 584 µs is the file's maximum (4756 lines of 14 µs);
    /// at the file's line, or 10 % over it (15.4 µs, 4324 lines, exactly
    /// the maximum), it still fits and nothing changes; at 15.8 µs the
    /// frame is 4216 lines, the most 4212, and the exposure is cut to the
    /// largest that fits, 66 557 µs.
    #[test]
    fn a_manual_exposure_is_cut_to_the_frame_of_the_measured_line() {
        let sensor = crate::shipped_ov08x40();
        let mode = &sensor.modes()[0];
        let manual = |us| CameraSettings {
            exposure: ExposureMode::Manual {
                exposure_us: ExposureUs::new(us).unwrap_or_else(|e| panic!("{e}")),
                gain: GainX::DEFAULT,
            },
            ..CameraSettings::default()
        };
        let line = |ps| LineTime::from_ps(ps).unwrap_or_else(|e| panic!("{e}"));
        for ps in [14_000_000, 15_400_000] {
            let mut settings = manual(66_584);
            assert_eq!(settings.fits_at(&sensor, mode, line(ps)), Ok(()), "{ps}");
            assert_eq!(settings.clamp_exposure_at(mode, line(ps)), None, "{ps}");
            assert_eq!(settings, manual(66_584), "{ps}");
        }
        let measured = line(15_800_000);
        let mut settings = manual(66_584);
        assert!(matches!(
            settings.fits_at(&sensor, mode, measured),
            Err(SettingsError::Exposure { lines: 4214, .. })
        ));
        // The file's own line still judges the same value as before.
        assert_eq!(settings.fits(&sensor, mode), Ok(()));
        let cut = settings.clamp_exposure_at(mode, measured).unwrap();
        assert_eq!(cut.from.get(), 66_584);
        assert_eq!(cut.to.get(), 66_557);
        assert_eq!(settings, manual(66_557));
        assert_eq!(settings.fits_at(&sensor, mode, measured), Ok(()));
        // One microsecond more is a line too many: the cut is the largest.
        assert!(manual(66_558).fits_at(&sensor, mode, measured).is_err());
        // Cut once: the same line again changes nothing.
        assert_eq!(settings.clamp_exposure_at(mode, measured), None);
        // An automatic exposure has no bound to cut.
        let mut auto = CameraSettings::default();
        assert_eq!(auto.clamp_exposure_at(mode, measured), None);
    }

    #[test]
    fn the_sensor_file_bounds_manual_values() {
        let sensor = crate::shipped_ov08x40();
        let mode = &sensor.modes()[0];
        assert_eq!(slow_frame_length(mode).get(), 4760);
        let manual = |us, gain| CameraSettings {
            exposure: ExposureMode::Manual {
                exposure_us: ExposureUs::new(us).unwrap_or_else(|e| panic!("{e}")),
                gain: GainX::new(gain).unwrap_or_else(|e| panic!("{e}")),
            },
            ..CameraSettings::default()
        };
        // 66 584 µs = 4756 lines of 14 µs: the 15 fps frame's maximum.
        assert_eq!(manual(66_584, 15.5).fits(&sensor, mode), Ok(()));
        assert!(matches!(
            manual(66_600, 1.0).fits(&sensor, mode),
            Err(SettingsError::Exposure { lines: 4757, .. })
        ));
        assert!(matches!(
            manual(10_000, 16.0).fits(&sensor, mode),
            Err(SettingsError::Gain { code: 2048, .. })
        ));
        assert!(matches!(
            manual(20, 1.0).fits(&sensor, mode),
            Err(SettingsError::Exposure { lines: 1, .. })
        ));
    }
}
