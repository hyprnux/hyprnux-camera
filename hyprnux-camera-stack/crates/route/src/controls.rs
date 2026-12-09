//! The frame's controls of a path (TREATMENT.md): the words of the
//! frame's parameter block that the settings give the full pipeline.
//!
//! - [`controls_of`]: vibrance, sharpness, denoise, temporal and its
//!   strength, taken as they are; a change applies on the next frame.
//! - [`economy_controls`]: under `treatment = "light"`, on an NV12 stream
//!   the light path does not serve, the full pipeline runs the light path's
//!   stages, so the controls come from `temporal` and `detail` only.
//!
//! What the gain changes. The picture's grain grows with the sensor's gain,
//! so the smoothing follows it, with two rules and no new setting:
//! - the full pipeline ([`follow_gain`]): from [`G_KNEE`] to [`G_FULL`] the
//!   spatial filter widens (S7's σ), and the temporal blend leans harder
//!   when `temporal` is on. A pure function of the settings' controls and
//!   the gain, evaluated on every frame;
//! - the light path and the economy profile ([`Floor`], [`floor_for`]): the
//!   gain imposes a floor on `detail` (natural from [`G_NATURAL`], smooth
//!   from [`G_SMOOTH`]), in steps with a hysteresis; the step is held by the
//!   stream's loop ([`FloorTrack`], a few frames at the new level before it
//!   moves), and a step is a live change of `detail`.
//!
//! The gain `g` of both is the stream's analogue gain over the unity code
//! (1.0 = unity), times the sensor's digital gain over the driver's default
//! (1 unless `digital-gain = "unity"`): the daemon's `Tuning::analogue_gain`.
//! At or below [`G_KNEE`] every value is the settings' own.

use hyprnux_camera_stack_isp::FrameControls;
use hyprnux_camera_stack_sensor::settings::{CameraSettings, Detail, Treatment};

/// The gain under which the smoothing does not follow it.
pub const G_KNEE: f64 = 2.0;
/// The gain at which the smoothing has followed it all the way (the
/// sensor's highest, 15.5 at the unity code of 1.0).
pub const G_FULL: f64 = 15.5;
/// The temporal blend's strength grows by this share of itself at
/// [`G_FULL`] (`temporal` on only).
pub const TEMPORAL_GAIN_BOOST: f32 = 0.5;
/// The spatial σ of S7 at or under the knee: the ISP's default, luma and
/// chroma, in pixels.
const SIGMA_BASE: f64 = 1.2;
/// The widest luma σ, and the widest chroma σ (half-resolution pixels).
const SIGMA_LUMA_MAX: f64 = 1.6;
const SIGMA_CHROMA_MAX: f64 = 2.0;
/// How far σ opens over [`G_KNEE`]..[`G_FULL`] at `denoise` 1: luma, chroma.
const SIGMA_LUMA_OPEN: f64 = 0.4;
const SIGMA_CHROMA_OPEN: f64 = 0.8;
/// How far σ opens per unit of `denoise` above 1, at any gain.
const SIGMA_PER_DENOISE: f64 = 0.4;
/// The `denoise` the range kernel follows: above it the range stays at
/// this value (a wider range paints flat areas).
const DENOISE_RANGE_MAX: f32 = 1.5;
/// The temporal blend's strength ceiling (the parameter block's).
const TEMPORAL_STRENGTH_MAX: f32 = 2.0;

/// The gain from which `detail` is at least natural, and at least smooth.
pub const G_NATURAL: f64 = 4.0;
pub const G_SMOOTH: f64 = 8.0;
/// A floor is released when the gain falls under this share of the gain
/// that raised it (3.2 and 6.4).
pub const FLOOR_RELEASE: f64 = 0.8;
/// Landed frames at a new level before the floor moves to it.
pub const FLOOR_FRAMES: u32 = 15;

/// Where `gain` stands between [`G_KNEE`] (0) and [`G_FULL`] (1), in
/// stops. A gain at or under the knee, or one that is not a number, is 0.
pub fn gain_position(gain: f64) -> f64 {
    if gain.is_nan() || gain <= G_KNEE {
        return 0.0;
    }
    ((gain / G_KNEE).log2() / (G_FULL / G_KNEE).log2()).min(1.0)
}

/// A spatial σ rounded to a tenth of a pixel, so a gain that drifts does
/// not rewrite the pass's table at every frame.
fn tenths(sigma: f64) -> f32 {
    ((sigma * 10.0).round() as i32) as f32 / 10.0
}

/// The frame's values once the gain has been followed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Followed {
    /// The controls of the frame: `denoise` bounded, `temporal_strength`
    /// followed.
    pub controls: FrameControls,
    /// S7's spatial σ of the luma filter, pixels, to a tenth.
    pub luma_sigma: f32,
    /// S7's spatial σ of the chroma filter, half-resolution pixels, to a
    /// tenth.
    pub chroma_sigma: f32,
}

/// The values a frame of the full pipeline takes at `gain` (see the module
/// documentation) from `controls`, the settings' own ([`controls_of`]); with
/// `u` the position of the gain ([`gain_position`]) and `d` the `denoise`:
/// - the luma σ is `1.2 + 0.4·u·min(d, 1) + 0.4·max(d − 1, 0)`, 1.6 at most;
/// - the chroma σ is `1.2 + 0.8·u·min(d, 1) + 0.4·max(d − 1, 0)`, 2.0 at
///   most;
/// - the range kernel's `denoise` is `min(d, 1.5)`;
/// - the temporal strength is `min(2, s·(1 + 0.5·u))` when `temporal` is on.
///
/// `denoise` 0 stays off (the range kernel is 0, whatever σ is). At `d` = 1
/// and a gain at or under [`G_KNEE`] the values are the settings' own, bit
/// for bit, and σ is the ISP's default.
pub fn follow_gain(controls: &FrameControls, gain: f64) -> Followed {
    let u = gain_position(gain);
    let d = f64::from(controls.denoise);
    let (below, above) = (d.min(1.0), (d - 1.0).max(0.0));
    let wider = SIGMA_PER_DENOISE * above;
    let luma = (SIGMA_BASE + SIGMA_LUMA_OPEN * u * below + wider).min(SIGMA_LUMA_MAX);
    let chroma = (SIGMA_BASE + SIGMA_CHROMA_OPEN * u * below + wider).min(SIGMA_CHROMA_MAX);
    let strength = if controls.temporal {
        (controls.temporal_strength * (1.0 + TEMPORAL_GAIN_BOOST * u as f32))
            .min(TEMPORAL_STRENGTH_MAX)
    } else {
        controls.temporal_strength
    };
    Followed {
        controls: FrameControls {
            denoise: controls.denoise.min(DENOISE_RANGE_MAX),
            temporal_strength: strength,
            ..*controls
        },
        luma_sigma: tenths(luma),
        chroma_sigma: tenths(chroma),
    }
}

/// [`follow_gain`] of the controls `settings` give ([`controls_of`]).
pub fn follow_settings(settings: &CameraSettings, gain: f64) -> Followed {
    follow_gain(&controls_of(settings), gain)
}

/// What the gain imposes on `detail` under the light path and the economy
/// profile: the least detail it lets through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum Floor {
    /// Nothing: `detail` is the person's choice (sharp included).
    #[default]
    None,
    /// At least natural: from [`G_NATURAL`].
    Natural,
    /// Smooth: from [`G_SMOOTH`].
    Smooth,
}

impl Floor {
    /// The floor's name in the journal.
    pub const fn word(self) -> &'static str {
        match self {
            Floor::None => "none",
            Floor::Natural => "natural",
            Floor::Smooth => "smooth",
        }
    }
}

/// The floor `gain` asks for when `held` is the floor in force: it rises
/// at [`G_NATURAL`] and [`G_SMOOTH`] and falls only under [`FLOOR_RELEASE`]
/// times them, so a gain that wanders around a threshold does not flip the
/// detail. A gain that is not a number asks for nothing.
pub fn floor_for(gain: f64, held: Floor) -> Floor {
    let at = |share: f64| {
        if gain >= G_SMOOTH * share {
            Floor::Smooth
        } else if gain >= G_NATURAL * share {
            Floor::Natural
        } else {
            Floor::None
        }
    };
    at(1.0).max(held.min(at(FLOOR_RELEASE)))
}

/// The detail in force: `chosen` (the person's, `auto` resolved under the
/// light preset) raised to `floor` and never lowered. Never `Auto`.
pub fn effective_detail(chosen: Detail, floor: Floor) -> Detail {
    match (chosen.resolve(Treatment::Light), floor) {
        (_, Floor::Smooth) => Detail::Smooth,
        (Detail::Sharp, Floor::Natural) => Detail::Natural,
        (chosen, _) => chosen,
    }
}

/// The floor of one stream, moved by the gain of its landed frames: the
/// level the gain asks for ([`floor_for`]) must hold for [`FLOOR_FRAMES`]
/// frames in a row before the floor moves to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FloorTrack {
    floor: Floor,
    /// The level asked for since `run` frames, when it is not the floor.
    asked: Floor,
    run: u32,
}

impl FloorTrack {
    /// A stream's start: no floor.
    pub const fn new() -> FloorTrack {
        FloorTrack {
            floor: Floor::None,
            asked: Floor::None,
            run: 0,
        }
    }

    /// The floor in force.
    pub const fn floor(&self) -> Floor {
        self.floor
    }

    /// One landed frame at `gain`: the new floor when this frame moved it.
    pub fn observe(&mut self, gain: f64) -> Option<Floor> {
        let wanted = floor_for(gain, self.floor);
        if wanted == self.floor {
            self.run = 0;
            return None;
        }
        if wanted == self.asked {
            self.run += 1;
        } else {
            self.asked = wanted;
            self.run = 1;
        }
        if self.run < FLOOR_FRAMES {
            return None;
        }
        self.floor = wanted;
        self.run = 0;
        Some(wanted)
    }
}

/// The frame's controls of `settings` (their ranges are the parameter
/// block's): every default is today's picture, word for word.
pub fn controls_of(settings: &CameraSettings) -> FrameControls {
    FrameControls {
        temporal: settings.temporal,
        temporal_strength: settings.temporal_strength.get() as f32,
        denoise: settings.denoise.get() as f32,
        sharpness: settings.sharpness.get() as f32,
        vibrance: settings.vibrance.get() as f32,
    }
}

/// The frame's controls of the economy profile: the full pipeline run with
/// the light path's stages, on an NV12 stream the light path does not
/// serve. Only `temporal` and `detail` are read, the other values are the
/// profile's own:
/// - the temporal blend on when `temporal` is (S6, at strength 1.0: the
///   light path's blend has no strength);
/// - the spatial denoise skipped (`denoise` 0), but `detail = "smooth"`,
///   which runs it at 1.0 (the light path's own S7 at the frame's noise);
/// - no sharpening (0), but `detail = "sharp"`, which sharpens at 1.0;
/// - no vibrance (the light path has none).
///
/// `detail = "auto"` is the preset's, natural under `light`.
pub fn economy_controls(settings: &CameraSettings) -> FrameControls {
    economy_controls_at(settings, Floor::None)
}

/// [`economy_controls`] with the detail the gain imposes ([`Floor`]): the
/// detail in force is the person's raised to `floor` ([`effective_detail`]).
pub fn economy_controls_at(settings: &CameraSettings, floor: Floor) -> FrameControls {
    let detail = effective_detail(settings.detail, floor);
    FrameControls {
        temporal: settings.temporal,
        temporal_strength: 1.0,
        denoise: if detail == Detail::Smooth { 1.0 } else { 0.0 },
        sharpness: if detail == Detail::Sharp { 1.0 } else { 0.0 },
        vibrance: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_sensor::settings::{Denoise, Sharpness, TemporalStrength, Vibrance};

    /// The shipped settings with one key changed.
    fn with(change: impl Fn(&mut CameraSettings)) -> CameraSettings {
        let mut settings = CameraSettings::default();
        change(&mut settings);
        settings
    }

    #[test]
    fn the_shipped_controls_are_todays_frame() {
        assert_eq!(
            controls_of(&CameraSettings::default()),
            FrameControls::default()
        );
        let set = CameraSettings {
            temporal: false,
            vibrance: Vibrance::new(0.5).unwrap(),
            sharpness: Sharpness::new(1.0).unwrap(),
            denoise: Denoise::new(0.0).unwrap(),
            temporal_strength: TemporalStrength::new(2.0).unwrap(),
            ..CameraSettings::default()
        };
        let controls = controls_of(&set);
        assert_eq!(
            controls,
            FrameControls {
                temporal: false,
                temporal_strength: 2.0,
                denoise: 0.0,
                sharpness: 1.0,
                vibrance: 0.5,
            }
        );
        assert!(controls.check().is_ok());
    }

    /// The economy profile's controls with natural detail and `temporal`
    /// on: the light path's stages, the denoise and the sharpening off.
    fn natural_economy() -> FrameControls {
        FrameControls {
            temporal: true,
            temporal_strength: 1.0,
            denoise: 0.0,
            sharpness: 0.0,
            vibrance: 0.0,
        }
    }

    #[test]
    fn economy_natural_equals_denoise_zero() {
        // `auto` is the preset's, natural under `light`; `natural` is the
        // same: the blend at 1.0, no S7, no sharpening, no vibrance.
        for detail in [Detail::Auto, Detail::Natural] {
            let controls = economy_controls(&with(|s| s.detail = detail));
            assert_eq!(controls, natural_economy(), "{detail:?}");
            assert_eq!(
                controls,
                FrameControls {
                    denoise: 0.0,
                    ..FrameControls::default()
                },
                "{detail:?}"
            );
            assert!(controls.check().is_ok());
        }
    }

    #[test]
    fn economy_ignores_balanced_only_values() {
        let loud = with(|s| {
            s.temporal_strength = TemporalStrength::new(1.7).unwrap();
            s.vibrance = Vibrance::new(0.55).unwrap();
            s.denoise = Denoise::new(2.0).unwrap();
            s.sharpness = Sharpness::new(3.0).unwrap();
        });
        assert_eq!(economy_controls(&loud), natural_economy());
        assert_eq!(
            economy_controls(&loud),
            economy_controls(&CameraSettings::default())
        );
        // Under `detail`, the same: the profile's own values only.
        for detail in [Detail::Smooth, Detail::Sharp] {
            let with_values = with(|s| {
                s.detail = detail;
                s.temporal_strength = TemporalStrength::new(1.7).unwrap();
                s.vibrance = Vibrance::new(0.55).unwrap();
                s.denoise = Denoise::new(2.0).unwrap();
                s.sharpness = Sharpness::new(3.0).unwrap();
            });
            let bare = with(|s| s.detail = detail);
            assert_eq!(
                economy_controls(&with_values),
                economy_controls(&bare),
                "{detail:?}"
            );
        }
    }

    #[test]
    fn economy_detail_smooth_and_sharp() {
        let smooth = economy_controls(&with(|s| s.detail = Detail::Smooth));
        assert_eq!(
            smooth,
            FrameControls {
                denoise: 1.0,
                ..natural_economy()
            }
        );
        let sharp = economy_controls(&with(|s| s.detail = Detail::Sharp));
        assert_eq!(
            sharp,
            FrameControls {
                sharpness: 1.0,
                ..natural_economy()
            }
        );
        // Never both: one detail at a time, as on the light path.
        assert!(smooth.sharpness == 0.0 && sharp.denoise == 0.0);
        assert!(smooth.check().is_ok() && sharp.check().is_ok());
        // Smooth with the shipped values is the full pipeline's own
        // picture: the economy is nil there.
        assert_eq!(smooth, controls_of(&CameraSettings::default()));
    }

    /// The gains the follow tests walk: under the knee, on it, the span,
    /// the sensor's highest and beyond it.
    const GAINS: [f64; 12] = [
        0.5, 1.0, 1.9, 2.0, 2.5, 3.2, 4.0, 6.0, 8.0, 12.0, 15.5, 40.0,
    ];

    /// Controls of the full pipeline at `denoise`, `temporal` on.
    fn controls_with(denoise: f32, temporal: bool) -> FrameControls {
        FrameControls {
            denoise,
            temporal,
            ..FrameControls::default()
        }
    }

    #[test]
    fn the_follow_is_the_shipped_frame_at_and_under_the_knee() {
        let base = FrameControls::default();
        let sigma = hyprnux_camera_stack_isp::SpatialConfig::default();
        assert_eq!(base.denoise, 1.0);
        for gain in [f64::NAN, -1.0, 0.0, 0.5, 1.0, 1.5, G_KNEE] {
            let followed = follow_gain(&base, gain);
            assert_eq!(followed.controls, base, "gain {gain}");
            // The same words, not only the same values.
            assert_eq!(followed.luma_sigma.to_bits(), sigma.luma_sigma.to_bits());
            assert_eq!(
                followed.chroma_sigma.to_bits(),
                sigma.chroma_sigma.to_bits()
            );
            assert_eq!(
                followed.controls.temporal_strength.to_bits(),
                base.temporal_strength.to_bits()
            );
            assert_eq!(
                follow_settings(&CameraSettings::default(), gain),
                followed,
                "gain {gain}"
            );
        }
        // `denoise` 0 stays off, whatever the gain; its σ is the default.
        for gain in GAINS {
            let off = follow_gain(&controls_with(0.0, true), gain);
            assert_eq!(off.controls.denoise, 0.0, "gain {gain}");
            assert_eq!(
                (off.luma_sigma, off.chroma_sigma),
                (1.2, 1.2),
                "gain {gain}"
            );
        }
    }

    #[test]
    fn the_follow_reaches_its_values_at_the_sensors_highest_gain() {
        let top = follow_gain(&FrameControls::default(), G_FULL);
        assert_eq!((top.luma_sigma, top.chroma_sigma), (1.6, 2.0));
        assert_eq!(top.controls.denoise, 1.0);
        assert_eq!(top.controls.temporal_strength, 1.5);
        // Half way in stops (u = 0.5): half the opening, rounded to a tenth.
        let half = follow_gain(&FrameControls::default(), G_KNEE * (G_FULL / G_KNEE).sqrt());
        assert_eq!((half.luma_sigma, half.chroma_sigma), (1.4, 1.6));
        assert_eq!(half.controls.temporal_strength, 1.25);
        // Beyond the highest gain nothing opens further.
        assert_eq!(follow_gain(&FrameControls::default(), 40.0), top);
        // A person's `temporal-strength` is followed from, and capped at 2.
        let strong = FrameControls {
            temporal_strength: 1.8,
            ..FrameControls::default()
        };
        assert_eq!(follow_gain(&strong, G_FULL).controls.temporal_strength, 2.0);
        let low = FrameControls {
            temporal_strength: 0.5,
            ..FrameControls::default()
        };
        assert_eq!(follow_gain(&low, G_FULL).controls.temporal_strength, 0.75);
    }

    #[test]
    fn the_follow_only_ever_smooths_more_as_the_gain_or_denoise_grows() {
        let key = |f: &Followed| {
            (
                f.luma_sigma,
                f.chroma_sigma,
                f.controls.denoise,
                f.controls.temporal_strength,
            )
        };
        let not_less = |a: &Followed, b: &Followed, why: &str| {
            let (a, b) = (key(a), key(b));
            assert!(
                a.0 <= b.0 && a.1 <= b.1 && a.2 <= b.2 && a.3 <= b.3,
                "{why}: {a:?} then {b:?}"
            );
        };
        for denoise in [0.0f32, 0.25, 0.5, 1.0, 1.25, 1.5, 2.0] {
            for temporal in [true, false] {
                let controls = controls_with(denoise, temporal);
                for pair in GAINS.windows(2) {
                    not_less(
                        &follow_gain(&controls, pair[0]),
                        &follow_gain(&controls, pair[1]),
                        &format!("denoise {denoise} temporal {temporal} gain {pair:?}"),
                    );
                }
            }
        }
        for gain in GAINS {
            let steps = [0.0f32, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0];
            for pair in steps.windows(2) {
                not_less(
                    &follow_gain(&controls_with(pair[0], true), gain),
                    &follow_gain(&controls_with(pair[1], true), gain),
                    &format!("gain {gain} denoise {pair:?}"),
                );
            }
        }
    }

    #[test]
    fn the_follow_stays_inside_its_bounds() {
        for denoise in [0.0f32, 0.5, 1.0, 1.5, 2.0] {
            for strength in [0.25f32, 1.0, 1.7, 2.0] {
                let controls = FrameControls {
                    denoise,
                    temporal_strength: strength,
                    ..FrameControls::default()
                };
                for gain in GAINS {
                    let f = follow_gain(&controls, gain);
                    let why = format!("denoise {denoise} strength {strength} gain {gain}");
                    assert!(f.luma_sigma >= 1.2 && f.luma_sigma <= 1.6, "{why}");
                    assert!(f.chroma_sigma >= 1.2 && f.chroma_sigma <= 2.0, "{why}");
                    assert!(f.controls.denoise <= 1.5, "{why}");
                    assert!(f.controls.temporal_strength <= 2.0, "{why}");
                    assert!(f.controls.check().is_ok(), "{why}");
                    // Every σ is a whole number of tenths.
                    for sigma in [f.luma_sigma, f.chroma_sigma] {
                        assert_eq!(sigma, (sigma * 10.0).round() / 10.0, "{why}");
                    }
                    // What is not smoothing is the settings' own.
                    assert_eq!(f.controls.sharpness, controls.sharpness, "{why}");
                    assert_eq!(f.controls.vibrance, controls.vibrance, "{why}");
                    assert_eq!(f.controls.temporal, controls.temporal, "{why}");
                }
            }
        }
        // The range kernel is bounded at 1.5 (denoise 2 is no wider), but
        // the spatial σ still opens with `denoise` above 1.
        let two = follow_gain(&controls_with(2.0, true), 1.0);
        assert_eq!(two.controls.denoise, 1.5);
        assert_eq!((two.luma_sigma, two.chroma_sigma), (1.6, 1.6));
        // `temporal` off: the strength is the person's, at every gain.
        let off = FrameControls {
            temporal: false,
            temporal_strength: 1.3,
            ..FrameControls::default()
        };
        for gain in GAINS {
            assert_eq!(follow_gain(&off, gain).controls.temporal_strength, 1.3);
        }
    }

    #[test]
    fn the_floor_rises_at_its_thresholds_and_falls_with_a_hysteresis() {
        use Floor::{Natural, Smooth};
        for (gain, held, floor) in [
            (1.0, Floor::None, Floor::None),
            (3.9, Floor::None, Floor::None),
            (4.0, Floor::None, Natural),
            (7.9, Floor::None, Natural),
            (8.0, Floor::None, Smooth),
            (15.5, Floor::None, Smooth),
            // Held: it falls only under 0.8 of the gain that raised it.
            (3.5, Natural, Natural),
            (3.2, Natural, Natural),
            (3.19, Natural, Floor::None),
            (7.9, Smooth, Smooth),
            (6.4, Smooth, Smooth),
            (6.39, Smooth, Natural),
            (3.5, Smooth, Natural),
            (3.19, Smooth, Floor::None),
            // A floor never rises under its own threshold.
            (3.5, Floor::None, Floor::None),
            (7.0, Natural, Natural),
            (f64::NAN, Smooth, Floor::None),
        ] {
            assert_eq!(floor_for(gain, held), floor, "gain {gain} held {held:?}");
        }
        assert!(Floor::None < Natural && Natural < Smooth);
    }

    #[test]
    fn the_detail_in_force_is_the_choice_raised_to_the_floor() {
        use Floor::{Natural, Smooth};
        for (chosen, floor, detail) in [
            (Detail::Sharp, Floor::None, Detail::Sharp),
            (Detail::Sharp, Natural, Detail::Natural),
            (Detail::Sharp, Smooth, Detail::Smooth),
            (Detail::Natural, Floor::None, Detail::Natural),
            (Detail::Natural, Natural, Detail::Natural),
            (Detail::Natural, Smooth, Detail::Smooth),
            (Detail::Auto, Floor::None, Detail::Natural),
            (Detail::Auto, Natural, Detail::Natural),
            (Detail::Auto, Smooth, Detail::Smooth),
            // Smooth never moves, whatever the gain.
            (Detail::Smooth, Floor::None, Detail::Smooth),
            (Detail::Smooth, Natural, Detail::Smooth),
            (Detail::Smooth, Smooth, Detail::Smooth),
        ] {
            assert_eq!(
                effective_detail(chosen, floor),
                detail,
                "{chosen:?} {floor:?}"
            );
        }
    }

    #[test]
    fn the_economy_profile_follows_the_floor() {
        use Floor::{Natural, Smooth};
        for detail in [Detail::Auto, Detail::Natural, Detail::Smooth, Detail::Sharp] {
            let settings = with(|s| s.detail = detail);
            assert_eq!(
                economy_controls_at(&settings, Floor::None),
                economy_controls(&settings),
                "{detail:?}"
            );
        }
        let sharp = with(|s| s.detail = Detail::Sharp);
        assert_eq!(economy_controls_at(&sharp, Natural), natural_economy());
        let smooth_economy = FrameControls {
            denoise: 1.0,
            ..natural_economy()
        };
        assert_eq!(economy_controls_at(&sharp, Smooth), smooth_economy);
        let natural = with(|s| s.detail = Detail::Natural);
        assert_eq!(economy_controls_at(&natural, Natural), natural_economy());
        assert_eq!(economy_controls_at(&natural, Smooth), smooth_economy);
        // Smooth never moves; the sharpening is never on with the denoise.
        let smooth = with(|s| s.detail = Detail::Smooth);
        for floor in [Floor::None, Natural, Smooth] {
            let controls = economy_controls_at(&smooth, floor);
            assert_eq!(controls, smooth_economy, "{floor:?}");
            assert!(controls.sharpness == 0.0);
        }
    }

    #[test]
    fn the_floor_moves_after_its_frames_and_only_then() {
        let mut track = FloorTrack::new();
        assert_eq!(track.floor(), Floor::None);
        // 14 frames at a smooth gain: nothing; the 15th moves it.
        for frame in 1..FLOOR_FRAMES {
            assert_eq!(track.observe(9.0), None, "frame {frame}");
        }
        assert_eq!(track.observe(9.0), Some(Floor::Smooth));
        assert_eq!(track.floor(), Floor::Smooth);
        // A frame back at the held level starts the count again.
        for _ in 1..FLOOR_FRAMES {
            assert_eq!(track.observe(1.0), None);
        }
        assert_eq!(track.observe(7.0), None);
        for _ in 1..FLOOR_FRAMES {
            assert_eq!(track.observe(1.0), None);
        }
        assert_eq!(track.observe(1.0), Some(Floor::None));
        assert_eq!(track.floor(), Floor::None);
    }

    #[test]
    fn a_gain_wandering_around_a_threshold_never_moves_the_floor() {
        let mut track = FloorTrack::new();
        // Above and below 4.0 in turn: never 15 frames in a row.
        for frame in 0..200 {
            let gain = if frame % 10 < 7 { 4.4 } else { 3.6 };
            assert_eq!(track.observe(gain), None, "frame {frame}");
        }
        assert_eq!(track.floor(), Floor::None);
        // At the floor, a gain inside the hysteresis band holds it.
        for _ in 0..FLOOR_FRAMES {
            track.observe(4.4);
        }
        assert_eq!(track.floor(), Floor::Natural);
        for frame in 0..200 {
            assert_eq!(track.observe(3.4), None, "frame {frame}");
        }
        assert_eq!(track.floor(), Floor::Natural);
        // Another level asked for restarts the count.
        for _ in 0..10 {
            assert_eq!(track.observe(9.0), None);
        }
        assert_eq!(track.observe(4.4), None);
        for _ in 0..10 {
            assert_eq!(track.observe(9.0), None);
        }
        for _ in 0..4 {
            assert_eq!(track.observe(9.0), None);
        }
        assert_eq!(track.observe(9.0), Some(Floor::Smooth));
    }

    #[test]
    fn economy_follows_temporal() {
        for detail in [Detail::Auto, Detail::Smooth, Detail::Sharp] {
            let on = economy_controls(&with(|s| {
                s.detail = detail;
                s.temporal = true;
            }));
            let off = economy_controls(&with(|s| {
                s.detail = detail;
                s.temporal = false;
            }));
            assert!(on.temporal && !off.temporal, "{detail:?}");
            // S6 passes the frame when off: the age cap is 0.
            assert!(on.age_cap() > 0, "{detail:?}");
            assert_eq!(off.age_cap(), 0, "{detail:?}");
            assert_eq!(
                FrameControls {
                    temporal: true,
                    ..off
                },
                on,
                "{detail:?}"
            );
        }
    }
}
