//! The frame's controls of a path (TREATMENT.md): the words of the
//! frame's parameter block that the settings give the full pipeline.
//!
//! - [`controls_of`]: vibrance, sharpness, denoise, temporal and its
//!   strength, taken as they are; a change applies on the next frame.
//! - [`economy_controls`]: under `treatment = "light"`, on a stream the
//!   light path does not serve, the full pipeline runs the light path's
//!   stages, so the controls come from `temporal` and `detail` only.

use hyprnux_camera_stack_isp::FrameControls;
use hyprnux_camera_stack_sensor::settings::{CameraSettings, Detail, Treatment};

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
/// the light path's stages, on a stream the light path does not serve.
/// Only `temporal` and `detail` are read, the other values are the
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
    let detail = settings.detail.resolve(Treatment::Light);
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
