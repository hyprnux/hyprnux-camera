//! The look of one stream's frames (design §1.6): the 3A mid-tone
//! lift, contrast and gamma in the tone table, saturation in the CCM.
//!
//! - The look comes from the settings in force ([`look_of`]): contrast,
//!   gamma and saturation, with the look's shoulder
//!   ([`hyprnux_camera_stack_isp::Shoulder::DEFAULT`], not a user key).
//!   Brightness is not here: under automatic exposure it moves the
//!   exposure target, under a locked or manual exposure it is the digital
//!   gain (`aaa`'s `Ae::look_gain`); the lift gives back what the exposure
//!   loop held for the highlights.
//! - The table is built by [`ToneCurve::of_look`], the builder
//!   `isp-render` uses too, and goes to the GPU only when the lift or the
//!   look changes: between two frames, never per frame.
//! - The lift moves on a grid of 1/64 EV ([`Lift::new`]), so a lift that
//!   wanders by less than a step rewrites nothing.
//! - `even-light = "strong"` gives the look the tone table's headroom
//!   ([`Look::with_headroom`]): a soft shoulder over linear 0..2 keeps the
//!   whites under the top code with a gradient. It goes through the table
//!   like the other look keys.
//! - The frame's controls ([`controls_of`]): vibrance, sharpness,
//!   denoise, temporal and its strength, words of the frame's parameter
//!   block, so a change applies on the next frame.
//! - The economy profile's controls ([`economy_controls`]): under
//!   `treatment = "light"`, on an NV12 stream the light path does not serve,
//!   the full pipeline runs the light path's stages, so the controls come
//!   from `temporal` and `detail` only (`detail` raised by the gain's
//!   floor: the route crate's `economy_controls_at`). Both are the route
//!   crate's, which makes the choice of the path on the CPU; this file
//!   re-exports the first and reads neither the light path nor the rebuild
//!   (the golden test includes it by path).

use hyprnux_camera_stack_isp::{Lift, Look, ToneCurve, Transfer};
use hyprnux_camera_stack_sensor::settings::{CameraSettings, EvenLight};

/// The lift the 3A asks for: `gain` (1 to `MAX_LIFT`) bringing the
/// darkened mid-grey back. A value out of range (a loop that has not read
/// a frame yet) gives no lift.
pub fn lift_of(gain: f64) -> Lift {
    Lift::new(gain).unwrap_or(Lift::NONE)
}

/// The look of `settings`: contrast, gamma and saturation (their ranges
/// are the look's), the default shoulder, and the headroom of
/// `even-light = "strong"`.
pub fn look_of(settings: &CameraSettings) -> Look {
    Look::new(
        settings.contrast.get(),
        settings.gamma.get(),
        settings.saturation.get(),
    )
    .unwrap_or(Look::NEUTRAL)
    .with_headroom(settings.even_light == EvenLight::Strong)
}

// The frame's controls of the settings and of the economy profile are the route
// crate's: its choice of the path reads them, and so does the offline tool.
pub use hyprnux_camera_stack_route::{controls_of, economy_controls};

/// The tone and colour state of one stream.
#[derive(Debug, Clone)]
pub struct LookState {
    look: Look,
    transfer: Transfer,
    /// The lift of the table in force; `None` until the first frame and
    /// after the look changed.
    lift: Option<Lift>,
}

impl LookState {
    /// A neutral look over the stream's `transfer`.
    pub fn new(transfer: Transfer) -> LookState {
        LookState {
            look: Look::NEUTRAL,
            transfer,
            lift: None,
        }
    }

    /// The look of the next frames: a different one makes the next
    /// [`LookState::curve_for`] build the table again, once.
    pub fn set_look(&mut self, look: Look) {
        if look != self.look {
            self.look = look;
            self.lift = None;
        }
    }

    /// The table for `lift`, when it is not the one in force.
    pub fn curve_for(&mut self, lift: Lift) -> Option<ToneCurve> {
        if self.lift == Some(lift) {
            return None;
        }
        self.lift = Some(lift);
        Some(ToneCurve::of_look(lift, &self.look, self.transfer))
    }

    /// `ccm` with the look's saturation folded in.
    pub fn colour(&self, ccm: [[f32; 4]; 3]) -> [[f32; 4]; 3] {
        self.look.saturate(ccm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_isp::tone::MID_GREY;
    use hyprnux_camera_stack_isp::Shoulder;
    use hyprnux_camera_stack_sensor::settings::{Contrast, EvComp, Gamma, Saturation};

    const TRANSFERS: [Transfer; 4] = [
        Transfer::Linear,
        Transfer::Srgb,
        Transfer::Bt709,
        Transfer::Gamma22,
    ];

    /// The words of a table, as the GPU gets them.
    fn words(curve: &ToneCurve) -> Vec<u32> {
        curve.lut().iter().map(|v| v.to_bits()).collect()
    }

    /// The daemon's table for `settings` and the loop's `gain`.
    fn daemon_table(settings: &CameraSettings, gain: f64, transfer: Transfer) -> ToneCurve {
        let mut state = LookState::new(transfer);
        state.set_look(look_of(settings));
        state.curve_for(lift_of(gain)).unwrap()
    }

    #[test]
    fn the_shipped_look_is_isp_renders_lift_word_for_word() {
        let shipped = CameraSettings::default();
        assert_eq!(shipped.ev_comp, EvComp::DEFAULT);
        assert_eq!(shipped.ev_comp.get(), 0.75);
        for t in TRANSFERS {
            // The loop's lift at +0.75 EV held by the highlights: 2^0.75.
            let daemon = daemon_table(&shipped, shipped.ev_comp.get().exp2(), t);
            // `isp-render --lift 1.681793` with the default shoulder, and
            // with `--shoulder 0,gentle` written out: the same options
            // through the same builder.
            let render_lift = Lift::new(1.681793).unwrap();
            for shoulder in [Shoulder::DEFAULT, Shoulder::parse("0,gentle").unwrap()] {
                let look = Look::new(1.0, 2.2, 1.0).unwrap().with_shoulder(shoulder);
                let render = ToneCurve::of_look(render_lift, &look, t);
                assert_eq!(words(&daemon), words(&render), "{t:?}");
            }
        }
    }

    #[test]
    fn the_table_takes_every_lift_the_loop_asks() {
        // The loop's lift is at most 2^(PROTECT_EV + brightness): the
        // highest brightness must not leave the table's range.
        let most = (hyprnux_camera_stack_aaa::ae::PROTECT_EV + EvComp::MAX).exp2();
        assert_eq!(hyprnux_camera_stack_isp::tone::MAX_LIFT, most);
        assert_eq!(lift_of(most).gain(), most);
    }

    #[test]
    fn a_lift_of_one_changes_nothing() {
        let shipped = CameraSettings::default();
        for t in TRANSFERS {
            let plain = ToneCurve::new(None, t).unwrap();
            assert_eq!(words(&daemon_table(&shipped, 1.0, t)), words(&plain));
            // No reading yet: no lift either.
            assert_eq!(words(&daemon_table(&shipped, 0.0, t)), words(&plain));
        }
    }

    /// The shipped settings with one look key changed.
    fn with(change: impl Fn(&mut CameraSettings)) -> CameraSettings {
        let mut settings = CameraSettings::default();
        change(&mut settings);
        settings
    }

    #[test]
    fn each_look_key_moves_the_table_as_its_page_says() {
        let t = Transfer::Srgb;
        let lift = 0.75f64.exp2();
        let base = daemon_table(&CameraSettings::default(), lift, t);
        let at = |curve: &ToneCurve, x: f64| f64::from(curve.at(x as f32));
        let (shadow, mid, light) = (0.03, MID_GREY / lift, 0.8);
        // Contrast above 1: deeper blacks and lighter whites; below 1:
        // flatter. Mid-grey stays.
        for (c, deeper) in [(1.5, true), (0.5, false)] {
            let set = with(|s| s.contrast = Contrast::new(c).unwrap());
            let curve = daemon_table(&set, lift, t);
            assert_eq!(
                at(&curve, shadow) < at(&base, shadow),
                deeper,
                "contrast {c}"
            );
            assert_eq!(at(&curve, light) > at(&base, light), deeper, "contrast {c}");
            assert!(
                (at(&curve, mid) - at(&base, mid)).abs() < 2e-3,
                "contrast {c}"
            );
        }
        // Gamma above 2.2: lighter shadows and mid-tones; black and white
        // stay.
        for (g, lighter) in [(2.6, true), (1.8, false)] {
            let set = with(|s| s.gamma = Gamma::new(g).unwrap());
            let curve = daemon_table(&set, lift, t);
            assert_eq!(at(&curve, shadow) > at(&base, shadow), lighter, "gamma {g}");
            assert_eq!(at(&curve, mid) > at(&base, mid), lighter, "gamma {g}");
            assert_eq!((curve.at(0.0), curve.at(1.0)), (0.0, 1.0), "gamma {g}");
        }
        // Saturation: the table stays, the colour matrix moves; 0 is black
        // and white (every row the same: grey out of any colour).
        let ccm = [
            [1.6, -0.4, -0.2, 0.0],
            [-0.3, 1.5, -0.2, 0.0],
            [-0.1, -0.5, 1.6, 0.0],
        ];
        for s in [0.0, 1.0, 2.0] {
            let set = with(|x| x.saturation = Saturation::new(s).unwrap());
            let mut state = LookState::new(t);
            state.set_look(look_of(&set));
            let curve = state.curve_for(lift_of(lift)).unwrap();
            assert_eq!(words(&curve), words(&base), "saturation {s}");
            let out = state.colour(ccm);
            if s == 1.0 {
                assert_eq!(out, ccm);
            } else {
                assert_ne!(out, ccm);
            }
            if s == 0.0 {
                for row in &out[1..] {
                    for (a, b) in out[0].iter().zip(row) {
                        assert!((a - b).abs() < 1e-6, "{out:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_settings_change_rebuilds_the_table_once() {
        let mut state = LookState::new(Transfer::Srgb);
        let shipped = CameraSettings::default();
        let lift = lift_of(0.75f64.exp2());
        state.set_look(look_of(&shipped));
        let mut built = 0;
        let mut frame = |state: &mut LookState, settings: &CameraSettings| {
            // What `FramePath::submit` does per frame.
            state.set_look(look_of(settings));
            if state.curve_for(lift).is_some() {
                built += 1;
            }
            built
        };
        assert_eq!(frame(&mut state, &shipped), 1);
        assert_eq!(frame(&mut state, &shipped), 1);
        let darker = with(|s| s.contrast = Contrast::new(1.25).unwrap());
        assert_eq!(frame(&mut state, &darker), 2);
        assert_eq!(frame(&mut state, &darker), 2);
        assert_eq!(frame(&mut state, &darker), 2);
        // Brightness is not in the table (the exposure or the gain).
        let brighter = with(|s| {
            s.contrast = Contrast::new(1.25).unwrap();
            s.ev_comp = EvComp::new(1.5).unwrap();
        });
        assert_eq!(frame(&mut state, &brighter), 2);
        // Back to the shipped look: once more.
        assert_eq!(frame(&mut state, &shipped), 3);
        assert_eq!(frame(&mut state, &shipped), 3);
    }

    #[test]
    fn strong_even_light_rebuilds_the_table_with_its_headroom() {
        let t = Transfer::Srgb;
        let lift = lift_of(0.75f64.exp2());
        let shipped = CameraSettings::default();
        assert_eq!(shipped.even_light, EvenLight::Mild);
        assert!(!look_of(&shipped).headroom());
        let strong = with(|s| s.even_light = EvenLight::Strong);
        assert!(look_of(&strong).headroom());
        let mut state = LookState::new(t);
        state.set_look(look_of(&shipped));
        let mild = state.curve_for(lift).unwrap();
        assert!(state.curve_for(lift).is_none());
        // The change of key builds the table once, with its squeeze.
        state.set_look(look_of(&strong));
        let rolled = state.curve_for(lift).unwrap();
        assert!(state.curve_for(lift).is_none());
        assert_eq!((mild.squeeze(), rolled.squeeze()), (0.0, 0.5));
        // The mild table clips white; the strong one keeps a gradient over
        // it, under the top 8-bit code.
        assert_eq!(mild.at(1.0), mild.at(1.4));
        assert!(rolled.at(1.4) > rolled.at(1.0));
        assert!((rolled.at(1.4) * 255.0 + 0.5).floor() < 255.0);
    }

    #[test]
    fn the_table_is_built_only_when_the_lift_moves() {
        let mut state = LookState::new(Transfer::Srgb);
        let none = state.curve_for(Lift::NONE);
        assert_eq!(
            none.map(|c| c.lut().to_vec()),
            Some(ToneCurve::srgb().lut().to_vec())
        );
        assert!(state.curve_for(Lift::NONE).is_none());
        let on_grid = (37.0f64 / 64.0).exp2();
        let lift = lift_of(on_grid);
        assert!(state.curve_for(lift).is_some());
        // Less than half a grid step away: the same lift, no rewrite.
        assert!(state.curve_for(lift_of(on_grid * 1.001)).is_none());
        assert!(state.curve_for(lift_of(on_grid * 1.02)).is_some());
        // A loop with no reading yet: no lift.
        assert_eq!(lift_of(0.0), Lift::NONE);
    }
}
