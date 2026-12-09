//! The noise fit of each frame: the sensor's noise model at the
//! gain that frame runs at, not at one gain for the whole stream.
//!
//! Before the submit the loops give the analogue gain the control ledger
//! has for the frame ([`super::loops::Tuning::analogue_gain`]), the state
//! its W2 lands, as for the digital gain. The model scales from its
//! measured entry (`NoiseModel::for_gain`). The full pipeline reads the fit
//! in its parameter block, written for every frame anyway; the light path
//! takes it through `FloorPass::set_sensor_noise` (two push words). The
//! cost per frame is a few multiplies.
//!
//! [`NoiseFollow`] checks it on the running stream: at each W2, whether the
//! gain the frame's noise was taken at is the gain that landed for it. The
//! stream's end prints one line.

use hyprnux_camera_stack_isp::{NoiseAtGain, OV08X40_DIGITAL_GAIN};

// The sensor's noise model and the digital gain the stack holds: the route
// crate's, which takes the sensor file's noise point on the CPU.
pub use hyprnux_camera_stack_route::FrameNoise;

/// Whether each frame's noise fit was taken at the gain that landed.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoiseFollow {
    frames: u64,
    followed: u64,
    /// The largest gap between the two gains, in thousandths of the gain.
    worst_milli: f64,
    /// The landed analogue gains' range, and how often it changed.
    landed: Option<(f64, f64)>,
    last: Option<u32>,
    changes: u64,
    /// The range of the noise's `a` given to the GPU.
    a: Option<(f32, f32)>,
}

impl NoiseFollow {
    /// One frame at its W2: its noise fit, the digital gain it ran with,
    /// and the total gain that landed (`Landed::gain_milli`: analogue ×
    /// digital × 1000, rounded).
    pub fn record(&mut self, noise: &NoiseAtGain, digital: f32, gain_milli: u32) {
        self.frames += 1;
        let want =
            f64::from(noise.gain) / f64::from(OV08X40_DIGITAL_GAIN) * f64::from(digital) * 1000.0;
        let gap = (want - f64::from(gain_milli)).abs();
        // The landed figure is rounded to 1/1000: half a unit is exact.
        if gap <= 0.5 + 1e-3 {
            self.followed += 1;
        }
        self.worst_milli = self.worst_milli.max(gap / want.max(1.0) * 1000.0);
        let analogue = f64::from(gain_milli) / 1000.0 / f64::from(digital);
        self.landed = Some(match self.landed {
            Some((lo, hi)) => (lo.min(analogue), hi.max(analogue)),
            None => (analogue, analogue),
        });
        if self.last.is_some_and(|last| last != gain_milli) {
            self.changes += 1;
        }
        self.last = Some(gain_milli);
        self.a = Some(match self.a {
            Some((lo, hi)) => (lo.min(noise.a), hi.max(noise.a)),
            None => (noise.a, noise.a),
        });
    }

    /// The stream's line.
    pub fn line(&self, name: &str) -> String {
        let (lo, hi) = self.landed.unwrap_or((0.0, 0.0));
        let (a_lo, a_hi) = self.a.unwrap_or((0.0, 0.0));
        format!(
            "noise fit {name}: {} of {} frames ran with the noise at the gain that landed (largest gap {:.3} thousandths); landed analogue gain {lo:.3}..{hi:.3} with {} steps; noise a {a_lo:.4}..{a_hi:.4}",
            self.followed, self.frames, self.worst_milli, self.changes
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_follow_count_reads_the_landed_gain() {
        let noise = FrameNoise::ov08x40();
        let mut follow = NoiseFollow::default();
        // Analogue 1.0 and 3.9375 at digital 1.25: 1250 and 4922 (4921.875).
        follow.record(&noise.at(1.0), 1.25, 1250);
        follow.record(&noise.at(3.9375), 1.25, 4922);
        follow.record(&noise.at(3.9375), 1.25, 4922);
        // A frame whose noise was taken at another gain.
        follow.record(&noise.at(1.0), 1.25, 4922);
        let line = follow.line("t");
        assert!(line.contains("3 of 4 frames"), "{line}");
        assert!(line.contains("1.000..3.938 with 1 steps"), "{line}");
    }
}
