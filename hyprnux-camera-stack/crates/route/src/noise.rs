//! The noise model of a stream: the sensor's noise fit, scaled to
//! the sensor file's noise point. The daemon asks it at each frame's gain
//! (`at`), and takes its highest point once for the dynamic defect
//! thresholds (`highest`); the choice of a path reads the file's point once
//! ([`FrameNoise::of_point`]).

use hyprnux_camera_stack_isp::{NoiseAtGain, NoiseModel, OV08X40_DIGITAL_GAIN};
use hyprnux_camera_stack_sensor::description::Noise;

/// The sensor's noise model and the digital gain the stack holds.
#[derive(Debug, Clone)]
pub struct FrameNoise {
    model: NoiseModel,
    digital: f32,
}

impl FrameNoise {
    /// The OV08X40: its model, the digital gain held at the driver's
    /// default.
    pub fn ov08x40() -> FrameNoise {
        FrameNoise {
            model: NoiseModel::ov08x40(),
            digital: OV08X40_DIGITAL_GAIN,
        }
    }

    /// The model of a sensor file's noise point `point` (the per-sensor
    /// `noise-*` keys, TREATMENT.md step 12): the shipped file's point
    /// `shipped` gives [`FrameNoise::ov08x40`] as it is; another one scales
    /// its entry by the ratios of the two points: the gain by the gain
    /// codes' product, K by K and the read noise by the read noise (the
    /// block factors stay).
    pub fn of_point(point: &Noise, shipped: &Noise) -> Result<FrameNoise, String> {
        let bench = FrameNoise::ov08x40();
        if point == shipped {
            return Ok(bench);
        }
        let codes =
            |n: &Noise| f64::from(n.analogue_code().get()) * f64::from(n.digital_code().get());
        let mut entry = *bench.model.at(f32::MAX);
        entry.gain = (f64::from(entry.gain) * codes(point) / codes(shipped)) as f32;
        entry.a = (f64::from(entry.a) * point.k_dn_per_e() / shipped.k_dn_per_e()) as f32;
        entry.b = (f64::from(entry.b) * point.read_dn2() / shipped.read_dn2()) as f32;
        let model = NoiseModel::new(vec![entry])
            .map_err(|e| format!("the sensor file's noise point: {e}"))?;
        Ok(FrameNoise { model, ..bench })
    }

    /// The noise of a frame at analogue gain `analogue` (1.0 = the unity
    /// code).
    pub fn at(&self, analogue: f32) -> NoiseAtGain {
        self.model.for_gain(analogue * self.digital)
    }

    /// The noise of a frame at its total gain `total`: the analogue gain
    /// times the digital gain the stack holds, which is what [`FrameNoise::at`]
    /// takes the model at. The offline tool knows a frame's total gain (its
    /// sidecar's), not its analogue one.
    pub fn at_total(&self, total: f32) -> NoiseAtGain {
        self.model.for_gain(total)
    }

    /// The analogue gain (1.0 = the unity code) a frame of total gain
    /// `total` had: [`FrameNoise::at_total`]'s inverse, which is the gain
    /// the smoothing follows ([`crate::follow_gain`]) when the digital gain
    /// is the driver's default.
    pub fn analogue_of(&self, total: f32) -> f32 {
        total / self.digital
    }

    /// The model at its highest measured gain: the dynamic defect test's
    /// thresholds, a stream table built once.
    pub fn highest(&self) -> NoiseAtGain {
        *self.model.at(f32::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_sensor::SensorDescription;

    /// The sensor file's noise point (analogue 1984 at the held digital
    /// 2560) is the model's measured entry, so the scaling starts where the
    /// measure was taken.
    #[test]
    fn the_sensor_file_s_noise_point_is_the_model_s_entry() {
        let bytes = include_bytes!("../../../data/sensors/ov08x40.yaml");
        let sensor =
            SensorDescription::from_yaml(std::path::Path::new("ov08x40.yaml"), bytes).unwrap();
        let point = sensor.noise();
        assert_eq!(point.digital_code(), sensor.digital_gain().driver_default());
        assert_eq!(
            f64::from(point.digital_code().get()) / 1024.0,
            f64::from(OV08X40_DIGITAL_GAIN)
        );
        let unity = f64::from(sensor.analogue_gain().unity().get());
        let analogue = (f64::from(point.analogue_code().get()) / unity) as f32;
        let noise = FrameNoise::ov08x40();
        let at = noise.at(analogue);
        assert_eq!(at, noise.highest());
        assert_eq!(at.gain, 38.75);
        assert!((f64::from(at.a) - point.k_dn_per_e()).abs() < 1e-3);
        assert!((f64::from(at.b) - point.read_dn2()).abs() < 1e-6);
    }

    /// A sensor described from its driver (no file) gets a noise point that
    /// the stage's scaling turns into the generic small sensor's variance at
    /// the sensor's own total gain, not at the OV08X40's gain codes.
    #[test]
    fn a_probed_sensor_s_noise_uses_its_own_gains() {
        use hyprnux_camera_stack_sensor::description::BusCode;
        use hyprnux_camera_stack_sensor::probe::{describe, DriverFacts, DriverMode, Range};

        let range = |min, max, default| Range {
            min,
            max,
            step: 1,
            default,
        };
        let facts = DriverFacts {
            name: "xx9999".into(),
            modes: vec![DriverMode {
                code: BusCode::Srggb10,
                width: 1928,
                height: 1092,
                active: Some((0, 0, 1928, 1092)),
                pixel_rate: Some(180_000_000),
                hblank: Some(range(272, 272, 272)),
                vblank: Some(range(8, 63_000, 1160)),
                exposure: Some(range(4, 2244, 1000)),
            }],
            analogue: Some(range(16, 248, 16)),
            digital: Some(range(256, 4095, 1024)),
            flipped: false,
        };
        let probed = describe(&facts).unwrap();
        let bytes = include_bytes!("../../../data/sensors/ov08x40.yaml");
        let shipped =
            SensorDescription::from_yaml(std::path::Path::new("ov08x40.yaml"), bytes).unwrap();
        let noise = FrameNoise::of_point(probed.description.noise(), shipped.noise()).unwrap();
        // The digital code 1024 over its smallest, 256: a held gain of 4.
        for analogue in [1.0_f64, 4.0, 15.5] {
            let total = 4.0 * analogue;
            let at = noise.at(analogue as f32);
            let a = 2.9302 / 38.75 * total;
            let b = (13.81 - 1.0) / (38.75 * 38.75) * total * total + 1.0;
            assert!((f64::from(at.a) / a - 1.0).abs() < 1e-3, "a at {analogue}");
            assert!((f64::from(at.b) / b - 1.0).abs() < 1e-3, "b at {analogue}");
        }
    }

    #[test]
    fn a_frame_s_noise_follows_its_analogue_gain() {
        let noise = FrameNoise::ov08x40();
        let unity = noise.at(1.0);
        assert_eq!(unity.gain, 2.5);
        assert!(unity.a < noise.highest().a / 15.0);
        assert!(noise.at(4.0).a > unity.a && noise.at(4.0).b > unity.b);
    }

    /// The analogue gain of a total gain is [`FrameNoise::at`]'s input back.
    #[test]
    fn the_analogue_gain_is_the_total_gain_without_the_held_digital_gain() {
        let noise = FrameNoise::ov08x40();
        for analogue in [1.0_f32, 4.0, 8.0, 15.5] {
            let total = noise.at(analogue).gain;
            assert!(
                (noise.analogue_of(total) - analogue).abs() < 1e-4,
                "{analogue}"
            );
        }
    }
}
