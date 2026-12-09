//! The sensor's noise and gain model: Poisson-Gauss noise per channel at
//! three analog gains, the 4-cell motif and the per-phase noise variance.
//!
//! Numbers come from the design's sensor table (10-bit DN; other bit depths
//! scale them by 2^(bits − 10)):
//! - K = 2.93 DN/e⁻ per remosaicked pixel at maximum gain, read noise
//!   13.81 DN² there [said]. A drawn device takes the green K uniformly in
//!   [2.1, 6.4 / 1.45] and gives R and B 1.45 times that (the measured R/B
//!   dark-current factor), so every K lies inside the measured bounds
//!   2.1-6.4 DN/e⁻ and R/B keep their measured ratio to G.
//! - K scales with the analog gain (code / 128, codes 128..1984). Read noise
//!   has a part before the gain and an ADC part after it; the ADC part is
//!   taken as 1 DN², the rest is fitted so the total is 13.81 DN² at maximum
//!   gain (the split is a modelling choice: only the total is measured).
//! - The 4-cell motif: a period-4 gain pattern on the 4x4 cell, 4.7 % peak
//!   to peak on Gr (published 0.9758..1.0232). Here every channel's four
//!   sites in the cell get 1 + a·(s_i + s_j)/2 with s = (+1, −1) and
//!   a = 0.0237, so the gains are 1.0237, 1, 1, 0.9763: the published
//!   peak-to-peak, re-centred on a mean of 1 so the motif-free signal is the
//!   truth. The pattern shows in the column and row means at period 4.
//! - The per-phase noise variance of the 4-cell grid, 0.81-1.19 [measured]:
//!   1 + 0.19·s_i·s_j on the same sites (mean 1 per channel).

use serde::Serialize;

use crate::error::{invalid, SynthError};
use crate::rng::{Purpose, Rng, StreamKey};
use crate::sensor::{Channel, SensorDesc};

/// Analog gain code of unity gain (gain = code / 128).
pub const GAIN_CODE_UNITY: u32 = 128;
/// K at maximum gain, nominal, in 10-bit DN per electron.
pub const K_NOMINAL_MAX_GAIN: f64 = 2.93;
/// The measured bounds of K at maximum gain, in 10-bit DN per electron.
pub const K_BOUNDS: (f64, f64) = (2.1, 6.4);
/// R/B dark-current K over G's.
pub const RB_K_FACTOR: f64 = 1.45;
/// Read-noise variance at maximum gain, 10-bit DN².
pub const READ_VARIANCE_MAX_GAIN: f64 = 13.81;
/// The ADC's share of the read-noise variance (after the gain), 10-bit DN².
pub const ADC_VARIANCE: f64 = 1.0;
/// Half the motif's peak to peak.
pub const MOTIF_HALF_RANGE: f64 = 0.0237;
/// Half the range of the per-phase noise variance.
pub const PHASE_VARIANCE_HALF_RANGE: f64 = 0.19;

/// The three gains the bench runs at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GainPoint {
    /// Code 1984, 15.5x: the driver's maximum.
    Max,
    /// Code 504, 3.94x: the geometric middle of the range.
    Middle,
    /// Code 128, 1x.
    Min,
}

impl GainPoint {
    pub const ALL: [GainPoint; 3] = [GainPoint::Max, GainPoint::Middle, GainPoint::Min];

    /// The analog gain code (V4L2 analogue_gain of the OV08X40).
    pub fn code(self) -> u32 {
        match self {
            GainPoint::Max => 1984,
            GainPoint::Middle => 504,
            GainPoint::Min => 128,
        }
    }

    /// The gain as a factor.
    pub fn factor(self) -> f64 {
        f64::from(self.code()) / f64::from(GAIN_CODE_UNITY)
    }

    /// This gain over the maximum gain.
    pub fn relative_to_max(self) -> f64 {
        self.factor() / GainPoint::Max.factor()
    }
}

/// Where a device's K comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum NoiseDraw {
    /// 2.93 DN/e⁻ at maximum gain on every channel.
    Nominal,
    /// Green K drawn in [2.1, 6.4 / 1.45], R and B 1.45 times it.
    Drawn,
}

/// One device's noise at one gain, in the sensor's DN.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NoiseModel {
    gain: GainPoint,
    draw: NoiseDraw,
    /// K per channel index (R, Gr, Gb, B, Mono), DN per electron.
    k: [f64; 5],
    /// Read-noise variance, DN².
    read_variance: f64,
}

impl NoiseModel {
    /// The noise of `sensor` at `gain`; a drawn device's K comes from the
    /// stream (`seed`, NoiseDraw).
    pub fn new(sensor: &SensorDesc, gain: GainPoint, draw: NoiseDraw, seed: u64) -> Self {
        let k_green_max = match draw {
            NoiseDraw::Nominal => K_NOMINAL_MAX_GAIN,
            NoiseDraw::Drawn => {
                let mut rng = Rng::stream(StreamKey::fixed(seed, Purpose::NoiseDraw, 0));
                let (low, high) = (K_BOUNDS.0, K_BOUNDS.1 / RB_K_FACTOR);
                low + (high - low) * rng.uniform()
            }
        };
        let k_rb_max = match draw {
            NoiseDraw::Nominal => K_NOMINAL_MAX_GAIN,
            NoiseDraw::Drawn => k_green_max * RB_K_FACTOR,
        };
        let scale = sensor.dn_scale();
        let rel = gain.relative_to_max();
        let mut k = [0.0; 5];
        for channel in [
            Channel::R,
            Channel::Gr,
            Channel::Gb,
            Channel::B,
            Channel::Mono,
        ] {
            let k_max = match channel.class() {
                crate::sensor::ColorClass::RedBlue => k_rb_max,
                _ => k_green_max,
            };
            k[channel.index()] = k_max * rel * scale;
        }
        // Read variance = (σ_pre · G)² + ADC, with the total 13.81 at G = 15.5.
        let pre_per_gain2 =
            (READ_VARIANCE_MAX_GAIN - ADC_VARIANCE) / GainPoint::Max.factor().powi(2);
        let read_10 = pre_per_gain2 * gain.factor().powi(2) + ADC_VARIANCE;
        Self {
            gain,
            draw,
            k,
            read_variance: read_10 * scale * scale,
        }
    }

    pub fn gain(&self) -> GainPoint {
        self.gain
    }

    pub fn draw(&self) -> NoiseDraw {
        self.draw
    }

    /// K of a channel, DN per electron.
    pub fn k(&self, channel: Channel) -> f64 {
        self.k[channel.index()]
    }

    /// Read-noise variance, DN².
    pub fn read_variance(&self) -> f64 {
        self.read_variance
    }

    /// The variance of a sample whose expected signal above black is
    /// `signal` DN, before quantisation: K·signal + read variance.
    pub fn variance(&self, channel: Channel, signal: f64) -> f64 {
        self.k(channel) * signal.max(0.0) + self.read_variance
    }
}

/// The ±1 sign of a channel's sub-site in the 4x4 cell (first or second pair
/// of columns or rows).
fn site_sign(position: u32) -> f64 {
    if position < 2 {
        1.0
    } else {
        -1.0
    }
}

/// A gain per phase of the 4x4 cell, indexed by [`SensorDesc::phase_index`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PhaseTable {
    values: [f64; 16],
}

impl PhaseTable {
    /// Every phase 1.
    pub fn identity() -> Self {
        Self { values: [1.0; 16] }
    }

    /// A table from 16 values, each finite and positive, else refused.
    pub fn new(values: [f64; 16]) -> Result<Self, SynthError> {
        if values.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(invalid(
                "phase table",
                format!("{values:?} has a value ≤ 0"),
            ));
        }
        Ok(Self { values })
    }

    /// The published motif: 1 + a·(s_i + s_j)/2.
    pub fn motif() -> Self {
        Self::from_signs(|si, sj| 1.0 + MOTIF_HALF_RANGE * (si + sj) / 2.0)
    }

    /// The per-phase noise variance: 1 + 0.19·s_i·s_j.
    pub fn phase_variance() -> Self {
        Self::from_signs(|si, sj| 1.0 + PHASE_VARIANCE_HALF_RANGE * si * sj)
    }

    fn from_signs(f: impl Fn(f64, f64) -> f64) -> Self {
        let mut values = [0.0; 16];
        for py in 0..4u32 {
            for px in 0..4u32 {
                values[(4 * py + px) as usize] = f(site_sign(px), site_sign(py));
            }
        }
        Self { values }
    }

    pub fn get(&self, phase: usize) -> f64 {
        self.values[phase & 15]
    }

    pub fn values(&self) -> &[f64; 16] {
        &self.values
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nominal_noise_matches_the_sensor_table() {
        let sensor = SensorDesc::ov08x40();
        let max = NoiseModel::new(&sensor, GainPoint::Max, NoiseDraw::Nominal, 0);
        assert!((max.k(Channel::Gr) - 2.93).abs() < 1e-12);
        assert!((max.read_variance() - 13.81).abs() < 1e-12);
        let min = NoiseModel::new(&sensor, GainPoint::Min, NoiseDraw::Nominal, 0);
        assert!((min.k(Channel::R) - 2.93 / 15.5).abs() < 1e-12);
        assert!(min.read_variance() > ADC_VARIANCE && min.read_variance() < 1.1);
        let twelve = NoiseModel::new(&SensorDesc::rggb12(), GainPoint::Max, NoiseDraw::Nominal, 0);
        assert!((twelve.k(Channel::B) - 4.0 * 2.93).abs() < 1e-9);
        assert!((twelve.read_variance() - 16.0 * 13.81).abs() < 1e-9);
    }

    #[test]
    fn drawn_k_stays_in_the_measured_bounds() {
        let sensor = SensorDesc::ov08x40();
        for seed in 0..200 {
            let model = NoiseModel::new(&sensor, GainPoint::Max, NoiseDraw::Drawn, seed);
            for channel in Channel::BAYER {
                let k = model.k(channel);
                assert!((2.1..=6.4).contains(&k), "seed {seed}: {k}");
            }
            let ratio = model.k(Channel::R) / model.k(Channel::Gr);
            assert!((ratio - 1.45).abs() < 1e-12);
            assert_eq!(model.k(Channel::Gr), model.k(Channel::Gb));
        }
        let a = NoiseModel::new(&sensor, GainPoint::Max, NoiseDraw::Drawn, 5);
        let b = NoiseModel::new(&sensor, GainPoint::Max, NoiseDraw::Drawn, 5);
        assert_eq!(a, b);
    }

    #[test]
    fn motif_and_phase_variance_have_their_published_ranges() {
        let motif = PhaseTable::motif();
        let sensor = SensorDesc::ov08x40();
        let gr: Vec<f64> = [(0, 0), (2, 0), (0, 2), (2, 2)]
            .iter()
            .map(|&(x, y)| motif.get(sensor.phase_index(x, y)))
            .collect();
        assert_eq!(sensor.channel_at(0, 0), Channel::Gr);
        let max = gr.iter().cloned().fold(f64::MIN, f64::max);
        let min = gr.iter().cloned().fold(f64::MAX, f64::min);
        assert!((max - min - 0.0474).abs() < 1e-12);
        assert!((gr.iter().sum::<f64>() / 4.0 - 1.0).abs() < 1e-12);
        let var = PhaseTable::phase_variance();
        let lo = var.values().iter().cloned().fold(f64::MAX, f64::min);
        let hi = var.values().iter().cloned().fold(f64::MIN, f64::max);
        assert!((lo - 0.81).abs() < 1e-12 && (hi - 1.19).abs() < 1e-12);
        assert!(PhaseTable::new([0.0; 16]).is_err());
    }
}
