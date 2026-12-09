//! The frame generator: a pure function of (sensor, scene, seed, frame).
//!
//! Per frame:
//! 1. the signal plane: each sample's light in DN above black, without the
//!    motif (the truth plane `signal`);
//! 2. the expected raw mean m = motif(phase) × signal;
//! 3. noise, when on: a Poisson count of electrons at mean m / K, times K,
//!    plus Gaussian read noise, gives the white residual r = K·e + read − m.
//!    With the 4-cell model, r is filtered by the fitted class filter (see
//!    [`crate::correlation`]) over a 4-sample mirrored margin and scaled by
//!    √v(phase); without it, r is used as is;
//! 4. the sample black + m + noise, rounded and clipped to [0, white];
//! 5. defects, then high-bit corruption, when the scene asks for them.
//!
//! Every row has its own random stream (keyed by seed, frame and row), so a
//! frame is the same whatever the number of threads.

use serde::Serialize;

use crate::correlation::CorrelationModel;
use crate::corrupt::{self, CorruptTruth};
use crate::defects::DefectMap;
use crate::error::{invalid, SynthError};
use crate::noise::{NoiseModel, PhaseTable};
use crate::par::{for_each_band, try_for_each_band};
use crate::rng::{Poisson, Purpose, Rng, StreamKey};
use crate::scene::{ExposureMeta, Scene};
use crate::sensor::{Channel, ColorClass, SensorDesc};

/// The correlated-noise margin: the filter's radius.
const MARGIN: usize = crate::correlation::SUPPORT_RADIUS;

/// A generator for one sensor, scene and seed.
#[derive(Debug, Clone)]
pub struct Generator {
    sensor: SensorDesc,
    scene: Scene,
    seed: u64,
    noise: NoiseModel,
    motif: PhaseTable,
    phase_variance: PhaseTable,
    correlation: Option<&'static CorrelationModel>,
    defects: Option<DefectMap>,
}

/// One generated frame.
#[derive(Debug, Clone)]
pub struct Frame {
    pub index: u64,
    /// The samples in their 16-bit containers, row by row, `width` per row
    /// (high bits only where corrupted).
    pub samples: Vec<u16>,
    /// The truth: each sample's light in DN above black, no motif.
    pub signal: Vec<f32>,
    pub exposure: ExposureMeta,
    pub corrupt: Option<CorruptTruth>,
}

/// The settings a frame was generated with, for the sidecar.
#[derive(Debug, Clone, Serialize)]
pub struct GeneratorFacts<'a> {
    pub noise: &'a NoiseModel,
    pub motif: &'a PhaseTable,
    pub phase_variance: &'a PhaseTable,
    pub correlation: Option<&'a CorrelationModel>,
}

/// Reflects a coordinate into 0..n about the first and last samples, which
/// keeps its parity and so its CFA channel.
fn mirror(v: i64, n: i64) -> usize {
    let m = if v < 0 {
        -v
    } else if v >= n {
        2 * (n - 1) - v
    } else {
        v
    };
    m.clamp(0, n - 1) as usize
}

/// Draws the white Poisson-Gauss residual of one sample of mean `mean`.
fn residual(
    rng: &mut Rng,
    poisson: &mut Poisson,
    k: f64,
    mean: f64,
    read_sigma: f64,
) -> Result<f64, SynthError> {
    let mean = mean.max(0.0);
    poisson.set_mean(mean / k)?;
    let electrons = poisson.sample(rng) as f64;
    Ok(k * electrons - mean + read_sigma * rng.normal())
}

impl Generator {
    /// Validates the scene against the sensor and prepares the device
    /// (noise, correlation fit, defect map).
    pub fn new(sensor: SensorDesc, scene: Scene, seed: u64) -> Result<Self, SynthError> {
        scene.validate()?;
        let effects = &scene.effects;
        if (effects.motif || effects.correlated) && sensor.cell_phase().is_none() {
            return Err(invalid(
                "scene",
                format!(
                    "{}: the motif and correlated noise need a 4-cell grid",
                    scene.name
                ),
            ));
        }
        if effects.correlated
            && (sensor.width() as usize <= 2 * MARGIN || sensor.height() as usize <= 2 * MARGIN)
        {
            return Err(invalid(
                "scene",
                "the frame is smaller than the correlation support",
            ));
        }
        if effects.corrupt.is_some() && sensor.bits() >= 16 {
            return Err(invalid("scene", "a 16-bit sensor cannot carry high bits"));
        }
        let noise = NoiseModel::new(&sensor, scene.gain, scene.draw, seed);
        let correlation = if effects.correlated {
            Some(CorrelationModel::fitted()?)
        } else {
            None
        };
        let defects = match &effects.defects {
            Some(plan) => Some(DefectMap::generate(&sensor, plan, seed)?),
            None => None,
        };
        Ok(Self {
            motif: if effects.motif {
                PhaseTable::motif()
            } else {
                PhaseTable::identity()
            },
            phase_variance: if effects.correlated {
                PhaseTable::phase_variance()
            } else {
                PhaseTable::identity()
            },
            sensor,
            scene,
            seed,
            noise,
            correlation,
            defects,
        })
    }

    pub fn sensor(&self) -> &SensorDesc {
        &self.sensor
    }

    pub fn scene(&self) -> &Scene {
        &self.scene
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub fn noise(&self) -> &NoiseModel {
        &self.noise
    }

    pub fn defects(&self) -> Option<&DefectMap> {
        self.defects.as_ref()
    }

    pub fn facts(&self) -> GeneratorFacts<'_> {
        GeneratorFacts {
            noise: &self.noise,
            motif: &self.motif,
            phase_variance: &self.phase_variance,
            correlation: self.correlation,
        }
    }

    /// The motif gain in use at (x, y) (1 when the motif is off).
    pub fn motif_gain(&self, x: u32, y: u32) -> f64 {
        self.motif.get(self.sensor.phase_index(x, y))
    }

    /// The expected raw value of a clean sample whose signal is `signal`:
    /// black + motif × signal, clipped to white.
    pub fn expected_raw(&self, x: u32, y: u32, signal: f64) -> f64 {
        (f64::from(self.sensor.black()) + self.motif_gain(x, y) * signal)
            .clamp(0.0, f64::from(self.sensor.white()))
    }

    /// The variance of a clean sample around its expected value, quantisation
    /// included (0 when the noise is off, apart from quantisation).
    pub fn sample_variance(&self, x: u32, y: u32, signal: f64) -> f64 {
        let quantisation = 1.0 / 12.0;
        if !self.scene.effects.noise {
            return quantisation;
        }
        let channel = self.sensor.channel_at(x, y);
        let phase = self.sensor.phase_index(x, y);
        let mean = self.motif.get(phase) * signal;
        self.phase_variance.get(phase) * self.noise.variance(channel, mean) + quantisation
    }

    /// The truth plane of `frame` alone.
    pub fn signal_plane(&self, frame: u64) -> Vec<f32> {
        let (w, h) = (self.sensor.width() as usize, self.sensor.height() as usize);
        let sampler = self
            .scene
            .sampler(self.sensor.active(), self.sensor.dn_scale(), self.seed);
        let mut signal = vec![0f32; w * h];
        let sensor = &self.sensor;
        for_each_band(&mut signal, w, |first, band| {
            for (r, row) in band.chunks_mut(w).enumerate() {
                let y = (first + r) as u32;
                for (x, value) in row.iter_mut().enumerate() {
                    let x = x as u32;
                    *value = sampler.signal(sensor.channel_at(x, y), x, y, frame) as f32;
                }
            }
        });
        signal
    }

    /// Generates frame `index`.
    pub fn frame(&self, index: u64) -> Result<Frame, SynthError> {
        let signal = self.signal_plane(index);
        let (w, h) = (self.sensor.width() as usize, self.sensor.height() as usize);
        let mut samples = vec![0u16; w * h];
        let effects = &self.scene.effects;
        let black = f64::from(self.sensor.black());
        let white = f64::from(self.sensor.white());
        let finish = |value: f64| (black + value).round().clamp(0.0, white) as u16;
        let sensor = &self.sensor;
        let mean_at = |x: usize, y: usize| {
            self.motif.get(sensor.phase_index(x as u32, y as u32)) * f64::from(signal[y * w + x])
        };
        let read_sigma = self.noise.read_variance().sqrt();
        if !effects.noise {
            for_each_band(&mut samples, w, |first, band| {
                for (r, row) in band.chunks_mut(w).enumerate() {
                    for (x, sample) in row.iter_mut().enumerate() {
                        *sample = finish(mean_at(x, first + r));
                    }
                }
            });
        } else if let Some(model) = self.correlation {
            self.correlated(model, index, &mean_at, &mut samples, &finish)?;
        } else {
            try_for_each_band(&mut samples, w, |first, band| {
                for (r, row) in band.chunks_mut(w).enumerate() {
                    let y = first + r;
                    let key = StreamKey::frame(self.seed, index, Purpose::Noise, y as u64);
                    let mut rng = Rng::stream(key);
                    let mut samplers = [(); 4].map(|_| Poisson::zero());
                    for (x, sample) in row.iter_mut().enumerate() {
                        let channel = sensor.channel_at(x as u32, y as u32);
                        let mean = mean_at(x, y);
                        let poisson = &mut samplers[x & 3];
                        let r =
                            residual(&mut rng, poisson, self.noise.k(channel), mean, read_sigma)?;
                        *sample = finish(mean + r);
                    }
                }
                Ok::<(), SynthError>(())
            })?;
        }
        if let Some(defects) = &self.defects {
            defects.apply(&self.sensor, &mut samples, read_sigma, self.seed, index);
        }
        let corrupt = match &effects.corrupt {
            Some(plan) => Some(corrupt::apply(
                plan,
                &self.sensor,
                self.seed,
                index,
                &mut samples,
            )?),
            None => None,
        };
        Ok(Frame {
            index,
            samples,
            signal,
            exposure: self.scene.exposure_meta(index),
            corrupt,
        })
    }

    /// The 4-cell noise: white residuals over the mirrored margin, the
    /// separable class filters, the diagonal coupling and the phase scale.
    fn correlated(
        &self,
        model: &CorrelationModel,
        index: u64,
        mean_at: &(dyn Fn(usize, usize) -> f64 + Sync),
        samples: &mut [u16],
        finish: &(dyn Fn(f64) -> u16 + Sync),
    ) -> Result<(), SynthError> {
        let sensor = &self.sensor;
        let (w, h) = (sensor.width() as usize, sensor.height() as usize);
        let (ew, eh) = (w + 2 * MARGIN, h + 2 * MARGIN);
        let read_sigma = self.noise.read_variance().sqrt();

        // White residuals over the extended field; row ye has stream ye.
        let mut residuals = vec![0f32; ew * eh];
        try_for_each_band(&mut residuals, ew, |first, band| {
            let mut samplers = [(); 4].map(|_| Poisson::zero());
            for (r, row) in band.chunks_mut(ew).enumerate() {
                let ye = first + r;
                let my = mirror(ye as i64 - MARGIN as i64, h as i64);
                let key = StreamKey::frame(self.seed, index, Purpose::Noise, ye as u64);
                let mut rng = Rng::stream(key);
                for (xe, value) in row.iter_mut().enumerate() {
                    let mx = mirror(xe as i64 - MARGIN as i64, w as i64);
                    let channel = sensor.channel_at(mx as u32, my as u32);
                    let poisson = &mut samplers[xe & 3];
                    let mean = mean_at(mx, my);
                    *value = residual(&mut rng, poisson, self.noise.k(channel), mean, read_sigma)?
                        as f32;
                }
            }
            Ok::<(), SynthError>(())
        })?;

        // Horizontal Gaussian per class: row ye holds [green | red-blue].
        let green = model.filter(ColorClass::Green);
        let red_blue = model.filter(ColorClass::RedBlue);
        let mut horizontal = vec![0f32; 2 * w * eh];
        for_each_band(&mut horizontal, 2 * w, |first, band| {
            for (r, row) in band.chunks_mut(2 * w).enumerate() {
                let source = &residuals[(first + r) * ew..(first + r + 1) * ew];
                let (g_row, rb_row) = row.split_at_mut(w);
                for x in 0..w {
                    let window = &source[x..x + 2 * MARGIN + 1];
                    let (mut g, mut rb) = (0.0f64, 0.0f64);
                    for (d, &v) in window.iter().enumerate() {
                        g += green.taps[d] * f64::from(v);
                        rb += red_blue.taps[d] * f64::from(v);
                    }
                    g_row[x] = g as f32;
                    rb_row[x] = rb as f32;
                }
            }
        });

        // Vertical pass, centre and diagonal terms, phase scale, rounding.
        let scale: [f64; 16] = std::array::from_fn(|p| self.phase_variance.get(p).sqrt());
        for_each_band(samples, w, |first, band| {
            for (r, row) in band.chunks_mut(w).enumerate() {
                let y = first + r;
                let ye = y + MARGIN;
                for (x, sample) in row.iter_mut().enumerate() {
                    let xe = x + MARGIN;
                    let channel = sensor.channel_at(x as u32, y as u32);
                    let (filter, half) = match channel.class() {
                        ColorClass::RedBlue => (red_blue, w),
                        _ => (green, 0),
                    };
                    let mut vertical = 0.0f64;
                    for (d, tap) in filter.taps.iter().enumerate() {
                        let row_index = ye + d - MARGIN;
                        vertical += tap * f64::from(horizontal[row_index * 2 * w + half + x]);
                    }
                    let at = |yy: usize, xx: usize| f64::from(residuals[yy * ew + xx]);
                    let diagonal = at(ye - 1, xe - 1)
                        + at(ye - 1, xe + 1)
                        + at(ye + 1, xe - 1)
                        + at(ye + 1, xe + 1);
                    let n = filter.norm
                        * ((1.0 - filter.tau) * at(ye, xe)
                            + filter.tau * vertical
                            + filter.delta * diagonal);
                    let phase = sensor.phase_index(x as u32, y as u32);
                    *sample = finish(mean_at(x, y) + scale[phase] * n);
                }
            }
        });
        Ok(())
    }

    /// The channel at (x, y).
    pub fn channel_at(&self, x: u32, y: u32) -> Channel {
        self.sensor.channel_at(x, y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{Content, Effects};
    use crate::sensor::{Cfa, Rect};

    pub(crate) fn crop(width: u32, height: u32) -> SensorDesc {
        SensorDesc::new(
            "crop",
            width,
            height,
            Cfa::Grbg,
            10,
            64,
            1023,
            Rect::new(2, 0, width - 4, height),
            Some([0, 0]),
        )
        .unwrap()
    }

    #[test]
    fn frames_are_pure_functions_of_scene_seed_and_index() {
        let scene = Scene::new("flat", Content::Flat { level: 120.0 }).unwrap();
        let generator = Generator::new(crop(128, 96), scene.clone(), 5).unwrap();
        let a = generator.frame(3).unwrap();
        let b = generator.frame(3).unwrap();
        assert_eq!(a.samples, b.samples);
        let again = Generator::new(crop(128, 96), scene.clone(), 5).unwrap();
        assert_eq!(again.frame(3).unwrap().samples, a.samples);
        assert_ne!(generator.frame(4).unwrap().samples, a.samples);
        let other = Generator::new(crop(128, 96), scene, 6).unwrap();
        assert_ne!(other.frame(3).unwrap().samples, a.samples);
    }

    #[test]
    fn noiseless_frames_are_the_rounded_expectation() {
        let scene = Scene::new(
            "ramp",
            Content::Ramp {
                from: 0.0,
                to: 900.0,
            },
        )
        .unwrap()
        .with_effects(Effects::none())
        .unwrap();
        let generator = Generator::new(crop(64, 8), scene, 1).unwrap();
        let frame = generator.frame(0).unwrap();
        for y in 0..8u32 {
            for x in 0..64u32 {
                let i = (y * 64 + x) as usize;
                let want = generator
                    .expected_raw(x, y, f64::from(frame.signal[i]))
                    .round();
                assert_eq!(f64::from(frame.samples[i]), want);
            }
        }
        // Outside the active area: black.
        assert_eq!(frame.samples[0], 64);
    }

    #[test]
    fn the_motif_needs_a_cell_grid() {
        let scene = Scene::new("flat", Content::Flat { level: 50.0 }).unwrap();
        assert!(Generator::new(SensorDesc::mono8(), scene, 0).is_err());
    }
}
