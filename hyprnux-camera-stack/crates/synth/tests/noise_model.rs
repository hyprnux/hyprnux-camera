//! The generated noise matches its model: on white-noise flats, the pair
//! variance of each channel against its mean level is a line whose slope is
//! K and whose intercept is the read variance plus the quantisation 1/12.
//!
//! Tolerances, stated: the slope within 2 % of K, the intercept within
//! 2 DN² (10-bit), and each level's variance within 4 standard errors of the
//! model (relative SE √(2/(n − 1)) of a sample variance of n values). A
//! 1024x1024 crop gives 262 144 samples per channel and level.

use std::error::Error;

use hyprnux_camera_stack_synth::generate::Generator;
use hyprnux_camera_stack_synth::metrics::noise::linear_fit;
use hyprnux_camera_stack_synth::metrics::plane::raw_channel;
use hyprnux_camera_stack_synth::noise::{GainPoint, NoiseDraw};
use hyprnux_camera_stack_synth::scene::{Content, Effects, Scene, FLAT_LEVELS};
use hyprnux_camera_stack_synth::sensor::{Cfa, Rect, SensorDesc};

fn crop() -> Result<SensorDesc, Box<dyn Error>> {
    Ok(SensorDesc::new(
        "crop",
        1024,
        1024,
        Cfa::Grbg,
        10,
        64,
        1023,
        Rect::new(0, 0, 1024, 1024),
        Some([0, 0]),
    )?)
}

fn check(gain: GainPoint, draw: NoiseDraw, seed: u64) -> Result<(), Box<dyn Error>> {
    let sensor = crop()?;
    let region = Rect::new(0, 0, 1024, 1024);
    let mut points: Vec<Vec<(f64, f64)>> = vec![Vec::new(); 4];
    let mut model = None;
    for &level in &FLAT_LEVELS {
        let scene = Scene::new("flat", Content::Flat { level })?
            .with_effects(Effects::white_noise())?
            .with_gain(gain, draw);
        let generator = Generator::new(sensor.clone(), scene, seed)?;
        let (a, b) = (generator.frame(0)?, generator.frame(1)?);
        for (c, &channel) in sensor.cfa().channels().iter().enumerate() {
            let pa = raw_channel(&sensor, &a.samples, channel, region)?;
            let pb = raw_channel(&sensor, &b.samples, channel, region)?;
            let n = pa.data().len() as f64;
            let diff: Vec<f64> = pa
                .data()
                .iter()
                .zip(pb.data())
                .map(|(x, y)| x - y)
                .collect();
            let dm = diff.iter().sum::<f64>() / n;
            let var = diff.iter().map(|d| (d - dm).powi(2)).sum::<f64>() / (n - 1.0) / 2.0;
            let mean = (pa.data().iter().sum::<f64>() + pb.data().iter().sum::<f64>()) / (2.0 * n)
                - f64::from(sensor.black());
            let (px, py) = sensor.cfa().position(channel).ok_or("no site")?;
            let want = generator.sample_variance(px, py, level);
            let se = want * (2.0 / (n - 1.0)).sqrt();
            assert!(
                (var - want).abs() <= 4.0 * se,
                "{gain:?} {channel:?} level {level}: variance {var} against {want} (SE {se})"
            );
            points[c].push((mean, var));
        }
        model = Some(generator.noise().clone());
    }
    let model = model.ok_or("no level")?;
    for (c, &channel) in sensor.cfa().channels().iter().enumerate() {
        let (x, y): (Vec<f64>, Vec<f64>) = points[c].iter().copied().unzip();
        let fit = linear_fit(&x, &y)?;
        let k = model.k(channel);
        let intercept = model.read_variance() + 1.0 / 12.0;
        assert!(
            (fit.slope - k).abs() <= 0.02 * k,
            "{gain:?} {channel:?}: slope {} against K {k}",
            fit.slope
        );
        assert!(
            (fit.intercept - intercept).abs() <= 2.0,
            "{gain:?} {channel:?}: intercept {} against {intercept}",
            fit.intercept
        );
    }
    Ok(())
}

#[test]
fn a_drawn_device_at_maximum_gain() -> Result<(), Box<dyn Error>> {
    check(GainPoint::Max, NoiseDraw::Drawn, 11)
}

#[test]
fn the_nominal_device_at_unity_gain() -> Result<(), Box<dyn Error>> {
    check(GainPoint::Min, NoiseDraw::Nominal, 12)
}
