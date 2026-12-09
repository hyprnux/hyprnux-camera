//! The four levels of `digital-gain` (`sensor`, `unity`, `2x`,
//! `4x`) as the sensor's digital gain code the loops ask for: the unity code
//! times the level, in the sensor's range. On the OV02E10 (unity 256, last
//! code 1020: 4x is 1020) and, for the other end of the range, the OV08X40.

#![allow(clippy::unwrap_used)]

use std::path::Path;

use hyprnux_camera_stack_aaa::colour::ColourTuning;
use hyprnux_camera_stack_aaa::Loops;
use hyprnux_camera_stack_sensor::settings::{CameraSettings, DigitalGain};
use hyprnux_camera_stack_sensor::SensorDescription;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");

/// A sensor described by a shipped file.
fn described(name: &str) -> SensorDescription {
    let path = Path::new(DATA).join("sensors").join(format!("{name}.yaml"));
    SensorDescription::from_yaml(&path, &std::fs::read(&path).unwrap()).unwrap()
}

/// The digital gain code the loops of `sensor` ask for at `level`.
fn asked_code(sensor: &SensorDescription, level: DigitalGain) -> u32 {
    let mode = sensor.modes()[0].clone();
    let settings = CameraSettings {
        digital_gain: level,
        ..CameraSettings::default()
    };
    Loops::new(sensor, &mode, None, None, settings, ColourTuning::neutral())
        .unwrap()
        .sensor_digital_gain()
        .get()
}

#[test]
fn the_four_levels_on_the_ov02e10_are_256_256_512_and_1020() {
    let sensor = described("ov02e10");
    let range = sensor.digital_gain();
    assert_eq!(
        (range.min().get(), range.max().get()),
        (256, 1020),
        "the ov02e10 file's digital gain range moved: update the numbers here"
    );
    assert_eq!(range.driver_default().get(), 256);
    // `sensor` keeps the driver's code, `unity` the smallest, then the
    // multiples; 4 x 256 is 1024, past the last code, so the last code.
    assert_eq!(asked_code(&sensor, DigitalGain::Sensor), 256);
    assert_eq!(asked_code(&sensor, DigitalGain::Unity), 256);
    assert_eq!(asked_code(&sensor, DigitalGain::Double), 512);
    assert_eq!(asked_code(&sensor, DigitalGain::Quadruple), 1020);
}

#[test]
fn the_levels_follow_the_unity_code_and_stop_at_the_last_code_on_the_ov08x40() {
    let sensor = described("ov08x40");
    let range = sensor.digital_gain();
    let (min, max) = (range.min().get(), range.max().get());
    assert_eq!(min, 1024);
    assert_eq!(
        asked_code(&sensor, DigitalGain::Sensor),
        range.driver_default().get()
    );
    assert_eq!(asked_code(&sensor, DigitalGain::Unity), min);
    assert_eq!(asked_code(&sensor, DigitalGain::Double), 2 * min);
    assert_eq!(
        asked_code(&sensor, DigitalGain::Quadruple),
        (4 * min).min(max)
    );
}

#[test]
fn the_level_is_the_unity_code_times_one_two_or_four_in_the_range_of_each_sensor() {
    for name in ["ov02e10", "hi556", "ov08x40"] {
        let sensor = described(name);
        let range = sensor.digital_gain();
        let (min, max) = (u64::from(range.min().get()), u64::from(range.max().get()));
        for (level, times) in [
            (DigitalGain::Unity, 1),
            (DigitalGain::Double, 2),
            (DigitalGain::Quadruple, 4),
        ] {
            let want = (min * times).clamp(min, max);
            assert_eq!(
                u64::from(asked_code(&sensor, level)),
                want,
                "{name}, {level:?}"
            );
            assert_eq!(
                u64::from(range.times_unity(times as u32).get()),
                want,
                "{name}, {level:?}"
            );
        }
        // One time is the unity code itself.
        assert_eq!(range.times_unity(1), range.unity());
    }
}

#[test]
fn the_words_of_the_four_levels_read_back() {
    use hyprnux_camera_stack_sensor::config::{Key, Layer, Source};
    for (word, level) in [
        ("sensor", DigitalGain::Sensor),
        ("unity", DigitalGain::Unity),
        ("2x", DigitalGain::Double),
        ("4x", DigitalGain::Quadruple),
    ] {
        let layer: Layer = hyprnux_camera_stack_sensor::config::read_layer(
            Source::User,
            Path::new("config.toml"),
            format!("digital-gain = \"{word}\"\n").as_bytes(),
        );
        assert!(layer.notes.is_empty(), "{word}: {:?}", layer.notes);
        let settings = hyprnux_camera_stack_sensor::config::merge(&[layer]).settings;
        assert_eq!(settings.digital_gain, level, "{word}");
        assert_eq!(
            level.times(),
            [None, Some(1), Some(2), Some(4)][level as usize]
        );
    }
    assert!(Key::from_name("digital-gain").is_some());
}
