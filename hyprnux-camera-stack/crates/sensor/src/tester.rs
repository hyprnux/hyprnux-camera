//! A tester's starting file: `sensors/<sensor>.toml` filled with
//! the values the stack uses now for one sensor, each commented with where
//! it comes from, so that a tester changes what they measured and leaves
//! the rest. `hyprnux-camera-stack-tool sensor-file <sensor>` prints it.
//!
//! The keys are [`crate::tuning`]'s image keys: the black level, the gain
//! unity code, the two delays, the noise model and, for a quad sensor, the
//! quad field. The file changes nothing as printed: read back over its own
//! sensor file it gives the same description (the tests check it). Colour
//! keys are not printed: a shipped `<sensor>.toml` gives them under the
//! tester's levels, and a sensor without one is neutral.

use std::fmt::Write as _;

use crate::description::SensorDescription;

/// Where a sensor's description came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin<'a> {
    /// A shipped sensor file, by its path as it was read.
    File(&'a str),
    /// The description the daemon read from the sensor's driver (its
    /// `probed/<sensor>.yaml`, [`crate::probe`]): its image values are the
    /// fallback's assumptions.
    Driver,
}

/// The starting file for `sensor`, from `origin`; `shipped_toml` is the
/// shipped `<sensor>.toml` when there is one (its colour keys stay below).
pub fn starting_file(
    sensor: &SensorDescription,
    origin: Origin<'_>,
    shipped_toml: Option<&str>,
) -> String {
    let name = sensor.name().as_str();
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# {name}: a starting sensors/{name}.toml, the values in use now.\n\
         # Put it in /etc/hyprnux/camera/sensors/ (every user), or keep the\n\
         # keys you change in ~/.config/hyprnux/camera/sensors/ (1024 bytes\n\
         # at most). Check: hyprnux-camera-stack-tool settings --check FILE"
    );
    let black = sensor.black_level();
    let [r, gr, gb, b] = black.levels();
    let bits = black.bits();
    let _ = writeln!(
        out,
        "{}",
        source(
            origin,
            &format!("black_level, at {bits} bits"),
            &format!("64 at 10 bits, scaled to {bits} bits")
        )
    );
    let _ = writeln!(out, "black-level = [{r}, {gr}, {gb}, {b}]");
    let gain = sensor.analogue_gain();
    let codes = format!("codes {}..{}", gain.min().get(), gain.max().get());
    let _ = writeln!(
        out,
        "{}",
        source(
            origin,
            &format!("the code of 1x, {codes}"),
            &format!("the smallest code is 1x, {codes} [driver]")
        )
    );
    let _ = writeln!(out, "gain-unity-code = {}", gain.unity().get());
    let delays = sensor.delays();
    let _ = writeln!(out, "{}", source(origin, "delays, in frames", "two frames"));
    let _ = writeln!(out, "delay-exposure = {}", delays.exposure().get());
    let _ = writeln!(
        out,
        "delay-analogue-gain = {}",
        delays.analogue_gain().get()
    );
    let noise = sensor.noise();
    let _ = writeln!(
        out,
        "{}",
        source(
            origin,
            "noise: DN per e-, read DN², at these codes",
            "a generic small sensor's noise at its gain range, not measured"
        )
    );
    let _ = writeln!(out, "noise-k = {}", noise.k_dn_per_e());
    let _ = writeln!(out, "noise-read = {}", noise.read_dn2());
    let _ = writeln!(out, "noise-at-analogue = {}", noise.analogue_code().get());
    let _ = writeln!(out, "noise-at-digital = {}", noise.digital_code().get());
    if let Some(quad) = sensor.quad_field() {
        let _ = writeln!(out, "{}", source(origin, "quad_field", "quad_field"));
        let _ = writeln!(out, "quad-min-level = {}", quad.min_level_dn());
        let _ = writeln!(out, "quad-warm-up = {}", quad.warm_up());
        let _ = writeln!(out, "quad-ema = {}", quad.ema());
        let _ = writeln!(out, "quad-cap = {}", quad.cap());
        let _ = writeln!(out, "quad-bound = {}", quad.bound());
    }
    let _ = match shipped_toml {
        Some(path) => writeln!(
            out,
            "# Colour: {path} gives it; a ccm-, locus- or shading- key\n\
             # here replaces its own (README, \"Refining a sensor\")."
        ),
        None => writeln!(
            out,
            "# [assumption] neutral colour: no matrix, grey-world white balance,\n\
             # no lens shading. ccm-, locus- and shading- keys give them (README,\n\
             # \"Refining a sensor\")."
        ),
    };
    out
}

/// A value's comment line: the shipped file's path, or the assumption.
fn source(origin: Origin<'_>, file: &str, assumption: &str) -> String {
    match origin {
        Origin::File(path) => format!("# [file {path}] {file}."),
        Origin::Driver => format!("# [assumption] {assumption}."),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::probe::{describe, DriverFacts, DriverMode, Range};
    use crate::tuning::{read_layer, Levels, USER_MAX_BYTES};

    const OV08X40: &str = include_str!("../../../data/sensors/ov08x40.yaml");

    /// `text` read as a per-sensor file over `yaml`: no note, and the same
    /// description.
    fn changes_nothing(text: &str, yaml: &str, base: &SensorDescription) {
        let layer = read_layer(Path::new("sensors/x.toml"), text.as_bytes());
        assert!(layer.notes.is_empty(), "{:?}\n{text}", layer.notes);
        let levels = Levels {
            computer: Some(&layer),
            ..Levels::default()
        };
        assert!(levels.has_image_keys());
        let file = format!("{}.yaml", base.name().as_str());
        let read = levels
            .description(Path::new(&file), yaml.as_bytes())
            .unwrap();
        assert_eq!(&read, base, "{text}");
    }

    #[test]
    fn a_shipped_sensor_s_file_names_it_and_changes_nothing() {
        let base =
            SensorDescription::from_yaml(Path::new("ov08x40.yaml"), OV08X40.as_bytes()).unwrap();
        let text = starting_file(
            &base,
            Origin::File("data/sensors/ov08x40.yaml"),
            Some("data/sensors/ov08x40.toml"),
        );
        assert!(text.contains("# [file data/sensors/ov08x40.yaml] black_level, at 10 bits."));
        assert!(text.contains("quad-warm-up = "));
        assert!(!text.contains("[assumption]"));
        changes_nothing(&text, OV08X40, &base);
    }

    #[test]
    fn a_probed_sensor_s_file_names_each_assumption_and_changes_nothing() {
        let range = |min, max, default| Range {
            min,
            max,
            step: 1,
            default,
        };
        let facts = DriverFacts {
            name: "xx2000".into(),
            modes: vec![DriverMode {
                code: crate::description::BusCode::Sbggr10,
                width: 2000,
                height: 1500,
                active: Some((8, 8, 1984, 1484)),
                pixel_rate: Some(160_000_000),
                hblank: Some(range(200, 200, 200)),
                vblank: Some(range(60, 31_267, 100)),
                exposure: Some(range(4, 1592, 1000)),
            }],
            analogue: Some(range(16, 248, 16)),
            digital: Some(range(256, 4095, 1024)),
            flipped: true,
        };
        let probed = describe(&facts).unwrap();
        let text = starting_file(&probed.description, Origin::Driver, None);
        for line in [
            "# [assumption] 64 at 10 bits, scaled to 10 bits.",
            "black-level = [64, 64, 64, 64]",
            "# [assumption] the smallest code is 1x, codes 16..248 [driver].",
            "gain-unity-code = 16",
            "# [assumption] two frames.",
            "delay-exposure = 2",
            "# [assumption] a generic small sensor's noise at its gain range, not measured.",
            "# [assumption] neutral colour: no matrix, grey-world white balance,",
        ] {
            assert!(text.lines().any(|l| l == line), "{line:?} in\n{text}");
        }
        assert!(!text.contains("quad-"));
        // The whole file fits the user's level.
        assert!(text.len() <= USER_MAX_BYTES, "{} bytes", text.len());
        changes_nothing(&text, &probed.text, &probed.description);
    }

    /// The noise a probed sensor is given is read back whole at the two
    /// ends of the gain codes the probe accepts and with no gain control at
    /// all: the ranges of `noise-k` and `noise-read` hold what it writes.
    #[test]
    fn a_probed_sensor_s_noise_is_inside_the_ranges_at_the_ends_of_the_gains() {
        let range = |min, max, default| Range {
            min,
            max,
            step: 1,
            default,
        };
        let mode = DriverMode {
            code: crate::description::BusCode::Sbggr10,
            width: 2000,
            height: 1500,
            active: None,
            pixel_rate: Some(160_000_000),
            hblank: Some(range(200, 200, 200)),
            vblank: Some(range(60, 31_267, 100)),
            exposure: Some(range(4, 1592, 1000)),
        };
        let ends = [
            // The smallest gains: the least K (the floor catches it).
            (Some(range(1, 2, 1)), Some(range(1, 2, 1))),
            // A total gain of 3, the least a sensor can reach in practice.
            (Some(range(1, 3, 1)), None),
            // The largest codes, the digital gain held at its top.
            (Some(range(1, 16_383, 1)), Some(range(1, 16_383, 16_383))),
            // No gain control at all.
            (None, None),
        ];
        for (analogue, digital) in ends {
            let facts = DriverFacts {
                name: "xx2000".into(),
                modes: vec![mode.clone()],
                analogue,
                digital,
                flipped: false,
            };
            let probed = describe(&facts).unwrap();
            let text = starting_file(&probed.description, Origin::Driver, None);
            let noise = probed.description.noise();
            assert!(noise.k_dn_per_e() >= crate::probe::NOISE_K_MIN);
            assert!(noise.k_dn_per_e() <= crate::probe::NOISE_K_MAX);
            assert!(noise.read_dn2() >= crate::probe::NOISE_READ_MIN);
            assert!(noise.read_dn2() <= crate::probe::NOISE_READ_MAX);
            changes_nothing(&text, &probed.text, &probed.description);
            println!(
                "noise at the ends: K {} read {}",
                noise.k_dn_per_e(),
                noise.read_dn2()
            );
        }
    }
}
