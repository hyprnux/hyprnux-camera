//! The 24 colour patches of the synthetic chart through the
//! free colour path of a sensor with no colour data (the generic matrix at
//! the strength of `matrix`, then the six mixes), against a matrix
//! multiplication written out here. For the OV02E10 and the HI556 (their
//! shipped sensor files) and for the XX2000 (a sensor described from its
//! driver, as a tester's is). No GPU, no device, no daemon.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::needless_range_loop)]

use std::path::Path;

use hyprnux_camera_stack_aaa::colour::{
    free_matrix, mix_matrix, Colour, ColourTuning, MatrixStrength,
};
use hyprnux_camera_stack_sensor::description::BusCode;
use hyprnux_camera_stack_sensor::probe::{describe, DriverFacts, DriverMode, Range};
use hyprnux_camera_stack_sensor::tuning::{self, Levels};
use hyprnux_camera_stack_sensor::units::Name;
use hyprnux_camera_stack_sensor::SensorDescription;
use hyprnux_camera_stack_synth::scene::{Chart, PatchKind};
use hyprnux_camera_stack_synth::sensor::Rect;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");

/// The `matrix` strength and the six mixes the test sets: (rg, rb, gr, gb,
/// br, bg).
const STRENGTH: f64 = 0.8;
const MIXES: [f64; 6] = [0.2, 0.0, 0.0, -0.15, 0.1, 0.0];

/// A sensor described by a shipped file.
fn from_file(name: &str) -> SensorDescription {
    let path = Path::new(DATA).join("sensors").join(format!("{name}.yaml"));
    let bytes = std::fs::read(&path).unwrap();
    SensorDescription::from_yaml(&path, &bytes).unwrap()
}

/// The XX2000 a tester's driver gives (the sensor crate's own example).
fn xx2000() -> SensorDescription {
    let range = |min, max, default| Range {
        min,
        max,
        step: 1,
        default,
    };
    describe(&DriverFacts {
        name: "xx2000".into(),
        modes: vec![DriverMode {
            code: BusCode::Sbggr10,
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
        flipped: false,
    })
    .unwrap()
    .description
}

/// The mean of the ten matrices of the shipped OV08X40 file, read here and
/// averaged here (not the code's constant): the matrix the reference uses.
fn shipped_mean() -> [[f64; 3]; 3] {
    let path = Path::new(DATA).join("sensors/ov08x40.toml");
    let layer = tuning::read_layer(&path, &std::fs::read(&path).unwrap());
    let levels = Levels {
        general: Some(&layer),
        ..Levels::default()
    };
    let (data, _) = levels.colour(&Name::new("ov08x40").unwrap());
    assert_eq!(data.ccm().len(), 10);
    let mut mean = [[0.0_f64; 3]; 3];
    for entry in data.ccm() {
        for (mean_row, row) in mean.iter_mut().zip(entry.m.rows()) {
            for (mean, value) in mean_row.iter_mut().zip(row) {
                *mean += value / 10.0;
            }
        }
    }
    mean
}

/// `m` applied to the colour `v`.
fn apply(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// The six mixes applied to a colour, written from their definition: the
/// output x is the colour x plus the share `mix-xy` of y and of z, taken
/// from x itself, so a grey stays grey.
fn mixed(v: [f64; 3]) -> [f64; 3] {
    let [rg, rb, gr, gb, br, bg] = MIXES;
    let [r, g, b] = v;
    [
        r + rg * (g - r) + rb * (b - r),
        g + gr * (r - g) + gb * (b - g),
        b + br * (r - b) + bg * (g - b),
    ]
}

/// The colour a patch has after the white balance: camera RGB over the
/// white, times the white-balance gains the chart was made with.
fn balanced(chart: &Chart, camera: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|c| camera[c] / chart.white * chart.wb_gains[c])
}

/// The chart's 24 colour patches, white-balanced.
fn chart_colours() -> Vec<(String, [f64; 3])> {
    let chart = Chart::bench();
    let patches: Vec<_> = chart
        .patches(Rect::new(0, 0, 1920, 1080))
        .into_iter()
        .filter(|patch| patch.kind == PatchKind::Color)
        .collect();
    assert_eq!(patches.len(), 24);
    patches
        .into_iter()
        .map(|patch| (patch.name, balanced(&chart, patch.camera_dn)))
        .collect()
}

/// The matrix the engine makes for a sensor with no colour data: the
/// colour tables at the strength, then the mixes (no hue here).
fn engine_matrix(description: &SensorDescription, strength: f64) -> [[f64; 3]; 3] {
    let levels = Levels::default();
    let (data, refused) = levels.colour(description.name());
    assert!(refused.is_empty(), "{refused:?}");
    assert!(
        data.ccm().is_empty(),
        "{} has colour data",
        description.name().as_str()
    );
    let tuning = ColourTuning::new(data, MatrixStrength::new(strength).unwrap());
    let mut colour = Colour::new();
    colour.update(&tuning, None, 1.0);
    let [rg, rb, gr, gb, br, bg] = MIXES;
    free_matrix(None, mix_matrix(rg, rb, gr, gb, br, bg), &colour.ccm())
}

#[test]
fn the_24_patches_through_the_generic_matrix_and_the_mixes_match_an_independent_multiply() {
    let mg = shipped_mean();
    let chart = chart_colours();
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    // I + s (MG - I), written out.
    let dosed: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| identity[i][j] + STRENGTH * (mg[i][j] - identity[i][j]))
    });
    for description in [from_file("ov02e10"), from_file("hi556"), xx2000()] {
        let name = description.name().as_str().to_owned();
        let matrix = engine_matrix(&description, STRENGTH);
        let mut moved = 0;
        for (patch, rgb) in &chart {
            // The engine's single matrix, and the two steps one after the
            // other: the dosed generic matrix, then the mixes.
            let got = apply(&matrix, *rgb);
            let want = mixed(apply(&dosed, *rgb));
            for c in 0..3 {
                // The constant holds the mean to five decimals.
                assert!(
                    (got[c] - want[c]).abs() < 2e-4,
                    "{name}, {patch}, channel {c}: {} vs {}",
                    got[c],
                    want[c]
                );
            }
            if (0..3).any(|c| (got[c] - rgb[c]).abs() > 0.01) {
                moved += 1;
            }
        }
        // The image changes: the colours (the greys do not) move by over 1 %.
        assert!(moved >= 10, "{name}: only {moved} of 24 patches moved");
    }
}

#[test]
fn the_neutral_patches_stay_neutral_and_matrix_zero_changes_nothing_bit_for_bit() {
    let chart = chart_colours();
    for description in [from_file("ov02e10"), from_file("hi556"), xx2000()] {
        let name = description.name().as_str().to_owned();
        // `matrix = 0` and the mixes at 0 are today's: a patch is untouched.
        let levels = Levels::default();
        let (data, _) = levels.colour(description.name());
        let mut colour = Colour::new();
        colour.update(&ColourTuning::new(data, MatrixStrength::NONE), None, 1.0);
        let none = free_matrix(
            None,
            mix_matrix(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            &colour.ccm(),
        );
        for (patch, rgb) in &chart {
            assert_eq!(apply(&none, *rgb), *rgb, "{name}, {patch}");
        }
        // With the strength and the mixes, a grey keeps its three equal
        // channels (the rows sum to 1, to a few parts in 100 000).
        let matrix = engine_matrix(&description, STRENGTH);
        let greys: Vec<_> = chart
            .iter()
            .filter(|(_, rgb)| (rgb[0] - rgb[1]).abs() < 1e-9 && (rgb[1] - rgb[2]).abs() < 1e-9)
            .collect();
        assert!(greys.len() >= 3, "{name}: {} exact greys", greys.len());
        for (patch, rgb) in greys {
            let got = apply(&matrix, *rgb);
            assert!(
                (got[1] - got[0]).abs() < 2e-4 && (got[2] - got[0]).abs() < 2e-4,
                "{name}, {patch}: {got:?} from {rgb:?}"
            );
        }
    }
}
