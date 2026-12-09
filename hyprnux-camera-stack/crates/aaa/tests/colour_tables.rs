//! The colour matrix and shading grids from the made-up calibration file:
//! the file's tables at its illuminants, linear in mired between them, the
//! nearest beyond them, weakened above the gain knee, neutral without a
//! file.

#![allow(clippy::unwrap_used)]

mod common;

use hyprnux_camera_stack_aaa::colour::{strength, Colour, ColourTuning, MatrixStrength};
use hyprnux_camera_stack_sensor::calib::LSC_NODES;
use hyprnux_camera_stack_sensor::tuning::ColourData;

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn close(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> bool {
    (0..3).all(|i| (0..3).all(|j| (a[i][j] - b[i][j]).abs() < 1e-12))
}

/// The expected tables for saturation `a`, shading coefficients `c` (R,
/// Gr, Gb, B) and strength `k`.
fn check(colour: &Colour, a: f64, c: [f64; 4], k: f64) {
    let fitted = common::ccm(a);
    let mut want = IDENTITY;
    for (i, row) in want.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = k * fitted[i][j] + (1.0 - k) * *v;
        }
    }
    assert!(close(colour.ccm(), want), "{:?} vs {want:?}", colour.ccm());
    for row in colour.ccm() {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    for (plane, c) in colour.lsc().iter().zip(c) {
        for (node, &g) in plane.iter().enumerate() {
            // The file holds 4 decimals.
            let want = 1.0 + k * (common::lsc_gain(c, node) - 1.0);
            assert!(
                (f64::from(g) - want).abs() < 1e-4,
                "node {node}: {g} vs {want}"
            );
        }
    }
}

#[test]
fn the_tables_follow_the_white_point_and_the_gain() {
    // The module's calibration alone: its matrices at full strength.
    let calibration = ColourTuning::from(Some(common::calibration("test", 0.3)));
    let mut colour = Colour::new();
    let [(m0, c0), (m1, c1)] = common::LSC;
    // At the illuminants, between them (linear in mired: the made-up
    // matrices are linear in a), beyond them.
    for (mired, t) in [
        (m0, 0.0),
        (m1, 1.0),
        (0.5 * (m0 + m1), 0.5),
        (m0 + 0.25 * (m1 - m0), 0.25),
        (125.0, 0.0),
        (500.0, 1.0),
    ] {
        colour.update(&calibration, Some(mired), 1.0);
        let a = 0.3 + t * (0.42 - 0.3);
        let c: [f64; 4] = std::array::from_fn(|i| c0[i] + t * (c1[i] - c0[i]));
        check(&colour, a, c, 1.0);
    }
    // Above the knee: weakened toward neutral.
    for gain in [4.0, 8.0, 15.5, 64.0] {
        colour.update(&calibration, Some(m0), gain);
        check(&colour, 0.3, c0, strength(gain));
    }
    assert!((strength(8.0) - 0.8).abs() < 1e-12);
    // No white point: the tables at the fallback temperature.
    let fallback = calibration.data.fallback_mired();
    colour.update(&calibration, Some(fallback), 1.0);
    let at_fallback = colour.clone();
    colour.update(&calibration, None, 1.0);
    assert_eq!(colour.ccm(), at_fallback.ccm());
    assert_eq!(colour.lsc(), at_fallback.lsc());
    // No data, or the matrices at strength 0 without shading: identity
    // and flat. (No data at a strength above 0 is no longer neutral: the
    // generic matrix stands in, see the test of that name below.)
    let no_shading = ColourTuning::new(ColourData::none(), MatrixStrength::NONE);
    let mut off = calibration.clone();
    off.strength = MatrixStrength::NONE;
    for (tuning, m) in [
        (&ColourTuning::neutral(), Some(200.0)),
        (&no_shading, Some(200.0)),
    ] {
        colour.update(tuning, m, 1.0);
        assert_eq!(colour.ccm(), IDENTITY);
        assert!(colour.lsc().iter().all(|p| p == &[1.0f32; LSC_NODES]));
    }
    // Strength 0 keeps the module's shading and drops its matrices.
    colour.update(&off, Some(m0), 1.0);
    assert_eq!(colour.ccm(), IDENTITY);
    let mut shaded = Colour::new();
    shaded.update(&calibration, Some(m0), 1.0);
    assert_eq!(colour.lsc(), shaded.lsc());
}
