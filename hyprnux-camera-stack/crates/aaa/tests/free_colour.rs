//! The generic colour matrix of a sensor with no colour data,
//! and the order the free colour factors are multiplied in (hue, the six
//! mixes, then the sensor's matrix). No GPU, no device.

#![allow(clippy::unwrap_used)]

use std::path::Path;

use hyprnux_camera_stack_aaa::colour::{
    free_matrix, hue_matrix, mix_matrix, mul3, strength, Colour, ColourTuning, MatrixStrength,
    GENERIC_MATRIX,
};
use hyprnux_camera_stack_sensor::calib::LSC_NODES;
use hyprnux_camera_stack_sensor::tuning::{self, ColourData, Levels};
use hyprnux_camera_stack_sensor::units::Name;

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
const EYE: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn close(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3], tolerance: f64) -> bool {
    (0..3).all(|i| (0..3).all(|j| (a[i][j] - b[i][j]).abs() <= tolerance))
}

/// The colour data a calibration text gives (every level merged, one).
fn colour_data_of(text: &str) -> ColourData {
    let layer = tuning::read_layer(Path::new("sensors/test.toml"), text.as_bytes());
    assert!(layer.notes.is_empty(), "{:?}", layer.notes);
    let levels = Levels {
        general: Some(&layer),
        ..Levels::default()
    };
    let (data, refused) = levels.colour(&Name::new("ov02e10").unwrap());
    assert!(refused.is_empty(), "{refused:?}");
    data
}

/// The ccm of `tuning` at no white estimate and `gain`.
fn ccm_of(tuning: &ColourTuning, mired: Option<f64>, gain: f64) -> [[f64; 3]; 3] {
    let mut colour = Colour::new();
    colour.update(tuning, mired, gain);
    colour.ccm()
}

/// The text of a one-matrix calibration at 5000 K.
fn one_matrix_text(rows: &[[f64; 3]; 3]) -> String {
    let numbers: Vec<String> = rows.iter().flatten().map(|v| format!("{v}")).collect();
    format!("ccm-5000 = [{}]\n", numbers.join(", "))
}

#[test]
fn the_generic_matrix_is_the_mean_of_the_ten_matrices_of_the_shipped_ov08x40_file() {
    let path = Path::new(DATA).join("sensors/ov08x40.toml");
    let bytes = std::fs::read(&path).unwrap();
    // The file's head states where the matrices come from, as the code's
    // comment on the constant repeats it.
    let head = String::from_utf8_lossy(&bytes);
    for word in ["Armin Felder", "28297", "CC0-1.0"] {
        assert!(
            head.contains(word),
            "{word} is no longer in the file's head"
        );
    }
    let layer = tuning::read_layer(&path, &bytes);
    assert!(layer.notes.is_empty(), "{:?}", layer.notes);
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
    // The constant holds five decimals of the mean.
    assert!(
        close(&mean, &GENERIC_MATRIX, 6e-6),
        "{mean:?} vs {GENERIC_MATRIX:?}"
    );
    // A matrix of unit rows, as a calibration's must be.
    for row in GENERIC_MATRIX {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-3, "{row:?}");
    }
}

#[test]
fn empty_data_at_a_strength_gives_the_generic_matrix_dosed_and_faded_like_a_fitted_one() {
    // The twin: a data of one matrix, the generic one, at the same strength
    // and gain, gives the same tables as no data at all.
    let twin = colour_data_of(&one_matrix_text(&GENERIC_MATRIX));
    assert_eq!(twin.ccm().len(), 1);
    for s in [0.25, 0.5, 1.0, 2.0] {
        let strength_s = MatrixStrength::new(s).unwrap();
        for gain in [1.0, 4.0, 8.0, 64.0] {
            for mired in [None, Some(100.0), Some(500.0)] {
                let empty = ccm_of(
                    &ColourTuning::new(ColourData::none(), strength_s),
                    mired,
                    gain,
                );
                let one = ccm_of(&ColourTuning::new(twin.clone(), strength_s), mired, gain);
                assert!(close(&empty, &one, 1e-12), "s {s} gain {gain}: {empty:?}");
                // Written out: I + s (MG - I), then the gain's fade to I.
                let k = strength(gain);
                let want: [[f64; 3]; 3] = std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        let id = EYE[i][j];
                        k * (id + s * (GENERIC_MATRIX[i][j] - id)) + (1.0 - k) * id
                    })
                });
                assert!(close(&empty, &want, 1e-12), "s {s} gain {gain}");
                // Every row sums to 1 (a grey stays grey).
                for row in empty {
                    assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-3, "{row:?}");
                }
            }
        }
    }
    // Strength 1 at gain 1 is the generic matrix itself, number for number.
    let full = ccm_of(
        &ColourTuning::new(ColourData::none(), MatrixStrength::FULL),
        None,
        1.0,
    );
    assert_eq!(full, GENERIC_MATRIX);
    // No shading comes with it: the grids stay flat.
    let mut colour = Colour::new();
    colour.update(
        &ColourTuning::new(ColourData::none(), MatrixStrength::FULL),
        None,
        1.0,
    );
    assert!(colour.lsc().iter().all(|p| p == &[1.0f32; LSC_NODES]));
}

#[test]
fn empty_data_at_strength_zero_is_the_neutral_path_bit_for_bit() {
    let mut colour = Colour::new();
    colour.update(
        &ColourTuning::new(ColourData::none(), MatrixStrength::NONE),
        Some(200.0),
        1.0,
    );
    assert_eq!(colour, Colour::new());
    assert_eq!(colour.ccm(), EYE);
    // Back from a strength to none: the neutral tables again, as if never.
    colour.update(
        &ColourTuning::new(ColourData::none(), MatrixStrength::FULL),
        None,
        1.0,
    );
    assert_ne!(colour.ccm(), EYE);
    colour.update(
        &ColourTuning::new(ColourData::none(), MatrixStrength::NONE),
        None,
        1.0,
    );
    assert_eq!(colour, Colour::new());
}

#[test]
fn a_matrix_in_the_data_is_never_replaced_by_the_generic_one() {
    let own = [[1.2, -0.1, -0.1], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let data = colour_data_of(&one_matrix_text(&own));
    let got = ccm_of(
        &ColourTuning::new(data.clone(), MatrixStrength::FULL),
        None,
        1.0,
    );
    assert!(close(&got, &own, 1e-12), "{got:?}");
    assert!(!close(&got, &GENERIC_MATRIX, 1e-3));
    // The generic matrix is not in the data the white balance reads.
    assert_eq!(data.ccm().len(), 1);
    assert_eq!(ColourData::none().ccm().len(), 0);
}

#[test]
fn the_free_factors_multiply_as_hue_then_mixes_then_the_sensor_matrix() {
    let hue = hue_matrix(30.0).unwrap();
    let mix = mix_matrix(0.3, 0.0, 0.0, 0.0, 0.0, -0.2).unwrap();
    let sensor = GENERIC_MATRIX;
    let got = free_matrix(Some(hue), Some(mix), &sensor);
    // hue x mixes x sensor: the sensor's matrix acts first, the hue last.
    let want = mul3(&hue, &mul3(&mix, &sensor));
    assert!(close(&got, &want, 1e-15));
    // The other orders give another matrix, so the order is a choice.
    let other_orders = [
        mul3(&sensor, &mul3(&mix, &hue)),
        mul3(&mix, &mul3(&hue, &sensor)),
        mul3(&hue, &mul3(&sensor, &mix)),
    ];
    for other in other_orders {
        assert!(!close(&got, &other, 1e-3), "{got:?} vs {other:?}");
    }
    // A colour through the product is the colour through each in turn.
    let rgb = [0.6, 0.3, 0.1];
    let apply = |m: &[[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|j| m[i][j] * v[j]).sum())
    };
    let step = apply(&hue, apply(&mix, apply(&sensor, rgb)));
    let once = apply(&got, rgb);
    for (a, b) in step.iter().zip(once) {
        assert!((a - b).abs() < 1e-12, "{step:?} vs {once:?}");
    }
    // Every product keeps the rows at 1.
    for row in got {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-3, "{row:?}");
    }
}

#[test]
fn a_missing_factor_is_skipped_and_leaves_the_rest_bit_for_bit() {
    let hue = hue_matrix(30.0).unwrap();
    let mix = mix_matrix(0.3, 0.0, 0.0, 0.0, 0.0, -0.2).unwrap();
    let sensor = GENERIC_MATRIX;
    assert_eq!(free_matrix(None, None, &sensor), sensor);
    assert_eq!(free_matrix(Some(hue), None, &sensor), mul3(&hue, &sensor));
    assert_eq!(free_matrix(None, Some(mix), &sensor), mul3(&mix, &sensor));
    assert_eq!(free_matrix(None, None, &EYE), EYE);
    // Six mixes at 0 are no matrix; one off 0 is one, with unit rows.
    assert_eq!(mix_matrix(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), None);
    let one = mix_matrix(0.0, 0.0, 0.0, 0.0, 0.0, 0.1).unwrap();
    assert_eq!(one, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.1, 0.9]]);
}
