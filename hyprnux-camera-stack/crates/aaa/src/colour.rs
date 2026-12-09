//! Colour matrix and lens shading for a white point (design §4, "Shading
//! and CCM: L1, calibrated"; parity plan §G.3): the sensor's colour data
//! ([`ColourData`], the calibration and `<sensor>.toml` levels merged)
//! interpolated in mired between the bracketing illuminants (the nearest
//! one beyond them), the matrix taken at the strength `matrix` asks, then
//! weakened above the gain knee.
//!
//! - The white point is the white balance's estimate, else the data's
//!   fallback temperature (`ccm-fallback-kelvin`): the matrix and the
//!   shading need no locus.
//! - Matrix strength s ([`MatrixStrength`]): M_s = I + s·(M − I). s = 0
//!   gives the identity by a branch, no arithmetic: the default picture.
//!   s = 1 is M as given; on the shipped OV08X40 matrices (V3, half the
//!   published ones) s = 2 is the published V1.
//! - Gain strength k = 1 − min(0.4, max(0, 0.2·log2(g / 4))), g the frame's
//!   total gain × unity: 1 up to the knee, continuous there, 0.6 at most
//!   down.
//! - The CCM blends toward the identity by 1 − k: a fitted matrix boosts
//!   saturation with negative off-diagonals, so the blend desaturates and
//!   amplifies less noise; rows keep summing to 1.
//! - Each shading gain becomes 1 + k·(gain − 1).
//! - At s = 0 the identity, without shading grids flat shading: the level
//!   of today's libcamera path.
//! - A sensor whose data holds no matrix, at s ≠ 0, takes the generic
//!   matrix ([`GENERIC_MATRIX`]) in place of M: M_s = I + s·(MG − I), with
//!   the same gain fade. MG is a constant of the code, not in the data.
//! - Free colour: the six mixes ([`mix_matrix`]) multiply after the
//!   matrix and the `hue` turn after them ([`free_matrix`]).
//!
//! Saturation and the look fold in after, in the daemon (`look.rs`).
//!
//! The tables are recomputed when the white point or the gain changes, in
//! fixed arrays: a frame allocates nothing.

use hyprnux_camera_stack_sensor::calib::{AtMired, Calibration, Ccm, LSC_NODES};
use hyprnux_camera_stack_sensor::tuning::ColourData;
use hyprnux_camera_stack_sensor::units::RangeError;

use crate::ladder::KNEE;

/// The most the strength drops above the knee.
pub const MAX_WEAKENING: f64 = 0.4;

/// The strength of the CCM and shading at total gain `gain` (× unity).
pub fn strength(gain: f64) -> f64 {
    1.0 - (0.2 * (gain / KNEE).log2()).clamp(0.0, MAX_WEAKENING)
}

/// How far the colour matrices take the picture from the identity:
/// `matrix` in `config.toml`, 0..=[`MatrixStrength::MAX`].
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct MatrixStrength(f64);

impl MatrixStrength {
    /// No matrix: the default.
    pub const NONE: MatrixStrength = MatrixStrength(0.0);
    /// The matrices as given.
    pub const FULL: MatrixStrength = MatrixStrength(1.0);
    pub const MAX: f64 = 4.0;

    pub fn new(s: f64) -> Result<MatrixStrength, RangeError> {
        // NaN fails both comparisons.
        if (0.0..=Self::MAX).contains(&s) {
            Ok(MatrixStrength(s))
        } else {
            Err(RangeError {
                what: "matrix strength",
                value: s,
                min: 0.0,
                max: Self::MAX,
            })
        }
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// What the colour path runs with: the sensor's colour data and the
/// strength of its matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct ColourTuning {
    pub data: ColourData,
    pub strength: MatrixStrength,
}

impl Default for ColourTuning {
    fn default() -> ColourTuning {
        ColourTuning::neutral()
    }
}

impl ColourTuning {
    /// No data, no strength: identity and flat shading, uncalibrated.
    pub const fn neutral() -> ColourTuning {
        ColourTuning {
            data: ColourData::none(),
            strength: MatrixStrength::NONE,
        }
    }

    pub const fn new(data: ColourData, strength: MatrixStrength) -> ColourTuning {
        ColourTuning { data, strength }
    }
}

/// A module's calibration alone, its matrices at full strength (what the
/// loops did before the layered files), or none: neutral.
impl From<Option<Calibration>> for ColourTuning {
    fn from(calibration: Option<Calibration>) -> ColourTuning {
        match calibration {
            Some(c) => ColourTuning::new(ColourData::from_calibration(&c), MatrixStrength::FULL),
            None => ColourTuning::neutral(),
        }
    }
}

/// BT.709 luma: the weights of R, G and B in a colour's luminance (the
/// tone's saturation keeps it too).
pub const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// The generic colour matrix, for a sensor whose colour data holds no matrix
/// of its own: white-balanced camera RGB to linear BT.709, row-major, as
/// the data's matrices are. It is the average, coefficient by coefficient,
/// of the ten `ccm-*` matrices of the shipped `data/sensors/ov08x40.toml`
/// as that file writes them. Those matrices are Armin Felder's
/// (libcamera patchwork 28297, CC0-1.0, measured on another OV08X40
/// module; the file's own are half of them over the identity, as its head
/// says). It is a constant of the code, never part of [`ColourData`]: the
/// white balance's approximate locus reads the data's matrices and must
/// not see it. A test reads the shipped file again and checks the average.
/// With `matrix = 0` it is not used at all.
pub const GENERIC_MATRIX: [[f64; 3]; 3] = [
    [1.43325, -0.35378, -0.07948],
    [-0.14441, 1.38619, -0.24179],
    [-0.04144, -0.43142, 1.47283],
];

/// `a · b`.
pub fn mul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// `m⁻¹`, `None` when `m` is singular.
pub fn invert3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det.abs() < 1e-12 || !det.is_finite() {
        return None;
    }
    Some([
        [
            (e * i - f * h) / det,
            (c * h - b * i) / det,
            (b * f - c * e) / det,
        ],
        [
            (f * g - d * i) / det,
            (a * i - c * g) / det,
            (c * d - a * f) / det,
        ],
        [
            (d * h - e * g) / det,
            (b * g - a * h) / det,
            (a * e - b * d) / det,
        ],
    ])
}

/// The turn of every colour by `degrees` about the grey axis (`hue`): in
/// BT.709 Y Cb Cr, Y kept and (Cb, Cr) turned, positive from red toward
/// yellow as on the colour wheel. Each row sums to 1 exactly (its diagonal
/// is 1 minus the others), so a grey comes out as it went in; `None` at 0,
/// where the matrix in force is kept as it is.
pub fn hue_matrix(degrees: f64) -> Option<[[f64; 3]; 3]> {
    if degrees == 0.0 {
        return None;
    }
    let [lr, lg, lb] = LUMA;
    // Rows: Y, Cb = (B − Y) / (2 (1 − Lb)), Cr = (R − Y) / (2 (1 − Lr)).
    let (kb, kr) = (2.0 * (1.0 - lb), 2.0 * (1.0 - lr));
    let to = [
        [lr, lg, lb],
        [-lr / kb, -lg / kb, (1.0 - lb) / kb],
        [(1.0 - lr) / kr, -lg / kr, -lb / kr],
    ];
    let from = invert3(&to)?;
    let (s, c) = degrees.to_radians().sin_cos();
    let turn = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]];
    let mut h = mul3(&from, &mul3(&turn, &to));
    for (i, row) in h.iter_mut().enumerate() {
        let others: f64 = (0..3).filter(|&j| j != i).map(|j| row[j]).sum();
        row[i] = 1.0 - others;
    }
    Some(h)
}

/// The six colour mixes of `config.toml` as a matrix, built as
/// [`hue_matrix`] is: `mix-xy` is the share of the colour y added to the
/// output x (row x, column y), and each diagonal is 1 minus the rest of its
/// row, so each row sums to 1 exactly and a grey comes out as it went in.
/// The arguments are `mix-rg`, `mix-rb`, `mix-gr`, `mix-gb`, `mix-br` and
/// `mix-bg`; `None` when the six are 0, where the matrix in force is kept
/// as it is.
pub fn mix_matrix(rg: f64, rb: f64, gr: f64, gb: f64, br: f64, bg: f64) -> Option<[[f64; 3]; 3]> {
    if rg == 0.0 && rb == 0.0 && gr == 0.0 && gb == 0.0 && br == 0.0 && bg == 0.0 {
        return None;
    }
    Some([
        [1.0 - (rg + rb), rg, rb],
        [gr, 1.0 - (gr + gb), gb],
        [br, bg, 1.0 - (br + bg)],
    ])
}

/// The matrix of the frames to come: the `hue` turn, then the mixes, then
/// the sensor's matrix `sensor`, each applied to the colour the one on its
/// right gave: `hue × mixes × sensor`. The product does not commute, so
/// this order is fixed. A missing factor (`None`) is skipped by a branch,
/// not multiplied by an identity: with both `None` the result is `sensor`
/// bit for bit.
pub fn free_matrix(
    hue: Option<[[f64; 3]; 3]>,
    mix: Option<[[f64; 3]; 3]>,
    sensor: &[[f64; 3]; 3],
) -> [[f64; 3]; 3] {
    match (hue, mix) {
        (None, None) => *sensor,
        (Some(h), None) => mul3(&h, sensor),
        (None, Some(x)) => mul3(&x, sensor),
        (Some(h), Some(x)) => mul3(&h, &mul3(&x, sensor)),
    }
}

/// The entries around `mired`: (lower, upper, weight of the upper).
pub(crate) fn bracket<T: AtMired>(entries: &[T], mired: f64) -> (&T, &T, f64) {
    let last = entries.len() - 1;
    let i = entries
        .iter()
        .position(|e| e.mired().get() >= mired)
        .unwrap_or(last + 1);
    if i == 0 {
        return (&entries[0], &entries[0], 0.0);
    }
    if i > last {
        return (&entries[last], &entries[last], 0.0);
    }
    let (a, b) = (&entries[i - 1], &entries[i]);
    let (ma, mb) = (a.mired().get(), b.mired().get());
    (a, b, (mired - ma) / (mb - ma))
}

/// The colour matrix and shading grids of the frames to come.
#[derive(Debug, Clone, PartialEq)]
pub struct Colour {
    ccm: [[f64; 3]; 3],
    /// R, Gr, Gb, B grids, row-major over 33 × 19 nodes.
    lsc: [[f32; LSC_NODES]; 4],
    key: Option<(f64, f64)>,
}

impl Default for Colour {
    fn default() -> Colour {
        Colour::new()
    }
}

impl Colour {
    /// Neutral: identity matrix, flat shading.
    pub fn new() -> Colour {
        Colour {
            ccm: Ccm::IDENTITY.rows(),
            lsc: [[1.0; LSC_NODES]; 4],
            key: None,
        }
    }

    pub const fn ccm(&self) -> [[f64; 3]; 3] {
        self.ccm
    }

    pub const fn lsc(&self) -> &[[f32; LSC_NODES]; 4] {
        &self.lsc
    }

    /// Forgets the last white point and gain, so the next update
    /// recomputes (new colour data or strength).
    pub fn invalidate(&mut self) {
        self.key = None;
    }

    /// The tables of `tuning` for white point `mired` (`None`: no
    /// estimate, the fallback temperature) at total gain `gain` (× unity).
    pub fn update(&mut self, tuning: &ColourTuning, mired: Option<f64>, gain: f64) {
        let data = &tuning.data;
        let s = tuning.strength.get();
        let matrices = s != 0.0 && !data.ccm().is_empty();
        // No matrix in the data, but a strength: the generic matrix.
        let generic = s != 0.0 && data.ccm().is_empty();
        let shading = !data.lsc().is_empty();
        if !matrices && !generic && !shading {
            if self.key.is_some() || self.ccm != Ccm::IDENTITY.rows() {
                *self = Colour::new();
            }
            return;
        }
        let m = mired.unwrap_or_else(|| data.fallback_mired());
        if self.key == Some((m, gain)) {
            return;
        }
        self.key = Some((m, gain));
        let k = strength(gain);
        if matrices || generic {
            // The generic matrix stands for both ends of the bracket, at
            // weight 0: the same dosing and gain fade as a fitted one.
            let (ma, mb, t) = if matrices {
                let (a, b, t) = bracket(data.ccm(), m);
                (a.m.rows(), b.m.rows(), t)
            } else {
                (GENERIC_MATRIX, GENERIC_MATRIX, 0.0)
            };
            for (i, row) in self.ccm.iter_mut().enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    let fitted = ma[i][j] + t * (mb[i][j] - ma[i][j]);
                    let identity = if i == j { 1.0 } else { 0.0 };
                    // s = 1 keeps the matrix's own numbers.
                    let at = if s == 1.0 {
                        fitted
                    } else {
                        identity + s * (fitted - identity)
                    };
                    *v = k * at + (1.0 - k) * identity;
                }
            }
        } else {
            self.ccm = Ccm::IDENTITY.rows();
        }
        if shading {
            let (a, b, t) = bracket(data.lsc(), m);
            for (out, (pa, pb)) in self
                .lsc
                .iter_mut()
                .zip(a.planes().into_iter().zip(b.planes()))
            {
                for (o, (&ga, &gb)) in out.iter_mut().zip(pa.gains().iter().zip(pb.gains())) {
                    let g = ga + t * (gb - ga);
                    *o = (1.0 + k * (g - 1.0)) as f32;
                }
            }
        } else {
            self.lsc = [[1.0; LSC_NODES]; 4];
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use hyprnux_camera_stack_sensor::tuning::{read_layer, Levels};
    use hyprnux_camera_stack_sensor::units::Name;

    use super::*;

    const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    /// The shipped `sensors/ov08x40.toml`, merged alone.
    fn shipped() -> ColourData {
        let layer = read_layer(
            Path::new("ov08x40.toml"),
            include_bytes!("../../../data/sensors/ov08x40.toml"),
        );
        assert!(layer.notes.is_empty(), "{:?}", layer.notes);
        let levels = Levels {
            general: Some(&layer),
            ..Levels::default()
        };
        let (data, notes) = levels.colour(&Name::new("ov08x40").unwrap());
        assert!(notes.is_empty());
        data
    }

    /// The old package's V1 matrices (O:presets/ov08x40-v1.yaml), CC0-1.0.
    const V1: [(u32, [f64; 9]); 10] = [
        (
            2700,
            [
                1.7072, -0.5134, -0.1938, -0.3948, 1.6204, -0.2256, -0.2410, -1.3826, 2.6234,
            ],
        ),
        (
            2900,
            [
                1.7260, -0.5496, -0.1764, -0.3584, 1.6376, -0.2792, -0.1658, -1.2536, 2.4192,
            ],
        ),
        (
            3700,
            [
                1.7168, -0.6048, -0.1122, -0.3050, 1.7036, -0.3986, -0.0732, -1.0260, 2.0990,
            ],
        ),
        (
            4600,
            [
                1.7316, -0.6340, -0.0976, -0.2628, 1.7934, -0.5304, -0.0376, -0.8920, 1.9296,
            ],
        ),
        (
            4800,
            [
                1.9756, -0.7782, -0.1974, -0.2314, 1.8720, -0.6408, -0.0008, -0.7784, 1.7794,
            ],
        ),
        (
            5900,
            [
                1.9718, -0.7662, -0.2056, -0.3292, 1.9092, -0.5800, -0.1102, -0.6928, 1.8030,
            ],
        ),
        (
            6500,
            [
                2.0802, -0.8608, -0.2194, -0.2210, 1.8596, -0.6388, -0.0186, -0.7058, 1.7244,
            ],
        ),
        (
            6900,
            [
                1.8598, -0.7718, -0.0880, -0.2444, 1.6964, -0.4520, -0.0438, -0.6180, 1.6616,
            ],
        ),
        (
            7100,
            [
                1.9438, -0.8024, -0.1414, -0.2460, 1.7954, -0.5494, -0.0228, -0.6850, 1.7076,
            ],
        ),
        (
            7200,
            [
                1.9522, -0.7944, -0.1578, -0.2952, 1.8362, -0.5410, -0.1150, -0.5942, 1.7094,
            ],
        ),
    ];

    #[test]
    fn the_strength_is_one_to_the_knee_and_floors_at_0_6() {
        assert_eq!(strength(1.0), 1.0);
        assert_eq!(strength(4.0), 1.0);
        assert!((strength(4.0 * 1.001) - 1.0).abs() < 1e-3);
        assert!((strength(8.0) - 0.8).abs() < 1e-12);
        assert!((strength(15.5) - (1.0 - 0.2 * (15.5f64 / 4.0).log2())).abs() < 1e-12);
        assert_eq!(strength(64.0), 0.6);
    }

    #[test]
    fn a_strength_is_0_to_4() {
        assert!(MatrixStrength::new(-0.1).is_err());
        assert!(MatrixStrength::new(f64::NAN).is_err());
        assert!(MatrixStrength::new(4.1).is_err());
        assert_eq!(MatrixStrength::new(2.0).unwrap().get(), 2.0);
    }

    /// At strength 0 the shipped matrices give the identity bit for bit,
    /// whatever the white point and the gain.
    #[test]
    fn strength_0_is_the_identity_bit_for_bit() {
        let tuning = ColourTuning::new(shipped(), MatrixStrength::NONE);
        let mut colour = Colour::new();
        let bits = |m: [[f64; 3]; 3]| m.map(|row| row.map(f64::to_bits));
        for mired in [None, Some(100.0), Some(200.0), Some(371.0), Some(700.0)] {
            for gain in [1.0, 4.0, 8.0, 15.5, 64.0] {
                colour.update(&tuning, mired, gain);
                assert_eq!(bits(colour.ccm()), bits(IDENTITY));
                assert!(colour.lsc().iter().all(|p| p == &[1.0f32; LSC_NODES]));
            }
        }
    }

    /// The opposite: strength 2 on the shipped V3 gives V1, at each
    /// matrix's temperature, under the knee.
    #[test]
    fn strength_2_gives_v1() {
        let tuning = ColourTuning::new(shipped(), MatrixStrength::new(2.0).unwrap());
        let mut colour = Colour::new();
        for (kelvin, v1) in V1 {
            colour.update(&tuning, Some(1e6 / f64::from(kelvin)), 1.0);
            for (i, row) in colour.ccm().iter().enumerate() {
                for (j, v) in row.iter().enumerate() {
                    assert!(
                        (v - v1[3 * i + j]).abs() < 2e-4,
                        "{kelvin} K [{i}][{j}]: {v} vs {}",
                        v1[3 * i + j]
                    );
                }
            }
        }
        // Without an estimate: the fallback 5000 K, between 4800 and 5900
        // K in mired.
        colour.update(&tuning, None, 1.0);
        let (m48, m59, m50) = (1e6 / 4800.0, 1e6 / 5900.0, 1e6 / 5000.0);
        let t = (m50 - m48) / (m59 - m48);
        let want = V1[4].1[0] + t * (V1[5].1[0] - V1[4].1[0]);
        assert!((colour.ccm()[0][0] - want).abs() < 2e-4);
        for row in colour.ccm() {
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-3);
        }
        // Strength 1 is V3 itself, and the gain fade still applies.
        let v3 = ColourTuning::new(shipped(), MatrixStrength::FULL);
        colour.update(&v3, Some(1e6 / 6500.0), 8.0);
        let m = shipped().ccm()[3].m.rows();
        let k = strength(8.0);
        assert!((colour.ccm()[0][0] - (k * m[0][0] + 1.0 - k)).abs() < 1e-12);
    }
}
