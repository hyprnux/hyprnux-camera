//! Colour error: linear sRGB to CIELAB, CIEDE2000 and chroma difference.
//!
//! Linear sRGB (D65) goes to XYZ by the sRGB matrix (IEC 61966-2-1) and to
//! CIELAB with the D65 white (0.95047, 1, 1.08883) and the CIE 1976
//! formulas. CIEDE2000 follows the steps of Sharma, Wu and Dalal, "The
//! CIEDE2000 color-difference formula: implementation notes, supplementary
//! test data, and mathematical observations" (Color Research and Application
//! 30, 2005), with kL = kC = kH = 1, including the notes' handling of hue
//! when a chroma is 0. ΔC here is the chromatic distance √(Δa*² + Δb*²): for
//! an expected neutral it is the output's chroma.

use serde::Serialize;

/// CIELAB.
pub type Lab = [f64; 3];

/// The D65 white in XYZ.
pub const D65: [f64; 3] = [0.95047, 1.0, 1.08883];

/// Linear sRGB to XYZ (D65).
pub fn linear_srgb_to_xyz(rgb: [f64; 3]) -> [f64; 3] {
    const M: [[f64; 3]; 3] = [
        [0.412_456_4, 0.357_576_1, 0.180_437_5],
        [0.212_672_9, 0.715_152_2, 0.072_175_0],
        [0.019_333_9, 0.119_192_0, 0.950_304_1],
    ];
    M.map(|row| row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2])
}

/// XYZ to CIELAB against `white`.
pub fn xyz_to_lab(xyz: [f64; 3], white: [f64; 3]) -> Lab {
    let f = |t: f64| {
        let delta: f64 = 6.0 / 29.0;
        if t > delta.powi(3) {
            t.cbrt()
        } else {
            t / (3.0 * delta * delta) + 4.0 / 29.0
        }
    };
    let (fx, fy, fz) = (
        f(xyz[0] / white[0]),
        f(xyz[1] / white[1]),
        f(xyz[2] / white[2]),
    );
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Linear sRGB to CIELAB (D65).
pub fn linear_srgb_to_lab(rgb: [f64; 3]) -> Lab {
    xyz_to_lab(linear_srgb_to_xyz(rgb), D65)
}

/// CIEDE2000 between two CIELAB colours.
pub fn ciede2000(lab1: Lab, lab2: Lab) -> f64 {
    let [l1, a1, b1] = lab1;
    let [l2, a2, b2] = lab2;
    let c1 = a1.hypot(b1);
    let c2 = a2.hypot(b2);
    let c_bar = (c1 + c2) / 2.0;
    let pow25_7 = 25f64.powi(7);
    let g = 0.5 * (1.0 - (c_bar.powi(7) / (c_bar.powi(7) + pow25_7)).sqrt());
    let (a1p, a2p) = ((1.0 + g) * a1, (1.0 + g) * a2);
    let (c1p, c2p) = (a1p.hypot(b1), a2p.hypot(b2));
    let hue = |b: f64, ap: f64| {
        if b == 0.0 && ap == 0.0 {
            0.0
        } else {
            b.atan2(ap).to_degrees().rem_euclid(360.0)
        }
    };
    let (h1p, h2p) = (hue(b1, a1p), hue(b2, a2p));

    let dl = l2 - l1;
    let dc = c2p - c1p;
    let dh = if c1p * c2p == 0.0 {
        0.0
    } else {
        let d = h2p - h1p;
        if d.abs() <= 180.0 {
            d
        } else if d > 180.0 {
            d - 360.0
        } else {
            d + 360.0
        }
    };
    let dh_big = 2.0 * (c1p * c2p).sqrt() * (dh.to_radians() / 2.0).sin();

    let l_bar = (l1 + l2) / 2.0;
    let cp_bar = (c1p + c2p) / 2.0;
    let hp_bar = if c1p * c2p == 0.0 {
        h1p + h2p
    } else if (h1p - h2p).abs() <= 180.0 {
        (h1p + h2p) / 2.0
    } else if h1p + h2p < 360.0 {
        (h1p + h2p + 360.0) / 2.0
    } else {
        (h1p + h2p - 360.0) / 2.0
    };
    let t = 1.0 - 0.17 * (hp_bar - 30.0).to_radians().cos()
        + 0.24 * (2.0 * hp_bar).to_radians().cos()
        + 0.32 * (3.0 * hp_bar + 6.0).to_radians().cos()
        - 0.20 * (4.0 * hp_bar - 63.0).to_radians().cos();
    let d_theta = 30.0 * (-((hp_bar - 275.0) / 25.0).powi(2)).exp();
    let r_c = 2.0 * (cp_bar.powi(7) / (cp_bar.powi(7) + pow25_7)).sqrt();
    let l50 = (l_bar - 50.0).powi(2);
    let s_l = 1.0 + 0.015 * l50 / (20.0 + l50).sqrt();
    let s_c = 1.0 + 0.045 * cp_bar;
    let s_h = 1.0 + 0.015 * cp_bar * t;
    let r_t = -(2.0 * d_theta).to_radians().sin() * r_c;
    let (tl, tc, th) = (dl / s_l, dc / s_c, dh_big / s_h);
    (tl * tl + tc * tc + th * th + r_t * tc * th).sqrt()
}

/// The chromatic distance √(Δa*² + Δb*²).
pub fn delta_c(lab1: Lab, lab2: Lab) -> f64 {
    (lab1[1] - lab2[1]).hypot(lab1[2] - lab2[2])
}

/// One patch's colour error.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PatchError {
    pub expected: Lab,
    pub measured: Lab,
    pub delta_e2000: f64,
    pub delta_c: f64,
}

/// The error of a measured linear sRGB against the expected one.
pub fn patch_error(measured: [f64; 3], expected: [f64; 3]) -> PatchError {
    let (m, e) = (linear_srgb_to_lab(measured), linear_srgb_to_lab(expected));
    PatchError {
        expected: e,
        measured: m,
        delta_e2000: ciede2000(e, m),
        delta_c: delta_c(e, m),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pairs and ΔE00 from the test data of Sharma, Wu and Dalal (2005).
    const SHARMA_2005: [(Lab, Lab, f64); 28] = [
        ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485], 2.0425),
        ([50.0, 3.1571, -77.2803], [50.0, 0.0, -82.7485], 2.8615),
        ([50.0, 2.8361, -74.0200], [50.0, 0.0, -82.7485], 3.4412),
        ([50.0, -1.3802, -84.2814], [50.0, 0.0, -82.7485], 1.0000),
        ([50.0, -1.1848, -84.8006], [50.0, 0.0, -82.7485], 1.0000),
        ([50.0, -0.9009, -85.5211], [50.0, 0.0, -82.7485], 1.0000),
        ([50.0, 0.0, 0.0], [50.0, -1.0, 2.0], 2.3669),
        ([50.0, -1.0, 2.0], [50.0, 0.0, 0.0], 2.3669),
        ([50.0, 2.4900, -0.0010], [50.0, -2.4900, 0.0009], 7.1792),
        ([50.0, 2.4900, -0.0010], [50.0, -2.4900, 0.0010], 7.1792),
        ([50.0, 2.4900, -0.0010], [50.0, -2.4900, 0.0011], 7.2195),
        ([50.0, 2.4900, -0.0010], [50.0, -2.4900, 0.0012], 7.2195),
        ([50.0, -0.0010, 2.4900], [50.0, 0.0009, -2.4900], 4.8045),
        ([50.0, 2.5, 0.0], [73.0, 25.0, -18.0], 27.1492),
        ([50.0, 2.5, 0.0], [61.0, -5.0, 29.0], 22.8977),
        ([50.0, 2.5, 0.0], [56.0, -27.0, -3.0], 31.9030),
        ([50.0, 2.5, 0.0], [58.0, 24.0, 15.0], 19.4535),
        ([50.0, 2.5, 0.0], [50.0, 3.1736, 0.5854], 1.0000),
        ([50.0, 2.5, 0.0], [50.0, 3.2972, 0.0], 1.0000),
        ([50.0, 2.5, 0.0], [50.0, 1.8634, 0.5757], 1.0000),
        ([50.0, 2.5, 0.0], [50.0, 3.2592, 0.3350], 1.0000),
        (
            [60.2574, -34.0099, 36.2677],
            [60.4626, -34.1751, 39.4387],
            1.2644,
        ),
        (
            [63.0109, -31.0961, -5.8663],
            [62.8187, -29.7946, -4.0864],
            1.2630,
        ),
        (
            [61.2901, 3.7196, -5.3901],
            [61.4292, 2.2480, -4.9620],
            1.8731,
        ),
        (
            [35.0831, -44.1164, 3.7933],
            [35.0232, -40.0716, 1.5901],
            1.8645,
        ),
        (
            [22.7233, 20.0904, -46.6940],
            [23.0331, 14.9730, -42.5619],
            2.0373,
        ),
        (
            [90.8027, -2.0831, 1.4410],
            [91.1528, -1.6435, 0.0447],
            1.4441,
        ),
        (
            [2.0776, 0.0795, -1.1350],
            [0.9033, -0.0636, -0.5514],
            0.9082,
        ),
    ];

    #[test]
    fn ciede2000_matches_the_2005_test_data() {
        for (i, (a, b, want)) in SHARMA_2005.iter().enumerate() {
            let got = ciede2000(*a, *b);
            assert!((got - want).abs() < 1e-4, "pair {i}: {got} vs {want}");
        }
    }

    #[test]
    fn ciede2000_is_symmetric_and_zero_on_equal_colours() {
        for (a, b, _) in SHARMA_2005 {
            assert!((ciede2000(a, b) - ciede2000(b, a)).abs() < 1e-12);
            assert_eq!(ciede2000(a, a), 0.0);
        }
    }

    #[test]
    fn lab_of_white_and_grey() {
        let white = linear_srgb_to_lab([1.0, 1.0, 1.0]);
        assert!((white[0] - 100.0).abs() < 1e-3 && white[1].abs() < 0.01 && white[2].abs() < 0.01);
        let grey = linear_srgb_to_lab([0.18; 3]);
        assert!((grey[0] - 49.496).abs() < 0.01, "{grey:?}");
        let err = patch_error([0.2, 0.2, 0.2], [0.2, 0.2, 0.2]);
        assert_eq!(err.delta_e2000, 0.0);
        assert!(patch_error([0.3, 0.2, 0.2], [0.2, 0.2, 0.2]).delta_c > 3.0);
    }
}
