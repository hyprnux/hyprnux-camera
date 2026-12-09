//! The read area and the statistics window model, in exact rationals.
//!
//! An output of W×H pixels reads a rectangle of the sensor starting at
//! `origin` (an integer pixel, or a rational point where a resampling mode
//! samples from the exact centre), with step s sensor pixels per output
//! pixel: output pixel i
//! covers sensor [origin + i·s, origin + (i + 1)·s). So a sensor point X maps
//! to output coordinate (X − origin) / s (pixel i spanning [i, i + 1)).
//!
//! The statistics window is the read area rounded inward to whole quads:
//! [ceil₂(X0), floor₂(X0 + W·s)) and the same for y, where ceil₂ and floor₂
//! round to even sensor coordinates. It holds (w/2)·(h/2) quads, w/2 row
//! pairs for the row profile, and, counted as the measurement counted, ⌊w/4⌋·⌊h/4⌋
//! 4x4 blocks. Zone i of z across n quads spans quads [⌊i·n/z⌋, ⌊(i+1)·n/z⌋).
//! All of it is integer and rational arithmetic, so a CPU and a GPU model
//! cannot disagree on a corner.

use serde::Serialize;

use crate::error::{invalid, SynthError};

/// A reduced fraction with a positive denominator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Rational {
    pub num: i64,
    pub den: i64,
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

impl std::ops::Add for Rational {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        let g = gcd(
            self.num * other.den + other.num * self.den,
            self.den * other.den,
        );
        Self {
            num: (self.num * other.den + other.num * self.den) / g,
            den: self.den * other.den / g,
        }
    }
}

impl Rational {
    /// num / den, refused for den = 0.
    pub fn new(num: i64, den: i64) -> Result<Self, SynthError> {
        if den == 0 {
            return Err(invalid("rational", format!("{num}/0")));
        }
        let g = gcd(num, den) * den.signum();
        Ok(Self {
            num: num / g,
            den: den / g,
        })
    }

    pub fn int(v: i64) -> Self {
        Self { num: v, den: 1 }
    }

    pub fn mul_int(self, v: i64) -> Self {
        let g = gcd(self.num * v, self.den);
        Self {
            num: self.num * v / g,
            den: self.den / g,
        }
    }

    pub fn floor(self) -> i64 {
        self.num.div_euclid(self.den)
    }

    pub fn ceil(self) -> i64 {
        -(-self.num).div_euclid(self.den)
    }

    pub fn to_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }
}

/// Where an output reads the sensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ReadArea {
    pub output: (u32, u32),
    pub origin: (Rational, Rational),
    /// Sensor pixels per output pixel.
    pub step: Rational,
}

impl ReadArea {
    /// A read area at an integer origin.
    pub fn new(output: (u32, u32), origin: (i64, i64), step: Rational) -> Result<Self, SynthError> {
        Self::at(
            output,
            (Rational::int(origin.0), Rational::int(origin.1)),
            step,
        )
    }

    /// A read area at a rational origin.
    pub fn at(
        output: (u32, u32),
        origin: (Rational, Rational),
        step: Rational,
    ) -> Result<Self, SynthError> {
        if output.0 == 0 || output.1 == 0 || step.num <= 0 {
            return Err(invalid("read area", format!("{output:?} at step {step:?}")));
        }
        Ok(Self {
            output,
            origin,
            step,
        })
    }

    /// The read area's size in sensor pixels.
    pub fn size(&self) -> (Rational, Rational) {
        (
            self.step.mul_int(i64::from(self.output.0)),
            self.step.mul_int(i64::from(self.output.1)),
        )
    }

    /// A sensor point (continuous) in output coordinates.
    pub fn to_output(&self, sensor: (f64, f64)) -> (f64, f64) {
        let s = self.step.to_f64();
        (
            (sensor.0 - self.origin.0.to_f64()) / s,
            (sensor.1 - self.origin.1.to_f64()) / s,
        )
    }

    /// The read areas the design lists for the OV08X40's active area
    /// (2,0)/3852x2176 (its geometry table and the narrowed 16:9 and 4:3
    /// sizes).
    pub fn design_table() -> Vec<ReadArea> {
        let r = |num, den| Rational { num, den };
        [
            ((3840, 2160), (2, 4), r(321, 320)),
            ((3852, 2176), (2, 0), r(1, 1)),
            ((2560, 1440), (8, 8), r(3, 2)),
            ((1920, 1080), (8, 8), r(2, 1)),
            ((1440, 1080), (488, 8), r(2, 1)),
            ((1280, 960), (648, 128), r(2, 1)),
            ((1280, 720), (8, 8), r(3, 1)),
            ((1024, 768), (476, 0), r(17, 6)),
            ((640, 480), (476, 0), r(68, 15)),
        ]
        .into_iter()
        .map(|(output, origin, step)| ReadArea {
            output,
            origin: (Rational::int(origin.0), Rational::int(origin.1)),
            step,
        })
        .collect()
    }
}

/// One zone's quads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ZoneSpan {
    pub quads_x: i64,
    pub quads_y: i64,
}

/// The statistics window of a read area.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct StatsWindow {
    pub area: ReadArea,
    /// [x0, x1) × [y0, y1), even sensor coordinates.
    pub x0: i64,
    pub y0: i64,
    pub x1: i64,
    pub y1: i64,
    pub quads: i64,
    pub row_pairs: i64,
    /// One sample per 4x4 block, as the measurement counted.
    pub blocks_4x4: i64,
    pub zones: (u32, u32),
    /// The smallest and largest zone, in quads.
    pub zone_min: i64,
    pub zone_max: i64,
    /// Every zone's quads add up to `quads`.
    pub zones_cover: bool,
}

/// The window of `area` with `zones` zones; refused when it holds no quad.
pub fn statistics_window(area: ReadArea, zones: (u32, u32)) -> Result<StatsWindow, SynthError> {
    let (w, h) = area.size();
    let ceil2 = |v: Rational| {
        2 * Rational {
            num: v.num,
            den: v.den * 2,
        }
        .ceil()
    };
    let floor2 = |v: Rational| {
        2 * Rational {
            num: v.num,
            den: v.den * 2,
        }
        .floor()
    };
    let x0 = ceil2(area.origin.0);
    let y0 = ceil2(area.origin.1);
    let x1 = floor2(area.origin.0 + w);
    let y1 = floor2(area.origin.1 + h);
    if x1 <= x0 || y1 <= y0 || zones.0 == 0 || zones.1 == 0 {
        return Err(invalid(
            "statistics window",
            format!("{area:?} holds no quad"),
        ));
    }
    let (qx, qy) = ((x1 - x0) / 2, (y1 - y0) / 2);
    let span = |n: i64, z: i64, i: i64| (i + 1) * n / z - i * n / z;
    let (zx, zy) = (i64::from(zones.0), i64::from(zones.1));
    let mut sizes = Vec::new();
    for j in 0..zy {
        for i in 0..zx {
            sizes.push(span(qx, zx, i) * span(qy, zy, j));
        }
    }
    Ok(StatsWindow {
        area,
        x0,
        y0,
        x1,
        y1,
        quads: qx * qy,
        row_pairs: qy,
        blocks_4x4: ((x1 - x0) / 4) * ((y1 - y0) / 4),
        zones,
        zone_min: sizes.iter().copied().min().unwrap_or(0),
        zone_max: sizes.iter().copied().max().unwrap_or(0),
        zones_cover: sizes.iter().sum::<i64>() == qx * qy,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rationals_round_exactly() {
        let r = Rational::new(6773, 3).unwrap();
        assert_eq!((r.floor(), r.ceil()), (2257, 2258));
        assert_eq!(Rational::new(-7, 2).unwrap().floor(), -4);
        assert_eq!(Rational::new(4, -2).unwrap(), Rational::int(-2));
        assert!(Rational::new(1, 0).is_err());
    }

    #[test]
    fn the_480p_window_matches_the_measured_block_count() {
        // 2901.33 x 2176 at (476, 0): window [476, 3376) x [0, 2176),
        // 725 x 544 = 394 400 4x4 blocks, the measured count.
        let area = ReadArea::design_table()[8];
        assert_eq!(area.output, (640, 480));
        let window = statistics_window(area, (16, 12)).unwrap();
        assert_eq!(
            (window.x0, window.x1, window.y0, window.y1),
            (476, 3376, 0, 2176)
        );
        assert_eq!(window.blocks_4x4, 394_400);
        assert!(window.zones_cover);
        assert_eq!(window.row_pairs, 1088);
    }

    #[test]
    fn the_1080p_window_is_the_read_area() {
        let area = ReadArea::design_table()[3];
        let window = statistics_window(area, (16, 12)).unwrap();
        assert_eq!(
            (window.x0, window.x1, window.y0, window.y1),
            (8, 3848, 8, 2168)
        );
        assert_eq!(window.quads, 1920 * 1080);
        assert_eq!(window.blocks_4x4, 960 * 540);
        // 3840x2160 at (2, 4): 2166.75 rows round inward to [4, 2170).
        let uhd = statistics_window(ReadArea::design_table()[0], (16, 12)).unwrap();
        assert_eq!((uhd.x0, uhd.x1, uhd.y0, uhd.y1), (2, 3854, 4, 2170));
        assert_eq!(area.to_output((1928.0, 1088.0)), (960.0, 540.0));
        // The same size sampled from the exact centre, y = 37/8: rows
        // [4.625, 2171.375) round inward to [6, 2170).
        let centred = ReadArea::at(
            (3840, 2160),
            (Rational::int(2), Rational::new(37, 8).unwrap()),
            Rational::new(321, 320).unwrap(),
        )
        .unwrap();
        let exact = statistics_window(centred, (16, 12)).unwrap();
        assert_eq!((exact.y0, exact.y1, exact.row_pairs), (6, 2170, 1082));
    }
}
