//! Sensor descriptions: geometry, colour filter array, bit depth, black and
//! white levels, active area and the optional 4-cell grid.
//!
//! Until the `-sensor` crate and its YAML exist, a sensor is a Rust value
//! built here. [`SensorDesc::ov08x40`] is the bench sensor (SGRBG10 3856x2176,
//! active area (2,0)/3852x2176, black 64, white 1023, 4-cell grid at (0,0));
//! [`SensorDesc::rggb12`] and [`SensorDesc::mono8`] are the generic cases of
//! the design (an RGGB RAW12 sensor and a mono RAW8 one). Tests build small
//! sensors with [`SensorDesc::new`] so that they run on crops.

use serde::Serialize;

use crate::error::{invalid, SynthError};

/// One colour sample site of a CFA. Gr is the green on red rows, Gb the
/// green on blue rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Channel {
    R,
    Gr,
    Gb,
    B,
    Mono,
}

/// The two colour classes of a Bayer CFA (green, and red or blue), plus mono.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ColorClass {
    Green,
    RedBlue,
    Mono,
}

impl Channel {
    /// The four Bayer channels in index order.
    pub const BAYER: [Channel; 4] = [Channel::R, Channel::Gr, Channel::Gb, Channel::B];

    /// An index for per-channel tables: R 0, Gr 1, Gb 2, B 3, Mono 4.
    pub fn index(self) -> usize {
        match self {
            Channel::R => 0,
            Channel::Gr => 1,
            Channel::Gb => 2,
            Channel::B => 3,
            Channel::Mono => 4,
        }
    }

    pub fn class(self) -> ColorClass {
        match self {
            Channel::Gr | Channel::Gb => ColorClass::Green,
            Channel::R | Channel::B => ColorClass::RedBlue,
            Channel::Mono => ColorClass::Mono,
        }
    }

    /// The RGB component a channel samples (R 0, G 1, B 2); none for mono.
    pub fn rgb(self) -> Option<usize> {
        match self {
            Channel::R => Some(0),
            Channel::Gr | Channel::Gb => Some(1),
            Channel::B => Some(2),
            Channel::Mono => None,
        }
    }
}

/// The colour filter array: a Bayer order (named by its first two rows, as
/// in V4L2's SRGGB, SGRBG, SGBRG, SBGGR) or none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Cfa {
    Rggb,
    Grbg,
    Gbrg,
    Bggr,
    Mono,
}

impl Cfa {
    /// The channel sampled at (x, y).
    pub fn channel_at(self, x: u32, y: u32) -> Channel {
        let cell = [(x & 1) as usize, (y & 1) as usize];
        let order = match self {
            Cfa::Rggb => [[Channel::R, Channel::Gr], [Channel::Gb, Channel::B]],
            Cfa::Grbg => [[Channel::Gr, Channel::R], [Channel::B, Channel::Gb]],
            Cfa::Gbrg => [[Channel::Gb, Channel::B], [Channel::R, Channel::Gr]],
            Cfa::Bggr => [[Channel::B, Channel::Gb], [Channel::Gr, Channel::R]],
            Cfa::Mono => return Channel::Mono,
        };
        order[cell[1]][cell[0]]
    }

    /// The channels this CFA samples.
    pub fn channels(self) -> &'static [Channel] {
        match self {
            Cfa::Mono => &[Channel::Mono],
            _ => &Channel::BAYER,
        }
    }

    /// Where `channel` sits in the 2x2 Bayer cell, as (x, y) in {0, 1}; for
    /// mono, (0, 0) and a period of 1.
    pub fn position(self, channel: Channel) -> Option<(u32, u32)> {
        if self == Cfa::Mono {
            return (channel == Channel::Mono).then_some((0, 0));
        }
        [(0, 0), (1, 0), (0, 1), (1, 1)]
            .into_iter()
            .find(|&(x, y)| self.channel_at(x, y) == channel)
    }

    /// The period of the pattern: 2 for Bayer, 1 for mono.
    pub fn period(self) -> u32 {
        if self == Cfa::Mono {
            1
        } else {
            2
        }
    }
}

/// A rectangle of sensor pixels: columns x..x+w, rows y..y+h.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl Rect {
    pub fn new(x: u32, y: u32, w: u32, h: u32) -> Self {
        Self { x, y, w, h }
    }

    pub fn contains(&self, x: u32, y: u32) -> bool {
        x >= self.x && y >= self.y && x - self.x < self.w && y - self.y < self.h
    }

    /// The centre in continuous coordinates (pixel i spans [i, i + 1)).
    pub fn center(&self) -> (f64, f64) {
        (
            f64::from(self.x) + f64::from(self.w) / 2.0,
            f64::from(self.y) + f64::from(self.h) / 2.0,
        )
    }
}

/// A validated sensor mode.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SensorDesc {
    name: String,
    width: u32,
    height: u32,
    cfa: Cfa,
    bits: u8,
    black: u16,
    white: u16,
    active: Rect,
    /// The origin of the 4-cell (quad) grid in mode coordinates, when the
    /// sensor has one: the 16-phase motif and the correlated noise follow it.
    cell_phase: Option<[u32; 2]>,
}

impl SensorDesc {
    /// Validates the whole description or refuses it: a non-empty even size
    /// for a Bayer CFA, 8 to 16 bits, black below white below 2^bits, the
    /// active area inside the frame and on the CFA grid, the cell phase even
    /// and inside one 4x4 cell.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &str,
        width: u32,
        height: u32,
        cfa: Cfa,
        bits: u8,
        black: u16,
        white: u16,
        active: Rect,
        cell_phase: Option<[u32; 2]>,
    ) -> Result<Self, SynthError> {
        if width == 0 || height == 0 {
            return Err(invalid("sensor", format!("{width}x{height} is empty")));
        }
        let period = cfa.period();
        if !width.is_multiple_of(period) || !height.is_multiple_of(period) {
            return Err(invalid(
                "sensor",
                format!("{width}x{height} is not a whole number of CFA cells"),
            ));
        }
        if !(8..=16).contains(&bits) {
            return Err(invalid("sensor", format!("{bits} bits is outside 8..=16")));
        }
        let max_code = (1u32 << bits) - 1;
        if black >= white || u32::from(white) > max_code {
            return Err(invalid(
                "sensor",
                format!(
                    "black {black} and white {white} do not fit 0 ≤ black < white ≤ {max_code}"
                ),
            ));
        }
        if active.w == 0
            || active.h == 0
            || u64::from(active.x) + u64::from(active.w) > u64::from(width)
            || u64::from(active.y) + u64::from(active.h) > u64::from(height)
        {
            return Err(invalid(
                "sensor",
                format!("active area {active:?} is not inside {width}x{height}"),
            ));
        }
        if !active.x.is_multiple_of(period)
            || !active.y.is_multiple_of(period)
            || !active.w.is_multiple_of(period)
            || !active.h.is_multiple_of(period)
        {
            return Err(invalid(
                "sensor",
                format!("active area {active:?} is not on the CFA grid"),
            ));
        }
        if let Some([cx, cy]) = cell_phase {
            if cfa == Cfa::Mono || cx >= 4 || cy >= 4 || cx % 2 != 0 || cy % 2 != 0 {
                return Err(invalid(
                    "sensor",
                    format!("cell phase ({cx}, {cy}) is not an even offset in a Bayer 4x4 cell"),
                ));
            }
        }
        if name.is_empty() {
            return Err(invalid("sensor", "the name is empty"));
        }
        Ok(Self {
            name: name.to_owned(),
            width,
            height,
            cfa,
            bits,
            black,
            white,
            active,
            cell_phase,
        })
    }

    /// OV08X40 in its SGRBG10 3856x2176 mode: the bench sensor.
    pub fn ov08x40() -> Self {
        Self {
            name: "ov08x40-sgrbg10".to_owned(),
            width: 3856,
            height: 2176,
            cfa: Cfa::Grbg,
            bits: 10,
            black: 64,
            white: 1023,
            active: Rect::new(2, 0, 3852, 2176),
            cell_phase: Some([0, 0]),
        }
    }

    /// The design's generic RGGB RAW12 case: a 12-bit sensor without a 4-cell
    /// grid (4056x3040, black 256, white 4095, all of it active).
    pub fn rggb12() -> Self {
        Self {
            name: "generic-srggb12".to_owned(),
            width: 4056,
            height: 3040,
            cfa: Cfa::Rggb,
            bits: 12,
            black: 256,
            white: 4095,
            active: Rect::new(0, 0, 4056, 3040),
            cell_phase: None,
        }
    }

    /// The design's mono case, also its RAW8 case: an 8-bit mono sensor
    /// (1280x800, black 16, white 255, all of it active).
    pub fn mono8() -> Self {
        Self {
            name: "generic-mono8".to_owned(),
            width: 1280,
            height: 800,
            cfa: Cfa::Mono,
            bits: 8,
            black: 16,
            white: 255,
            active: Rect::new(0, 0, 1280, 800),
            cell_phase: None,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn cfa(&self) -> Cfa {
        self.cfa
    }

    pub fn bits(&self) -> u8 {
        self.bits
    }

    pub fn black(&self) -> u16 {
        self.black
    }

    pub fn white(&self) -> u16 {
        self.white
    }

    pub fn active(&self) -> Rect {
        self.active
    }

    pub fn cell_phase(&self) -> Option<[u32; 2]> {
        self.cell_phase
    }

    /// The largest code the bit depth holds.
    pub fn max_code(&self) -> u16 {
        ((1u32 << self.bits) - 1) as u16
    }

    /// Samples in the frame.
    pub fn samples(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// DN per DN of the 10-bit bench sensor: the noise and defect numbers of
    /// the design are in 10-bit DN and scale by 2^(bits - 10).
    pub fn dn_scale(&self) -> f64 {
        2f64.powi(i32::from(self.bits) - 10)
    }

    pub fn channel_at(&self, x: u32, y: u32) -> Channel {
        self.cfa.channel_at(x, y)
    }

    /// The position of (x, y) in the 4x4 cell grid, as 4·py + px with
    /// (px, py) = (x, y) − cell phase modulo 4 (the plain position modulo 4
    /// when the sensor has no grid).
    pub fn phase_index(&self, x: u32, y: u32) -> usize {
        let [cx, cy] = self.cell_phase.unwrap_or([0, 0]);
        let px = (x.wrapping_add(4 - cx) & 3) as usize;
        let py = (y.wrapping_add(4 - cy) & 3) as usize;
        4 * py + px
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bayer_orders_place_their_channels() {
        assert_eq!(Cfa::Grbg.channel_at(0, 0), Channel::Gr);
        assert_eq!(Cfa::Grbg.channel_at(1, 0), Channel::R);
        assert_eq!(Cfa::Grbg.channel_at(0, 1), Channel::B);
        assert_eq!(Cfa::Grbg.channel_at(3, 3), Channel::Gb);
        assert_eq!(Cfa::Rggb.channel_at(2, 2), Channel::R);
        assert_eq!(Cfa::Bggr.channel_at(1, 1), Channel::R);
        assert_eq!(Cfa::Gbrg.channel_at(1, 0), Channel::B);
        assert_eq!(Cfa::Mono.channel_at(5, 7), Channel::Mono);
        for cfa in [Cfa::Rggb, Cfa::Grbg, Cfa::Gbrg, Cfa::Bggr] {
            for &channel in cfa.channels() {
                let (x, y) = cfa.position(channel).unwrap();
                assert_eq!(cfa.channel_at(x, y), channel);
            }
        }
        assert_eq!(Cfa::Mono.position(Channel::Mono), Some((0, 0)));
        assert_eq!(Cfa::Mono.position(Channel::R), None);
    }

    #[test]
    fn presets_are_valid_descriptions() {
        for sensor in [
            SensorDesc::ov08x40(),
            SensorDesc::rggb12(),
            SensorDesc::mono8(),
        ] {
            let rebuilt = SensorDesc::new(
                sensor.name(),
                sensor.width(),
                sensor.height(),
                sensor.cfa(),
                sensor.bits(),
                sensor.black(),
                sensor.white(),
                sensor.active(),
                sensor.cell_phase(),
            )
            .unwrap();
            assert_eq!(rebuilt, sensor);
        }
        let ov = SensorDesc::ov08x40();
        assert_eq!(ov.samples(), 3856 * 2176);
        assert_eq!(ov.max_code(), 1023);
        assert_eq!(ov.active().center(), (1928.0, 1088.0));
        assert_eq!(SensorDesc::rggb12().dn_scale(), 4.0);
    }

    #[test]
    fn descriptions_are_refused_whole() {
        let ok = |w, h, cfa, bits, black, white, active, cell| {
            SensorDesc::new("t", w, h, cfa, bits, black, white, active, cell).is_ok()
        };
        let full = Rect::new(0, 0, 16, 16);
        assert!(ok(16, 16, Cfa::Grbg, 10, 64, 1023, full, Some([0, 0])));
        assert!(!ok(15, 16, Cfa::Grbg, 10, 64, 1023, full, None));
        assert!(!ok(16, 16, Cfa::Grbg, 7, 4, 100, full, None));
        assert!(!ok(16, 16, Cfa::Grbg, 10, 64, 1024, full, None));
        assert!(!ok(16, 16, Cfa::Grbg, 10, 1023, 64, full, None));
        assert!(!ok(
            16,
            16,
            Cfa::Grbg,
            10,
            64,
            1023,
            Rect::new(2, 0, 16, 16),
            None
        ));
        assert!(!ok(
            16,
            16,
            Cfa::Grbg,
            10,
            64,
            1023,
            Rect::new(1, 0, 14, 16),
            None
        ));
        assert!(!ok(16, 16, Cfa::Grbg, 10, 64, 1023, full, Some([1, 0])));
        assert!(!ok(16, 16, Cfa::Mono, 10, 64, 1023, full, Some([0, 0])));
        assert!(ok(
            15,
            15,
            Cfa::Mono,
            8,
            16,
            255,
            Rect::new(0, 0, 15, 15),
            None
        ));
    }

    #[test]
    fn phases_follow_the_cell_grid() {
        let sensor = SensorDesc::new(
            "t",
            16,
            16,
            Cfa::Grbg,
            10,
            64,
            1023,
            Rect::new(0, 0, 16, 16),
            Some([2, 0]),
        )
        .unwrap();
        assert_eq!(sensor.phase_index(2, 0), 0);
        assert_eq!(sensor.phase_index(0, 0), 2);
        assert_eq!(sensor.phase_index(5, 7), 4 * 3 + 3);
    }
}
