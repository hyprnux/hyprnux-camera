//! Test scenes: what light falls on each sample, before noise.
//!
//! A scene is static content (a flat, a chart, an edge...) times an exposure
//! plan (constant, or a ×2 AE step with its metadata) times an optional row
//! flicker, plus the effects to apply (noise, motif, correlated noise,
//! defects, high-bit corruption) and the gain point. Content values are in
//! 10-bit DN above black (scaled for other bit depths), in linear camera RGB;
//! a Bayer sample takes its channel's component and a mono sample the
//! (R + 2G + B) / 4 luminance.
//!
//! Each sample's value is the mean over its pixel area [x, x+1) × [y, y+1),
//! exact wherever a closed form exists: flats and ramps; Gaussian marks
//! through erf (Abramowitz and Stegun 7.1.26, |error| < 1.5e-7); edges
//! through the integral of a clamped linear ramp; chart patches on whole
//! pixels. The zone plate is a 4x4 supersampled mean and the random texture
//! a point sample at the pixel centre; the truth plane always holds exactly
//! the value the generator used.
//!
//! Coordinates are mode (sensor) pixels; content is placed relative to the
//! active area, and samples outside it receive no light.

use std::f64::consts::{PI, TAU};

use serde::Serialize;

use crate::corrupt::CorruptPlan;
use crate::defects::DefectPlan;
use crate::error::{invalid, SynthError};
use crate::noise::{GainPoint, NoiseDraw};
use crate::rng::{Purpose, Rng, SplitMix64, StreamKey};
use crate::sensor::{Channel, Rect};

/// The flat-field levels of the bench, 10-bit DN above black.
pub const FLAT_LEVELS: [f64; 6] = [8.0, 20.0, 55.0, 120.0, 300.0, 700.0];
/// The moving-edge speeds of the bench, pixels per frame.
pub const EDGE_SPEEDS: [f64; 3] = [0.5, 2.0, 8.0];

/// The error function, Abramowitz and Stegun 7.1.26 (|error| < 1.5e-7).
pub fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    sign * (1.0 - poly * (-x * x).exp())
}

/// ∫ clamp(u, 0, 1) du: 0 below 0, u²/2 on [0, 1], u − 1/2 above.
fn ramp_integral(u: f64) -> f64 {
    if u <= 0.0 {
        0.0
    } else if u < 1.0 {
        0.5 * u * u
    } else {
        u - 0.5
    }
}

/// The mean over t in [t0, t0 + 1) of clamp(a − b·t, 0, 1).
fn clamped_ramp_mean(a: f64, b: f64, t0: f64) -> f64 {
    if b.abs() < 1e-15 {
        return (a - b * t0).clamp(0.0, 1.0);
    }
    (ramp_integral(a - b * t0) - ramp_integral(a - b * (t0 + 1.0))) / b
}

/// The grid of Gaussian centring marks.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Marks {
    pub columns: u32,
    pub rows: u32,
    /// Gaussian σ in sensor pixels.
    pub sigma: f64,
    pub background: f64,
    pub peak: f64,
}

impl Marks {
    /// 9x7 marks, σ 10 px, background 50 DN, peak 450 DN above it.
    pub fn bench() -> Self {
        Self {
            columns: 9,
            rows: 7,
            sigma: 10.0,
            background: 50.0,
            peak: 450.0,
        }
    }

    /// Each mark's centre in continuous sensor coordinates (pixel i spans
    /// [i, i + 1)), row by row. Mark (i, j) sits at the centre of its grid
    /// cell plus a sub-pixel offset ((3i + 5j) mod 8 and (5i + 3j) mod 8,
    /// over 8, minus 1/2); the middle mark sits exactly on the centre of the
    /// active area.
    pub fn centres(&self, active: Rect) -> Vec<(f64, f64)> {
        (0..self.rows)
            .flat_map(|j| (0..self.columns).map(move |i| (i, j)))
            .map(|(i, j)| self.centre(active, i, j))
            .collect()
    }

    /// The centre of mark (i, j).
    fn centre(&self, active: Rect, i: u32, j: u32) -> (f64, f64) {
        let (cw, ch) = (
            f64::from(active.w) / f64::from(self.columns),
            f64::from(active.h) / f64::from(self.rows),
        );
        let middle = i == self.columns / 2 && j == self.rows / 2;
        let (ox, oy) = if middle {
            (0.0, 0.0)
        } else {
            (
                f64::from((3 * i + 5 * j) % 8) / 8.0 - 0.5,
                f64::from((5 * i + 3 * j) % 8) / 8.0 - 0.5,
            )
        };
        (
            f64::from(active.x) + (f64::from(i) + 0.5) * cw + ox,
            f64::from(active.y) + (f64::from(j) + 0.5) * ch + oy,
        )
    }

    /// The pixel-area mean of the nearest mark over pixel (x, y).
    fn value(&self, active: Rect, x: u32, y: u32) -> f64 {
        let (cw, ch) = (
            f64::from(active.w) / f64::from(self.columns),
            f64::from(active.h) / f64::from(self.rows),
        );
        let i = ((f64::from(x - active.x) + 0.5) / cw).floor() as u32;
        let j = ((f64::from(y - active.y) + 0.5) / ch).floor() as u32;
        let (i, j) = (i.min(self.columns - 1), j.min(self.rows - 1));
        let (cx, cy) = self.centre(active, i, j);
        let s = self.sigma * std::f64::consts::SQRT_2;
        let axis = |p: f64, c: f64| {
            self.sigma * (PI / 2.0).sqrt() * (erf((p + 1.0 - c) / s) - erf((p - c) / s))
        };
        self.background + self.peak * axis(f64::from(x), cx) * axis(f64::from(y), cy)
    }
}

/// The colour chart: 24 patches, a 12-step grey ramp and a saturated patch
/// on a grey background, as an 8x5 grid of cells centred in the active area.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Chart {
    /// The DN that linear 1.0 reaches on G.
    pub white: f64,
    /// The white-balance gains the ISP will apply (grey-world):
    /// camera RGB = linear sRGB × white / gain.
    pub wb_gains: [f64; 3],
    /// The saturated patch's level, as a multiple of white on every channel.
    pub saturated: f64,
    /// The background's linear grey.
    pub background: f64,
}

/// What a chart cell holds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PatchKind {
    Color,
    Gray,
    Saturated,
}

/// One chart patch with its expected values.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChartPatch {
    pub index: usize,
    pub name: String,
    pub kind: PatchKind,
    /// Linear sRGB (D65) the ISP should output, before its OETF.
    pub linear_srgb: [f64; 3],
    /// Linear camera RGB in DN above black, before clipping.
    pub camera_dn: [f64; 3],
    /// The patch's inner rectangle in sensor pixels (whole pixels).
    pub rect: Rect,
}

/// The 24 colour patches as sRGB 8-bit triplets: the commonly published
/// approximate sRGB renderings of a ColorChecker Classic, used here only as
/// plausible colours. The chart's truth is whatever these define.
const COLOR_PATCHES: [(&str, [u8; 3]); 24] = [
    ("dark skin", [115, 82, 68]),
    ("light skin", [194, 150, 130]),
    ("blue sky", [98, 122, 157]),
    ("foliage", [87, 108, 67]),
    ("blue flower", [133, 128, 177]),
    ("bluish green", [103, 189, 170]),
    ("orange", [214, 126, 44]),
    ("purplish blue", [80, 91, 166]),
    ("moderate red", [193, 90, 99]),
    ("purple", [94, 60, 108]),
    ("yellow green", [157, 188, 64]),
    ("orange yellow", [224, 163, 46]),
    ("blue", [56, 61, 150]),
    ("green", [70, 148, 73]),
    ("red", [175, 54, 60]),
    ("yellow", [231, 199, 31]),
    ("magenta", [187, 86, 149]),
    ("cyan", [8, 133, 161]),
    ("white", [243, 243, 242]),
    ("neutral 8", [200, 200, 200]),
    ("neutral 6.5", [160, 160, 160]),
    ("neutral 5", [122, 122, 121]),
    ("neutral 3.5", [85, 85, 85]),
    ("black", [52, 52, 52]),
];

const CHART_COLUMNS: u32 = 8;
const CHART_ROWS: u32 = 5;
const GRAY_STEPS: usize = 12;
/// Index of the saturated patch's cell.
const SATURATED_CELL: u32 = 4 * CHART_COLUMNS + 4;

/// The sRGB decoding function (IEC 61966-2-1).
pub fn srgb_to_linear(v: f64) -> f64 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Relative luminance Y of CIE L* (CIE 1976).
pub fn lightness_to_y(l: f64) -> f64 {
    if l > 8.0 {
        ((l + 16.0) / 116.0).powi(3)
    } else {
        l / 903.296_296
    }
}

impl Chart {
    /// White 800 DN, the measured grey-world gains (R 1.6738, B 1.7645), the
    /// saturated patch at 2.5× white, a 0.2 background.
    pub fn bench() -> Self {
        Self {
            white: 800.0,
            wb_gains: [1.6738, 1.0, 1.7645],
            saturated: 2.5,
            background: 0.2,
        }
    }

    fn cell_size(active: Rect) -> (u32, u32, u32, u32) {
        let (cw, ch) = (active.w / CHART_COLUMNS, active.h / CHART_ROWS);
        let x0 = active.x + (active.w - cw * CHART_COLUMNS) / 2;
        let y0 = active.y + (active.h - ch * CHART_ROWS) / 2;
        (cw, ch, x0, y0)
    }

    fn cell_rect(active: Rect, cell: u32) -> Rect {
        let (cw, ch, x0, y0) = Self::cell_size(active);
        let (i, j) = (cell % CHART_COLUMNS, cell / CHART_COLUMNS);
        let (mx, my) = (cw * 3 / 20, ch * 3 / 20);
        Rect::new(x0 + i * cw + mx, y0 + j * ch + my, cw - 2 * mx, ch - 2 * my)
    }

    fn camera(&self, linear: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|c| linear[c] * self.white / self.wb_gains[c])
    }

    /// Every patch of the chart with its expected values and rectangle.
    pub fn patches(&self, active: Rect) -> Vec<ChartPatch> {
        let mut patches = Vec::new();
        for (index, (name, srgb)) in COLOR_PATCHES.iter().enumerate() {
            let linear = srgb.map(|v| srgb_to_linear(f64::from(v) / 255.0));
            patches.push(ChartPatch {
                index,
                name: (*name).to_owned(),
                kind: PatchKind::Color,
                linear_srgb: linear,
                camera_dn: self.camera(linear),
                rect: Self::cell_rect(active, index as u32),
            });
        }
        for step in 0..GRAY_STEPS {
            let lightness = 10.0 + 85.0 * step as f64 / (GRAY_STEPS - 1) as f64;
            let y = lightness_to_y(lightness);
            let index = COLOR_PATCHES.len() + step;
            patches.push(ChartPatch {
                index,
                name: format!("gray L* {lightness:.2}"),
                kind: PatchKind::Gray,
                linear_srgb: [y; 3],
                camera_dn: self.camera([y; 3]),
                rect: Self::cell_rect(active, index as u32),
            });
        }
        patches.push(ChartPatch {
            index: patches.len(),
            name: "saturated".to_owned(),
            kind: PatchKind::Saturated,
            linear_srgb: [1.0; 3],
            camera_dn: [self.saturated * self.white; 3],
            rect: Self::cell_rect(active, SATURATED_CELL),
        });
        patches
    }

    fn rgb(&self, active: Rect, x: u32, y: u32) -> [f64; 3] {
        let (cw, ch, x0, y0) = Self::cell_size(active);
        if x >= x0 && y >= y0 && x < x0 + cw * CHART_COLUMNS && y < y0 + ch * CHART_ROWS {
            let cell = (y - y0) / ch * CHART_COLUMNS + (x - x0) / cw;
            if Self::cell_rect(active, cell).contains(x, y) {
                let n_color = COLOR_PATCHES.len() as u32;
                if cell < n_color {
                    let srgb = COLOR_PATCHES[cell as usize].1;
                    return self.camera(srgb.map(|v| srgb_to_linear(f64::from(v) / 255.0)));
                }
                if cell < n_color + GRAY_STEPS as u32 {
                    let step = f64::from(cell - n_color);
                    let y = lightness_to_y(10.0 + 85.0 * step / (GRAY_STEPS - 1) as f64);
                    return self.camera([y; 3]);
                }
                if cell == SATURATED_CELL {
                    return [self.saturated * self.white; 3];
                }
            }
        }
        self.camera([self.background; 3])
    }
}

/// The light on the sensor, without exposure and flicker.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum Content {
    /// The same level on every channel.
    Flat {
        level: f64,
    },
    /// A horizontal linear ramp across the active area.
    Ramp {
        from: f64,
        to: f64,
    },
    Marks(Marks),
    Chart(Chart),
    /// A straight edge through the active centre, `angle_deg` from vertical
    /// (clockwise as y grows down), dark on the left.
    SlantedEdge {
        angle_deg: f64,
        dark: f64,
        bright: f64,
    },
    /// mean + amplitude·cos(α r²), the local frequency reaching 0.5 cycle
    /// per pixel at r = half the active height.
    ZonePlate {
        mean: f64,
        amplitude: f64,
    },
    /// Value noise per RGB channel over octaves of 4 to 64 pixels.
    Texture {
        low: f64,
        high: f64,
    },
    /// A vertical edge moving right by `speed` pixels per frame, bright on
    /// the left, starting `start` pixels into the active area.
    MovingEdge {
        speed: f64,
        start: f64,
        dark: f64,
        bright: f64,
    },
}

/// Hashes a lattice point to a uniform value in [0, 1).
fn lattice(seed: u64, channel: u64, octave: u64, i: i64, j: i64) -> f64 {
    let mut h = SplitMix64::new(seed ^ channel.wrapping_mul(0x9E37_79B9));
    let mut word = h.next_u64();
    for v in [octave, i as u64, j as u64] {
        word = SplitMix64::new(word ^ v).next_u64();
    }
    (word >> 11) as f64 / (1u64 << 53) as f64
}

fn smoothstep(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

/// Octaves of the texture, in pixels, and their weights.
const TEXTURE_OCTAVES: [(f64, f64); 5] = [
    (4.0, 1.0),
    (8.0, 1.0),
    (16.0, 0.8),
    (32.0, 0.6),
    (64.0, 0.5),
];

impl Content {
    /// Linear camera RGB over pixel (x, y) at frame `frame`, 10-bit DN above
    /// black. `seed` keys procedural content (the texture).
    pub fn rgb(&self, active: Rect, seed: u64, x: u32, y: u32, frame: u64) -> [f64; 3] {
        match self {
            Content::Flat { level } => [*level; 3],
            Content::Ramp { from, to } => {
                let t = (f64::from(x - active.x) + 0.5) / f64::from(active.w);
                [from + (to - from) * t; 3]
            }
            Content::Marks(marks) => [marks.value(active, x, y); 3],
            Content::Chart(chart) => chart.rgb(active, x, y),
            Content::SlantedEdge {
                angle_deg,
                dark,
                bright,
            } => {
                let (cx, cy) = active.center();
                let b = angle_deg.to_radians().tan();
                // Bright fraction: mean over t in [y, y+1) of
                // clamp(x + 1 − x_e(t), 0, 1), x_e(t) = cx + (t − cy)·b.
                let a = f64::from(x) + 1.0 - cx + cy * b;
                let frac = clamped_ramp_mean(a, b, f64::from(y));
                [dark + (bright - dark) * frac; 3]
            }
            Content::ZonePlate { mean, amplitude } => {
                let (cx, cy) = active.center();
                let r_ref = f64::from(active.h) / 2.0;
                let alpha = PI * 0.5 / r_ref;
                let mut sum = 0.0;
                for sy in 0..4 {
                    for sx in 0..4 {
                        let px = f64::from(x) + (f64::from(sx) + 0.5) / 4.0 - cx;
                        let py = f64::from(y) + (f64::from(sy) + 0.5) / 4.0 - cy;
                        sum += (alpha * (px * px + py * py)).cos();
                    }
                }
                [mean + amplitude * sum / 16.0; 3]
            }
            Content::Texture { low, high } => {
                let px = f64::from(x) + 0.5;
                let py = f64::from(y) + 0.5;
                let total: f64 = TEXTURE_OCTAVES.iter().map(|o| o.1).sum();
                [0u64, 1, 2].map(|channel| {
                    let mut acc = 0.0;
                    for (octave, &(size, weight)) in TEXTURE_OCTAVES.iter().enumerate() {
                        let (u, v) = (px / size, py / size);
                        let (i, j) = (u.floor(), v.floor());
                        let (fx, fy) = (smoothstep(u - i), smoothstep(v - j));
                        let (i, j) = (i as i64, j as i64);
                        let o = octave as u64;
                        let v00 = lattice(seed, channel, o, i, j);
                        let v10 = lattice(seed, channel, o, i + 1, j);
                        let v01 = lattice(seed, channel, o, i, j + 1);
                        let v11 = lattice(seed, channel, o, i + 1, j + 1);
                        let top = v00 + (v10 - v00) * fx;
                        let bottom = v01 + (v11 - v01) * fx;
                        acc += weight * (top + (bottom - top) * fy);
                    }
                    low + (high - low) * acc / total
                })
            }
            Content::MovingEdge {
                speed,
                start,
                dark,
                bright,
            } => {
                let edge = f64::from(active.x) + start + speed * frame as f64;
                // Bright left of the edge: the fraction of [x, x+1) below it.
                let frac = (edge - f64::from(x)).clamp(0.0, 1.0);
                [dark + (bright - dark) * frac; 3]
            }
        }
    }

    /// The moving edge's position at `frame` (sensor x), if this is one.
    pub fn edge_position(&self, active: Rect, frame: u64) -> Option<f64> {
        match self {
            Content::MovingEdge { speed, start, .. } => {
                Some(f64::from(active.x) + start + speed * frame as f64)
            }
            _ => None,
        }
    }
}

/// The exposure over frames.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum ExposurePlan {
    Constant,
    /// The exposure is multiplied by `factor` from frame `at_frame` on.
    Step {
        at_frame: u64,
        factor: f64,
    },
}

/// Exposure lines before an AE step (14 µs each).
pub const BASE_EXPOSURE_LINES: f64 = 1000.0;

/// The AE metadata of one frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ExposureMeta {
    /// The scene multiplier this frame.
    pub factor: f64,
    pub exposure_lines: f64,
    pub analog_gain_code: u32,
    pub digital_gain: f64,
}

impl ExposurePlan {
    pub fn factor(&self, frame: u64) -> f64 {
        match *self {
            ExposurePlan::Constant => 1.0,
            ExposurePlan::Step { at_frame, factor } => {
                if frame >= at_frame {
                    factor
                } else {
                    1.0
                }
            }
        }
    }
}

/// Row flicker from mains lighting under a rolling shutter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Flicker {
    pub frequency_hz: f64,
    /// Modulation depth: the light is 1 + depth·sin(2πf·t).
    pub depth: f64,
    pub line_time_s: f64,
    pub frame_time_s: f64,
}

impl Flicker {
    /// 5 % at 100 Hz, 14.0 µs lines, 35.0 ms frames (the OV08X40 mode).
    pub fn bench() -> Self {
        Self {
            frequency_hz: 100.0,
            depth: 0.05,
            line_time_s: 14.0e-6,
            frame_time_s: 0.035,
        }
    }

    /// The light's gain on mode row `y` of frame `frame`.
    pub fn gain(&self, y: u32, frame: u64) -> f64 {
        let t = frame as f64 * self.frame_time_s + f64::from(y) * self.line_time_s;
        1.0 + self.depth * (TAU * self.frequency_hz * t).sin()
    }
}

/// What the generator adds to the clean signal.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Effects {
    /// Poisson-Gauss noise (off: the expected value, rounded).
    pub noise: bool,
    /// The 4-cell motif gains.
    pub motif: bool,
    /// The 4-cell correlated, cyclo-stationary noise (needs `noise`).
    pub correlated: bool,
    pub defects: Option<DefectPlan>,
    pub corrupt: Option<CorruptPlan>,
}

impl Effects {
    /// Noise, motif and correlated noise, as the OV08X40 delivers.
    pub fn sensor() -> Self {
        Self {
            noise: true,
            motif: true,
            correlated: true,
            defects: None,
            corrupt: None,
        }
    }

    /// White Poisson-Gauss noise only: the floors.
    pub fn white_noise() -> Self {
        Self {
            noise: true,
            motif: false,
            correlated: false,
            defects: None,
            corrupt: None,
        }
    }

    /// Nothing: the expected value, rounded.
    pub fn none() -> Self {
        Self {
            noise: false,
            motif: false,
            correlated: false,
            defects: None,
            corrupt: None,
        }
    }
}

/// One scene: content, exposure, flicker, effects and gain.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Scene {
    pub name: String,
    pub content: Content,
    pub exposure: ExposurePlan,
    pub flicker: Option<Flicker>,
    pub effects: Effects,
    pub gain: GainPoint,
    pub draw: NoiseDraw,
    /// Lens vignetting: the light falls as `1 / (1 + (c − 1)·r²)`, `r` the
    /// distance to the active area's centre over its half-diagonal, so the
    /// corners get `1/c` of the centre (`None`: flat).
    pub vignetting: Option<f64>,
}

impl Scene {
    /// A scene with constant exposure, no flicker, the sensor's effects, at
    /// maximum gain with the nominal K; refused if the name is empty or a
    /// level is not finite and ≥ 0.
    pub fn new(name: &str, content: Content) -> Result<Self, SynthError> {
        let scene = Self {
            name: name.to_owned(),
            content,
            exposure: ExposurePlan::Constant,
            flicker: None,
            effects: Effects::sensor(),
            gain: GainPoint::Max,
            draw: NoiseDraw::Nominal,
            vignetting: None,
        };
        scene.validate()?;
        Ok(scene)
    }

    /// Checks the whole scene: name, levels, exposure, flicker, effects.
    pub fn validate(&self) -> Result<(), SynthError> {
        let bad = |why: String| Err(invalid("scene", format!("{}: {why}", self.name)));
        if self.name.is_empty() {
            return bad("the name is empty".to_owned());
        }
        let levels: Vec<f64> = match &self.content {
            Content::Flat { level } => vec![*level],
            Content::Ramp { from, to } => vec![*from, *to],
            Content::Marks(m) => vec![m.background, m.peak, m.sigma],
            Content::Chart(c) => {
                let mut v = vec![c.white, c.saturated, c.background];
                v.extend(c.wb_gains);
                v
            }
            Content::SlantedEdge { dark, bright, .. } => vec![*dark, *bright],
            Content::ZonePlate { mean, amplitude } => vec![*mean - *amplitude, *amplitude],
            Content::Texture { low, high } => vec![*low, *high - *low],
            Content::MovingEdge {
                speed,
                start,
                dark,
                bright,
            } => vec![*speed, *start, *dark, *bright],
        };
        if levels.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return bad(format!("a level is not finite and ≥ 0: {levels:?}"));
        }
        match &self.content {
            Content::Marks(m) if m.columns == 0 || m.rows == 0 || m.sigma <= 0.0 => {
                return bad("the mark grid is empty".to_owned())
            }
            Content::Chart(c) if c.wb_gains.iter().any(|g| *g <= 0.0) || c.white <= 0.0 => {
                return bad("a chart gain is 0".to_owned())
            }
            Content::SlantedEdge { angle_deg, .. }
                if angle_deg.is_nan() || angle_deg.abs() >= 45.0 =>
            {
                return bad(format!("edge angle {angle_deg} is not within ±45°"))
            }
            _ => {}
        }
        if let ExposurePlan::Step { factor, .. } = self.exposure {
            if !factor.is_finite() || factor <= 0.0 {
                return bad(format!("exposure factor {factor}"));
            }
        }
        if let Some(f) = self.flicker {
            let ok = [f.frequency_hz, f.line_time_s, f.frame_time_s]
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
                && (0.0..1.0).contains(&f.depth);
            if !ok {
                return bad(format!("flicker {f:?}"));
            }
        }
        if let Some(c) = self.vignetting {
            if !c.is_finite() || c < 1.0 {
                return bad(format!("vignetting {c} is not finite and ≥ 1"));
            }
        }
        if self.effects.correlated && !self.effects.noise {
            return bad("correlated noise needs noise".to_owned());
        }
        if let Some(plan) = &self.effects.corrupt {
            plan.validate()?;
        }
        if let Some(plan) = &self.effects.defects {
            plan.validate()?;
        }
        Ok(())
    }

    pub fn with_effects(mut self, effects: Effects) -> Result<Self, SynthError> {
        self.effects = effects;
        self.validate()?;
        Ok(self)
    }

    pub fn with_gain(mut self, gain: GainPoint, draw: NoiseDraw) -> Self {
        self.gain = gain;
        self.draw = draw;
        self
    }

    pub fn with_exposure(mut self, exposure: ExposurePlan) -> Result<Self, SynthError> {
        self.exposure = exposure;
        self.validate()?;
        Ok(self)
    }

    /// Corner light `1/c` of the centre (see [`Scene::vignetting`]).
    pub fn with_vignetting(mut self, c: f64) -> Result<Self, SynthError> {
        self.vignetting = Some(c);
        self.validate()?;
        Ok(self)
    }

    pub fn with_flicker(mut self, flicker: Flicker) -> Result<Self, SynthError> {
        self.flicker = Some(flicker);
        self.validate()?;
        Ok(self)
    }

    /// The exposure metadata of `frame`.
    pub fn exposure_meta(&self, frame: u64) -> ExposureMeta {
        let factor = self.exposure.factor(frame);
        ExposureMeta {
            factor,
            exposure_lines: BASE_EXPOSURE_LINES * factor,
            analog_gain_code: self.gain.code(),
            digital_gain: 1.0,
        }
    }

    /// A sampler of this scene's light on `active`, for a run seed.
    pub fn sampler(&self, active: Rect, dn_scale: f64, seed: u64) -> SceneSampler<'_> {
        let key = StreamKey::fixed(seed, Purpose::Content, 0);
        SceneSampler {
            scene: self,
            active,
            dn_scale,
            content_seed: Rng::stream(key).next_u64(),
        }
    }
}

/// A scene bound to an active area, a bit depth and a run seed.
#[derive(Debug, Clone, Copy)]
pub struct SceneSampler<'a> {
    scene: &'a Scene,
    active: Rect,
    dn_scale: f64,
    content_seed: u64,
}

impl SceneSampler<'_> {
    /// The light on sample (x, y) of `frame`, in the sensor's DN above black,
    /// without the motif: exposure × flicker × vignetting × content. 0
    /// outside the active area.
    pub fn signal(&self, channel: Channel, x: u32, y: u32, frame: u64) -> f64 {
        if !self.active.contains(x, y) {
            return 0.0;
        }
        let scene = self.scene;
        let rgb = scene
            .content
            .rgb(self.active, self.content_seed, x, y, frame);
        let value = match channel.rgb() {
            Some(c) => rgb[c],
            None => 0.25 * (rgb[0] + 2.0 * rgb[1] + rgb[2]),
        };
        let flicker = scene.flicker.map_or(1.0, |f| f.gain(y, frame));
        let vignetting = scene.vignetting.map_or(1.0, |c| {
            let a = self.active;
            let (hw, hh) = (f64::from(a.w) / 2.0, f64::from(a.h) / 2.0);
            let dx = f64::from(x) + 0.5 - f64::from(a.x) - hw;
            let dy = f64::from(y) + 0.5 - f64::from(a.y) - hh;
            1.0 / (1.0 + (c - 1.0) * (dx * dx + dy * dy) / (hw * hw + hh * hh))
        });
        value * scene.exposure.factor(frame) * flicker * vignetting * self.dn_scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_matches_known_values() {
        for (x, want) in [
            (0.0, 0.0),
            (0.5, 0.520_499_877_8),
            (1.0, 0.842_700_792_9),
            (2.0, 0.995_322_265_0),
            (-1.0, -0.842_700_792_9),
        ] {
            assert!((erf(x) - want).abs() < 2e-7, "erf({x})");
        }
    }

    #[test]
    fn the_slanted_edge_is_an_exact_area_mean() {
        let active = Rect::new(0, 0, 64, 64);
        let content = Content::SlantedEdge {
            angle_deg: 5.0,
            dark: 0.0,
            bright: 1.0,
        };
        // Brute-force area mean with 400x400 subsamples.
        let b = 5f64.to_radians().tan();
        for &(x, y) in &[(31u32, 32u32), (32, 10), (34, 60), (30, 5)] {
            let n = 400;
            let mut inside = 0u32;
            for sy in 0..n {
                for sx in 0..n {
                    let px = f64::from(x) + (f64::from(sx) + 0.5) / f64::from(n);
                    let py = f64::from(y) + (f64::from(sy) + 0.5) / f64::from(n);
                    if px > 32.0 + (py - 32.0) * b {
                        inside += 1;
                    }
                }
            }
            let brute = f64::from(inside) / f64::from(n * n);
            let exact = content.rgb(active, 0, x, y, 0)[0];
            assert!((brute - exact).abs() < 3e-3, "({x},{y}) {brute} {exact}");
        }
    }

    #[test]
    fn marks_integrate_to_their_gaussian_volume() {
        let marks = Marks::bench();
        let active = Rect::new(0, 0, 1800, 1400);
        let centres = marks.centres(active);
        assert_eq!(centres.len(), 63);
        // The middle mark is exactly on the centre.
        assert_eq!(centres[31], active.center());
        let (cx, cy) = centres[0];
        let mut volume = 0.0;
        let mut mx = 0.0;
        let mut my = 0.0;
        for y in 0..200u32 {
            for x in 0..200u32 {
                let v = marks.value(active, x, y) - marks.background;
                volume += v;
                mx += v * (f64::from(x) + 0.5);
                my += v * (f64::from(y) + 0.5);
            }
        }
        let want = marks.peak * 2.0 * PI * marks.sigma * marks.sigma;
        assert!((volume - want).abs() / want < 1e-4, "{volume} {want}");
        assert!((mx / volume - cx).abs() < 1e-4, "{} {cx}", mx / volume);
        assert!((my / volume - cy).abs() < 1e-4, "{} {cy}", my / volume);
        // The other marks sit at eighth-pixel offsets, not only on the grid.
        let fractions: std::collections::BTreeSet<u64> = centres
            .iter()
            .map(|c| (c.0.rem_euclid(1.0) * 8.0).round() as u64)
            .collect();
        assert_eq!(fractions.len(), 8, "{fractions:?}");
    }

    #[test]
    fn the_chart_holds_its_patches() {
        let active = Rect::new(2, 0, 3852, 2176);
        let chart = Chart::bench();
        let patches = chart.patches(active);
        assert_eq!(patches.len(), 24 + 12 + 1);
        for patch in &patches {
            let (x, y) = (patch.rect.x + patch.rect.w / 2, patch.rect.y + 1);
            let rgb = chart.rgb(active, x, y);
            for (got, want) in rgb.iter().zip(&patch.camera_dn) {
                assert!((got - want).abs() < 1e-9, "{}", patch.name);
            }
            // The first pixel outside the patch is background.
            let out = chart.rgb(active, patch.rect.x - 1, patch.rect.y);
            assert!((out[1] - 0.2 * 800.0).abs() < 1e-9);
        }
        assert!(patches[36].camera_dn.iter().all(|&v| v == 2000.0));
    }

    #[test]
    fn flicker_has_its_period_in_lines() {
        let f = Flicker::bench();
        // 100 Hz at 14 µs per line: 714.29 lines per period.
        let lines = 1.0 / (f.frequency_hz * f.line_time_s);
        assert!((lines - 714.2857).abs() < 1e-3);
        assert!((f.gain(0, 0) - 1.0).abs() < 1e-12);
        let quarter = (lines / 4.0).round() as u32;
        assert!((f.gain(quarter, 0) - 1.05).abs() < 1e-4);
    }

    #[test]
    fn scenes_are_refused_whole() {
        assert!(Scene::new("", Content::Flat { level: 1.0 }).is_err());
        assert!(Scene::new("x", Content::Flat { level: -1.0 }).is_err());
        assert!(Scene::new("x", Content::Flat { level: f64::NAN }).is_err());
        let edge = Content::SlantedEdge {
            angle_deg: 50.0,
            dark: 1.0,
            bright: 2.0,
        };
        assert!(Scene::new("x", edge).is_err());
        let scene = Scene::new("x", Content::Flat { level: 3.0 }).unwrap();
        let mut effects = Effects::none();
        effects.correlated = true;
        assert!(scene.clone().with_effects(effects).is_err());
        let step = ExposurePlan::Step {
            at_frame: 1,
            factor: 0.0,
        };
        assert!(scene.with_exposure(step).is_err());
    }
}
