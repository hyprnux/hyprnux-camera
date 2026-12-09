//! The quad gain field: the OV08X40's frames carry a gain per
//! position of the 4x4 cell (16 positions) that drifts slowly over the
//! frame, a trace of the sensor's quad-Bayer remosaic. At full size and at
//! the reductions that take one position per output pixel it shows as a
//! period-4 (or period-2) line pattern.
//!
//! The field is measured live, per zone of the statistics, from the
//! per-phase sums S4 takes before the gain (open loop: the correction does
//! not feed back into its own input), and applied through the S2 gain grid,
//! which already multiplies every sample. Per zone `z` and relative phase
//! `p` (`(x & 3) + 4·(y & 3)` from the cell phase):
//!
//! - `m_p = sum_p / count_p`, in DN above black;
//! - `L_c`, the mean of `m_p` over the 4 positions of CFA position `c`;
//! - the slope of `L_c` across the neighbouring zones, `s_x` and `s_y`
//!   (both sides, or one side at the edges);
//! - `r_p = (m_p − s_x·dx_p − s_y·dy_p) / den`, with `dx_p, dy_p = ±1` the
//!   position's offset from its colour's centre and `den = L_c`, or for a
//!   green the mean of both greens' `L` (which also evens Gr and Gb);
//! - a zone with a colour under the tuning's floor, or a phase without a
//!   sample, is filled from its valid 8-neighbours, else neutral;
//! - the ratio `R_p` starts at 1, is the running mean of the first
//!   `warm_up` estimates, then moves by `ema·(r_p − R_p)`, at most `cap`
//!   per update, and stays in `[bound, 1/bound]`.
//!
//! The gain at a point is `4096 / R_p` (Q4.12), bilinear between the zone
//! centres. The values of the tuning come from the sensor's file.

use serde::Serialize;

use crate::isp_pass::{front_of, Front};
use crate::layout::{Channel, RawLayout};
use crate::params::SensorConfig;
use crate::plan::{plan, Plan, PlanError, PlanRequest, StatsWindow, DEFAULT_ZONES, MAX_ZONES};
use crate::stats::{PhaseZone, StatsSlot, PHASE_ZONE_WORDS};
use crate::tables::{GainGrid, TableError, GAIN_ONE};

#[derive(Debug, thiserror::Error)]
pub enum FieldError {
    #[error("quad field: {what} {value} is outside {min}..={max}")]
    Tuning {
        what: &'static str,
        value: f64,
        min: f64,
        max: f64,
    },
    #[error("quad field zones: {0}")]
    Zones(String),
    #[error("quad field: the layout has no quad cell or no colour filter")]
    Layout,
    #[error("quad field: the statistics slot has no per-phase sums of this zone grid")]
    Slot,
    #[error(transparent)]
    Table(#[from] TableError),
}

fn check(what: &'static str, value: f64, min: f64, max: f64) -> Result<f64, FieldError> {
    // NaN fails both comparisons.
    if value >= min && value <= max {
        Ok(value)
    } else {
        Err(FieldError::Tuning {
            what,
            value,
            min,
            max,
        })
    }
}

/// How the live estimate moves and how far it may go, from the sensor's
/// file (`quad_field`), validated.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct QuadTuning {
    min_level_dn: f32,
    warm_up: u32,
    ema: f32,
    cap: f32,
    bound: f32,
}

impl QuadTuning {
    /// `min_level_dn` in 1..=255: a zone with a colour under it is filled
    /// from its neighbours; `warm_up` in 1..=64: the first estimates are
    /// averaged; `ema` in 1/64..=1: the weight of a new estimate after them;
    /// `cap` in 0.001..=0.25: the largest change of a ratio per update after
    /// them; `bound` in 0.5..=0.95: the ratios stay in `[bound, 1/bound]`.
    pub fn new(
        min_level_dn: f64,
        warm_up: u32,
        ema: f64,
        cap: f64,
        bound: f64,
    ) -> Result<QuadTuning, FieldError> {
        Ok(QuadTuning {
            min_level_dn: check("min_level_dn", min_level_dn, 1.0, 255.0)? as f32,
            warm_up: check("warm_up", f64::from(warm_up), 1.0, 64.0)? as u32,
            ema: check("ema", ema, 1.0 / 64.0, 1.0)? as f32,
            cap: check("cap", cap, 0.001, 0.25)? as f32,
            bound: check("bound", bound, 0.5, 0.95)? as f32,
        })
    }

    pub fn min_level_dn(&self) -> f32 {
        self.min_level_dn
    }

    pub fn warm_up(&self) -> u32 {
        self.warm_up
    }

    pub fn ema(&self) -> f32 {
        self.ema
    }

    pub fn cap(&self) -> f32 {
        self.cap
    }

    pub fn bound(&self) -> f32 {
        self.bound
    }
}

/// The zones of a statistics window: whole 2x2 quads from an even origin,
/// zone `k` of `Z` over `Q` quads holding quads `q` with `q·Z/Q = k`
/// ([`StatsWindow::zone_x`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ZoneGrid {
    origin: (u32, u32),
    quads: (u32, u32),
    zones: (u32, u32),
    /// Zone centres in absolute pixel edge coordinates, per axis.
    centres_x: Vec<f32>,
    centres_y: Vec<f32>,
}

impl ZoneGrid {
    pub fn new(
        origin: (u32, u32),
        quads: (u32, u32),
        zones: (u32, u32),
    ) -> Result<ZoneGrid, FieldError> {
        let axis_ok = |q: u32, z: u32| q > 0 && q <= 16_384 && (1..=q.min(64)).contains(&z);
        if !origin.0.is_multiple_of(2)
            || !origin.1.is_multiple_of(2)
            || !axis_ok(quads.0, zones.0)
            || !axis_ok(quads.1, zones.1)
        {
            return Err(FieldError::Zones(format!(
                "{}x{} zones over {}x{} quads from ({}, {})",
                zones.0, zones.1, quads.0, quads.1, origin.0, origin.1
            )));
        }
        let centres = |o: u32, q: u32, z: u32| -> Vec<f32> {
            (0..z)
                .map(|k| {
                    let a = (k * q).div_ceil(z);
                    let b = ((k + 1) * q).div_ceil(z);
                    (o + a + b) as f32
                })
                .collect()
        };
        Ok(ZoneGrid {
            origin,
            quads,
            zones,
            centres_x: centres(origin.0, quads.0, zones.0),
            centres_y: centres(origin.1, quads.1, zones.1),
        })
    }

    /// The zones of a plan's statistics window.
    pub fn of_window(window: &StatsWindow) -> Result<ZoneGrid, FieldError> {
        ZoneGrid::new(
            (window.rect.x, window.rect.y),
            (window.quads_x, window.quads_y),
            (window.zones_x, window.zones_y),
        )
    }

    pub fn origin(&self) -> (u32, u32) {
        self.origin
    }

    pub fn quads(&self) -> (u32, u32) {
        self.quads
    }

    pub fn zones(&self) -> (u32, u32) {
        self.zones
    }

    /// The zone of window quad `(qx, qy)`, in reading order.
    pub fn zone_of(&self, qx: u32, qy: u32) -> usize {
        let zx = qx * self.zones.0 / self.quads.0;
        let zy = qy * self.zones.1 / self.quads.1;
        (zy * self.zones.0 + zx) as usize
    }

    fn count(&self) -> usize {
        (self.zones.0 * self.zones.1) as usize
    }
}

/// Whether S4's sums take quad row `qy` (absolute, even): rows 0-3 of each
/// 8 from the cell phase `cpy` (S4's `sampled_row`).
pub fn sampled_row(qy: u32, cpy: u32) -> bool {
    ((qy + 8 - cpy) & 4) == 0
}

/// The position's offset from its colour's centre in the 4-cell, `±1`.
fn offset(r: usize) -> f32 {
    let r = r as i32;
    (r - ((r & 1) + 1)) as f32
}

/// The quad's quad phase that holds relative phase `p`: S4's count index.
fn quad_phase(p: usize) -> usize {
    ((p & 3) >> 1) + 2 * ((p >> 2) >> 1)
}

/// The live per-zone, per-position ratio field.
#[derive(Debug, Clone)]
pub struct QuadField {
    tuning: QuadTuning,
    zones: ZoneGrid,
    cell_phase: (u32, u32),
    /// Per CFA position (`(x & 1) + 2·(y & 1)`), whether it is a green.
    green: [bool; 4],
    /// Whether two CFA positions are green: the greens share one level.
    g8: bool,
    /// Sums per DN (S4 sums `(v − black) << sample_shift`).
    units_per_dn: f32,
    /// `[zone][relative phase]`, the smoothed ratios.
    ratios: Vec<[f32; 16]>,
    updates: u32,
    // Per-update work, kept to avoid an allocation per frame.
    means: Vec<[f32; 16]>,
    levels: Vec<[f32; 4]>,
    valid: Vec<bool>,
    fresh: Vec<[f32; 16]>,
    filled: Vec<bool>,
    next: Vec<(usize, [f32; 16])>,
}

impl QuadField {
    /// A neutral field (every ratio 1) over `zones` of `layout`, whose sums
    /// count `units_per_dn` per DN.
    pub fn new(
        layout: &RawLayout,
        zones: ZoneGrid,
        tuning: QuadTuning,
        units_per_dn: f32,
    ) -> Result<QuadField, FieldError> {
        let quad = layout.quad().ok_or(FieldError::Layout)?;
        let cfa = layout.cfa();
        if cfa.is_mono() || units_per_dn.is_nan() || units_per_dn < 1.0 {
            return Err(FieldError::Layout);
        }
        let green: [bool; 4] = std::array::from_fn(|c| {
            matches!(cfa.channel(c), Some(Channel::Gr) | Some(Channel::Gb))
        });
        let n = zones.count();
        Ok(QuadField {
            tuning,
            cell_phase: quad.cell_phase,
            green,
            g8: green.iter().filter(|&&g| g).count() == 2,
            units_per_dn,
            ratios: vec![[1.0; 16]; n],
            updates: 0,
            means: vec![[0.0; 16]; n],
            levels: vec![[0.0; 4]; n],
            valid: vec![false; n],
            fresh: vec![[1.0; 16]; n],
            filled: vec![false; n],
            next: Vec::with_capacity(n),
            zones,
        })
    }

    /// The field S4's slot feeds: its window's zones, its sums' units.
    pub fn of_plan(
        layout: &RawLayout,
        plan: &Plan,
        tuning: QuadTuning,
    ) -> Result<QuadField, FieldError> {
        if !plan.window.phase_sums {
            return Err(FieldError::Slot);
        }
        let units = (1u32 << layout.sample_shift()) as f32;
        QuadField::new(layout, ZoneGrid::of_window(&plan.window)?, tuning, units)
    }

    pub fn zones(&self) -> &ZoneGrid {
        &self.zones
    }

    pub fn tuning(&self) -> &QuadTuning {
        &self.tuning
    }

    /// Updates taken so far.
    pub fn updates(&self) -> u32 {
        self.updates
    }

    /// Back to neutral.
    pub fn reset(&mut self) {
        self.ratios.fill([1.0; 16]);
        self.updates = 0;
    }

    /// The smoothed ratios, `[zone][relative phase]`.
    pub fn ratios(&self) -> &[[f32; 16]] {
        &self.ratios
    }

    /// One update from a statistics slot's per-phase sums. `Ok(false)` when
    /// the slot has no sums.
    pub fn update_from_slot(&mut self, slot: &StatsSlot) -> Result<bool, FieldError> {
        let shape = slot.shape();
        if !shape.phase_sums {
            return Ok(false);
        }
        if (shape.zones_x, shape.zones_y) != self.zones.zones {
            return Err(FieldError::Slot);
        }
        let words = slot.words();
        let first = shape.phase_offset();
        let n = self.zones.count();
        if words.len() < first + PHASE_ZONE_WORDS * n {
            return Err(FieldError::Slot);
        }
        self.update_with(|z| {
            let w = &words[first + PHASE_ZONE_WORDS * z..first + PHASE_ZONE_WORDS * (z + 1)];
            PhaseZone {
                sums: std::array::from_fn(|k| w[k] as i32),
                quad_counts: std::array::from_fn(|k| w[16 + k]),
            }
        });
        Ok(true)
    }

    /// One update from per-zone sums, in reading order.
    pub fn update_from_zones(&mut self, zones: &[PhaseZone]) -> Result<(), FieldError> {
        if zones.len() != self.zones.count() {
            return Err(FieldError::Slot);
        }
        self.update_with(|z| zones[z]);
        Ok(())
    }

    fn update_with(&mut self, zone: impl Fn(usize) -> PhaseZone) {
        let (zx, zy) = (self.zones.zones.0 as usize, self.zones.zones.1 as usize);
        let min = self.tuning.min_level_dn;
        // Means and levels.
        for z in 0..zx * zy {
            let pz = zone(z);
            let mut ok = pz.quad_counts.iter().all(|&c| c > 0);
            let mut m = [0.0f32; 16];
            let mut level = [0.0f32; 4];
            if ok {
                for (p, v) in m.iter_mut().enumerate() {
                    let count = pz.quad_counts[quad_phase(p)] as f32;
                    *v = pz.sums[p] as f32 / (self.units_per_dn * count);
                    level[cfa_of(p)] += *v * 0.25;
                }
                ok = level.iter().all(|&l| l >= min);
            }
            self.means[z] = m;
            self.levels[z] = level;
            self.valid[z] = ok;
        }
        // Per-zone estimates. A neighbour's colour level counts when it
        // reaches the floor (a zone without samples has level 0).
        let levels = &self.levels;
        let level = |i: usize, j: usize, c: usize| {
            let l = levels[j * zx + i][c];
            (l >= min).then_some(l)
        };
        let (cxs, cys) = (&self.zones.centres_x, &self.zones.centres_y);
        for j in 0..zy {
            for i in 0..zx {
                let z = j * zx + i;
                self.filled[z] = self.valid[z];
                if !self.valid[z] {
                    continue;
                }
                let here = levels[z];
                let mut r = [1.0f32; 16];
                for c in 0..4 {
                    let lz = here[c];
                    let left = (i > 0).then(|| level(i - 1, j, c).map(|l| (l, cxs[i - 1])));
                    let right = (i + 1 < zx).then(|| level(i + 1, j, c).map(|l| (l, cxs[i + 1])));
                    let up = (j > 0).then(|| level(i, j - 1, c).map(|l| (l, cys[j - 1])));
                    let down = (j + 1 < zy).then(|| level(i, j + 1, c).map(|l| (l, cys[j + 1])));
                    let sx = slope(left.flatten(), right.flatten(), (lz, cxs[i]));
                    let sy = slope(up.flatten(), down.flatten(), (lz, cys[j]));
                    let den = if self.g8 && self.green[c] {
                        let g: f32 = (0..4).filter(|&k| self.green[k]).map(|k| here[k]).sum();
                        g * 0.5
                    } else {
                        lz
                    };
                    for p in phases_of(c) {
                        let (rx, ry) = (p & 3, p >> 2);
                        r[p] = (self.means[z][p] - sx * offset(rx) - sy * offset(ry)) / den;
                    }
                }
                self.fresh[z] = r;
            }
        }
        // Fill the zones without an estimate from their valid 8-neighbours.
        for _ in 0..zx.max(zy).min(64) {
            self.next.clear();
            for j in 0..zy {
                for i in 0..zx {
                    let z = j * zx + i;
                    if self.filled[z] {
                        continue;
                    }
                    let mut sum = [0.0f32; 16];
                    let mut n = 0u32;
                    for jj in j.saturating_sub(1)..(j + 2).min(zy) {
                        for ii in i.saturating_sub(1)..(i + 2).min(zx) {
                            let k = jj * zx + ii;
                            if k != z && self.filled[k] {
                                for (s, v) in sum.iter_mut().zip(&self.fresh[k]) {
                                    *s += v;
                                }
                                n += 1;
                            }
                        }
                    }
                    if n > 0 {
                        let inv = 1.0 / n as f32;
                        self.next.push((z, sum.map(|s| s * inv)));
                    }
                }
            }
            if self.next.is_empty() {
                break;
            }
            for &(z, r) in &self.next {
                self.fresh[z] = r;
                self.filled[z] = true;
            }
        }
        // Smooth and bound.
        self.updates = self.updates.saturating_add(1);
        let n = self.updates;
        let (lo, hi) = (self.tuning.bound, 1.0 / self.tuning.bound);
        let (ema, cap) = (self.tuning.ema, self.tuning.cap);
        let warm = n <= self.tuning.warm_up;
        let weight = 1.0 / n as f32;
        for z in 0..zx * zy {
            let r = if self.filled[z] {
                self.fresh[z]
            } else {
                [1.0; 16]
            };
            for (rp, &e) in self.ratios[z].iter_mut().zip(&r) {
                let step = if warm {
                    (e - *rp) * weight
                } else {
                    (ema * (e - *rp)).clamp(-cap, cap)
                };
                // A NaN step keeps the ratio.
                let next = *rp + step;
                if next.is_finite() {
                    *rp = next.clamp(lo, hi);
                }
            }
        }
    }

    /// The ratios at absolute pixel edge coordinates `(x, y)`, by relative
    /// phase: bilinear between the zone centres, the edge zones held
    /// beyond them.
    pub fn ratio_at(&self, x: f32, y: f32) -> [f32; 16] {
        let (i0, i1, fx) = axis_at(&self.zones.centres_x, x);
        let (j0, j1, fy) = axis_at(&self.zones.centres_y, y);
        let zx = self.zones.zones.0 as usize;
        let at = |i: usize, j: usize| &self.ratios[j * zx + i];
        let (a, b, c, d) = (at(i0, j0), at(i1, j0), at(i0, j1), at(i1, j1));
        std::array::from_fn(|p| {
            let top = a[p] + (b[p] - a[p]) * fx;
            let bottom = c[p] + (d[p] - c[p]) * fx;
            top + (bottom - top) * fy
        })
    }

    /// The Q4.12 gains `4096 / R` at `(x, y)` by absolute phase
    /// `(x & 3) + 4·(y & 3)`.
    pub fn gains_at(&self, x: f32, y: f32) -> [u16; 16] {
        let r = self.ratio_at(x, y);
        let (cpx, cpy) = self.cell_phase;
        std::array::from_fn(|a| {
            let (ax, ay) = (a as u32 & 3, a as u32 >> 2);
            let p = (((ax + 4 - cpx) & 3) + 4 * ((ay + 4 - cpy) & 3)) as usize;
            gain_of(r[p])
        })
    }

    /// The field's planes on `grid`'s nodes, `[absolute phase][j][i]`, Q4.12,
    /// into `out` (cleared first).
    pub fn node_gains(&self, grid: &GainGrid, out: &mut Vec<u16>) {
        let (nx, ny) = (grid.nodes_x(), grid.nodes_y());
        let plane = (nx * ny) as usize;
        out.clear();
        out.resize(16 * plane, GAIN_ONE);
        let (w, h) = (grid.width() as f32, grid.height() as f32);
        for j in 0..ny {
            // Node j sits at edge coordinate j·H/(ny − 1)
            // ([`crate::tables::grid_position`]).
            let y = j as f32 * h / (ny - 1) as f32;
            for i in 0..nx {
                let x = i as f32 * w / (nx - 1) as f32;
                let g = self.gains_at(x, y);
                let at = (j * nx + i) as usize;
                for (a, &v) in g.iter().enumerate() {
                    out[a * plane + at] = v;
                }
            }
        }
    }

    /// Writes the field into `grid` (its shading kept, as grid `id`).
    pub fn apply(
        &self,
        grid: &mut GainGrid,
        id: u32,
        work: &mut Vec<u16>,
    ) -> Result<(), FieldError> {
        self.node_gains(grid, work);
        grid.set_field(id, work)?;
        Ok(())
    }
}

/// The CFA position of relative phase `p` (the cell phase is even).
fn cfa_of(p: usize) -> usize {
    (p & 1) + 2 * ((p >> 2) & 1)
}

/// The four relative phases of CFA position `c`.
fn phases_of(c: usize) -> [usize; 4] {
    let (x, y) = (c & 1, c >> 1);
    [
        x + 4 * y,
        x + 2 + 4 * y,
        x + 4 * (y + 2),
        x + 2 + 4 * (y + 2),
    ]
}

/// The slope of a level across `a`, here and `b` (each `(level, centre)`):
/// both sides when both exist, else the one side, else flat.
fn slope(a: Option<(f32, f32)>, b: Option<(f32, f32)>, (lz, here): (f32, f32)) -> f32 {
    match (a, b) {
        (Some((la, xa)), Some((lb, xb))) => (lb - la) / (xb - xa),
        (None, Some((lb, xb))) => (lb - lz) / (xb - here),
        (Some((la, xa)), None) => (lz - la) / (here - xa),
        (None, None) => 0.0,
    }
}

/// Q4.12 `4096 / r`, rounded.
pub fn gain_of(r: f32) -> u16 {
    let g = (f32::from(GAIN_ONE) / r).round();
    if g.is_finite() {
        g.clamp(1.0, f32::from(u16::MAX)) as u16
    } else {
        GAIN_ONE
    }
}

/// The two centres around `v` and the weight of the second, held at the
/// ends.
fn axis_at(centres: &[f32], v: f32) -> (usize, usize, f32) {
    let n = centres.len();
    if n < 2 || v <= centres[0] {
        return (0, 0, 0.0);
    }
    if v >= centres[n - 1] {
        return (n - 1, n - 1, 0.0);
    }
    let k = centres
        .partition_point(|&c| c <= v)
        .saturating_sub(1)
        .min(n - 2);
    let f = (v - centres[k]) / (centres[k + 1] - centres[k]);
    (k, k + 1, f)
}

/// The plan of a stream that measures the quad field: with statistics on
/// a layout with a quad cell, the passes front takes per-phase sums at
/// [`MAX_ZONES`] (else [`DEFAULT_ZONES`]). The sense front keeps the plain
/// plan: it refuses phase sums, and its 4x4 block, taking both positions of
/// each colour on each axis once, cancels the field by itself. Without
/// statistics or a quad cell, the plain plan.
pub fn stream_plan(
    layout: &RawLayout,
    request: &PlanRequest,
    sensor: &SensorConfig,
    has_map: bool,
) -> Result<Plan, PlanError> {
    let plain = plan(layout, request)?;
    if !sensor.stats || layout.quad().is_none() || plain.window.phase_sums {
        return Ok(plain);
    }
    if front_of(layout, &plain, sensor, has_map).0 == Front::Sense {
        return Ok(plain);
    }
    for zones in [MAX_ZONES, DEFAULT_ZONES] {
        let asked = PlanRequest {
            phase_sums: true,
            zones,
            ..*request
        };
        if let Ok(p) = plan(layout, &asked) {
            if front_of(layout, &p, sensor, has_map).0 == Front::Passes {
                return Ok(p);
            }
        }
    }
    Ok(plain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{ov08x40, Packing};

    fn tuning() -> QuadTuning {
        QuadTuning::new(8.0, 4, 0.25, 0.01, 0.75).unwrap()
    }

    /// A 16x12 zone grid over the OV08X40's full frame.
    fn field() -> QuadField {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let zones = ZoneGrid::new((0, 0), (1928, 1088), (16, 12)).unwrap();
        QuadField::new(&layout, zones, tuning(), 16.0).unwrap()
    }

    /// Zone sums of a scene `level(x, y, phase)` in DN above black, `n`
    /// samples per phase, at the zone centre.
    fn sums(f: &QuadField, level: impl Fn(f32, f32, usize) -> f32) -> Vec<PhaseZone> {
        let (zx, zy) = f.zones.zones;
        let n = 341u32;
        let mut out = Vec::new();
        for j in 0..zy as usize {
            for i in 0..zx as usize {
                let (x, y) = (f.zones.centres_x[i], f.zones.centres_y[j]);
                out.push(PhaseZone {
                    sums: std::array::from_fn(|p| {
                        let (dx, dy) = (offset(p & 3), offset(p >> 2));
                        (level(x + dx, y + dy, p) * 16.0 * n as f32).round() as i32
                    }),
                    quad_counts: [n; 4],
                });
            }
        }
        out
    }

    /// A smooth pattern of gains, `1 + a(x)·k(p)`, within ±12 %.
    fn pattern(x: f32, y: f32, p: usize) -> f32 {
        let k = [
            3.0, -1.0, -2.0, 1.0, 2.0, -3.0, 1.0, -1.0, -1.0, 2.0, 1.0, -2.0, -3.0, 1.0, 2.0, -1.0,
        ];
        let wave = 0.03 + 0.01 * (x / 900.0).sin() * (y / 700.0).cos();
        // The colour's 4 positions keep mean 1.
        let c = cfa_of(p);
        let mean: f32 = phases_of(c).iter().map(|&q| k[q]).sum::<f32>() / 4.0;
        1.0 + wave * (k[p] - mean)
    }

    #[test]
    fn tuning_values_are_bounded() {
        assert!(QuadTuning::new(0.0, 4, 0.25, 0.01, 0.75).is_err());
        assert!(QuadTuning::new(8.0, 0, 0.25, 0.01, 0.75).is_err());
        assert!(QuadTuning::new(8.0, 4, 0.0, 0.01, 0.75).is_err());
        assert!(QuadTuning::new(8.0, 4, 0.25, 0.5, 0.75).is_err());
        assert!(QuadTuning::new(8.0, 4, 0.25, 0.01, 1.0).is_err());
        assert!(QuadTuning::new(8.0, 4, 0.25, 0.01, f64::NAN).is_err());
    }

    #[test]
    fn zone_centres_follow_the_zone_rule() {
        let g = ZoneGrid::new((2, 0), (1926, 1088), (32, 24)).unwrap();
        for k in 0..32u32 {
            let qs: Vec<u32> = (0..1926).filter(|&q| q * 32 / 1926 == k).collect();
            let want = 2.0 + (qs[0] + qs[qs.len() - 1] + 1) as f32;
            assert_eq!(g.centres_x[k as usize], want, "zone {k}");
        }
        assert!(ZoneGrid::new((1, 0), (10, 10), (2, 2)).is_err());
        assert!(ZoneGrid::new((0, 0), (10, 10), (11, 2)).is_err());
    }

    #[test]
    fn a_neutral_field_gives_unity_gains() {
        let f = field();
        assert_eq!(f.gains_at(100.0, 2000.0), [GAIN_ONE; 16]);
        let mut grid = GainGrid::identity(1, 3856, 2176).unwrap();
        let before = grid.to_words();
        let mut work = Vec::new();
        f.apply(&mut grid, 1, &mut work).unwrap();
        assert_eq!(grid.to_words(), before);
    }

    /// A known pattern under a sloped scene is found: the ratios at the
    /// zone centres are within 0.3 % of it after one update.
    #[test]
    fn a_known_pattern_is_found() {
        let mut f = field();
        let scene = |x: f32, y: f32| 120.0 + 0.04 * x + 0.02 * y;
        let z = sums(&f, |x, y, p| scene(x, y) * pattern(x, y, p));
        f.update_from_zones(&z).unwrap();
        let (zx, zy) = f.zones.zones;
        let mut worst = 0.0f32;
        for j in 1..zy as usize - 1 {
            for i in 1..zx as usize - 1 {
                let (x, y) = (f.zones.centres_x[i], f.zones.centres_y[j]);
                for (p, r) in f.ratio_at(x, y).into_iter().enumerate() {
                    worst = worst.max((r - pattern(x, y, p)).abs());
                }
            }
        }
        assert!(worst < 0.003, "worst error {worst}");
    }

    /// A real texture of period 4 that fills the frame at ±50 % is not
    /// chased beyond the bound, and after the warm-up it moves at most
    /// `cap` per update.
    #[test]
    fn a_strong_period_four_texture_stays_bounded() {
        let mut f = field();
        let flat = sums(&f, |_, _, _| 200.0);
        for _ in 0..4 {
            f.update_from_zones(&flat).unwrap();
        }
        let texture = sums(&f, |_, _, p| 200.0 * if p & 3 < 2 { 1.5 } else { 0.5 });
        f.update_from_zones(&texture).unwrap();
        for r in f.ratios() {
            for &v in r {
                assert!((v - 1.0).abs() <= 0.01 + 1e-6, "moved {v} in one update");
            }
        }
        for _ in 0..400 {
            f.update_from_zones(&texture).unwrap();
        }
        for r in f.ratios() {
            for &v in r {
                assert!((0.75..=1.0 / 0.75 + 1e-6).contains(&v), "{v}");
            }
        }
        let g = f.gains_at(2000.0, 1000.0);
        assert!(g.iter().all(|&g| (3072..=5462).contains(&g)), "{g:?}");
    }

    /// Clipped or dark zones (no quad counted, or a colour under the floor)
    /// take their neighbours' estimate; a frame of them all stays neutral.
    #[test]
    fn saturated_and_dark_zones_are_filled() {
        let mut f = field();
        let mut z = sums(&f, |x, y, p| 150.0 * pattern(x, y, p));
        // Zone (5, 5) saturated: S4 counts no quad. Zone (6, 5): R dark.
        let zx = f.zones.zones.0 as usize;
        z[5 * zx + 5] = PhaseZone {
            sums: [0; 16],
            quad_counts: [0; 4],
        };
        for p in phases_of(1) {
            z[5 * zx + 6].sums[p] = 2 * 16 * 341;
        }
        f.update_from_zones(&z).unwrap();
        for i in [5usize, 6] {
            let (x, y) = (f.zones.centres_x[i], f.zones.centres_y[5]);
            for (p, r) in f.ratio_at(x, y).into_iter().enumerate() {
                assert!((r - pattern(x, y, p)).abs() < 0.01, "zone {i} phase {p}");
            }
        }
        let mut dark = field();
        let none = vec![
            PhaseZone {
                sums: [0; 16],
                quad_counts: [0; 4]
            };
            16 * 12
        ];
        dark.update_from_zones(&none).unwrap();
        assert!(dark.ratios().iter().all(|r| r == &[1.0; 16]));
    }

    /// The daemon's sizes: per-phase sums on the passes front at 32x24
    /// zones, the plain plan on the sense front.
    #[test]
    fn stream_plans_take_phase_sums_on_the_passes_front() {
        let sensor = SensorConfig::default();
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        for (w, h) in [(1280, 720), (1920, 1080), (3852, 2176)] {
            let p = stream_plan(&layout, &PlanRequest::new(w, h), &sensor, true).unwrap();
            let (front, _) = front_of(&layout, &p, &sensor, true);
            match front {
                Front::Passes => {
                    assert!(p.window.phase_sums, "{w}x{h}");
                    assert_eq!((p.window.zones_x, p.window.zones_y), MAX_ZONES, "{w}x{h}");
                }
                Front::Sense => assert!(!p.window.phase_sums, "{w}x{h}"),
            }
        }
        let off = SensorConfig {
            stats: false,
            ..SensorConfig::default()
        };
        let p = stream_plan(&layout, &PlanRequest::new(3852, 2176), &off, true).unwrap();
        assert!(!p.window.phase_sums);
    }
}
