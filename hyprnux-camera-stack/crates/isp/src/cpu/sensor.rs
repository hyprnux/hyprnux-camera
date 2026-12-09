//! The sensor domain on the CPU: S1 unpack and validity, S2 black, gain and
//! clip flags, S3 defect correction, S4 statistics. It is the bit-exact
//! reference the kernels are judged against (P1) and the runtime L2 lane's
//! first half, so it uses the kernels' arithmetic exactly: 32-bit integer
//! operations with the same rounding, the same tables, the same order of
//! independent steps.
//!
//! Per sample, with `pos = (x & 1) + 2·(y & 1)` and `g` the gain grid's value:
//!
//! - S1: the stored sample `r`; `corrupt = r & invalid_mask ≠ 0`; the value
//!   used is `m = r & valid_mask`, and a corrupt sample is forced to S3, so
//!   its masked value never reaches the output.
//! - S2: `pre = (m − black[pos]) · 2^(14 − depth)` (1/16 of a 10-bit DN),
//!   `v = ((pre · g + 2048) >> 12) + 1024`, clamped to 0..=65535 (the
//!   layout's lowest black, [`crate::layout::min_black`], keeps it below the
//!   top); clipped when `m ≥ white − margin`; static when the map has it
//!   (static correction on).
//! - S3: corrupt and static samples (the map: static and learned defects)
//!   are replaced without a test, on every row. Otherwise, with dynamic
//!   correction on and `y` in the frame's band ([`dpc_rows`]: one of
//!   [`crate::params::DPC_BANDS`], rotating with the frame index), the 8
//!   same-colour neighbours at distance `d` (2, or 1 for mono; reflected at
//!   the active area's edges) give the
//!   two largest `n1 ≥ n2`, the two smallest `m1 ≤ m2` and the middle mean
//!   `μ = (Σ − n1 − m1) / 6`; the threshold is the table's T at the
//!   pre-gain level `(μ − 1024)·4096 / g`, brought to the post-gain scale
//!   `(T·g + 2048) >> 12`; hot when `v > n2 + T`, cold when `v + T < m2`.
//!   A replaced sample takes the rounded mean of the pair (H, V, D1, D2)
//!   with the smallest difference whose taps are not forced (ties in that
//!   order), else the rounded mean of the non-forced neighbours, else of all
//!   eight; its clip flag becomes the taps'. S3 reads S2 values only, so its
//!   result does not depend on tiles or bands. A replaced value is also
//!   brought back before the gain ([`pre_of_replacement`]).
//! - S4, over the window's quads: zones, histogram, row profile, phase sums
//!   and counters as [`crate::stats`] lays them out; a quad with a corrupt
//!   sample is counted but not summed. The counters and the row profile
//!   take every quad; the zones, the histogram and the phase sums take the
//!   quads of every second pair of quad rows ([`sampled_row`]), half the
//!   window. Every statistic is taken before the gain, on `pre` (a replaced
//!   sample: [`pre_of_replacement`]): zone sums and the row profile of
//!   `pre`, zone maxima and the histogram of `max(pre, 0)`, the histogram
//!   binning `max(R, (Gr + Gb) >> 1, B) >> 4` (mono: the max of four);
//!   underflows count the window's samples with `pre < −PEDESTAL`.
//!
//! The frame is cut into row bands at even rows, one per worker of
//! `std::thread::scope`; a band runs in chunks of 32 rows, each recomputing
//! the S2 rows its S3 needs above and below, so S2's intermediate stays in
//! cache. Each band accumulates its own statistics in 64-bit integers; the
//! sums are merged and checked into 32-bit words after the joins.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::thread;

use serde::Serialize;

use super::plane::{flag, SensorPlane};
use super::unpack::{unpack_range, UnpackError};
use crate::layout::{cfa_position, Cfa, LayoutError, RawLayout, Rect};
use crate::params::{
    dpc_rows, FrameParams, SensorConfig, HISTOGRAM_SHIFT, MAX_LIST_CAPACITY, PEDESTAL,
};
use crate::plan::{Plan, StatsWindow};
use crate::stats::{signed_word, Counter, SlotHeader, SlotShape, StatsSlot, COUNTER_WORDS};
use crate::tables::{
    phase16, DefectMap, DefectThresholds, GainGrid, HistogramBins, HISTOGRAM_BINS,
};

/// Detection kinds in the defect list's top bits.
pub const KIND_HOT: u32 = 0;
pub const KIND_COLD: u32 = 1;

/// Everything one frame's sensor domain reads.
#[derive(Debug, Clone, Copy)]
pub struct SensorInput<'a> {
    pub layout: &'a RawLayout,
    /// The raw frame, at least `stride × height` bytes.
    pub frame: &'a [u8],
    pub plan: &'a Plan,
    pub grid: &'a GainGrid,
    pub thresholds: &'a DefectThresholds,
    pub bins: &'a HistogramBins,
    pub static_map: Option<&'a DefectMap>,
    pub config: &'a SensorConfig,
    pub frame_params: &'a FrameParams,
    /// The band count the slot records (the GPU pass's, for comparison).
    pub slot_bands: u32,
}

/// The bounded list of dynamic detections: `x | y << 15 | kind << 30`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DefectList {
    capacity: u32,
    entries: Vec<u32>,
    dropped: u32,
}

impl DefectList {
    pub fn encode(x: u32, y: u32, kind: u32) -> u32 {
        (x & 0x7FFF) | ((y & 0x7FFF) << 15) | (kind << 30)
    }

    /// `(x, y, kind)`.
    pub fn decode(entry: u32) -> (u32, u32, u32) {
        (entry & 0x7FFF, (entry >> 15) & 0x7FFF, entry >> 30)
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// The entries in the order written (the GPU's order differs).
    pub fn entries(&self) -> &[u32] {
        &self.entries
    }

    /// Detections beyond the capacity.
    pub fn dropped(&self) -> u32 {
        self.dropped
    }

    /// The entries sorted: the form a GPU list is compared in, valid when
    /// neither list dropped any.
    pub fn sorted(&self) -> Vec<u32> {
        let mut s = self.entries.clone();
        s.sort_unstable();
        s
    }
}

/// One frame's sensor-domain result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SensorFrame {
    pub plane: SensorPlane,
    /// `None` when statistics are off for the stream or skipped this frame.
    pub stats: Option<StatsSlot>,
    pub defects: DefectList,
    /// Corrupt samples above the configured fraction of the window.
    pub corrupt: bool,
    /// The 16 counters (also in the slot when there is one).
    pub counters: [u32; COUNTER_WORDS],
    /// Row bands the frame was cut into.
    pub bands: usize,
}

impl SensorFrame {
    pub fn counter(&self, c: Counter) -> u32 {
        self.counters[c.index()]
    }
}

/// A frame the sensor domain cannot process.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SensorError {
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error(transparent)]
    Unpack(#[from] UnpackError),
    #[error("the gain grid spans {grid:?}, the frame is {frame:?}")]
    GridSize { grid: (u32, u32), frame: (u32, u32) },
    #[error("the static map is {map:?}, the frame is {frame:?}")]
    MapSize { map: (u32, u32), frame: (u32, u32) },
    #[error("the plan's sensor rectangle {0:?} is not inside the active area")]
    PlanOutsideActive(Rect),
    #[error("list capacity {0} is outside 1..={MAX_LIST_CAPACITY}")]
    ListCapacity(u32),
    #[error("a statistics {0} does not fit its 32-bit word")]
    StatsOverflow(&'static str),
    #[error("a band worker panicked")]
    WorkerPanicked,
}

/// What every band shares.
struct Ctx<'a> {
    input: &'a SensorInput<'a>,
    /// The gain grid's (cell, weight) per absolute column.
    columns: Vec<(u32, u32)>,
    rect: Rect,
    active: Rect,
    /// Columns S2 computes: the rectangle widened by `d`, inside the area.
    s2_cols: Range<u32>,
    d: u32,
    black: [i32; 4],
    shift: u32,
    valid_mask: u16,
    invalid_mask: u16,
    clip_threshold: u16,
    static_map: Option<&'a DefectMap>,
    dynamic: bool,
    /// The rows of the frame's dynamic test.
    dpc_rows: Range<u32>,
    window: StatsWindow,
    cfa: Cfa,
    cell_phase: (u32, u32),
}

#[derive(Debug, Clone, Copy, Default)]
struct ZoneAcc {
    sums: [i64; 4],
    valid: u64,
    clipped: u64,
    max: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct PhaseAcc {
    sums: [i64; 16],
    counts: [u64; 4],
}

/// One band's statistics.
struct BandOut {
    counters: [u64; COUNTER_WORDS],
    zones: Vec<ZoneAcc>,
    histogram: [u64; HISTOGRAM_BINS as usize],
    rows: Vec<i64>,
    phase: Vec<PhaseAcc>,
    detections: Vec<u32>,
}

impl BandOut {
    fn new(w: &StatsWindow) -> BandOut {
        let zones = w.zones() as usize;
        BandOut {
            counters: [0; COUNTER_WORDS],
            zones: vec![ZoneAcc::default(); zones],
            histogram: [0; HISTOGRAM_BINS as usize],
            rows: vec![0; w.row_pairs() as usize],
            phase: vec![PhaseAcc::default(); if w.phase_sums { zones } else { 0 }],
            detections: Vec::new(),
        }
    }
}

/// Rows per S2 chunk. S2's intermediate (5 B per sample: value, flags,
/// gain) for 32 rows plus halo stays in a core's cache (about 0.6 MB at full
/// width) instead of making a band-sized round trip through memory; the
/// halo rows recomputed per chunk cost 2d/32 more S2 work.
const CHUNK_ROWS: u32 = 32;

/// The S2 rows of one chunk.
struct S2Rows {
    rows: Range<u32>,
    cols: Range<u32>,
    values: Vec<u16>,
    flags: Vec<u8>,
    gains: Vec<u16>,
    /// The level above black before the gain, `(m − black)·2^shift`.
    pre: Vec<i16>,
}

/// A value S3 replaced, brought back before the gain (the design's D5):
/// with `q = v_sub − 1024`, `(q·4096 ± g/2) / g` rounded half away from
/// zero, clamped to the levels the sensor can give,
/// `−black·2^shift ..= (2^depth − 1 − black)·2^shift`. S2 of the result
/// differs from `v_sub` by at most ⌈g / 8192⌉ (1/16 DN).
pub fn pre_of_replacement(v_sub: u32, g: u32, black: i32, shift: u32, valid_mask: u16) -> i32 {
    let q = v_sub as i32 - PEDESTAL as i32;
    // |q| < 2^16 and 4096 = 2^12: the numerator fits i32.
    let p = (q * 4096 + q.signum() * (g >> 1) as i32) / g as i32;
    p.clamp(-black << shift, (i32::from(valid_mask) - black) << shift)
}

impl S2Rows {
    fn at(&self, x: u32, y: u32) -> usize {
        (y - self.rows.start) as usize * self.cols.len() + (x - self.cols.start) as usize
    }
}

impl Ctx<'_> {
    fn s2(&self, rows: Range<u32>) -> Result<S2Rows, SensorError> {
        let input = self.input;
        let layout = input.layout;
        let cols = self.s2_cols.clone();
        let n = cols.len() * rows.len();
        let mut out = S2Rows {
            rows: rows.clone(),
            cols: cols.clone(),
            values: Vec::with_capacity(n),
            flags: Vec::with_capacity(n),
            gains: Vec::with_capacity(n),
            pre: Vec::with_capacity(n),
        };
        let stride = layout.stride() as usize;
        let mut raw = vec![0u16; cols.len()];
        for y in rows {
            let start = y as usize * stride;
            let line =
                input
                    .frame
                    .get(start..start + stride)
                    .ok_or(LayoutError::BufferTooSmall {
                        size: input.frame.len() as u64,
                        needed: layout.frame_bytes(),
                    })?;
            unpack_range(layout.packing(), line, cols.start, &mut raw)?;
            let gy = input.grid.row(y);
            for (x, &r) in cols.clone().zip(&raw) {
                let pos = cfa_position(x, y);
                let mut f = 0u8;
                if r & self.invalid_mask != 0 {
                    f |= flag::CORRUPT;
                }
                let m = r & self.valid_mask;
                if m >= self.clip_threshold {
                    f |= flag::CLIPPED;
                }
                if self.static_map.is_some_and(|map| map.get(x, y)) {
                    f |= flag::STATIC;
                }
                let g = input
                    .grid
                    .gain_at(phase16(x, y), self.columns[x as usize], gy);
                // |pre| ≤ 16 383 and g ≤ 17 203: the product fits i32.
                let pre = (i32::from(m) - self.black[pos]) * (1 << self.shift);
                let v = ((pre * g as i32 + 2048) >> 12) + PEDESTAL as i32;
                out.values.push(v.clamp(0, i32::from(u16::MAX)) as u16);
                out.flags.push(f);
                out.gains.push(g as u16);
                out.pre.push(pre as i16);
            }
        }
        Ok(out)
    }

    /// The neighbour coordinate `c ∓ d` or `c ± d`, reflected inside `lo..hi`.
    fn reflect(&self, c: u32, lo: u32, hi: u32, up: bool) -> u32 {
        let d = self.d;
        if up {
            if c + d < hi {
                c + d
            } else {
                c - d
            }
        } else if c >= lo + d {
            c - d
        } else {
            c + d
        }
    }

    /// S3 at one sample: the corrected value, flags and pre-gain level.
    fn s3(&self, s2: &S2Rows, x: u32, y: u32) -> (u16, u8, i16) {
        let i = s2.at(x, y);
        let (v, f, g) = (s2.values[i], s2.flags[i], u32::from(s2.gains[i]));
        let a = self.active;
        let xm = self.reflect(x, a.x, a.right(), false);
        let xp = self.reflect(x, a.x, a.right(), true);
        let ym = self.reflect(y, a.y, a.bottom(), false);
        let yp = self.reflect(y, a.y, a.bottom(), true);
        // H pair, V pair, D1 pair, D2 pair.
        let coords = [
            (xm, y),
            (xp, y),
            (x, ym),
            (x, yp),
            (xm, ym),
            (xp, yp),
            (xp, ym),
            (xm, yp),
        ];
        let n = coords.map(|(cx, cy)| {
            let j = s2.at(cx, cy);
            (u32::from(s2.values[j]), s2.flags[j])
        });
        let sum: u32 = n.iter().map(|&(nv, _)| nv).sum();
        let forced = f & flag::FORCED != 0;
        let mut detected = 0u8;
        if !forced && self.dynamic && self.dpc_rows.contains(&y) {
            // The two largest and two smallest, as a sort would give them.
            let (mut n1, mut n2, mut m1, mut m2) = (0, 0, u32::MAX, u32::MAX);
            for &(nv, _) in &n {
                if nv > n1 {
                    n2 = n1;
                    n1 = nv;
                } else if nv > n2 {
                    n2 = nv;
                }
                if nv < m1 {
                    m2 = m1;
                    m1 = nv;
                } else if nv < m2 {
                    m2 = nv;
                }
            }
            let mu = (sum - n1 - m1) / 6;
            // μ ≤ 65 535 and g ≥ 1024: the level and the threshold fit u32.
            let level = (mu.saturating_sub(PEDESTAL) * 4096) / g;
            let t = (self.input.thresholds.threshold(level) * g + 2048) >> 12;
            let v = u32::from(v);
            if v > n2 + t {
                detected = flag::HOT;
            } else if v + t < m2 {
                detected = flag::COLD;
            }
        }
        if !forced && detected == 0 {
            return (v, f, s2.pre[i]);
        }
        let mut best: Option<(u32, u32, u8)> = None;
        for &[(va, fa), (vb, fb)] in n.as_chunks::<2>().0 {
            if (fa | fb) & flag::FORCED != 0 {
                continue;
            }
            let diff = va.abs_diff(vb);
            if best.is_none_or(|(d, _, _)| diff < d) {
                best = Some((diff, (va + vb + 1) >> 1, (fa | fb) & flag::CLIPPED));
            }
        }
        let (value, clipped) = match best {
            Some((_, value, clipped)) => (value, clipped),
            None => {
                let free: Vec<&(u32, u8)> =
                    n.iter().filter(|(_, nf)| nf & flag::FORCED == 0).collect();
                let pool: Vec<&(u32, u8)> = if free.is_empty() {
                    n.iter().collect()
                } else {
                    free
                };
                let count = pool.len() as u32;
                let total: u32 = pool.iter().map(|(nv, _)| nv).sum();
                let clipped = pool
                    .iter()
                    .fold(0, |acc, (_, nf)| acc | (nf & flag::CLIPPED));
                ((total + count / 2) / count, clipped)
            }
        };
        let black = self.black[cfa_position(x, y)];
        let pre = pre_of_replacement(value, g, black, self.shift, self.valid_mask);
        (
            value as u16,
            (f & !flag::CLIPPED) | clipped | detected,
            pre as i16,
        )
    }

    /// One band, in chunks of [`CHUNK_ROWS`] rows cut at even rows: S2 over
    /// the chunk and its `d` rows of halo, S3 into the plane, S4 into the
    /// band's sums.
    fn band(
        &self,
        rows: Range<u32>,
        values: &mut [u16],
        flags: &mut [u8],
    ) -> Result<BandOut, SensorError> {
        let a = self.active;
        let r = self.rect;
        let width = r.width as usize;
        let mut out = BandOut::new(&self.window);
        let mut pre = vec![0i16; CHUNK_ROWS as usize * width];
        let mut start = rows.start;
        while start < rows.end {
            let end = ((start + CHUNK_ROWS) & !1).min(rows.end);
            let s2 =
                self.s2(start.saturating_sub(self.d).max(a.y)..(end + self.d).min(a.bottom()))?;
            let span = (start - rows.start) as usize * width..(end - rows.start) as usize * width;
            let (chunk_values, chunk_flags) = (&mut values[span.clone()], &mut flags[span]);
            for y in start..end {
                let row = (y - start) as usize * width;
                for (k, x) in (r.x..r.right()).enumerate() {
                    let (v, f, p) = self.s3(&s2, x, y);
                    chunk_values[row + k] = v;
                    chunk_flags[row + k] = f;
                    pre[row + k] = p;
                }
            }
            self.s4(&mut out, &(start..end), &pre, chunk_flags);
            start = end;
        }
        Ok(out)
    }

    /// S4 over the window quads of `rows`, whose pre-gain levels and plane
    /// flags are `pre` and `flags`, added to `out`.
    fn s4(&self, out: &mut BandOut, rows: &Range<u32>, pre: &[i16], flags: &[u8]) {
        let w = self.window;
        let wr = w.rect;
        let y0 = wr.y.max(rows.start);
        let y1 = wr.bottom().min(rows.end);
        let r = self.rect;
        let mono = self.cfa.is_mono();
        let (cpx, cpy) = self.cell_phase;
        let bins = self.input.bins;
        let at = |x: u32, y: u32| (y - rows.start) as usize * r.width as usize + (x - r.x) as usize;
        for qy in (y0..y1).step_by(2) {
            let qrow = (qy - wr.y) / 2;
            let zy = w.zone_y(qrow);
            for qx in (wr.x..wr.right()).step_by(2) {
                let qcol = (qx - wr.x) / 2;
                let z = (zy * w.zones_x + w.zone_x(qcol)) as usize;
                let coords = [(qx, qy), (qx + 1, qy), (qx, qy + 1), (qx + 1, qy + 1)];
                let samples = coords.map(|(x, y)| {
                    let i = at(x, y);
                    (x, y, i32::from(pre[i]), flags[i])
                });
                let c = &mut out.counters;
                c[Counter::Quads.index()] += 1;
                let mut corrupt = 0;
                for &(x, y, s, f) in &samples {
                    corrupt += u64::from(f & flag::CORRUPT != 0);
                    c[Counter::Static.index()] += u64::from(f & flag::STATIC != 0);
                    c[Counter::Underflows.index()] += u64::from(s < -(PEDESTAL as i32));
                    if f & flag::HOT != 0 {
                        c[Counter::Hot.index()] += 1;
                        out.detections.push(DefectList::encode(x, y, KIND_HOT));
                    }
                    if f & flag::COLD != 0 {
                        c[Counter::Cold.index()] += 1;
                        out.detections.push(DefectList::encode(x, y, KIND_COLD));
                    }
                }
                c[Counter::Corrupt.index()] += corrupt;
                if corrupt > 0 {
                    continue;
                }
                c[Counter::ValidQuads.index()] += 1;
                let mut clipped_any = false;
                let mut row_sum = 0i64;
                for &(x, y, s, f) in &samples {
                    let ch = self.cfa.stats_index(cfa_position(x, y));
                    if f & flag::CLIPPED != 0 {
                        clipped_any = true;
                        c[Counter::clipped(ch).index()] += 1;
                    }
                    if mono || ch == 1 || ch == 2 {
                        row_sum += i64::from(s);
                    }
                }
                out.rows[qrow as usize] += row_sum;
                if !sampled_row(qy, cpy) {
                    continue;
                }
                let zone = &mut out.zones[z];
                zone.valid += 1;
                zone.clipped += u64::from(clipped_any);
                let mut level4 = [0u32; 4];
                for &(x, y, s, _) in &samples {
                    let ch = self.cfa.stats_index(cfa_position(x, y));
                    zone.sums[ch] += i64::from(s);
                    zone.max = zone.max.max(s.max(0) as u32);
                    level4[ch] = s.max(0) as u32;
                }
                let level = if mono {
                    level4.iter().copied().max().unwrap_or(0)
                } else {
                    level4[0].max((level4[1] + level4[2]) >> 1).max(level4[3])
                };
                out.histogram[bins.bin(level >> HISTOGRAM_SHIFT) as usize] += 1;
                if w.phase_sums && !clipped_any {
                    let p = &mut out.phase[z];
                    for &(x, y, s, _) in &samples {
                        let rel = phase16(x + 4 - cpx, y + 4 - cpy);
                        p.sums[rel] += i64::from(s);
                    }
                    let quad_phase = (((qx + 4 - cpx) & 3) >> 1) + 2 * (((qy + 4 - cpy) & 3) >> 1);
                    p.counts[quad_phase as usize] += 1;
                }
            }
        }
    }
}

/// Whether the zones, histogram and phase sums take the quads of quad row
/// `qy` (even): sensor rows 0-3 of each 8, counted from the 4-cell motif's
/// row phase `cpy` (0 without one), so every kept group of rows holds the
/// four phases of the cell. The kernel's `sampled_row` is the same test.
pub fn sampled_row(qy: u32, cpy: u32) -> bool {
    (qy + 8 - cpy) & 4 == 0
}

/// The row bands: `n` near-equal parts of the rectangle, cut at even rows.
fn band_rows(rect: Rect, n: usize) -> Vec<Range<u32>> {
    let (y0, y1) = (rect.y, rect.bottom());
    let mut cuts = vec![y0];
    for b in 1..n as u64 {
        let cut = (y0 + (u64::from(rect.height) * b / n as u64) as u32) & !1;
        if cuts.last().is_some_and(|&last| cut > last) && cut < y1 {
            cuts.push(cut);
        }
    }
    cuts.push(y1);
    cuts.windows(2).map(|c| c[0]..c[1]).collect()
}

fn fit_u32(v: u64, what: &'static str) -> Result<u32, SensorError> {
    u32::try_from(v).map_err(|_| SensorError::StatsOverflow(what))
}

fn fit_i32(v: i64, what: &'static str) -> Result<u32, SensorError> {
    i32::try_from(v)
        .map(signed_word)
        .map_err(|_| SensorError::StatsOverflow(what))
}

/// Runs S1-S4 over the plan's sensor rectangle in up to `threads` row bands.
pub fn run_sensor_domain(
    input: &SensorInput<'_>,
    threads: NonZeroUsize,
) -> Result<SensorFrame, SensorError> {
    let layout = input.layout;
    layout.check_buffer(input.frame.len() as u64)?;
    let frame_size = (layout.width(), layout.height());
    let grid_size = (input.grid.width(), input.grid.height());
    if grid_size != frame_size {
        return Err(SensorError::GridSize {
            grid: grid_size,
            frame: frame_size,
        });
    }
    if let Some(map) = input.static_map {
        if (map.width(), map.height()) != frame_size {
            return Err(SensorError::MapSize {
                map: (map.width(), map.height()),
                frame: frame_size,
            });
        }
    }
    let config = input.config;
    if !(1..=MAX_LIST_CAPACITY).contains(&config.list_capacity) {
        return Err(SensorError::ListCapacity(config.list_capacity));
    }
    let plan = input.plan;
    let rect = plan.sensor_rect;
    let active = layout.active();
    if !active.contains_rect(&rect) {
        return Err(SensorError::PlanOutsideActive(rect));
    }
    let d = plan.tiles.dpc_halo;
    let ctx = Ctx {
        input,
        columns: input.grid.columns(),
        rect,
        active,
        s2_cols: rect.x.saturating_sub(d).max(active.x)..(rect.right() + d).min(active.right()),
        d,
        black: layout.black().map(i32::from),
        shift: layout.sample_shift(),
        valid_mask: layout.valid_mask(),
        invalid_mask: layout.invalid_mask(),
        clip_threshold: layout.clip_threshold(),
        static_map: input.static_map.filter(|_| config.dpc_static),
        dynamic: config.dpc_dynamic,
        dpc_rows: dpc_rows(rect, input.frame_params.frame_index),
        window: plan.window,
        cfa: layout.cfa(),
        cell_phase: layout.quad().map_or((0, 0), |q| q.cell_phase),
    };
    let bands = band_rows(rect, threads.get().min((rect.height as usize / 2).max(1)));
    let mut plane = SensorPlane::new(rect);
    let (mut values, mut flags) = plane.parts_mut();
    let mut work = Vec::with_capacity(bands.len());
    for rows in &bands {
        let n = rows.len() * rect.width as usize;
        let (v, rest_v) = std::mem::take(&mut values).split_at_mut(n);
        let (f, rest_f) = std::mem::take(&mut flags).split_at_mut(n);
        values = rest_v;
        flags = rest_f;
        work.push((rows.clone(), v, f));
    }
    let results: Vec<Result<BandOut, SensorError>> = if work.len() == 1 {
        work.into_iter()
            .map(|(rows, v, f)| ctx.band(rows, v, f))
            .collect()
    } else {
        let ctx = &ctx;
        thread::scope(|scope| {
            let handles: Vec<_> = work
                .into_iter()
                .map(|(rows, v, f)| scope.spawn(move || ctx.band(rows, v, f)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or(Err(SensorError::WorkerPanicked)))
                .collect()
        })
    };
    let mut merged: Option<BandOut> = None;
    for band in results {
        let band = band?;
        merged = Some(match merged {
            None => band,
            Some(mut m) => {
                for (a, b) in m.counters.iter_mut().zip(band.counters) {
                    *a += b;
                }
                for (a, b) in m.zones.iter_mut().zip(&band.zones) {
                    for (s, t) in a.sums.iter_mut().zip(b.sums) {
                        *s += t;
                    }
                    a.valid += b.valid;
                    a.clipped += b.clipped;
                    a.max = a.max.max(b.max);
                }
                for (a, b) in m.histogram.iter_mut().zip(band.histogram) {
                    *a += b;
                }
                for (a, b) in m.rows.iter_mut().zip(&band.rows) {
                    *a += b;
                }
                for (a, b) in m.phase.iter_mut().zip(&band.phase) {
                    for (s, t) in a.sums.iter_mut().zip(b.sums) {
                        *s += t;
                    }
                    for (s, t) in a.counts.iter_mut().zip(b.counts) {
                        *s += t;
                    }
                }
                m.detections.extend_from_slice(&band.detections);
                m
            }
        });
    }
    let Some(mut acc) = merged else {
        return Err(SensorError::WorkerPanicked);
    };
    let total = acc.detections.len() as u64;
    let capacity = config.list_capacity as usize;
    let dropped = acc.detections.len().saturating_sub(capacity);
    acc.detections.truncate(capacity);
    acc.counters[Counter::Listed.index()] = acc.detections.len() as u64;
    acc.counters[Counter::ListDropped.index()] = total - acc.detections.len() as u64;
    let mut counters = [0u32; COUNTER_WORDS];
    for (c, &v) in counters.iter_mut().zip(&acc.counters) {
        *c = fit_u32(v, "counter")?;
    }
    let samples = 4 * u64::from(counters[Counter::Quads.index()]);
    let corrupt = u64::from(counters[Counter::Corrupt.index()]) * 1_000_000
        > u64::from(config.corrupt_ppm) * samples;
    let frame_params = input.frame_params;
    let stats = if config.stats && !frame_params.stats_skipped {
        let mut slot = StatsSlot::new(
            SlotShape::from_window(&plan.window),
            &SlotHeader {
                frame_index: frame_params.frame_index,
                timestamp_ns: frame_params.timestamp_ns,
                window: plan.window.rect,
                gain_grid_id: input.grid.id(),
            },
        );
        slot.counters_mut().copy_from_slice(&counters);
        for (z, zone) in acc.zones.iter().enumerate() {
            let words = slot.zone_mut(z);
            for (w, &s) in words.iter_mut().zip(&zone.sums) {
                *w = fit_i32(s, "zone sum")?;
            }
            words[4] = fit_u32(zone.valid, "zone count")?;
            words[5] = fit_u32(zone.clipped, "zone count")?;
            words[6] = zone.max;
        }
        for (w, &h) in slot.histogram_mut().iter_mut().zip(&acc.histogram) {
            *w = fit_u32(h, "histogram bin")?;
        }
        for (w, &r) in slot.rows_mut().iter_mut().zip(&acc.rows) {
            *w = fit_i32(r, "row-profile sum")?;
        }
        for (z, p) in acc.phase.iter().enumerate() {
            let words = slot.phase_mut(z);
            for (w, &s) in words.iter_mut().zip(&p.sums) {
                *w = fit_i32(s, "phase sum")?;
            }
            for (w, &c) in words.iter_mut().skip(16).zip(&p.counts) {
                *w = fit_u32(c, "quad-phase count")?;
            }
        }
        slot.finalize(
            config.corrupt_ppm,
            input.slot_bands,
            frame_params.temporal_reset,
            false,
        );
        Some(slot)
    } else {
        None
    };
    Ok(SensorFrame {
        plane,
        stats,
        defects: DefectList {
            capacity: config.list_capacity,
            entries: acc.detections,
            dropped: dropped as u32,
        },
        corrupt,
        counters,
        bands: bands.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bands_cut_at_even_rows() {
        let rect = Rect {
            x: 0,
            y: 3,
            width: 8,
            height: 21,
        };
        let bands = band_rows(rect, 4);
        assert_eq!(bands.first().unwrap().start, 3);
        assert_eq!(bands.last().unwrap().end, 24);
        assert!(bands.iter().skip(1).all(|b| b.start % 2 == 0));
        assert!(bands.windows(2).all(|b| b[0].end == b[1].start));
        assert_eq!(band_rows(rect, 1), vec![3..24]);
    }

    /// D5: S2 of a replacement brought back before the gain is the
    /// replacement within ⌈g / 8192⌉, rounding is half away from zero, and
    /// the level stays inside what the sensor can give.
    #[test]
    fn a_replacement_comes_back_before_the_gain_within_the_bound() {
        let s2 = |p: i32, g: u32| ((p * g as i32 + 2048) >> 12) + PEDESTAL as i32;
        for g in [
            1024u32,
            4096,
            5000,
            8191,
            8192,
            12_345,
            crate::tables::GAIN_MAX.into(),
        ] {
            let bound = g.div_ceil(8192) as i32;
            for black in [64i32, 256] {
                let top = (1023 - black) << 4;
                for v in (0..=s2(top, g) as u32).step_by(7) {
                    let p = pre_of_replacement(v, g, black, 4, 1023);
                    assert!((-black << 4..=top).contains(&p));
                    if p > -black << 4 && p < top {
                        assert!((s2(p, g) - v as i32).abs() <= bound, "g {g} v {v} p {p}");
                    }
                }
            }
        }
        assert_eq!(pre_of_replacement(1024 + 1, 8192, 64, 4, 1023), 1);
        assert_eq!(pre_of_replacement(1024 - 1, 8192, 64, 4, 1023), -1);
        assert_eq!(pre_of_replacement(1024 + 3, 8192, 64, 4, 1023), 2);
        assert_eq!(pre_of_replacement(0, 4096, 64, 4, 1023), -1024);
        assert_eq!(
            pre_of_replacement(65_535, 4096, 64, 4, 1023),
            (1023 - 64) << 4
        );
    }

    #[test]
    fn list_entries_round_trip() {
        let e = DefectList::encode(3855, 2175, KIND_COLD);
        assert_eq!(DefectList::decode(e), (3855, 2175, KIND_COLD));
    }
}
