//! The per-stream tables, computed once on the CPU at stream start and shared
//! by the kernels and the CPU reference, so both read the same numbers.
//!
//! - [`AxisTable`]: the separable tap tables of `isp_reduce`. Per output
//!   column (or row) and per sensor parity, the first tap, the tap count,
//!   the weight total and the integer weights; taps of one parity lie 2
//!   apart. A 2D weight is the product of a column and a row weight, so the
//!   reduction costs one table read per axis instead of one per tap.
//! - [`GainGrid`]: the one combined S2 gain, the 16-phase 4-cell motif times
//!   lens shading, as 16 planes of Q4.12 nodes interpolated per pixel in
//!   exact integers on absolute sensor coordinates. The grid keeps its two
//!   factors (the motif by absolute phase, the four shading planes), which
//!   reduce at load reads apart; the combined nodes are derived from them.
//! - [`HistogramBins`]: the 1024-entry table from a 10-bit-scale value to its
//!   histogram bin (linear 4 DN, or square-root spacing).
//! - [`NoiseModel`]: Poisson-Gauss parameters per sensor gain, with the
//!   block-variance factors of the 4-cell correlation.
//! - [`DefectThresholds`]: T(μ) = k·σ(μ) + t₀ of the dynamic defect test, as
//!   a 256-entry integer table over the pre-gain level.
//! - [`DefectMap`]: the static defect bitmap, 1 bit per mode pixel.

use std::ops::Range;

use serde::Serialize;

use crate::cpu::sensor::DefectList;
use crate::ratio::Ratio;

/// Words before the weights in each [`AxisTable`] entry: first tap, count,
/// weight total.
pub const ENTRY_HEADER: usize = 3;
/// Q4.12 unity gain.
pub const GAIN_ONE: u16 = 4096;
/// Q12 one: a fold entry's weights and a parity's share each sum to it.
pub const Q12_ONE: u32 = 4096;
/// Words before the weights in each [`FoldAxis`] entry: `word0`, `word1`.
pub const FOLD_HEADER: usize = 2;
/// The lowest node gain: 0.25.
pub const GAIN_MIN: u16 = 1024;
/// The highest combined gain: 4.20 in Q4.12 (17 203 / 4096 = 4.1999).
pub const GAIN_MAX: u16 = 17_203;
/// The largest ratio between adjacent shading nodes, as `num / den`: 1.25.
/// Reduce at load takes the shading at a footprint's centroid, whose error
/// grows with the gradient (design: reduce at load, D8).
pub const SHADING_STEP: (u32, u32) = (5, 4);
/// The default shading grid: 33 x 19 nodes.
pub const DEFAULT_GRID_NODES: (u32, u32) = (33, 19);
/// Q8 interpolation weights: 256 = 1.
pub const GRID_WEIGHT_ONE: u32 = 256;
/// Entries of the histogram bin table: one per 10-bit-scale DN.
pub const BIN_TABLE_ENTRIES: usize = 1024;
/// Bins of the histogram.
pub const HISTOGRAM_BINS: u32 = 256;
/// Entries of the defect threshold table: one per 4 DN of pre-gain level.
pub const THRESHOLD_ENTRIES: usize = 256;
/// The threshold index is the pre-gain level in 1/16 DN shifted by this.
pub const THRESHOLD_SHIFT: u32 = 6;

/// A table the kernels cannot use.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TableError {
    #[error("a block table needs an area of at least 4 sensor px, not {lo}..{hi}")]
    BlockArea { lo: u32, hi: u32 },
    #[error("output {output} parity {parity} has no tap")]
    EmptyParity { output: u32, parity: u32 },
    #[error("a tap or weight of output {0} is outside the 32-bit range")]
    Range(u32),
    #[error("a gain grid of {nx}x{ny} nodes is outside 2..=64 per axis, or over a {width}x{height} mode")]
    GridShape {
        nx: u32,
        ny: u32,
        width: u32,
        height: u32,
    },
    #[error("a gain grid holds {got} nodes where {needed} are needed")]
    GridLength { got: usize, needed: usize },
    #[error("node gain {0} is outside {GAIN_MIN}..={GAIN_MAX} (Q4.12)")]
    Gain(u32),
    #[error("cell phase {0:?} is not 0 or 2 per axis")]
    CellPhase((u32, u32)),
    #[error("the largest motif gain {motif} times the largest shading gain {shading} exceeds {GAIN_MAX} (Q4.12)")]
    MotifShading { motif: u16, shading: u16 },
    #[error("shading plane {plane} steps by more than 1.25 between node {from:?} and node {to:?}")]
    ShadingStep {
        plane: usize,
        from: (u32, u32),
        to: (u32, u32),
    },
    #[error("fold entry of output {output} parity {parity}: {what}")]
    Fold {
        output: u32,
        parity: u32,
        what: &'static str,
    },
    #[error("a noise model needs entries at strictly increasing gains with a > 0, b ≥ 0, factors ≥ 1, all finite")]
    Noise,
    #[error("the threshold margin k and floor t0 must be finite and non-negative")]
    Threshold,
    #[error("pixel ({x}, {y}) is outside the {width}x{height} defect map")]
    MapPoint {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
}

/// One entry of an [`AxisTable`]: the taps of one output on one parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TapEntry<'a> {
    /// The first tap, an absolute sensor coordinate of this parity.
    pub first: u32,
    /// Taps at `first + 2j` for `j < count`.
    pub count: u32,
    /// The sum of the weights.
    pub total: u32,
    pub weights: &'a [u32],
}

/// A separable tap table along one axis, flattened for the kernels: entry
/// `(output, parity)` starts at word `(2·output + parity) · entry_words`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AxisTable {
    outputs: u32,
    max_taps: u32,
    words: Vec<u32>,
}

/// The largest even integer at or below `v`.
fn floor_even(v: Ratio) -> i128 {
    2 * (v * Ratio::HALF).floor()
}

fn to_u32(v: i128, output: u32) -> Result<u32, TableError> {
    u32::try_from(v).map_err(|_| TableError::Range(output))
}

impl AxisTable {
    fn from_entries(outputs: u32, entries: Vec<(u32, Vec<u32>)>) -> AxisTable {
        let max_taps = entries
            .iter()
            .map(|(_, w)| w.len() as u32)
            .max()
            .unwrap_or(0);
        let stride = ENTRY_HEADER + max_taps as usize;
        let mut words = Vec::with_capacity(entries.len() * stride);
        for (first, weights) in entries {
            words.push(first);
            words.push(weights.len() as u32);
            words.push(weights.iter().sum());
            words.extend_from_slice(&weights);
            words.resize(words.len() + max_taps as usize - weights.len(), 0);
        }
        AxisTable {
            outputs,
            max_taps,
            words,
        }
    }

    /// The even 4x4 block: output `o`'s block starts at the even coordinate
    /// nearest `centre − 2` (ties down), where `centre = origin + (o + ½)·s`,
    /// clamped so the block stays in `lo..hi`; two taps of weight 1 per
    /// parity.
    pub fn block(
        outputs: u32,
        origin: Ratio,
        step: Ratio,
        lo: u32,
        hi: u32,
    ) -> Result<AxisTable, TableError> {
        let lowest = i128::from(lo.next_multiple_of(2));
        let highest = floor_even(Ratio::int(i128::from(hi) - 4));
        if highest < lowest {
            return Err(TableError::BlockArea { lo, hi });
        }
        let mut entries = Vec::with_capacity(2 * outputs as usize);
        for o in 0..outputs {
            let centre = origin + (Ratio::int(i128::from(o)) + Ratio::HALF) * step;
            let target = centre - Ratio::int(2);
            let down = floor_even(target);
            let corner = if target - Ratio::int(down) <= Ratio::int(down + 2) - target {
                down
            } else {
                down + 2
            };
            let corner = to_u32(corner.clamp(lowest, highest), o)?;
            for parity in 0..2 {
                entries.push((corner + parity, vec![1, 1]));
            }
        }
        Ok(AxisTable::from_entries(outputs, entries))
    }

    /// The coverage footprint: output `o` covers `[origin + o·s, origin +
    /// (o+1)·s)`, and each sample `x` of a parity weighs its pixel's overlap
    /// `[x, x+1)` with it, as an integer over the common denominator.
    pub fn footprint(outputs: u32, origin: Ratio, step: Ratio) -> Result<AxisTable, TableError> {
        // Every footprint end has a denominator dividing this one, so all
        // weights of the table share one scale and an interior output's
        // weights sum to `s · scale`.
        let scale = Ratio::int(origin.den() * step.den());
        let mut entries = Vec::with_capacity(2 * outputs as usize);
        for o in 0..outputs {
            let a = origin + Ratio::int(i128::from(o)) * step;
            let b = a + step;
            for parity in 0..2u32 {
                let mut x = a.floor();
                if x.rem_euclid(2) != i128::from(parity) {
                    x += 1;
                }
                let mut weights = Vec::new();
                let first = x;
                while Ratio::int(x) < b {
                    let overlap = b.min(Ratio::int(x + 1)) - a.max(Ratio::int(x));
                    let w = overlap * scale;
                    if !w.is_integer() {
                        return Err(TableError::Range(o));
                    }
                    weights.push(to_u32(w.num(), o)?);
                    x += 2;
                }
                if weights.is_empty() {
                    return Err(TableError::EmptyParity { output: o, parity });
                }
                entries.push((to_u32(first, o)?, weights));
            }
        }
        Ok(AxisTable::from_entries(outputs, entries))
    }

    pub fn outputs(&self) -> u32 {
        self.outputs
    }

    /// The most taps of any entry; shorter entries are padded with 0.
    pub fn max_taps(&self) -> u32 {
        self.max_taps
    }

    /// Words per entry.
    pub fn entry_words(&self) -> usize {
        ENTRY_HEADER + self.max_taps as usize
    }

    /// The flattened table, as the kernels read it.
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// The taps of `output` on `parity` (0 or 1).
    pub fn entry(&self, output: u32, parity: u32) -> Option<TapEntry<'_>> {
        if output >= self.outputs || parity > 1 {
            return None;
        }
        let at = (2 * output + parity) as usize * self.entry_words();
        let words = self.words.get(at..at + self.entry_words())?;
        let [first, count, total, rest @ ..] = words else {
            return None;
        };
        Some(TapEntry {
            first: *first,
            count: *count,
            total: *total,
            weights: rest.get(..*count as usize)?,
        })
    }

    /// The sensor coordinates the outputs `outputs` read: from the lowest
    /// first tap to one past the highest last tap.
    pub fn span(&self, outputs: Range<u32>) -> Option<(u32, u32)> {
        let mut span: Option<(u32, u32)> = None;
        for o in outputs {
            for parity in 0..2 {
                let e = self.entry(o, parity)?;
                let last = e.first + 2 * (e.count - 1) + 1;
                span =
                    Some(span.map_or((e.first, last), |(lo, hi)| (lo.min(e.first), hi.max(last))));
            }
        }
        span
    }
}

/// Splits [`Q12_ONE`] over `weights` in proportion, by largest remainder:
/// `⌊4096·w/T⌋` each, then one more to the `4096 − Σ` largest remainders,
/// ties to the lower index; the result sums to 4096 exactly. `None` when
/// the weights sum to 0.
pub fn q12_split(weights: &[u32]) -> Option<Vec<u32>> {
    let total: u64 = weights.iter().map(|&w| u64::from(w)).sum();
    if total == 0 {
        return None;
    }
    let one = u64::from(Q12_ONE);
    let mut out: Vec<u32> = Vec::with_capacity(weights.len());
    let mut rest: Vec<(u64, usize)> = Vec::with_capacity(weights.len());
    for (k, &w) in weights.iter().enumerate() {
        let v = one * u64::from(w);
        out.push((v / total) as u32);
        rest.push((v % total, k));
    }
    let left = Q12_ONE - out.iter().sum::<u32>();
    rest.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    for &(_, k) in rest.iter().take(left as usize) {
        out[k] += 1;
    }
    Some(out)
}

/// One entry of a [`FoldAxis`]: one output on one parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FoldEntry<'a> {
    /// The first tap, an absolute sensor coordinate of this parity.
    pub first: u32,
    /// Taps at `first + 2k` for `k < count`.
    pub count: u32,
    /// The shading cell of the taps' centroid, and its Q8 weight in it.
    pub cell: u32,
    pub omega: u32,
    /// This parity's Q12 share of the output.
    pub share: u32,
    /// Q12 weights, summing to 4096.
    pub weights: &'a [u32],
}

/// Reduce at load's integer tables along one axis (design: reduce at load,
/// §2.2), from the planner's [`AxisTable`] and the gain grid's nodes on
/// this axis. Per output `o` and parity `q`, at word `(2·o + q)·stride`
/// with `stride = 2 + max_taps`:
///
/// - `word0 = first | count << 16 | cell << 24`;
/// - `word1 = ω | share << 8`;
/// - then the Q12 weights `a_k` ([`q12_split`] of the raw weights), 0-padded.
///
/// The share is [`q12_split`] of the output's two parity totals. The cell
/// and `ω` place the taps' centroid `X̄ = Σ w_k·(first + 2k + ½) / T` on the
/// grid as [`grid_position`] places a pixel centre: `pos = X̄·(N − 1)/size`,
/// `cell = min(⌊pos⌋, N − 2)`, `ω = ⌊(pos − cell)·256⌋`, all exact in
/// integers. At Block4 the centroid is `first + 1`'s centre.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FoldAxis {
    outputs: u32,
    max_taps: u32,
    #[serde(skip)]
    words: Vec<u32>,
}

impl FoldAxis {
    /// The fold entries of `table` on a grid of `nodes` nodes over `size`
    /// mode pixels. Refused: an entry with no weight, `first ≥ 2^16`, more
    /// than [`crate::abi::size::MAX_TAPS`] taps, a cell ≥ 256.
    pub fn new(table: &AxisTable, size: u32, nodes: u32) -> Result<FoldAxis, TableError> {
        let max_taps = table.max_taps();
        let stride = FOLD_HEADER + max_taps as usize;
        let outputs = table.outputs();
        let mut words = Vec::with_capacity(2 * outputs as usize * stride);
        let bad = |output, parity, what| TableError::Fold {
            output,
            parity,
            what,
        };
        if nodes < 2 || size == 0 {
            return Err(bad(0, 0, "the grid needs 2 nodes over a non-empty axis"));
        }
        if max_taps > crate::abi::size::MAX_TAPS {
            return Err(bad(0, 0, "more taps than MAX_TAPS"));
        }
        for o in 0..outputs {
            let entries = [table.entry(o, 0), table.entry(o, 1)];
            let [Some(e0), Some(e1)] = entries else {
                return Err(TableError::EmptyParity {
                    output: o,
                    parity: u32::from(entries[0].is_some()),
                });
            };
            let shares = q12_split(&[e0.total, e1.total]).ok_or(bad(o, 0, "no weight"))?;
            for (q, e) in [e0, e1].into_iter().enumerate() {
                let q = q as u32;
                let a = q12_split(e.weights).ok_or(bad(o, q, "no weight"))?;
                if e.first >= 1 << 16 {
                    return Err(bad(o, q, "first tap at or beyond 2^16"));
                }
                // 2·T·X̄ = Σ w_k·(2·first + 4k + 1); pos = that·(N − 1) / (2·T·size).
                let twice: u128 = e
                    .weights
                    .iter()
                    .enumerate()
                    .map(|(k, &w)| u128::from(w) * (2 * u128::from(e.first) + 4 * k as u128 + 1))
                    .sum();
                let num = twice * u128::from(nodes - 1);
                let den = 2
                    * u128::from(e.weights.iter().map(|&w| u64::from(w)).sum::<u64>())
                    * u128::from(size);
                let cell = (num / den).min(u128::from(nodes - 2));
                let omega = (num - cell * den) * u128::from(GRID_WEIGHT_ONE) / den;
                if cell >= 256 || omega >= u128::from(GRID_WEIGHT_ONE) {
                    return Err(bad(o, q, "centroid outside the grid's cells"));
                }
                words.push(e.first | e.count << 16 | (cell as u32) << 24);
                words.push(omega as u32 | shares[q as usize] << 8);
                words.extend_from_slice(&a);
                words.resize(words.len() + (max_taps - e.count) as usize, 0);
            }
        }
        Ok(FoldAxis {
            outputs,
            max_taps,
            words,
        })
    }

    pub fn outputs(&self) -> u32 {
        self.outputs
    }

    pub fn max_taps(&self) -> u32 {
        self.max_taps
    }

    /// Words per entry: `2 + max_taps`.
    pub fn entry_words(&self) -> usize {
        FOLD_HEADER + self.max_taps as usize
    }

    /// The flattened table, as the load kernel stages it.
    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// The entry of `output` on `parity` (0 or 1), decoded from its words.
    pub fn entry(&self, output: u32, parity: u32) -> Option<FoldEntry<'_>> {
        if output >= self.outputs || parity > 1 {
            return None;
        }
        let at = (2 * output + parity) as usize * self.entry_words();
        let words = self.words.get(at..at + self.entry_words())?;
        let [w0, w1, rest @ ..] = words else {
            return None;
        };
        let count = (w0 >> 16) & 0xff;
        Some(FoldEntry {
            first: w0 & 0xffff,
            count,
            cell: w0 >> 24,
            omega: w1 & 0xff,
            share: w1 >> 8,
            weights: rest.get(..count as usize)?,
        })
    }
}

/// Both axes' fold tables of a reduce stream, for one gain grid shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FoldTables {
    pub x: FoldAxis,
    pub y: FoldAxis,
}

impl FoldTables {
    /// From the plan's reduce tables (`crate::plan::Plan::tables`) and the
    /// grid the frames use; rebuilt when the grid's shape changes.
    pub fn new((x, y): &(AxisTable, AxisTable), grid: &GainGrid) -> Result<FoldTables, TableError> {
        Ok(FoldTables {
            x: FoldAxis::new(x, grid.width(), grid.nodes_x())?,
            y: FoldAxis::new(y, grid.height(), grid.nodes_y())?,
        })
    }
}

/// The grid cell and Q8 weight of a coordinate along one grid axis: nodes
/// sit at `k · size / (nodes − 1)`, and the pixel centre `c + ½` falls in
/// cell `⌊(2c+1)(n−1) / 2·size⌋` at weight `⌊256 · frac⌋`. Every term stays
/// below 2^32, as in the kernels.
pub fn grid_position(coord: u32, size: u32, nodes: u32) -> (u32, u32) {
    let t = (2 * coord + 1) * (nodes - 1);
    let span = 2 * size;
    (t / span, (t % span) * GRID_WEIGHT_ONE / span)
}

/// Bilinear in Q8 on the four nodes from `base` in rows of `nx`, rounded:
/// exact in u32 (the kernels' `gain_at`).
fn bilinear(nodes: &[u16], base: usize, nx: usize, wx: u32, wy: u32) -> u32 {
    let node = |at: usize| u32::from(nodes.get(at).copied().unwrap_or(GAIN_ONE));
    let corners = [
        node(base),
        node(base + 1),
        node(base + nx),
        node(base + nx + 1),
    ];
    grid_bilinear(corners, wx, wy)
}

/// The grid's bilinear on one cell's nodes `[g00, g10, g01, g11]` at Q8
/// weights `(wx, wy)`: `top = g00·(256−wx) + g10·wx`, likewise `bottom`,
/// `(top·(256−wy) + bottom·wy + 2^15) >> 16`.
pub fn grid_bilinear([g00, g10, g01, g11]: [u32; 4], wx: u32, wy: u32) -> u32 {
    let top = g00 * (GRID_WEIGHT_ONE - wx) + g10 * wx;
    let bottom = g01 * (GRID_WEIGHT_ONE - wx) + g11 * wx;
    (top * (GRID_WEIGHT_ONE - wy) + bottom * wy + (1 << 15)) >> 16
}

/// The 16-phase position of an absolute coordinate: `(x & 3) + 4·(y & 3)`.
pub fn phase16(x: u32, y: u32) -> usize {
    ((x & 3) + 4 * (y & 3)) as usize
}

/// The combined S2 gain: 16 planes of `nodes_x × nodes_y` Q4.12 nodes over
/// the whole mode frame, one plane per absolute 16-phase position, derived
/// from its two factors: the motif by absolute phase and the four shading
/// planes, one per CFA position.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GainGrid {
    id: u32,
    nodes_x: u32,
    nodes_y: u32,
    width: u32,
    height: u32,
    /// The motif by absolute phase `(x & 3) + 4·(y & 3)` (`M_abs`).
    #[serde(skip)]
    motif: [u16; 16],
    #[serde(skip)]
    cell_phase: (u32, u32),
    /// Per CFA position, `[j][i]`.
    #[serde(skip)]
    shading: [Vec<u16>; 4],
    /// `[phase][j][i]`: `(motif · shading + 2048) >> 12`, or with a quad
    /// field `(field · shading + 2048) >> 12` ([`GainGrid::set_field`]).
    #[serde(skip)]
    nodes: Vec<u16>,
    /// Whether the nodes carry a quad field in place of the motif.
    #[serde(skip)]
    field: bool,
}

impl GainGrid {
    /// Unity everywhere on the default 33x19 grid.
    pub fn identity(id: u32, width: u32, height: u32) -> Result<GainGrid, TableError> {
        let (nx, ny) = DEFAULT_GRID_NODES;
        let plane = vec![GAIN_ONE; (nx * ny) as usize];
        GainGrid::combine(
            id,
            (width, height),
            &[GAIN_ONE; 16],
            (0, 0),
            [&plane, &plane, &plane, &plane],
            (nx, ny),
        )
    }

    /// The only constructor: the 16-phase motif (Q4.12, indexed by the phase
    /// relative to the 4-cell grid starting at `cell_phase`) and lens
    /// shading (Q4.12, one `nodes_x × nodes_y` plane per CFA position); each
    /// combined node is `(motif · shading + 2048) >> 12`. `id` names the grid
    /// in the parameter block and the statistics slot. Refused: a shape
    /// outside 2..=64 nodes per axis, a combined node outside
    /// `GAIN_MIN..=GAIN_MAX`, the largest motif gain times the largest
    /// shading gain above `GAIN_MAX` (the bound of reduce at load's folded
    /// gain), or adjacent shading nodes more than [`SHADING_STEP`] apart.
    pub fn combine(
        id: u32,
        (width, height): (u32, u32),
        motif: &[u16; 16],
        cell_phase: (u32, u32),
        shading: [&[u16]; 4],
        (nodes_x, nodes_y): (u32, u32),
    ) -> Result<GainGrid, TableError> {
        let shape_ok = (2..=64).contains(&nodes_x)
            && (2..=64).contains(&nodes_y)
            && (1..=32_767).contains(&width)
            && (1..=32_767).contains(&height);
        if !shape_ok {
            return Err(TableError::GridShape {
                nx: nodes_x,
                ny: nodes_y,
                width,
                height,
            });
        }
        if ![0, 2].contains(&cell_phase.0) || ![0, 2].contains(&cell_phase.1) {
            return Err(TableError::CellPhase(cell_phase));
        }
        let plane = (nodes_x * nodes_y) as usize;
        if let Some(bad) = shading.iter().find(|p| p.len() != plane) {
            return Err(TableError::GridLength {
                got: bad.len(),
                needed: plane,
            });
        }
        let motif_abs: [u16; 16] = std::array::from_fn(|phase| {
            let (px, py) = (phase as u32 & 3, phase as u32 >> 2);
            motif[(((px + 4 - cell_phase.0) & 3) + 4 * ((py + 4 - cell_phase.1) & 3)) as usize]
        });
        let mut nodes = Vec::with_capacity(16 * plane);
        for (phase, &m) in motif_abs.iter().enumerate() {
            let cfa = (phase & 1) + 2 * ((phase >> 2) & 1);
            for &s in shading[cfa] {
                let g = (u32::from(m) * u32::from(s) + 2048) >> 12;
                if !(u32::from(GAIN_MIN)..=u32::from(GAIN_MAX)).contains(&g) {
                    return Err(TableError::Gain(g));
                }
                nodes.push(g as u16);
            }
        }
        let max_motif = motif_abs.iter().copied().max().unwrap_or(GAIN_ONE);
        let max_shading = shading
            .iter()
            .flat_map(|p| p.iter().copied())
            .max()
            .unwrap_or(GAIN_ONE);
        if u32::from(max_motif) * u32::from(max_shading) > u32::from(GAIN_MAX) * u32::from(GAIN_ONE)
        {
            return Err(TableError::MotifShading {
                motif: max_motif,
                shading: max_shading,
            });
        }
        let (num, den) = SHADING_STEP;
        for (c, p) in shading.iter().enumerate() {
            for j in 0..nodes_y {
                for i in 0..nodes_x {
                    let a = u32::from(p[(j * nodes_x + i) as usize]);
                    for (di, dj) in [(1, 0), (0, 1)] {
                        let (ni, nj) = (i + di, j + dj);
                        if ni >= nodes_x || nj >= nodes_y {
                            continue;
                        }
                        let b = u32::from(p[(nj * nodes_x + ni) as usize]);
                        if a.max(b) * den > a.min(b) * num {
                            return Err(TableError::ShadingStep {
                                plane: c,
                                from: (i, j),
                                to: (ni, nj),
                            });
                        }
                    }
                }
            }
        }
        Ok(GainGrid {
            id,
            nodes_x,
            nodes_y,
            width,
            height,
            motif: motif_abs,
            cell_phase,
            shading: shading.map(<[u16]>::to_vec),
            nodes,
            field: false,
        })
    }

    /// Takes a per-node, per-phase field in place of the motif
    /// ([`crate::quad_field`]): `field[phase][j][i]`, Q4.12, by absolute
    /// phase, on this grid's nodes; each node becomes
    /// `(field · shading + 2048) >> 12` with this grid's shading, and the
    /// grid is named `id`. The checks of [`GainGrid::combine`]: every node in
    /// `GAIN_MIN..=GAIN_MAX`, the largest field gain times the largest
    /// shading gain at most `GAIN_MAX`. On a refusal the grid is unchanged.
    /// The motif becomes unity: the sense front, which folds the motif and
    /// the shading only, refuses a grid with a field ([`GainGrid::has_field`]).
    pub fn set_field(&mut self, id: u32, field: &[u16]) -> Result<(), TableError> {
        let plane = (self.nodes_x * self.nodes_y) as usize;
        if field.len() != 16 * plane {
            return Err(TableError::GridLength {
                got: field.len(),
                needed: 16 * plane,
            });
        }
        let combined = |phase: usize, k: usize| {
            let cfa = (phase & 1) + 2 * ((phase >> 2) & 1);
            (u32::from(field[phase * plane + k]) * u32::from(self.shading[cfa][k]) + 2048) >> 12
        };
        for phase in 0..16 {
            for k in 0..plane {
                let g = combined(phase, k);
                if !(u32::from(GAIN_MIN)..=u32::from(GAIN_MAX)).contains(&g) {
                    return Err(TableError::Gain(g));
                }
            }
        }
        let max_field = field.iter().copied().max().unwrap_or(GAIN_ONE);
        let max_shading = self
            .shading
            .iter()
            .flat_map(|p| p.iter().copied())
            .max()
            .unwrap_or(GAIN_ONE);
        if u32::from(max_field) * u32::from(max_shading) > u32::from(GAIN_MAX) * u32::from(GAIN_ONE)
        {
            return Err(TableError::MotifShading {
                motif: max_field,
                shading: max_shading,
            });
        }
        for phase in 0..16 {
            for k in 0..plane {
                // In range: checked above.
                self.nodes[phase * plane + k] = combined(phase, k) as u16;
            }
        }
        self.motif = [GAIN_ONE; 16];
        self.id = id;
        self.field = true;
        Ok(())
    }

    /// Whether the nodes carry a quad field ([`GainGrid::set_field`]).
    pub fn has_field(&self) -> bool {
        self.field
    }

    /// The motif by absolute phase `(x & 3) + 4·(y & 3)`, Q4.12 (`M_abs`:
    /// the cell phase resolved).
    pub fn motif_abs(&self) -> &[u16; 16] {
        &self.motif
    }

    /// The 4-cell grid's first pixel, as [`GainGrid::combine`] took it.
    pub fn cell_phase(&self) -> (u32, u32) {
        self.cell_phase
    }

    /// The shading plane of CFA position `c` (0..4), `[j][i]`, Q4.12.
    pub fn shading(&self, c: usize) -> &[u16] {
        &self.shading[c]
    }

    /// The shading of CFA position `c` at precomputed positions: the
    /// bilinear of [`GainGrid::gain_at`] on the shading plane (`L`).
    pub fn shading_at(&self, c: usize, (cx, wx): (u32, u32), (cy, wy): (u32, u32)) -> u32 {
        let nx = self.nodes_x as usize;
        let base = cy as usize * nx + cx as usize;
        bilinear(&self.shading[c], base, nx, wx, wy)
    }

    pub fn id(&self) -> u32 {
        self.id
    }

    /// The mode frame the grid spans.
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn nodes_x(&self) -> u32 {
        self.nodes_x
    }

    pub fn nodes_y(&self) -> u32 {
        self.nodes_y
    }

    /// The highest node gain (Q4.12).
    pub fn max_gain(&self) -> u16 {
        self.nodes.iter().copied().max().unwrap_or(GAIN_ONE)
    }

    /// The mean node gain as a factor (1.0 = unity): the gain the output
    /// stages' noise model takes for the whole frame.
    pub fn mean_gain(&self) -> f32 {
        let sum: u64 = self.nodes.iter().map(|&n| u64::from(n)).sum();
        let n = self.nodes.len().max(1) as f64;
        (sum as f64 / n / f64::from(GAIN_ONE)) as f32
    }

    /// The nodes packed two per little-endian word, as the kernels read
    /// them: node `2k` in the low half of word `k`.
    pub fn to_words(&self) -> Vec<u32> {
        self.nodes
            .chunks(2)
            .map(|pair| u32::from(pair[0]) | (u32::from(pair.get(1).copied().unwrap_or(0)) << 16))
            .collect()
    }

    /// The column positions of the mode width: `(cell, weight)` per x.
    pub fn columns(&self) -> Vec<(u32, u32)> {
        (0..self.width)
            .map(|x| grid_position(x, self.width, self.nodes_x))
            .collect()
    }

    /// The position of row `y`.
    pub fn row(&self, y: u32) -> (u32, u32) {
        grid_position(y, self.height, self.nodes_y)
    }

    /// The gain at `(x, y)` from precomputed positions: bilinear in Q8 on
    /// the four nodes of the cell, rounded, exact in u32.
    pub fn gain_at(&self, phase: usize, (cx, wx): (u32, u32), (cy, wy): (u32, u32)) -> u32 {
        let nx = self.nodes_x as usize;
        let base = phase * nx * self.nodes_y as usize + cy as usize * nx + cx as usize;
        bilinear(&self.nodes, base, nx, wx, wy)
    }

    /// The gain at absolute `(x, y)`.
    pub fn gain(&self, x: u32, y: u32) -> u32 {
        self.gain_at(
            phase16(x, y),
            grid_position(x, self.width, self.nodes_x),
            grid_position(y, self.height, self.nodes_y),
        )
    }
}

/// How the histogram's 256 bins split the 10-bit range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BinSpacing {
    /// 4 DN per bin (the default).
    Linear4,
    /// Square-root spacing, `⌊√(64·v)⌋`: finer bins in the shadows.
    SquareRoot,
}

/// The 1024-entry bin table: value (10-bit-scale DN, 0..=1023) to bin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HistogramBins {
    spacing: BinSpacing,
    #[serde(skip)]
    table: Vec<u32>,
}

impl HistogramBins {
    pub fn new(spacing: BinSpacing) -> HistogramBins {
        let table = (0..BIN_TABLE_ENTRIES as u32)
            .map(|v| match spacing {
                BinSpacing::Linear4 => v / 4,
                BinSpacing::SquareRoot => (64 * v).isqrt(),
            })
            .collect();
        HistogramBins { spacing, table }
    }

    pub fn spacing(&self) -> BinSpacing {
        self.spacing
    }

    /// The bin of a value, clamped to the table.
    pub fn bin(&self, value: u32) -> u32 {
        let at = value.min(BIN_TABLE_ENTRIES as u32 - 1) as usize;
        self.table.get(at).copied().unwrap_or(0)
    }

    pub fn words(&self) -> &[u32] {
        &self.table
    }
}

impl Default for HistogramBins {
    fn default() -> HistogramBins {
        HistogramBins::new(BinSpacing::Linear4)
    }
}

/// The variance factors of a k-sample same-colour block relative to white
/// noise, which include the 4-cell correlation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct BlockFactors {
    pub green_k2: f32,
    pub rb_k2: f32,
    pub green_k16: f32,
    pub rb_k16: f32,
}

/// The Poisson-Gauss model at one sensor gain: σ²(v′) = a·v′ + b, with v′
/// the pre-gain black-subtracted value in 10-bit-scale DN.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct NoiseAtGain {
    /// Total sensor gain (analogue × digital, 1.0 = unity).
    pub gain: f32,
    /// DN per electron.
    pub a: f32,
    /// Read-noise variance, DN².
    pub b: f32,
    pub factors: BlockFactors,
}

/// The noise model over the sensor's gains.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NoiseModel {
    entries: Vec<NoiseAtGain>,
}

impl NoiseModel {
    /// Refuses an empty model, unsorted gains, or non-physical values.
    pub fn new(entries: Vec<NoiseAtGain>) -> Result<NoiseModel, TableError> {
        let entry_ok = |e: &NoiseAtGain| {
            let f = e.factors;
            [e.gain, e.a, e.b, f.green_k2, f.rb_k2, f.green_k16, f.rb_k16]
                .iter()
                .all(|v| v.is_finite())
                && e.gain > 0.0
                && e.a > 0.0
                && e.b >= 0.0
                && [f.green_k2, f.rb_k2, f.green_k16, f.rb_k16]
                    .iter()
                    .all(|&v| v >= 1.0)
        };
        let sorted = entries.windows(2).all(|w| w[0].gain < w[1].gain);
        if entries.is_empty() || !sorted || !entries.iter().all(entry_ok) {
            return Err(TableError::Noise);
        }
        Ok(NoiseModel { entries })
    }

    /// The OV08X40 starting values: K = 2.9302 DN/e⁻ and 13.81 DN² of read
    /// noise at maximum gain (analogue 1984/128 × digital 2560/1024 =
    /// 38.75); block factors at the middle of the measured ranges
    /// (G 1.38 and R/B 1.79-1.94 at k = 2; 2.36-2.50 and 4.03-4.23 at k = 16).
    pub fn ov08x40() -> NoiseModel {
        NoiseModel {
            entries: vec![NoiseAtGain {
                gain: 38.75,
                a: 2.9302,
                b: 13.81,
                factors: BlockFactors {
                    green_k2: 1.38,
                    rb_k2: 1.865,
                    green_k16: 2.43,
                    rb_k16: 4.13,
                },
            }],
        }
    }

    pub fn entries(&self) -> &[NoiseAtGain] {
        &self.entries
    }

    /// The entry nearest `gain` (the lower one on a tie), as measured. A
    /// frame's noise is [`NoiseModel::for_gain`].
    pub fn at(&self, gain: f32) -> &NoiseAtGain {
        let mut best = &self.entries[0];
        for e in &self.entries[1..] {
            if (e.gain - gain).abs() < (best.gain - gain).abs() {
                best = e;
            }
        }
        best
    }

    /// The model at total gain `gain`, scaled from the entry nearest it:
    /// K grows with the gain, the read noise before the gain with its
    /// square, and the part after it ([`READ_AFTER_GAIN_DN2`])
    /// stays. With `r` = `gain` / the entry's gain: `a·r` and
    /// `(b − b₁)·r² + b₁`. The block factors stay the entry's (the 4-cell
    /// correlation was measured at one gain) [deduced].
    ///
    /// The entry's own gain gives the entry exactly. A gain that is not
    /// finite and positive, or that would scale `a` or `b` out of range,
    /// gives the nearest entry as it is.
    pub fn for_gain(&self, gain: f32) -> NoiseAtGain {
        let entry = *self.at(gain);
        if gain == entry.gain || !(gain.is_finite() && gain > 0.0) {
            return entry;
        }
        let r = gain / entry.gain;
        let after = READ_AFTER_GAIN_DN2.min(entry.b);
        let (a, b) = (entry.a * r, (entry.b - after) * (r * r) + after);
        if !(a.is_finite() && a > 0.0 && b.is_finite()) {
            return entry;
        }
        NoiseAtGain {
            gain,
            a,
            b,
            factors: entry.factors,
        }
    }
}

/// The read noise's part after the analogue gain (the ADC's), 10-bit DN²,
/// which the gain does not scale. Only the total is measured: this split is
/// a modelling choice, the synthetic sensor's (`hyprnux-camera-stack-synth`
/// `ADC_VARIANCE`).
pub const READ_AFTER_GAIN_DN2: f32 = 1.0;

/// The OV08X40's sensor digital gain, which the stack holds at the
/// driver's default (code 2560, 1024 being 1x): a frame's total gain in
/// [`NoiseModel`] terms is its analogue gain times this.
pub const OV08X40_DIGITAL_GAIN: f32 = 2.5;

/// The dynamic defect thresholds: entry `i` holds T in 1/16 DN for a
/// pre-gain level μ in `[4i, 4i + 4)` DN, from its centre `4i + 2`:
/// `T = k·√(a·μ + b) + t₀`, rounded to the nearest 1/16 DN.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DefectThresholds {
    #[serde(skip)]
    table: Vec<u32>,
}

impl DefectThresholds {
    /// The default margin: k = 4 standard deviations [deduced].
    pub const DEFAULT_K: f64 = 4.0;
    /// The default floor: t₀ = 2 DN [deduced].
    pub const DEFAULT_T0_DN: f64 = 2.0;

    pub fn new(noise: &NoiseAtGain, k: f64, t0_dn: f64) -> Result<DefectThresholds, TableError> {
        if !(k.is_finite() && t0_dn.is_finite() && k >= 0.0 && t0_dn >= 0.0) {
            return Err(TableError::Threshold);
        }
        let (a, b) = (f64::from(noise.a), f64::from(noise.b));
        let table = (0..THRESHOLD_ENTRIES)
            .map(|i| {
                let mu = 4.0 * i as f64 + 2.0;
                let t = k * (a * mu + b).sqrt() + t0_dn;
                // Below 2^32 for any physical model: σ of a 10-bit signal.
                (t * 16.0).round().min(f64::from(u32::MAX)) as u32
            })
            .collect();
        Ok(DefectThresholds { table })
    }

    /// The threshold, in pre-gain 1/16 DN, for a pre-gain level in 1/16 DN.
    pub fn threshold(&self, level_sixteenths: u32) -> u32 {
        let at = (level_sixteenths >> THRESHOLD_SHIFT).min(THRESHOLD_ENTRIES as u32 - 1);
        self.table.get(at as usize).copied().unwrap_or(0)
    }

    pub fn words(&self) -> &[u32] {
        &self.table
    }
}

/// The static defect map: 1 bit per mode pixel, `ceil(width / 32)` words per
/// row, bit `x % 32` of word `x / 32`.
#[derive(Debug, Clone, Serialize)]
pub struct DefectMap {
    width: u32,
    height: u32,
    #[serde(skip)]
    words: Vec<u32>,
    /// The pixels set, each once, in the order they were first set: the
    /// list a write builds the sense front's cell list from, so it never
    /// scans `words`. `set` is the only way a bit is set.
    #[serde(skip)]
    points: Vec<(u32, u32)>,
}

/// Two maps are equal when they set the same pixels, whatever the order
/// they were set in.
impl PartialEq for DefectMap {
    fn eq(&self, other: &DefectMap) -> bool {
        (self.width, self.height, &self.words) == (other.width, other.height, &other.words)
    }
}

impl Eq for DefectMap {}

impl DefectMap {
    /// An empty map.
    pub fn new(width: u32, height: u32) -> DefectMap {
        DefectMap {
            width,
            height,
            words: vec![0; (width.div_ceil(32) * height) as usize],
            points: Vec::new(),
        }
    }

    /// A map with the given pixels set; refuses a pixel outside.
    pub fn from_points(
        width: u32,
        height: u32,
        points: &[(u32, u32)],
    ) -> Result<DefectMap, TableError> {
        let mut map = DefectMap::new(width, height);
        for &(x, y) in points {
            map.set(x, y)?;
        }
        Ok(map)
    }

    pub fn words_per_row(&self) -> u32 {
        self.width.div_ceil(32)
    }

    pub fn set(&mut self, x: u32, y: u32) -> Result<(), TableError> {
        let (width, height) = (self.width, self.height);
        let outside = TableError::MapPoint {
            x,
            y,
            width,
            height,
        };
        if x >= width || y >= height {
            return Err(outside);
        }
        let at = (y * self.words_per_row() + x / 32) as usize;
        let word = self.words.get_mut(at).ok_or(outside)?;
        let bit = 1 << (x % 32);
        if *word & bit == 0 {
            *word |= bit;
            self.points.push((x, y));
        }
        Ok(())
    }

    /// The pixels set, each once, in the order they were first set.
    pub fn points(&self) -> &[(u32, u32)] {
        &self.points
    }

    pub fn get(&self, x: u32, y: u32) -> bool {
        if x >= self.width || y >= self.height {
            return false;
        }
        let at = (y * self.words_per_row() + x / 32) as usize;
        self.words.get(at).is_some_and(|w| w & (1 << (x % 32)) != 0)
    }

    /// Promotes a frame's dynamic detections into the map (the learned
    /// defects): S3 then replaces them on every row and every frame, not
    /// only when the band of the dynamic test comes round. Detections the
    /// list dropped are found again on the band's next turn. Returns the
    /// pixels newly set; an entry outside the map is refused.
    pub fn promote(&mut self, detections: &DefectList) -> Result<u32, TableError> {
        let before = self.count();
        for &entry in detections.entries() {
            let (x, y, _) = DefectList::decode(entry);
            self.set(x, y)?;
        }
        Ok(self.count() - before)
    }

    /// The pixels set.
    pub fn count(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(n: i128, d: i128) -> Ratio {
        Ratio::new(n, d).unwrap()
    }

    #[test]
    fn block_corners_sit_on_the_even_grid() {
        // 1080p: origin 8, s = 2; centre − 2 = 7 + 2o, ties go down.
        let t = AxisTable::block(1920, Ratio::int(8), Ratio::int(2), 2, 3854).unwrap();
        assert_eq!(t.max_taps(), 2);
        let e = t.entry(0, 0).unwrap();
        assert_eq!(
            (e.first, e.count, e.total, e.weights),
            (6, 2, 2, &[1, 1][..])
        );
        assert_eq!(t.entry(0, 1).unwrap().first, 7);
        assert_eq!(t.entry(1919, 0).unwrap().first, 3844);
        assert_eq!(t.span(0..1920), Some((6, 3848)));
        // 720p: s = 3 alternates ±0.5 px around the centre.
        let t = AxisTable::block(1280, Ratio::int(8), Ratio::int(3), 2, 3854).unwrap();
        assert_eq!(t.entry(0, 0).unwrap().first, 8);
        assert_eq!(t.entry(1, 0).unwrap().first, 10);
        // Clamped inside the area.
        let t = AxisTable::block(4, Ratio::int(2), Ratio::int(2), 2, 10).unwrap();
        assert_eq!(t.entry(0, 0).unwrap().first, 2);
        assert!(AxisTable::block(1, Ratio::int(2), Ratio::int(2), 2, 5).is_err());
    }

    #[test]
    fn footprint_weights_are_exact_overlaps() {
        // 640x480 horizontally: origin 476, s = 68/15.
        let t = AxisTable::footprint(640, Ratio::int(476), r(68, 15)).unwrap();
        for o in 0..640 {
            let total: u32 = (0..2).map(|p| t.entry(o, p).unwrap().total).sum();
            assert_eq!(total, 68, "output {o}: the two parities cover s·15 = 68");
        }
        let e = t.entry(0, 0).unwrap();
        assert_eq!(e.first, 476);
        assert_eq!(e.weights, &[15, 15, 8]);
        let odd = t.entry(0, 1).unwrap();
        assert_eq!(odd.weights, &[15, 15]);
        // Origin 8, step 2: one tap per parity, a 2x2 quad box.
        let t = AxisTable::footprint(1920, Ratio::int(8), Ratio::int(2)).unwrap();
        assert_eq!(t.max_taps(), 1);
        assert_eq!(t.entry(5, 1).unwrap().first, 19);
        assert_eq!(t.span(0..1920), Some((8, 3848)));
    }

    #[test]
    fn grid_interpolation_is_exact_and_anchored() {
        assert_eq!(grid_position(0, 3856, 33), (0, 1));
        assert_eq!(grid_position(3855, 3856, 33), (31, 254));
        let id = GainGrid::identity(7, 3856, 2176).unwrap();
        assert_eq!(id.gain(0, 0), 4096);
        assert_eq!(id.gain(3855, 2175), 4096);
        assert_eq!(id.to_words().len(), 16 * 33 * 19 / 2);
        // A shading ramp along x on CFA position 0 only, unit motif: exact
        // bilinear values, the same through the combined nodes and through
        // the shading plane.
        let (nx, ny) = (3, 2);
        let flat = vec![GAIN_ONE; nx * ny];
        let mut ramp = flat.clone();
        ramp[1] = 5120;
        ramp[nx + 1] = 5120;
        let shading = [ramp.as_slice(), &flat, &flat, &flat];
        let unit = [GAIN_ONE; 16];
        let g = GainGrid::combine(1, (64, 16), &unit, (0, 0), shading, (3, 2)).unwrap();
        // x = 16: t = 33·2 = 66, cell 0, weight 66·256/128 = 132.
        assert_eq!(grid_position(16, 64, 3), (0, 132));
        assert_eq!(g.gain(16, 0), (4096 * 124 + 5120 * 132 + 128) >> 8);
        assert_eq!(g.gain(16, 2), g.gain(16, 0), "phase 8 shares CFA plane 0");
        assert_eq!(g.gain(17, 0), 4096, "phase 1 stays unity");
        let (cx, cy) = (grid_position(16, 64, 3), grid_position(0, 16, 2));
        assert_eq!(g.shading_at(0, cx, cy), g.gain(16, 0));
        let too_high = vec![GAIN_MAX + 1; nx * ny];
        let bad = [too_high.as_slice(), &flat, &flat, &flat];
        assert!(GainGrid::combine(1, (64, 16), &unit, (0, 0), bad, (3, 2)).is_err());
        let one = vec![GAIN_ONE; 2];
        let thin = [one.as_slice(), &one, &one, &one];
        assert!(GainGrid::combine(1, (64, 16), &unit, (0, 0), thin, (1, 2)).is_err());
    }

    #[test]
    fn q12_splits_sum_to_one_by_largest_remainder() {
        assert_eq!(q12_split(&[1, 1]), Some(vec![2048, 2048]));
        assert_eq!(q12_split(&[15, 15, 8]), Some(vec![1617, 1617, 862]));
        assert_eq!(q12_split(&[7, 15, 15]), Some(vec![775, 1661, 1660]));
        assert_eq!(q12_split(&[1, 1, 1]), Some(vec![1366, 1365, 1365]));
        assert_eq!(q12_split(&[9]), Some(vec![4096]));
        assert_eq!(q12_split(&[0, 0]), None);
        let mut seed = 0x9e37_79b9_u32;
        for _ in 0..1000 {
            let n = 1 + seed % 7;
            let w: Vec<u32> = (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    seed >> 20
                })
                .collect();
            if let Some(a) = q12_split(&w) {
                assert_eq!(a.iter().sum::<u32>(), Q12_ONE, "{w:?}");
            }
        }
    }

    #[test]
    fn fold_words_pack_and_decode() {
        let table = AxisTable::block(4, Ratio::int(8), Ratio::int(2), 2, 40).unwrap();
        let fold = FoldAxis::new(&table, 64, 3).unwrap();
        assert_eq!(fold.entry_words(), 4);
        for o in 0..4 {
            for q in 0..2 {
                let t = table.entry(o, q).unwrap();
                let f = fold.entry(o, q).unwrap();
                assert_eq!((f.first, f.count), (t.first, t.count));
                assert_eq!(f.weights, &[2048, 2048]);
                assert_eq!(f.share, 2048);
                assert_eq!((f.cell, f.omega), grid_position(t.first + 1, 64, 3));
                let at = (2 * o + q) as usize * 4;
                assert_eq!(fold.words()[at], t.first | 2 << 16 | f.cell << 24);
                assert_eq!(fold.words()[at + 1], f.omega | 2048 << 8);
            }
        }
        assert!(FoldAxis::new(&table, 64, 1).is_err());
    }

    #[test]
    fn the_factors_are_validated_and_kept() {
        let (nx, ny) = (3, 2);
        let flat = vec![GAIN_ONE; nx * ny];
        let mut motif = [GAIN_ONE; 16];
        motif[5] = 4300; // relative phase (1, 1)
        let g = GainGrid::combine(4, (64, 16), &motif, (2, 2), [&flat; 4], (3, 2)).unwrap();
        // Absolute phase (3, 3) is relative (1, 1) from the cell at (2, 2).
        assert_eq!(g.motif_abs()[15], 4300);
        assert_eq!(g.motif_abs()[5], GAIN_ONE);
        assert_eq!(g.cell_phase(), (2, 2));
        assert_eq!(g.shading(3), flat.as_slice());
        assert_eq!(g.gain(3, 3), 4300);
        // Adjacent nodes ×1.25 pass, ×1.26 do not, along x and along y.
        let mut step = flat.clone();
        step[1] = 5120;
        assert!(GainGrid::combine(
            4,
            (64, 16),
            &motif,
            (0, 0),
            [&step, &flat, &flat, &flat],
            (3, 2)
        )
        .is_ok());
        step[1] = 5161;
        let err = GainGrid::combine(
            4,
            (64, 16),
            &motif,
            (0, 0),
            [&flat, &step, &flat, &flat],
            (3, 2),
        );
        assert_eq!(
            err,
            Err(TableError::ShadingStep {
                plane: 1,
                from: (0, 0),
                to: (1, 0)
            })
        );
        let mut down = flat.clone();
        down[nx + 2] = 5161;
        let err = GainGrid::combine(
            4,
            (64, 16),
            &motif,
            (0, 0),
            [&flat, &flat, &down, &flat],
            (3, 2),
        );
        assert!(matches!(err, Err(TableError::ShadingStep { plane: 2, .. })));
        // Every combined node in range, yet the largest motif (4400, CFA 0)
        // times the largest shading (16 100, CFA 3) exceeds GAIN_MAX.
        let mut big_motif = [GAIN_ONE; 16];
        big_motif[0] = 4400;
        let high = vec![16_100; nx * ny];
        let err = GainGrid::combine(
            4,
            (64, 16),
            &big_motif,
            (0, 0),
            [&flat, &flat, &flat, &high],
            (3, 2),
        );
        assert_eq!(
            err,
            Err(TableError::MotifShading {
                motif: 4400,
                shading: 16_100
            })
        );
        let _ = ny;
    }

    #[test]
    fn combine_maps_the_motif_through_the_cell_phase() {
        let mut motif = [GAIN_ONE; 16];
        motif[0] = 4096 + 193; // +4.7 % on the cell's first pixel
        let flat = vec![GAIN_ONE; 4];
        let shading = [flat.as_slice(); 4];
        let g = GainGrid::combine(2, (16, 16), &motif, (2, 0), shading, (2, 2)).unwrap();
        assert_eq!(g.gain(2, 0), 4289);
        assert_eq!(g.gain(0, 0), 4096);
        let strong = vec![GAIN_MAX; 4];
        let too_much = [strong.as_slice(); 4];
        assert!(GainGrid::combine(2, (16, 16), &motif, (2, 0), too_much, (2, 2)).is_err());
        assert!(GainGrid::combine(2, (16, 16), &motif, (1, 0), shading, (2, 2)).is_err());
    }

    #[test]
    fn histogram_bins_cover_256() {
        let lin = HistogramBins::default();
        assert_eq!(
            (
                lin.bin(0),
                lin.bin(3),
                lin.bin(4),
                lin.bin(1023),
                lin.bin(5000)
            ),
            (0, 0, 1, 255, 255)
        );
        let sq = HistogramBins::new(BinSpacing::SquareRoot);
        assert_eq!((sq.bin(0), sq.bin(1), sq.bin(1023)), (0, 8, 255));
        assert!(sq.words().windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn thresholds_follow_the_noise_model() {
        let model = NoiseModel::ov08x40();
        let t = DefectThresholds::new(model.at(38.75), 4.0, 2.0).unwrap();
        // μ = 2 DN: 4·√(2.9302·2 + 13.81) + 2 = 19.74 DN = 315.9/16.
        assert_eq!(t.threshold(0), 316);
        assert_eq!(t.threshold(63), 316);
        assert!(t.threshold(64) > 316);
        assert_eq!(t.threshold(u32::MAX), t.words()[255]);
        assert!(DefectThresholds::new(model.at(1.0), f64::NAN, 2.0).is_err());
        assert!(NoiseModel::new(vec![]).is_err());
    }

    #[test]
    fn the_noise_follows_the_gain() {
        let model = NoiseModel::ov08x40();
        let max = *model.at(38.75);
        // The measured gain gives the entry bit for bit; at(any) was it.
        assert_eq!(model.for_gain(38.75), max);
        assert_eq!(*model.at(1.0), max);
        // Analogue 1x: total gain 2.5, 1/15.5 of the measured 38.75.
        let unity = model.for_gain(OV08X40_DIGITAL_GAIN);
        let r = 1.0 / 15.5;
        assert_eq!(unity.gain, 2.5);
        assert!((unity.a - 2.9302 * r).abs() < 1e-6, "{unity:?}");
        assert!((unity.b - (12.81 * r * r + 1.0)).abs() < 1e-5, "{unity:?}");
        assert_eq!(unity.factors, max.factors);
        // The synthetic sensor's own figures at analogue 1x: K 2.93 / 15.5,
        // read variance 12.81 / 15.5² + 1 (synth noise.rs).
        assert!((f64::from(unity.a) - 2.93 / 15.5).abs() < 1e-4);
        assert!((f64::from(unity.b) - (12.81 / 240.25 + 1.0)).abs() < 1e-5);
        // Both grow with the gain.
        let mut last = (0.0, 0.0);
        for g in [2.5, 5.0, 9.85, 20.0, 38.75, 60.0] {
            let n = model.for_gain(g);
            assert!(n.a > last.0 && n.b > last.1, "{g}: {n:?}");
            last = (n.a, n.b);
        }
        // Not finite and positive, or out of range: the entry.
        for g in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e30] {
            assert_eq!(model.for_gain(g), max, "{g}");
        }
    }

    #[test]
    fn the_defect_map_holds_one_bit_per_pixel() {
        let mut map = DefectMap::new(3856, 2176);
        assert_eq!(map.words_per_row(), 121);
        assert_eq!(map.words().len(), 121 * 2176);
        map.set(3855, 2175).unwrap();
        map.set(33, 1).unwrap();
        assert!(map.get(3855, 2175) && map.get(33, 1) && !map.get(32, 1));
        assert_eq!(map.count(), 2);
        assert!(map.set(3856, 0).is_err());
        assert!(DefectMap::from_points(8, 8, &[(8, 0)]).is_err());
    }

    /// The map's list of pixels is its set bits, each once, in the order
    /// they were first set: a pixel set again (by a promotion over a static
    /// pixel, or twice) adds nothing, a refused pixel adds nothing, and the
    /// order of setting does not make two maps unequal.
    #[test]
    fn the_defect_map_lists_the_pixels_it_holds_once() {
        let mut map =
            DefectMap::from_points(3856, 2176, &[(40, 700), (7, 3), (3855, 2175)]).unwrap();
        assert_eq!(map.points(), [(40, 700), (7, 3), (3855, 2175)]);
        for (x, y) in [(7, 3), (1000, 2), (40, 700), (1000, 2), (0, 0)] {
            map.set(x, y).unwrap();
        }
        assert!(map.set(3856, 5).is_err() && map.set(5, 2176).is_err());
        assert_eq!(
            map.points(),
            [(40, 700), (7, 3), (3855, 2175), (1000, 2), (0, 0)]
        );
        // The list is what the words hold, no more and no less.
        let mut held = Vec::new();
        for (at, &word) in map.words().iter().enumerate() {
            for bit in (0..32).filter(|bit| word >> bit & 1 != 0) {
                held.push((at as u32 % 121 * 32 + bit, at as u32 / 121));
            }
        }
        let mut listed = map.points().to_vec();
        held.sort_unstable();
        listed.sort_unstable();
        assert_eq!(held, listed);
        assert_eq!(map.count() as usize, map.points().len());
        // Another order of setting is the same map.
        let mut other = DefectMap::new(3856, 2176);
        for &(x, y) in map.points().iter().rev() {
            other.set(x, y).unwrap();
        }
        assert_eq!(other, map);
        assert_ne!(other.points(), map.points());
    }
}
