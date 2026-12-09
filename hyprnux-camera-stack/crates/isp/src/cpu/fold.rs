//! Reduce at load's S5, the CPU reference (design: reduce at load, §2.3):
//! each output's colours folded in exact integers from the samples before
//! the gain, with the shading taken once at the taps' centroid and the
//! motif per tap phase.
//!
//! Per output `(ox, oy)` and parity `(px, py)`, with the fold entries
//! `ex = X[2·ox + px]`, `ey = Y[2·oy + py]` ([`FoldTables`]) and the CFA
//! position `c = px + 2·py`:
//!
//! ```text
//! L    = bilinear(S[c], ex.cell, ex.ω, ey.cell, ey.ω)     GainGrid::shading_at
//! G[φ] = (M_abs[φ]·L + 2048) >> 12                        per tap phase φ
//! h_j  = Σ_i a_x[i]·rnd(p(x_i, y_j)·G[φ_ij], 10)
//! V    = Σ_j a_y[j]·rnd(h_j, 12);  Vq = rnd(V, 12)         1/64 DN, post-gain
//! ```
//!
//! with `rnd(v, k) = (v + 2^(k−1)) >> k`. The clipped fraction folds the
//! clip bits the same way (`c_q`, Q12). Mono and the clipped fraction
//! combine the four parities by the Q12 shares in two stages, x then y.
//!
//! `p` is the sample's level before the gain, `(m − black)·2^shift`, read
//! from the raw frame; a sample S3 replaced (corrupt, static or learned,
//! hot, cold: the plane's flags) takes `p_sub`, its replacement brought back
//! before the gain ([`super::sensor::pre_of_replacement`]); the clip bit is
//! the plane's. The S5 codes then come from the integers by one rounding,
//! [`crate::abi::s5::fold_code`], decoded to the planes `run_s5` writes.
//! Every value is an integer: the result is the same on every lane.

use super::jobs::StageError;
use super::opponent::OpponentPlanes;
use super::plane::{flag, SensorPlane};
use super::resample::positions;
use super::sensor::pre_of_replacement;
use super::unpack::unpack_range;
use crate::abi::s5;
use crate::layout::{cfa_position, RawLayout};
use crate::tables::{FoldEntry, FoldTables, GainGrid};

/// `(v + 2^(k−1)) >> k`: rounds half up, on i32 as the kernel does.
#[inline]
pub fn rnd(v: i32, k: u32) -> i32 {
    (v + (1 << (k - 1))) >> k
}

/// One parity's fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParityFold {
    /// Post-gain signal, 1/64 DN.
    pub vq: i32,
    /// Clipped fraction, Q12.
    pub clip: i32,
}

/// The fold of one parity: entries `x` and `y`, shading `l` at their
/// centroid (Q12), the motif by absolute phase, and each tap's `(p, clip)`.
pub fn fold_parity(
    x: &FoldEntry<'_>,
    y: &FoldEntry<'_>,
    l: u32,
    motif: &[u16; 16],
    mut sample: impl FnMut(u32, u32) -> (i32, bool),
) -> ParityFold {
    let gain = |phase: u32| ((u32::from(motif[phase as usize]) * l + 2048) >> 12) as i32;
    let (mut v, mut c) = (0i32, 0i32);
    let mut ty = y.first;
    for &ay in y.weights {
        let (mut h, mut r) = (0i32, 0i32);
        let mut tx = x.first;
        for &ax in x.weights {
            let (p, clip) = sample(tx, ty);
            h += ax as i32 * rnd(p * gain((tx & 3) + 4 * (ty & 3)), 10);
            r += ax as i32 * i32::from(clip);
            tx += 2;
        }
        v += ay as i32 * rnd(h, 12);
        c += ay as i32 * r;
        ty += 2;
    }
    ParityFold {
        vq: rnd(v, 12),
        clip: rnd(c, 12),
    }
}

/// The four parities `v[py][px]` combined by the Q12 shares, x then y:
/// `U_py = rnd(sx0·v[py][0] + sx1·v[py][1], 12)`, `rnd(sy0·U_0 + sy1·U_1, 12)`.
pub fn two_stage(sx: [u32; 2], sy: [u32; 2], v: [[i32; 2]; 2]) -> i32 {
    let u = |row: [i32; 2]| rnd(sx[0] as i32 * row[0] + sx[1] as i32 * row[1], 12);
    rnd(sy[0] as i32 * u(v[0]) + sy[1] as i32 * u(v[1]), 12)
}

/// One output's fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputFold {
    /// `Vq` per CFA position `px + 2·py`, 1/64 DN.
    pub vq: [i32; 4],
    /// The four combined by the shares (mono), 1/64 DN.
    pub mono: i32,
    /// The clipped fraction `K`, Q12.
    pub clip: i32,
}

/// The fold of output `(ox, oy)`; `None` outside the tables.
pub fn fold_output(
    tables: &FoldTables,
    grid: &GainGrid,
    (ox, oy): (u32, u32),
    mut sample: impl FnMut(u32, u32) -> (i32, bool),
) -> Option<OutputFold> {
    let ex = [tables.x.entry(ox, 0)?, tables.x.entry(ox, 1)?];
    let ey = [tables.y.entry(oy, 0)?, tables.y.entry(oy, 1)?];
    let mut vq = [0i32; 4];
    let mut v = [[0i32; 2]; 2];
    let mut k = [[0i32; 2]; 2];
    for py in 0..2 {
        for px in 0..2 {
            let (x, y) = (&ex[px], &ey[py]);
            let c = px + 2 * py;
            let l = grid.shading_at(c, (x.cell, x.omega), (y.cell, y.omega));
            let f = fold_parity(x, y, l, grid.motif_abs(), &mut sample);
            vq[c] = f.vq;
            v[py][px] = f.vq;
            k[py][px] = f.clip;
        }
    }
    let (sx, sy) = ([ex[0].share, ex[1].share], [ey[0].share, ey[1].share]);
    Some(OutputFold {
        vq,
        mono: two_stage(sx, sy, v),
        clip: two_stage(sx, sy, k),
    })
}

/// What reduce at load reads.
#[derive(Debug, Clone, Copy)]
pub struct FoldInput<'a> {
    pub layout: &'a RawLayout,
    /// The raw frame, at least `stride × height` bytes.
    pub frame: &'a [u8],
    /// The sensor domain's output (S1-S3) over the plan's sensor region:
    /// its flags say which samples S3 replaced and which are clipped, its
    /// values what they were replaced with.
    pub plane: &'a SensorPlane,
    pub grid: &'a GainGrid,
    pub tables: &'a FoldTables,
}

/// The samples before the gain over the plane's rectangle: `(p, clip)`.
struct PreSamples {
    x0: u32,
    y0: u32,
    width: usize,
    p: Vec<i32>,
    clip: Vec<bool>,
}

impl PreSamples {
    fn new(input: &FoldInput<'_>) -> Result<PreSamples, StageError> {
        let l = input.layout;
        let rect = input.plane.rect();
        let (width, stride) = (rect.width as usize, l.stride() as usize);
        let (shift, mask, black) = (l.sample_shift(), l.valid_mask(), l.black());
        let (values, flags) = (input.plane.values(), input.plane.flags());
        let mut p = Vec::with_capacity(width * rect.height as usize);
        let mut clip = Vec::with_capacity(p.capacity());
        let mut line = vec![0u16; width];
        for y in rect.y..rect.bottom() {
            let at = y as usize * stride;
            let bytes = input.frame.get(at..at + stride).unwrap_or(&[]);
            unpack_range(l.packing(), bytes, rect.x, &mut line)?;
            let row = (y - rect.y) as usize * width;
            for (i, &m) in line.iter().enumerate() {
                let x = rect.x + i as u32;
                let b = i32::from(black[cfa_position(x, y)]);
                let f = flags[row + i];
                let v = if f & (flag::FORCED | flag::HOT | flag::COLD) == 0 {
                    (i32::from(m & mask) - b) << shift
                } else {
                    let g = input.grid.gain(x, y);
                    pre_of_replacement(u32::from(values[row + i]), g, b, shift, mask)
                };
                p.push(v);
                clip.push(f & flag::CLIPPED != 0);
            }
        }
        Ok(PreSamples {
            x0: rect.x,
            y0: rect.y,
            width,
            p,
            clip,
        })
    }

    fn at(&self, x: u32, y: u32) -> (i32, bool) {
        let i = (y - self.y0) as usize * self.width + (x - self.x0) as usize;
        (self.p[i], self.clip[i])
    }
}

/// Reduce at load over the whole output: `out` gets `(Y, C1, C2)` and
/// `clip` the clipped fraction, each as its S5 code decodes, like
/// [`super::run_s5`].
pub fn run_fold(
    input: &FoldInput<'_>,
    out: &mut OpponentPlanes,
    clip: &mut [f32],
) -> Result<(), StageError> {
    let t = input.tables;
    let (w, h) = (t.x.outputs(), t.y.outputs());
    if (out.width(), out.height()) != (w, h) || w % 2 != 0 || h % 2 != 0 {
        return Err(StageError::Shape {
            what: "S5 output",
            got: (out.width(), out.height()),
            want: (w, h),
        });
    }
    if clip.len() != w as usize * h as usize {
        return Err(StageError::Shape {
            what: "clip plane",
            got: (clip.len() as u32, 1),
            want: (w * h, 1),
        });
    }
    let pr = input.plane.rect();
    let inside = |axis: &crate::tables::FoldAxis, lo: u32, hi: u32| {
        (0..axis.outputs()).all(|o| {
            (0..2).all(|q| {
                axis.entry(o, q)
                    .is_some_and(|e| e.first >= lo && e.first + 2 * e.count <= hi + 1)
            })
        })
    };
    if !inside(&t.x, pr.x, pr.right()) || !inside(&t.y, pr.y, pr.bottom()) {
        return Err(StageError::PlaneTooSmall(pr));
    }
    let samples = PreSamples::new(input)?;
    let cfa = input.layout.cfa();
    let [pr_, pgr, pgb, pb] = positions(cfa);
    let mono = cfa.is_mono();
    let (yp, c1p, c2p) = out.parts_mut();
    let width = w as usize;
    for cy in 0..h / 2 {
        for cx in 0..w / 2 {
            let (mut c1, mut c2) = (0i32, 0i32);
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let (ox, oy) = (2 * cx + dx, 2 * cy + dy);
                let f = fold_output(t, input.grid, (ox, oy), |x, y| samples.at(x, y))
                    .ok_or(StageError::PlaneTooSmall(pr))?;
                let at = oy as usize * width + ox as usize;
                let y_sum = if mono {
                    4 * f.mono
                } else {
                    let v = f.vq;
                    c1 += v[pr_] - v[pb];
                    c2 += v[pgr] + v[pgb] - v[pr_] - v[pb];
                    v[pr_] + v[pgr] + v[pgb] + v[pb]
                };
                yp[at] = s5::y_value(s5::fold_code(y_sum, s5::FOLD_Y_SHIFT, s5::Y_ZERO));
                let k = s5::fold_code(255 * f.clip, s5::FOLD_K_SHIFT, 0);
                clip[at] = s5::k_value(k);
            }
            let at = cy as usize * (width / 2) + cx as usize;
            c1p[at] = s5::c_value(s5::fold_code(c1, s5::FOLD_C1_SHIFT, s5::C_ZERO));
            c2p[at] = s5::c_value(s5::fold_code(c2, s5::FOLD_C2_SHIFT, s5::C_ZERO));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{ov08x40, Packing};
    use crate::plan::{plan, Plan, PlanRequest, ReductionMode};
    use crate::tables::{grid_bilinear, AxisTable, FoldAxis, GAIN_MAX, GAIN_ONE, Q12_ONE};

    const MODE: (u32, u32) = (3856, 2176);

    fn reduce_plan(w: u32, h: u32) -> Plan {
        let l = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        plan(&l, &PlanRequest::new(w, h)).unwrap()
    }

    fn tables(p: &Plan, grid: &GainGrid) -> FoldTables {
        FoldTables::new(p.tables.as_ref().unwrap(), grid).unwrap()
    }

    fn unit_grid() -> GainGrid {
        GainGrid::identity(1, MODE.0, MODE.1).unwrap()
    }

    /// The design's synthetic lens: motif ±3 % (seeded) and the r4 shading,
    /// `1 + k·r⁴` with corner gains R 4.0, G 3.6, B 3.2.
    fn motif_r4_grid() -> GainGrid {
        let (nx, ny) = (33u32, 19u32);
        let (cx, cy) = (f64::from(MODE.0) / 2.0, f64::from(MODE.1) / 2.0);
        let rmax = cx.hypot(cy);
        let ks = [3.0, 2.6, 2.6, 2.2];
        let planes: Vec<Vec<u16>> = ks
            .iter()
            .map(|k| {
                (0..ny)
                    .flat_map(|j| (0..nx).map(move |i| (i, j)))
                    .map(|(i, j)| {
                        let x = f64::from(i) * f64::from(MODE.0) / f64::from(nx - 1);
                        let y = f64::from(j) * f64::from(MODE.1) / f64::from(ny - 1);
                        let r = (x - cx).hypot(y - cy) / rmax;
                        (4096.0 * (1.0 + k * r.powi(4))).round().min(16_384.0) as u16
                    })
                    .collect()
            })
            .collect();
        let mut seed = 0x5eed_u32;
        let motif: [u16; 16] = std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (3973 + (seed >> 16) % 247) as u16
        });
        let shading = [&*planes[0], &*planes[1], &*planes[2], &*planes[3]];
        GainGrid::combine(7, MODE, &motif, (0, 0), shading, (nx, ny)).unwrap()
    }

    /// A 10-bit sample's level before the gain, black 64.
    fn pre(m: u32) -> i32 {
        (m as i32 - 64) << 4
    }

    /// The plane path's value of one parity, in DN: each tap through S2
    /// (`(p·g + 2048) >> 12`, no clamp) with its own 16-phase gain, then
    /// the raw weights' exact mean.
    fn plane_path(
        table: (&AxisTable, &AxisTable),
        grid: &GainGrid,
        (ox, oy, px, py): (u32, u32, u32, u32),
        sample: &impl Fn(u32, u32) -> i32,
    ) -> f64 {
        let (ex, ey) = (
            table.0.entry(ox, px).unwrap(),
            table.1.entry(oy, py).unwrap(),
        );
        let mut acc = 0.0;
        for (j, &wy) in ey.weights.iter().enumerate() {
            let y = ey.first + 2 * j as u32;
            for (i, &wx) in ex.weights.iter().enumerate() {
                let x = ex.first + 2 * i as u32;
                let s = (i64::from(sample(x, y)) * i64::from(grid.gain(x, y)) + 2048) >> 12;
                acc += f64::from(wx) * f64::from(wy) * s as f64;
            }
        }
        acc / (f64::from(ex.total) * f64::from(ey.total) * 16.0)
    }

    /// D8's shading gradient limit, per px: adjacent nodes ×1.25 over a
    /// 120.5 px cell.
    const G_PRIME: f64 = 0.25 / 120.5;
    /// Both paths place the shading at Q8 of a cell (`⌊256·frac⌋`): their
    /// positions differ by up to one step, in px, per axis.
    const Q8_STEP: f64 = 3856.0 / 32.0 / 256.0 + 2176.0 / 18.0 / 256.0;
    /// The two paths' roundings, DN: the plane's S2 (½ of 1/16 DN) and the
    /// fold's three (½ of 1/64 DN each).
    const ROUNDING: f64 = (2.0 + 1.5) / 64.0;

    /// What separates the fold from the plane path besides the shading
    /// position, DN: the roundings, and the gain's own rounding (the fold's
    /// `G` and the plane's 16-phase bilinear each within 1 LSB of `M·S`) on
    /// the largest pre-gain tap `top_pre`; and the Q8 position step on the
    /// largest post-gain tap `top`.
    fn arithmetic(top_pre: f64, top: f64) -> f64 {
        ROUNDING + top_pre * 2.0 / 4096.0 + top * G_PRIME * Q8_STEP
    }

    /// The largest tap distance from the centroid, per axis, in px.
    fn reach(t: &AxisTable, o: u32, q: u32) -> f64 {
        let e = t.entry(o, q).unwrap();
        let total = f64::from(e.total);
        let c: f64 = e
            .weights
            .iter()
            .enumerate()
            .map(|(k, &w)| f64::from(w) * (f64::from(e.first) + 2.0 * k as f64))
            .sum::<f64>()
            / total;
        (0..e.count)
            .map(|k| (f64::from(e.first + 2 * k) - c).abs())
            .fold(0.0, f64::max)
    }

    struct Hash(u64);

    impl Hash {
        fn at(x: u32, y: u32, salt: u64) -> u64 {
            let mut h = (u64::from(x) << 32 | u64::from(y)) ^ salt;
            h = (h ^ (h >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
            h = (h ^ (h >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            h ^ (h >> 33)
        }

        fn normal(x: u32, y: u32) -> f64 {
            let a = Hash(Hash::at(x, y, 1));
            let b = Hash(Hash::at(x, y, 2));
            let u = ((a.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            let v = ((b.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }
    }

    /// The committed vectors of the design's `check_fold.py`: the planner's
    /// entries, the fold words, the shading bilinear and `Vq`.
    #[test]
    fn the_design_vectors_fold_to_their_values() {
        let text = include_str!("fold_vectors.tsv");
        let csv = |s: &str| -> Vec<u32> { s.split(',').map(|v| v.parse().unwrap()).collect() };
        let motif_line = text.lines().find(|l| l.starts_with("motif\t")).unwrap();
        let motif: [u16; 16] = csv(&motif_line[6..])
            .iter()
            .map(|&v| v as u16)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let grid = unit_grid();
        let raw = |x: u32, y: u32| (x * 7919 + y * 104_729 + (x * y) % 977) % 1024;
        let mut checked = 0;
        for line in text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.starts_with("motif"))
        {
            let f: Vec<&str> = line.split('\t').collect();
            let (w, h) = f[0].split_once('x').unwrap();
            let p = reduce_plan(w.parse().unwrap(), h.parse().unwrap());
            let t = tables(&p, &grid);
            let (tx, ty) = p.tables.as_ref().unwrap();
            let n: Vec<u32> = [1, 2, 3, 4, 5, 8, 11, 12, 13, 14, 16]
                .iter()
                .map(|&i| f[i].parse().unwrap())
                .collect();
            let [ox, oy, px, py, fx, fy, cx, wx, cy, wy, l] = n[..] else {
                panic!("{line}");
            };
            let vq: i32 = f[17].parse().unwrap();
            assert_eq!(tx.entry(ox, px).unwrap().first, fx, "{line}");
            assert_eq!(tx.entry(ox, px).unwrap().weights, csv(f[6]), "{line}");
            assert_eq!(ty.entry(oy, py).unwrap().weights, csv(f[9]), "{line}");
            let (ex, ey) = (t.x.entry(ox, px).unwrap(), t.y.entry(oy, py).unwrap());
            assert_eq!(
                (ey.first, ex.weights, ey.weights),
                (fy, &csv(f[7])[..], &csv(f[10])[..])
            );
            assert_eq!(
                (ex.cell, ex.omega, ey.cell, ey.omega),
                (cx, wx, cy, wy),
                "{line}"
            );
            let nodes: [u32; 4] = csv(f[15]).try_into().unwrap();
            assert_eq!(grid_bilinear(nodes, wx, wy), l, "{line}");
            let got = fold_parity(&ex, &ey, l, &motif, |x, y| (pre(raw(x, y)), false));
            assert_eq!(got.vq, vq, "{line}");
            checked += 1;
        }
        assert_eq!(checked, 72);
    }

    /// D2: a flat raw field through the motif + r4 grid folds to the plane
    /// path's value within [`arithmetic`] and the second-order shading term
    /// `level·(g′·D)²`.
    #[test]
    fn a_flat_field_folds_to_its_level() {
        let grid = motif_r4_grid();
        let mut report = Vec::new();
        for (w, h) in [(1920, 1080), (1280, 720), (640, 480), (2560, 1440)] {
            let p = reduce_plan(w, h);
            let t = tables(&p, &grid);
            let (tx, ty) = p.tables.as_ref().unwrap();
            for m in [74u32, 184, 1023] {
                let flat = |_: u32, _: u32| pre(m);
                let mut worst: f64 = 0.0;
                for ox in (0..w).step_by(37).chain([w - 1]) {
                    for oy in (0..h).step_by(29).chain([h - 1]) {
                        let f =
                            fold_output(&t, &grid, (ox, oy), |x, y| (flat(x, y), false)).unwrap();
                        for c in 0..4u32 {
                            let (px, py) = (c & 1, c >> 1);
                            let want = plane_path((tx, ty), &grid, (ox, oy, px, py), &flat);
                            let d = (reach(tx, ox, px) + reach(ty, oy, py)).powi(2);
                            let level_pre = f64::from(pre(m)) / 16.0;
                            let level = level_pre * f64::from(GAIN_MAX) / 4096.0;
                            let bound =
                                arithmetic(level_pre, level) + level * G_PRIME * G_PRIME * d;
                            let diff = (f64::from(f.vq[c as usize]) / 64.0 - want).abs();
                            worst = worst.max(diff);
                            assert!(
                                diff <= bound,
                                "{w}x{h} m {m} ({ox}, {oy}) c {c}: {diff} > {bound}"
                            );
                        }
                    }
                }
                assert!(
                    worst > 0.0 || m == 64,
                    "{w}x{h} m {m}: the grid is not exercised"
                );
                report.push(format!("{w}x{h} m {m}: worst {worst:.4} DN"));
            }
        }
        eprintln!("D2 flat vs plane path: {}", report.join("; "));
    }

    /// D3: texture and edges through the motif + r4 grid stay within the
    /// shading bound of the plane path, `max |p·G| · g′ · (D_x + D_y)`, plus
    /// [`arithmetic`].
    #[test]
    fn texture_and_edges_stay_within_the_shading_bound() {
        let grid = motif_r4_grid();
        let mut report = Vec::new();
        for (w, h) in [(1920, 1080), (1280, 720), (640, 480), (2560, 1440)] {
            let p = reduce_plan(w, h);
            let t = tables(&p, &grid);
            let (tx, ty) = p.tables.as_ref().unwrap();
            let texture = |x: u32, y: u32| pre((Hash::at(x, y, 7) % 1024) as u32);
            let edges = |x: u32, y: u32| pre(if x * 3 + y * 2 > 3 * w + h { 950 } else { 70 });
            let (mut worst, mut worst_rel) = (0.0f64, 0.0f64);
            for (name, scene) in [
                ("texture", &texture as &dyn Fn(u32, u32) -> i32),
                ("edges", &edges),
            ] {
                for ox in (0..w).step_by(41).chain([w - 1]) {
                    for oy in (0..h).step_by(31).chain([h - 1]) {
                        let f =
                            fold_output(&t, &grid, (ox, oy), |x, y| (scene(x, y), false)).unwrap();
                        for c in 0..4u32 {
                            let (px, py) = (c & 1, c >> 1);
                            let want = plane_path((tx, ty), &grid, (ox, oy, px, py), &scene);
                            let (ex, ey) = (tx.entry(ox, px).unwrap(), ty.entry(oy, py).unwrap());
                            let (mut top, mut top_pre) = (0.0f64, 0.0f64);
                            for j in 0..ey.count {
                                for i in 0..ex.count {
                                    let (x, y) = (ex.first + 2 * i, ey.first + 2 * j);
                                    let v = f64::from(scene(x, y)) / 16.0;
                                    top_pre = top_pre.max(v.abs());
                                    top = top.max((v * f64::from(grid.gain(x, y)) / 4096.0).abs());
                                }
                            }
                            let d = reach(tx, ox, px) + reach(ty, oy, py);
                            let bound = top * G_PRIME * d + arithmetic(top_pre, top);
                            let diff = (f64::from(f.vq[c as usize]) / 64.0 - want).abs();
                            worst = worst.max(diff);
                            worst_rel = worst_rel.max(diff / top.max(64.0));
                            assert!(
                                diff <= bound,
                                "{name} {w}x{h} ({ox}, {oy}) c {c}: {diff} > {bound}"
                            );
                        }
                    }
                }
            }
            report.push(format!(
                "{w}x{h}: worst {worst:.4} DN, {:.3} % of the largest tap (at least 64 DN)",
                100.0 * worst_rel
            ));
        }
        eprintln!("D3 texture+edges vs plane path: {}", report.join("; "));
    }

    /// D4: dark noise (σ 8 DN at black) on a gain-4 grid: over 100 000
    /// outputs the fold's mean is within 0.01 DN of the exact mean of
    /// `p·G`: no floor, no bias.
    #[test]
    fn dark_noise_folds_without_bias() {
        let flat = vec![16_384u16; 33 * 19];
        let grid =
            GainGrid::combine(8, MODE, &[GAIN_ONE; 16], (0, 0), [&flat; 4], (33, 19)).unwrap();
        let p = reduce_plan(1920, 1080);
        let t = tables(&p, &grid);
        let (tx, ty) = p.tables.as_ref().unwrap();
        let dark = |x: u32, y: u32| {
            pre((64.0 + 8.0 * Hash::normal(x, y)).round().clamp(0.0, 1023.0) as u32)
        };
        let (mut fold_sum, mut exact_sum, mut n) = (0.0f64, 0.0f64, 0u32);
        for oy in 300..550 {
            for ox in 600..1000 {
                let f = fold_output(&t, &grid, (ox, oy), |x, y| (dark(x, y), false)).unwrap();
                for c in 0..4u32 {
                    let (ex, ey) = (tx.entry(ox, c & 1).unwrap(), ty.entry(oy, c >> 1).unwrap());
                    let mut acc = 0.0;
                    for j in 0..ey.count {
                        for i in 0..ex.count {
                            acc += f64::from(dark(ex.first + 2 * i, ey.first + 2 * j));
                        }
                    }
                    exact_sum += acc / f64::from(ex.count * ey.count) / 16.0 * 4.0;
                    fold_sum += f64::from(f.vq[c as usize]) / 64.0;
                }
                n += 1;
            }
        }
        assert_eq!(n, 100_000);
        let bias = (fold_sum - exact_sum) / f64::from(4 * n);
        assert!(bias.abs() <= 0.01, "bias {bias} DN");
    }

    /// D7: mono's two-stage shares keep a flat field's level, at Block4 and
    /// at footprint sizes, whose shares differ.
    #[test]
    fn mono_keeps_a_flat_level() {
        let grid = unit_grid();
        for (w, h) in [(1920, 1080), (640, 480), (2560, 1440)] {
            let p = reduce_plan(w, h);
            let t = tables(&p, &grid);
            for ox in (0..w).step_by(13).chain([w - 1]) {
                for oy in (0..h).step_by(11).chain([h - 1]) {
                    let f = fold_output(&t, &grid, (ox, oy), |_, _| (pre(500), false)).unwrap();
                    assert_eq!(f.mono, 4 * pre(500), "{w}x{h} ({ox}, {oy})");
                }
            }
        }
        // Unequal parities: the shares weigh them.
        assert_eq!(
            two_stage([2048, 2048], [2048, 2048], [[64, 128], [192, 256]]),
            160
        );
        assert_eq!(two_stage([4096, 0], [0, 4096], [[1, 2], [3, 4]]), 3);
    }

    /// D8: at Block4, n of an output's 16 samples clipped gives exactly
    /// n/16; at footprint sizes within 2/4096 of the f64 fraction (the Q12
    /// weights and shares each sit within 1 LSB of their exact values, and
    /// a subset of them, the clipped taps, adds that error up before the
    /// two-stage rounding: 1.39/4096 measured).
    #[test]
    fn the_clipped_fraction_is_exact_at_block4() {
        let grid = unit_grid();
        let p = reduce_plan(1920, 1080);
        let t = tables(&p, &grid);
        for n in 0..=16u32 {
            for (ox, oy) in [(0, 0), (700, 400), (1919, 1079)] {
                let ex = [t.x.entry(ox, 0).unwrap(), t.x.entry(ox, 1).unwrap()];
                let ey = [t.y.entry(oy, 0).unwrap(), t.y.entry(oy, 1).unwrap()];
                let rank = |x: u32, y: u32| {
                    let i =
                        (x - ex[0].first.min(ex[1].first)) + 4 * (y - ey[0].first.min(ey[1].first));
                    (i * 7) % 16
                };
                let f = fold_output(&t, &grid, (ox, oy), |x, y| (0, rank(x, y) < n)).unwrap();
                assert_eq!(f.clip, (n * 256) as i32, "n {n} ({ox}, {oy})");
            }
        }
        let p = reduce_plan(640, 480);
        let t = tables(&p, &grid);
        let (tx, ty) = p.tables.as_ref().unwrap();
        let mut worst: f64 = 0.0;
        for ox in (0..640).step_by(7).chain([639]) {
            for oy in (0..480).step_by(5).chain([479]) {
                let clipped = |x: u32, y: u32| Hash::at(x, y, 9).is_multiple_of(3);
                let f = fold_output(&t, &grid, (ox, oy), |x, y| (0, clipped(x, y))).unwrap();
                let mut want = 0.0;
                let totals = |a: &AxisTable, o| {
                    f64::from(a.entry(o, 0).unwrap().total + a.entry(o, 1).unwrap().total)
                };
                for (qy, qx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    let (ex, ey) = (tx.entry(ox, qx).unwrap(), ty.entry(oy, qy).unwrap());
                    let share =
                        f64::from(ex.total) / totals(tx, ox) * f64::from(ey.total) / totals(ty, oy);
                    let mut frac = 0.0;
                    for (j, &wy) in ey.weights.iter().enumerate() {
                        for (i, &wx) in ex.weights.iter().enumerate() {
                            let hit = clipped(ex.first + 2 * i as u32, ey.first + 2 * j as u32);
                            frac += f64::from(wx * wy) * f64::from(u8::from(hit));
                        }
                    }
                    want += share * frac / f64::from(ex.total * ey.total);
                }
                worst = worst.max((f64::from(f.clip) / 4096.0 - want).abs());
            }
        }
        eprintln!(
            "D8 footprint clipped fraction: worst {:.3} / 4096",
            worst * 4096.0
        );
        assert!(worst <= 2.0 / 4096.0, "worst {} / 4096", worst * 4096.0);
    }

    /// D9: the extreme sample `±(2^14 − 1)` at `G = GAIN_MAX` on every tap
    /// of the widest entries: the i32 fold equals an i64 recomputation.
    #[test]
    fn extreme_samples_fit_i32() {
        let wide = [256u32; 16];
        let mut entries = vec![FoldEntry {
            first: 0,
            count: 16,
            cell: 0,
            omega: 0,
            share: Q12_ONE,
            weights: &wide,
        }];
        let p = reduce_plan(640, 480);
        let t = tables(&p, &unit_grid());
        entries.extend((0..640).step_by(97).filter_map(|o| t.x.entry(o, 0)));
        let unit = [GAIN_ONE; 16];
        for sign in [1i32, -1] {
            let v = sign * ((1 << 14) - 1);
            for e in &entries {
                let got = fold_parity(e, e, u32::from(GAIN_MAX), &unit, |_, _| (v, true));
                let rnd64 = |v: i64, k: u32| (v + (1 << (k - 1))) >> k;
                let g = (4096 * i64::from(GAIN_MAX) + 2048) >> 12;
                let u = rnd64(i64::from(v) * g, 10);
                let h: i64 = e.weights.iter().map(|&a| i64::from(a) * u).sum();
                let vv: i64 = e.weights.iter().map(|&a| i64::from(a) * rnd64(h, 12)).sum();
                assert_eq!(i64::from(got.vq), rnd64(vv, 12));
                assert_eq!(got.clip, 4096);
            }
        }
    }

    /// The one rounding gives the code `y_code`, `c_code` and `k_code` give
    /// on the same exact value.
    #[test]
    fn fold_codes_match_the_float_codes() {
        let mut seed = 0x1234_5678_u32;
        for _ in 0..20_000 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = (seed as i32) >> 9;
            let y = v as f32 / 256.0;
            assert_eq!(
                s5::fold_code(v, s5::FOLD_Y_SHIFT, s5::Y_ZERO),
                s5::y_code(y),
                "{v}"
            );
            assert_eq!(
                s5::fold_code(v, s5::FOLD_C1_SHIFT, s5::C_ZERO),
                s5::c_code(v as f32 / 512.0)
            );
            assert_eq!(
                s5::fold_code(v, s5::FOLD_C2_SHIFT, s5::C_ZERO),
                s5::c_code(v as f32 / 1024.0)
            );
            let k = (seed >> 20) as i32;
            assert_eq!(
                s5::fold_code(255 * k, s5::FOLD_K_SHIFT, 0),
                s5::k_code(k as f32 / 4096.0)
            );
        }
        assert_eq!(s5::fold_code(-24, 4, 0), 0, "clamped at 0");
        assert_eq!(s5::fold_code(24, 4, 0), 2, "1.5 ties to even");
        assert_eq!(s5::fold_code(40, 4, 0), 2, "2.5 ties to even");
    }

    #[test]
    fn block4_entries_are_centred_on_the_next_pixel() {
        let p = reduce_plan(1280, 720);
        assert_eq!(p.mode, ReductionMode::Block4);
        let (tx, _) = p.tables.as_ref().unwrap();
        let fold = FoldAxis::new(tx, MODE.0, 33).unwrap();
        for o in 0..1280 {
            for q in 0..2 {
                let e = fold.entry(o, q).unwrap();
                let at = crate::tables::grid_position(e.first + 1, MODE.0, 33);
                assert_eq!((e.cell, e.omega), at);
            }
        }
    }
}
