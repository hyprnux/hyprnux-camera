//! S5: from the sensor plane to the output size, in opponent form.
//!
//! Every sample is read as the plane stores it for S5, its value to 1/8 DN
//! (ties to even) and its clip bit (`crate::abi::plane_half`), then brought
//! to signal DN, `s = (p − 1024)·(1/16)` (exact in f32: the pedestal goes,
//! negative values stay), then:
//!
//! - **`isp_reduce`** (block 4x4 with an even corner, coverage footprint):
//!   per output and sensor parity `(px, py)`, the separable weighted mean
//!   `V = Σⱼ wyⱼ·(Σᵢ wxᵢ·s(xᵢ, yⱼ))`, taps 2 apart, each sum in tap order.
//!   With the CFA position `px + 2·py`, `R = V_R`, `G = (V_Gr + V_Gb)·½`,
//!   `B = V_B`; mono takes `Σ shareₓ·shareᵧ·V` over the four parities in
//!   position order. No demosaic: each colour is the mean of its own
//!   samples, which is the block's point.
//! - **`isp_full`** (demosaic + area, demosaic + cubic, demosaic only): the
//!   full-size demosaic ([`super::demosaic`]) over the tile's sensor span,
//!   then the same separable weighted sums with taps 1 apart, horizontal
//!   first, on R, G, B and the clipped fraction.
//!
//! The clipped fraction of an output is the weighted share of clipped
//! samples in its footprint (`isp_reduce`: `Σ shareₓ·shareᵧ·V_clip` over the
//! parities; `isp_full`: the 3x3 fraction resampled). Then per pixel
//! `(Y, C1, C2)` and per 2x2 cell the chroma means (see [`super::opponent`]).
//! S5 stores them at the precision of its planes ([`crate::abi::s5`]):
//! luma and chroma to 1/16 DN, the clipped fraction to 1/255.
//!
//! The frame is cut into output tiles (256x32 for `isp_reduce`, 256x64 for
//! `isp_full`, whose demosaic recomputes an 8-pixel halo per tile); a tile
//! computes into its own buffers and copies its rectangle into its row band
//! under the band's lock, so any number of workers take tiles in any order
//! and the result is the same.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::Mutex;

use super::demosaic::{demosaic, DemosaicParams, RegionRgb};
use super::jobs::{bands, run_jobs, StageError};
use super::opponent::{cell_mean, to_opponent, BandPlanes, OpponentPlanes};
use super::plane::SensorPlane;
use crate::abi::{plane_half, s5};
use crate::layout::{Cfa, RawLayout, Rect};
use crate::params::StageParams;
use crate::stream::{AxisWeights, StreamTables, Taps};

/// Output tile sizes (width, height), both even.
const REDUCE_TILE: (u32, u32) = (256, 32);
const FULL_TILE: (u32, u32) = (256, 64);

/// What S5 reads.
#[derive(Debug, Clone, Copy)]
pub struct S5Input<'a> {
    pub plane: &'a SensorPlane,
    pub layout: &'a RawLayout,
    pub tables: &'a StreamTables,
    pub stage: &'a StageParams,
}

/// One tile's results, row-major over the tile.
struct TileOut {
    y: Vec<f32>,
    c1: Vec<f32>,
    c2: Vec<f32>,
    clip: Vec<f32>,
}

/// A row band of the outputs, written by its tiles under its lock.
struct BandSink<'a> {
    planes: BandPlanes<'a>,
    clip: &'a mut [f32],
}

struct Ctx<'a> {
    plane: &'a SensorPlane,
    x: &'a AxisWeights,
    y: &'a AxisWeights,
    cfa: Cfa,
    /// The CFA positions of R, Gr, Gb, B.
    pos: [usize; 4],
    demosaic: DemosaicParams,
    width: usize,
}

pub(crate) fn positions(cfa: Cfa) -> [usize; 4] {
    let mut pos = [0, 1, 2, 3];
    if !cfa.is_mono() {
        for p in 0..4 {
            if let Some(c) = cfa.channel(p) {
                pos[c.index()] = p;
            }
        }
    }
    pos
}

/// Runs S5 over the whole output: `out` gets `(Y, C1, C2)`, `clip` the
/// clipped fraction per output pixel, each at S5's stored precision.
pub fn run_s5(
    input: &S5Input<'_>,
    threads: NonZeroUsize,
    out: &mut OpponentPlanes,
    clip: &mut [f32],
) -> Result<(), StageError> {
    let t = input.tables;
    let (w, h) = (t.x.outputs(), t.y.outputs());
    if (out.width(), out.height()) != (w, h) {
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
    let inside =
        |span: Option<(u32, u32)>, lo: u32, hi: u32| span.is_some_and(|(a, b)| a >= lo && b <= hi);
    if !inside(t.x.span(0..w), pr.x, pr.right()) || !inside(t.y.span(0..h), pr.y, pr.bottom()) {
        return Err(StageError::PlaneTooSmall(pr));
    }
    let full = t.x.phases() == 1;
    let s = input.stage;
    let ctx = Ctx {
        plane: input.plane,
        x: &t.x,
        y: &t.y,
        cfa: input.layout.cfa(),
        pos: positions(input.layout.cfa()),
        demosaic: DemosaicParams {
            cfa: input.layout.cfa(),
            direction_eps: s.direction_eps,
            balance_k: s.balance_k,
            guided_eps: s.guided_eps,
            quad_blend: s.quad_blend.filter(|_| input.layout.quad().is_some()),
            noise: s.noise.sample,
        },
        width: w as usize,
    };
    let (tw, th) = if full { FULL_TILE } else { REDUCE_TILE };
    let rows = bands(h, th);
    let mut sinks = Vec::with_capacity(rows.len());
    let mut rest = &mut *clip;
    for planes in out.bands_mut(&rows) {
        let (c, r) = std::mem::take(&mut rest).split_at_mut(planes.rows.len() * w as usize);
        rest = r;
        sinks.push(Mutex::new(BandSink { planes, clip: c }));
    }
    let mut jobs = Vec::new();
    for (sink, oy) in sinks.iter().zip(&rows) {
        for x0 in (0..w).step_by(tw as usize) {
            jobs.push((x0..(x0 + tw).min(w), oy.clone(), sink));
        }
    }
    run_jobs(threads, jobs, |(ox, oy, sink)| {
        let tile = if full {
            full_tile(&ctx, ox.clone(), oy.clone())
        } else {
            reduce_tile(&ctx, ox.clone(), oy.clone())
        };
        if let Ok(mut band) = sink.lock() {
            copy_tile(&mut band, &tile, ox, oy, ctx.width);
        }
    })?;
    quantise(out, clip);
    Ok(())
}

/// S5's stored precision: every value as its code decodes.
fn quantise(out: &mut OpponentPlanes, clip: &mut [f32]) {
    let (y, c1, c2) = out.parts_mut();
    for v in y {
        *v = s5::y_value(s5::y_code(*v));
    }
    for v in c1.iter_mut().chain(c2) {
        *v = s5::c_value(s5::c_code(*v));
    }
    for k in clip {
        *k = s5::k_value(s5::k_code(*k));
    }
}

/// Writes a tile's rectangle into its band.
fn copy_tile(band: &mut BandSink<'_>, t: &TileOut, ox: Range<u32>, oy: Range<u32>, width: usize) {
    let (tw, th) = (ox.len(), oy.len());
    let x0 = ox.start as usize;
    let y_off = (oy.start - band.planes.rows.start) as usize;
    for j in 0..th {
        let at = (y_off + j) * width + x0;
        band.planes.y[at..at + tw].copy_from_slice(&t.y[j * tw..][..tw]);
        band.clip[at..at + tw].copy_from_slice(&t.clip[j * tw..][..tw]);
    }
    let (cw, ch) = (tw / 2, th / 2);
    for j in 0..ch {
        let at = (y_off / 2 + j) * (width / 2) + x0 / 2;
        band.planes.c1[at..at + cw].copy_from_slice(&t.c1[j * cw..][..cw]);
        band.planes.c2[at..at + cw].copy_from_slice(&t.c2[j * cw..][..cw]);
    }
}

/// `TileOut` from per-pixel RGB and clip rows: luma per pixel, chroma per
/// 2x2 cell.
fn finish_tile(tw: usize, th: usize, rgb: &[(f32, f32, f32)], clip: Vec<f32>) -> TileOut {
    let mut y = Vec::with_capacity(tw * th);
    let mut c1p = Vec::with_capacity(tw * th);
    let mut c2p = Vec::with_capacity(tw * th);
    for &(r, g, b) in rgb {
        let (l, a, c) = to_opponent(r, g, b);
        y.push(l);
        c1p.push(a);
        c2p.push(c);
    }
    let (cw, ch) = (tw / 2, th / 2);
    let mut c1 = Vec::with_capacity(cw * ch);
    let mut c2 = Vec::with_capacity(cw * ch);
    for j in 0..ch {
        let (top, bottom) = (2 * j * tw, (2 * j + 1) * tw);
        for i in 0..cw {
            let (a, b) = (top + 2 * i, bottom + 2 * i);
            c1.push(cell_mean(c1p[a], c1p[a + 1], c1p[b], c1p[b + 1]));
            c2.push(cell_mean(c2p[a], c2p[a + 1], c2p[b], c2p[b + 1]));
        }
    }
    TileOut { y, c1, c2, clip }
}

#[inline]
fn signal(p: u16) -> f32 {
    (f32::from(p) - 1024.0) * 0.0625
}

/// An `isp_reduce` tile.
fn reduce_tile(c: &Ctx<'_>, ox: Range<u32>, oy: Range<u32>) -> TileOut {
    let (tw, th) = (ox.len(), oy.len());
    let pr = c.plane.rect();
    let pw = pr.width as usize;
    let (values, flags) = (c.plane.values(), c.plane.flags());
    let xt: Vec<[Taps<'_>; 2]> = ox
        .clone()
        .filter_map(|o| Some([c.x.taps(o, 0)?, c.x.taps(o, 1)?]))
        .collect();
    let (sy0, sy1) = c.y.span(oy.clone()).unwrap_or((pr.y, pr.y));
    let rows = (sy1 - sy0) as usize;
    let k = tw * 2;
    // Horizontal pass: per sensor row, per output and x parity.
    let mut h = vec![0.0f32; rows * k];
    let mut hc = vec![0.0f32; rows * k];
    for r in 0..rows {
        let base = (sy0 as usize + r - pr.y as usize) * pw;
        let (vrow, frow) = (&values[base..base + pw], &flags[base..base + pw]);
        for (oi, taps) in xt.iter().enumerate() {
            for (px, t) in taps.iter().enumerate() {
                let (mut acc, mut accc) = (0.0f32, 0.0f32);
                let mut x = (t.first - pr.x) as usize;
                for &w in t.weights {
                    let half = plane_half::of(vrow[x], frow[x]);
                    acc += w * signal(half & plane_half::VALUE);
                    accc += w * f32::from(half & plane_half::CLIP);
                    x += 2;
                }
                h[r * k + oi * 2 + px] = acc;
                hc[r * k + oi * 2 + px] = accc;
            }
        }
    }
    // Vertical pass and the colours.
    let mut rgb = Vec::with_capacity(tw * th);
    let mut clip = Vec::with_capacity(tw * th);
    let mut v = [vec![0.0f32; k], vec![0.0f32; k]];
    let mut vc = [vec![0.0f32; k], vec![0.0f32; k]];
    for o in oy {
        let Some(ty) = c.y.taps(o, 0).zip(c.y.taps(o, 1)) else {
            continue;
        };
        let ty = [ty.0, ty.1];
        for (py, t) in ty.iter().enumerate() {
            v[py].fill(0.0);
            vc[py].fill(0.0);
            let mut r = (t.first - sy0) as usize;
            for &w in t.weights {
                let (hrow, hcrow) = (&h[r * k..][..k], &hc[r * k..][..k]);
                for ((a, ac), (&hv, &hcv)) in v[py]
                    .iter_mut()
                    .zip(vc[py].iter_mut())
                    .zip(hrow.iter().zip(hcrow))
                {
                    *a += w * hv;
                    *ac += w * hcv;
                }
                r += 2;
            }
        }
        for (oi, taps) in xt.iter().enumerate() {
            let at = |pos: usize| v[pos >> 1][oi * 2 + (pos & 1)];
            let mut frac = 0.0f32;
            for pos in 0..4 {
                let share = taps[pos & 1].share * ty[pos >> 1].share;
                frac += share * vc[pos >> 1][oi * 2 + (pos & 1)];
            }
            clip.push(frac);
            if c.cfa.is_mono() {
                let mut m = 0.0f32;
                for pos in 0..4 {
                    m += (taps[pos & 1].share * ty[pos >> 1].share) * at(pos);
                }
                rgb.push((m, m, m));
            } else {
                let [pr_, pgr, pgb, pb] = c.pos;
                rgb.push((at(pr_), (at(pgr) + at(pgb)) * 0.5, at(pb)));
            }
        }
    }
    finish_tile(tw, th, &rgb, clip)
}

/// An `isp_full` tile.
fn full_tile(c: &Ctx<'_>, ox: Range<u32>, oy: Range<u32>) -> TileOut {
    let (tw, th) = (ox.len(), oy.len());
    let pr = c.plane.rect();
    let xt: Vec<Taps<'_>> = ox.clone().filter_map(|o| c.x.taps(o, 0)).collect();
    let (sx0, sx1) = c.x.span(ox).unwrap_or((pr.x, pr.x));
    let (sy0, sy1) = c.y.span(oy.clone()).unwrap_or((pr.y, pr.y));
    let region = Rect {
        x: sx0,
        y: sy0,
        width: sx1 - sx0,
        height: sy1 - sy0,
    };
    let mut d = RegionRgb::new();
    demosaic(c.plane, &c.demosaic, region, &mut d);
    let (rw, rh) = (region.width as usize, region.height as usize);
    let src = [&d.r, &d.g, &d.b, &d.clip];
    // Horizontal pass: channel-major, `tw` per row.
    let mut h: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; rh * tw]);
    for (ch, plane) in src.iter().enumerate() {
        for r in 0..rh {
            let row = &plane[r * rw..][..rw];
            let out = &mut h[ch][r * tw..][..tw];
            for (o, t) in out.iter_mut().zip(&xt) {
                let mut acc = 0.0f32;
                let taps = &row[(t.first - sx0) as usize..];
                for (&w, &s) in t.weights.iter().zip(taps) {
                    acc += w * s;
                }
                *o = acc;
            }
        }
    }
    // Vertical pass.
    let mut rgb = Vec::with_capacity(tw * th);
    let mut clip = Vec::with_capacity(tw * th);
    let mut v: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0f32; tw]);
    for o in oy {
        let Some(t) = c.y.taps(o, 0) else {
            continue;
        };
        let r0 = (t.first - sy0) as usize;
        for (acc, hp) in v.iter_mut().zip(&h) {
            acc.fill(0.0);
            for (j, &w) in t.weights.iter().enumerate() {
                for (a, &hv) in acc.iter_mut().zip(&hp[(r0 + j) * tw..][..tw]) {
                    *a += w * hv;
                }
            }
        }
        let [vr, vg, vb, vc] = &v;
        rgb.extend(vr.iter().zip(vg).zip(vb).map(|((&r, &g), &b)| (r, g, b)));
        clip.extend_from_slice(vc);
    }
    finish_tile(tw, th, &rgb, clip)
}
