//! S5's full-size demosaic: RGB at every sensor pixel of a region, for the
//! `isp_full` modes (area or cubic resampling, or the demosaic alone).
//!
//! The method follows the decision record and the papers it cites, written
//! from them: directional colour differences fused with soft weights
//! (gradient-based threshold-free colour filter array interpolation, GBTF,
//! 2010), red and blue by residual interpolation (RI, 2013; MLRI, 2014) with
//! a guided-filter regression on the full green (guided image filtering,
//! 2010). Nothing decides hard: every weight is a smooth function of
//! noise-normalised differences, because the remosaicked 4-cell noise is
//! correlated and cyclo-stationary and a hard switch would print its
//! pattern. In signal DN (black 0, values signed), per region:
//!
//! 1. **Gr/Gb balance** (green sites): `mₛ` = the mean of the 9 same-type
//!    greens at offsets `{−2, 0, 2}²`, `mₒ` = the mean of the 4 other-type
//!    greens at `(±1, ±1)`, `Δ = mₛ − mₒ`, `σ_Δ² = σ²(½(mₛ + mₒ))·13/36`;
//!    `f = clamp(2 − |Δ|/(k_b·σ_Δ), 0, 1)` and `G′ = G − ½·f·Δ`. Both greens
//!    move toward their common mean where the difference is a DC offset
//!    (flat areas); an edge gives a large `|Δ|` and no correction.
//! 2. **Green at red and blue sites**: for each direction `d` (E, W, N, S)
//!    the colour difference `Δ_E = G(x+1) − ½(c(x) + c(x+2))` and the
//!    gradient `D_E = |c(x+2) − c(x)| + |G(x+1) − G(x−1)| + |G(x+3) −
//!    G(x+1)|` (likewise W, N, S); `σ_L` at `L` = the mean of the four green
//!    neighbours; `w_d = 1/(ε + D_d/σ_L)²` and `G = c + Σw_dΔ_d / Σw_d`
//!    (sums in the order E, W, N, S).
//! 3. **Red and blue** (each the same way, `C` its samples): at every pixel
//!    a guided regression over the `C` sites of the 5x5 window, two-pass:
//!    means `m_G`, `m_C`, then `var_G`, `cov` about them;
//!    `a = cov/max(var_G + ε_gf·σ²(m_G), floor)`, `b = m_C − a·m_G`,
//!    `Ĉ = a·G + b`. The residual `C − Ĉ` at the `C` sites is interpolated
//!    bilinearly (the horizontal pair, the vertical pair or the four
//!    diagonals) and added to `Ĉ`; at its own sites `C` is the sample.
//! 4. **Quad blend** (a 4-cell sensor with the blend on): the quad-level
//!    reconstruction `Q` (each 2x2 Bayer quad's R, ½(Gr + Gb), B, upsampled
//!    bilinearly with weights ¾ and ¼ per axis) and its level
//!    `L = (Q_R + 2Q_G + Q_B)/4`; `β = clamp((hi − L)/(hi − lo), 0, 1)` and
//!    `out = D + β·(Q − D)`: below `lo` the output is `Q`, because there the
//!    remosaic behaves like binning.
//! 5. **Clipped fraction**: the clipped samples of the 3x3 neighbourhood
//!    over 9, which S5's resampling carries to the output for S8.
//!
//! Mono: no demosaic, `R = G = B` = the sample.
//!
//! Each step reads its inputs at most 2, 3, 2 and 1 pixels away, 8 in all
//! (the planner's `DEMOSAIC_HALO`), so a region is computed from its samples
//! widened by 8, reflected about the plane's edges where the plane stops
//! (`x′ = 2·lo − x`, `x′ = 2·(hi − 1) − x`, which keep the Bayer phase), and
//! its result does not depend on where the tiles fall. Noise variances come
//! from one S2 sample's model `σ² = a·max(level, 0) + b`, floored.

use super::opponent::noise_variance;
use super::plane::SensorPlane;
use crate::abi::plane_half;
use crate::layout::{Cfa, Channel, Rect};
use crate::plan::DEMOSAIC_HALO;

const HALO: usize = DEMOSAIC_HALO as usize;

/// The demosaic's constants for one frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DemosaicParams {
    pub cfa: Cfa,
    /// ε of the direction weights, in noise σ.
    pub direction_eps: f32,
    /// k of the Gr/Gb balance.
    pub balance_k: f32,
    /// The guided regression's ε, in noise variances.
    pub guided_eps: f32,
    /// `(lo, hi)` in signal DN, on a 4-cell sensor with the blend on.
    pub quad_blend: Option<(f32, f32)>,
    /// One S2 sample's noise `(a, b)`.
    pub noise: (f32, f32),
}

/// A demosaicked region: R, G, B (signal DN) and the clipped fraction,
/// row-major over `rect`.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionRgb {
    pub rect: Rect,
    pub r: Vec<f32>,
    pub g: Vec<f32>,
    pub b: Vec<f32>,
    pub clip: Vec<f32>,
}

impl RegionRgb {
    /// An empty region, grown by [`demosaic`] as needed.
    pub fn new() -> RegionRgb {
        RegionRgb {
            rect: Rect {
                x: 0,
                y: 0,
                width: 0,
                height: 0,
            },
            r: Vec::new(),
            g: Vec::new(),
            b: Vec::new(),
            clip: Vec::new(),
        }
    }
}

impl Default for RegionRgb {
    fn default() -> RegionRgb {
        RegionRgb::new()
    }
}

/// `v` reflected into `lo..hi`.
fn reflect(v: i64, lo: i64, hi: i64) -> i64 {
    let r = if v < lo {
        2 * lo - v
    } else if v >= hi {
        2 * (hi - 1) - v
    } else {
        v
    };
    r.clamp(lo, hi - 1)
}

/// The plane's samples over the region widened by the halo, as stored for
/// S5 (crate::abi::plane_half): signal values and clipped flags (0 or 1),
/// `ew` per row.
struct Extended {
    ew: usize,
    eh: usize,
    /// The absolute parity of the first column and row.
    px0: usize,
    py0: usize,
    m: Vec<f32>,
    clipped: Vec<u8>,
}

fn extend(plane: &SensorPlane, region: Rect) -> Extended {
    let pr = plane.rect();
    let (ew, eh) = (
        region.width as usize + 2 * HALO,
        region.height as usize + 2 * HALO,
    );
    let ex0 = i64::from(region.x) - HALO as i64;
    let ey0 = i64::from(region.y) - HALO as i64;
    let cols: Vec<usize> = (0..ew as i64)
        .map(|i| {
            (reflect(ex0 + i, i64::from(pr.x), i64::from(pr.right())) - i64::from(pr.x)) as usize
        })
        .collect();
    let (values, flags) = (plane.values(), plane.flags());
    let pw = pr.width as usize;
    let mut m = Vec::with_capacity(ew * eh);
    let mut clipped = Vec::with_capacity(ew * eh);
    for j in 0..eh as i64 {
        let row = (reflect(ey0 + j, i64::from(pr.y), i64::from(pr.bottom())) - i64::from(pr.y))
            as usize
            * pw;
        let (vrow, frow) = (&values[row..row + pw], &flags[row..row + pw]);
        for &c in &cols {
            let half = plane_half::of(vrow[c], frow[c]);
            m.push((f32::from(half & plane_half::VALUE) - 1024.0) * 0.0625);
            clipped.push((half & plane_half::CLIP) as u8);
        }
    }
    Extended {
        ew,
        eh,
        px0: ex0.rem_euclid(2) as usize,
        py0: ey0.rem_euclid(2) as usize,
        m,
        clipped,
    }
}

/// What a CFA position holds: 0 red, 1 green, 2 blue.
fn colour(cfa: Cfa, pos: usize) -> usize {
    match cfa.channel(pos) {
        Some(Channel::R) => 0,
        Some(Channel::B) => 2,
        _ => 1,
    }
}

/// The 5x5 window offsets landing on one colour's sites, per pixel position.
struct SiteOffsets {
    offsets: [[isize; 9]; 4],
    count: [usize; 4],
    inv_count: [f32; 4],
}

fn site_offsets(site: usize, ew: usize) -> SiteOffsets {
    let mut s = SiteOffsets {
        offsets: [[0; 9]; 4],
        count: [0; 4],
        inv_count: [0.0; 4],
    };
    for pos in 0..4 {
        let (kx, ky) = ((pos & 1) as isize, (pos >> 1) as isize);
        for dy in -2isize..=2 {
            for dx in -2isize..=2 {
                let on = (kx + dx).rem_euclid(2) as usize == (site & 1)
                    && (ky + dy).rem_euclid(2) as usize == (site >> 1);
                if on {
                    s.offsets[pos][s.count[pos]] = dy * ew as isize + dx;
                    s.count[pos] += 1;
                }
            }
        }
        s.inv_count[pos] = 1.0 / s.count[pos] as f32;
    }
    s
}

#[inline]
fn at(buf: &[f32], idx: usize, d: isize) -> f32 {
    buf[(idx as isize + d) as usize]
}

/// Demosaics `region` (inside the plane's rectangle) into `out`.
pub fn demosaic(plane: &SensorPlane, p: &DemosaicParams, region: Rect, out: &mut RegionRgb) {
    let e = extend(plane, region);
    let (rw, rh) = (region.width as usize, region.height as usize);
    let n = rw * rh;
    out.rect = region;
    for v in [&mut out.r, &mut out.g, &mut out.b, &mut out.clip] {
        v.clear();
        v.resize(n, 0.0);
    }
    let ew = e.ew;
    let pos_of = |ex: usize, ey: usize| ((e.px0 + ex) & 1) + 2 * ((e.py0 + ey) & 1);
    for j in 0..rh {
        for i in 0..rw {
            let idx = (j + HALO) * ew + i + HALO;
            let mut n9 = 0u32;
            for dy in [-(ew as isize), 0, ew as isize] {
                for dx in [-1isize, 0, 1] {
                    n9 += u32::from(e.clipped[(idx as isize + dy + dx) as usize]);
                }
            }
            out.clip[j * rw + i] = n9 as f32 * (1.0 / 9.0);
        }
    }
    if p.cfa.is_mono() {
        for j in 0..rh {
            let src = &e.m[(j + HALO) * ew + HALO..][..rw];
            out.r[j * rw..][..rw].copy_from_slice(src);
            out.g[j * rw..][..rw].copy_from_slice(src);
            out.b[j * rw..][..rw].copy_from_slice(src);
        }
        return;
    }
    let col: [usize; 4] = std::array::from_fn(|pos| colour(p.cfa, pos));
    let m = &e.m;
    // The column parity holding green in each row parity.
    let green_col = |ry: usize| if col[2 * ry] == 1 { 0 } else { 1 };
    let start = |ex: usize, ey: usize, green: bool| {
        let want = if green {
            green_col((e.py0 + ey) & 1)
        } else {
            1 - green_col((e.py0 + ey) & 1)
        };
        if (e.px0 + ex) & 1 == want {
            ex
        } else {
            ex + 1
        }
    };

    // 1. Gr/Gb balance.
    let mut g0 = m.clone();
    let k_b = p.balance_k;
    for ey in 2..e.eh - 2 {
        let mut ex = start(2, ey, true);
        while ex < ew - 2 {
            let idx = ey * ew + ex;
            let (up2, dn2) = (idx - 2 * ew, idx + 2 * ew);
            let same = m[up2 - 2]
                + m[up2]
                + m[up2 + 2]
                + m[idx - 2]
                + m[idx]
                + m[idx + 2]
                + m[dn2 - 2]
                + m[dn2]
                + m[dn2 + 2];
            let ms = same * (1.0 / 9.0);
            let mo =
                ((m[idx - ew - 1] + m[idx - ew + 1]) + (m[idx + ew - 1] + m[idx + ew + 1])) * 0.25;
            let delta = ms - mo;
            let var = noise_variance(p.noise, (ms + mo) * 0.5);
            let sd = (var * (13.0 / 36.0)).sqrt();
            let f = (2.0 - delta.abs() / (k_b * sd)).clamp(0.0, 1.0);
            g0[idx] = m[idx] - 0.5 * f * delta;
            ex += 2;
        }
    }

    // 2. Green at red and blue sites.
    let mut gf = g0.clone();
    let eps = p.direction_eps;
    for ey in 5..e.eh - 5 {
        let mut ex = start(5, ey, false);
        while ex < ew - 5 {
            let idx = ey * ew + ex;
            let c = m[idx];
            let (ge, gw, gn, gs) = (g0[idx + 1], g0[idx - 1], g0[idx - ew], g0[idx + ew]);
            let de = ge - 0.5 * (c + m[idx + 2]);
            let dw = gw - 0.5 * (c + m[idx - 2]);
            let dn = gn - 0.5 * (c + m[idx - 2 * ew]);
            let ds = gs - 0.5 * (c + m[idx + 2 * ew]);
            let hc = (ge - gw).abs();
            let vc = (gn - gs).abs();
            let grad_e = (m[idx + 2] - c).abs() + hc + (g0[idx + 3] - ge).abs();
            let grad_w = (m[idx - 2] - c).abs() + hc + (g0[idx - 3] - gw).abs();
            let grad_n = (m[idx - 2 * ew] - c).abs() + vc + (g0[idx - 3 * ew] - gn).abs();
            let grad_s = (m[idx + 2 * ew] - c).abs() + vc + (g0[idx + 3 * ew] - gs).abs();
            let level = ((ge + gw) + (gn + gs)) * 0.25;
            let inv_s = 1.0 / noise_variance(p.noise, level).sqrt();
            let weight = |grad: f32| {
                let t = eps + grad * inv_s;
                1.0 / (t * t)
            };
            let (we, ww, wn, ws) = (
                weight(grad_e),
                weight(grad_w),
                weight(grad_n),
                weight(grad_s),
            );
            let num = we * de + ww * dw + wn * dn + ws * ds;
            let den = we + ww + wn + ws;
            gf[idx] = c + num / den;
            ex += 2;
        }
    }

    // 3. Guided regression of red and blue on green.
    let pos_r = (0..4).find(|&q| col[q] == 0).unwrap_or(0);
    let pos_b = (0..4).find(|&q| col[q] == 2).unwrap_or(3);
    let mut hat = [vec![0.0f32; m.len()], vec![0.0f32; m.len()]];
    let geps = p.guided_eps;
    for (h, site) in hat.iter_mut().zip([pos_r, pos_b]) {
        let offs = site_offsets(site, ew);
        for ey in 7..e.eh - 7 {
            for ex in 7..ew - 7 {
                let idx = ey * ew + ex;
                let pos = pos_of(ex, ey);
                let list = &offs.offsets[pos][..offs.count[pos]];
                let inv_n = offs.inv_count[pos];
                let (mut sg, mut sc) = (0.0f32, 0.0f32);
                for &d in list {
                    sg += at(&gf, idx, d);
                    sc += at(m, idx, d);
                }
                let (mg, mc) = (sg * inv_n, sc * inv_n);
                let (mut vg, mut cv) = (0.0f32, 0.0f32);
                for &d in list {
                    let dg = at(&gf, idx, d) - mg;
                    vg += dg * dg;
                    cv += dg * (at(m, idx, d) - mc);
                }
                let (vg, cv) = (vg * inv_n, cv * inv_n);
                let reg = (vg + geps * noise_variance(p.noise, mg)).max(1e-6);
                let a = cv / reg;
                let b = mc - a * mg;
                h[idx] = a * gf[idx] + b;
            }
        }
    }

    // 4. Residuals, 5. the quad blend, into the region.
    let res = |h: &[f32], at_idx: usize| m[at_idx] - h[at_idx];
    let interp = |h: &[f32], idx: usize, pos: usize, site: usize| -> f32 {
        let rel = ((pos & 1) ^ (site & 1), (pos >> 1) ^ (site >> 1));
        match rel {
            (0, 0) => m[idx],
            (1, 0) => h[idx] + 0.5 * (res(h, idx - 1) + res(h, idx + 1)),
            (0, 1) => h[idx] + 0.5 * (res(h, idx - ew) + res(h, idx + ew)),
            _ => {
                h[idx]
                    + 0.25
                        * ((res(h, idx - ew - 1) + res(h, idx - ew + 1))
                            + (res(h, idx + ew - 1) + res(h, idx + ew + 1)))
            }
        }
    };
    let quad_offsets: [usize; 4] = std::array::from_fn(|q| (q & 1) + (q >> 1) * ew);
    let pos_gr = (0..4)
        .find(|&q| p.cfa.channel(q) == Some(Channel::Gr))
        .unwrap_or(1);
    let pos_gb = (0..4)
        .find(|&q| p.cfa.channel(q) == Some(Channel::Gb))
        .unwrap_or(2);
    let quad = |tl: usize| {
        (
            m[tl + quad_offsets[pos_r]],
            0.5 * (m[tl + quad_offsets[pos_gr]] + m[tl + quad_offsets[pos_gb]]),
            m[tl + quad_offsets[pos_b]],
        )
    };
    let blend = p.quad_blend.map(|(lo, hi)| (hi, 1.0 / (hi - lo)));
    for j in 0..rh {
        let ey = j + HALO;
        for i in 0..rw {
            let ex = i + HALO;
            let idx = ey * ew + ex;
            let pos = pos_of(ex, ey);
            let mut r = interp(&hat[0], idx, pos, pos_r);
            let mut g = gf[idx];
            let mut b = interp(&hat[1], idx, pos, pos_b);
            if let Some((hi, inv_range)) = blend {
                let (kx, ky) = (pos & 1, pos >> 1);
                let tl = idx - kx - ky * ew;
                let tl_h = if kx == 0 { tl - 2 } else { tl + 2 };
                let (tl_v, tl_d) = if ky == 0 {
                    (tl - 2 * ew, tl_h - 2 * ew)
                } else {
                    (tl + 2 * ew, tl_h + 2 * ew)
                };
                let (a, h, v, d) = (quad(tl), quad(tl_h), quad(tl_v), quad(tl_d));
                let up = |a: f32, h: f32, v: f32, d: f32| {
                    0.75 * (0.75 * a + 0.25 * h) + 0.25 * (0.75 * v + 0.25 * d)
                };
                let qr = up(a.0, h.0, v.0, d.0);
                let qg = up(a.1, h.1, v.1, d.1);
                let qb = up(a.2, h.2, v.2, d.2);
                let level = (qr + 2.0 * qg + qb) * 0.25;
                let beta = ((hi - level) * inv_range).clamp(0.0, 1.0);
                if beta > 0.0 {
                    r += beta * (qr - r);
                    g += beta * (qg - g);
                    b += beta * (qb - b);
                }
            }
            let o = j * rw + i;
            out.r[o] = r;
            out.g[o] = g;
            out.b[o] = b;
        }
    }
}
