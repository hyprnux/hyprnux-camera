// S5 by demosaic (isp_s5_full): the demosaic over the chunk's sensor span
// widened by DEMOSAIC_HALO, reflected about the sensor rectangle: the
// balanced green and then green at red and blue sites in G, the guided
// residuals at red and blue sites in RES, then R, G, B and the 3x3 clipped
// fraction of every span pixel (D, over G and RES once read), with the
// quad blend in the dark when SPEC_COLOUR asks for it (mono: one channel),
// then the separable resampling, taps one apart, per output.
//
// `stage` (STAGE_WORDS) holds first the chunk's extended region, reflected,
// one plane half per pixel (s5_stage), which `em` and `eclip` read; then
// the chroma staging of step 5 (two words per output of a chunk).
//
// Steps 1-4 address the extended region by its linear index i = ey·w + ex
// (w = e.w), a tap at (dx, dy) being i + dy·w + dx: no multiply per tap.
// The loops over a region find each round's row and column by a Walk, one
// division per loop instead of one per round.

const E_ROUNDS: u32 = (E_MAX + WG - 1u) / WG;
const SPAN_MAX: u32 = E_MAX / 2u;
const SPAN_ROUNDS: u32 = (SPAN_MAX + WG - 1u) / WG;

var<workgroup> stage: array<u32, STAGE_WORDS>;

// The demosaic region: the span widened by the halo, its origin (absolute,
// may be negative) and size.
struct Ext {
    x0: i32,
    y0: i32,
    w: u32,
    h: u32,
    px0: u32,
    py0: u32,
    lo_x: i32,
    hi_x: i32,
    lo_y: i32,
    hi_y: i32,
}

// The row and column of index k = lid + r·WG in a region `w` wide, round
// after round: WG = q·w + m, so the next round's column is col + m (less w
// with a carry into the row) and its row row + q (+ the carry).
struct Walk {
    row: u32,
    col: u32,
    q: u32,
    m: u32,
}

fn walk_of(lid: u32, w: u32) -> Walk {
    var k: Walk;
    k.row = lid / w;
    k.col = lid - k.row * w;
    k.q = WG / w;
    k.m = WG - k.q * w;
    return k;
}

fn walk_on(k: Walk, w: u32) -> Walk {
    var n = k;
    n.col = k.col + k.m;
    n.row = k.row + k.q;
    if (n.col >= w) {
        n.col -= w;
        n.row += 1u;
    }
    return n;
}

fn reflect_into(v: i32, lo: i32, hi: i32) -> u32 {
    var r = v;
    if (v < lo) {
        r = 2 * lo - v;
    } else if (v >= hi) {
        r = 2 * (hi - 1) - v;
    }
    return u32(clamp(r, lo, hi - 1));
}

// The extended region: the plane half of every extended pixel, reflected
// about the sensor rectangle, staged once in `stage` (dead until step 5's
// chroma staging) at ey·w + ex, so a tap of steps 1-4 is one workgroup
// load of the half the global plane holds.
fn s5_stage(lid: u32, e: Ext, t: Plane, n: u32, w0: Walk) {
    var wk = w0;
    for (var r = 0u; r < E_ROUNDS; r++) {
        let k = lid + r * WG;
        if (k < n) {
            let x = reflect_into(e.x0 + i32(wk.col), e.lo_x, e.hi_x);
            let y = reflect_into(e.y0 + i32(wk.row), e.lo_y, e.hi_y);
            stage[k] = plane_half(plane_index(t, x, y));
        }
        wk = walk_on(wk, e.w);
    }
    workgroupBarrier();
}

// The staged value and clip bit of extended pixel i = ey·w + ex. Every tap
// of steps 1-4 lies inside the extended region (the `inside` tests and the
// halo keep it there).
fn em(i: u32) -> f32 {
    return signal(stage[i] & PH_VALUE);
}

fn eclip(i: u32) -> u32 {
    return stage[i] & PH_CLIP;
}

// The CFA position of extended pixel (ex, ey), from its absolute parity.
fn epos(e: Ext, ex: u32, ey: u32) -> u32 {
    return ((e.px0 + ex) & 1u) + 2u * ((e.py0 + ey) & 1u);
}

fn colour_of(p: u32) -> u32 {
    if (p == position(0u)) {
        return 0u;
    }
    if (p == position(3u)) {
        return 2u;
    }
    return 1u;
}

fn g_at(i: u32) -> f32 {
    return fget(M_SCRATCH + i);
}

fn res_at(i: u32) -> f32 {
    return fget(M_SCRATCH + E_MAX + i);
}

// Step 1: the Gr/Gb balance at green sites (else the sample) into G.
fn balanced(e: Ext, ex: u32, ey: u32, i: u32) -> f32 {
    let m = em(i);
    let inside = ex >= 2u && ex + 2u < e.w && ey >= 2u && ey + 2u < e.h;
    if (!inside || colour_of(epos(e, ex, ey)) != 1u) {
        return m;
    }
    let w = e.w;
    let n = i - 2u * w;
    let s = i + 2u * w;
    let same = em(n - 2u) + em(n) + em(n + 2u)
        + em(i - 2u) + m + em(i + 2u)
        + em(s - 2u) + em(s) + em(s + 2u);
    let ms = same * (1.0 / 9.0);
    let mo = ((em(i - w - 1u) + em(i - w + 1u))
        + (em(i + w - 1u) + em(i + w + 1u))) * 0.25;
    let delta = ms - mo;
    let variance = noise_variance(P_SAMPLE_NOISE, (ms + mo) * 0.5);
    let sd = sqrt(variance * (13.0 / 36.0));
    let k = clamp(2.0 - abs(delta) / (pf(P_BALANCE_K) * sd), 0.0, 1.0);
    return m - 0.5 * k * delta;
}

fn direction_weight(grad: f32, inv_s: f32) -> f32 {
    let w = pf(P_DIRECTION_EPS) + grad * inv_s;
    return 1.0 / (w * w);
}

// Step 2: green at a red or blue site.
fn green_at(e: Ext, i: u32) -> f32 {
    let w = e.w;
    let c = em(i);
    let ge = g_at(i + 1u);
    let gw = g_at(i - 1u);
    let gn = g_at(i - w);
    let gs = g_at(i + w);
    let me = em(i + 2u);
    let mw = em(i - 2u);
    let mn = em(i - 2u * w);
    let ms = em(i + 2u * w);
    let de = ge - 0.5 * (c + me);
    let dw = gw - 0.5 * (c + mw);
    let dn = gn - 0.5 * (c + mn);
    let ds = gs - 0.5 * (c + ms);
    let hc = abs(ge - gw);
    let vc = abs(gn - gs);
    let grad_e = abs(me - c) + hc + abs(g_at(i + 3u) - ge);
    let grad_w = abs(mw - c) + hc + abs(g_at(i - 3u) - gw);
    let grad_n = abs(mn - c) + vc + abs(g_at(i - 3u * w) - gn);
    let grad_s = abs(ms - c) + vc + abs(g_at(i + 3u * w) - gs);
    let level = ((ge + gw) + (gn + gs)) * 0.25;
    let inv_s = 1.0 / sqrt(noise_variance(P_SAMPLE_NOISE, level));
    let we = direction_weight(grad_e, inv_s);
    let ww = direction_weight(grad_w, inv_s);
    let wn = direction_weight(grad_n, inv_s);
    let ws = direction_weight(grad_s, inv_s);
    let num = we * de + ww * dw + wn * dn + ws * ds;
    let den = we + ww + wn + ws;
    return c + num / den;
}

// The 5x5 window's offsets on `site`'s positions, from pixel position
// `pos`: per axis {-2, 0, 2} on the same parity, {-1, 1} on the other.
fn site_offset(rel: u32, k: u32) -> i32 {
    return select(2 * i32(k) - 2, 2 * i32(k) - 1, rel == 1u);
}

// Column j of a row of `w` pixels, its even columns first: the pixels of
// one CFA column parity are consecutive invocations, so that a SIMD thread
// runs one site class and the steps' branches and loop counts are uniform
// in it. Each pixel keeps its own arithmetic and its own words.
fn split_column(j: u32, w: u32) -> u32 {
    let half = (w + 1u) / 2u;
    return select(2u * (j - half) + 1u, 2u * j, j < half);
}

// Step 3: the guided regression of colour `site` on G at (ex, ey), index
// i. Each window shape gets its own copy (guided_window), whose loop
// counts are then constants, so the compiler unrolls them; inv_n stays
// the one value chosen here.
fn guided(e: Ext, ex: u32, ey: u32, i: u32, site: u32) -> f32 {
    let rel = epos(e, ex, ey) ^ site;
    let inv_n = select(select(1.0 / 6.0, 1.0 / 9.0, rel == 0u), 0.25, rel == 3u);
    var h = 0.0;
    switch rel {
        case 0u: {
            h = guided_window(e, i, 0u, 0u, inv_n, false);
        }
        case 1u: {
            h = guided_window(e, i, 1u, 0u, inv_n, true);
        }
        case 2u: {
            h = guided_window(e, i, 0u, 1u, inv_n, true);
        }
        default: {
            h = guided_window(e, i, 1u, 1u, inv_n, true);
        }
    }
    return h;
}

// The guided regression over the window of `site`'s positions offset by
// (rx, ry) from pixel i's parity: 3 - rx columns by 3 - ry rows. `pin`
// fuses each deviation term into its running sum explicitly: the
// compiler fuses an unrolled sum's first two terms the other way round
// from a loop's, and the 3x3 window (step 3's) was always unrolled while
// the others were loops.
fn guided_window(e: Ext, i: u32, rx: u32, ry: u32, inv_n: f32, pin: bool) -> f32 {
    let nx = 3u - rx;
    let ny = 3u - ry;
    let w = i32(e.w);
    var sg = 0.0;
    var sc = 0.0;
    for (var j = 0u; j < ny; j++) {
        let y = i32(i) + site_offset(ry, j) * w;
        for (var k = 0u; k < nx; k++) {
            let x = u32(y + site_offset(rx, k));
            sg += g_at(x);
            sc += em(x);
        }
    }
    let mg = sg * inv_n;
    let mc = sc * inv_n;
    var vg = 0.0;
    var cv = 0.0;
    for (var j = 0u; j < ny; j++) {
        let y = i32(i) + site_offset(ry, j) * w;
        for (var k = 0u; k < nx; k++) {
            let x = u32(y + site_offset(rx, k));
            let dg = g_at(x) - mg;
            if (pin) {
                vg = fma(dg, dg, vg);
                cv = fma(dg, em(x) - mc, cv);
            } else {
                vg += dg * dg;
                cv += dg * (em(x) - mc);
            }
        }
    }
    let reg = max(vg * inv_n + pf(P_GUIDED_EPS) * noise_variance(P_SAMPLE_NOISE, mg), 1e-6);
    let a = (cv * inv_n) / reg;
    let b = mc - a * mg;
    return a * g_at(i) + b;
}

// Step 4: one colour at (ex, ey), index i, from its guided estimate and
// the neighbouring residuals.
fn interpolated(e: Ext, ex: u32, ey: u32, i: u32, site: u32) -> f32 {
    let rel = epos(e, ex, ey) ^ site;
    if (rel == 0u) {
        return em(i);
    }
    let h = guided(e, ex, ey, i, site);
    let w = e.w;
    if (rel == 1u) {
        return h + 0.5 * (res_at(i - 1u) + res_at(i + 1u));
    }
    if (rel == 2u) {
        return h + 0.5 * (res_at(i - w) + res_at(i + w));
    }
    return h + 0.25 * ((res_at(i - w - 1u) + res_at(i - w + 1u))
        + (res_at(i + w - 1u) + res_at(i + w + 1u)));
}

// The quad-level R, G, B of the 2x2 quad whose top-left has index q.
fn quad_rgb(e: Ext, q: u32) -> vec3<f32> {
    let pr = position(0u);
    let pgr = position(1u);
    let pgb = position(2u);
    let pb = position(3u);
    let r = em(q + (pr & 1u) + select(0u, e.w, (pr >> 1u) != 0u));
    let gr = em(q + (pgr & 1u) + select(0u, e.w, (pgr >> 1u) != 0u));
    let gb = em(q + (pgb & 1u) + select(0u, e.w, (pgb >> 1u) != 0u));
    let b = em(q + (pb & 1u) + select(0u, e.w, (pb >> 1u) != 0u));
    return vec3<f32>(r, 0.5 * (gr + gb), b);
}

// R, G, B and the clipped fraction of extended pixel (ex, ey), index i.
fn demosaiced(e: Ext, ex: u32, ey: u32, i: u32) -> vec4<f32> {
    let w = e.w;
    let top = i - w - 1u;
    var n9 = 0u;
    for (var dy = 0u; dy < 3u; dy++) {
        for (var dx = 0u; dx < 3u; dx++) {
            n9 += eclip(top + dy * w + dx);
        }
    }
    let clip = f32(n9) * (1.0 / 9.0);
    if (SPEC_COLOUR == COLOUR_MONO) {
        let m = em(i);
        return vec4<f32>(m, m, m, clip);
    }
    var r = interpolated(e, ex, ey, i, position(0u));
    var g = g_at(i);
    var b = interpolated(e, ex, ey, i, position(3u));
    let hi = pf(P_QUAD_BLEND + 1u);
    if (SPEC_COLOUR == COLOUR_QUAD_BLEND) {
        let inv_range = 1.0 / (hi - pf(P_QUAD_BLEND));
        let pos = epos(e, ex, ey);
        let kx = pos & 1u;
        let ky = pos >> 1u;
        let ta = i - kx - select(0u, w, ky != 0u);
        let ha = select(ta + 2u, ta - 2u, kx == 0u);
        let up = ky == 0u;
        let va = select(ta + 2u * w, ta - 2u * w, up);
        let da = select(ha + 2u * w, ha - 2u * w, up);
        let qa = quad_rgb(e, ta);
        let qh = quad_rgb(e, ha);
        let qv = quad_rgb(e, va);
        let qd = quad_rgb(e, da);
        let q = 0.75 * (0.75 * qa + 0.25 * qh) + 0.25 * (0.75 * qv + 0.25 * qd);
        let level = (q.x + 2.0 * q.y + q.z) * 0.25;
        let beta = clamp((hi - level) * inv_range, 0.0, 1.0);
        if (beta > 0.0) {
            r += beta * (q.x - r);
            g += beta * (q.y - g);
            b += beta * (q.z - b);
        }
    }
    return vec4<f32>(r, g, b, clip);
}

fn s5_chunk(lid: u32, f: FTile, ch: Chunk, t: Plane) {
    let rect_x = params[P_SENSOR_RECT];
    let rect_y = params[P_SENSOR_RECT + 1u];
    var e: Ext;
    e.x0 = i32(ch.sx0) - i32(DEMOSAIC_HALO);
    e.y0 = i32(ch.sy0) - i32(DEMOSAIC_HALO);
    e.w = ch.sx1 - ch.sx0 + 2u * DEMOSAIC_HALO;
    e.h = ch.sy1 - ch.sy0 + 2u * DEMOSAIC_HALO;
    e.px0 = ch.sx0 & 1u;
    e.py0 = ch.sy0 & 1u;
    e.lo_x = i32(rect_x);
    e.hi_x = i32(rect_x + params[P_SENSOR_RECT + 2u]);
    e.lo_y = i32(rect_y);
    e.hi_y = i32(rect_y + params[P_SENSOR_RECT + 3u]);
    let n = e.w * e.h;
    let w0 = walk_of(lid, e.w);
    s5_stage(lid, e, t, n, w0);
    let colour = SPEC_COLOUR != COLOUR_MONO;
    let pr = position(0u);
    let pb = position(3u);
    // Steps 1-4 take their pixels by rows, each row's even columns first
    // (split_column): round r's pixel is (ex, ey), index k - col + ex.
    if (colour) {
        var wk = w0;
        for (var r = 0u; r < E_ROUNDS; r++) {
            let k = lid + r * WG;
            if (k < n) {
                let ey = wk.row;
                let ex = split_column(wk.col, e.w);
                let i = k - wk.col + ex;
                fset(M_SCRATCH + i, balanced(e, ex, ey, i));
            }
            wk = walk_on(wk, e.w);
        }
        workgroupBarrier();
        wk = w0;
        for (var r = 0u; r < E_ROUNDS; r++) {
            let k = lid + r * WG;
            if (k < n) {
                let ey = wk.row;
                let ex = split_column(wk.col, e.w);
                let i = k - wk.col + ex;
                let inside = ex >= 5u && ex + 5u < e.w && ey >= 5u && ey + 5u < e.h;
                if (inside && colour_of(epos(e, ex, ey)) != 1u) {
                    fset(M_SCRATCH + i, green_at(e, i));
                }
            }
            wk = walk_on(wk, e.w);
        }
        workgroupBarrier();
        wk = w0;
        for (var r = 0u; r < E_ROUNDS; r++) {
            let k = lid + r * WG;
            if (k < n) {
                let ey = wk.row;
                let ex = split_column(wk.col, e.w);
                let i = k - wk.col + ex;
                let inside = ex >= 7u && ex + 7u < e.w && ey >= 7u && ey + 7u < e.h;
                let p = epos(e, ex, ey);
                if (inside && (p == pr || p == pb)) {
                    fset(M_SCRATCH + E_MAX + i, em(i) - guided(e, ex, ey, i, p));
                }
            }
            wk = walk_on(wk, e.w);
        }
        workgroupBarrier();
    }
    // Step 4 into registers, then D over G and RES.
    let sw = ch.sx1 - ch.sx0;
    let span = sw * (ch.sy1 - ch.sy0);
    let s0 = walk_of(lid, sw);
    var sk = s0;
    var d: array<vec4<f32>, SPAN_ROUNDS>;
    for (var r = 0u; r < SPAN_ROUNDS; r++) {
        let k = lid + r * WG;
        if (k < span) {
            let sx = split_column(sk.col, sw) + DEMOSAIC_HALO;
            let sy = sk.row + DEMOSAIC_HALO;
            d[r] = demosaiced(e, sx, sy, sy * e.w + sx);
        }
        sk = walk_on(sk, sw);
    }
    workgroupBarrier();
    sk = s0;
    for (var r = 0u; r < SPAN_ROUNDS; r++) {
        let k = lid + r * WG;
        if (k < span) {
            let at = k - sk.col + split_column(sk.col, sw);
            for (var c = 0u; c < 4u; c++) {
                fset(M_SCRATCH + 4u * at + c, d[r][c]);
            }
        }
        sk = walk_on(sk, sw);
    }
    workgroupBarrier();
    // Step 5: resampling, horizontal sums first; chroma staged in `stage`.
    let cw = ch.b - ch.a;
    let outs = cw * (ch.d - ch.c);
    let wx = tables[F_WEIGHTS_X];
    let wy = tables[F_WEIGHTS_Y];
    let sx = 3u + tables[F_TAPS_X];
    let sy = 3u + tables[F_TAPS_Y];
    var ok = walk_of(lid, cw);
    for (var r = 0u; r < CHUNK_OUT_ROUNDS; r++) {
        let k = lid + r * WG;
        if (k < outs) {
            let ox = ch.a + ok.col;
            let oy = ch.c + ok.row;
            let ex = wx + ox * sx;
            let ey = wy + oy * sy;
            let fx = tables[ex] - ch.sx0;
            let nx = tables[ex + 1u];
            let fy = tables[ey] - ch.sy0;
            let ny = tables[ey + 1u];
            var acc = vec4<f32>(0.0);
            for (var j = 0u; j < MAX_TAPS; j++) {
                if (j >= ny) {
                    break;
                }
                let base = M_SCRATCH + 4u * ((fy + j) * sw + fx);
                var h = vec4<f32>(0.0);
                for (var i = 0u; i < MAX_TAPS; i++) {
                    if (i >= nx) {
                        break;
                    }
                    let at = base + 4u * i;
                    let s = vec4<f32>(fget(at), fget(at + 1u), fget(at + 2u), fget(at + 3u));
                    h += tf32(ex + 3u + i) * s;
                }
                acc += tf32(ey + 3u + j) * h;
            }
            let c = s5_store(f, ox, oy, acc.xyz, acc.w);
            stage[2u * k] = bitcast<u32>(c.x);
            stage[2u * k + 1u] = bitcast<u32>(c.y);
        }
        ok = walk_on(ok, cw);
    }
    workgroupBarrier();
    let cells = outs / 4u;
    let ccw = cw / 2u;
    if (lid < cells) {
        let cyl = lid / ccw;
        let cxl = lid - cyl * ccw;
        let a = 2u * (2u * cyl * cw + 2u * cxl);
        let b = a + 2u * cw;
        let c1 = cell_mean(bitcast<f32>(stage[a]), bitcast<f32>(stage[a + 2u]), bitcast<f32>(stage[b]), bitcast<f32>(stage[b + 2u]));
        let c2 = cell_mean(bitcast<f32>(stage[a + 1u]), bitcast<f32>(stage[a + 3u]), bitcast<f32>(stage[b + 1u]), bitcast<f32>(stage[b + 3u]));
        s5_store_cell(f, ch.a / 2u + cxl, ch.c / 2u + cyl, c1, c2);
    }
}
