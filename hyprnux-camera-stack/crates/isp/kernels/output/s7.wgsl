// S7, the spatial filter (crate::cpu::spatial, same arithmetic), by
// blocks: the luma bilateral on a block's four pixels from its 6x6 pixel
// window, and the joint-bilateral chroma on two cells side by side from
// their 6x5 cell window, from S6's luma, luma guide and chroma the tail
// loaded around its tile (edge-replicated, so a tap needs no clamp). Each
// pixel's or cell's sums run over its 5x5 taps row by row from (-2, -2),
// the CPU's order, with the roundings of the per-pixel form they replace:
// each tap's product fused into the numerator (num = fma(w, x, num)), and
// the first row's first two taps taken as 1 then 0 (num = fma(w0, x0, w1
// x1), the compiler's pick for that form). A window is read one row at a
// time (the sums' rows are loops the compiler keeps, and an array indexed
// by one would go to scratch memory). A filter the kernel leaves off
// (SPEC_SPATIAL_LUMA, SPEC_SPATIAL_CHROMA: crate::spec::Tail) passes S6's
// value through.

// max(0, 1 - u/8)^8.
fn range_weight(u: f32) -> f32 {
    let t = max(1.0 - u * 0.125, 0.0);
    let t2 = t * t;
    let t4 = t2 * t2;
    return t4 * t4;
}

// A window row: the six values from fmem word `at` on.
fn row6(at: u32) -> array<f32, 6> {
    return array<f32, 6>(fget(at), fget(at + 1u), fget(at + 2u), fget(at + 3u), fget(at + 4u), fget(at + 5u));
}

// S6's C1, C2 of S7 chroma's window cell `k` (in R7 cells).
fn c6(k: u32) -> vec2<f32> {
    return vec2<f32>(fget(M_C6 + 2u * k), fget(M_C6 + 2u * k + 1u));
}

// A chroma window row: the six cells from cell `k` on.
fn c6_row(k: u32) -> array<vec2<f32>, 6> {
    return array<vec2<f32>, 6>(c6(k), c6(k + 1u), c6(k + 2u), c6(k + 3u), c6(k + 4u), c6(k + 5u));
}

// A block's four bilateral sums.
struct Sums4 {
    num: vec4<f32>,
    den: vec4<f32>,
}

// One tap of the four pixels, `x` their values there, `w` its spatial
// weight.
fn tap4(s: Sums4, x: vec4<f32>, centre: vec4<f32>, inv: vec4<f32>, w: f32) -> Sums4 {
    let diff = x - centre;
    let q = diff * diff * inv;
    let wv = w * vec4<f32>(range_weight(q.x), range_weight(q.y), range_weight(q.z), range_weight(q.w));
    return Sums4(fma(wv, x, s.num), s.den + wv);
}

// A chroma pair's sums: each cell's C1, C2 numerators and the
// denominators.
struct Sums2 {
    na: vec2<f32>,
    nb: vec2<f32>,
    den: vec2<f32>,
}

// One tap of the pair, `g` its cells' guides there, `ca` and `cb` their
// chroma, `w` its spatial weight.
fn tap2(s: Sums2, g: vec2<f32>, ca: vec2<f32>, cb: vec2<f32>, gc: vec2<f32>, inv: vec2<f32>, w: f32) -> Sums2 {
    let diff = g - gc;
    let q = diff * diff * inv;
    let wv = w * vec2<f32>(range_weight(q.x), range_weight(q.y));
    return Sums2(fma(vec2<f32>(wv.x), ca, s.na), fma(vec2<f32>(wv.y), cb, s.nb), s.den + wv);
}

// S7 luma of block (u, v): cell (x0/2 - 1 + u, y0/2 + v), its pixels in
// the order (0, 0), (1, 0), (0, 1), (1, 1); 0 outside the frame. Tap row
// dy of the top pixels is window row dy, of the bottom ones row dy + 1.
fn s7_block(f: FTile, back: u32, u: u32, v: u32) -> vec4<f32> {
    let cx = f.x0 / 2u + u - 1u;
    let cy = f.y0 / 2u + v;
    if (2u * cx >= f.x1 || 2u * cy >= f.y1) {
        return vec4<f32>(0.0);
    }
    let at = M_Y6 + 2u * (v * Y7_W + u);
    let mid = at + 2u * Y7_W + 2u;
    let centre = vec4<f32>(fget(mid), fget(mid + 1u), fget(mid + Y7_W), fget(mid + Y7_W + 1u));
    if (!SPEC_SPATIAL_LUMA) {
        return centre;
    }
    var upper = row6(at);
    var lower: array<f32, 6>;
    var level = vec4<f32>(0.0);
    for (var dy = 0u; dy < 5u; dy++) {
        lower = row6(at + (dy + 1u) * Y7_W);
        for (var dx = 0u; dx < 5u; dx++) {
            level += vec4<f32>(upper[dx], upper[dx + 1u], lower[dx], lower[dx + 1u]);
        }
        upper = lower;
    }
    let k2 = pf(P_RANGE_K) * pf(P_RANGE_K);
    let off2 = pf(P_OFF_SIGMA) * pf(P_OFF_SIGMA);
    let aw = age_weight(state_age(back, f.w, cx, cy));
    var s2: vec4<f32>;
    for (var p = 0u; p < 4u; p++) {
        s2[p] = k2 * noise_variance(P_LUMA_NOISE, level[p] * (1.0 / 25.0)) * aw;
    }
    let off = s2 < vec4<f32>(off2);
    if (all(off)) {
        return centre;
    }
    let inv = 0.5 / s2;
    upper = row6(at);
    lower = row6(at + Y7_W);
    var s = Sums4(vec4<f32>(0.0), vec4<f32>(0.0));
    s = tap4(s, vec4<f32>(upper[1], upper[2], lower[1], lower[2]), centre, inv, fget(M_W7 + 1u));
    s = tap4(s, vec4<f32>(upper[0], upper[1], lower[0], lower[1]), centre, inv, fget(M_W7));
    for (var dx = 2u; dx < 5u; dx++) {
        s = tap4(s, vec4<f32>(upper[dx], upper[dx + 1u], lower[dx], lower[dx + 1u]), centre, inv, fget(M_W7 + dx));
    }
    for (var dy = 1u; dy < 5u; dy++) {
        upper = lower;
        lower = row6(at + (dy + 1u) * Y7_W);
        for (var dx = 0u; dx < 5u; dx++) {
            let x = vec4<f32>(upper[dx], upper[dx + 1u], lower[dx], lower[dx + 1u]);
            s = tap4(s, x, centre, inv, fget(M_W7 + 5u * dy + dx));
        }
    }
    return select(s.num / s.den, centre, off);
}

// The unsharp step on block (u, v)'s S7 luma `luma` (crate::cpu::spatial,
// same arithmetic), at the frame's sharpness a, skipped at 0: per pixel
// b, the 3x3 binomial of S6's luma around it (each row (l + 2c) + r, then
// ((top + 2 mid) + bottom)/16), d = L - b, t^2 = the luma noise at b times
// the cell's age weight, and L + a (d d^2/(d^2 + t^2)). The 4x4 pixels it
// reads lie inside the block's S7 window.
fn sharpen_block(f: FTile, back: u32, u: u32, v: u32, luma: vec4<f32>) -> vec4<f32> {
    let a = pf(P_SHARPNESS);
    let cx = f.x0 / 2u + u - 1u;
    let cy = f.y0 / 2u + v;
    if (a == 0.0 || 2u * cx >= f.x1 || 2u * cy >= f.y1) {
        return luma;
    }
    let mid = M_Y6 + 2u * (v * Y7_W + u) + 2u * Y7_W + 2u;
    let aw = age_weight(state_age(back, f.w, cx, cy));
    var out = luma;
    for (var p = 0u; p < 4u; p++) {
        let c = mid + (p >> 1u) * Y7_W + (p & 1u);
        let top = (fget(c - Y7_W - 1u) + 2.0 * fget(c - Y7_W)) + fget(c - Y7_W + 1u);
        let row = (fget(c - 1u) + 2.0 * fget(c)) + fget(c + 1u);
        let bottom = (fget(c + Y7_W - 1u) + 2.0 * fget(c + Y7_W)) + fget(c + Y7_W + 1u);
        let b = ((top + 2.0 * row) + bottom) * 0.0625;
        let d = luma[p] - b;
        let d2 = d * d;
        let t2 = noise_variance(P_LUMA_NOISE, b) * aw;
        out[p] = luma[p] + a * (d * d2 / (d2 + t2));
    }
    return out;
}

// S7 chroma of pair k: S7 chroma's cells (2i, j) and (2i + 1, j), frame
// cells (x0/2 - 1 + 2i, y0/2 - 1 + j) and the next, into S7C; a cell
// outside the frame is not written (S8 never reads it). Tap column dx of
// the first cell is window column dx, of the second dx + 1.
fn s7_chroma_pair(f: FTile, back: u32, k: u32) {
    let j = k / (C7_CW / 2u);
    let lc = 2u * (k - j * (C7_CW / 2u));
    let cw = i32(f.w / 2u);
    let cx = i32(f.x0 / 2u + lc) - 1;
    let cy = i32(f.y0 / 2u + j) - 1;
    let row_in = cy >= 0 && cy < i32(f.h / 2u);
    let in_a = row_in && cx >= 0 && cx < cw;
    let in_b = row_in && cx + 1 < cw;
    if (!in_a && !in_b) {
        return;
    }
    // The pair's window: from cell (lc, j) of S7 chroma's window cells.
    let at = j * R7_CW + lc;
    let mid = at + 2u * R7_CW + 2u;
    var a = c6(mid);
    var b = c6(mid + 1u);
    if (SPEC_SPATIAL_CHROMA) {
        var g: array<f32, 6>;
        var level = vec2<f32>(0.0);
        for (var r = 0u; r < 5u; r++) {
            g = row6(M_GUIDE + at + r * R7_CW);
            for (var c = 0u; c < 5u; c++) {
                level += vec2<f32>(g[c], g[c + 1u]);
            }
        }
        let k2 = pf(P_RANGE_K) * pf(P_RANGE_K);
        let off2 = pf(P_OFF_SIGMA) * pf(P_OFF_SIGMA);
        let ay = u32(clamp(cy, 0, i32(f.h / 2u) - 1));
        var s2: vec2<f32>;
        for (var i = 0u; i < 2u; i++) {
            let ax = u32(clamp(cx + i32(i), 0, cw - 1));
            s2[i] = k2 * (noise_variance(P_LUMA_NOISE, level[i] * (1.0 / 25.0)) * 0.25)
                * age_weight(state_age(back, f.w, ax, ay));
        }
        let off = s2 < vec2<f32>(off2);
        if (!all(off)) {
            let inv = 0.5 / s2;
            let gc = vec2<f32>(fget(M_GUIDE + mid), fget(M_GUIDE + mid + 1u));
            g = row6(M_GUIDE + at);
            var ch = c6_row(at);
            var s = Sums2(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
            s = tap2(s, vec2<f32>(g[1], g[2]), ch[1], ch[2], gc, inv, fget(M_W7 + 26u));
            s = tap2(s, vec2<f32>(g[0], g[1]), ch[0], ch[1], gc, inv, fget(M_W7 + 25u));
            for (var c = 2u; c < 5u; c++) {
                s = tap2(s, vec2<f32>(g[c], g[c + 1u]), ch[c], ch[c + 1u], gc, inv, fget(M_W7 + 25u + c));
            }
            for (var r = 1u; r < 5u; r++) {
                g = row6(M_GUIDE + at + r * R7_CW);
                ch = c6_row(at + r * R7_CW);
                for (var c = 0u; c < 5u; c++) {
                    s = tap2(s, vec2<f32>(g[c], g[c + 1u]), ch[c], ch[c + 1u], gc, inv, fget(M_W7 + 25u + 5u * r + c));
                }
            }
            a = select(s.na / s.den.x, a, off.x);
            b = select(s.nb / s.den.y, b, off.y);
        }
    }
    let out = M_S7C + 2u * (j * C7_CW + lc);
    if (in_a) {
        fset(out, a.x);
        fset(out + 1u, a.y);
    }
    if (in_b) {
        fset(out + 2u, b.x);
        fset(out + 3u, b.y);
    }
}
