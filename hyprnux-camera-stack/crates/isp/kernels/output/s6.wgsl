// S6, the temporal filter (crate::cpu::temporal, same arithmetic), as its
// own pass (isp_s6.wgsl): one invocation per 2x2 cell of an S6_TILE-pixel
// square tile computes the cell's four pixels, its chroma and its age once,
// from the cell's S5 record and the front copy of the state, and writes
// them in the state's format (output/state.wgsl) to the back copy. On a
// frame that updates the state that copy is the new state; on any other it
// is scratch the tail reads and nothing keeps. The front copy is never
// written, so a corrupt frame's rerun reads it intact.
//
// Modes, as the CPU decides them from the temporal word: Repeat (no update,
// valid state) outputs the state in this frame's units with its ages;
// Fresh (age 0) outputs the frame; Filter, when the kernel filters
// (SPEC_TEMPORAL, crate::spec::Kernel::S6) and the frame's age cap is not
// 0, runs its motion test (Doc or local3x3), its ages under that cap and
// its update weight at the stretched age (the frame's controls, version
// 1.4). Filter first stages the grid (the tile's cells widened by one,
// inside the frame): each pixel's D, each cell's chroma D and, for
// local3x3, each pixel's level, so a cell's 3x3 sums read them from
// workgroup memory.
//
// The motion test decides in integers, exactly as the CPU does (the
// module documentation's "exact decision"), so both take the same age from
// the same S5 output and state: ages in 1/32 frame and K = 32·k from them,
// samples and state in 1/16 DN rounded half to even (`round`, with no sum
// after the product for the compiler to fuse), 3x3 sums of differences N,
// levels truncated to 1/16 DN, variances q in 2^-12 DN^2 from single f32
// products in a fixed order, and per term Zc = ceil(128·z) clamped to
// [ZC_LOW, ZC_HIGH] from P = 81·(K + 32)·q and M = N^2·K in 64 bits (two
// u32 words, below 2^64) by a fixed 8-step binary search in u32 and two
// 64-bit checks: no f32 value steers it.

const LUMA_ZERO: i32 = 1024;
const CHROMA_ZERO: i32 = 32768;
// Bounds: a sample or state value (1/16 DN), N, and the level term and the
// offset term of q (2^-12 DN^2).
const Z_SAMPLE_LIMIT: f32 = 262143.0;
const Z_SUM_LIMIT: u32 = 1048575u;
const Z_LEVEL_TERM_LIMIT: f32 = 1073741824.0;
const Z_OFFSET_TERM_LIMIT: f32 = 536870912.0;

// A code of the S5 planes back to its value (crate::abi::s5).
fn y_value(code: u32) -> f32 {
    return f32(i32(code) - i32(S5_Y_ZERO)) * (1.0 / f32(S5_CODE_SCALE));
}

fn c_value(code: u32) -> f32 {
    return f32(i32(code) - i32(S5_C_ZERO)) * (1.0 / f32(S5_CODE_SCALE));
}

// The frame's age cap in 1/32 frame (P_AGE_CAP whole frames; 0 with
// temporal off, crate::params::FrameControls).
fn cap_q() -> u32 {
    return params[P_AGE_CAP] * AGE_ONE;
}

// The previous age, halved after a gap, then held under the frame's cap.
fn prev_age(a: u32) -> u32 {
    return min(select(a, a >> 1u, (params[P_TEMPORAL] & TF_HALVE_AGE) != 0u), cap_q());
}

// The update weight at age a under the frame's blend stretch e (1/256):
// age_weight(a + (a·e + 128) >> 8) (crate::cpu::temporal::blend_weight).
fn blend_weight(a: u32) -> f32 {
    return age_weight(a + ((a * params[P_AGE_STRETCH] + 128u) >> 8u));
}

// A sample in 1/16 DN, ties to even.
fn sample_q(v: f32) -> i32 {
    return i32(clamp(round(v * 16.0), -Z_SAMPLE_LIMIT, Z_SAMPLE_LIMIT));
}

// The state's code u in this frame's units, 1/16 DN: round((u - zero)·r).
fn state_q(u: u32, zero: i32, ratio: f32) -> i32 {
    return i32(clamp(round(f32(i32(u) - zero) * ratio), -Z_SAMPLE_LIMIT, Z_SAMPLE_LIMIT));
}

// K = 32·k at age a under the frame's cap c: a + 32 up to c - 32, then
// c/32 + 1 per unit to 2·c + 32 at the cap (8 per unit to 480 at 224).
fn k_q(a: u32) -> u32 {
    let c = cap_q();
    return select((a + AGE_ONE - c) * (c / AGE_ONE + 1u) + c, a + AGE_ONE, a + AGE_ONE <= c);
}

// The level (32·x + K·s)/(K + 32) in 1/16 DN, truncated toward 0.
fn level_q(xq: i32, sq: i32, k: u32) -> i32 {
    let ki = i32(k);
    return (32 * xq + ki * sq) / (ki + 32);
}

// g·max(a·L + b, 1/256) in 2^-12 DN^2 for the noise model at word `at`,
// L given as a level sum in 1/16 DN times `scale` (divided by 9 after
// local3x3's nine-sums).
fn variance_q(at: u32, g: f32, level_sum: i32, scale: f32, ninths: bool) -> u32 {
    var level = i32(clamp(round(((g * pf(at)) * f32(max(level_sum, 0))) * scale), -Z_LEVEL_TERM_LIMIT, Z_LEVEL_TERM_LIMIT));
    if (ninths) {
        level = level / 9;
    }
    let offset = i32(clamp(round((g * pf(at + 1u)) * 4096.0), -Z_OFFSET_TERM_LIMIT, Z_OFFSET_TERM_LIMIT));
    let lowest = i32(clamp(round(g * 16.0), 1.0, Z_OFFSET_TERM_LIMIT));
    return u32(max(level + offset, lowest));
}

// a·b in 64 bits: (low word, high word).
fn mul_wide(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    let lo = (p00 & 0xffffu) | (mid << 16u);
    let hi = a1 * b1 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

// a·b in 64 bits for a < 2^16.
fn mul_wide16(a: u32, b: u32) -> vec2<u32> {
    let p0 = a * (b & 0xffffu);
    let p1 = a * (b >> 16u);
    let lo = p0 + (p1 << 16u);
    return vec2<u32>(lo, (p1 >> 16u) + select(0u, 1u, lo < p0));
}

// a < b in 64 bits.
fn lt64(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

// u^2·P for u <= 512 and P < 2^45.92 (P.hi·u^2 < 2^32).
fn sq_times(p: vec2<u32>, u: u32) -> vec2<u32> {
    let u2 = u * u;
    let lo = mul_wide(p.x, u2);
    return vec2<u32>(lo.x, lo.y + p.y * u2);
}

// The low word of v >> s, s in [0, 32].
fn shr64_lo(v: vec2<u32>, s: u32) -> u32 {
    let mid = (v.x >> s) | (v.y << (32u - s));
    return select(select(mid, v.y, s == 32u), v.x, s == 0u);
}

// ceil(128·z) clamped to [ZC_LOW, ZC_HIGH] of term t = (N, q) at K = k
// (crate::cpu::temporal, ZTerm::zc and zc_hint): ZC_HIGH when M > P,
// ZC_LOW when 4·M <= P, else the smallest u with u^2·P >= R = M·2^18: 8
// halving steps on P and R shifted to ZC_HINT_BITS bits of P (u32) find it
// within one, and two 64-bit checks settle it.
fn zc(t: vec2<u32>, k: u32) -> u32 {
    let p = mul_wide16(81u * (k + AGE_ONE), t.y);
    let n2 = mul_wide(t.x, t.x);
    let ml = mul_wide16(k, n2.x);
    let m = vec2<u32>(ml.x, ml.y + n2.y * k);
    if (lt64(p, m)) {
        return ZC_HIGH;
    }
    if (!lt64(p, vec2<u32>(m.x << 2u, (m.y << 2u) | (m.x >> 30u)))) {
        return ZC_LOW;
    }
    let r = vec2<u32>(m.x << 18u, (m.y << 18u) | (m.x >> 14u));
    let bits = select(firstLeadingBit(p.x) + 1u, firstLeadingBit(p.y) + 33u, p.y != 0u);
    let s = max(bits, ZC_HINT_BITS) - ZC_HINT_BITS;
    let ps = shr64_lo(p, s);
    let rs = shr64_lo(r, s);
    var u = ZC_LOW;
    for (var i = 1u; i <= 8u; i++) {
        let v = u + ((ZC_HIGH - ZC_LOW) >> i);
        u = select(u, v, v * v * ps < rs);
    }
    let h = u + 1u;
    let below = h > ZC_LOW + 1u && !lt64(sq_times(p, h - 1u), r);
    return select(select(h + 1u, h, !lt64(sq_times(p, h), r)), h - 1u, below);
}

// One cell's inputs: its S5 record (two luma rows, C1 | C2, the clipped
// fractions), its two state luma rows, its state chroma and its age, from
// the front copy at `front`.
struct S6In {
    s5: vec4<u32>,
    luma: vec2<u32>,
    chroma: u32,
    age: u32,
}

fn s6_in(f: FTile, front: u32, cx: u32, cy: u32) -> S6In {
    var c: S6In;
    c.s5 = s5buf[cy * (f.w / 2u) + cx];
    c.luma = state_luma_rows(front, f.w, cx, cy);
    c.chroma = state_chroma_word(front, f.w, cx, cy);
    c.age = state_age(front, f.w, cx, cy);
    return c;
}

// The code of pixel p (row-major in the cell) of two row words.
fn pixel_code(rows: vec2<u32>, p: u32) -> u32 {
    return half16(rows[p >> 1u], p & 1u);
}

// Grid cell (gx, gy)'s staging: its pixels' D (and levels, at the cell's
// own K, for local3x3) and its chroma D, in 1/16 DN.
fn s6_stage(c: S6In, gx: u32, gy: u32, ratio: f32) {
    let k = k_q(prev_age(c.age));
    for (var p = 0u; p < 4u; p++) {
        let xq = sample_q(y_value(pixel_code(c.s5.xy, p)));
        let sq = state_q(pixel_code(c.luma, p), LUMA_ZERO, ratio);
        let at = (2u * gy + (p >> 1u)) * S6_GRID_W + 2u * gx + (p & 1u);
        fmem[M_S6D + at] = bitcast<u32>(xq - sq);
        if (SPEC_TEMPORAL == TEMPORAL_LOCAL3X3) {
            fmem[M_S6LEVEL + at] = bitcast<u32>(level_q(xq, sq, k));
        }
    }
    for (var kc = 0u; kc < 2u; kc++) {
        let d = sample_q(c_value(half16(c.s5.z, kc))) - state_q(half16(c.chroma, kc), CHROMA_ZERO, ratio);
        fmem[M_S6DC + 2u * (gy * S6_GRID_CW + gx) + kc] = bitcast<u32>(d);
    }
}

// N of chroma kc: the 3x3 sum of differences around cell (cx, cy), cells
// clamped, in 1/16 DN.
fn chroma_sum(f: FTile, cx: u32, cy: u32, kc: u32) -> i32 {
    let cw = f.w / 2u;
    let chh = f.h / 2u;
    var sum = 0;
    for (var j = 0u; j < 3u; j++) {
        let gy = u32(clamp(i32(cy + j) - 1, 0, i32(chh) - 1)) + 1u - f.y0 / 2u;
        for (var i = 0u; i < 3u; i++) {
            let gx = u32(clamp(i32(cx + i) - 1, 0, i32(cw) - 1)) + 1u - f.x0 / 2u;
            sum += bitcast<i32>(fmem[M_S6DC + 2u * (gy * S6_GRID_CW + gx) + kc]);
        }
    }
    return sum;
}

struct S6Cell {
    y: vec4<f32>,
    c: vec2<f32>,
    age: u32,
}

// The motion test of cell (cx, cy), from its inputs `c` and the grid.
fn s6_filter(f: FTile, c: S6In, cx: u32, cy: u32) -> S6Cell {
    let ratio = pf(P_EXPOSURE_RATIO);
    let local = SPEC_TEMPORAL == TEMPORAL_LOCAL3X3;
    var luma_ratio = pf(P_MEAN3);
    var c1_ratio = pf(P_MEAN3 + 1u);
    var c2_ratio = c1_ratio;
    if (local) {
        luma_ratio = luma_ratio * pf(P_CORR3);
        c1_ratio = c1_ratio * pf(P_CORR3 + 1u);
        c2_ratio = c2_ratio * pf(P_CORR3 + 2u);
    }
    // D (and the level for local3x3, at each pixel's own cell's k) on the
    // 4x4 block around the cell, clamped, in 1/16 DN, from the grid.
    var dm: array<i32, 16>;
    var lm: array<i32, 16>;
    var xs: array<u32, 4>;
    var ys: array<u32, 4>;
    for (var i = 0u; i < 4u; i++) {
        xs[i] = u32(clamp(i32(2u * cx + i) - 1, 0, i32(f.w) - 1)) + 2u - f.x0;
        ys[i] = u32(clamp(i32(2u * cy + i) - 1, 0, i32(f.h) - 1)) + 2u - f.y0;
    }
    for (var j = 0u; j < 4u; j++) {
        for (var i = 0u; i < 4u; i++) {
            let at = ys[j] * S6_GRID_W + xs[i];
            dm[4u * j + i] = bitcast<i32>(fmem[M_S6D + at]);
            if (local) {
                lm[4u * j + i] = bitcast<i32>(fmem[M_S6LEVEL + at]);
            }
        }
    }
    let a0 = prev_age(c.age);
    let k = k_q(a0);
    // The cell's four luma terms, then C1's and C2's.
    var zs: array<vec2<u32>, 6>;
    // The cell's level: its four levels (local3x3: nine-sums) summed.
    var cell_level = 0;
    var xv = vec4<f32>(0.0);
    var sv = vec4<f32>(0.0);
    for (var p = 0u; p < 4u; p++) {
        let pc = 1u + (p & 1u);
        let pr = 1u + (p >> 1u);
        var d_sum = 0;
        var l_sum = 0;
        for (var j = 0u; j < 3u; j++) {
            for (var i = 0u; i < 3u; i++) {
                let at = 4u * (pr + j - 1u) + (pc + i - 1u);
                d_sum += dm[at];
                l_sum += lm[at];
            }
        }
        let xp = y_value(pixel_code(c.s5.xy, p));
        let scode = pixel_code(c.luma, p);
        if (!local) {
            l_sum = level_q(sample_q(xp), state_q(scode, LUMA_ZERO, ratio), k);
        }
        zs[p] = vec2<u32>(min(u32(abs(d_sum)), Z_SUM_LIMIT), variance_q(P_LUMA_NOISE, luma_ratio, l_sum, 256.0, local));
        cell_level += l_sum;
        xv[p] = xp;
        sv[p] = decode(scode, LUMA_OFFSET) * ratio;
    }
    // Chroma: the same test on the 3x3 sums of C1 and C2 at the cell's
    // level.
    zs[4] = vec2<u32>(min(u32(abs(chroma_sum(f, cx, cy, 0u))), Z_SUM_LIMIT), variance_q(P_C1_NOISE, c1_ratio, cell_level, 64.0, local));
    zs[5] = vec2<u32>(min(u32(abs(chroma_sum(f, cx, cy, 1u))), Z_SUM_LIMIT), variance_q(P_C2_NOISE, c2_ratio, cell_level, 64.0, local));
    // The largest Zc of the luma terms and of the chroma's, in one loop.
    var zc_luma = ZC_LOW;
    var zc_chroma = ZC_LOW;
    for (var t = 0u; t < 6u; t++) {
        let v = zc(zs[t], k);
        if (t < 4u) {
            zc_luma = max(zc_luma, v);
        } else {
            zc_chroma = max(zc_chroma, v);
        }
    }
    // The grown age scaled down over the band, then the chroma's from the
    // luma's new age.
    var out: S6Cell;
    out.age = (min(a0 + AGE_ONE, cap_q()) * (ZC_HIGH - zc_luma)) >> 8u;
    let wy = blend_weight(out.age);
    for (var p = 0u; p < 4u; p++) {
        out.y[p] = select(sv[p] + (xv[p] - sv[p]) * wy, xv[p], out.age == 0u);
    }
    let ca = (out.age * (ZC_HIGH - zc_chroma)) >> 8u;
    let wc = blend_weight(ca);
    for (var kc = 0u; kc < 2u; kc++) {
        let xc = c_value(half16(c.s5.z, kc));
        let s = decode(half16(c.chroma, kc), CHROMA_OFFSET) * ratio;
        out.c[kc] = select(s + (xc - s) * wc, xc, ca == 0u);
    }
    return out;
}

// Cell (cx, cy) in the frame's mode; `filtered` when the grid is staged.
fn s6_cell(f: FTile, c: S6In, cx: u32, cy: u32, filtered: bool) -> S6Cell {
    let flags = params[P_TEMPORAL];
    var out: S6Cell;
    if ((flags & TF_UPDATE) == 0u && (flags & TF_STATE_VALID) != 0u) {
        let ratio = pf(P_EXPOSURE_RATIO);
        for (var p = 0u; p < 4u; p++) {
            out.y[p] = decode(pixel_code(c.luma, p), LUMA_OFFSET) * ratio;
        }
        out.c = vec2<f32>(decode(half16(c.chroma, 0u), CHROMA_OFFSET), decode(half16(c.chroma, 1u), CHROMA_OFFSET)) * ratio;
        out.age = c.age;
        return out;
    }
    if (filtered) {
        return s6_filter(f, c, cx, cy);
    }
    for (var p = 0u; p < 4u; p++) {
        out.y[p] = y_value(pixel_code(c.s5.xy, p));
    }
    out.c = vec2<f32>(c_value(half16(c.s5.z, 0u)), c_value(half16(c.s5.z, 1u)));
    out.age = 0u;
    return out;
}

// The S6 tile at (column, row): S6_TILE pixels square, the frame's last
// ones shorter.
fn s6_tile_of(column: u32, row: u32) -> FTile {
    var f: FTile;
    f.w = params[P_OUTPUT_WIDTH];
    f.h = params[P_OUTPUT_HEIGHT];
    f.x0 = column * S6_TILE;
    f.x1 = min(f.x0 + S6_TILE, f.w);
    f.y0 = row * S6_TILE;
    f.y1 = min(f.y0 + S6_TILE, f.h);
    return f;
}

// The grid cell of ring index r: the top row, the bottom row, then the
// left and the right column between them.
fn ring_cell(r: u32) -> vec2<u32> {
    let side = S6_GRID_CW - 2u;
    if (r < S6_GRID_CW) {
        return vec2<u32>(r, 0u);
    }
    if (r < 2u * S6_GRID_CW) {
        return vec2<u32>(r - S6_GRID_CW, S6_GRID_CW - 1u);
    }
    if (r < 2u * S6_GRID_CW + side) {
        return vec2<u32>(0u, r - 2u * S6_GRID_CW + 1u);
    }
    return vec2<u32>(S6_GRID_CW - 1u, r - 2u * S6_GRID_CW - side + 1u);
}

// The tile: invocation lid's cell (its inputs kept from the staging), then
// its result into the back copy; the ages after a barrier, four cells a
// word (a tile's cells start on a multiple of 16, so its words are its
// own).
fn s6_tile(lid: u32, f: FTile, front_copy: u32) {
    let copy = tables[F_STATE_COPY];
    let front = front_copy * copy;
    let back = copy - front;
    let flags = params[P_TEMPORAL];
    // A cap of 0 (temporal off) takes every cell fresh, as the CPU does.
    let filtered = (flags & TF_UPDATE) != 0u && (flags & TF_STATE_VALID) != 0u && SPEC_TEMPORAL != TEMPORAL_OFF && params[P_AGE_CAP] != 0u;
    let cw = f.w / 2u;
    let chh = f.h / 2u;
    let cx0 = f.x0 / 2u;
    let cy0 = f.y0 / 2u;
    let lcx = lid % S6_CW;
    let lcy = lid / S6_CW;
    let cx = cx0 + lcx;
    let cy = cy0 + lcy;
    let inside = cx < cw && cy < chh;
    var own: S6In;
    if (inside) {
        own = s6_in(f, front, cx, cy);
    }
    if (filtered) {
        let ratio = pf(P_EXPOSURE_RATIO);
        if (inside) {
            s6_stage(own, lcx + 1u, lcy + 1u, ratio);
        }
        if (lid < S6_RING) {
            let g = ring_cell(lid);
            let rx = i32(cx0 + g.x) - 1;
            let ry = i32(cy0 + g.y) - 1;
            if (rx >= 0 && rx < i32(cw) && ry >= 0 && ry < i32(chh)) {
                s6_stage(s6_in(f, front, u32(rx), u32(ry)), g.x, g.y, ratio);
            }
        }
    }
    workgroupBarrier();
    if (inside) {
        let out = s6_cell(f, own, cx, cy, filtered);
        let i = (2u * cy * f.w + 2u * cx) >> 1u;
        state[back + i] = encode(out.y.x, LUMA_OFFSET) | (encode(out.y.y, LUMA_OFFSET) << 16u);
        state[back + i + f.w / 2u] = encode(out.y.z, LUMA_OFFSET) | (encode(out.y.w, LUMA_OFFSET) << 16u);
        state[back + tables[F_STATE_CHROMA] + cy * cw + cx] = encode(out.c.x, CHROMA_OFFSET)
            | (encode(out.c.y, CHROMA_OFFSET) << 16u);
        fmem[M_S6AGE + lid] = out.age;
    }
    workgroupBarrier();
    if (lid < S6_CW * S6_CW / 4u) {
        let row = lid / (S6_CW / 4u);
        let first = 4u * (lid - row * (S6_CW / 4u));
        let cy = cy0 + row;
        if (cy < chh && cx0 + first < cw) {
            var word = 0u;
            for (var b = 0u; b < 4u; b++) {
                if (cx0 + first + b < cw) {
                    word |= fmem[M_S6AGE + row * S6_CW + first + b] << (8u * b);
                }
            }
            state[back + tables[F_STATE_AGES] + cy * age_row_words(f.w) + ((cx0 + first) >> 2u)] = word;
        }
    }
}
