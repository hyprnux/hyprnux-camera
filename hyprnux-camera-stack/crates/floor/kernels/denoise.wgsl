// The ladder's spatial denoise (STAGE_DENOISE): the full ISP's S7 maths
// (crates/isp/src/cpu/spatial.rs) on the floor's linear values, in the
// floor's pass. A workgroup of WG_X x WG_Y invocations computes as many
// blocks, a halo of HALO_X / HALO_Y blocks around the ones it writes, and
// keeps in workgroup memory each pixel's luma and each 2x2 cell's chroma
// and luma mean (the opponent space of S6: Y = (R + 2G + B)/4, C1 =
// (R − B)/2, C2 = (2G − R − B)/4, in raw DN above black). Then, as S7:
// - luma: a 5x5 bilateral, tap weight W_LUMA·w_r(u), u = (Y_q − Y_p)²·
//   0.5/σ², w_r(u) = max(0, 1 − u/8)^8, σ² = RANGE_K2·max(a·level + b,
//   VARIANCE_FLOOR) at the level of the 5x5 box mean;
// - chroma: a 5x5 joint bilateral on the cells guided by their luma means
//   (variance a quarter of the luma's), W_CHROMA spatial weights;
// edges clamped, taps row by row from (−2, −2), numerators fused. Each
// pixel's R, G, B come back from its filtered luma and its cell's filtered
// chroma, are rounded to the floor's sums and go through the floor's
// colour, tone and NV12 store. No temporal age (σ as at age 0), no
// off-threshold. Floating point: src/ladder.rs is the same sums in the
// same order, equal within a bound.

//#use core/floor_core.wgsl
//#use core/stats.wgsl

const IX: u32 = WG_X - 2u * HALO_X;
const IY: u32 = WG_Y - 2u * HALO_Y;
const TW: u32 = WG_X * 4u;
const CW: u32 = WG_X * 2u;

var<workgroup> tile_y: array<f32, WG_X * WG_Y * 8u>;
// C1, C2, the luma mean (guide), unused.
var<workgroup> tile_c: array<vec4<f32>, WG_X * WG_Y * 2u>;

// max(0, 1 − u/8)^8.
fn range_weight(u: f32) -> f32 {
    let t = max(1.0 - u * 0.125, 0.0);
    let t2 = t * t;
    let t4 = t2 * t2;
    return t4 * t4;
}

fn noise_variance(level: f32) -> f32 {
    return max(pc.noise_a * max(level, 0.0) + pc.noise_b, VARIANCE_FLOOR);
}

// The linear opponent values of one pixel's sums.
fn opponent(x: vec3<i32>) -> vec3<f32> {
    let v = vec3<f32>(x) * (1.0 / f32(SUM_SCALE)) - f32(BLACK);
    return vec3<f32>((v.x + 2.0 * v.y + v.z) * 0.25, (v.x - v.z) * 0.5, (2.0 * v.y - v.x - v.z) * 0.25);
}

fn cell_mean(a: f32, b: f32, c: f32, d: f32) -> f32 {
    return ((a + b) + (c + d)) * 0.25;
}

fn luma_at(nx: i32, ny: i32, ox: i32, oy: i32) -> f32 {
    let tx = u32(clamp(nx, 0, i32(4u * pc.blocks_x) - 1) - 4 * ox);
    let ty = u32(clamp(ny, 0, i32(2u * pc.blocks_y) - 1) - 2 * oy);
    return tile_y[ty * TW + tx];
}

fn cell_at(cx: i32, cy: i32, ox: i32, oy: i32) -> vec4<f32> {
    let tx = u32(clamp(cx, 0, i32(2u * pc.blocks_x) - 1) - 2 * ox);
    let ty = u32(clamp(cy, 0, i32(pc.blocks_y) - 1) - oy);
    return tile_c[ty * CW + tx];
}

// S7 luma of pixel (px, py).
fn luma_filtered(px: i32, py: i32, ox: i32, oy: i32) -> f32 {
    var level = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            level += luma_at(px + dx, py + dy, ox, oy);
        }
    }
    let s2 = RANGE_K2 * noise_variance(level * (1.0 / 25.0));
    let inv = 0.5 / s2;
    let centre = luma_at(px, py, ox, oy);
    var num = 0.0;
    var den = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let v = luma_at(px + dx, py + dy, ox, oy);
            let diff = v - centre;
            let wv = W_LUMA[(dy + 2) * 5 + dx + 2] * range_weight(diff * diff * inv);
            num = fma(wv, v, num);
            den += wv;
        }
    }
    return num / den;
}

// S7 chroma (C1, C2) of cell (cx, cy).
fn chroma_filtered(cx: i32, cy: i32, ox: i32, oy: i32) -> vec2<f32> {
    var level = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            level += cell_at(cx + dx, cy + dy, ox, oy).z;
        }
    }
    let s2 = RANGE_K2 * (noise_variance(level * (1.0 / 25.0)) * 0.25);
    let inv = 0.5 / s2;
    let centre = cell_at(cx, cy, ox, oy).z;
    var n1 = 0.0;
    var n2 = 0.0;
    var den = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let c = cell_at(cx + dx, cy + dy, ox, oy);
            let diff = c.z - centre;
            let wv = W_CHROMA[(dy + 2) * 5 + dx + 2] * range_weight(diff * diff * inv);
            n1 = fma(wv, c.x, n1);
            n2 = fma(wv, c.y, n2);
            den += wv;
        }
    }
    return vec2<f32>(n1 / den, n2 / den);
}

// The floor's sums of a pixel from its filtered luma and chroma.
fn sums_of(y: f32, c: vec2<f32>) -> vec3<i32> {
    let rb = y - c.y;
    let rgb = vec3<f32>(rb + c.x, y + c.y, rb - c.x);
    return vec3<i32>(floor((rgb + f32(BLACK)) * f32(SUM_SCALE) + 0.5));
}

@compute @workgroup_size(WG_X, WG_Y, 1)
fn {{NAME}}(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32
) {
    // The tile's first block (the halo's), and this invocation's block.
    let ox = i32(wg.x * IX) - i32(HALO_X);
    let oy = i32(wg.y * IY) - i32(HALO_Y);
    let bxi = ox + i32(lid.x);
    let byi = oy + i32(lid.y);
    let valid = bxi >= 0 && byi >= 0 && bxi < i32(pc.blocks_x) && byi < i32(pc.blocks_y);
    let own = valid && lid.x >= HALO_X && lid.x < WG_X - HALO_X && lid.y >= HALO_Y && lid.y < WG_Y - HALO_Y;
    let bx = u32(max(bxi, 0));
    let by = u32(max(byi, 0));
    let origin = zone_of(wg.x * IX, wg.y * IY);
    let first_by = wg.y * IY;
    if (WITH_STATS) {
        stats_zero(li);
    }
    workgroupBarrier();
    if (valid) {
        let s = block_sums(bx, by);
        if (WITH_STATS && own) {
            stats_block(origin, first_by, bx, by);
        }
        let a0 = opponent(s.a0);
        let a1 = opponent(s.a1);
        let a2 = opponent(s.a2);
        let a3 = opponent(s.a3);
        let b0 = opponent(s.b0);
        let b1 = opponent(s.b1);
        let b2 = opponent(s.b2);
        let b3 = opponent(s.b3);
        let t0 = (2u * lid.y) * TW + 4u * lid.x;
        tile_y[t0] = a0.x;
        tile_y[t0 + 1u] = a1.x;
        tile_y[t0 + 2u] = a2.x;
        tile_y[t0 + 3u] = a3.x;
        tile_y[t0 + TW] = b0.x;
        tile_y[t0 + TW + 1u] = b1.x;
        tile_y[t0 + TW + 2u] = b2.x;
        tile_y[t0 + TW + 3u] = b3.x;
        let c0 = lid.y * CW + 2u * lid.x;
        tile_c[c0] = vec4<f32>(
            cell_mean(a0.y, a1.y, b0.y, b1.y),
            cell_mean(a0.z, a1.z, b0.z, b1.z),
            cell_mean(a0.x, a1.x, b0.x, b1.x),
            0.0
        );
        tile_c[c0 + 1u] = vec4<f32>(
            cell_mean(a2.y, a3.y, b2.y, b3.y),
            cell_mean(a2.z, a3.z, b2.z, b3.z),
            cell_mean(a2.x, a3.x, b2.x, b3.x),
            0.0
        );
    }
    workgroupBarrier();
    if (own) {
        let px = 4 * bxi;
        let py = 2 * byi;
        let cl = chroma_filtered(2 * bxi, byi, ox, oy);
        let cr = chroma_filtered(2 * bxi + 1, byi, ox, oy);
        let f = Block8(
            sums_of(luma_filtered(px, py, ox, oy), cl),
            sums_of(luma_filtered(px + 1, py, ox, oy), cl),
            sums_of(luma_filtered(px + 2, py, ox, oy), cr),
            sums_of(luma_filtered(px + 3, py, ox, oy), cr),
            sums_of(luma_filtered(px, py + 1, ox, oy), cl),
            sums_of(luma_filtered(px + 1, py + 1, ox, oy), cl),
            sums_of(luma_filtered(px + 2, py + 1, ox, oy), cr),
            sums_of(luma_filtered(px + 3, py + 1, ox, oy), cr)
        );
        store(bx, by, nv12_words(codes(f)));
    }
    if (WITH_STATS) {
        workgroupBarrier();
        stats_flush(origin, first_by, li);
    }
}
