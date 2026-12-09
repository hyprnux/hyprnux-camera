// S2: black, combined gain and clip flags of one sample, in 32-bit integers
// exactly as the CPU reference (crate::cpu::sensor) computes them.
//
// With `pos = (x & 1) + 2·(y & 1)`, `m = r & valid_mask` and `g` the gain
// grid's value at (x, y):
//   pre = (m − black[pos]) · 2^shift          (|pre| ≤ 2^14)
//   v   = ((pre · g + 2048) >> 12) + 1024     (|pre · g| < 2^31)
// clamped to 0..=65535 (the layout's lowest black, crate::layout::min_black,
// keeps it below the top); `pre` is what S4 sums (crate::stats); corrupt when the
// stored sample sets a bit of the invalid mask; clipped when m reaches the
// clip threshold; static when the static map has the pixel and the kernel
// corrects static defects (SPEC_DPC_STATIC: the stream's switch, with a map
// bound).

// The constants a sample reads (S1's stride, S2's masks and levels, the
// gain grid's shape and table offsets), read from params and
// tables once per invocation by s2_begin (load_tile calls it first, before
// S2, S3 and S4 use them) rather than once per sample.
var<private> c_stride: u32;
var<private> c_invalid: u32;
var<private> c_depth_mask: u32;
var<private> c_clip: u32;
var<private> c_black: vec4<i32>;
var<private> c_scale: i32;
var<private> c_pedestal: i32;
var<private> c_grid_nx: u32;
var<private> c_grid_ny: u32;
var<private> c_columns: u32;
var<private> c_rows: u32;
var<private> c_grid: u32;
var<private> c_static_words: u32;

fn s2_begin() {
    c_stride = params[P_STRIDE];
    c_invalid = params[P_INVALID_MASK];
    c_depth_mask = (1u << params[P_BIT_DEPTH]) - 1u;
    c_clip = params[P_CLIP_THRESHOLD];
    c_black = vec4<i32>(
        i32(params[P_BLACK]),
        i32(params[P_BLACK + 1u]),
        i32(params[P_BLACK + 2u]),
        i32(params[P_BLACK + 3u]),
    );
    c_scale = i32(1u << params[P_SAMPLE_SHIFT]);
    c_pedestal = i32(params[P_PEDESTAL]);
    c_grid_nx = params[P_GAIN_GRID_NX];
    c_grid_ny = params[P_GAIN_GRID_NY];
    c_columns = tables[T_COLUMNS];
    c_rows = tables[T_ROWS];
    c_grid = tables[T_GRID];
    c_static_words = (params[P_WIDTH] + 31u) >> 5u;
}

// The gain grid node `index` (Q4.12, two per word, node 2k in the low half).
fn grid_node(index: u32) -> u32 {
    let word = tables[c_grid + (index >> 1u)];
    return (word >> ((index & 1u) * 16u)) & 0xffffu;
}

// The combined gain at (x, y): the 16-phase plane of the pixel, bilinear in
// Q8 between the four nodes of its cell, rounded; every term below 2^32.
fn gain_at(x: u32, y: u32) -> u32 {
    let nx = c_grid_nx;
    let ny = c_grid_ny;
    let column = tables[c_columns + x];
    let row = tables[c_rows + y];
    let wx = column >> 16u;
    let wy = row >> 16u;
    let phase = (x & 3u) + 4u * (y & 3u);
    let base = (phase * ny + (row & 0xffffu)) * nx + (column & 0xffffu);
    let top = grid_node(base) * (256u - wx) + grid_node(base + 1u) * wx;
    let bottom = grid_node(base + nx) * (256u - wx) + grid_node(base + nx + 1u) * wx;
    return (top * (256u - wy) + bottom * wy + 32768u) >> 16u;
}

fn static_bit(x: u32, y: u32) -> bool {
    return ((static_map[y * c_static_words + (x >> 5u)] >> (x & 31u)) & 1u) != 0u;
}

// The pre-gain level `pre` of (x, y) at the raw level m.
fn pre_of(x: u32, y: u32, m: u32) -> i32 {
    return (i32(m) - c_black[(x & 1u) + 2u * (y & 1u)]) * c_scale;
}

// A value S3 replaced at (x, y), brought back before the gain g (the CPU's
// pre_of_replacement): with q = v − pedestal, (q·4096 ± g/2) / g rounded
// half away from zero, clamped to the levels the sensor can give.
fn pre_of_replacement(x: u32, y: u32, v: u32, g: u32) -> i32 {
    let q = i32(v) - c_pedestal;
    let p = (q * 4096 + sign(q) * i32(g >> 1u)) / i32(g);
    let black = c_black[(x & 1u) + 2u * (y & 1u)];
    return clamp(p, -black * c_scale, (i32(c_depth_mask) - black) * c_scale);
}

// The S2 value of (x, y) in bits 0..15 and its flags in bits 16..23.
fn s2_at(x: u32, y: u32) -> u32 {
    let r = raw_sample(x, y);
    var f = 0u;
    if ((r & c_invalid) != 0u) {
        f |= F_CORRUPT;
    }
    let m = r & c_depth_mask;
    if (m >= c_clip) {
        f |= F_CLIPPED;
    }
    if (SPEC_DPC_STATIC && static_bit(x, y)) {
        f |= F_STATIC;
    }
    let v = clamp(((pre_of(x, y, m) * i32(gain_at(x, y)) + 2048) >> 12u) + c_pedestal, 0, 65535);
    return u32(v) | (f << 16u);
}
