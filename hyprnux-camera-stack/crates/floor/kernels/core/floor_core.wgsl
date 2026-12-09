// The floor ISP's core (research): from the packed CSI-2 RAW10
// frame to NV12, everything between in registers. Each invocation owns a
// block of BLOCK_W x BLOCK_H output pixels (one Y word per row and one CbCr
// word) and reads the raw bytes its reduction needs straight from the
// input; this module stages nothing in workgroup memory (the entries that
// need it, ../ladder.wgsl, declare their own).
//
// Per output pixel, in integers (src/cpu.rs is the same arithmetic):
// 1. the per-channel sums X (R, G, B) of the reduction (REDUCE), each
//    sum_scale times the channel's mean raw value, black included; with
//    STAGE_DPC, a sample the static map marks is first replaced by the
//    mean of its four same-colour neighbours at distance 2; with a quad
//    gain table (pc.pad0 != 0), each sample then takes its tile's gain
//    (core/quad_gain.wgsl), after the statistics took their quads;
// 2. lin = clamp((M . X + off) >> MATRIX_SHIFT, 0, LIN_MAX): white
//    balance, colour matrix, black level and the white scale in one 3x3
//    matrix and an offset (push constants, per frame);
// 3. t = lut[lin]: tone + OETF, 10-bit codes;
// 4. Y' = (KY . t + Y_OFFSET) >> Y_SHIFT; Cb, Cr of each 2x2 cell from
//    the sum of its four t (centre siting): (KC . sum + C_OFFSET) >> C_SHIFT;
//    each clamped to 0..255;
// 5. with STAGE_TEMPORAL, each output byte blended with the previous
//    frame's (the previous ring slot's output, or the pass's private
//    history) by a motion-adaptive weight; with FLAG_HISTORY in pc.flags,
//    every dispatch writes its output words into that history too.
//
// The variant's constants (FACTOR, REDUCE, WG_X, WG_Y, STAGES, SUM_SCALE)
// and the shared ones come ahead of this source (build.rs, src/abi.rs).

//#use core/quad_gain.wgsl

struct Push {
    m_r: vec4<i32>,
    m_g: vec4<i32>,
    m_b: vec4<i32>,
    x0: u32,
    y0: u32,
    raw_stride: u32,
    raw_height: u32,
    y_stride: u32,
    uv_offset: u32,
    uv_stride: u32,
    blocks_x: u32,
    blocks_y: u32,
    frame: u32,
    flags: u32,
    // The defect map's pixel bits, in words from the start of `defects`.
    defect_pixels: u32,
    // The denoise's luma noise model: σ² = noise_a·level + noise_b.
    noise_a: f32,
    noise_b: f32,
    pad0: u32,
    pad1: u32,
}

var<push_constant> pc: Push;

@group(0) @binding(0) var<storage, read> raw_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
@group(0) @binding(2) var<storage, read> lut: array<u32>;
// STAGE_DPC: one bit per block (rows of ceil(blocks_x / 32) words), then
// one bit per raw pixel from `pc.defect_pixels` (rows of DEFECT_ROW_WORDS).
@group(0) @binding(4) var<storage, read> defects: array<u32>;
// STAGE_TEMPORAL: the previous frame's output, the same layout. Under
// FLAG_HISTORY it is the pass's private history, written by every dispatch
// (each invocation reads and writes its own words only).
@group(0) @binding(5) var<storage, read_write> prev_out: array<u32>;

fn has_stage(bit: u32) -> bool {
    return (STAGES & bit) != 0u;
}

// ---- raw reads --------------------------------------------------------

// Bytes sh/8 .. of the little-endian pair (a, b); sh is 0, 8, 16 or 24.
fn funnel(a: u32, b: u32, sh: u32) -> u32 {
    return (a >> sh) | ((b << 1u) << (31u - sh));
}

// 12 bytes of row y from byte byte0 on, realigned into three words.
fn bytes12(y: u32, byte0: u32) -> vec3<u32> {
    let wi = y * pc.raw_stride + (byte0 >> 2u);
    let sh = (byte0 & 3u) << 3u;
    let w0 = raw_in[wi];
    let w1 = raw_in[wi + 1u];
    let w2 = raw_in[wi + 2u];
    let w3 = raw_in[wi + 3u];
    return vec3<u32>(funnel(w0, w1, sh), funnel(w1, w2, sh), funnel(w2, w3, sh));
}

// 16 bytes of row y from byte byte0 on, realigned into four words.
fn bytes16(y: u32, byte0: u32) -> vec4<u32> {
    let wi = y * pc.raw_stride + (byte0 >> 2u);
    let sh = (byte0 & 3u) << 3u;
    let w0 = raw_in[wi];
    let w1 = raw_in[wi + 1u];
    let w2 = raw_in[wi + 2u];
    let w3 = raw_in[wi + 3u];
    let w4 = raw_in[wi + 4u];
    return vec4<u32>(
        funnel(w0, w1, sh),
        funnel(w1, w2, sh),
        funnel(w2, w3, sh),
        funnel(w3, w4, sh)
    );
}

// Byte k (0..3) of word w.
fn byte_of(w: u32, k: u32) -> u32 {
    return (w >> (k * 8u)) & 0xffu;
}

// A sample from its high byte and the group's low-bits byte, pixel i of
// the group.
fn sample(hi: u32, lo: u32, i: u32) -> i32 {
    return i32((hi << 2u) | ((lo >> (2u * i)) & 3u));
}

// Sample (x, y) on its own (the slow paths): two byte reads.
fn sample_at(x: u32, y: u32) -> i32 {
    let base = y * (pc.raw_stride * 4u) + 5u * (x >> 2u);
    let hi_byte = base + (x & 3u);
    let lo_byte = base + 4u;
    let hi = byte_of(raw_in[hi_byte >> 2u], hi_byte & 3u);
    let lo = byte_of(raw_in[lo_byte >> 2u], lo_byte & 3u);
    return sample(hi, lo, x & 3u);
}

// Pixels 0..7 of the two groups at the start of realigned bytes w.
struct Eight {
    a: vec4<i32>,
    b: vec4<i32>,
}

fn eight(w: vec3<u32>) -> Eight {
    let lo0 = byte_of(w.y, 0u);
    let lo1 = byte_of(w.z, 1u);
    var e: Eight;
    e.a = vec4<i32>(
        sample(byte_of(w.x, 0u), lo0, 0u),
        sample(byte_of(w.x, 1u), lo0, 1u),
        sample(byte_of(w.x, 2u), lo0, 2u),
        sample(byte_of(w.x, 3u), lo0, 3u)
    );
    e.b = vec4<i32>(
        sample(byte_of(w.y, 1u), lo1, 0u),
        sample(byte_of(w.y, 2u), lo1, 1u),
        sample(byte_of(w.y, 3u), lo1, 2u),
        sample(byte_of(w.z, 0u), lo1, 3u)
    );
    return e;
}

// Pixels 0..11 of the three groups at the start of realigned bytes w.
struct Twelve {
    a: vec4<i32>,
    b: vec4<i32>,
    c: vec4<i32>,
}

fn twelve(w: vec4<u32>) -> Twelve {
    // Group 0: bytes 0..3, low bits byte 4; group 1: bytes 5..8, byte 9;
    // group 2: bytes 10..13, byte 14.
    let lo0 = byte_of(w.y, 0u);
    let lo1 = byte_of(w.z, 1u);
    let lo2 = byte_of(w.w, 2u);
    var t: Twelve;
    t.a = vec4<i32>(
        sample(byte_of(w.x, 0u), lo0, 0u),
        sample(byte_of(w.x, 1u), lo0, 1u),
        sample(byte_of(w.x, 2u), lo0, 2u),
        sample(byte_of(w.x, 3u), lo0, 3u)
    );
    t.b = vec4<i32>(
        sample(byte_of(w.y, 1u), lo1, 0u),
        sample(byte_of(w.y, 2u), lo1, 1u),
        sample(byte_of(w.y, 3u), lo1, 2u),
        sample(byte_of(w.z, 0u), lo1, 3u)
    );
    t.c = vec4<i32>(
        sample(byte_of(w.z, 2u), lo2, 0u),
        sample(byte_of(w.z, 3u), lo2, 1u),
        sample(byte_of(w.w, 0u), lo2, 2u),
        sample(byte_of(w.w, 1u), lo2, 3u)
    );
    return t;
}

// Pixels -1..8 around the two groups g, g+1 (the realigned bytes start at
// pixel -1's high byte, 5g - 2): the last pixel of group g-1, the eight,
// the first of group g+2.
struct Ten {
    m1: i32,
    a: vec4<i32>,
    b: vec4<i32>,
    p8: i32,
}

fn ten(y: u32, g: u32) -> Ten {
    let byte0 = 5u * g - 2u;
    let wi = y * pc.raw_stride + (byte0 >> 2u);
    let sh = (byte0 & 3u) << 3u;
    let w0 = raw_in[wi];
    let w1 = raw_in[wi + 1u];
    let w2 = raw_in[wi + 2u];
    let w3 = raw_in[wi + 3u];
    let w4 = raw_in[wi + 4u];
    let w5 = raw_in[wi + 5u];
    let v0 = funnel(w0, w1, sh);
    let v1 = funnel(w1, w2, sh);
    let v2 = funnel(w2, w3, sh);
    let v3 = funnel(w3, w4, sh);
    let v4 = funnel(w4, w5, sh);
    // Byte 0: pixel -1 high, byte 1: group g-1's low bits (pixel 3 in
    // bits 6..7); bytes 2..5 group g high, 6 its low bits; bytes 7..10
    // group g+1 high, 11 its low bits; byte 12 pixel 8 high, byte 16 its
    // low bits (bits 0..1).
    let lo0 = byte_of(v1, 2u);
    let lo1 = byte_of(v2, 3u);
    var t: Ten;
    t.m1 = sample(byte_of(v0, 0u), byte_of(v0, 1u), 3u);
    t.a = vec4<i32>(
        sample(byte_of(v0, 2u), lo0, 0u),
        sample(byte_of(v0, 3u), lo0, 1u),
        sample(byte_of(v1, 0u), lo0, 2u),
        sample(byte_of(v1, 1u), lo0, 3u)
    );
    t.b = vec4<i32>(
        sample(byte_of(v1, 3u), lo1, 0u),
        sample(byte_of(v2, 0u), lo1, 1u),
        sample(byte_of(v2, 1u), lo1, 2u),
        sample(byte_of(v2, 2u), lo1, 3u)
    );
    t.p8 = sample(byte_of(v3, 0u), byte_of(v4, 0u), 0u);
    return t;
}

// Row y reflected into 0..raw_height (y in -1..raw_height).
fn row_at(y: i32) -> u32 {
    let h = i32(pc.raw_height);
    var r = y;
    if (r < 0) {
        r = -r;
    }
    if (r >= h) {
        r = 2 * (h - 1) - r;
    }
    return u32(r);
}

// ---- static defect correction (STAGE_DPC) ------------------------------

// Whether block (bx, by)'s raw reads hold a mapped defect: the slow path.
fn block_flagged(bx: u32, by: u32) -> bool {
    if (!has_stage(STAGE_DPC)) {
        return false;
    }
    let row_words = (pc.blocks_x + 31u) >> 5u;
    return ((defects[by * row_words + (bx >> 5u)] >> (bx & 31u)) & 1u) != 0u;
}

fn is_defect(x: u32, y: u32) -> bool {
    let w = defects[pc.defect_pixels + y * DEFECT_ROW_WORDS + (x >> 5u)];
    return ((w >> (x & 31u)) & 1u) != 0u;
}

// Sample (x, y) as loaded (`v`), or the mean of its four same-colour
// neighbours at distance 2 (a missing one replaced by its opposite) when
// the map marks it.
fn fixed(x: u32, y: u32, v: i32) -> i32 {
    if (!is_defect(x, y)) {
        return v;
    }
    let w = RAW_WIDTH_PX;
    let h = pc.raw_height;
    let xl = select(x + 2u, x - 2u, x >= 2u);
    let xr = select(x - 2u, x + 2u, x + 2u < w);
    let yu = select(y + 2u, y - 2u, y >= 2u);
    let yd = select(y - 2u, y + 2u, y + 2u < h);
    let s = sample_at(xl, y) + sample_at(xr, y) + sample_at(x, yu) + sample_at(x, yd);
    return (s + 2) >> 2u;
}

fn fix3(v: vec3<i32>, x: u32, y: u32) -> vec3<i32> {
    return vec3<i32>(fixed(x, y, v.x), fixed(x + 1u, y, v.y), fixed(x + 2u, y, v.z));
}

fn fix4(v: vec4<i32>, x: u32, y: u32) -> vec4<i32> {
    return vec4<i32>(
        fixed(x, y, v.x),
        fixed(x + 1u, y, v.y),
        fixed(x + 2u, y, v.z),
        fixed(x + 3u, y, v.w)
    );
}

// ---- the statistics' raw quads (STAGE_STATS) ----------------------------

// The block's own 2x2 quads, QX across by FACTOR down (row by row), each
// (R, Gr, Gb, B) as loaded: core/stats.wgsl reads them after
// `block_sums`. The block's first quad has its Gr at raw
// (x0 + 4·FACTOR·bx, y0 + 2·FACTOR·by).
const QX: u32 = 2u * FACTOR;
const QPB: u32 = QX * FACTOR;
var<private> stat_quads: array<vec4<i32>, QPB>;

// Quads i and i + 1 from four columns of a top (Gr R Gr R) and a bottom
// (B Gb B Gb) row.
fn stat_pair(i: u32, t: vec4<i32>, b: vec4<i32>) {
    stat_quads[i] = vec4<i32>(t.y, t.x, b.y, b.x);
    stat_quads[i + 1u] = vec4<i32>(t.w, t.z, b.w, b.z);
}

// The QX = 6 quads of a factor 3 block's row pair (t, b), from quad i.
fn stat_twelve(i: u32, t: Twelve, b: Twelve) {
    stat_pair(i, t.a, b.a);
    stat_pair(i + 2u, t.b, b.b);
    stat_pair(i + 4u, t.c, b.c);
}

// ---- reductions: per-channel sums (R, G, B) ----------------------------

// The block's eight pixels' channel sums: row 0 a0..a3, row 1 b0..b3.
struct Block8 {
    a0: vec3<i32>,
    a1: vec3<i32>,
    a2: vec3<i32>,
    a3: vec3<i32>,
    b0: vec3<i32>,
    b1: vec3<i32>,
    b2: vec3<i32>,
    b3: vec3<i32>,
}

// Bilinear demosaic of one pixel of GRBG from its 3x3 neighbourhood (rows
// t, m, b; columns x-1, x, x+1), its CFA site by parity (px, py): sums 4x.
fn bilinear(t: vec3<i32>, m: vec3<i32>, b: vec3<i32>, px: u32, py: u32) -> vec3<i32> {
    let cross = (m.x + m.z) + (t.y + b.y);
    let corners = (t.x + t.z) + (b.x + b.z);
    let own = 4 * m.y;
    if (px == 0u && py == 0u) {
        return vec3<i32>(2 * (m.x + m.z), own, 2 * (t.y + b.y));
    }
    if (px == 1u && py == 0u) {
        return vec3<i32>(own, cross, corners);
    }
    if (px == 0u && py == 1u) {
        return vec3<i32>(corners, cross, own);
    }
    return vec3<i32>(2 * (t.y + b.y), own, 2 * (m.x + m.z));
}

// The mean of each colour's sites in a 3x3 block (rows t, m, b; block
// columns 0..2) whose first sample has parity (px, py): sums 20x.
fn mean3(t: vec3<i32>, m: vec3<i32>, b: vec3<i32>, px: u32, py: u32) -> vec3<i32> {
    let corners = (t.x + t.z) + (b.x + b.z);
    let edges = (t.y + b.y) + (m.x + m.z);
    if (px == 0u && py == 0u) {
        return vec3<i32>(10 * (t.y + b.y), 4 * (corners + m.y), 10 * (m.x + m.z));
    }
    if (px == 1u && py == 0u) {
        return vec3<i32>(5 * corners, 5 * edges, 20 * m.y);
    }
    if (px == 0u && py == 1u) {
        return vec3<i32>(20 * m.y, 5 * edges, 5 * corners);
    }
    return vec3<i32>(10 * (m.x + m.z), 4 * (corners + m.y), 10 * (t.y + b.y));
}

// One GRBG cell (Gr R / B Gb): sums 4x.
fn cell(gr: i32, r: i32, b: i32, gb: i32) -> vec3<i32> {
    return vec3<i32>(4 * r, 2 * (gr + gb), 4 * b);
}

// Full size: output columns 4bx.. are raw x0 + 4bx.. with x0 = 2 (mod 4):
// the span of groups g, g+1 holds their columns at offsets 2..5 and the
// neighbours at 1 and 6.
struct Six {
    a: vec3<i32>,
    b: vec3<i32>,
}

fn six(y: u32, g: u32, slow: bool) -> Six {
    let e = eight(bytes12(y, 5u * g));
    var s: Six;
    s.a = e.a.yzw;
    s.b = e.b.xyz;
    if (slow) {
        s.a = fix3(s.a, 4u * g + 1u, y);
        s.b = fix3(s.b, 4u * g + 4u, y);
    }
    return s;
}

fn block_bilinear(bx: u32, by: u32) -> Block8 {
    let slow = block_flagged(bx, by);
    let g = ((pc.x0 - 2u) >> 2u) + bx;
    let y = i32(pc.y0 + 2u * by);
    var u = six(row_at(y - 1), g, slow);
    var m = six(row_at(y), g, slow);
    var n = six(row_at(y + 1), g, slow);
    var d = six(row_at(y + 2), g, slow);
    if (has_stage(STAGE_STATS)) {
        // Own columns 4g + 2..5: offsets 1, 2 of `a` and 0, 1 of `b`.
        stat_quads[0] = vec4<i32>(m.a.z, m.a.y, n.a.z, n.a.y);
        stat_quads[1] = vec4<i32>(m.b.y, m.b.x, n.b.y, n.b.x);
    }
    if (qg_on()) {
        qg_load(bx, by);
        u = qg_six(u, row_at(y - 1));
        m = qg_six(m, row_at(y));
        n = qg_six(n, row_at(y + 1));
        d = qg_six(d, row_at(y + 2));
    }
    // Columns c-1, c, c+1 of output column c: offsets c..c+2 of the six.
    let u0 = u.a;
    let u1 = vec3<i32>(u.a.yz, u.b.x);
    let u2 = vec3<i32>(u.a.z, u.b.xy);
    let u3 = u.b;
    let m0 = m.a;
    let m1 = vec3<i32>(m.a.yz, m.b.x);
    let m2 = vec3<i32>(m.a.z, m.b.xy);
    let m3 = m.b;
    let n0 = n.a;
    let n1 = vec3<i32>(n.a.yz, n.b.x);
    let n2 = vec3<i32>(n.a.z, n.b.xy);
    let n3 = n.b;
    let d0 = d.a;
    let d1 = vec3<i32>(d.a.yz, d.b.x);
    let d2 = vec3<i32>(d.a.z, d.b.xy);
    let d3 = d.b;
    return Block8(
        bilinear(u0, m0, n0, 0u, 0u),
        bilinear(u1, m1, n1, 1u, 0u),
        bilinear(u2, m2, n2, 0u, 0u),
        bilinear(u3, m3, n3, 1u, 0u),
        bilinear(m0, n0, d0, 0u, 1u),
        bilinear(m1, n1, d1, 1u, 1u),
        bilinear(m2, n2, d2, 0u, 1u),
        bilinear(m3, n3, d3, 1u, 1u)
    );
}

fn row8(y: u32, g: u32, slow: bool) -> Eight {
    var e = eight(bytes12(y, 5u * g));
    if (slow) {
        e.a = fix4(e.a, 4u * g, y);
        e.b = fix4(e.b, 4u * g + 4u, y);
    }
    return e;
}

// Factor 2: output columns 4bx.. are the cells of raw x0 + 8bx.. (x0 = 0
// mod 4), rows y0 + 4by...
fn block_bin2(bx: u32, by: u32) -> Block8 {
    let slow = block_flagged(bx, by);
    let g = (pc.x0 >> 2u) + 2u * bx;
    let y = pc.y0 + 4u * by;
    var r0 = row8(y, g, slow);
    var r1 = row8(y + 1u, g, slow);
    var r2 = row8(y + 2u, g, slow);
    var r3 = row8(y + 3u, g, slow);
    if (has_stage(STAGE_STATS)) {
        stat_pair(0u, r0.a, r1.a);
        stat_pair(2u, r0.b, r1.b);
        stat_pair(4u, r2.a, r3.a);
        stat_pair(6u, r2.b, r3.b);
    }
    if (qg_on()) {
        qg_load(bx, by);
        r0 = qg_eight(r0, y);
        r1 = qg_eight(r1, y + 1u);
        r2 = qg_eight(r2, y + 2u);
        r3 = qg_eight(r3, y + 3u);
    }
    return Block8(
        cell(r0.a.x, r0.a.y, r1.a.x, r1.a.y),
        cell(r0.a.z, r0.a.w, r1.a.z, r1.a.w),
        cell(r0.b.x, r0.b.y, r1.b.x, r1.b.y),
        cell(r0.b.z, r0.b.w, r1.b.z, r1.b.w),
        cell(r2.a.x, r2.a.y, r3.a.x, r3.a.y),
        cell(r2.a.z, r2.a.w, r3.a.z, r3.a.w),
        cell(r2.b.x, r2.b.y, r3.b.x, r3.b.y),
        cell(r2.b.z, r2.b.w, r3.b.z, r3.b.w)
    );
}

// One centred cell: G the two greens, R and B from the four nearest sites
// of their colour (9, 3, 3, 1): sums 16x. gr, r on the cell's even row,
// b, gb on its odd row; rl the R one cell left, rd and rdl the R one cell
// down and down-left; bright the B one cell right, bu and bur the B one
// cell up and up-right.
fn centred(gr: i32, r: i32, b: i32, gb: i32, rl: i32, rd: i32, rdl: i32, bright: i32, bu: i32, bur: i32) -> vec3<i32> {
    return vec3<i32>(
        9 * r + 3 * (rl + rd) + rdl,
        8 * (gr + gb),
        9 * b + 3 * (bright + bu) + bur
    );
}

fn row10(y: u32, g: u32, slow: bool) -> Ten {
    var t = ten(y, g);
    if (slow) {
        let x = 4u * g;
        t.m1 = fixed(x - 1u, y, t.m1);
        t.a = fix4(t.a, x, y);
        t.b = fix4(t.b, x + 4u, y);
        t.p8 = fixed(x + 8u, y, t.p8);
    }
    return t;
}

fn block_bin2_centred(bx: u32, by: u32) -> Block8 {
    let slow = block_flagged(bx, by);
    let g = (pc.x0 >> 2u) + 2u * bx;
    let y = pc.y0 + 4u * by;
    // Rows -1..4 of the block; columns -1..8.
    var q = row10(y - 1u, g, slow);
    var r0 = row10(y, g, slow);
    var r1 = row10(y + 1u, g, slow);
    var r2 = row10(y + 2u, g, slow);
    var r3 = row10(y + 3u, g, slow);
    var r4 = row10(y + 4u, g, slow);
    if (has_stage(STAGE_STATS)) {
        stat_pair(0u, r0.a, r1.a);
        stat_pair(2u, r0.b, r1.b);
        stat_pair(4u, r2.a, r3.a);
        stat_pair(6u, r2.b, r3.b);
    }
    if (qg_on()) {
        qg_load(bx, by);
        q = qg_ten(q, y - 1u);
        r0 = qg_ten(r0, y);
        r1 = qg_ten(r1, y + 1u);
        r2 = qg_ten(r2, y + 2u);
        r3 = qg_ten(r3, y + 3u);
        r4 = qg_ten(r4, y + 4u);
    }
    // Output row 0: cells on rows 0 (even), 1 (odd); R below on row 2, B
    // above on row -1. Columns: cell c is 2c (G or B), 2c+1 (R or G).
    return Block8(
        centred(r0.a.x, r0.a.y, r1.a.x, r1.a.y, r0.m1, r2.a.y, r2.m1, r1.a.z, q.a.x, q.a.z),
        centred(r0.a.z, r0.a.w, r1.a.z, r1.a.w, r0.a.y, r2.a.w, r2.a.y, r1.b.x, q.a.z, q.b.x),
        centred(r0.b.x, r0.b.y, r1.b.x, r1.b.y, r0.a.w, r2.b.y, r2.a.w, r1.b.z, q.b.x, q.b.z),
        centred(r0.b.z, r0.b.w, r1.b.z, r1.b.w, r0.b.y, r2.b.w, r2.b.y, r1.p8, q.b.z, q.p8),
        centred(r2.a.x, r2.a.y, r3.a.x, r3.a.y, r2.m1, r4.a.y, r4.m1, r3.a.z, r1.a.x, r1.a.z),
        centred(r2.a.z, r2.a.w, r3.a.z, r3.a.w, r2.a.y, r4.a.w, r4.a.y, r3.b.x, r1.a.z, r1.b.x),
        centred(r2.b.x, r2.b.y, r3.b.x, r3.b.y, r2.a.w, r4.b.y, r4.a.w, r3.b.z, r1.b.x, r1.b.z),
        centred(r2.b.z, r2.b.w, r3.b.z, r3.b.w, r2.b.y, r4.b.w, r4.b.y, r3.p8, r1.b.z, r1.p8)
    );
}

// Four consecutive columns of a row's ten pixels (-1..8): raw columns
// 2c - 1 .. 2c + 2 for output column c of the block. Their first is an odd
// raw column.
fn window4(t: Ten, c: u32) -> vec4<i32> {
    if (c == 0u) {
        return vec4<i32>(t.m1, t.a.x, t.a.y, t.a.z);
    } else if (c == 1u) {
        return vec4<i32>(t.a.y, t.a.z, t.a.w, t.b.x);
    } else if (c == 2u) {
        return vec4<i32>(t.a.w, t.b.x, t.b.y, t.b.z);
    }
    return vec4<i32>(t.b.y, t.b.z, t.b.w, t.p8);
}

// One output pixel's 4x4 block, from its windows on four consecutive raw
// rows: o0 and o1 on odd rows (Gb B Gb B), e0 and e1 on even rows (R Gr R
// Gr). The block's 4 R, 8 G and 4 B at equal weights: sums 8x (R and B
// taken twice).
fn box4(o0: vec4<i32>, e0: vec4<i32>, o1: vec4<i32>, e1: vec4<i32>) -> vec3<i32> {
    let r = (e0.x + e0.z) + (e1.x + e1.z);
    let b = (o0.y + o0.w) + (o1.y + o1.w);
    let g = ((o0.x + o0.z) + (o1.x + o1.z)) + ((e0.y + e0.w) + (e1.y + e1.w));
    return vec3<i32>(2 * r, g, 2 * b);
}

// Factor 2, the 4x4 block: output columns 4bx.. are raw x0 + 8bx.. (x0 = 0
// mod 4), rows y0 + 4by.., each pixel the block of raw columns and rows
// -1..2 from its cell's first sample: the reads of block_bin2_centred.
fn block_box4(bx: u32, by: u32) -> Block8 {
    let slow = block_flagged(bx, by);
    let g = (pc.x0 >> 2u) + 2u * bx;
    let y = pc.y0 + 4u * by;
    // Rows -1..4 of the block; columns -1..8.
    var q = row10(y - 1u, g, slow);
    var r0 = row10(y, g, slow);
    var r1 = row10(y + 1u, g, slow);
    var r2 = row10(y + 2u, g, slow);
    var r3 = row10(y + 3u, g, slow);
    var r4 = row10(y + 4u, g, slow);
    if (has_stage(STAGE_STATS)) {
        stat_pair(0u, r0.a, r1.a);
        stat_pair(2u, r0.b, r1.b);
        stat_pair(4u, r2.a, r3.a);
        stat_pair(6u, r2.b, r3.b);
    }
    if (qg_on()) {
        qg_load(bx, by);
        q = qg_ten(q, y - 1u);
        r0 = qg_ten(r0, y);
        r1 = qg_ten(r1, y + 1u);
        r2 = qg_ten(r2, y + 2u);
        r3 = qg_ten(r3, y + 3u);
        r4 = qg_ten(r4, y + 4u);
    }
    // Output row 0 takes raw rows -1..2 (q odd, r0 even, r1 odd, r2 even),
    // output row 1 rows 1..4.
    return Block8(
        box4(window4(q, 0u), window4(r0, 0u), window4(r1, 0u), window4(r2, 0u)),
        box4(window4(q, 1u), window4(r0, 1u), window4(r1, 1u), window4(r2, 1u)),
        box4(window4(q, 2u), window4(r0, 2u), window4(r1, 2u), window4(r2, 2u)),
        box4(window4(q, 3u), window4(r0, 3u), window4(r1, 3u), window4(r2, 3u)),
        box4(window4(r1, 0u), window4(r2, 0u), window4(r3, 0u), window4(r4, 0u)),
        box4(window4(r1, 1u), window4(r2, 1u), window4(r3, 1u), window4(r4, 1u)),
        box4(window4(r1, 2u), window4(r2, 2u), window4(r3, 2u), window4(r4, 2u)),
        box4(window4(r1, 3u), window4(r2, 3u), window4(r3, 3u), window4(r4, 3u))
    );
}

// Factor 3: output columns 4bx.. are the 3x3 blocks of raw x0 + 12bx..
// (x0 = 0 mod 4), rows y0 + 6by...
fn row12(y: u32, g: u32, slow: bool) -> Twelve {
    var t = twelve(bytes16(y, 5u * g));
    if (slow) {
        let x = 4u * g;
        t.a = fix4(t.a, x, y);
        t.b = fix4(t.b, x + 4u, y);
        t.c = fix4(t.c, x + 8u, y);
    }
    return t;
}

fn block_mean3(bx: u32, by: u32) -> Block8 {
    let slow = block_flagged(bx, by);
    let g = (pc.x0 >> 2u) + 3u * bx;
    let y = pc.y0 + 6u * by;
    var r0 = row12(y, g, slow);
    var r1 = row12(y + 1u, g, slow);
    var r2 = row12(y + 2u, g, slow);
    var r3 = row12(y + 3u, g, slow);
    var r4 = row12(y + 4u, g, slow);
    var r5 = row12(y + 5u, g, slow);
    if (has_stage(STAGE_STATS)) {
        stat_twelve(0u, r0, r1);
        stat_twelve(6u, r2, r3);
        stat_twelve(12u, r4, r5);
    }
    if (qg_on()) {
        qg_load(bx, by);
        r0 = qg_twelve(r0, y);
        r1 = qg_twelve(r1, y + 1u);
        r2 = qg_twelve(r2, y + 2u);
        r3 = qg_twelve(r3, y + 3u);
        r4 = qg_twelve(r4, y + 4u);
        r5 = qg_twelve(r5, y + 5u);
    }
    return Block8(
        mean3(r0.a.xyz, r1.a.xyz, r2.a.xyz, 0u, 0u),
        mean3(vec3<i32>(r0.a.w, r0.b.xy), vec3<i32>(r1.a.w, r1.b.xy), vec3<i32>(r2.a.w, r2.b.xy), 1u, 0u),
        mean3(vec3<i32>(r0.b.zw, r0.c.x), vec3<i32>(r1.b.zw, r1.c.x), vec3<i32>(r2.b.zw, r2.c.x), 0u, 0u),
        mean3(r0.c.yzw, r1.c.yzw, r2.c.yzw, 1u, 0u),
        mean3(r3.a.xyz, r4.a.xyz, r5.a.xyz, 0u, 1u),
        mean3(vec3<i32>(r3.a.w, r3.b.xy), vec3<i32>(r4.a.w, r4.b.xy), vec3<i32>(r5.a.w, r5.b.xy), 1u, 1u),
        mean3(vec3<i32>(r3.b.zw, r3.c.x), vec3<i32>(r4.b.zw, r4.c.x), vec3<i32>(r5.b.zw, r5.c.x), 0u, 1u),
        mean3(r3.c.yzw, r4.c.yzw, r5.c.yzw, 1u, 1u)
    );
}

// Factor 3, one cell a block: the even-aligned cell nearest the block's
// centre, columns 3c + (c & 1), rows 3rr + (rr & 1): block columns 0, 4,
// 6, 10 and block rows 0, 4.
fn block_cell3(bx: u32, by: u32) -> Block8 {
    let slow = block_flagged(bx, by);
    let g = (pc.x0 >> 2u) + 3u * bx;
    let y = pc.y0 + 6u * by;
    var r0 = row12(y, g, slow);
    var r1 = row12(y + 1u, g, slow);
    var r4 = row12(y + 4u, g, slow);
    var r5 = row12(y + 5u, g, slow);
    if (has_stage(STAGE_STATS)) {
        // The statistics take every quad: rows 2 and 3 too.
        stat_twelve(0u, r0, r1);
        stat_twelve(6u, row12(y + 2u, g, slow), row12(y + 3u, g, slow));
        stat_twelve(12u, r4, r5);
    }
    if (qg_on()) {
        qg_load(bx, by);
        r0 = qg_twelve(r0, y);
        r1 = qg_twelve(r1, y + 1u);
        r4 = qg_twelve(r4, y + 4u);
        r5 = qg_twelve(r5, y + 5u);
    }
    return Block8(
        cell(r0.a.x, r0.a.y, r1.a.x, r1.a.y),
        cell(r0.b.x, r0.b.y, r1.b.x, r1.b.y),
        cell(r0.b.z, r0.b.w, r1.b.z, r1.b.w),
        cell(r0.c.z, r0.c.w, r1.c.z, r1.c.w),
        cell(r4.a.x, r4.a.y, r5.a.x, r5.a.y),
        cell(r4.b.x, r4.b.y, r5.b.x, r5.b.y),
        cell(r4.b.z, r4.b.w, r5.b.z, r5.b.w),
        cell(r4.c.z, r4.c.w, r5.c.z, r5.c.w)
    );
}

// The block's sums by the variant's reduction.
fn block_sums(bx: u32, by: u32) -> Block8 {
    if (REDUCE == 0u) {
        return block_bilinear(bx, by);
    } else if (REDUCE == 1u) {
        return block_bin2(bx, by);
    } else if (REDUCE == 2u) {
        return block_bin2_centred(bx, by);
    } else if (REDUCE == 3u) {
        return block_mean3(bx, by);
    } else if (REDUCE == 4u) {
        return block_cell3(bx, by);
    }
    return block_box4(bx, by);
}

// ---- colour, tone, codes -----------------------------------------------

fn tone(x: vec3<i32>) -> vec3<u32> {
    let lr = pc.m_r.x * x.x + pc.m_r.y * x.y + pc.m_r.z * x.z + pc.m_r.w;
    let lg = pc.m_g.x * x.x + pc.m_g.y * x.y + pc.m_g.z * x.z + pc.m_g.w;
    let lb = pc.m_b.x * x.x + pc.m_b.y * x.y + pc.m_b.z * x.z + pc.m_b.w;
    let lin = clamp(vec3<i32>(lr, lg, lb) >> vec3<u32>(MATRIX_SHIFT), vec3<i32>(0), vec3<i32>(LIN_MAX));
    return vec3<u32>(lut[lin.x], lut[lin.y], lut[lin.z]);
}

fn luma(t: vec3<u32>) -> u32 {
    let v = KY_R * i32(t.x) + KY_G * i32(t.y) + KY_B * i32(t.z) + Y_OFFSET;
    return u32(clamp(v >> Y_SHIFT, 0, 255));
}

// Cb | Cr << 8 of a 2x2 cell from the sum of its four codes.
fn chroma(s: vec3<u32>) -> u32 {
    let r = i32(s.x);
    let g = i32(s.y);
    let b = i32(s.z);
    let cb = clamp((KCB_R * r + KCB_G * g + KCB_B * b + C_OFFSET) >> C_SHIFT, 0, 255);
    let cr = clamp((KCR_R * r + KCR_G * g + KCR_B * b + C_OFFSET) >> C_SHIFT, 0, 255);
    return u32(cb) | (u32(cr) << 8u);
}

// The block's tone codes: row 0 a0..a3, row 1 b0..b3.
struct Codes8 {
    a0: vec3<u32>,
    a1: vec3<u32>,
    a2: vec3<u32>,
    a3: vec3<u32>,
    b0: vec3<u32>,
    b1: vec3<u32>,
    b2: vec3<u32>,
    b3: vec3<u32>,
}

fn codes(s: Block8) -> Codes8 {
    return Codes8(tone(s.a0), tone(s.a1), tone(s.a2), tone(s.a3), tone(s.b0), tone(s.b1), tone(s.b2), tone(s.b3));
}

// The block's NV12 words: Y rows 0 and 1, the CbCr word.
struct Words3 {
    y0: u32,
    y1: u32,
    uv: u32,
}

fn pack4(a: u32, b: u32, c: u32, d: u32) -> u32 {
    return a | (b << 8u) | (c << 16u) | (d << 24u);
}

fn nv12_words(t: Codes8) -> Words3 {
    let c0 = chroma((t.a0 + t.a1) + (t.b0 + t.b1));
    let c1 = chroma((t.a2 + t.a3) + (t.b2 + t.b3));
    return Words3(
        pack4(luma(t.a0), luma(t.a1), luma(t.a2), luma(t.a3)),
        pack4(luma(t.b0), luma(t.b1), luma(t.b2), luma(t.b3)),
        c0 | (c1 << 16u)
    );
}

// ---- temporal blend (STAGE_TEMPORAL) ------------------------------------

// Each byte of `cur` blended with `prev`'s: weight w/256 on the current
// byte, w = min(256, 64 + k |cur - prev|), so a still pixel keeps 3/4 of
// its past and a change of 192/k codes or more passes whole.
fn blend4(cur: u32, prev: u32, k: u32) -> u32 {
    var out = 0u;
    for (var i = 0u; i < 4u; i++) {
        let c = byte_of(cur, i);
        let p = byte_of(prev, i);
        let a = select(p - c, c - p, c >= p);
        let w = min(256u, 64u + k * a);
        out |= ((p * (256u - w) + c * w + 128u) >> 8u) << (8u * i);
    }
    return out;
}

// Writes the block's words, through the temporal blend when the variant
// has it, and into the history too under FLAG_HISTORY.
fn store(bx: u32, by: u32, words: Words3) {
    let row0 = (2u * by) * pc.y_stride + bx;
    let row1 = row0 + pc.y_stride;
    let uv = pc.uv_offset + by * pc.uv_stride + bx;
    var w = words;
    if (has_stage(STAGE_TEMPORAL)) {
        w.y0 = blend4(w.y0, prev_out[row0], TEMPORAL_K_LUMA);
        w.y1 = blend4(w.y1, prev_out[row1], TEMPORAL_K_LUMA);
        w.uv = blend4(w.uv, prev_out[uv], TEMPORAL_K_CHROMA);
    }
    out_buf[row0] = w.y0;
    out_buf[row1] = w.y1;
    out_buf[uv] = w.uv;
    if ((pc.flags & FLAG_HISTORY) != 0u) {
        prev_out[row0] = w.y0;
        prev_out[row1] = w.y1;
        prev_out[uv] = w.uv;
    }
}
