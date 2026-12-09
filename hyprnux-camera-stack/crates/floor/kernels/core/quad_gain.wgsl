// The quad gain stage (src/quad_gain.rs is the same arithmetic):
// per raw sample, after the static defect correction and after the
// statistics took their quads, v' = (((v - BLACK)·g + 2048) >> 12) + BLACK,
// g the Q4.12 gain of the sample's absolute phase (x & 3) + 4·(y & 3) in
// the block's 32x32 tile; a sample at or above CLIP_LEVEL is kept. The
// table follows the tone entries in `lut`, from word `pc.pad0`; 0 is off.
// With every gain 4096 the stage changes nothing.

const QG_TILE: u32 = 32u;
const QG_TILES_X: u32 = 121u;
const QG_TILES_Y: u32 = 68u;

// The block's tile, one vec4 of gains (phases x & 3 = 0..3) per y & 3.
var<private> qg0: vec4<i32>;
var<private> qg1: vec4<i32>;
var<private> qg2: vec4<i32>;
var<private> qg3: vec4<i32>;

fn qg_on() -> bool {
    return pc.pad0 != 0u;
}

fn qg_pair(w0: u32, w1: u32) -> vec4<i32> {
    return vec4<i32>(vec4<u32>(w0 & 0xffffu, w0 >> 16u, w1 & 0xffffu, w1 >> 16u));
}

// Loads the tile of block (bx, by): the tile of its raw centre.
// Only when qg_on().
fn qg_load(bx: u32, by: u32) {
    let cx = pc.x0 + BLOCK_W * FACTOR * bx + (BLOCK_W / 2u) * FACTOR;
    let cy = pc.y0 + BLOCK_H * FACTOR * by + (BLOCK_H / 2u) * FACTOR;
    let tx = min(cx / QG_TILE, QG_TILES_X - 1u);
    let ty = min(cy / QG_TILE, QG_TILES_Y - 1u);
    let at = pc.pad0 + 8u * (ty * QG_TILES_X + tx);
    qg0 = qg_pair(lut[at], lut[at + 1u]);
    qg1 = qg_pair(lut[at + 2u], lut[at + 3u]);
    qg2 = qg_pair(lut[at + 4u], lut[at + 5u]);
    qg3 = qg_pair(lut[at + 6u], lut[at + 7u]);
}

// The gains of raw row y (phases x & 3 = 0..3).
fn qg_row(y: u32) -> vec4<i32> {
    let odd = (y & 1u) != 0u;
    return select(select(qg0, qg1, odd), select(qg2, qg3, odd), (y & 2u) != 0u);
}

fn qg3v(v: vec3<i32>, g: vec3<i32>) -> vec3<i32> {
    let s = (((v - vec3<i32>(BLACK)) * g + vec3<i32>(2048)) >> vec3<u32>(12u)) + vec3<i32>(BLACK);
    return select(s, v, v >= vec3<i32>(CLIP_LEVEL));
}

fn qg4v(v: vec4<i32>, g: vec4<i32>) -> vec4<i32> {
    let s = (((v - vec4<i32>(BLACK)) * g + vec4<i32>(2048)) >> vec4<u32>(12u)) + vec4<i32>(BLACK);
    return select(s, v, v >= vec4<i32>(CLIP_LEVEL));
}

fn qg1v(v: i32, g: i32) -> i32 {
    let s = (((v - BLACK) * g + 2048) >> 12u) + BLACK;
    return select(s, v, v >= CLIP_LEVEL);
}

// Six of row y: `a` holds x & 3 = 1..3, `b` 0..2.
fn qg_six(s: Six, y: u32) -> Six {
    let g = qg_row(y);
    return Six(qg3v(s.a, g.yzw), qg3v(s.b, g.xyz));
}

fn qg_eight(e: Eight, y: u32) -> Eight {
    let g = qg_row(y);
    return Eight(qg4v(e.a, g), qg4v(e.b, g));
}

// Ten of row y: m1 has x & 3 = 3, a and b 0..3, p8 0.
fn qg_ten(t: Ten, y: u32) -> Ten {
    let g = qg_row(y);
    return Ten(qg1v(t.m1, g.w), qg4v(t.a, g), qg4v(t.b, g), qg1v(t.p8, g.x));
}

fn qg_twelve(t: Twelve, y: u32) -> Twelve {
    let g = qg_row(y);
    return Twelve(qg4v(t.a, g), qg4v(t.b, g), qg4v(t.c, g));
}
