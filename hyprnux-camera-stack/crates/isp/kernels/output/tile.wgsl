// One output tile: the output pixels a workgroup owns (the S5 kernels'
// OWN_W x OWN_H, S6's and the tail's S6_TILE and TAIL_TILE squares; the
// frame's last column and row of tiles shorter), and the workgroup memory
// the stages after S4 share.
//
// The stages read neighbours: S8's left chroma siting reads the pixel left
// of the tile, S7 reads S6 two pixels (two cells) away. So the tail loads
// S6's result around its tile, its cells widened by 3, from the back state
// copy, where S6's own pass (output/s6.wgsl) wrote it once per cell from
// the S5 planes in global memory.
//
// The S5 kernel runs in chunks: rectangles of one tile's outputs whose
// sensor span fits its workgroup memory (the host's chunk lists, checked
// against the build's limits); each resamples its outputs into `fmem`'s S5
// region (the tile widened by HALO5), then copies them to the S5 planes.
//
// `fmem` holds f32 values (bitcast) or integers at fixed offsets; phases
// reuse it:
// - S5: CLIP (S8's pixels), S5_Y (the S5 region's luma), S5_C (its cells'
//   C1, C2 interleaved), SCRATCH (the chunk's staging or demosaic);
// - S6's pass: its grid's differences (S6D, S6DC), its cells' new ages
//   (S6AGE) and local3x3's levels (S6LEVEL);
// - the tail: S7C (S7's chroma); Y6, GUIDE and C6 (S6's result loaded
//   from the back copy) and W7 (S7's weights) past it; S8's CODES over
//   them once dead.

// The geometry (OWN_W, OWN_H, HALO5, S5_W, S5_CW, S6_*, S8_W, TAIL_*,
// Y7_*, C7_*, R7_*, CODES_W, PACK_ROUNDS),
// the offsets (M_*) and FMEM_WORDS, the kernel's own, are WGSL constants
// build.rs writes from crate::abi::fmem, which also checks that regions
// sharing words never live in the same phase.

var<workgroup> fmem: array<u32, FMEM_WORDS>;
var<workgroup> clipped_outputs: atomic<u32>;

// The output tile: owned outputs [x0, x1) x [y0, y1), the frame's size.
struct FTile {
    x0: u32,
    x1: u32,
    y0: u32,
    y1: u32,
    w: u32,
    h: u32,
}

// One chunk: outputs [a, b) x [c, d) and their sensor span [sx0, sx1) x
// [sy0, sy1).
struct Chunk {
    a: u32,
    b: u32,
    c: u32,
    d: u32,
    sx0: u32,
    sx1: u32,
    sy0: u32,
    sy1: u32,
}

fn ftile_of(column: u32, row: u32) -> FTile {
    var f: FTile;
    f.w = params[P_OUTPUT_WIDTH];
    f.h = params[P_OUTPUT_HEIGHT];
    f.x0 = column * OWN_W;
    f.x1 = min(f.x0 + OWN_W, f.w);
    f.y0 = row * OWN_H;
    f.y1 = min(f.y0 + OWN_H, f.h);
    return f;
}

// Chunk column kx and chunk row ky of the chunk lists (each chunk inside
// one tile).
fn chunk_of(kx: u32, ky: u32) -> Chunk {
    let ex = tables[F_CHUNKS_X] + kx * F_CHUNK_WORDS;
    let ey = tables[F_CHUNKS_Y] + ky * F_CHUNK_WORDS;
    var c: Chunk;
    c.a = tables[ex];
    c.b = tables[ex + 1u];
    c.sx0 = tables[ex + 2u];
    c.sx1 = tables[ex + 3u];
    c.c = tables[ey];
    c.d = tables[ey + 1u];
    c.sy0 = tables[ey + 2u];
    c.sy1 = tables[ey + 3u];
    return c;
}

fn fget(i: u32) -> f32 {
    return bitcast<f32>(fmem[i]);
}

fn fset(i: u32, v: f32) {
    fmem[i] = bitcast<u32>(v);
}

fn pf(i: u32) -> f32 {
    return bitcast<f32>(params[i]);
}

fn tf32(i: u32) -> f32 {
    return bitcast<f32>(tables[i]);
}

// One S2 sample's signal in DN: the pedestal off, negatives kept.
fn signal(p: u32) -> f32 {
    return (f32(p) - 1024.0) * 0.0625;
}

// σ² = a·max(level, 0) + b, floored at 1/256 (crate::cpu::noise_variance).
fn noise_variance(at: u32, level: f32) -> f32 {
    return max(pf(at) * max(level, 0.0) + pf(at + 1u), 1.0 / 256.0);
}

fn cell_mean(a: f32, b: f32, c: f32, d: f32) -> f32 {
    return ((a + b) + (c + d)) * 0.25;
}

fn to_opponent(r: f32, g: f32, b: f32) -> vec3<f32> {
    return vec3<f32>(((r + 2.0 * g) + b) * 0.25, (r - b) * 0.5, ((2.0 * g - r) - b) * 0.25);
}

// The state update weight 1/(age + 1) at age a in 1/32 frame
// (crate::cpu::temporal::age_weight).
fn age_weight(a: u32) -> f32 {
    return f32(AGE_ONE) / f32(a + AGE_ONE);
}
