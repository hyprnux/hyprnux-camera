// One workgroup's tile: the raw region it loads (its taps widened by the
// defect distance, inside the active area), S1 and S2 of every sample of it
// into workgroup memory at 3 bytes a sample (the planner's RAW_SAMPLE_BYTES),
// and the clear of the statistics accumulators.
//
// The tile is stored flat, row after row at the raw region's own width with
// no padding, so it fits the planner's limit exactly: values two to a word
// (`tile_v`), flags four to a word (`tile_f`). Each invocation fills whole
// words (four consecutive samples), so the load needs no atomics. The
// pre-gain levels S4 sums are not kept: S4 reads them from the raw frame
// again (sensor/s4.wgsl), which keeps the tile at 3 bytes a sample.
//
// Every loop runs a build-time count of rounds: the host checks the plan
// against TILE_SAMPLES before any pipeline exists, so no data can make a
// loop run longer.

const LOAD_ROUNDS: u32 = TILE_SAMPLES / 4u / WG;
const SAMPLE_ROUNDS: u32 = TILE_SAMPLES / WG;

var<workgroup> tile_v: array<u32, TILE_V_WORDS>;
var<workgroup> tile_f: array<u32, TILE_F_WORDS>;

// The tile's regions, absolute mode coordinates, half-open.
struct Tile {
    // The raw region in workgroup memory, and its width.
    rx0: u32,
    ry0: u32,
    rw: u32,
    rh: u32,
    // The taps S3 corrects.
    tx0: u32,
    tx1: u32,
    ty0: u32,
    ty1: u32,
    // The part of the statistics window the tile owns (whole quads).
    ox0: u32,
    ox1: u32,
    oy0: u32,
    oy1: u32,
    // The part of the sensor plane the tile writes (debug output).
    px0: u32,
    px1: u32,
    py0: u32,
    py1: u32,
    // The zone of the first owned quad, and where the next zone starts.
    zx0: u32,
    sx: u32,
    zy0: u32,
    sy: u32,
}

fn tile_of(column: u32, row: u32) -> Tile {
    let ex = tables[T_TILES_X] + column * T_TILE_WORDS;
    let ey = tables[T_TILES_Y] + row * T_TILE_WORDS;
    var t: Tile;
    t.rx0 = tables[ex];
    t.rw = tables[ex + 1u] - t.rx0;
    t.tx0 = tables[ex + 2u];
    t.tx1 = tables[ex + 3u];
    t.ox0 = tables[ex + 4u];
    t.ox1 = tables[ex + 5u];
    t.px0 = tables[ex + 6u];
    t.px1 = tables[ex + 7u];
    t.zx0 = tables[ex + 8u];
    t.sx = tables[ex + 9u];
    t.ry0 = tables[ey];
    t.rh = tables[ey + 1u] - t.ry0;
    t.ty0 = tables[ey + 2u];
    t.ty1 = tables[ey + 3u];
    t.oy0 = tables[ey + 4u];
    t.oy1 = tables[ey + 5u];
    t.py0 = tables[ey + 6u];
    t.py1 = tables[ey + 7u];
    t.zy0 = tables[ey + 8u];
    t.sy = tables[ey + 9u];
    return t;
}

// The tile index of (x, y), which lies in the raw region.
fn tile_index(t: Tile, x: u32, y: u32) -> u32 {
    return (y - t.ry0) * t.rw + (x - t.rx0);
}

fn tv(i: u32) -> u32 {
    return (tile_v[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu;
}

fn tf(i: u32) -> u32 {
    return (tile_f[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu;
}

// An invocation's place in a row-major region of width w across its
// rounds: flat index k = k0 + r·step has row ⌊k / w⌋ and column k mod w.
// The walk keeps both by addition (step = q·w + m), so a round costs no
// division; the values are the division's.
struct TileWalk {
    row: u32,
    col: u32,
    q: u32,
    m: u32,
}

fn tile_walk(k0: u32, step: u32, w: u32) -> TileWalk {
    var s: TileWalk;
    s.row = k0 / w;
    s.col = k0 - s.row * w;
    s.q = step / w;
    s.m = step - s.q * w;
    return s;
}

// The walk one round on (k + step): col + m < 2·w, so one wrap at most.
fn tile_walk_on(s: TileWalk, w: u32) -> TileWalk {
    var n = s;
    n.col = s.col + s.m;
    n.row = s.row + s.q;
    if (n.col >= w) {
        n.col -= w;
        n.row += 1u;
    }
    return n;
}

// The walk one index on (k + 1).
fn tile_walk_next(s: TileWalk, w: u32) -> TileWalk {
    var n = s;
    n.col = s.col + 1u;
    if (n.col >= w) {
        n.col = 0u;
        n.row += 1u;
    }
    return n;
}

// S2 of flat tile index `i`, at s's row and column of the raw region (0
// past the region's end: padding).
fn s2_flat(t: Tile, i: u32, s: TileWalk) -> u32 {
    if (i >= t.rw * t.rh) {
        return 0u;
    }
    return s2_at(t.rx0 + s.col, t.ry0 + s.row);
}

fn load_tile(lid: u32, t: Tile) {
    s2_begin();
    let groups = (t.rw * t.rh + 3u) / 4u;
    var s = tile_walk(4u * lid, 4u * WG, t.rw);
    for (var r = 0u; r < LOAD_ROUNDS; r++) {
        let k = lid + r * WG;
        if (k < groups) {
            let i = 4u * k;
            let sb = tile_walk_next(s, t.rw);
            let sc = tile_walk_next(sb, t.rw);
            let sd = tile_walk_next(sc, t.rw);
            let a = s2_flat(t, i, s);
            let b = s2_flat(t, i + 1u, sb);
            let c = s2_flat(t, i + 2u, sc);
            let d = s2_flat(t, i + 3u, sd);
            tile_v[2u * k] = (a & 0xffffu) | (b << 16u);
            tile_v[2u * k + 1u] = (c & 0xffffu) | (d << 16u);
            tile_f[k] = (a >> 16u) | ((b >> 16u) << 8u) | ((c >> 16u) << 16u) | ((d >> 16u) << 24u);
        }
        s = tile_walk_on(s, t.rw);
    }
    clear_accumulators(lid);
}
