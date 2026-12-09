// The ladder's 3A statistics (STAGE_STATS): the full pipeline's statistics
// slot (src/abi.rs `stats`; src/stats.rs writes the host's part and is the
// CPU reference), from the raw samples of each block's own quads
// (floor_core.wgsl `stat_quads`), in the floor's pass.
//
// Per sample, its level before any gain, pre = (m − BLACK)·16, and its clip
// flag (m ≥ CLIP_LEVEL). With STAGE_DPC, a sample the static map marks
// takes the full pipeline's static replacement instead (S3: the pair of
// same-colour neighbours at distance 2 with the smallest difference, else
// their pool), whatever the floor's own correction gave the picture. Then,
// as S4:
// - every quad: its clipped samples per channel, and its quad row's
//   ΣGr + ΣGb (the row profile);
// - the quads of sampled rows (raw rows 0-3 of each 8): their zone's
//   channel sums, clipped quads (one sample clipped or more) and maximum
//   (of max(pre, 0)), and the histogram bin of
//   max(R, (Gr + Gb) >> 1, B) over the max(pre, 0) values.
// A block keeps its sums in registers (a run of equal bins is one add), a
// workgroup in workgroup memory; the workgroup then adds its non-zero words
// to the slot's buffer, which the host clears after the header before the
// dispatch.

@group(0) @binding(3) var<storage, read_write> stats: array<atomic<u32>>;

const WITH_STATS: bool = (STAGES & STAGE_STATS) != 0u;
// Per local zone: ΣR, ΣGr, ΣGb, ΣB, clipped quads, max.
const LZ_FIELDS: u32 = 6u;
const LZ_WORDS: u32 = LZX * LZY * LZ_FIELDS;
const ROW_WORDS: u32 = WG_Y * FACTOR;
const WG_N: u32 = WG_X * WG_Y;
const PRE_ONE: i32 = i32(1u << PRE_SHIFT);
const NO_ZONE: u32 = 0xffffffffu;

var<workgroup> zone_acc: array<atomic<u32>, LZ_WORDS>;
var<workgroup> hist_acc: array<atomic<u32>, STATS_BINS>;
var<workgroup> row_acc: array<atomic<u32>, ROW_WORDS>;
var<workgroup> clip_acc: array<atomic<u32>, 4>;

// Clears the workgroup sums; a barrier must follow.
fn stats_zero(li: u32) {
    for (var i = li; i < LZ_WORDS; i += WG_N) {
        atomicStore(&zone_acc[i], 0u);
    }
    for (var i = li; i < STATS_BINS; i += WG_N) {
        atomicStore(&hist_acc[i], 0u);
    }
    for (var i = li; i < ROW_WORDS; i += WG_N) {
        atomicStore(&row_acc[i], 0u);
    }
    if (li < 4u) {
        atomicStore(&clip_acc[li], 0u);
    }
}

// The zone of block (bx, by)'s first quad.
fn zone_of(bx: u32, by: u32) -> vec2<u32> {
    return vec2<u32>(bx * ZONES_X / pc.blocks_x, by * ZONES_Y / pc.blocks_y);
}

// S3's static replacement of mapped sample (x, y): its pre-gain level and
// clip flag (0 or 1). The neighbours at distance 2, reflected inside the
// active area, in pairs H, V, D1, D2; a pair is usable when the map marks
// neither tap. The usable pair with the smallest difference (the first of
// equals) gives (va + vb + 1) >> 1, else the usable taps' rounded mean, else
// all eight's; the clip flag is the chosen taps'. A tap's value is
// pre + PEDESTAL (the gain is one).
fn replaced(x: u32, y: u32) -> vec2<i32> {
    let d = DPC_DISTANCE;
    let xm = select(x + d, x - d, x >= ACTIVE_X0 + d);
    let xp = select(x - d, x + d, x + d < ACTIVE_X1);
    let ym = select(y + d, y - d, y >= d);
    let yp = select(y - d, y + d, y + d < pc.raw_height);
    var xs = array<u32, 8>(xm, xp, x, x, xm, xp, xp, xm);
    var ys = array<u32, 8>(y, y, ym, yp, ym, yp, ym, yp);
    var v: array<i32, 8>;
    var free = 0u;
    var clipped = 0u;
    for (var k = 0u; k < 8u; k++) {
        let m = sample_at(xs[k], ys[k]);
        v[k] = (m - BLACK) * PRE_ONE + PEDESTAL;
        free |= u32(!is_defect(xs[k], ys[k])) << k;
        clipped |= u32(m >= CLIP_LEVEL) << k;
    }
    var best = 4u;
    var best_diff = 0x7fffffff;
    for (var p = 0u; p < 4u; p++) {
        let a = 2u * p;
        if (((free >> a) & 3u) == 3u) {
            let diff = abs(v[a] - v[a + 1u]);
            if (diff < best_diff) {
                best_diff = diff;
                best = p;
            }
        }
    }
    if (best < 4u) {
        let a = 2u * best;
        let value = (v[a] + v[a + 1u] + 1) >> 1u;
        return vec2<i32>(value - PEDESTAL, i32(((clipped >> a) & 3u) != 0u));
    }
    let pool = select(0xffu, free, free != 0u);
    var n = 0;
    var sum = 0;
    for (var k = 0u; k < 8u; k++) {
        if (((pool >> k) & 1u) != 0u) {
            n += 1;
            sum += v[k];
        }
    }
    let value = i32((u32(sum) + u32(n) / 2u) / u32(n));
    return vec2<i32>(value - PEDESTAL, i32((clipped & pool) != 0u));
}

// One quad's levels and clip flags, (R, Gr, Gb, B).
struct QuadPre {
    pre: vec4<i32>,
    clip: vec4<bool>,
}

// Quad q (raw values as loaded) with its Gr at (x, y); in a block the map
// flags, each mapped sample replaced.
fn quad_pre(q: vec4<i32>, x: u32, y: u32, slow: bool) -> QuadPre {
    var o: QuadPre;
    o.pre = (q - vec4<i32>(BLACK)) * PRE_ONE;
    o.clip = q >= vec4<i32>(CLIP_LEVEL);
    if (slow) {
        let xs = vec4<u32>(x + 1u, x, x + 1u, x);
        let ys = vec4<u32>(y, y, y + 1u, y + 1u);
        for (var c = 0u; c < 4u; c++) {
            if (is_defect(xs[c], ys[c])) {
                let r = replaced(xs[c], ys[c]);
                o.pre[c] = r.x;
                o.clip[c] = r.y != 0;
            }
        }
    }
    return o;
}

// One zone's sums in a block.
struct ZoneSum {
    sums: vec4<i32>,
    clipped: u32,
    max_level: u32,
    quads: u32,
}

fn zone_add(z: ptr<function, ZoneSum>, q: QuadPre, top: u32) {
    (*z).sums += q.pre;
    (*z).clipped += u32(any(q.clip));
    (*z).max_level = max((*z).max_level, top);
    (*z).quads += 1u;
}

// A block's zone sums into the workgroup's, then cleared.
fn zone_flush(origin: vec2<u32>, zx: u32, zy: u32, z: ptr<function, ZoneSum>) {
    if ((*z).quads == 0u) {
        return;
    }
    let at = ((zy - origin.y) * LZX + (zx - origin.x)) * LZ_FIELDS;
    let s = (*z).sums;
    atomicAdd(&zone_acc[at], bitcast<u32>(s.x));
    atomicAdd(&zone_acc[at + 1u], bitcast<u32>(s.y));
    atomicAdd(&zone_acc[at + 2u], bitcast<u32>(s.z));
    atomicAdd(&zone_acc[at + 3u], bitcast<u32>(s.w));
    if ((*z).clipped != 0u) {
        atomicAdd(&zone_acc[at + 4u], (*z).clipped);
    }
    if ((*z).max_level != 0u) {
        atomicMax(&zone_acc[at + 5u], (*z).max_level);
    }
    *z = ZoneSum(vec4<i32>(0), 0u, 0u, 0u);
}

// Block (bx, by)'s quads (`stat_quads`, filled by `block_sums`) into the
// workgroup sums; `origin` is the zone of the workgroup's first written
// block and `first_by` its first written block row.
fn stats_block(origin: vec2<u32>, first_by: u32, bx: u32, by: u32) {
    let slow = block_flagged(bx, by);
    let quads_x = QX * pc.blocks_x;
    let quads_y = FACTOR * pc.blocks_y;
    // The block's quad columns lie in one zone, or in two: those before
    // `split` in zx0, the others in zx1.
    let q0 = QX * bx;
    let zx0 = q0 * ZONES_X / quads_x;
    let zx1 = (q0 + QX - 1u) * ZONES_X / quads_x;
    let split = select(QX, (zx1 * quads_x + ZONES_X - 1u) / ZONES_X - q0, zx1 != zx0);
    let x0 = pc.x0 + 4u * FACTOR * bx;
    var left = ZoneSum(vec4<i32>(0), 0u, 0u, 0u);
    var right = ZoneSum(vec4<i32>(0), 0u, 0u, 0u);
    var zy_now = NO_ZONE;
    var clips = vec4<u32>(0u);
    var run_bin = 0u;
    var run = 0u;
    for (var j = 0u; j < FACTOR; j++) {
        let qr = FACTOR * by + j;
        let y = pc.y0 + 2u * qr;
        let sampled = (y & 4u) == 0u;
        let zy = qr * ZONES_Y / quads_y;
        if (sampled && zy != zy_now) {
            if (zy_now != NO_ZONE) {
                zone_flush(origin, zx0, zy_now, &left);
                zone_flush(origin, zx1, zy_now, &right);
            }
            zy_now = zy;
        }
        var row = 0;
        for (var i = 0u; i < QX; i++) {
            let q = quad_pre(stat_quads[j * QX + i], x0 + 2u * i, y, slow);
            clips += vec4<u32>(q.clip);
            row += q.pre.y + q.pre.z;
            if (sampled) {
                let pos = max(q.pre, vec4<i32>(0));
                let level = u32(max(max(pos.x, pos.w), (pos.y + pos.z) >> 1u));
                let bin = min(level >> HIST_SHIFT, HIST_TOP) >> BIN_SHIFT;
                if (bin != run_bin) {
                    if (run != 0u) {
                        atomicAdd(&hist_acc[run_bin], run);
                    }
                    run_bin = bin;
                    run = 0u;
                }
                run += 1u;
                let top = u32(max(max(pos.x, pos.y), max(pos.z, pos.w)));
                if (i < split) {
                    zone_add(&left, q, top);
                } else {
                    zone_add(&right, q, top);
                }
            }
        }
        if (row != 0) {
            atomicAdd(&row_acc[(by - first_by) * FACTOR + j], bitcast<u32>(row));
        }
    }
    if (zy_now != NO_ZONE) {
        zone_flush(origin, zx0, zy_now, &left);
        zone_flush(origin, zx1, zy_now, &right);
    }
    if (run != 0u) {
        atomicAdd(&hist_acc[run_bin], run);
    }
    if (any(clips != vec4<u32>(0u))) {
        for (var c = 0u; c < 4u; c++) {
            if (clips[c] != 0u) {
                atomicAdd(&clip_acc[c], clips[c]);
            }
        }
    }
}

// The workgroup's non-zero sums into the slot's buffer; a barrier must
// precede.
fn stats_flush(origin: vec2<u32>, first_by: u32, li: u32) {
    for (var i = li; i < LZ_WORDS; i += WG_N) {
        let v = atomicLoad(&zone_acc[i]);
        let lz = i / LZ_FIELDS;
        let field = i % LZ_FIELDS;
        let zx = origin.x + lz % LZX;
        let zy = origin.y + lz / LZX;
        if (v != 0u && zx < ZONES_X && zy < ZONES_Y) {
            let at = STATS_ZONES + (zy * ZONES_X + zx) * STATS_ZONE_WORDS;
            if (field < 4u) {
                atomicAdd(&stats[at + field], v);
            } else if (field == 4u) {
                atomicAdd(&stats[at + STATS_ZONE_CLIPPED], v);
            } else {
                atomicMax(&stats[at + STATS_ZONE_MAX], v);
            }
        }
    }
    for (var i = li; i < STATS_BINS; i += WG_N) {
        let v = atomicLoad(&hist_acc[i]);
        if (v != 0u) {
            atomicAdd(&stats[STATS_HIST + i], v);
        }
    }
    for (var i = li; i < ROW_WORDS; i += WG_N) {
        let v = atomicLoad(&row_acc[i]);
        let r = first_by * FACTOR + i;
        if (v != 0u && r < FACTOR * pc.blocks_y) {
            atomicAdd(&stats[STATS_ROWS + r], v);
        }
    }
    if (li < 4u) {
        let v = atomicLoad(&clip_acc[li]);
        if (v != 0u) {
            atomicAdd(&stats[STATS_CLIPPED + li], v);
        }
    }
}
