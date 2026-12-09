// S3: defect correction of the tile's taps, in place in workgroup memory,
// reading S2 values only (as the CPU reference), so the result depends on
// neither tiles nor bands.
//
// Corrupt and static samples (the map holds the static and the learned
// defects) are replaced without a test, on every row. Otherwise, with
// dynamic correction on and the sample in the frame's band of rows
// (P_DPC_ROWS: one of crate::params::DPC_BANDS, rotating per frame), the
// 8 same-colour neighbours at distance d
// (reflected at the active area's edges) give the two largest n1 ≥ n2, the
// two smallest m1 ≤ m2 and μ = (Σ − n1 − m1) / 6; the threshold is the
// table's T at the pre-gain level (μ − pedestal)·4096 / g, brought to the
// post-gain scale (T·g + 2048) >> 12; hot when v > n2 + T, cold when
// v + T < m2. A replaced sample takes the rounded mean of the pair (H, V,
// D1, D2) with the smallest difference and no forced tap (ties in that
// order), else the rounded mean of the non-forced neighbours, else of all
// eight; its clip flag becomes its taps'. S4 sums its pre-gain level as
// pre_of_replacement (sensor/s2.wgsl) of the new value.
//
// In place without a second copy of the tile: a round first tests every
// sample not yet replaced and appends each replacement (one word: tile
// index, value, clip bit, detection) to a workgroup list, then applies the
// list in four passes split by `index & 3`, so no two invocations of a pass
// write the same word. A replaced sample is marked (F_MARK); a later test
// that meets a marked neighbour recomputes its S2 value from the raw frame
// (S2 is a pure function of the position). When a round finds more
// replacements than the list holds, the rest are found again in the next
// round; the round count is bounded by TILE_SAMPLES / FIX_CAP. Detections
// in the tile's own part of the statistics window go to the global list
// (`defects`: word 0 counts every detection, entries follow up to the
// capacity), so each detection is listed once whatever the overlaps.

const APPLY_ROUNDS: u32 = FIX_CAP / WG;
const S3_ROUNDS: u32 = TILE_SAMPLES / FIX_CAP;
const NO_FIX: u32 = 0xffffffffu;

var<workgroup> fix_list: array<u32, FIX_CAP>;
var<workgroup> fix_count: atomic<u32>;
var<workgroup> fix_total: u32;

// The S2 value (x) and flags (y) of a tile sample, recomputed when S3 has
// already replaced it.
fn s2_of(t: Tile, x: u32, y: u32) -> vec2<u32> {
    let i = tile_index(t, x, y);
    let f = tf(i);
    if ((f & F_MARK) != 0u) {
        let s = s2_at(x, y);
        return vec2<u32>(s & 0xffffu, s >> 16u);
    }
    return vec2<u32>(tv(i), f);
}

fn reflect_up(c: u32, hi: u32, d: u32) -> u32 {
    return select(c - d, c + d, c + d < hi);
}

fn reflect_down(c: u32, lo: u32, d: u32) -> u32 {
    return select(c + d, c - d, c >= lo + d);
}

// The two largest and two smallest neighbour values seen so far, as a sort
// would give them (ties kept).
struct Extremes {
    hi1: u32,
    hi2: u32,
    lo1: u32,
    lo2: u32,
}

fn fold(e: Extremes, v: u32) -> Extremes {
    return Extremes(max(e.hi1, v), max(e.hi2, min(e.hi1, v)), min(e.lo1, v), min(e.lo2, max(e.lo1, v)));
}

// The non-forced neighbours, for the fallback mean.
struct Pool {
    count: u32,
    total: u32,
    clipped: u32,
}

fn pool_add(pool: Pool, n: vec2<u32>) -> Pool {
    if ((n.y & F_FORCED) != 0u) {
        return pool;
    }
    return Pool(pool.count + 1u, pool.total + n.x, pool.clipped | (n.y & F_CLIPPED));
}

// The pair's (difference, rounded mean | clip bit << 16), or none when a tap
// is forced.
fn pair_of(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (((a.y | b.y) & F_FORCED) != 0u) {
        return vec2<u32>(NO_FIX, 0u);
    }
    let diff = max(a.x, b.x) - min(a.x, b.x);
    let clipped = ((a.y | b.y) & F_CLIPPED) >> 1u;
    return vec2<u32>(diff, ((a.x + b.x + 1u) >> 1u) | (clipped << 16u));
}

fn better(best: vec2<u32>, candidate: vec2<u32>) -> vec2<u32> {
    return select(best, candidate, candidate.x < best.x);
}

// S3 at (x, y), whose S2 value and flags are v and f: NO_FIX when the
// sample keeps them, else value | clip bit << 16 | detection << 17
// (detection 0: forced, 1: hot, 2: cold).
fn s3_fix(t: Tile, x: u32, y: u32, v: u32, f: u32, dynamic: bool) -> u32 {
    let forced = (f & F_FORCED) != 0u;
    if (!forced && !dynamic) {
        return NO_FIX;
    }
    let d = params[P_DPC_DISTANCE];
    let ax0 = params[P_ACTIVE];
    let ay0 = params[P_ACTIVE + 1u];
    let ax1 = ax0 + params[P_ACTIVE + 2u];
    let ay1 = ay0 + params[P_ACTIVE + 3u];
    let xm = reflect_down(x, ax0, d);
    let xp = reflect_up(x, ax1, d);
    let ym = reflect_down(y, ay0, d);
    let yp = reflect_up(y, ay1, d);
    // H pair, V pair, D1 pair, D2 pair.
    let n0 = s2_of(t, xm, y);
    let n1 = s2_of(t, xp, y);
    let n2 = s2_of(t, x, ym);
    let n3 = s2_of(t, x, yp);
    let n4 = s2_of(t, xm, ym);
    let n5 = s2_of(t, xp, yp);
    let n6 = s2_of(t, xp, ym);
    let n7 = s2_of(t, xm, yp);
    var detection = 0u;
    if (!forced) {
        var e = Extremes(0u, 0u, 0xffffffffu, 0xffffffffu);
        e = fold(e, n0.x);
        e = fold(e, n1.x);
        e = fold(e, n2.x);
        e = fold(e, n3.x);
        e = fold(e, n4.x);
        e = fold(e, n5.x);
        e = fold(e, n6.x);
        e = fold(e, n7.x);
        let sum = n0.x + n1.x + n2.x + n3.x + n4.x + n5.x + n6.x + n7.x;
        let mu = (sum - e.hi1 - e.lo1) / 6u;
        let pedestal = params[P_PEDESTAL];
        let g = gain_at(x, y);
        let level = ((max(mu, pedestal) - pedestal) * 4096u) / g;
        let entry = min(level >> params[P_THRESHOLD_SHIFT], 255u);
        let threshold = (tables[tables[T_THRESHOLDS] + entry] * g + 2048u) >> 12u;
        if (v > e.hi2 + threshold) {
            detection = 1u;
        } else if (v + threshold < e.lo2) {
            detection = 2u;
        } else {
            return NO_FIX;
        }
    }
    var best = vec2<u32>(NO_FIX, 0u);
    best = better(best, pair_of(n0, n1));
    best = better(best, pair_of(n2, n3));
    best = better(best, pair_of(n4, n5));
    best = better(best, pair_of(n6, n7));
    var replaced = best.y;
    if (best.x == NO_FIX) {
        var pool = Pool(0u, 0u, 0u);
        pool = pool_add(pool, n0);
        pool = pool_add(pool, n1);
        pool = pool_add(pool, n2);
        pool = pool_add(pool, n3);
        pool = pool_add(pool, n4);
        pool = pool_add(pool, n5);
        pool = pool_add(pool, n6);
        pool = pool_add(pool, n7);
        if (pool.count == 0u) {
            pool.count = 8u;
            pool.total = n0.x + n1.x + n2.x + n3.x + n4.x + n5.x + n6.x + n7.x;
            pool.clipped = (n0.y | n1.y | n2.y | n3.y | n4.y | n5.y | n6.y | n7.y) & F_CLIPPED;
        }
        let mean = (pool.total + pool.count / 2u) / pool.count;
        replaced = mean | ((pool.clipped >> 1u) << 16u);
    }
    return replaced | (detection << 17u);
}

// Lists a detection at tile index `i` when the tile owns its window sample.
fn list_detection(t: Tile, i: u32, detection: u32) {
    let row = i / t.rw;
    let x = t.rx0 + (i - row * t.rw);
    let y = t.ry0 + row;
    if (x >= t.ox0 && x < t.ox1 && y >= t.oy0 && y < t.oy1) {
        let at = atomicAdd(&defects[0], 1u);
        if (at < params[P_LIST_CAPACITY]) {
            let entry = (x & 0x7fffu) | ((y & 0x7fffu) << 15u) | ((detection - 1u) << 30u);
            atomicStore(&defects[1u + at], entry);
        }
    }
}

// Applies the stored replacements whose tile index is `part` modulo 4.
fn apply_fixes(lid: u32, t: Tile, stored: u32, part: u32) {
    for (var r = 0u; r < APPLY_ROUNDS; r++) {
        let e = lid + r * WG;
        if (e < stored) {
            let entry = fix_list[e];
            let i = entry & 0x1fffu;
            if ((i & 3u) == part) {
                let value = (entry >> 13u) & 0xffffu;
                let clipped = (entry >> 29u) & 1u;
                let detection = entry >> 30u;
                let f = (tf(i) & ~F_CLIPPED) | (clipped << 1u) | (detection << 3u) | F_MARK;
                let vw = i >> 1u;
                let vs = (i & 1u) * 16u;
                tile_v[vw] = (tile_v[vw] & ~(0xffffu << vs)) | (value << vs);
                let fw = i >> 2u;
                let fs = (i & 3u) * 8u;
                tile_f[fw] = (tile_f[fw] & ~(0xffu << fs)) | (f << fs);
                if (detection != 0u) {
                    list_detection(t, i, detection);
                }
            }
        }
    }
}

fn s3_tile(lid: u32, t: Tile) {
    let band0 = params[P_DPC_ROWS];
    let band1 = params[P_DPC_ROWS + 1u];
    let dynamic = SPEC_DPC_DYNAMIC && t.ty0 < band1 && band0 < t.ty1;
    let width = t.tx1 - t.tx0;
    let taps = width * (t.ty1 - t.ty0);
    let walk = tile_walk(lid, WG, width);
    for (var sweep = 0u; sweep < S3_ROUNDS; sweep++) {
        var s = walk;
        for (var r = 0u; r < SAMPLE_ROUNDS; r++) {
            let k = lid + r * WG;
            let here = s;
            s = tile_walk_on(s, width);
            if (k < taps) {
                let x = t.tx0 + here.col;
                let y = t.ty0 + here.row;
                let i = tile_index(t, x, y);
                let f = tf(i);
                if ((f & F_MARK) == 0u) {
                    let fix = s3_fix(t, x, y, tv(i), f, dynamic && y >= band0 && y < band1);
                    if (fix != NO_FIX) {
                        let at = atomicAdd(&fix_count, 1u);
                        if (at < FIX_CAP) {
                            fix_list[at] = i | (fix << 13u);
                        }
                    }
                }
            }
        }
        workgroupBarrier();
        if (lid == 0u) {
            fix_total = atomicLoad(&fix_count);
            atomicStore(&fix_count, 0u);
        }
        let total = workgroupUniformLoad(&fix_total);
        if (total == 0u) {
            break;
        }
        let stored = min(total, FIX_CAP);
        apply_fixes(lid, t, stored, 0u);
        workgroupBarrier();
        apply_fixes(lid, t, stored, 1u);
        workgroupBarrier();
        apply_fixes(lid, t, stored, 2u);
        workgroupBarrier();
        apply_fixes(lid, t, stored, 3u);
        workgroupBarrier();
        if (total <= FIX_CAP) {
            break;
        }
    }
}
