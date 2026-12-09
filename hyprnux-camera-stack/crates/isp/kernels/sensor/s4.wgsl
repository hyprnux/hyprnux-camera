// S4: the statistics of the tile's own part of the window, whole 2x2 quads
// on the absolute even grid, as crate::stats lays them out and with the
// CPU reference's arithmetic, all before the gain on the samples' pre-gain
// levels (pre_level: S2's pre, S3's pre_of_replacement): zones (ΣR, ΣGr, ΣGb,
// ΣB in 1/16 DN, valid quads, clipped quads, max), the histogram of
// max(R, (Gr + Gb) >> 1, B) over max(pre, 0) (mono: the max of four),
// the green row profile, the optional per-phase sums, and the counters. A
// quad with a corrupt sample is counted, not summed. The counters and the
// row profile take every quad; the zones, the histogram and the phase sums
// take the quads of every second pair of quad rows (`sampled_row`: sensor
// rows 0-3 of each 8, counted on the 4-cell motif, so each kept group holds
// the four phases of the cell), half the window. The kernel's
// SPEC_STATS (crate::spec) gives the channel layout the quads are summed
// by, SPEC_PHASE_SUMS the per-phase sums.
//
// Three levels, so each global word takes one atomic per tile:
// - per invocation, private sums over its quads; the tile spans at most
//   2x2 zones (the planner's rule), so the pass runs once per local zone
//   with one zone's sums live at a time;
// - per subgroup, subgroupAdd/subgroupMax of those sums, at any subgroup
//   size, then one workgroup atomic per subgroup and word; the histogram,
//   row and phase words take a workgroup atomic per quad;
// - per tile, one global atomic per non-zero zone word and row into the
//   slot; the histogram and the counters go to the tile's band copy
//   (isp/buffers.wgsl), so a global word takes the atomics of one band's
//   tiles only, and the statistics kernel (isp_stats.wgsl) adds the copies
//   into the slot.
// Integer sums are exact, so the order of the atomics changes nothing: the
// slot is bit-identical across runs, tiles and bands.
//
// Counters are summed two to a word (16-bit halves): a tile holds at most
// TILE_SAMPLES / 4 quads, so no half carries into the other.

const QUAD_ROUNDS: u32 = TILE_SAMPLES / 4u / WG;

var<workgroup> wg_counts: array<atomic<u32>, 6>;
var<workgroup> wg_zone: array<atomic<u32>, 4u * S_ZONE_WORDS>;
var<workgroup> wg_hist: array<atomic<u32>, S_HISTOGRAM_WORDS>;
var<workgroup> wg_rows: array<atomic<u32>, ROWS_CAP>;
var<workgroup> wg_phase: array<atomic<u32>, 4u * S_PHASE_ZONE_WORDS>;

// The counters, two to a word: quads | valid, clipped position 0 | 1,
// clipped 2 | 3, corrupt | static, hot | cold, underflows (pre < −pedestal)
// | 0 (overflows are always 0: crate::layout::min_black).
struct Counts {
    quads: u32,
    clip01: u32,
    clip23: u32,
    corrupt: u32,
    detected: u32,
    range: u32,
}

fn clear_accumulators(lid: u32) {
    atomicStore(&wg_hist[lid], 0u);
    if (lid < ROWS_CAP) {
        atomicStore(&wg_rows[lid], 0u);
    }
    if (lid < 4u * S_PHASE_ZONE_WORDS) {
        atomicStore(&wg_phase[lid], 0u);
    }
    if (lid < 4u * S_ZONE_WORDS) {
        atomicStore(&wg_zone[lid], 0u);
    }
    if (lid < 6u) {
        atomicStore(&wg_counts[lid], 0u);
    }
    if (lid == 0u) {
        atomicStore(&fix_count, 0u);
    }
}

// Whether the zones, histogram and phase sums take quad row `qy` (even):
// rows 0-3 of each 8 counted from the cell phase `cpy`.
fn sampled_row(qy: u32, cpy: u32) -> bool {
    return ((qy + 8u - cpy) & 4u) == 0u;
}

fn bit(f: u32, mask: u32) -> u32 {
    return select(0u, 1u, (f & mask) != 0u);
}

// The pre-gain level of tile sample i at (x, y): S2's `pre`, read from the
// raw frame again rather than kept in the tile, or for a sample S3 replaced
// (F_MARK) its new value brought back before the gain.
fn pre_level(i: u32, x: u32, y: u32) -> i32 {
    if ((tf(i) & F_MARK) != 0u) {
        return pre_of_replacement(x, y, tv(i), gain_at(x, y));
    }
    return pre_of(x, y, raw_sample(x, y) & c_depth_mask);
}

// One local zone: the quads of [x0, x1) × [y0, y1) (even bounds), into
// local zone `lz` (0..4) and the counters.
fn zone_pass(lid: u32, sg_lane: u32, t: Tile, lz: u32, x0: u32, x1: u32, y0: u32, y1: u32, counts: ptr<function, Counts>) {
    let pedestal = i32(params[P_PEDESTAL]);
    let cell = params[P_CELL_PHASE];
    let cpx = select(cell & 0xffu, 0u, cell == 0xffffffffu);
    let cpy = select((cell >> 8u) & 0xffu, 0u, cell == 0xffffffffu);
    let hist_shift = params[P_HISTOGRAM_SHIFT];
    let bins = tables[T_BINS];
    let qw = (x1 - x0) / 2u;
    let quads = qw * ((y1 - y0) / 2u);
    var s0 = 0;
    var s1 = 0;
    var s2 = 0;
    var s3 = 0;
    var valid = 0u;
    var clipped = 0u;
    var zmax = 0u;
    for (var r = 0u; r < QUAD_ROUNDS; r++) {
        let q = lid + r * WG;
        if (q < quads) {
            let qr = q / qw;
            let qx = x0 + 2u * (q - qr * qw);
            let qy = y0 + 2u * qr;
            let i0 = tile_index(t, qx, qy);
            let i2 = i0 + t.rw;
            let f0 = tf(i0) & F_PLANE;
            let f1 = tf(i0 + 1u) & F_PLANE;
            let f2 = tf(i2) & F_PLANE;
            let f3 = tf(i2 + 1u) & F_PLANE;
            let corrupt = bit(f0, F_CORRUPT) + bit(f1, F_CORRUPT) + bit(f2, F_CORRUPT) + bit(f3, F_CORRUPT);
            let fs = f0 | (f1 << 8u) | (f2 << 16u) | (f3 << 24u);
            // Per-flag sample counts: each flag bit of the four samples.
            let static_n = countOneBits(fs & 0x04040404u);
            let hot_n = countOneBits(fs & 0x08080808u);
            let cold_n = countOneBits(fs & 0x10101010u);
            let v0 = pre_level(i0, qx, qy);
            let v1 = pre_level(i0 + 1u, qx + 1u, qy);
            let v2 = pre_level(i2, qx, qy + 1u);
            let v3 = pre_level(i2 + 1u, qx + 1u, qy + 1u);
            let under_n = select(0u, 1u, v0 < -pedestal) + select(0u, 1u, v1 < -pedestal)
                + select(0u, 1u, v2 < -pedestal) + select(0u, 1u, v3 < -pedestal);
            (*counts).quads += 1u;
            (*counts).corrupt += corrupt | (static_n << 16u);
            (*counts).detected += hot_n | (cold_n << 16u);
            (*counts).range += under_n;
            if (corrupt == 0u) {
                (*counts).quads += 1u << 16u;
                let c0 = bit(f0, F_CLIPPED);
                let c1 = bit(f1, F_CLIPPED);
                let c2 = bit(f2, F_CLIPPED);
                let c3 = bit(f3, F_CLIPPED);
                (*counts).clip01 += c0 | (c1 << 16u);
                (*counts).clip23 += c2 | (c3 << 16u);
                var row_sum: i32;
                if (SPEC_STATS == STATS_MONO) {
                    row_sum = v0 + v1 + v2 + v3;
                } else if (SPEC_STATS == STATS_GREEN_DIAGONAL) {
                    row_sum = v0 + v3;
                } else {
                    row_sum = v1 + v2;
                }
                atomicAdd(&wg_rows[(qy - t.oy0) >> 1u], bitcast<u32>(row_sum));
                if (!sampled_row(qy, cpy)) {
                    continue;
                }
                valid += 1u;
                s0 += v0;
                s1 += v1;
                s2 += v2;
                s3 += v3;
                zmax = max(zmax, u32(max(max(max(v0, v1), max(v2, v3)), 0)));
                let any_clipped = c0 | c1 | c2 | c3;
                clipped += any_clipped;
                let p0 = u32(max(v0, 0));
                let p1 = u32(max(v1, 0));
                let p2 = u32(max(v2, 0));
                let p3 = u32(max(v3, 0));
                var level: u32;
                if (SPEC_STATS == STATS_MONO) {
                    level = max(max(p0, p1), max(p2, p3));
                } else if (SPEC_STATS == STATS_GREEN_DIAGONAL) {
                    level = max(max(p1, p2), (p0 + p3) >> 1u);
                } else {
                    level = max(max(p0, p3), (p1 + p2) >> 1u);
                }
                let bin = tables[bins + min(level >> hist_shift, 1023u)];
                atomicAdd(&wg_hist[bin], 1u);
                if (SPEC_PHASE_SUMS && any_clipped == 0u) {
                    let base = lz * S_PHASE_ZONE_WORDS;
                    let px = qx + 4u - cpx;
                    let py = qy + 4u - cpy;
                    atomicAdd(&wg_phase[base + (px & 3u) + 4u * (py & 3u)], bitcast<u32>(v0));
                    atomicAdd(&wg_phase[base + ((px + 1u) & 3u) + 4u * (py & 3u)], bitcast<u32>(v1));
                    atomicAdd(&wg_phase[base + (px & 3u) + 4u * ((py + 1u) & 3u)], bitcast<u32>(v2));
                    atomicAdd(&wg_phase[base + ((px + 1u) & 3u) + 4u * ((py + 1u) & 3u)], bitcast<u32>(v3));
                    let quad_phase = ((px & 3u) >> 1u) + 2u * ((py & 3u) >> 1u);
                    atomicAdd(&wg_phase[base + 16u + quad_phase], 1u);
                }
            }
        }
    }
    let r0 = subgroupAdd(s0);
    let r1 = subgroupAdd(s1);
    let r2 = subgroupAdd(s2);
    let r3 = subgroupAdd(s3);
    let rv = subgroupAdd(valid);
    let rc = subgroupAdd(clipped);
    let rm = subgroupMax(zmax);
    if (sg_lane == 0u) {
        let b = lz * S_ZONE_WORDS;
        atomicAdd(&wg_zone[b], bitcast<u32>(r0));
        atomicAdd(&wg_zone[b + 1u], bitcast<u32>(r1));
        atomicAdd(&wg_zone[b + 2u], bitcast<u32>(r2));
        atomicAdd(&wg_zone[b + 3u], bitcast<u32>(r3));
        atomicAdd(&wg_zone[b + 4u], rv);
        atomicAdd(&wg_zone[b + 5u], rc);
        atomicMax(&wg_zone[b + 6u], rm);
    }
}

fn add_nonzero(at: u32, value: u32) {
    if (value != 0u) {
        atomicAdd(&stats[at], value);
    }
}

// Counter word `w` of the tile into the two counters it holds, in the
// tile's band copy.
fn flush_counters(w: u32, channels: u32) {
    let packed = atomicLoad(&wg_counts[w]);
    var a = C_QUADS;
    var b = C_VALID_QUADS;
    switch w {
        case 1u: {
            a = C_CLIPPED_R + (channels & 3u);
            b = C_CLIPPED_R + ((channels >> 2u) & 3u);
        }
        case 2u: {
            a = C_CLIPPED_R + ((channels >> 4u) & 3u);
            b = C_CLIPPED_R + ((channels >> 6u) & 3u);
        }
        case 3u: {
            a = C_CORRUPT;
            b = C_STATIC;
        }
        case 4u: {
            a = C_HOT;
            b = C_COLD;
        }
        case 5u: {
            copy_add(COPY_COUNTERS + C_UNDERFLOWS, packed);
            return;
        }
        default: {}
    }
    copy_add(COPY_COUNTERS + a, packed & 0xffffu);
    copy_add(COPY_COUNTERS + b, packed >> 16u);
}

// The tile's accumulators out of workgroup memory (zones and rows into the
// slot, the histogram and counters into the band copy): one global atomic
// per non-zero word, spread over the invocations.
fn flush(lid: u32, t: Tile) {
    let zones_x = params[P_ZONES_X];
    let zones = zones_x * params[P_ZONES_Y];
    let hist_at = S_ZONES + S_ZONE_WORDS * zones;
    let rows_at = hist_at + S_HISTOGRAM_WORDS;
    let phase_at = rows_at + params[P_ROW_PAIRS];
    let channels = tables[T_CHANNELS];
    copy_add(lid, atomicLoad(&wg_hist[lid]));
    if (lid < 6u) {
        flush_counters(lid, channels);
    }
    let local_rows = (t.oy1 - t.oy0) >> 1u;
    if (lid < local_rows) {
        let row = ((t.oy0 - params[P_WINDOW + 1u]) >> 1u) + lid;
        add_nonzero(rows_at + row, atomicLoad(&wg_rows[lid]));
    }
    // Zone words: lanes 32..64, eight per local zone.
    if (lid >= 32u && lid < 64u) {
        let k = lid - 32u;
        let lz = k >> 3u;
        let w = k & 7u;
        let zone = (t.zy0 + (lz >> 1u)) * zones_x + t.zx0 + (lz & 1u);
        let value = atomicLoad(&wg_zone[k]);
        if (w < 4u) {
            add_nonzero(S_ZONES + S_ZONE_WORDS * zone + ((channels >> (2u * w)) & 3u), value);
        } else if (w < 6u) {
            add_nonzero(S_ZONES + S_ZONE_WORDS * zone + w, value);
        } else if (w == 6u && value != 0u) {
            atomicMax(&stats[S_ZONES + S_ZONE_WORDS * zone + 6u], value);
        }
    }
    // Phase words: lanes 96..176, twenty per local zone.
    if (lid >= 96u && lid < 176u) {
        let k = lid - 96u;
        let lz = k / S_PHASE_ZONE_WORDS;
        let zone = (t.zy0 + (lz >> 1u)) * zones_x + t.zx0 + (lz & 1u);
        add_nonzero(phase_at + S_PHASE_ZONE_WORDS * zone + (k - lz * S_PHASE_ZONE_WORDS), atomicLoad(&wg_phase[k]));
    }
}

fn s4_tile(lid: u32, sg_lane: u32, t: Tile) {
    var counts = Counts(0u, 0u, 0u, 0u, 0u, 0u);
    // Local zone lz: left or right of sx (bit 0), above or below sy (bit 1).
    for (var lz = 0u; lz < 4u; lz++) {
        let right = (lz & 1u) != 0u;
        let below = (lz & 2u) != 0u;
        let x0 = select(t.ox0, t.sx, right);
        let x1 = select(t.sx, t.ox1, right);
        let y0 = select(t.oy0, t.sy, below);
        let y1 = select(t.sy, t.oy1, below);
        if (x1 > x0 && y1 > y0) {
            zone_pass(lid, sg_lane, t, lz, x0, x1, y0, y1, &counts);
        }
    }
    let quads = subgroupAdd(counts.quads);
    let clip01 = subgroupAdd(counts.clip01);
    let clip23 = subgroupAdd(counts.clip23);
    let corrupt = subgroupAdd(counts.corrupt);
    let detected = subgroupAdd(counts.detected);
    let range = subgroupAdd(counts.range);
    if (sg_lane == 0u) {
        atomicAdd(&wg_counts[0], quads);
        atomicAdd(&wg_counts[1], clip01);
        atomicAdd(&wg_counts[2], clip23);
        atomicAdd(&wg_counts[3], corrupt);
        atomicAdd(&wg_counts[4], detected);
        atomicAdd(&wg_counts[5], range);
    }
    workgroupBarrier();
    flush(lid, t);
}
