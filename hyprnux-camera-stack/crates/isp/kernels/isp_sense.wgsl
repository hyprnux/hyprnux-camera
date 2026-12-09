// The sense pass (crate::spec::Kernel::Sense, the front of every stream it
// admits, crate::isp_pass):
// reduce at load straight from a CSI-2 RAW10 frame into the S5 planes, one
// invocation per 2x2 output cell, then crate::cpu::sensor's S3 defect
// correction as a sparse fix-up, and S4's statistics. Two entry points
// (SPEC_FIX_UP): the lean pass folds every cell from its raw levels; the
// fix-up, dispatched after it, folds again, S3 on the way, only the cells
// whose record S3 can change (see below) and overwrites their records. The
// integers are crate::cpu::fold's
// (the CPU reference, on the plane S3 corrected), per output (ox, oy) and
// parity (px, py), c = px + 2·py:
//
//   p    = (m − black[c])·2^shift                   m = the sample & mask
//   L    = bilinear of shading plane c at the entries' cell and ω
//   G[φ] = (M_abs[φ]·L + 2048) >> 12                φ = (x & 3) + 4·(y & 3)
//   h_j  = Σ_i a_x[i]·rnd(p(x_i, y_j)·G[φ], 10)
//   Vq   = rnd(Σ_j a_y[j]·rnd(h_j, 12), 12)
//
// with rnd(v, k) = (v + 2^(k−1)) >> k; the clipped fraction folds the clip
// bits (m ≥ the clip threshold) the same way without the inner rounding,
// and combines the four parities by the Q12 shares, x then y; the codes
// come from one rounding each (fold_code, crate::abi::s5::fold_code).
//
// The host (crate::isp_pass, Front::Sense) admits Block4 only: per axis
// every entry has two taps of weight 2048 and the share 2048, parity 1
// starts one sample after parity 0 (on an even first), and a cell's second
// output two samples after its first. With the halves the fold is
//
//   Vq = (h_0 + h_1 + 1) >> 1,  h_j = (t_0j + t_1j + 1) >> 1,  t = rnd(p·G, 10)
//
// ((2048·(a + b) + 2048) >> 12 = (a + b + 1) >> 1 exactly), and the clipped
// fraction of an output is 256·N, N its clipped taps over the four parities.
// A cell reads a 6x6 window from (x0, y0), its first output's parity 0
// first taps: output (dx, dy) on parity (px, py) taps the window at
// (2·dx + px + 2·i, 2·dy + py + 2·j), i, j < 2; every tap of a parity is on
// CFA position c.
//
// The lean pass works one row parity py at a time (its three window rows,
// both column parities: a third of the registers a whole window takes).
// Per window row it loads the 32 aligned bytes that hold the row's 10 (two
// RAW10 groups from x0's, x0 even) as two vec4 loads, then aligns and
// unpacks the six samples it needs. The shading nodes of a parity are
// loaded once per distinct grid cell among its four outputs.
//
// Defect correction (S3 at distance 2: the host admits windows whose ring
// stays inside the active area, so no neighbour reflects) changes the
// window's levels before the fold. A sample is forced when the defect map
// (the static and the learned defects, one word per 32 samples) marks it;
// otherwise, on the frame's band of rows (P_DPC_ROWS), it is tested against
// its 8 same-colour neighbours at distance 2 on their S2 values. A forced
// or detected sample takes S3's replacement, its level as
// pre_of_replacement of the new value and its clip flag from its taps. So
// only a cell whose window holds a forced sample or a band row can differ
// from the lean pass: the fix-up's invocations are first the band's cell
// rows (push: the first and the count, from the host), then the cells of
// the host's list (the cells whose window holds a mapped sample, built when
// the map changes: its count then the cells, cy·cells_x + cx, from word
// F_FIX_CELLS of the map's buffer), those on the band left to the band's
// invocations. A fix-up cell takes four lanes, one per parity, whose sums
// the cell adds across its lanes (the band alone is 1/DPC_BANDS of the
// cells: a lane per cell leaves the GPU short of lanes). A parity with nothing to
// replace only loads its levels; otherwise its lane walks the
// parity's 3x3 samples and their ring, a 5x5 grid two samples apart, down one grid row
// at a time (a runtime loop holding three rows): it unpacks and gains the
// row (S2: v = rnd(p·g, 12) + pedestal at the sample's own gain g, the
// bilinear in Q8 of the combined nodes (M_abs[φ]·S[c] + 2048) >> 12 of its
// grid cell), then tests and replaces the row above, whose neighbours are
// now in, and folds the parity. Detections in the invocation's own part of
// the statistics window go to the defect list.
//
// Statistics (a frame with statistics: crate::cpu::sensor's S4, the same
// integers, on the pre-gain levels the fold reads): the lean pass counts
// every cell but the fix-up's (the dynamic band's cell rows, and the listed
// cells: one bit per cell after the list), the fix-up its own cells from
// their corrected samples. A cell counts the quads from its window's first
// sample up to the next cell's, inside the statistics window (c_own), all
// in one zone (the host checks it). RAW10 has no corrupt sample, so every
// quad is valid. Both passes count after their record is written, so that
// nothing of the fold is alive across the statistics nor the reverse
// (registers: the kernels stay at SIMD8 without spills): the lean pass
// takes its owned quad rows' row parity 1 levels where the fold left them
// and loads their row parity 0 levels again, the fix-up counts from the
// corrected levels its fold read. The zones, the
// counters and the row profile go by subgroup sums into workgroup memory
// (the fix-up's zones and rows straight to the slot), the histogram by a
// workgroup atomic per quad; then the zones and rows into the slot, the
// histogram and the counters into a band copy for the statistics kernel.
// Integer sums: the slot is the same whatever the order.
//
// SENSE_CUT is a build-time cut for the probe's cost split: CUT_FULL is
// the kernel; the others write one word per record that keeps their work
// live (CUT_LOADS the loads alone, CUT_LEVELS also the unpack, black and
// clip, CUT_GAINS also the defect correction, the shading and motif gains
// and each tap's p·G).
//
// This file is a template (crate build.rs): {{NAME}} is the entry point.
// Push constants: the lean pass's band's first workgroup row and its
// workgroup rows per band copy; the fix-up's first cell row on the dynamic
// band and that band's cell rows.

struct Push {
    first_row: u32,
    rows: u32,
    plane_base: u32,
}

var<push_constant> push: Push;

@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> tables: array<u32>;
@group(0) @binding(2) var<storage, read> raw4: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> static_map: array<u32>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> defects: array<atomic<u32>>;

//#use isp/buffers.wgsl
//#use isp/common.wgsl

const CUT_LOADS: u32 = 0u;
const CUT_LEVELS: u32 = 1u;
const CUT_GAINS: u32 = 2u;
const CUT_FULL: u32 = 3u;
const SENSE_CUT: u32 = CUT_FULL;

// The inner 3x3 of a parity's 5x5 grid (bit i + 5·j, i, j in 1..=3).
const INNER: u32 = 0x739c0u;

// The levels before the gain of the window rows py + 2·j (j < 3) of the
// current row parity, 6·j + column (after the fold: row parity 1's); slot
// 3, 18 + column, holds the lean statistics' row of row parity 0.
var<private> c_q: array<i32, 24>;
// The levels of the parity being folded, its window samples i + 3·j.
var<private> c_r: array<i32, 9>;
// The cell's fold entries per axis, e = 2·d + q: cell << 8 | ω.
var<private> c_xe: array<u32, 4>;
var<private> c_ye: array<u32, 4>;
// The window's first phase bit per axis: x0 & 3 = 2·c_bx.
var<private> c_bx: u32;
var<private> c_by: u32;
// The shading planes' first word, a plane's nodes, a node row's, the
// motif.
var<private> c_shading: u32;
var<private> c_plane: u32;
var<private> c_nx: u32;
var<private> c_motif: u32;
// The sums over the cell: per output the Y sum and the clipped taps, and
// the chroma parts (crate::cpu::fold::run_fold's c1, c2).
var<private> c_ysum: vec4<i32>;
var<private> c_clip: vec4<i32>;
var<private> c_c1: i32;
var<private> c_c2: i32;
// A parity's grid (i + 5·j, from (x0 − 2 + px, y0 − 2 + py), two samples
// apart) while its row j is in: rows j − 2, j − 1, j as S2 values, with the
// gain << 16 on the inner columns (their levels go to c_r, row by row).
var<private> c_g: array<array<u32, 5>, 3>;
// That grid's first column's and row's entries (T_COLUMNS, T_ROWS: cell |
// ω << 16, two words apart per grid sample), its first sample's grid
// column g_bx, plane c's first node in that column, the third node
// column's offset from it (clamped to the grid), its first sample's motif
// phase (x & 3) + 4·(y & 3), and per row the byte of the first sample's
// RAW10 group and that sample's place in it. Rows reload their nodes and
// gains: registers are what the correction path is short of.
var<private> g_cols: u32;
var<private> g_rows: u32;
var<private> g_bx: u32;
var<private> g_plane: u32;
var<private> g_third: u32;
var<private> g_phase: u32;
var<private> g_first: u32;
var<private> g_at: u32;
// The grid's inner samples detected hot and cold (bit i + 5·j); its mapped
// samples, those S3 replaced and, of those, the ones whose taps clip.
var<private> c_hot: u32;
var<private> c_cold: u32;
var<private> c_fm: u32;
var<private> c_fixed: u32;
var<private> c_fclip: u32;
// The defect map's words per row; the part of the statistics window this
// invocation lists, per axis first | end << 16 (end excluded).
var<private> c_map_words: u32;
var<private> c_own: vec2<u32>;

// The statistics (see the top). A cell counts its own quads among the nine
// at (x0 + 2·a, y0 + 2·b), a, b < 3 (its window's): bit a + 3·b of s_own,
// its sampled quad rows bit b of s_sampled, its zone, its first owned quad
// row in the window and that row's b, its quads past the zone's edge (bit
// a, then bit 3 + b: a quad there goes straight to its zone's words, as
// the few cells across an edge have). Its sums: the zone's per CFA
// position, sampled quads and clipped ones, its max; the green row sums
// per owned row from the first; the counters (the clipped samples per
// position, the quads, the underflows, the mapped and detected samples).
var<private> s_own: u32;
var<private> s_sampled: u32;
var<private> s_zone: u32;
var<private> s_row: u32;
var<private> s_shift: u32;
var<private> s_past: u32;
var<private> s_slots: u32;
var<private> s_zsum: vec4<i32>;
var<private> s_zvalid: u32;
var<private> s_zclip: u32;
var<private> s_zmax: u32;
var<private> s_rows: vec3<i32>;
var<private> s_clip: vec4<u32>;
var<private> s_quads: u32;
var<private> s_under: u32;
var<private> s_found: vec3<u32>;

const NONE: u32 = 0xffffffffu;

// The workgroup's accumulators: the histogram; the counters (quads, the
// clipped samples per position, underflows, mapped, hot, cold); the lean
// pass's zones (slot (zx & 7) + 8·(zy & 1), eight words: the four position
// sums, valid, clipped, max, then zone + 1, its key: the host checks a
// workgroup's zones take distinct slots) and quad rows (slot r & 15: its
// sum, then r + 1 at 16 + slot).
var<workgroup> wg_hist: array<atomic<u32>, S_HISTOGRAM_WORDS>;
var<workgroup> wg_counts: array<atomic<u32>, 10>;
var<workgroup> wg_zone: array<atomic<u32>, 128>;
var<workgroup> wg_rows: array<atomic<u32>, 32>;

// The grid's bilinear on one cell's nodes (g00, g10, g01, g11) at Q8
// weights (wx, wy): crate::tables::grid_bilinear, exact in wrapping u32
// (g00·(256 − w) + g10·w = 256·g00 + (g10 − g00)·w mod 2^32, and the true
// values are below 2^32).
fn grid_bilinear(g: vec4<u32>, wx: u32, wy: u32) -> u32 {
    let top = g.x * 256u + (g.y - g.x) * wx;
    let bottom = g.z * 256u + (g.w - g.z) * wx;
    return (top * 256u + (bottom - top) * wy + 32768u) >> 16u;
}

// The four nodes of plane c's grid cell (gx, gy).
fn nodes(c: u32, gx: u32, gy: u32) -> vec4<u32> {
    let n = c_shading + c * c_plane + gy * c_nx + gx;
    return vec4<u32>(tables[n], tables[n + 1u], tables[n + c_nx], tables[n + c_nx + 1u]);
}

// Fold entry e of the axis whose cell entries start at base, stride words
// apart: cell << 8 | ω.
fn entry(base: u32, stride: u32, e: u32) -> u32 {
    let at = base + e * stride;
    return ((tables[at] >> 24u) << 8u) | (tables[at + 1u] & 0xffu);
}

// v / 2^shift to the nearest integer, ties to even, plus zero, clamped to
// u16 (crate::abi::s5::fold_code).
fn fold_code(v: i32, shift: u32, zero: u32) -> u32 {
    let q = v >> shift;
    let r = v - (q << shift);
    let half = (1i << shift) >> 1u;
    let up = shift > 0u && (r > half || (r == half && (q & 1) == 1));
    return u32(clamp(q + select(0, 1, up) + i32(zero), 0, 65535));
}

// The sixteen bytes from byte b out of the two aligned vec4 that hold them
// (b & 15 ≤ 15): bytes 0-3, 4-7, 8-11, 12-15.
fn align_words(lo: vec4<u32>, hi: vec4<u32>, b: u32) -> vec4<u32> {
    let o = b & 15u;
    // The five words from the one holding byte o, in two steps of selects.
    let half = o >= 8u;
    let t0 = select(lo.x, lo.z, half);
    let t1 = select(lo.y, lo.w, half);
    let t2 = select(lo.z, hi.x, half);
    let t3 = select(lo.w, hi.y, half);
    let t4 = select(hi.x, hi.z, half);
    let t5 = select(hi.y, hi.w, half);
    let odd = (o & 4u) != 0u;
    let u0 = select(t0, t1, odd);
    let u1 = select(t1, t2, odd);
    let u2 = select(t2, t3, odd);
    let u3 = select(t3, t4, odd);
    let u4 = select(t4, t5, odd);
    // (u << 1) << (31 − s) is u << (32 − s), and 0 when s is 0.
    let s = 8u * (o & 3u);
    return vec4<u32>(
        (u0 >> s) | ((u1 << 1u) << (31u - s)),
        (u1 >> s) | ((u2 << 1u) << (31u - s)),
        (u2 >> s) | ((u3 << 1u) << (31u - s)),
        (u3 >> s) | ((u4 << 1u) << (31u - s)),
    );
}

// Sample p (0-11) of the three RAW10 groups that start a: its high byte,
// then its two low bits from the group's fifth.
fn raw10_at(a: vec4<u32>, p: u32) -> u32 {
    let high = 5u * (p >> 2u) + (p & 3u);
    let low = 5u * (p >> 2u) + 4u;
    return (((a[high >> 2u] >> (8u * (high & 3u))) & 0xffu) << 2u)
        | ((a[low >> 2u] >> (8u * (low & 3u) + 2u * (p & 3u))) & 3u);
}

// Window row py + 2·j: its six levels into c_q's row slot (a constant at
// each call, so c_q's indices are), black and the clip level being the
// row's per column parity; a window that starts at x0 & 3 = 2 skips its
// first group's first two samples. CUT_LOADS and CUT_LEVELS fold what they
// keep into the result instead.
fn load_row(j: u32, slot: u32, py: u32, x0: u32, y0: u32, stride: u32, mask: u32, shift: u32, black: vec2<i32>, pclip: vec2<i32>) -> u32 {
    let b = (y0 + py + 2u * j) * stride + 5u * (x0 >> 2u);
    let lo = raw4[b >> 4u];
    let hi = raw4[(b >> 4u) + 1u];
    if (SENSE_CUT == CUT_LOADS) {
        return lo.x ^ lo.y ^ lo.z ^ lo.w ^ hi.x ^ hi.y ^ hi.z ^ hi.w;
    }
    let a = align_words(lo, hi, b);
    var keep = 0u;
    for (var k = 0u; k < 6u; k++) {
        let m = select(raw10_at(a, k), raw10_at(a, k + 2u), c_bx == 1u);
        let p = (i32(m & mask) - black[k & 1u]) << shift;
        c_q[6u * slot + k] = p;
        if (SENSE_CUT == CUT_LEVELS) {
            keep += u32(p) + select(0u, 1u, p >= pclip[k & 1u]);
        }
    }
    return keep;
}

// The levels of column parity px (a constant at each call) out of c_q.
fn take_parity(px: u32) {
    for (var k = 0u; k < 9u; k++) {
        c_r[k] = c_q[6u * (k / 3u) + 2u * (k % 3u) + px];
    }
}

// Row j of parity (px, py)'s window samples (j a constant at each call):
// its three levels into c_r.
fn level_row(j: u32, px: u32, py: u32, x0: u32, y0: u32, stride: u32, mask: u32, shift: u32, black: i32) {
    let b = (y0 + py + 2u * j) * stride + 5u * (x0 >> 2u);
    let a = align_words(raw4[b >> 4u], raw4[(b >> 4u) + 1u], b);
    let first = 2u * c_bx + px;
    for (var i = 0u; i < 3u; i++) {
        c_r[3u * j + i] = (i32(raw10_at(a, first + 2u * i) & mask) - black) << shift;
    }
}

// The n < 32 defect-map bits of row y from column x, bit k for x + k.
fn map_bits(y: u32, x: u32, n: u32) -> u32 {
    let i = y * c_map_words + (x >> 5u);
    let s = x & 31u;
    var bits = static_map[i] >> s;
    if (s + n > 32u) {
        bits |= static_map[i + 1u] << (32u - s);
    }
    return bits & ((1u << n) - 1u);
}

// Parity (px, py) of a cell to correct (runtime values; black and the clip
// level are the parity's): its levels into c_r, S3 on the way (see the
// top).
fn correct_parity(px: u32, py: u32, x0: u32, y0: u32, stride: u32, mask: u32, shift: u32, black: i32, pclip: i32) {
    let xr = x0 - 2u + px;
    let yr = y0 - 2u + py;
    var fm = 0u;
    var tested = 0u;
    for (var j = 0u; j < 5u; j++) {
        let y = yr + 2u * j;
        let b = map_bits(y, xr, 9u);
        fm |= ((b & 1u) | ((b >> 1u) & 2u) | ((b >> 2u) & 4u) | ((b >> 3u) & 8u) | ((b >> 4u) & 16u)) << (5u * j);
        let band = y >= params[P_DPC_ROWS] && y < params[P_DPC_ROWS + 1u];
        tested |= select(0u, 0x1fu << (5u * j), band);
    }
    tested &= INNER & ~fm;
    c_fm = fm;
    c_hot = 0u;
    c_cold = 0u;
    c_fixed = 0u;
    c_fclip = 0u;
    if (((fm & INNER) | tested) == 0u) {
        // Nothing of this parity to replace: its levels as they are.
        level_row(0u, px, py, x0, y0, stride, mask, shift, black);
        level_row(1u, px, py, x0, y0, stride, mask, shift, black);
        level_row(2u, px, py, x0, y0, stride, mask, shift, black);
    } else {
        correct_grid(px, py, x0, y0, xr, yr, fm, tested, stride, mask, shift, black, pclip);
    }
}

// The grid path of correct_parity: the parity's 5x5 grid row by row, its
// inner samples tested and replaced.
fn correct_grid(px: u32, py: u32, x0: u32, y0: u32, xr: u32, yr: u32, fm: u32, tested: u32, stride: u32, mask: u32, shift: u32, black: i32, pclip: i32) {
    // The grid spans 9 samples, so its columns fall in at most two cells
    // (the host admits cells of 10 samples or more): three node columns.
    g_cols = tables[T_COLUMNS] + xr;
    g_rows = tables[T_ROWS] + yr;
    g_bx = tables[g_cols] & 0xffffu;
    g_plane = c_shading + (px + 2u * py) * c_plane + g_bx;
    g_third = min(g_bx + 2u, c_nx - 1u) - g_bx;
    g_phase = (xr & 3u) + 4u * (yr & 3u);
    // A row's three RAW10 groups from xr's; the grid's samples are its
    // xr & 3, then every second one.
    g_first = 5u * (xr >> 2u);
    g_at = xr & 3u;
    var cm = 0u;
    for (var j = 0u; j < 5u; j++) {
        c_g[0] = c_g[1];
        c_g[1] = c_g[2];
        cm |= grid_row(j, yr, stride, mask, shift, black, pclip) << (5u * j);
        if (j < 2u) {
            continue;
        }
        // Inner row t has its neighbours: its tests (one call per sample,
        // so the indices into c_g are constants), then its replacements.
        let t = j - 1u;
        test_sample(1u, t, tested);
        test_sample(2u, t, tested);
        test_sample(3u, t, tested);
        let fix = (fm & INNER) | c_hot | c_cold;
        fix_sample(1u, t, fix, px, py, fm, cm, x0, y0, mask, shift, black, pclip);
        fix_sample(2u, t, fix, px, py, fm, cm, x0, y0, mask, shift, black, pclip);
        fix_sample(3u, t, fix, px, py, fm, cm, x0, y0, mask, shift, black, pclip);
    }
}

// Row j of the grid: its five samples' S2 values into c_g[2], with the
// gain on the inner columns; an inner row's (j in 1..=3) inner levels go
// to c_r's last row, the rows before moving up one. Returns the row's clip
// flags, bit i.
fn grid_row(j: u32, yr: u32, stride: u32, mask: u32, shift: u32, black: i32, pclip: i32) -> u32 {
    let b = (yr + 2u * j) * stride + g_first;
    let a = align_words(raw4[b >> 4u], raw4[(b >> 4u) + 1u], b);
    let re = tables[g_rows + 2u * j];
    let n = g_plane + (re & 0xffffu) * c_nx;
    let top = vec3<u32>(tables[n], tables[n + 1u], tables[n + g_third]);
    let bottom = vec3<u32>(tables[n + c_nx], tables[n + c_nx + 1u], tables[n + c_nx + g_third]);
    // The motif gains by i & 1: two samples on, phase ^ 2 (likewise rows).
    let phase = g_phase ^ (8u * (j & 1u));
    let motif = vec2<u32>(tables[c_motif + phase], tables[c_motif + (phase ^ 2u)]);
    let pedestal = i32(params[P_PEDESTAL]);
    var cm = 0u;
    var levels = vec3<i32>(0);
    for (var i = 0u; i < 5u; i++) {
        let ce = tables[g_cols + 2u * i];
        let right = (ce & 0xffffu) != g_bx;
        let s = select(vec4<u32>(top.xy, bottom.xy), vec4<u32>(top.yz, bottom.yz), right);
        let combined = (motif[i & 1u] * s + 2048u) >> vec4<u32>(12u);
        let g = grid_bilinear(combined, ce >> 16u, re >> 16u);
        let p = (i32(raw10_at(a, g_at + 2u * i) & mask) - black) << shift;
        let v = u32(clamp(((p * i32(g) + 2048) >> 12u) + pedestal, 0, 65535));
        let inner = i >= 1u && i <= 3u;
        c_g[2][i] = v | select(0u, g << 16u, inner);
        cm |= select(0u, 1u << i, p >= pclip);
        if (inner) {
            levels[i - 1u] = p;
        }
    }
    if (j >= 1u && j <= 3u) {
        c_r[0] = c_r[3];
        c_r[1] = c_r[4];
        c_r[2] = c_r[5];
        c_r[3] = c_r[6];
        c_r[4] = c_r[7];
        c_r[5] = c_r[8];
        c_r[6] = levels.x;
        c_r[7] = levels.y;
        c_r[8] = levels.z;
    }
    return cm;
}

// The grid places of the 8 neighbours of grid sample s, in S3's pair order
// H, V, D1, D2: (−1, 0) (1, 0), (0, −1) (0, 1), (−1, −1) (1, 1), (1, −1)
// (−1, 1).
fn ring(s: u32) -> array<u32, 8> {
    return array<u32, 8>(s - 1u, s + 1u, s - 5u, s + 5u, s - 6u, s + 6u, s - 4u, s + 4u);
}

// The S2 values of those neighbours of the middle row's column i (a
// constant at each call).
fn neighbours(i: u32) -> array<u32, 8> {
    let n = array<u32, 8>(
        c_g[1][i - 1u], c_g[1][i + 1u], c_g[0][i], c_g[2][i],
        c_g[0][i - 1u], c_g[2][i + 1u], c_g[0][i + 1u], c_g[2][i - 1u],
    );
    var out: array<u32, 8>;
    for (var k = 0u; k < 8u; k++) {
        out[k] = n[k] & 0xffffu;
    }
    return out;
}

// Inner grid sample (i, t) (i a constant at each call), when tested: S3's
// test into c_hot, c_cold (bit i + 5·t).
fn test_sample(i: u32, t: u32, tested: u32) {
    let s = i + 5u * t;
    if (((tested >> s) & 1u) != 0u) {
        let kind = detect(i);
        c_hot |= select(0u, 1u << s, kind == 1u);
        c_cold |= select(0u, 1u << s, kind == 2u);
    }
}

// S3's test of the middle row's column i (a constant at each call) against
// its neighbours: 1 hot, 2 cold, else 0.
fn detect(i: u32) -> u32 {
    let n = neighbours(i);
    let v = c_g[1][i] & 0xffffu;
    let g = c_g[1][i] >> 16u;
    let pedestal = params[P_PEDESTAL];
    // The two largest n1 ≥ n2 and smallest m1 ≤ m2, by pairs merged: the
    // top two of two top-two lists are max(a1, b1) and max(min(a1, b1),
    // max(a2, b2)) (likewise the bottom two).
    var hi: array<u32, 4>;
    var lo: array<u32, 4>;
    for (var k = 0u; k < 4u; k++) {
        hi[k] = max(n[2u * k], n[2u * k + 1u]);
        lo[k] = min(n[2u * k], n[2u * k + 1u]);
    }
    let h1 = vec2<u32>(max(hi[0], hi[1]), max(min(hi[0], hi[1]), max(lo[0], lo[1])));
    let h2 = vec2<u32>(max(hi[2], hi[3]), max(min(hi[2], hi[3]), max(lo[2], lo[3])));
    let l1 = vec2<u32>(min(lo[0], lo[1]), min(max(lo[0], lo[1]), min(hi[0], hi[1])));
    let l2 = vec2<u32>(min(lo[2], lo[3]), min(max(lo[2], lo[3]), min(hi[2], hi[3])));
    let n1 = max(h1.x, h2.x);
    let n2 = max(min(h1.x, h2.x), max(h1.y, h2.y));
    let m1 = min(l1.x, l2.x);
    let m2 = min(max(l1.x, l2.x), min(l1.y, l2.y));
    let sum = n[0] + n[1] + n[2] + n[3] + n[4] + n[5] + n[6] + n[7];
    let mu = (sum - n1 - m1) / 6u;
    let level = ((max(mu, pedestal) - pedestal) * 4096u) / g;
    let entry = min(level >> params[P_THRESHOLD_SHIFT], 255u);
    let t = (tables[tables[T_THRESHOLDS] + entry] * g + 2048u) >> 12u;
    return select(select(0u, 2u, v + t < m2), 1u, v > n2 + t);
}

// S3's replacement of inner grid sample (i, t) of parity (px, py) (i a
// constant at each call) when fix has it, forced or detected (c_hot,
// c_cold): the rounded mean of the neighbour pair with the smallest
// difference and no forced tap (ties in pair order), else of the free
// neighbours, else of all eight, its clip flag the taps'. Its level
// (pre_of_replacement: (q·4096 ± g/2) / g, q = v − pedestal, rounded half
// away from zero, clamped to the sensor's levels) goes to c_r, the
// clip count's change to c_clip, and a detection the invocation owns to
// the defect list.
fn fix_sample(i: u32, t: u32, fix: u32, px: u32, py: u32, fm: u32, cm: u32, x0: u32, y0: u32, mask: u32, shift: u32, black: i32, pclip: i32) {
    let s = i + 5u * t;
    if (((fix >> s) & 1u) == 0u) {
        return;
    }
    let kind = select(select(0u, 2u, ((c_cold >> s) & 1u) != 0u), 1u, ((c_hot >> s) & 1u) != 0u);
    let n = neighbours(i);
    let at = ring(s);
    var nf = 0u;
    var nc = 0u;
    for (var k = 0u; k < 8u; k++) {
        nf |= ((fm >> at[k]) & 1u) << k;
        nc |= ((cm >> at[k]) & 1u) << k;
    }
    var best = 0xffffffffu;
    var value = 0u;
    var clipped = false;
    for (var k = 0u; k < 4u; k++) {
        let a = n[2u * k];
        let b = n[2u * k + 1u];
        let d = max(a, b) - min(a, b);
        if (((nf >> (2u * k)) & 3u) == 0u && d < best) {
            best = d;
            value = (a + b + 1u) >> 1u;
            clipped = ((nc >> (2u * k)) & 3u) != 0u;
        }
    }
    if (best == 0xffffffffu) {
        let pool = select(0xffu, ~nf & 0xffu, nf != 0xffu);
        let count = countOneBits(pool);
        var total = 0u;
        for (var k = 0u; k < 8u; k++) {
            total += select(0u, n[k], ((pool >> k) & 1u) != 0u);
        }
        value = (total + count / 2u) / count;
        clipped = (nc & pool) != 0u;
    }
    let g = c_g[1][i] >> 16u;
    let q = i32(value) - i32(params[P_PEDESTAL]);
    let half = select(select(0, -i32(g >> 1u), q < 0), i32(g >> 1u), q > 0);
    let p = clamp((q * 4096 + half) / i32(g), -(black << shift), (i32(mask) - black) << shift);
    // Row t is c_r's middle row, or its last for the last row (grid_row
    // has moved no row past it).
    let last = t == 3u;
    c_r[2u + i] = select(p, c_r[2u + i], last);
    c_r[5u + i] = select(c_r[5u + i], p, last);
    // The fold counts p ≥ the clip level; the sample's flag is its taps'.
    // It is a tap of the outputs dx with dx ≤ i − 1 ≤ dx + 1 (likewise dy).
    c_fixed |= 1u << s;
    c_fclip |= select(0u, 1u << s, clipped);
    let d = select(0, 1, clipped) - select(0, 1, p >= pclip);
    let ox = vec2<i32>(select(0, 1, i <= 2u), select(0, 1, i >= 2u));
    let oy = vec2<i32>(select(0, 1, t <= 2u), select(0, 1, t >= 2u));
    c_clip += d * vec4<i32>(ox.x * oy.x, ox.y * oy.x, ox.x * oy.y, ox.y * oy.y);
    let x = x0 + px + 2u * (i - 1u);
    let y = y0 + py + 2u * (t - 1u);
    let own = (vec2<u32>(x, y) - (c_own & vec2<u32>(0xffffu))) < ((c_own >> vec2<u32>(16u)) - (c_own & vec2<u32>(0xffffu)));
    if (kind != 0u && all(own)) {
        let slot = atomicAdd(&defects[0], 1u);
        if (slot < params[P_LIST_CAPACITY]) {
            atomicStore(&defects[1u + slot], (x & 0x7fffu) | ((y & 0x7fffu) << 15u) | ((kind - 1u) << 30u));
        }
    }
}

// Output (dx, dy) on parity (px, py), on its cell's nodes g, entries' ω
// (wx, wy) and the parity's motif gains m by phase (a, b) = (0, 0), (1, 0),
// (0, 1), (1, 1), whose clip level is pclip: Vq and the clipped taps.
// CUT_GAINS: Σ rnd(p·G, 10).
fn fold_one(dx: u32, dy: u32, g: vec4<u32>, wx: u32, wy: u32, m: vec4<u32>, pclip: i32) -> vec2<i32> {
    let l = grid_bilinear(g, wx, wy);
    let by_phase = vec4<i32>((m * l + 2048u) >> vec4<u32>(12u));
    // Tap (i, j) is at phase a = (c_bx + dx + i) & 1, b = (c_by + dy + j)
    // & 1: the gains by tap, i + 2·j.
    let gx = select(by_phase, by_phase.yxwz, ((c_bx + dx) & 1u) == 1u);
    let gain = select(gx, gx.zwxy, ((c_by + dy) & 1u) == 1u);
    // The parity's window samples dx, dx + 1 of its rows dy, dy + 1.
    let at = 3u * dy + dx;
    let p = vec4<i32>(c_r[at], c_r[at + 1u], c_r[at + 3u], c_r[at + 4u]);
    let t = (p * gain + vec4<i32>(512)) >> vec4<u32>(10u);
    if (SENSE_CUT == CUT_GAINS) {
        return vec2<i32>(t.x + t.y + t.z + t.w, 0);
    }
    let h0 = (t.x + t.y + 1) >> 1u;
    let h1 = (t.z + t.w + 1) >> 1u;
    let clipped = select(vec4<i32>(0), vec4<i32>(1), p >= vec4<i32>(pclip));
    return vec2<i32>((h0 + h1 + 1) >> 1u, clipped.x + clipped.y + clipped.z + clipped.w);
}

// Parity (px, py) of the cell's four outputs, its levels in c_r, its fold
// entries xe (outputs dx = 0, 1) and ye (dy = 0, 1) and its clip level
// pclip, into the cell's sums.
fn fold_parity(px: u32, py: u32, xe: vec2<u32>, ye: vec2<u32>, pclip: i32) {
    let c = px + 2u * py;
    // Read here, not carried across the fix-up's correction (registers).
    let positions = tables[F_POSITIONS];
    let red = positions & 3u;
    let blue = (positions >> 6u) & 3u;
    let xa = xe.x;
    let xb = xe.y;
    let ya = ye.x;
    let yb = ye.y;
    let x_shared = (xb >> 8u) == (xa >> 8u);
    let g00 = nodes(c, xa >> 8u, ya >> 8u);
    var g10 = g00;
    if (!x_shared) {
        g10 = nodes(c, xb >> 8u, ya >> 8u);
    }
    var g01 = g00;
    var g11 = g10;
    if ((yb >> 8u) != (ya >> 8u)) {
        g01 = nodes(c, xa >> 8u, yb >> 8u);
        g11 = g01;
        if (!x_shared) {
            g11 = nodes(c, xb >> 8u, yb >> 8u);
        }
    }
    let mi = c_motif + px + 4u * py;
    let m = vec4<u32>(tables[mi], tables[mi + 2u], tables[mi + 8u], tables[mi + 10u]);
    let f00 = fold_one(0u, 0u, g00, xa & 0xffu, ya & 0xffu, m, pclip);
    let f10 = fold_one(1u, 0u, g10, xb & 0xffu, ya & 0xffu, m, pclip);
    let f01 = fold_one(0u, 1u, g01, xa & 0xffu, yb & 0xffu, m, pclip);
    let f11 = fold_one(1u, 1u, g11, xb & 0xffu, yb & 0xffu, m, pclip);
    let vq = vec4<i32>(f00.x, f10.x, f01.x, f11.x);
    c_ysum += vq;
    c_clip += vec4<i32>(f00.y, f10.y, f01.y, f11.y);
    // C1 = Σ (R − B), C2 = Σ (Y − 2·(R + B)) over the outputs.
    let sum = vq.x + vq.y + vq.z + vq.w;
    let is_red = c == red;
    let is_blue = c == blue;
    c_c1 += select(0, sum, is_red) - select(0, sum, is_blue);
    c_c2 += select(sum, -sum, is_red || is_blue);
}

// The samples cell (cx, cy) owns (c_own): from its window's first up to the
// next cell's, inside the statistics window.
fn own_samples(cx: u32, cy: u32, cells_x: u32, cells_y: u32, ex: u32, ey: u32, sx: u32, sy: u32, x0: u32, y0: u32) {
    let next_x = select(x0 + 6u, tables[ex + 4u * sx] & 0xffffu, cx + 1u < cells_x);
    let next_y = select(y0 + 6u, tables[ey + 4u * sy] & 0xffffu, cy + 1u < cells_y);
    let window = vec4<u32>(params[P_WINDOW], params[P_WINDOW + 1u], params[P_WINDOW + 2u], params[P_WINDOW + 3u]);
    let first = max(vec2<u32>(x0, y0), window.xy);
    let end = max(min(vec2<u32>(next_x, next_y), window.xy + window.zw), first);
    c_own = first | (end << vec2<u32>(16u));
}

// The cell's statistics place from c_own: its owned quads, sampled quad
// rows, zone (its first owned quad's), the quads past that zone's edge and
// first owned quad row; the lean pass also places the zones past the edge
// in its workgroup slots.
fn stats_cell(x0: u32, y0: u32) {
    let first = c_own & vec2<u32>(0xffffu);
    let end = c_own >> vec2<u32>(16u);
    let cell = params[P_CELL_PHASE];
    let cpy = select((cell >> 8u) & 0xffu, 0u, cell == NONE);
    let window = vec2<u32>(params[P_WINDOW], params[P_WINDOW + 1u]);
    let size = vec2<u32>(params[P_WINDOW + 2u], params[P_WINDOW + 3u]);
    let q = (first - window) >> vec2<u32>(1u);
    let quads = size >> vec2<u32>(1u);
    let zones = vec2<u32>(params[P_ZONES_X], params[P_ZONES_Y]);
    let zone = q * zones / quads;
    s_zone = zone.y * zones.x + zone.x;
    // The quads past the zone's edge per axis (the next zone's: the host
    // checks a cell spans at most two), from the next zone's first quad
    // ceil((z + 1)·quads / zones).
    let next = ((zone + vec2<u32>(1u)) * quads + zones - vec2<u32>(1u)) / zones;
    var own = vec2<u32>(0u);
    s_sampled = 0u;
    s_past = 0u;
    for (var a = 0u; a < 3u; a++) {
        let at = vec2<u32>(x0, y0) + vec2<u32>(2u * a);
        let owned = at >= first & at < end;
        own |= select(vec2<u32>(0u), vec2<u32>(1u << a), owned);
        s_sampled |= select(0u, 1u << a, ((at.y + 8u - cpy) & 4u) == 0u);
        let past = ((at - window) >> vec2<u32>(1u)) >= next;
        s_past |= select(0u, 1u << a, past.x) | select(0u, 8u << a, past.y);
    }
    s_own = 0u;
    for (var b = 0u; b < 3u; b++) {
        s_own |= select(0u, own.x << (3u * b), ((own.y >> b) & 1u) != 0u);
    }
    s_row = q.y;
    s_shift = (first.y - y0) >> 1u;
    if (!SPEC_FIX_UP && s_past != 0u) {
        // The four zones' slots (word offsets), the next column's at bit
        // 8, the next row's at 16, both at 24; keys for those a quad takes.
        let past = vec2<u32>(s_past & 7u, s_past >> 3u);
        let near = (own & ~past) != vec2<u32>(0u);
        let far = (own & past) != vec2<u32>(0u);
        s_slots = 0u;
        for (var j = 1u; j < 4u; j++) {
            let d = vec2<u32>(j & 1u, j >> 1u);
            let slot = 8u * (((zone.x + d.x) & 7u) + 8u * ((zone.y + d.y) & 1u));
            s_slots |= slot << (8u * j);
            let taken = select(near, far, d == vec2<u32>(1u));
            if (all(taken)) {
                atomicStore(&wg_zone[slot + 7u], s_zone + d.x + d.y * zones.x + 1u);
            }
        }
    }
}

// Whether the cell's quad (a, b) is past its zone's edge.
fn is_past(a: u32, b: u32) -> bool {
    return (s_past & ((1u << a) | (8u << b))) != 0u;
}

// Word w (the four position sums, valid, clipped) of quad (a, b)'s zone,
// the quad past the cell's zone's edge: the fix-up's into the slot, the
// lean pass's into its workgroup slot; max: the zone's max.
fn past_add(a: u32, b: u32, w: u32, value: u32) {
    if (SPEC_FIX_UP) {
        let zone = s_zone + ((s_past >> a) & 1u) + select(0u, params[P_ZONES_X], ((s_past >> (3u + b)) & 1u) != 0u);
        let at = S_ZONES + S_ZONE_WORDS * zone;
        if (w < 4u) {
            stat_add(at + ((tables[T_CHANNELS] >> (2u * w)) & 3u), value);
        } else {
            stat_add(at + w, value);
        }
    } else {
        let j = ((s_past >> a) & 1u) | ((s_past >> (2u + b)) & 2u);
        atomicAdd(&wg_zone[((s_slots >> (8u * j)) & 0xffu) + w], value);
    }
}

fn past_max(a: u32, b: u32, value: u32) {
    if (SPEC_FIX_UP) {
        let zone = s_zone + ((s_past >> a) & 1u) + select(0u, params[P_ZONES_X], ((s_past >> (3u + b)) & 1u) != 0u);
        if (value != 0u) {
            atomicMax(&stats[S_ZONES + S_ZONE_WORDS * zone + 6u], value);
        }
    } else {
        let j = ((s_past >> a) & 1u) | ((s_past >> (2u + b)) & 2u);
        atomicMax(&wg_zone[((s_slots >> (8u * j)) & 0xffu) + 6u], value);
    }
}

// The green sum of the cell's owned quad row b into s_rows, by its place
// from the first owned row.
fn add_row(b: u32, sum: i32) {
    let r = b - s_shift;
    s_rows += vec3<i32>(select(0, sum, r == 0u), select(0, sum, r == 1u), select(0, sum, r == 2u));
}

// The lean pass's quad (a, b) (constants at each call), its levels in c_q:
// row parity 0 in slot 3, row parity 1 in slot b where the fold left it
// (column a's at 2·a + px), so p's components are the CFA positions
// c = px + 2·py: its samples'
// counters and green row sum, then, on a sampled row, its zone's sums, its
// histogram bin (the larger of the non-green max and the halved green sum)
// and its valid and clipped quad. pclip and the floor are per position;
// gpx is the green's column parity per row parity (Bayer: one per row).
fn lean_quad(a: u32, b: u32, pclip: vec4<i32>, floor: i32, gpx: vec2<u32>, bins: u32, shift: u32) {
    if (((s_own >> (a + 3u * b)) & 1u) == 0u) {
        return;
    }
    let p = vec4<i32>(c_q[18u + 2u * a], c_q[19u + 2u * a], c_q[6u * b + 2u * a], c_q[6u * b + 2u * a + 1u]);
    let clipped = p >= pclip;
    s_clip += select(vec4<u32>(0u), vec4<u32>(1u), clipped);
    let under = select(vec4<u32>(0u), vec4<u32>(1u), p < vec4<i32>(floor));
    s_under += under.x + under.y + under.z + under.w;
    let green = vec2<bool>(gpx.x == 1u, gpx.y == 1u);
    add_row(b, select(p.x, p.y, green.x) + select(p.z, p.w, green.y));
    if (((s_sampled >> b) & 1u) == 0u) {
        return;
    }
    let v = vec4<u32>(max(p, vec4<i32>(0)));
    let top = max(max(v.x, v.y), max(v.z, v.w));
    let g = select(v.x, v.y, green.x) + select(v.z, v.w, green.y);
    let n = max(select(v.y, v.x, green.x), select(v.w, v.z, green.y));
    atomicAdd(&wg_hist[tables[bins + min(max(n, g >> 1u) >> shift, 1023u)]], 1u);
    let clip = select(0u, 1u, any(clipped));
    if (is_past(a, b)) {
        past_add(a, b, 0u, bitcast<u32>(p.x));
        past_add(a, b, 1u, bitcast<u32>(p.y));
        past_add(a, b, 2u, bitcast<u32>(p.z));
        past_add(a, b, 3u, bitcast<u32>(p.w));
        past_max(a, b, top);
        past_add(a, b, 4u, 1u);
        past_add(a, b, 5u, clip);
    } else {
        s_zsum += p;
        s_zmax = max(s_zmax, top);
        s_zvalid += 1u;
        s_zclip += clip;
    }
}

// The lean pass's statistics, after its record (see the top): per owned
// quad row b, its row parity 1 window row is still in c_q's slot b (the
// fold's last row parity, the levels load_row gives it here); its row
// parity 0 row is loaded again into slot 3; then its owned quads.
fn lean_stats(x0: u32, y0: u32, stride: u32, mask: u32, shift: u32, channels: u32) {
    s_quads = countOneBits(s_own);
    let black = vec4<i32>(i32(params[P_BLACK]), i32(params[P_BLACK + 1u]), i32(params[P_BLACK + 2u]), i32(params[P_BLACK + 3u]));
    let pclip = (vec4<i32>(i32(params[P_CLIP_THRESHOLD])) - black) << vec4<u32>(shift);
    let floor = -i32(params[P_PEDESTAL]);
    // The green is at px = 1 on a row whose position 2·py is not green.
    let first = vec2<u32>(channels & 3u, (channels >> 4u) & 3u);
    let gpx = select(vec2<u32>(1u), vec2<u32>(0u), first == vec2<u32>(1u) | first == vec2<u32>(2u));
    let bins = tables[T_BINS];
    let hshift = params[P_HISTOGRAM_SHIFT];
    lean_row(0u, x0, y0, stride, mask, shift, black.xy, pclip, floor, gpx, bins, hshift);
    lean_row(1u, x0, y0, stride, mask, shift, black.xy, pclip, floor, gpx, bins, hshift);
    lean_row(2u, x0, y0, stride, mask, shift, black.xy, pclip, floor, gpx, bins, hshift);
}

// Owned quad row b of lean_stats (a constant at each call, so c_q's
// indices are).
fn lean_row(b: u32, x0: u32, y0: u32, stride: u32, mask: u32, shift: u32, black: vec2<i32>, pclip: vec4<i32>, floor: i32, gpx: vec2<u32>, bins: u32, hshift: u32) {
    if (((s_own >> (3u * b)) & 7u) == 0u) {
        return;
    }
    load_row(b, 3u, 0u, x0, y0, stride, mask, shift, black, pclip.xy);
    lean_quad(0u, b, pclip, floor, gpx, bins, hshift);
    lean_quad(1u, b, pclip, floor, gpx, bins, hshift);
    lean_quad(2u, b, pclip, floor, gpx, bins, hshift);
}

// The fix-up's quad (a, b) (constants at each call) on lane c's parity,
// its corrected level at c_r[a + 3·b], grid sample 6 + a + 5·b: the quad's
// histogram level and any clipped sample over the cell's four lanes (every
// lane runs the shuffles), then the lane's sums (its position's zone sum and
// clip count in s_zsum.x, s_clip.x: reduce_stats places them); the quad's
// histogram, valid and clipped on lane 0.
fn fix_quad(a: u32, b: u32, c: u32, green: bool, pclip: i32, floor: i32, bins: u32, shift: u32) {
    let p = c_r[a + 3u * b];
    let s = 6u + a + 5u * b;
    let clipped = select(p >= pclip, ((c_fclip >> s) & 1u) != 0u, ((c_fixed >> s) & 1u) != 0u);
    let v = u32(max(p, 0));
    var quad = vec2<u32>(select(v, (v + subgroupShuffleXor(v, 3u)) >> 1u, green), select(0u, 1u, clipped));
    var other = subgroupShuffleXor(quad, 1u);
    quad = vec2<u32>(max(quad.x, other.x), quad.y | other.y);
    other = subgroupShuffleXor(quad, 2u);
    quad = vec2<u32>(max(quad.x, other.x), quad.y | other.y);
    if (((s_own >> (a + 3u * b)) & 1u) == 0u) {
        return;
    }
    s_clip.x += select(0u, 1u, clipped);
    s_under += select(0u, 1u, p < floor);
    add_row(b, select(0, p, green));
    if (((s_sampled >> b) & 1u) == 0u) {
        return;
    }
    let past = is_past(a, b);
    if (past) {
        past_add(a, b, c, bitcast<u32>(p));
        past_max(a, b, v);
    } else {
        s_zsum.x += p;
        s_zmax = max(s_zmax, v);
    }
    if (c == 0u) {
        atomicAdd(&wg_hist[tables[bins + min(quad.x >> shift, 1023u)]], 1u);
        if (past) {
            past_add(a, b, 4u, 1u);
            past_add(a, b, 5u, quad.y);
        } else {
            s_zvalid += 1u;
            s_zclip += quad.y;
        }
    }
}

// The fix-up's statistics of lane c's parity (see fix_quad), and the
// mapped and detected samples the cell owns.
fn fix_stats(c: u32, pclip: i32, floor: i32, channels: u32) {
    let ch = (channels >> (2u * c)) & 3u;
    let green = ch == 1u || ch == 2u;
    let grid = ((s_own & 7u) << 6u) | (((s_own >> 3u) & 7u) << 11u) | (((s_own >> 6u) & 7u) << 16u);
    s_found = vec3<u32>(countOneBits(c_fm & grid), countOneBits(c_hot & grid), countOneBits(c_cold & grid));
    s_quads = select(0u, countOneBits(s_own), c == 0u);
    let bins = tables[T_BINS];
    let shift = params[P_HISTOGRAM_SHIFT];
    fix_quad(0u, 0u, c, green, pclip, floor, bins, shift);
    fix_quad(1u, 0u, c, green, pclip, floor, bins, shift);
    fix_quad(2u, 0u, c, green, pclip, floor, bins, shift);
    fix_quad(0u, 1u, c, green, pclip, floor, bins, shift);
    fix_quad(1u, 1u, c, green, pclip, floor, bins, shift);
    fix_quad(2u, 1u, c, green, pclip, floor, bins, shift);
    fix_quad(0u, 2u, c, green, pclip, floor, bins, shift);
    fix_quad(1u, 2u, c, green, pclip, floor, bins, shift);
    fix_quad(2u, 2u, c, green, pclip, floor, bins, shift);
}

fn stat_add(at: u32, value: u32) {
    if (value != 0u) {
        atomicAdd(&stats[at], value);
    }
}

fn wg_add(at: u32, value: u32) {
    if (value != 0u) {
        atomicAdd(&wg_counts[at], value);
    }
}

// A zone's sums: the fix-up's into the slot, the lean pass's into its
// workgroup slot (its key, zone + 1, with them).
fn zone_out(zone: u32, sums: vec4<i32>, counts: vec2<u32>, zmax: u32) {
    if (SPEC_FIX_UP) {
        let b = S_ZONES + S_ZONE_WORDS * zone;
        let channels = tables[T_CHANNELS];
        for (var w = 0u; w < 4u; w++) {
            stat_add(b + ((channels >> (2u * w)) & 3u), bitcast<u32>(sums[w]));
        }
        stat_add(b + 4u, counts.x);
        stat_add(b + 5u, counts.y);
        if (zmax != 0u) {
            atomicMax(&stats[b + 6u], zmax);
        }
    } else {
        let zones_x = params[P_ZONES_X];
        let b = 8u * (((zone % zones_x) & 7u) + 8u * ((zone / zones_x) & 1u));
        atomicStore(&wg_zone[b + 7u], zone + 1u);
        for (var w = 0u; w < 4u; w++) {
            atomicAdd(&wg_zone[b + w], bitcast<u32>(sums[w]));
        }
        atomicAdd(&wg_zone[b + 4u], counts.x);
        atomicAdd(&wg_zone[b + 5u], counts.y);
        atomicMax(&wg_zone[b + 6u], zmax);
    }
}

// The row profile's first word in the slot.
fn rows_at() -> u32 {
    return S_ZONES + S_ZONE_WORDS * params[P_ZONES_X] * params[P_ZONES_Y] + S_HISTOGRAM_WORDS;
}

// A quad row's green sum: the fix-up's into the slot, the lean pass's into
// its workgroup slot.
fn row_out(row: u32, sum: i32) {
    if (sum == 0) {
        return;
    }
    if (SPEC_FIX_UP) {
        atomicAdd(&stats[rows_at() + row], bitcast<u32>(sum));
    } else {
        let slot = row & 15u;
        atomicStore(&wg_rows[16u + slot], row + 1u);
        atomicAdd(&wg_rows[slot], bitcast<u32>(sum));
    }
}

// The subgroup's sums: the counters into the workgroup's, the zones and the
// rows one distinct key at a time (a subgroup's lanes span a few). A
// fix-up lane's position sums go to its position c = lid & 3 first.
fn reduce_stats(sg_lane: u32, lid: u32) {
    if (SPEC_FIX_UP) {
        let at = vec4<u32>(lid & 3u) == vec4<u32>(0u, 1u, 2u, 3u);
        s_clip = select(vec4<u32>(0u), vec4<u32>(s_clip.x), at);
        s_zsum = select(vec4<i32>(0), vec4<i32>(s_zsum.x), at);
    }
    let clip = subgroupAdd(s_clip);
    let quads = subgroupAdd(vec2<u32>(s_quads, s_under));
    let found = subgroupAdd(s_found);
    if (sg_lane == 0u) {
        wg_add(0u, quads.x);
        wg_add(1u, clip.x);
        wg_add(2u, clip.y);
        wg_add(3u, clip.z);
        wg_add(4u, clip.w);
        wg_add(5u, quads.y);
        wg_add(6u, found.x);
        wg_add(7u, found.y);
        wg_add(8u, found.z);
    }
    var rows = 0u;
    for (var b = 0u; b < 3u; b++) {
        rows |= select(0u, 7u << (3u * b), ((s_sampled >> b) & 1u) != 0u);
    }
    var key = select(NONE, s_zone, (s_own & rows) != 0u);
    for (var it = 0u; it < 256u; it++) {
        let k = subgroupMin(key);
        if (k == NONE) {
            break;
        }
        let mine = key == k;
        let sums = subgroupAdd(select(vec4<i32>(0), s_zsum, mine));
        let counts = subgroupAdd(select(vec2<u32>(0u), vec2<u32>(s_zvalid, s_zclip), mine));
        let zmax = subgroupMax(select(0u, s_zmax, mine));
        let leader = subgroupMin(select(NONE, sg_lane, mine));
        if (sg_lane == leader) {
            zone_out(k, sums, counts, zmax);
        }
        key = select(key, NONE, mine);
    }
    // The owned quad rows' sums, from the first.
    key = select(NONE, s_row, s_own != 0u);
    for (var it = 0u; it < 256u; it++) {
        let k = subgroupMin(key);
        if (k == NONE) {
            break;
        }
        let mine = key == k;
        let sums = subgroupAdd(select(vec3<i32>(0), s_rows, mine));
        let leader = subgroupMin(select(NONE, sg_lane, mine));
        if (sg_lane == leader) {
            row_out(k, sums.x);
            row_out(k + 1u, sums.y);
            row_out(k + 2u, sums.z);
        }
        key = select(key, NONE, mine);
    }
}

// The workgroup's accumulators out: the histogram and the counters into
// its band copy (the lean pass's by workgroup row, the fix-up's the
// first), the lean pass's zones and rows into the slot.
fn flush_stats(lid: u32, group: vec3<u32>) {
    let channels = tables[T_CHANNELS];
    if (SPEC_FIX_UP) {
        plane_copy = 0u;
    } else {
        plane_copy = (push.first_row + group.y) / push.rows;
    }
    copy_add(lid, atomicLoad(&wg_hist[lid]));
    if (lid < 9u) {
        let value = atomicLoad(&wg_counts[lid]);
        var at = C_QUADS;
        switch lid {
            case 0u: {
                copy_add(COPY_COUNTERS + C_VALID_QUADS, value);
            }
            case 1u, 2u, 3u, 4u: {
                at = C_CLIPPED_R + ((channels >> (2u * (lid - 1u))) & 3u);
            }
            case 5u: {
                at = C_UNDERFLOWS;
            }
            case 6u: {
                at = C_STATIC;
            }
            case 7u: {
                at = C_HOT;
            }
            default: {
                at = C_COLD;
            }
        }
        copy_add(COPY_COUNTERS + at, value);
    }
    if (!SPEC_FIX_UP) {
        if (lid < 16u) {
            let key = atomicLoad(&wg_rows[16u + lid]);
            if (key != 0u) {
                stat_add(rows_at() + key - 1u, atomicLoad(&wg_rows[lid]));
            }
        }
        if (lid >= 128u) {
            let k = lid - 128u;
            let w = k & 7u;
            let key = atomicLoad(&wg_zone[(k & ~7u) + 7u]);
            if (key != 0u && w < 7u) {
                let b = S_ZONES + S_ZONE_WORDS * (key - 1u);
                let value = atomicLoad(&wg_zone[k]);
                if (w < 4u) {
                    stat_add(b + ((channels >> (2u * w)) & 3u), value);
                } else if (w < 6u) {
                    stat_add(b + w, value);
                } else if (value != 0u) {
                    atomicMax(&stats[b + 6u], value);
                }
            }
        }
    }
}

@compute @workgroup_size(WG, 1, 1)
fn {{NAME}}(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {
    if (SPEC_FIX_UP && push.rows == SENSE_LANE_CHECK) {
        lane_check(lid);
        return;
    }
    // Statistics: every invocation reaches the barriers (run_cell returns
    // early, the entry does not).
    let with_stats = SENSE_CUT == CUT_FULL && frame_has_stats();
    if (with_stats) {
        atomicStore(&wg_hist[lid], 0u);
        if (lid < 10u) {
            atomicStore(&wg_counts[lid], 0u);
        }
        if (lid < 128u) {
            atomicStore(&wg_zone[lid], 0u);
        }
        if (lid < 32u) {
            atomicStore(&wg_rows[lid], 0u);
        }
        workgroupBarrier();
    }
    run_cell(lid, group, with_stats);
    if (with_stats) {
        reduce_stats(sg_lane, lid);
        workgroupBarrier();
        flush_stats(lid, group);
    }
}

// The fix-up's start-up self-check (crate::isp_pass): its sums take a
// cell's four lanes, 4k..4k+3 of the workgroup, as one quad of a subgroup
// (subgroupShuffleXor by 1 and 2). Each lane that finds its partners there
// counts one in the defect list's count; the host expects every lane.
fn lane_check(lid: u32) {
    let across = subgroupShuffleXor(lid, 1u);
    let down = subgroupShuffleXor(lid, 2u);
    if (across == (lid ^ 1u) && down == (lid ^ 2u)) {
        atomicAdd(&defects[0], 1u);
    }
}

// One cell's (the fix-up: one parity's) fold and record, and its
// statistics' sums when with_stats.
fn run_cell(lid: u32, group: vec3<u32>, with_stats: bool) {
    let cells_x = params[P_OUTPUT_WIDTH] >> 1u;
    let cells_y = params[P_OUTPUT_HEIGHT] >> 1u;
    var cx: u32;
    var cy: u32;
    if (SPEC_FIX_UP) {
        // The band's cells, then the listed ones off the band; four lanes a
        // cell, one parity each.
        let i = (group.x * WG + lid) >> 2u;
        let band = push.rows * cells_x;
        if (i < band) {
            cx = i % cells_x;
            cy = push.first_row + i / cells_x;
        } else {
            let list = tables[F_FIX_CELLS];
            let j = i - band;
            if (j >= static_map[list]) {
                return;
            }
            let cell = static_map[list + 1u + j];
            cx = cell % cells_x;
            cy = cell / cells_x;
            if (cy - push.first_row < push.rows) {
                return;
            }
        }
    } else {
        cx = group.x * SENSE_COLUMNS + lid % SENSE_COLUMNS;
        cy = (push.first_row + group.y) * SENSE_ROWS + lid / SENSE_COLUMNS;
        if (cx >= cells_x || cy >= cells_y) {
            return;
        }
    }
    let at = cy * cells_x + cx;
    // Entry 2·o + q of the cell's output o = 2·c + d is entry 4·c + e,
    // e = 2·d + q.
    let sx = tables[F_FOLD_STRIDE_X];
    let sy = tables[F_FOLD_STRIDE_Y];
    let ex = tables[F_FOLD_X] + 4u * cx * sx;
    let ey = tables[F_FOLD_Y] + 4u * cy * sy;
    let x0 = tables[ex] & 0xffffu;
    let y0 = tables[ey] & 0xffffu;
    c_bx = (x0 >> 1u) & 1u;
    c_by = (y0 >> 1u) & 1u;
    let stride = params[P_STRIDE];
    let mask = (1u << params[P_BIT_DEPTH]) - 1u;
    let shift = params[P_SAMPLE_SHIFT];
    c_shading = tables[F_SHADING];
    c_nx = params[P_GAIN_GRID_NX];
    c_plane = c_nx * params[P_GAIN_GRID_NY];
    c_motif = tables[F_MOTIF];
    var keep = 0u;
    if (SPEC_FIX_UP) {
        c_map_words = (params[P_WIDTH] + 31u) >> 5u;
        // The samples this invocation lists (and counts).
        own_samples(cx, cy, cells_x, cells_y, ex, ey, sx, sy, x0, y0);
        let c = lid & 3u;
        let px = c & 1u;
        let py = c >> 1u;
        let black = i32(params[P_BLACK + c]);
        let pclip = (i32(params[P_CLIP_THRESHOLD]) - black) << shift;
        correct_parity(px, py, x0, y0, stride, mask, shift, black, pclip);
        // The entries again from cx, cy: ex, ey, sx, sy are not carried
        // across the correction (registers).
        let fx = tables[F_FOLD_X] + 4u * cx * tables[F_FOLD_STRIDE_X];
        let fy = tables[F_FOLD_Y] + 4u * cy * tables[F_FOLD_STRIDE_Y];
        let xe = vec2<u32>(entry(fx, tables[F_FOLD_STRIDE_X], px), entry(fx, tables[F_FOLD_STRIDE_X], 2u + px));
        let ye = vec2<u32>(entry(fy, tables[F_FOLD_STRIDE_Y], py), entry(fy, tables[F_FOLD_STRIDE_Y], 2u + py));
        fold_parity(px, py, xe, ye, pclip);
        // The cell's sums over its four lanes (lanes 4k..4k+3 of the
        // workgroup are a quad of one subgroup); its first lane writes.
        var chroma = vec2<i32>(c_c1, c_c2);
        for (var d = 1u; d < 4u; d <<= 1u) {
            c_ysum += subgroupShuffleXor(c_ysum, d);
            c_clip += subgroupShuffleXor(c_clip, d);
            chroma += subgroupShuffleXor(chroma, d);
        }
        c_c1 = chroma.x;
        c_c2 = chroma.y;
        if (c == 0u) {
            write_record(at, keep);
        }
        // The statistics after the record (see the top), every lane of the
        // cell (fix_quad's shuffles), from the levels its fold read.
        if (with_stats) {
            stats_cell(x0, y0);
            fix_stats(c, pclip, -i32(params[P_PEDESTAL]), tables[T_CHANNELS]);
        }
    } else {
        for (var e = 0u; e < 4u; e++) {
            c_xe[e] = entry(ex, sx, e);
            c_ye[e] = entry(ey, sy, e);
        }
        for (var py = 0u; py < 2u; py++) {
            let black = vec2<i32>(i32(params[P_BLACK + 2u * py]), i32(params[P_BLACK + 2u * py + 1u]));
            // m ≥ clip exactly when (m − black)·2^shift ≥ (clip − black)·2^shift.
            let pclip = (vec2<i32>(i32(params[P_CLIP_THRESHOLD])) - black) << vec2<u32>(shift);
            keep ^= load_row(0u, 0u, py, x0, y0, stride, mask, shift, black, pclip);
            keep ^= load_row(1u, 1u, py, x0, y0, stride, mask, shift, black, pclip);
            keep ^= load_row(2u, 2u, py, x0, y0, stride, mask, shift, black, pclip);
            if (SENSE_CUT == CUT_LOADS || SENSE_CUT == CUT_LEVELS) {
                continue;
            }
            let ye = select(vec2<u32>(c_ye[0], c_ye[2]), vec2<u32>(c_ye[1], c_ye[3]), py == 1u);
            take_parity(0u);
            fold_parity(0u, py, vec2<u32>(c_xe[0], c_xe[2]), ye, pclip.x);
            take_parity(1u);
            fold_parity(1u, py, vec2<u32>(c_xe[1], c_xe[3]), ye, pclip.y);
        }
        write_record(at, keep);
        // The statistics after the record (see the top): the cells but the
        // fix-up's (the band's cell rows, the listed cells: a bit each
        // after the list).
        if (with_stats) {
            let band = y0 + 6u > params[P_DPC_ROWS] && y0 < params[P_DPC_ROWS + 1u];
            let list = tables[F_FIX_CELLS];
            let listed = (static_map[list + 1u + cells_x * cells_y + (at >> 5u)] >> (at & 31u)) & 1u;
            if (!band && listed == 0u) {
                own_samples(cx, cy, cells_x, cells_y, ex, ey, sx, sy, x0, y0);
                stats_cell(x0, y0);
                lean_stats(x0, y0, stride, mask, shift, tables[T_CHANNELS]);
            }
        }
    }
}

// The cell's record from its sums (CUT_LOADS and CUT_LEVELS: keep).
fn write_record(at: u32, keep: u32) {
    if (SENSE_CUT == CUT_LOADS || SENSE_CUT == CUT_LEVELS) {
        s5buf[at].x = keep;
        return;
    }
    if (SENSE_CUT == CUT_GAINS) {
        s5buf[at].x = u32(c_ysum.x + c_ysum.y + c_ysum.z + c_ysum.w);
        return;
    }
    var y = vec4<u32>(0u);
    var k = vec4<u32>(0u);
    for (var o = 0u; o < 4u; o++) {
        y[o] = fold_code(c_ysum[o], S5_FOLD_Y_SHIFT, S5_Y_ZERO);
        // The output's clipped fraction is 256·N (Q12).
        k[o] = fold_code(i32(S5_CLIP_SCALE) * 256 * c_clip[o], S5_FOLD_K_SHIFT, 0u);
    }
    s5buf[at] = vec4<u32>(
        y.x | (y.y << 16u),
        y.z | (y.w << 16u),
        fold_code(c_c1, S5_FOLD_C1_SHIFT, S5_C_ZERO) | (fold_code(c_c2, S5_FOLD_C2_SHIFT, S5_C_ZERO) << 16u),
        k.x | (k.y << 8u) | (k.z << 16u) | (k.w << 24u),
    );
}
