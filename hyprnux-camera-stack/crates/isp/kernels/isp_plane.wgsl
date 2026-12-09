// The plane pass (crate::isp_pass, and alone crate::sensor_pass): S1-S4
// once per sample of the plan's sensor rectangle, one workgroup per sensor
// tile (the rectangle cut on the even grid, each tile its own taps: no halo
// but the defect distance), writing the sensor plane (two 16-bit halves a
// word, crate::abi::plane_half, which S5 reads back) and the statistics.
//
// S4 is two-level (sensor/s4.wgsl): each tile's histogram and counters go
// from workgroup memory to its band copy (push.rows_per_copy sensor tile
// rows per copy), and the statistics kernel (isp_stats.wgsl) adds the
// copies into the slot; zones, rows and phase sums keep their per-tile
// atomics (a zone or a row is shared by a few tiles only).
//
// This file is a template (crate build.rs): {{NAME}} is the entry point;
// the kernel's specialization (crate::spec::Plane: the packing, the
// defect correction, the statistics) and the sizes come from the build.
// S4 runs when the kernel has statistics and the frame has them.
//
// Push constants: the band's first sensor tile row and the sensor tile
// rows per band copy.

//#use sensor/layout.wgsl
//#use sensor/unpack.wgsl
//#use sensor/s2.wgsl
//#use sensor/tile.wgsl
//#use sensor/s3.wgsl
//#use sensor/s4.wgsl
//#use isp/buffers.wgsl
//#use isp/common.wgsl

// crate::abi::push: the plane's first word in binding 6 third.
struct Push {
    first_row: u32,
    rows_per_copy: u32,
    plane_base: u32,
}

var<push_constant> push: Push;

@group(0) @binding(6) var<storage, read_write> splane: array<u32>;

// Rounds of the plane's write: one invocation per pair of samples.
const PAIR_ROUNDS: u32 = TILE_SAMPLES / (2u * WG);

// The half of tile sample i: its value to 1/8 DN (ties to even) and the
// clip bit (crate::abi::plane_half::of).
fn s5_half(i: u32) -> u32 {
    let v = tv(i);
    let q = min((v >> 1u) + (v & (v >> 1u) & 1u), 0x7fffu);
    return (q << 1u) | select(0u, PH_CLIP, (tf(i) & F_CLIPPED) != 0u);
}

// The tile's part of the sensor plane, one word (two samples, x even) per
// invocation: the plane ranges of the cut partition the rectangle, whose x
// and width are even (crate::sensor_pass), so every word is written once.
fn write_plane(lid: u32, t: Tile) {
    let rect_x = params[P_SENSOR_RECT];
    let rect_y = params[P_SENSOR_RECT + 1u];
    let rect_w = params[P_SENSOR_RECT + 2u];
    let pairs_x = (t.px1 - t.px0) / 2u;
    let pairs = pairs_x * (t.py1 - t.py0);
    var s = tile_walk(lid, WG, pairs_x);
    for (var r = 0u; r < PAIR_ROUNDS; r++) {
        let k = lid + r * WG;
        let here = s;
        s = tile_walk_on(s, pairs_x);
        if (k < pairs) {
            let x = t.px0 + 2u * here.col;
            let y = t.py0 + here.row;
            let i = tile_index(t, x, y);
            let at = push.plane_base + (((y - rect_y) * rect_w + (x - rect_x)) >> 1u);
            splane[at] = s5_half(i) | (s5_half(i + 1u) << 16u);
        }
    }
}

@compute @workgroup_size(WG, 1, 1)
fn {{NAME}}(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
) {
    let row = push.first_row + group.y;
    plane_copy = row / push.rows_per_copy;
    let t = tile_of(group.x, row);
    load_tile(lid, t);
    workgroupBarrier();
    s3_tile(lid, t);
    write_plane(lid, t);
    if (SPEC_STATS != STATS_OFF && frame_has_stats()) {
        s4_tile(lid, sg_lane, t);
    }
}
