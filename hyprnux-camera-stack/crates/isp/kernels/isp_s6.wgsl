// S6, the temporal filter, as its own pass: one S6_TILE-pixel square tile
// per workgroup, one 2x2 cell per invocation (output/s6.wgsl), from the S5
// planes and the front state copy into the back copy, in the state's
// format (output/state.wgsl), which the tail then reads.
//
// This file is a template (crate build.rs): {{NAME}} is the entry point;
// the kernel's motion test (crate::spec::Kernel::S6) comes from the build,
// and fmem is only as large as that test needs.
//
// Push constants: the band's first S6 tile row and the front state copy.

//#use sensor/layout.wgsl
//#use output/layout.wgsl
//#use isp/buffers.wgsl
//#use output/tile.wgsl
//#use output/state.wgsl
//#use output/s6.wgsl

struct Push {
    first_row: u32,
    front_copy: u32,
}

var<push_constant> push: Push;

@compute @workgroup_size(WG, 1, 1)
fn {{NAME}}(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    s6_tile(lid, s6_tile_of(group.x, push.first_row + group.y), push.front_copy);
}
