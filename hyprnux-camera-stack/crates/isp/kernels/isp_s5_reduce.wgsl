// The S5 pass by reduction of the sensor quads (step at least 1.5): S5
// once per output from the sensor plane in global memory, one workgroup
// per chunk of the chunk lists (each chunk inside one output tile; the
// tail reads its neighbours' S5 from global memory), then the chunk's
// outputs into s5buf (isp/s5_store.wgsl).
//
// This file is a template (crate build.rs): {{NAME}} is the entry point;
// the kernel's colour (crate::spec::S5) and the sizes come from the build.
//
// Push constants: the band's first chunk row.

//#use sensor/layout.wgsl
//#use output/layout.wgsl
//#use isp/buffers.wgsl
//#use isp/plane.wgsl
//#use output/tile.wgsl
//#use output/s5.wgsl
//#use output/s5_reduce.wgsl
//#use isp/s5_store.wgsl

@compute @workgroup_size(WG, 1, 1)
fn {{NAME}}(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let ch = chunk_of(group.x, push.first_row + group.y);
    let f = ftile_of(ch.a / OWN_W, ch.c / OWN_H);
    s5_chunk(lid, f, ch, sensor_plane());
    workgroupBarrier();
    store_chunk(lid, f, ch);
}
