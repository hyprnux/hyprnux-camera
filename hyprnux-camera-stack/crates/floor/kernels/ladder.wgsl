// The ladder's entry with the statistics (STAGE_STATS) in the floor's
// pass: one invocation a block, the workgroup's statistics summed in
// workgroup memory (core/stats.wgsl). Defect correction and the temporal
// blend come with the core when the variant has them.

//#use core/floor_core.wgsl
//#use core/stats.wgsl

@compute @workgroup_size(WG_X, WG_Y, 1)
fn {{NAME}}(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32
) {
    let origin = zone_of(wg.x * WG_X, wg.y * WG_Y);
    let first_by = wg.y * WG_Y;
    stats_zero(li);
    workgroupBarrier();
    if (id.x < pc.blocks_x && id.y < pc.blocks_y) {
        let s = block_sums(id.x, id.y);
        stats_block(origin, first_by, id.x, id.y);
        store(id.x, id.y, nv12_words(codes(s)));
    }
    workgroupBarrier();
    stats_flush(origin, first_by, li);
}
