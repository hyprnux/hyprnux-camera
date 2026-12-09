// The floor entry, and the ladder's in-register stages (defect
// correction, temporal blend: core/floor_core.wgsl): one invocation a
// block, no workgroup memory.

//#use core/floor_core.wgsl

@compute @workgroup_size(WG_X, WG_Y, 1)
fn {{NAME}}(@builtin(global_invocation_id) id: vec3<u32>) {
    let bx = id.x;
    let by = id.y;
    if (bx >= pc.blocks_x || by >= pc.blocks_y) {
        return;
    }
    store(bx, by, nv12_words(codes(block_sums(bx, by))));
}
