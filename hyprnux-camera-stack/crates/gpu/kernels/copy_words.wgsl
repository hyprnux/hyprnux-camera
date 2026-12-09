// The P15 copy kernel: the bandwidth a plain copy reaches on this GPU, the
// yardstick the ISP's bytes per frame are printed against.
//
// One invocation copies one 16-byte vector from `src` to `dst`, both
// device-local buffers the pass owns (no frame passes through them). The host
// dispatches ceil(vectors / 256) workgroups along x; invocations past the
// last vector copy nothing.

struct Params {
    vectors: u32,
}

var<push_constant> params: Params;

@group(0) @binding(0) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<u32>>;

@compute @workgroup_size(256)
fn copy_words(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    if (index >= params.vectors) {
        return;
    }
    dst[index] = src[index];
}
