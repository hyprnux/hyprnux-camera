// The S4 synchronisation bench's load: a long dispatch whose result can be
// checked word for word, and whose length the host sets.
//
// Invocation i owns state word i. On the first dispatch of a chain it starts
// from `seed ^ (i * INDEX_MIX)`; on the next ones from what the previous
// dispatch wrote. It XORs in source word `i % source_words`, then steps the
// LCG x <- 1664525 x + 1013904223 (mod 2^32) `rounds` times, and stores x.
// `hyprnux_camera_stack_gpu::chain_reference` computes the same on the CPU.
// The host dispatches ceil(count / 64) workgroups; invocations past the last
// word do nothing.

struct Params {
    rounds: u32,
    first: u32,
    count: u32,
    source_words: u32,
    seed: u32,
}

const MULTIPLIER: u32 = 1664525u;
const INCREMENT: u32 = 1013904223u;
const INDEX_MIX: u32 = 0x9e3779b9u;

var<push_constant> params: Params;

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read_write> state: array<u32>;

@compute @workgroup_size(64)
fn lcg_chain(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if (i >= params.count) {
        return;
    }
    var x: u32;
    if (params.first != 0u) {
        x = params.seed ^ (i * INDEX_MIX);
    } else {
        x = state[i];
    }
    x = x ^ source[i % params.source_words];
    for (var n = 0u; n < params.rounds; n = n + 1u) {
        x = x * MULTIPLIER + INCREMENT;
    }
    state[i] = x;
}
