// The X8 reverse bench: the GPU writes every 64-byte line of a buffer the CPU
// then reads, so a CPU reader that sees a stale line is caught.
//
// One invocation per line: line y is the 16 words at 16 * y. Word 0 holds the
// frame index k, word 1 the line index y, and words 2..15 a mix of k, y and
// the word index (`stamp_word`, mirrored on the CPU by
// `hyprnux_camera_stack_gpu::stamp_word`). The host dispatches
// ceil(lines / 64) workgroups; invocations past the last line write nothing.

struct Params {
    frame: u32,
    lines: u32,
}

const WORDS_PER_LINE: u32 = 16u;

var<push_constant> params: Params;

@group(0) @binding(0) var<storage, read_write> slot: array<u32>;

fn stamp_word(frame: u32, line: u32, index: u32) -> u32 {
    return (frame * 0x9e3779b1u) ^ (line * 0x85ebca77u) ^ (index * 0xc2b2ae3du);
}

@compute @workgroup_size(64)
fn stamp_lines(@builtin(global_invocation_id) id: vec3<u32>) {
    let line = id.x;
    if (line >= params.lines) {
        return;
    }
    let base = line * WORDS_PER_LINE;
    slot[base] = params.frame;
    slot[base + 1u] = line;
    for (var index = 2u; index < WORDS_PER_LINE; index = index + 1u) {
        slot[base + index] = stamp_word(params.frame, line, index);
    }
}
