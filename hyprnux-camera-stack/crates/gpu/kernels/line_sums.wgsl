// Per-line checksums of a RAW10 frame, read in place from a storage buffer.
//
// One workgroup per line: workgroup_id.x is the line index y. For every line
// the kernel writes four words at 4 * y in `sums`:
//   S, the sum of the 10-bit samples (v & 0x3ff);
//   W, the sum of (v & 0x3ff) * (x + 1), wrapping modulo 2^32;
//   C, the count of samples with any bit at or above bit 10 set (always 0 when
//      packed: a packed sample has exactly 10 bits);
//   y itself, so a stale or misplaced row is caught by the host.
// Only the first `width` samples of a line count: the bytes after them, up to
// the stride, are padding and never enter a sum.
//
// Packings (`params.packing`):
//   0, unpacked: 16-bit little-endian containers, two per word;
//   1, CSI-2 packed RAW10: 4 pixels in 5 bytes, bytes 0..3 holding bits 9..2 of
//      P0..P3 and byte 4 holding bits 1..0 of P0 in its bits 1..0, of P1 in
//      3..2, of P2 in 5..4 and of P3 in 7..6.
// The stride is in bytes and a multiple of 4; the host validates the layout
// and dispatches exactly `height` workgroups. Bytes are taken out of words by
// shifts only: WGSL storage has no 8- or 16-bit type.

struct Params {
    width: u32,
    height: u32,
    stride_bytes: u32,
    packing: u32,
}

const PACKING_UNPACKED: u32 = 0u;
const SAMPLE_MASK: u32 = 0x3ffu;
const LANES: u32 = 256u;

var<push_constant> params: Params;

@group(0) @binding(0) var<storage, read> frame: array<u32>;
@group(0) @binding(1) var<storage, read_write> sums: array<u32>;

var<workgroup> lane_s: array<u32, LANES>;
var<workgroup> lane_w: array<u32, LANES>;
var<workgroup> lane_c: array<u32, LANES>;

struct Sums {
    s: u32,
    w: u32,
    c: u32,
}

fn add_value(acc: Sums, x: u32, value: u32) -> Sums {
    let masked = value & SAMPLE_MASK;
    return Sums(
        acc.s + masked,
        acc.w + masked * (x + 1u),
        acc.c + select(0u, 1u, (value >> 10u) != 0u),
    );
}

fn byte_at(address: u32) -> u32 {
    return (frame[address >> 2u] >> ((address & 3u) * 8u)) & 0xffu;
}

// Pairs of 16-bit containers, one word each, taken lane by lane.
fn unpacked_lane(line_word: u32, lane: u32) -> Sums {
    var acc = Sums(0u, 0u, 0u);
    let pairs = (params.width + 1u) / 2u;
    for (var pair = lane; pair < pairs; pair += LANES) {
        let word = frame[line_word + pair];
        let x = pair * 2u;
        acc = add_value(acc, x, word & 0xffffu);
        if (x + 1u < params.width) {
            acc = add_value(acc, x + 1u, word >> 16u);
        }
    }
    return acc;
}

// Groups of 4 pixels in 5 bytes, taken lane by lane.
fn packed_lane(line_byte: u32, lane: u32) -> Sums {
    var acc = Sums(0u, 0u, 0u);
    let groups = (params.width + 3u) / 4u;
    for (var group_index = lane; group_index < groups; group_index += LANES) {
        let first_byte = line_byte + group_index * 5u;
        let low_bits = byte_at(first_byte + 4u);
        for (var i = 0u; i < 4u; i++) {
            let x = group_index * 4u + i;
            if (x < params.width) {
                let value = (byte_at(first_byte + i) << 2u) | ((low_bits >> (2u * i)) & 3u);
                acc = add_value(acc, x, value);
            }
        }
    }
    return acc;
}

@compute @workgroup_size(LANES)
fn line_sums(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let y = workgroup.x;
    let line_byte = y * params.stride_bytes;
    var acc: Sums;
    if (params.packing == PACKING_UNPACKED) {
        acc = unpacked_lane(line_byte >> 2u, lane);
    } else {
        acc = packed_lane(line_byte, lane);
    }
    lane_s[lane] = acc.s;
    lane_w[lane] = acc.w;
    lane_c[lane] = acc.c;
    workgroupBarrier();

    // Tree reduction in shared memory; addition modulo 2^32 is associative,
    // so the order does not change the result.
    for (var span = LANES / 2u; span > 0u; span = span / 2u) {
        if (lane < span) {
            lane_s[lane] = lane_s[lane] + lane_s[lane + span];
            lane_w[lane] = lane_w[lane] + lane_w[lane + span];
            lane_c[lane] = lane_c[lane] + lane_c[lane + span];
        }
        workgroupBarrier();
    }

    if (lane == 0u) {
        let row = y * 4u;
        sums[row] = lane_s[0];
        sums[row + 1u] = lane_w[0];
        sums[row + 2u] = lane_c[0];
        sums[row + 3u] = y;
    }
}
