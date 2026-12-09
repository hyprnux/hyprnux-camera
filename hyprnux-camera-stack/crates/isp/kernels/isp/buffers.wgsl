// The global buffers the ISP pass's kernels share beyond the sensor
// domain's (crate::isp_pass): the band copies of the statistics and the S5
// planes. A band copy is COPY_WORDS: the histogram's bins, then the 16
// counters at COPY_COUNTERS; the statistics kernel sums at most COPY_CAP
// copies (the host checks the plan). All three come from crate::abi.

// The band copies (plane kernel: atomics of one band's tiles; statistics
// kernel: their sum into the slot) and the S5 planes (S5 kernel writes,
// tail reads): one record per 2x2 output cell at cy·(W/2) + cx, luma and
// chroma as u16 codes, the clipped fractions as u8 codes (crate::abi::s5).
@group(0) @binding(7) var<storage, read_write> copies: array<atomic<u32>>;
@group(0) @binding(10) var<storage, read_write> s5buf: array<vec4<u32>>;

// The band copy of the plane kernel's workgroup.
var<private> plane_copy: u32;

fn copy_add(at: u32, value: u32) {
    if (value != 0u) {
        atomicAdd(&copies[plane_copy * COPY_WORDS + at], value);
    }
}
