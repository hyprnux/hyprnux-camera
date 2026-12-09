// The sensor plane as the S5 modules read it (output/s5_reduce.wgsl and
// output/s5_full.wgsl), from the global plane the plane kernel wrote (a
// 16-bit half per sample of the plan's sensor rectangle, two a word, the
// even sample low: the value in PH_VALUE, the clip bit in PH_CLIP,
// crate::abi::plane_half): every tap S5 reads is the sample S1-S3 made
// once.

@group(0) @binding(6) var<storage, read> splane: array<u32>;

struct Plane {
    rx0: u32,
    ry0: u32,
    rw: u32,
    rh: u32,
}

fn sensor_plane() -> Plane {
    var t: Plane;
    t.rx0 = params[P_SENSOR_RECT];
    t.ry0 = params[P_SENSOR_RECT + 1u];
    t.rw = params[P_SENSOR_RECT + 2u];
    t.rh = params[P_SENSOR_RECT + 3u];
    return t;
}

// The plane index of (x, y), which lies in the sensor rectangle.
fn plane_index(t: Plane, x: u32, y: u32) -> u32 {
    return (y - t.ry0) * t.rw + (x - t.rx0);
}

// The half at plane index i (the plane from word push.plane_base on:
// isp/s5_store.wgsl).
fn plane_half(i: u32) -> u32 {
    return (splane[push.plane_base + (i >> 1u)] >> ((i & 1u) * 16u)) & 0xffffu;
}
