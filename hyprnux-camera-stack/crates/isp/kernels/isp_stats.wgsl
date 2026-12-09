// The statistics pass: one invocation per word of a band copy (the
// histogram's bins, then the counters) sums that word over the band copies
// the plane kernel wrote (push.copies of them, at most COPY_CAP: the host
// checks the plan) and adds the sum into the slot. u32 sums wrap as the
// slot's atomics do: the slot is the same word for word as one-level
// atomics give. The host dispatches it only for a frame with statistics.
//
// This file is a template (crate build.rs): {{NAME}} is the entry point.

//#use sensor/layout.wgsl
//#use isp/buffers.wgsl

struct Push {
    copies: u32,
}

var<push_constant> push: Push;

@compute @workgroup_size(WG, 1, 1)
fn {{NAME}}(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = gid.x;
    if (w >= COPY_WORDS) {
        return;
    }
    let n = push.copies;
    var sum = 0u;
    for (var c = 0u; c < COPY_CAP; c++) {
        if (c >= n) {
            break;
        }
        sum += atomicLoad(&copies[c * COPY_WORDS + w]);
    }
    if (sum != 0u) {
        var at = S_ZONES + S_ZONE_WORDS * params[P_ZONES_X] * params[P_ZONES_Y] + w;
        if (w >= COPY_COUNTERS) {
            at = S_COUNTERS + (w - COPY_COUNTERS);
        }
        atomicAdd(&stats[at], sum);
    }
}
