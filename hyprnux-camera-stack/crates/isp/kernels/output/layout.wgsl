// The bindings the S5 and tail kernels add to the sensor domain's
// (sensor/layout.wgsl). Their shared words (the parameter block's S5-S8
// words and bits, the output tables' header, the output formats and
// sitings) are WGSL constants build.rs writes from crate::abi.

// The temporal state (both copies) and the output buffer.
@group(0) @binding(8) var<storage, read_write> state: array<u32>;
@group(0) @binding(9) var<storage, read_write> output: array<u32>;
