// The bindings of the sensor-domain kernels. The words they share with the
// host (the parameter block's offsets and flags, the sensor tables' header,
// the statistics slot's offsets and counters, the plane flags) are WGSL
// constants build.rs writes ahead of every kernel from crate::abi, the one
// definition of each; no WGSL file declares one.

@group(0) @binding(0) var<storage, read> params: array<u32>;
@group(0) @binding(1) var<storage, read> tables: array<u32>;
@group(0) @binding(2) var<storage, read> raw: array<u32>;
@group(0) @binding(3) var<storage, read> static_map: array<u32>;
@group(0) @binding(4) var<storage, read_write> stats: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> defects: array<atomic<u32>>;
