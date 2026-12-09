// S1: one stored sample of the raw frame, read in place from the imported
// buffer (32-bit words; WGSL storage has no 8- or 16-bit type, so bytes come
// out of words by shifts). The packing is the kernel's SPEC_PACKING
// (crate::spec): each packing is its own kernel, and the driver folds the
// tests on the constant, so no branch on the packing runs per sample.
//
// - RAW8: one byte per sample.
// - RAW10 (CSI-2): 4 samples in 5 bytes; byte k holds bits 9..2 of sample k,
//   byte 4 holds bits 1..0 of sample k in its bits 2k+1..2k.
// - RAW12 (CSI-2): 2 samples in 3 bytes; byte k holds bits 11..4 of sample
//   k, byte 2 holds bits 3..0 of sample 0 in its low nibble and of sample 1
//   in its high nibble.
// - U16: one little-endian 16-bit container per sample, all 16 bits kept
//   (the high-bit validity check of S2 needs them).
//
// The stride is a multiple of 4 (the layout refuses another), so a U16
// sample never straddles two words.

fn raw_byte(address: u32) -> u32 {
    return (raw[address >> 2u] >> ((address & 3u) * 8u)) & 0xffu;
}

fn raw_sample(x: u32, y: u32) -> u32 {
    let line = y * c_stride;
    if (SPEC_PACKING == PACKING_RAW8) {
        return raw_byte(line + x);
    }
    if (SPEC_PACKING == PACKING_RAW10) {
        let group = line + (x >> 2u) * 5u;
        let k = x & 3u;
        return (raw_byte(group + k) << 2u) | ((raw_byte(group + 4u) >> (2u * k)) & 3u);
    }
    if (SPEC_PACKING == PACKING_RAW12) {
        let group = line + (x >> 1u) * 3u;
        let k = x & 1u;
        return (raw_byte(group + k) << 4u) | ((raw_byte(group + 2u) >> (4u * k)) & 0xfu);
    }
    // PACKING_U16.
    let address = line + 2u * x;
    return (raw[address >> 2u] >> ((address & 2u) * 8u)) & 0xffffu;
}
