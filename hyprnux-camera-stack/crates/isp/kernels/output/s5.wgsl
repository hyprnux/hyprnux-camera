// S5 of one chunk, the parts both entry points share: the CFA positions
// and the stores into the tile's S5 planes. output/s5_reduce.wgsl
// (isp_s5_reduce) and output/s5_full.wgsl (isp_s5_full) each define
// s5_chunk, with the CPU reference's arithmetic (crate::cpu::resample and
// ::demosaic, each sum in the same order); the kernel's SPEC_COLOUR
// (crate::spec::S5) says how they make R, G and B.

// The CFA positions of R, Gr, Gb, B.
fn position(which: u32) -> u32 {
    return (tables[F_POSITIONS] >> (2u * which)) & 3u;
}

// Writes an S5 output's luma and clipped fraction; returns its chroma.
fn s5_store(f: FTile, ox: u32, oy: u32, rgb: vec3<f32>, clip: f32) -> vec2<f32> {
    let o = to_opponent(rgb.x, rgb.y, rgb.z);
    fset(M_S5Y + (oy + HALO5 - f.y0) * S5_W + (ox + HALO5 - f.x0), o.x);
    if (oy >= f.y0 && oy < f.y1 && ox + 1u >= f.x0 && ox < f.x1) {
        fset(M_CLIP + (oy - f.y0) * S8_W + (ox + 1u - f.x0), clip);
    }
    return o.yz;
}

fn s5_store_cell(f: FTile, cx: u32, cy: u32, c1: f32, c2: f32) {
    let at = M_S5C + 2u * ((cy + HALO5 / 2u - f.y0 / 2u) * S5_CW + (cx + HALO5 / 2u - f.x0 / 2u));
    fset(at, c1);
    fset(at + 1u, c2);
}

