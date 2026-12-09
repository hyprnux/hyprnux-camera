// What both S5 kernels share: their push constants (the band's first chunk
// row, and the sensor plane's first word in binding 6, crate::abi::push)
// and the copy of a chunk's outputs from the workgroup's planes to
// s5buf, one record per 2x2 cell (crate::abi::s5): the four lumas and the
// cell's C1, C2 as u16 codes, the four clipped fractions as u8 codes.

struct Push {
    first_row: u32,
    unused: u32,
    plane_base: u32,
}

var<push_constant> push: Push;

// Rounds of the copy-out: the most cells a chunk resamples (isp_reduce's
// 16 a round; an isp_full chunk has fewer, crate::abi).
const STORE_ROUNDS: u32 = (16u * REDUCE_ROUNDS + WG - 1u) / WG;

// ⌊v·scale⌉ (ties to even) plus the code's offset, clamped to u16.
fn y_code(v: f32) -> u32 {
    return u32(clamp(round(v * f32(S5_CODE_SCALE)) + f32(S5_Y_ZERO), 0.0, 65535.0));
}

fn c_code(v: f32) -> u32 {
    return u32(clamp(round(v * f32(S5_CODE_SCALE)) + f32(S5_C_ZERO), 0.0, 65535.0));
}

fn k_code(k: f32) -> u32 {
    return u32(round(clamp(k, 0.0, 1.0) * f32(S5_CLIP_SCALE)));
}

// The chunk's S5 cells, from fmem into s5buf.
fn store_chunk(lid: u32, f: FTile, ch: Chunk) {
    let ccw = (ch.b - ch.a) / 2u;
    let cells = ccw * ((ch.d - ch.c) / 2u);
    for (var r = 0u; r < STORE_ROUNDS; r++) {
        let n = lid + r * WG;
        if (n < cells) {
            let cyl = n / ccw;
            let cx = ch.a / 2u + (n - cyl * ccw);
            let cy = ch.c / 2u + cyl;
            let y = M_S5Y + (2u * cy + HALO5 - f.y0) * S5_W + (2u * cx + HALO5 - f.x0);
            let c = M_S5C + 2u * ((cy + HALO5 / 2u - f.y0 / 2u) * S5_CW + (cx + HALO5 / 2u - f.x0 / 2u));
            let k = M_CLIP + (2u * cy - f.y0) * S8_W + (2u * cx + 1u - f.x0);
            s5buf[cy * (f.w / 2u) + cx] = vec4<u32>(
                y_code(fget(y)) | (y_code(fget(y + 1u)) << 16u),
                y_code(fget(y + S5_W)) | (y_code(fget(y + S5_W + 1u)) << 16u),
                c_code(fget(c)) | (c_code(fget(c + 1u)) << 16u),
                k_code(fget(k)) | (k_code(fget(k + 1u)) << 8u) | (k_code(fget(k + S8_W)) << 16u)
                    | (k_code(fget(k + S8_W + 1u)) << 24u),
            );
        }
    }
}
