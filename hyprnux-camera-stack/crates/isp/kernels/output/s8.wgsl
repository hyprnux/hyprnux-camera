// S8, colour and output (crate::cpu::colour, same arithmetic): per pixel of
// a block (only the right ones of a block left of the tile, which the left
// siting reads), from its S7 luma and the S7 chroma of the 3x3 cells
// around the block, read once: the chroma upsampled, back to RGB, gains,
// clip-aware highlights, CCM, vibrance (skipped at 0), the tone lookup and
// the three codes, staged
// in workgroup memory; then one invocation per output word subsamples the
// chroma and packs NV12, I420, BGRA, YUY2 or P010 (code << 6, every step
// in f32): the kernel's SPEC_FORMAT and SPEC_SITING (crate::spec::Tail). A
// word never straddles two tiles: tiles start on multiples of 32 pixels
// and strides on multiples of 4 bytes; bytes of a word past the frame's
// last pixel are row padding, written 0. The tile's clipped outputs go to
// the slot's ClippedOutputs counter.

// S7's C1, C2 of cell (cx, cy).
fn s7c(f: FTile, cx: u32, cy: u32) -> vec2<f32> {
    let at = M_S7C + 2u * ((cy + 1u - f.y0 / 2u) * C7_CW + (cx + 1u - f.x0 / 2u));
    return vec2<f32>(fget(at), fget(at + 1u));
}

// A clipped-fraction code of the S5 planes back to its value
// (crate::abi::s5).
fn k_value(code: u32) -> f32 {
    return f32(code) * (1.0 / f32(S5_CLIP_SCALE));
}

// The tone lookup of a clamped linear value, its input scaled by 1 - q
// (q the curve's squeeze: 0 but under the strong shoulder's headroom).
fn tone(c: f32) -> f32 {
    let lut = tables[F_LUT];
    let u = min(c * (1.0 - pf(P_TONE_SQUEEZE)), 1.0) * 1023.0;
    let i = min(u32(floor(u)), 1022u);
    let a = tf32(lut + i);
    return a + (tf32(lut + i + 1u) - a) * (u - f32(i));
}

// Vibrance on a clamped linear RGB at amount v (not 0): each channel
// max(c + (c - l) (v w), 0), l the Rec. 709 luminance, w = min/max (0 when
// all are 0).
fn vibrance(c: vec3<f32>, v: f32) -> vec3<f32> {
    let l = (0.2126 * c.x + 0.7152 * c.y) + 0.0722 * c.z;
    let hi = max(max(c.x, c.y), c.z);
    let lo = min(min(c.x, c.y), c.z);
    let w = select(0.0, lo / hi, hi > 0.0);
    let k = v * w;
    return max(c + (c - vec3<f32>(l)) * k, vec3<f32>(0.0));
}

// The three codes of pixel column x, of S7 luma `l`, upsampled chroma `up`
// and clipped fraction `clip`; counts it when its CCM clips and it is the
// tile's own.
fn s8_pixel(f: FTile, x: u32, l: f32, up: vec2<f32>, clip: f32) -> vec3<f32> {
    let rb = l - up.y;
    var rgb = vec3<f32>((rb + up.x) * pf(P_CHANNEL_GAIN), (l + up.y) * pf(P_CHANNEL_GAIN + 1u), (rb - up.x) * pf(P_CHANNEL_GAIN + 2u));
    let t = min(pf(P_HIGHLIGHT_K) * clip, 1.0);
    if (t > 0.0) {
        let lum = (rgb.x + 2.0 * rgb.y + rgb.z) * 0.25;
        rgb += t * (vec3<f32>(lum) - rgb);
    }
    var lin: vec3<f32>;
    var clipped = false;
    for (var k = 0u; k < 3u; k++) {
        let at = P_CCM + 4u * k;
        let v = pf(at) * rgb.x + pf(at + 1u) * rgb.y + pf(at + 2u) * rgb.z + pf(at + 3u);
        clipped = clipped || v > 1.0;
        lin[k] = max(v, 0.0);
    }
    let vib = pf(P_VIBRANCE);
    if (vib != 0.0) {
        lin = vibrance(lin, vib);
    }
    var o: vec3<f32>;
    for (var k = 0u; k < 3u; k++) {
        o[k] = tone(lin[k]);
    }
    if (clipped && x >= f.x0) {
        atomicAdd(&clipped_outputs, 1u);
    }
    var codes: vec3<f32>;
    for (var j = 0u; j < 3u; j++) {
        let at = P_CODES + 4u * j;
        codes[j] = pf(at) * o.x + pf(at + 1u) * o.y + pf(at + 2u) * o.z + pf(at + 3u);
    }
    return codes;
}

fn code(f: FTile, x: u32, y: u32, j: u32) -> f32 {
    return fget(M_CODES + 3u * ((y - f.y0) * CODES_W + (x + 1u - f.x0)) + j);
}

fn round_code(v: f32) -> u32 {
    return u32(clamp(floor(v + 0.5), 0.0, pf(P_CODE_MAX)));
}

// Component j (1 Cb, 2 Cr) across cell i of row y.
fn across(f: FTile, y: u32, i: u32, j: u32) -> f32 {
    if (SPEC_SITING == SITING_LEFT) {
        let l = code(f, max(2u * i, 1u) - 1u, y, j);
        return (l + 2.0 * code(f, 2u * i, y, j) + code(f, 2u * i + 1u, y, j)) * 0.25;
    }
    return (code(f, 2u * i, y, j) + code(f, 2u * i + 1u, y, j)) * 0.5;
}

// Component j of cell (i, cy).
fn cell_code(f: FTile, i: u32, cy: u32, j: u32) -> u32 {
    let y = 2u * cy;
    if (SPEC_SITING == SITING_LEFT) {
        return round_code((across(f, y, i, j) + across(f, y + 1u, i, j)) * 0.5);
    }
    let a = code(f, 2u * i, y, j) + code(f, 2u * i + 1u, y, j);
    let b = code(f, 2u * i, y + 1u, j) + code(f, 2u * i + 1u, y + 1u, j);
    return round_code((a + b) * 0.25);
}

// Word `wi` of the tile's part of a plane row, by format and plane.
fn packed_word(f: FTile, format: u32, plane: u32, row: u32, wi: u32) -> u32 {
    var word = 0u;
    switch format {
        case FMT_BGRA: {
            // BGRA: one pixel per word.
            let x = f.x0 + wi;
            let y = f.y0 + row;
            word = round_code(code(f, x, y, 2u)) | (round_code(code(f, x, y, 1u)) << 8u)
                | (round_code(code(f, x, y, 0u)) << 16u) | (255u << 24u);
        }
        case FMT_YUY2: {
            // YUY2: one pixel pair per word.
            let i = f.x0 / 2u + wi;
            let y = f.y0 + row;
            word = round_code(code(f, 2u * i, y, 0u)) | (round_code(across(f, y, i, 1u)) << 8u)
                | (round_code(code(f, 2u * i + 1u, y, 0u)) << 16u) | (round_code(across(f, y, i, 2u)) << 24u);
        }
        case FMT_P010: {
            if (plane == 0u) {
                let x = f.x0 + 2u * wi;
                let y = f.y0 + row;
                word = round_code(code(f, x, y, 0u)) << 6u;
                if (x + 1u < f.x1) {
                    word |= round_code(code(f, x + 1u, y, 0u)) << 22u;
                }
            } else {
                let i = f.x0 / 2u + wi;
                let cy = f.y0 / 2u + row;
                word = (cell_code(f, i, cy, 1u) << 6u) | (cell_code(f, i, cy, 2u) << 22u);
            }
        }
        default: {
            // NV12 and I420: bytes.
            for (var b = 0u; b < 4u; b++) {
                var v = 0u;
                if (plane == 0u) {
                    let x = f.x0 + 4u * wi + b;
                    if (x < f.x1) {
                        v = round_code(code(f, x, f.y0 + row, 0u));
                    }
                } else if (format == FMT_NV12) {
                    let byte = f.x0 + 4u * wi + b;
                    if (byte < f.x1) {
                        v = cell_code(f, byte >> 1u, f.y0 / 2u + row, 1u + (byte & 1u));
                    }
                } else {
                    let i = f.x0 / 2u + 4u * wi + b;
                    if (i < f.x1 / 2u) {
                        v = cell_code(f, i, f.y0 / 2u + row, plane);
                    }
                }
                word |= v << (8u * b);
            }
        }
    }
    return word;
}

// S8 of block (u, v) (s7_block's), of S7 luma `luma`, its pixels from
// column `first` (0 or 1) on, into the codes. A pixel upsamples from its
// cell and the cells next to it on its sides, clamped to the frame (the
// left block's left column, which its right pixels never take, to its
// own cell).
fn s8_block(f: FTile, u: u32, v: u32, luma: vec4<f32>, first: u32) {
    let cx = f.x0 / 2u + u - 1u;
    let cy = f.y0 / 2u + v;
    if (2u * cx >= f.x1 || 2u * cy >= f.y1) {
        return;
    }
    let l = max(cx, max(f.x0 / 2u, 1u)) - 1u;
    let r = min(cx + 1u, f.w / 2u - 1u);
    let t = max(cy, 1u) - 1u;
    let b = min(cy + 1u, f.h / 2u - 1u);
    let tl = s7c(f, l, t);
    let tc = s7c(f, cx, t);
    let tr = s7c(f, r, t);
    let ml = s7c(f, l, cy);
    let mc = s7c(f, cx, cy);
    let mr = s7c(f, r, cy);
    let bl = s7c(f, l, b);
    let bc = s7c(f, cx, b);
    let br = s7c(f, r, b);
    let clip = s5buf[cy * (f.w / 2u) + cx].w;
    for (var p = 0u; p < 4u; p++) {
        if ((p & 1u) >= first) {
            let left = (p & 1u) == 0u;
            let top = (p >> 1u) == 0u;
            let side = select(mr, ml, left);
            let near = select(bc, tc, top);
            let corner = select(select(br, bl, left), select(tr, tl, left), top);
            // The fused multiply-adds the compiler made of the per-pixel
            // form (0.75 a + 0.25 b), kept now that a block shares its
            // cells' products between its pixels.
            let up = fma(vec2<f32>(0.75), fma(vec2<f32>(0.75), mc, 0.25 * side), 0.25 * fma(vec2<f32>(0.75), near, 0.25 * corner));
            let x = 2u * cx + (p & 1u);
            let y = 2u * cy + (p >> 1u);
            let c = s8_pixel(f, x, luma[p], up, k_value((clip >> (8u * p)) & 0xffu));
            let at = M_CODES + 3u * ((y - f.y0) * CODES_W + (x + 1u - f.x0));
            fset(at, c.x);
            fset(at + 1u, c.y);
            fset(at + 2u, c.z);
        }
    }
}

// The tile's words, from the codes.
fn s8_pack(lid: u32, f: FTile) {
    if (lid == 0u && frame_has_stats()) {
        let n = atomicLoad(&clipped_outputs);
        if (n != 0u) {
            atomicAdd(&stats[S_COUNTERS + C_CLIPPED_OUTPUTS], n);
        }
    }
    // The tile's words: per plane, rows and words per row.
    let format = SPEC_FORMAT;
    let tw = f.x1 - f.x0;
    let th = f.y1 - f.y0;
    var rows = vec3<u32>(th, 0u, 0u);
    var per_row = vec3<u32>(0u);
    switch format {
        case FMT_I420: {
            rows = vec3<u32>(th, th / 2u, th / 2u);
            per_row = vec3<u32>((tw + 3u) / 4u, (tw / 2u + 3u) / 4u, (tw / 2u + 3u) / 4u);
        }
        case FMT_BGRA: {
            per_row.x = tw;
        }
        case FMT_YUY2: {
            per_row.x = tw / 2u;
        }
        case FMT_P010: {
            rows.y = th / 2u;
            per_row = vec3<u32>(tw / 2u, tw / 2u, 0u);
        }
        default: {
            rows.y = th / 2u;
            per_row = vec3<u32>((tw + 3u) / 4u, (tw + 3u) / 4u, 0u);
        }
    }
    let n0 = rows.x * per_row.x;
    let n1 = rows.y * per_row.y;
    let total = n0 + n1 + rows.z * per_row.z;
    // Where the tile's first word of each plane row sits, in plane words.
    var first = vec3<u32>(f.x0 / 4u, f.x0 / 4u, f.x0 / 8u);
    var first_row = vec3<u32>(f.y0, f.y0 / 2u, f.y0 / 2u);
    switch format {
        case FMT_I420: {
            first.y = f.x0 / 8u;
        }
        case FMT_BGRA: {
            first.x = f.x0;
        }
        case FMT_YUY2: {
            first.x = f.x0 / 2u;
        }
        case FMT_P010: {
            first = vec3<u32>(f.x0 / 2u, f.x0 / 2u, 0u);
        }
        default: {}
    }
    for (var r = 0u; r < PACK_ROUNDS; r++) {
        let k = lid + r * WG;
        if (k < total) {
            var plane = 0u;
            var j = k;
            if (j >= n0) {
                j -= n0;
                plane = 1u;
                if (j >= n1) {
                    j -= n1;
                    plane = 2u;
                }
            }
            let row = j / per_row[plane];
            let wi = j - row * per_row[plane];
            let base = params[P_PLANES + 2u * plane] / 4u + (first_row[plane] + row) * (params[P_PLANES + 2u * plane + 1u] / 4u);
            output[base + first[plane] + wi] = packed_word(f, format, plane, row, wi);
        }
    }
}
