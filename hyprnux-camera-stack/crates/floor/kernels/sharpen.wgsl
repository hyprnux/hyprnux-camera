// The ladder's sharpening (STAGE_SHARPEN): a 3x3 unsharp mask on the luma
// codes, in the floor's pass. A workgroup of WG_X x WG_Y invocations
// computes as many blocks, a halo of HALO_X / HALO_Y blocks around the
// ones it writes, and keeps their luma codes in workgroup memory; each
// written pixel then takes
//   d = 16·c − (binomial 3x3 sum: 4 c + 2·edges + corners),
//   Y′ = clamp(c + ((SHARP_Q·d + 2048) >> 12), 0, 255)
// with its neighbours' coordinates clamped to the frame (src/ladder.rs is
// the same arithmetic). The chroma is the floor's. The statistics, defect
// correction and temporal blend come with the variant's stages.

//#use core/floor_core.wgsl
//#use core/stats.wgsl

const IX: u32 = WG_X - 2u * HALO_X;
const IY: u32 = WG_Y - 2u * HALO_Y;
const TW: u32 = WG_X * 4u;

var<workgroup> tile: array<u32, WG_X * WG_Y * 8u>;

fn tile_luma(nx: i32, ny: i32, ox: i32, oy: i32) -> i32 {
    let w = i32(4u * pc.blocks_x) - 1;
    let h = i32(2u * pc.blocks_y) - 1;
    let tx = u32(clamp(nx, 0, w) - 4 * ox);
    let ty = u32(clamp(ny, 0, h) - 2 * oy);
    return i32(tile[ty * TW + tx]);
}

fn sharpened(px: i32, py: i32, ox: i32, oy: i32) -> u32 {
    let c = tile_luma(px, py, ox, oy);
    let edges = tile_luma(px - 1, py, ox, oy) + tile_luma(px + 1, py, ox, oy)
        + tile_luma(px, py - 1, ox, oy) + tile_luma(px, py + 1, ox, oy);
    let corners = tile_luma(px - 1, py - 1, ox, oy) + tile_luma(px + 1, py - 1, ox, oy)
        + tile_luma(px - 1, py + 1, ox, oy) + tile_luma(px + 1, py + 1, ox, oy);
    let d = 12 * c - 2 * edges - corners;
    return u32(clamp(c + ((SHARP_Q * d + 2048) >> 12u), 0, 255));
}

@compute @workgroup_size(WG_X, WG_Y, 1)
fn {{NAME}}(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32
) {
    // The tile's first block (the halo's), and this invocation's block.
    let ox = i32(wg.x * IX) - i32(HALO_X);
    let oy = i32(wg.y * IY) - i32(HALO_Y);
    let bxi = ox + i32(lid.x);
    let byi = oy + i32(lid.y);
    let valid = bxi >= 0 && byi >= 0 && bxi < i32(pc.blocks_x) && byi < i32(pc.blocks_y);
    let own = valid && lid.x >= HALO_X && lid.x < WG_X - HALO_X && lid.y >= HALO_Y && lid.y < WG_Y - HALO_Y;
    let bx = u32(max(bxi, 0));
    let by = u32(max(byi, 0));
    let origin = zone_of(wg.x * IX, wg.y * IY);
    let first_by = wg.y * IY;
    if (WITH_STATS) {
        stats_zero(li);
    }
    workgroupBarrier();
    var words: Words3;
    if (valid) {
        let s = block_sums(bx, by);
        if (WITH_STATS && own) {
            stats_block(origin, first_by, bx, by);
        }
        words = nv12_words(codes(s));
        let t0 = (2u * lid.y) * TW + 4u * lid.x;
        for (var i = 0u; i < 4u; i++) {
            tile[t0 + i] = byte_of(words.y0, i);
            tile[t0 + TW + i] = byte_of(words.y1, i);
        }
    }
    workgroupBarrier();
    if (own) {
        let px = 4 * bxi;
        let py = 2 * byi;
        words.y0 = pack4(
            sharpened(px, py, ox, oy),
            sharpened(px + 1, py, ox, oy),
            sharpened(px + 2, py, ox, oy),
            sharpened(px + 3, py, ox, oy)
        );
        words.y1 = pack4(
            sharpened(px, py + 1, ox, oy),
            sharpened(px + 1, py + 1, ox, oy),
            sharpened(px + 2, py + 1, ox, oy),
            sharpened(px + 3, py + 1, ox, oy)
        );
        store(bx, by, words);
    }
    if (WITH_STATS) {
        workgroupBarrier();
        stats_flush(origin, first_by, li);
    }
}
