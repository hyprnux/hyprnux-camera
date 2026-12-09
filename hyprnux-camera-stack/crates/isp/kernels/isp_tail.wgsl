// The tail (S7-S8): one TAIL_TILE-pixel square tile per workgroup, one
// 2x2 cell (a block) per invocation, from S6's result in the back state
// copy (isp_s6.wgsl wrote it once per cell, in the state's format) and the
// clipped fractions in the S5 planes (s5buf). S6's result around the tile
// goes into fmem decoded, edge-replicated; then S7 (output/s7.wgsl, its
// luma through the unsharp step) and S8 (output/s8.wgsl) run.
//
// This file is a template (crate build.rs): {{NAME}} is the entry point;
// the kernel's specialization (crate::spec::Tail: the spatial filters, the
// output format and siting) comes from the build, and fmem is only as
// large as S7-S8 need.
//
// Push constants: the band's first output tile row and the front state
// copy.

//#use sensor/layout.wgsl
//#use output/layout.wgsl
//#use isp/buffers.wgsl
//#use isp/common.wgsl
//#use output/tile.wgsl
//#use output/state.wgsl
//#use output/s7.wgsl
//#use output/s8.wgsl

struct Push {
    first_row: u32,
    front_copy: u32,
}

var<push_constant> push: Push;

fn tail_tile_of(column: u32, row: u32) -> FTile {
    var f: FTile;
    f.w = params[P_OUTPUT_WIDTH];
    f.h = params[P_OUTPUT_HEIGHT];
    f.x0 = column * TAIL_TILE;
    f.x1 = min(f.x0 + TAIL_TILE, f.w);
    f.y0 = row * TAIL_TILE;
    f.y1 = min(f.y0 + TAIL_TILE, f.h);
    return f;
}

// S7's spatial weights, and S6's result from the back copy at `back` on
// S7 chroma's window cells (the tile's widened by 3): per cell its luma
// mean (the guide) and C1, C2, and on the cells of S7 luma's windows its
// four luma values. A cell or pixel outside the frame takes the nearest
// one inside it (the CPU's taps are clamped to the frame).
fn load_s6(lid: u32, f: FTile, back: u32) {
    if (lid < 25u) {
        fset(M_W7 + lid, tf32(tables[F_LUMA_WEIGHTS] + lid));
    } else if (lid < 50u) {
        fset(M_W7 + lid, tf32(tables[F_CHROMA_WEIGHTS] + lid - 25u));
    }
    for (var r = 0u; r < 2u; r++) {
        let k = lid + r * WG;
        if (k < R7_CELLS) {
            let lcy = k / R7_CW;
            let lcx = k - lcy * R7_CW;
            let fx = i32(f.x0 / 2u + lcx) - 3;
            let fy = i32(f.y0 / 2u + lcy) - 3;
            let cx = u32(clamp(fx, 0, i32(f.w / 2u) - 1));
            let cy = u32(clamp(fy, 0, i32(f.h / 2u) - 1));
            let rows = state_luma_rows(back, f.w, cx, cy);
            var y: vec4<f32>;
            for (var p = 0u; p < 4u; p++) {
                y[p] = decode(half16(rows[p >> 1u], p & 1u), LUMA_OFFSET);
            }
            fset(M_GUIDE + k, cell_mean(y.x, y.y, y.z, y.w));
            let c = state_chroma_word(back, f.w, cx, cy);
            fset(M_C6 + 2u * k, decode(half16(c, 0u), CHROMA_OFFSET));
            fset(M_C6 + 2u * k + 1u, decode(half16(c, 1u), CHROMA_OFFSET));
            // S7 luma's window cells start at cell (1, 2) of these.
            let wx = lcx - 1u;
            let wy = lcy - 2u;
            if (wx < Y7_CW && wy < Y7_CH) {
                for (var p = 0u; p < 4u; p++) {
                    let px = u32(clamp(2 * fx + i32(p & 1u), 0, i32(f.w) - 1)) & 1u;
                    let py = u32(clamp(2 * fy + i32(p >> 1u), 0, i32(f.h) - 1)) & 1u;
                    fset(M_Y6 + (2u * wy + (p >> 1u)) * Y7_W + 2u * wx + (p & 1u), y[2u * py + px]);
                }
            }
        }
    }
}

@compute @workgroup_size(WG, 1, 1)
fn {{NAME}}(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) group: vec3<u32>,
) {
    let f = tail_tile_of(group.x, push.first_row + group.y);
    let back = (1u - push.front_copy) * tables[F_STATE_COPY];
    if (lid == 0u) {
        atomicStore(&clipped_outputs, 0u);
    }
    load_s6(lid, f, back);
    workgroupBarrier();
    if (lid < C7_PAIRS) {
        s7_chroma_pair(f, back, lid);
    }
    // The invocation's block (u, v), and in the first TAIL_CW invocations
    // block (0, lid) left of the tile, whose right pixels S8's left siting
    // reads (not BGRA's, which has no chroma to site).
    let v = lid / TAIL_CW;
    let u = lid - v * TAIL_CW + 1u;
    let luma = sharpen_block(f, back, u, v, s7_block(f, back, u, v));
    let left = SPEC_SITING == SITING_LEFT && SPEC_FORMAT != FMT_BGRA && f.x0 > 0u && lid < TAIL_CW;
    var left_luma = vec4<f32>(0.0);
    if (left) {
        left_luma = sharpen_block(f, back, 0u, lid, s7_block(f, back, 0u, lid));
    }
    workgroupBarrier();
    s8_block(f, u, v, luma, 0u);
    if (left) {
        s8_block(f, 0u, lid, left_luma, 1u);
    }
    workgroupBarrier();
    s8_pack(lid, f);
}
