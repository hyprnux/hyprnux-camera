// S5 by reduction (isp_s5_reduce): per output and sensor parity the
// separable weighted mean V = Σⱼ wyⱼ·(Σᵢ wxᵢ·s), taps two apart, and the
// same of the clip flags, straight from the sensor plane in global memory.
// A round takes 16 cells: invocation (cell, output, parity) computes one
// V, then one invocation per cell assembles R, G, B (mono: SPEC_COLOUR),
// the clipped fraction, Y per pixel and the cell's C1, C2 means.

fn s5_chunk(lid: u32, f: FTile, ch: Chunk, t: Plane) {
    let cw = (ch.b - ch.a) / 2u;
    let cells = cw * ((ch.d - ch.c) / 2u);
    let wx = tables[F_WEIGHTS_X];
    let wy = tables[F_WEIGHTS_Y];
    let sx = 3u + tables[F_TAPS_X];
    let sy = 3u + tables[F_TAPS_Y];
    let mono = SPEC_COLOUR == COLOUR_MONO;
    let pr = position(0u);
    let pgr = position(1u);
    let pgb = position(2u);
    let pb = position(3u);
    for (var r = 0u; r < REDUCE_ROUNDS; r++) {
        if (r * 16u >= cells) {
            break;
        }
        let cell = r * 16u + (lid >> 4u);
        let q = (lid >> 2u) & 3u;
        let pos = lid & 3u;
        var v = 0.0;
        var vc = 0.0;
        if (cell < cells) {
            let cyl = cell / cw;
            let ox = ch.a + 2u * (cell - cyl * cw) + (q & 1u);
            let oy = ch.c + 2u * cyl + (q >> 1u);
            let ex = wx + (2u * ox + (pos & 1u)) * sx;
            let ey = wy + (2u * oy + (pos >> 1u)) * sy;
            let fx = tables[ex];
            let nx = tables[ex + 1u];
            let fy = tables[ey];
            let ny = tables[ey + 1u];
            for (var j = 0u; j < MAX_TAPS; j++) {
                if (j >= ny) {
                    break;
                }
                let row = (fy + 2u * j - t.ry0) * t.rw - t.rx0;
                var h = 0.0;
                var hc = 0.0;
                for (var i = 0u; i < MAX_TAPS; i++) {
                    if (i >= nx) {
                        break;
                    }
                    let w = tf32(ex + 3u + i);
                    let half = plane_half(row + fx + 2u * i);
                    h += w * signal(half & PH_VALUE);
                    hc += w * f32(half & PH_CLIP);
                }
                let w = tf32(ey + 3u + j);
                v += w * h;
                vc += w * hc;
            }
        }
        fset(M_SCRATCH + lid, v);
        fset(M_SCRATCH + WG + lid, vc);
        workgroupBarrier();
        let mine = r * 16u + lid;
        if (lid < 16u && mine < cells) {
            let cyl = mine / cw;
            let cx = ch.a / 2u + (mine - cyl * cw);
            let cy = ch.c / 2u + cyl;
            var c1 = vec4<f32>(0.0);
            var c2 = vec4<f32>(0.0);
            for (var k = 0u; k < 4u; k++) {
                let ox = 2u * cx + (k & 1u);
                let oy = 2u * cy + (k >> 1u);
                let base = M_SCRATCH + 16u * lid + 4u * k;
                let share_x = vec2<f32>(tf32(wx + 2u * ox * sx + 2u), tf32(wx + (2u * ox + 1u) * sx + 2u));
                let share_y = vec2<f32>(tf32(wy + 2u * oy * sy + 2u), tf32(wy + (2u * oy + 1u) * sy + 2u));
                var clip = 0.0;
                for (var p = 0u; p < 4u; p++) {
                    clip += (share_x[p & 1u] * share_y[p >> 1u]) * fget(base + WG + p);
                }
                var rgb: vec3<f32>;
                if (mono) {
                    var m = 0.0;
                    for (var p = 0u; p < 4u; p++) {
                        m += (share_x[p & 1u] * share_y[p >> 1u]) * fget(base + p);
                    }
                    rgb = vec3<f32>(m);
                } else {
                    rgb = vec3<f32>(fget(base + pr), (fget(base + pgr) + fget(base + pgb)) * 0.5, fget(base + pb));
                }
                let c = s5_store(f, ox, oy, rgb, clip);
                c1[k] = c.x;
                c2[k] = c.y;
            }
            s5_store_cell(f, cx, cy, cell_mean(c1.x, c1.y, c1.z, c1.w), cell_mean(c2.x, c2.y, c2.z, c2.w));
        }
        workgroupBarrier();
    }
}
