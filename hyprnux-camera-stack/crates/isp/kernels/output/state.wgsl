// The temporal state's format (crate::cpu::temporal, crate::isp_pass):
// per copy, luma u16 two to a word at (y·W + x)/2, the even pixel low;
// chroma C1 | C2 << 16 one word per cell from tables[F_STATE_CHROMA]; ages
// u8 four to a word on rows of ⌈CW/4⌉ words from tables[F_STATE_AGES].
// S6 writes its result in it to the back copy; the tail reads it there.

const LUMA_OFFSET: f32 = 1024.0;
const CHROMA_OFFSET: f32 = 32768.0;

fn decode(u: u32, offset: f32) -> f32 {
    return (f32(u) - offset) * 0.0625;
}

fn encode(v: f32, offset: f32) -> u32 {
    return u32(clamp(floor(v * 16.0 + 0.5) + offset, 0.0, 65535.0));
}

// The 16-bit half `h` (0 low, 1 high) of `word`.
fn half16(word: u32, h: u32) -> u32 {
    return (word >> (16u * h)) & 0xffffu;
}

// The words of an age row for a frame `w` pixels wide.
fn age_row_words(w: u32) -> u32 {
    return (w / 2u + 3u) / 4u;
}

// The state words of cell (cx, cy) in the copy from word `base`: its two
// luma rows, and its chroma.
fn state_luma_rows(base: u32, w: u32, cx: u32, cy: u32) -> vec2<u32> {
    let i = (2u * cy * w + 2u * cx) >> 1u;
    return vec2<u32>(state[base + i], state[base + i + w / 2u]);
}

fn state_chroma_word(base: u32, w: u32, cx: u32, cy: u32) -> u32 {
    return state[base + tables[F_STATE_CHROMA] + cy * (w / 2u) + cx];
}

fn state_age(base: u32, w: u32, cx: u32, cy: u32) -> u32 {
    let word = state[base + tables[F_STATE_AGES] + cy * age_row_words(w) + (cx >> 2u)];
    return (word >> ((cx & 3u) * 8u)) & 0xffu;
}
