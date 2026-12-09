// What every kernel reads of the frame's switches: whether the frame has
// statistics (the stream computes them and this frame did not skip them;
// PF_STATS is that per-frame bit).

fn frame_has_stats() -> bool {
    return (params[P_FLAGS] & PF_STATS) != 0u;
}
