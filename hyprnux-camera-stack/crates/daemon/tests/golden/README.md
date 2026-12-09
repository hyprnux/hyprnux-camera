# Golden references of the default picture

*[Version française](README.fr.md)*

These files are what the camera daemon's code gave when the baseline was recorded,
before the parity work (lot L0). `tests/golden.rs` runs the same
code again and compares, line by line; any difference fails the test.
Lines starting with `#` are comments and are not compared.

## What is recorded

| File | What it holds |
|------|---------------|
| `tuning-simulated.txt` | Per frame, the `Tuning` words the loops give (`f32::to_bits` of white balance, digital gain, colour matrix and analogue gain; `f64::to_bits` of the lift and the look), on the simulated sensor's statistics: light steps, a 100 Hz flicker, coloured zones, 600 frames. |
| `cpu-steady.txt`, `cpu-lamp.txt` | `fake:steady` and `fake:lamp` (a bright zone that moves the mid-tone lift) in a closed loop, 90 frames: the `Tuning` words, the tone table's checksum, the gain grid, the statistics' checksum and the CPU lane's output checksum (`sample_checksum`, as `frame.rs`). |
| `cpu-render.txt` | The CPU render of fixed synthetic raws (a chart, edges with clipped and under-black samples, a dim noisy scene) at several sizes, formats, looks and lifts. |
| `gpu-*.txt` | The same on this machine's Intel GPU. The `# gpu:` line names the adapter and the driver version they were recorded with. |

`baseline/` holds the shipped settings. `overrides/brightness-0.5/` holds
the same runs with the user's `brightness = 0.5`, so a later lot proves
that an override still reaches the picture. `sizes/` holds the renders of
a size offered after L0, with the shipped settings:
`cpu-render-3840x2160.txt` and `gpu-render-3840x2160.txt` (the
chart and the edges at 3840x2160).

## Running

```bash
cd hyprnux-camera-stack
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json \
  cargo test -p hyprnux-camera-stack --test golden
```

The GPU part is skipped, with a line saying why, when:

- `HYPRNUX_CAMERA_GOLDEN_GPU=off` is set;
- `VK_ICD_FILENAMES` does not name the Intel driver alone;
- no Intel render node or Vulkan device opens;
- a reference was recorded on another adapter or driver version.

The package's `check()` needs no GPU.

`HYPRNUX_CAMERA_TEST_RUN_DIR` sets the scratch folder (else Cargo's
per-target scratch folder).

## Writing references

`HYPRNUX_CAMERA_GOLDEN_WRITE` rewrites references instead of comparing:

- `HYPRNUX_CAMERA_GOLDEN_WRITE=overrides` rewrites `overrides/` only. A lot
  that changes what an override does on purpose may use it, and its commit
  says why.
- `HYPRNUX_CAMERA_GOLDEN_WRITE=sizes` writes the missing files of `sizes/`
  only and compares everything else. The lot that offers a new size runs
  it once; an existing file there is never rewritten.
- `HYPRNUX_CAMERA_GOLDEN_WRITE=baseline` rewrites everything. Lot L0 ran it
  once, when the baseline was recorded.

**Later lots must NEVER regenerate the `baseline/` references.** A
difference there is a change of the default picture, which is not allowed:
fix the code, not the reference. If a baseline must be recorded
again (another machine, or a new GPU driver for the `gpu-*` files), record
it with the L0 commit's code, in a separate checkout of that commit,
never with a later lot's code.
