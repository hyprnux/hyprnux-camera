---
title: "hyprnux-camera"
audience: contributor
---

# hyprnux-camera

The library of the Hyprnux camera stack: libcamera 0.7.2 with eleven Hyprnux
patches on the GPU software ISP and the simple pipeline, built from Arch
Linux's `libcamera`
PKGBUILD (0.7.2-4) with Arch's meson options. Its settings (tuning per
sensor, WirePlumber drop-in, browser defaults) are
[`hyprnux-camera-tuning`](../hyprnux-camera-tuning/README.md).

It is **one package**, not Arch's split. Hyprnux is not a libcamera
distribution: it ships libcamera for its own camera stack, which needs the
library and the IPA modules together. The IPA modules are signed with a key
made at build time, so they only match the library of the same build; one
package keeps them together.

| What `hyprnux-camera` holds | Arch package that holds it |
|---|---|
| the libraries, headers, libcamera's own tuning files, `libcamerify` | `libcamera` |
| the signed IPA modules, their proxies, `v4l2-compat.so` | `libcamera-ipa` |
| `cam`, `libcamera-bug-report` | `libcamera-tools` |

Not built, because nothing in the Hyprnux camera stack needs them: `qcam`
(it needs Qt), `lc-compliance` (it needs gtest), the GStreamer plugin (Arch's
`gst-plugin-libcamera`), the documentation (`libcamera-docs`) and the Python
bindings (`python-libcamera`). The camera stack (`hyprnux-camera`,
`hyprnux-camera-tuning`, `pipewire-libcamera`, WirePlumber) does not use
GStreamer.

The files are those of Arch's `libcamera`, `libcamera-ipa` and
`libcamera-tools` together (same paths, compared file by file), minus `qcam`
and `lc-compliance`, with the license files in one folder.

## Why two packages

The camera stack is two packages:

- `hyprnux-camera`, this package: the fixed library. A long build, made
  again rarely: a new libcamera release, a new patch.
- `hyprnux-camera-tuning`: the settings around it. They change often (a
  calibration, a browser default) and build in a second, for every machine
  (`arch=('any')`). It depends on this package.

So a new tuning file does not rebuild libcamera, and a new libcamera does
not touch the settings. The reasons for each setting are in
[`../hyprnux-camera-tuning/README.md`](../hyprnux-camera-tuning/README.md).

Install both in one command:

```bash
sudo pacman -U <hyprnux-camera package> <hyprnux-camera-tuning package>
```

### Update from 20261115-1

Up to `20261115-1`, `hyprnux-camera` was the settings package. From
`20261115-2` (`pkgver` is the build date) it is the library, and the settings
files move to `hyprnux-camera-tuning`. Install both in the same command, as
above: pacman updates `hyprnux-camera` and installs
`hyprnux-camera-tuning` in one transaction, and the files under `/etc` change
owner without being removed. A file you did not edit stays as it is, without
`.pacnew`; a file you edited stays in place, and the new package's version
arrives next to it as `.pacnew` (`pacman -Qkk hyprnux-camera` before the
update shows which files you edited).

In the same command pacman offers to remove the libcamera packages installed
before (Arch's `libcamera`, `libcamera-ipa`, `libcamera-tools`,
`gst-plugin-libcamera`, or any package that provides those names):
`conflicts`, answer yes to each. With `--noconfirm` the answer is no, and
the install stops.

## Why

On a laptop sensor that only libcamera can read, the simple pipeline and its
software ISP make the picture. In libcamera 0.7.2 the GPU path of that ISP
(`DebayerEGL`) has these faults, measured on the OV08X40 and on synthetic
frames:

- **Reduced outputs read one sensor pixel in N.** For an output smaller than
  the sensor, the shader demosaics one sensor pixel per output pixel and
  skips the others. The output keeps the full noise of one sample. The
  Bayer phase of the sampled pixel changes along the image, so the sensor's
  green imbalance and fixed pattern noise show as columns, bands or a
  period-4 pattern on a flat scene.
- **Another aspect ratio is glued to the left.** An output of another aspect
  ratio than the sensor reads its area from the first sensor pixel, not
  around the centre. A 640x480 output of a 3856x2176 sensor reads columns 0
  to 2901 and loses the 955 columns on the right side only. The statistics
  that drive exposure and white balance measure the top-left corner.
- **Noise.** With pixels of 0.702 µm, reduced outputs stay noisy in luma and
  in colour, even once all the pixels are averaged.
- **Noise from frame to frame.** Nothing averages frames over time: on a
  still scene, each pixel moves from one frame to the next. On the picture
  of the built-in camera, small pixels move a lot over the whole image,
  also in good light. In very low light it is worse: the face stays sharp,
  with this noise on top of it. Patch 8 adds an optional temporal pass
  for it.
- **Settings frozen in WirePlumber.** The software ISP read its settings
  (`LIBCAMERA_SOFTISP_REDUCTION`, `_DENOISE`, `_TEMPORAL`) from the
  environment only. WirePlumber, which hosts libcamera, keeps the
  environment it started with: a setting that a package update changes
  reached the camera only at the next login session. An unknown
  `LIBCAMERA_SOFTISP_REDUCTION` stopped the camera.
- **No frame rate.** The simple pipeline and its IPA publish no
  `FrameDurationLimits` control: `cam`, the GStreamer element and the V4L2
  compatibility layer find no frame rate for this camera.
- **Small default size in browsers.** The built-in camera comes up at
  640x480 by default in browsers, Chrome included. The software ISP
  offers every common size from 160x120 up, and the libcamera plugin of
  PipeWire 1.6.11 puts first the size closest to 640x480; Chrome takes the
  first size when the page asks for nothing more.

What the patches change, in order:

| # | Patch | What it does | sha256 |
|---|---|---|---|
| 1 | `0001-libcamera-camera_sensor_properties-Add-OmniVision-OV.patch` | Adds the OV08X40 to the sensor database: unit cell size, test patterns, exposure and gain delays of 2 frames (measured on the sensor). Without it, the gain lands one frame late. | `57985b3fde8cb868971f4aca7fbedcac8bcdea2e190d2ab1a4914161b9261c26` |
| 2 | `0002-test-software_isp-Add-a-GPU-debayer-test-on-syntheti.patch` | Adds `softisp-gpu-debayer`, a test of the GPU path on synthetic frames, with no camera and no CameraManager. | `2f34bad36ee39c0fec44d1e60102c9455adea0b4e093b8dd29f9fca98548f140` |
| 3 | `0003-libcamera-software_isp-debayer_egl-Average-the-footp.patch` | Reduced outputs average every sensor pixel of their footprint, per Bayer colour. Fixes the colours on the image borders and the first pixels of each line of packed inputs. | `e473315c3089f344f61036a15a4c612829de8b01fbebaa1a991df02972591a5f` |
| 4 | `0004-libcamera-software_isp-debayer_egl-Average-even-bloc.patch` | Averages an even block of sensor pixels instead, so every output pixel gets the same number of samples of each colour. Removes a small level change with the phase. `LIBCAMERA_SOFTISP_REDUCTION` picks the variant; the default is `even-nearest`. | `ff6614fa552449941621f0f83d09db588b6d62a3339f255553737f4ddb417a1a` |
| 5 | `0005-libcamera-software_isp-debayer_egl-Centre-the-croppe.patch` | Reads the area of the output's aspect ratio at the centre of the sensor, and gives that area to the statistics. | `34d526fbe547eaf5e4175067605728588fddb5c73d40bbfe48e851dcbb081645` |
| 6 | `0006-test-software_isp-Check-the-read-area-and-the-statis.patch` | The test checks the read area, the centre and the statistics window. | `be6461eca6369375e1db15d48844bbae28f49d37354c04ac210f3e8d9c91f9e7` |
| 7 | `0007-libcamera-software_isp-debayer_egl-Add-an-optional-d.patch` | An optional denoise pass after the debayer: 5x5 binomial filter on colour, 5x5 bilateral filter on luma. Off by default; `LIBCAMERA_SOFTISP_DENOISE=1` turns it on. | `373df52a50f423f54e75490ec5de672eb9e70a69fa79fe0662b11612fc35fe47` |
| 8 | `0008-libcamera-software_isp-Add-an-optional-temporal-deno.patch` | An optional temporal denoise pass after the debayer, before the denoise pass of patch 7. Each output pixel averages its last frames while it does not move, and restarts from the current frame when it moves. Motion is judged against a noise model built from the analogue gain, white balance, samples per pixel, colour matrix, contrast and gamma. Off by default; `LIBCAMERA_SOFTISP_TEMPORAL=t1`, `t2` or `t3` turns it on. | `394b58970d8ab0d893519da98f8940a297c956c1b6886e803b6a8f070e30d1aa` |
| 9 | `0009-libcamera-software_isp-Read-the-ISP-settings-file-at.patch` | Reads the ISP settings (reduction, spatial denoise, temporal denoise) from `/usr/share/hyprnux/camera/software-isp.conf` at each stream configuration, so that a new version of that file (from `hyprnux-camera-tuning`) takes effect the next time an application starts the camera, without a new login. A set `LIBCAMERA_SOFTISP_*` variable still comes first. A missing file, an unknown key or an unknown value never stops the camera: the setting falls back to the default, with a warning. An unknown `LIBCAMERA_SOFTISP_REDUCTION` no longer stops it either. One `ISP settings:` line per configuration says which value came from where. Adds `softisp-settings`, a test of the reader without the library. | `60bce515daa440f593d970978c2ed1781a5fa43a22b0d00bdb7f58be16976da2` |
| 10 | `0010-libcamera-pipeline-simple-Publish-FrameDurationLimit.patch` | The simple pipeline publishes `FrameDurationLimits`, computed from the sensor as the rkisp1 and ipu3 IPA modules do: (output height + vertical blanking) × (output width + horizontal blanking) / pixel rate, all read from the sensor driver; no frame rate is written in the code. Computed when the camera is created, and again at each `configure()` for the configured mode. Each completed request reports `FrameDuration` and `FrameDurationLimits`. Without sensor timings, the control is not published, as before. | `ae9b840c5373c04a7d7c4404048346f97958a956176b85a6e279023e893066fb` |
| 11 | `0011-libcamera-pipeline-simple-Read-a-floor-of-the-proces.patch` | Adds the `min-size` key to the settings file of patch 9 (`<width>x<height>`, 1 to 16384 each, or `off`; `LIBCAMERA_SOFTISP_MIN_SIZE` comes first). Each time the simple pipeline generates a configuration with a processed stream and the software ISP, it raises the smallest processed size to that floor: smaller sizes are not offered, a smaller request is adjusted up to the floor, at least one size always stays, the default (largest) size does not change. Without the key, or with `off`, the sizes are exactly those of patch 9. The reader now builds with the software ISP even without the GPU path, and `softisp-settings` gains the cases of `min-size`. | `df0bd00c162187b0a329ac189bd2283f794de3c06b9bb90156ea2ed87baaabf4` |

Measured on the real OV08X40 with patches 1 to 7: the 640x480 output reads
from column 476 instead of 0 (centred); with the denoise pass, the noise
drops to 0.58 to 0.75 of its level without it, depending on the size and the
colour; the GPU cost of the pass is lost in the measure noise. When the
denoise pass is off (the default), its code does not run.

The three variants of patch 8:

- `t1`, soft: 2 frames.
- `t2`, strong: up to 8 frames.
- `t3`, soft with care of the blacks: 2 frames in good light, up to 5 as the
  expected noise grows, and blinking pixels limited.

The history restarts at each start of the stream, and so at each change of
size. The IPA passes the analogue gain in the debayer parameters
(`DebayerParams::again`). When the pass is off (the default), its code does
not run.

The settings file of patch 9 belongs to `hyprnux-camera-tuning`; this
package only reads it. For each setting, the first that fits wins: a
`LIBCAMERA_SOFTISP_*` variable with a known value, then the last valid line
of the file, then the default (`even-nearest`, no spatial denoise, no
temporal denoise, no size floor). Without the file, the library keeps its
defaults and logs `file … not found`. Only the GPU path reads the reduction
and the two denoise passes (`debayer_egl.cpp`); the CPU fallback ignores
them, as it ignored the variables. The size floor of patch 11 is read by
the simple pipeline, with the CPU and the GPU paths alike. The IPA tuning
file (`ov08x40.yaml`) is still read once, when WirePlumber creates the
camera: a change of that file still takes effect at the next login session.

Patches 10 and 11 work on the simple pipeline, not on the shader:

- Patch 10 serves the applications that read `FrameDurationLimits`: `cam`,
  GStreamer's `libcamerasrc` and the V4L2 compatibility layer
  (`libcamerify`). The libcamera plugin of PipeWire 1.6.11 reads no frame
  duration at all: the PipeWire node still announces no frame rate.
- Patch 11 reads the floor each time a configuration is generated. The
  PipeWire plugin generates its configuration once, when WirePlumber
  creates the camera node: a new floor reaches the PipeWire node at the
  next start of WirePlumber, not at the next start of the camera.
  `hyprnux-camera-tuning` ships `min-size = 1280x720`.

### Proof of patches 8 to 11

- **Bench on synthetic frames** (patch 8 alone, noise model fitted to the
  OV08X40 measured in very low light): on a still scene, the noise from
  frame to frame drops to 0.578 (`t1`), 0.261 (`t2`) and 0.334 (`t3`) of
  its level without the pass. A faint edge that moves in very low light
  leaves a trail of 4 px (`t1`), 8 px (`t3`) and 25 px (`t2`).
- **GPU benches** of the library with patches 1 to 9, on two synthetic
  frames of a flat scene, Mesa's EGL (2026-11-16): in 1080p, `even-ceil`
  brings the noise from 11.200 / 4.659 / 11.810 (R / G / B, 8-bit levels,
  default `even-nearest`) to 5.511 / 2.339 / 5.799; the spatial denoise
  pass of patch 7 to 0.522 / 0.589 / 0.521 of that. Two frames are too few
  for the temporal pass (0.985 / 0.983 / 0.985 with `t1`): this bench does
  not rank the variants. GPU time in 1080p: 3874.0 µs without the temporal
  pass, 4991.0 µs with `t3` (+1.12 ms).
- **Night measure on the real camera** (OV08X40, colour camera only, ten
  starts of the camera in a row, 2026-11-16, a dark scene: mean level 4.7
  to 9.6 of 255, exposure and gain at the maximum of the AGC). Noise from
  frame to frame of the green channel, mean of the image, 8-bit levels:
  2x2 block (`even-nearest`) 11.105; 4x4 block (`even-ceil`) 9.091;
  `even-ceil` with `t1` 5.006, with `t2` 2.220, with `t3` 3.152, with `t3`
  and the spatial denoise pass 1.764; 2x2 block again at the end, 11.161.
  So `t3` leaves 0.347 of the noise of the 4x4 block alone, `t1` 0.551,
  `t2` 0.244. Only the green channel compares from one start to the next:
  the white balance of this dark scene set the red and blue gains near 0
  in most starts. These ratios hold for a dark scene; they do not carry
  over to a bright one. Detail, trail and GPU cost on the real camera are
  not judged yet. Frames received: 28.30 to 28.60 per second, none lost by
  the camera.
- **Package build with check()**, `20261116-1` (patches 1 to 9): 407 of
  407 build steps; `check()` ran exactly two tests,
  `libcamera:softisp-settings` OK and `libcamera:softisp-gpu-debayer` OK
  (16.36 s), `Ok: 2`, `Fail: 0`, nothing skipped. Before that, the private
  build of the same sources with `-Werror` and `-flto=auto`: 270 of 270
  compile commands, 80 tests in `meson test --list`, `softisp-settings` 78
  checks ok, `softisp-gpu-debayer` 54 PASS with Mesa's EGL.
- **Patches 10 and 11**, not built yet: the files they touch passed
  `c++ -fsyntax-only -Werror` with the flags of that private build.
  `softisp-settings` gains the cases 13a to 19e (`min-size` in the file
  and the variable, values that are not sizes, the step grid, the edges of
  the range, a floor larger than every size); the build of `20261116-2`
  runs them in `check()`. The sensor delivers a frame every 35.0 ms
  (28.57 per second), measured before patch 10. Still to prove on the
  built and installed package: `FrameDurationLimits` in
  `cam -c <id> --list-controls`, the sizes from 1280x720 up, a request for
  640x480 adjusted to 1280x720, then Chrome at 1280x720 by default and a
  `pipewiresrc` stream.

No public header changes. The library keeps its soname (`libcamera.so.0.7`,
`libcamera-base.so.0.7`): applications built against Arch's libcamera run on
this one unchanged (see « Check »).

The patches were written by an AI agent. libcamera does not accept AI-written
code upstream (patchwork 28765), so this series stays in Hyprnux.

## Sources

| Source | Where | Checksums |
|---|---|---|
| libcamera | `git+https://git.libcamera.org/libcamera/libcamera.git#tag=v0.7.2` (the server redirects to `gitlab.freedesktop.org/camera/libcamera.git`) | Arch's: sha512 `a5656356…a144a2ddcd`, b2 `1dbd3f78…220e70f3d5` (full values in the PKGBUILD) |
| `libcamera-fix-python3.14-macro-redefinition.patch` | Arch's package repository, tag `0.7.2-4`, commit `ae31dca61cfa72046048bd85923d78c231d3ac11` | Arch's: sha512 `8b54cbdf…eefc88fb19f`, b2 `4a0e24fe…a1c0d6c2`; sha256 `2eb9407d11ea073e3c392bbb584b75803ce1b2a3d73afaefda5c1fa799c151ad` |
| Patches 1 to 7 above | `git format-patch v0.7.2..` of the Hyprnux libcamera branch (head `4b6f6a34a2cb5baf1f4a82cee1449324190757d1`) | sha256 in the table above; sha512 and b2 in the PKGBUILD |
| Patches 8 and 9 above | Written for Hyprnux in a private copy of that branch, 8 on top of 1 to 7, 9 on top of 1 to 8; not yet commits of the branch (their `From` line carries no commit) | sha256 in the table above; sha512 and b2 in the PKGBUILD |
| Patches 10 and 11 above | Written for Hyprnux in a private copy of that branch, 10 on top of 1 to 9, 11 on top of 1 to 10; not yet commits of the branch | sha256 in the table above; sha512 and b2 in the PKGBUILD |
| PipeWire 1.6.11, `spa/plugins/libcamera/libcamera-source.cpp` | The libcamera plugin of PipeWire (`pipewire-libcamera`), read at tag `1.6.11`: `Size wanted = Size(640, 480);` puts the size closest to 640x480 first; no frame duration is read | Read only, nothing taken from it |
| libcamera 0.7.2, `src/ipa/rkisp1/rkisp1.cpp`, `src/ipa/ipu3/ipu3.cpp` | How those IPA modules compute the frame duration from the sensor timings; patch 10 does the same in the simple pipeline | Same tag as libcamera above |

The PKGBUILD itself starts from Arch's PKGBUILD at that same tag and commit.
Arch's patch only touches the Python bindings, which are not built here; it
is kept so that the source list stays Arch's.

## Changes from Arch's PKGBUILD

Every change is marked `Hyprnux:` in the PKGBUILD. `diff -u` against Arch's
file shows them all.

- **Guard.** The PKGBUILD starts with the « build from a commit » guard of
  every Hyprnux package: it refuses to be read inside a git checkout, so it
  is built from an export of one commit (Hyprnux's packaging tooling, not part of this repository).
- **Names and version.** `pkgname=hyprnux-camera`, one package with one
  `package()`. `pkgver` is the build date and `pkgrel` counts the releases
  of one day: `20261115-2` was the first library, above the settings
  package `hyprnux-camera` `20261115-1`; `20261116-1` adds patches 8 and 9;
  `20261116-2` adds patches 10 and 11.
  libcamera's version is
  `_lcver=0.7.2`, used where Arch uses `$pkgver`: the git tag, `provides`
  and `.tarball-version`. Maintainer Hyprnux Team, with Arch's maintainers
  kept in a comment. The upstream checkout keeps its name
  (`_srcname=libcamera`), where Arch used `$pkgbase`.
- **depends and license.** Those of Arch's `libcamera`, `libcamera-ipa` and
  `libcamera-tools` together, without the split packages themselves,
  without `qt6-base` (qcam) and without `gtest` (lc-compliance).
- **provides.** `libcamera`, `libcamera-ipa` and `libcamera-tools` at
  `$_lcver`, and Arch's `libcamera.so` and `libcamera-base.so`, so
  `pipewire-libcamera` (which depends on `libcamera` and
  `libcamera.so=0.7-64`) stays satisfied. Not `gst-plugin-libcamera`: the
  plugin is not shipped, so providing its name would wrongly satisfy what
  depends on it.
- **conflicts.** `libcamera`, `libcamera-ipa`, `libcamera-tools` and
  `gst-plugin-libcamera`, so that installing this package removes the split
  packages, Arch's or any other build that provides those names. An
  installed GStreamer plugin is built against another build and depends on
  the earlier library package by its name: pacman must offer to remove it.
- **No replaces.** No `replaces=()`. Arch's `libcamera-tools` replaces its
  old `libcamera-tests`; that line is dropped too.
- **Patches.** `prepare()` applies Arch's patch, then the eleven patches in
  order with `patch -Np1`. The first one that fails stops the build.
- **Parts off.** `-D documentation=disabled`, `-D pycamera=disabled`,
  `-D qcam=disabled`, `-D lc-compliance=disabled` and
  `-D gstreamer=disabled`. Their build dependencies leave `makedepends`:
  doxygen, graphviz, python-sphinx, python-sphinx-book-theme,
  python-sphinxcontrib-doxylink, texlive-core (documentation), pybind11
  (Python), qt6-base and qt6-tools (qcam), gtest (lc-compliance), glib2 and
  gst-plugins-base (GStreamer). `package()` stops the build if `qcam`,
  `lc-compliance`, the GStreamer plugin, the documentation or the Python
  bindings show up. Every other option is Arch's: `arch-meson`,
  `-D v4l2=enabled`, `-D tracing=disabled`, `-D test=true`, and meson's
  default pipelines and IPA modules. So the build keeps the ipu3, simple,
  uvcvideo (USB webcams), virtual and vimc pipelines, and the ipu3, simple
  and vimc IPA modules, as Arch does.
- **Signed files and strip.** `meson install` signs the IPA modules
  (`src/ipa/ipa-sign-install.sh`). Arch's `libcamera-ipa` has
  `options=(!strip)` so that makepkg does not change the signed files, then
  strips and signs `usr/lib/libcamera/*.so` (`v4l2-compat.so`) by hand;
  `package()` keeps that step. A single package keeps makepkg's strip, and
  the `-debug` package, for everything else: makepkg strips only the files
  the owner can write (`find -perm -u+w` in
  `/usr/share/makepkg/tidy/50-strip.sh`), so `package()` removes the write
  bit of the signed files (mode 0555). The IPA modules stay unstripped, as
  in Arch's `libcamera-ipa`. Before that, `package()` checks each module's
  signature with upstream's `ipa_verify` (built, not installed) and writes
  the sha256 of the signed files to `src/signed-files.sha256`, to compare
  with the built package.
- **Version string.** `.tarball-version` holds `0.7.2+hyprnux20261116.2`
  (`$_lcver+hyprnux$pkgver.$pkgrel`) instead of `0.7.2`. libcamera reports
  it (`v0.7.2+hyprnux20261116.2`). meson.build keeps only what comes before
  the `+` for the version and the soname:

  ```
  libcamera_version = libcamera_git_version.split('+')[0]
  ```

  So the version stays 0.7.2, `libcamera.pc` says 0.7.2, and the soname
  stays 0.7.
- **Resumable build.** `build()` runs `arch-meson` only when `build/` does
  not exist yet, then `meson compile`. `makepkg -e` then resumes a build
  that was cut short instead of failing on an existing build folder.
- **check() runs a closed list of tests.** Arch's `check()` left some tests
  out by the third field of `meson test --list`. With meson 1.12 that field
  is `libcamera:<name>`, so it left nothing out: a build with check would
  run the tests that open the cameras of the machine that builds
  (`v4l2_compat_test`, the `camera`, `media_device` and `v4l2_*` suites).
  Ours names the tests it runs, and runs only those:
  `libcamera:softisp-settings` (the ISP settings file, built without the
  library) and `libcamera:softisp-gpu-debayer` (the GPU path on synthetic
  frames; it opens only the GPU's render node). Before any test runs, each
  name must be on exactly one line of `meson test --list`, compared as a
  whole line: a missing or doubled name stops the build with an error, and
  no test runs. A closed list, because a test that opens a camera must
  never run by default, and a list by exclusion lets every new or renamed
  test through. The GPU test runs with Mesa's EGL
  (`__EGL_VENDOR_LIBRARY_FILENAMES`), as the camera stack does; without
  EGL, a render node or GBM it returns 77, which meson counts as skipped.

  To add a test: read its source and its `test()` line in `meson.build`;
  it must open no camera, no `/dev/video*` or `/dev/media*` node, and need
  no hardware. Add `libcamera:<name>` to `_tests` in `check()`, build once
  with check, and see in the log that meson runs the names of the list and
  nothing else.

makepkg also makes `hyprnux-camera-debug` when `debug` is on in
makepkg.conf (Arch's default), as Arch does for `libcamera-debug`.

## Build

From a commit, with the settings package:

```bash
makepkg   # in an export of hyprnux-camera, then of hyprnux-camera-tuning, each with its recipe (hyprnux-packages) in it, never in a git checkout
```

makepkg clones libcamera at tag `v0.7.2`; that is the only download. A
`SRCDEST` that already holds the clone saves it. `check()` runs: its two
tests open no camera (see « Changes from Arch's PKGBUILD »), and the GPU
test needs a render node and Mesa's EGL. `hyprnux-camera-tuning` depends on
`hyprnux-camera>=20261116-2`: on a machine that has an older library,
makepkg builds it only with `--nodeps` (it checks the dependencies, it
installs nothing).

## Check

All checks run without a camera and without installing anything. Extract
the package into an empty folder first:

```bash
mkdir -p x/lib && bsdtar -xf hyprnux-camera-20261116-2-x86_64.pkg.tar.zst -C x/lib
```

1. **Same files as Arch.** The file list of the package equals the union of
   `pacman -Ql` of Arch's `libcamera`, `libcamera-ipa` and
   `libcamera-tools`, minus `/usr/bin/qcam` and `/usr/bin/lc-compliance`
   (license folder names aside). No `libgstlibcamera.so`, and no file under
   `/etc`: those are `hyprnux-camera-tuning`'s.
2. **Soname and pipelines.** `readelf -d x/lib/usr/lib/libcamera.so.0.7.2`
   gives `SONAME libcamera.so.0.7` (and `libcamera-base.so.0.7` for the base
   library). `strings` on the library lists the factories of the ipu3,
   simple, uvcvideo, virtual and vimc pipelines.
3. **IPA modules.** `ipa_ipu3.so`, `ipa_soft_simple.so` and `ipa_vimc.so`
   each have a `.sign` of 256 bytes; the three proxies and `v4l2-compat.so`
   are there. The build log shows `IPA module signature is valid` three
   times, and the sha256 of each signed file in the package equals its line
   in `src/signed-files.sha256` (makepkg's strip left them alone).
4. **Symbols.** No name that Arch's library exports may be missing:

   ```bash
   for l in libcamera libcamera-base; do
     nm -D --defined-only /usr/lib/$l.so.0.7.2 | awk '{print $NF}' | sort -u > arch-$l
     nm -D --defined-only x/lib/usr/lib/$l.so.0.7.2 | awk '{print $NF}' | sort -u > ours-$l
     comm -23 arch-$l ours-$l   # must print nothing
   done
   ```

   Measured on the same library sources and options, with patches 1 to 7:
   0 missing. Two new names, both from patch 7:
   `DebayerEGL::denoiseGPU(eGLImage&)` and `DebayerEGL::initDenoise()`.
   Not measured yet with patches 8 to 11.
5. **Consumers.** Every installed file that links `libcamera.so.0.7` or
   `libcamera-base.so.0.7` (`readelf -d`, `NEEDED`) must find each symbol it
   imports from Arch's libcamera in this build (`nm -D --undefined-only`,
   then `comm` against the names of step 4). Measured: 12 files,
   `pipewire-libcamera` first (51 symbols), 583 symbols in all, 0 missing.
   So `pipewire-libcamera` does not need a rebuild.
6. **GPU test.** From the build folder, with Mesa's EGL:

   ```bash
   cd src/build/test/software_isp
   MESA_SHADER_CACHE_DISABLE=true LIBCAMERA_LOG_LEVELS='*:WARN' \
   __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
     ./softisp-gpu-debayer --check --reduction even-ceil --warmup 5
   ```

   It opens no camera. Expect `RESULT: PASS` with 54 PASS and 0 FAIL for
   each of `footprint`, `even-nearest` and `even-ceil`. With
   `LD_LIBRARY_PATH` set to the extracted `usr/lib`, it runs the packaged
   library: same 54 PASS. `--out DIR` writes the outputs; with
   `LIBCAMERA_SOFTISP_DENOISE=1`, they match a CPU model of the denoise
   filter within one level.
7. **Settings test.** `meson test -C src/build libcamera:softisp-settings`
   tests the reader of patch 9 on its own (no library, no camera): 78
   checks ok in the private build of patches 1 to 9. Patch 11 adds the
   `min-size` cases to the same test; their count is not measured yet.
   `check()` runs this test and the GPU test of step 6, and only those two:
   its log shows `Ok: 2` and `Fail: 0`.
8. **Frame rate and size floor.** Patches 10 and 11 can only be seen with
   the camera: `cam -c <id> --list-controls` (`<id>` as `cam -l` shows
   it) with the extracted library lists `FrameDurationLimits` for the
   built-in camera (35.0 ms, 28.57 frames/s
   on the OV08X40 sensor mode), and with `min-size = 1280x720` in the
   settings file no size under 1280x720 is offered. Not measured yet.

## Open decision

Whether this package takes the place of Arch's libcamera on its own
(`replaces=()`) is not decided.

- Without `replaces`, which is this PKGBUILD: `pacman -Syu` keeps Arch's
  libcamera. Installing `hyprnux-camera` makes pacman offer to remove the
  split packages (`conflicts`). Answer yes to each. Arch's `libcamera-ipa`
  cannot stay next to this library: its modules are signed with Arch's build
  key, so this `libcamera.so` would run them in a separate process, at the
  cost of one IPC round trip per frame.
- With `replaces`: every `pacman -Syu` from a Hyprnux repository would offer
  the swap.

## When to drop it

- When Arch's `libcamera` holds the GPU debayer fixes: averaged reduction,
  centred read area, denoise. Check each patch against the version Arch
  ships (it no longer applies, or its change is already in the sources);
  patch 1 (the OV08X40 in the sensor database) counts too.
- Patch 8, when Arch's libcamera brings a temporal denoise of its own in
  the software ISP (patch 8 no longer applies, or its change is already in
  the sources), or when `hyprnux-camera-tuning` has kept `temporal = off`
  through a release with no plan to turn it on: the pass then never runs.
- Patch 9, when Arch's libcamera reads the software ISP settings again at
  each configuration from a file of its own, or when the software ISP
  settings no longer change between releases. Check: `journalctl --user -b
  -o cat -u wireplumber | grep 'ISP settings'` names the source of each
  setting.
- Patch 10, when Arch's libcamera publishes `FrameDurationLimits` for the
  simple pipeline (patch 10 no longer applies, or its change is already in
  the sources). Check: `cam -c <id> --list-controls` lists the control
  without the patch.
- Patch 11, when the applications that use the camera ask for their size
  (PipeWire's libcamera plugin picks the size closest to 640x480 in 1.6.11),
  or when Arch's libcamera has its own way to hide small processed sizes.
  Before that, `min-size = off` in the settings file turns it off without a
  rebuild.
- No calendar date: these patches end with the upstream equivalent, or at
  the move to libcamera 0.8 at the latest (port them or drop them).
- When Arch's libcamera moves to 0.8: Arch's `pipewire-libcamera` then
  needs `libcamera.so=0.8`, which this package does not provide. Port the
  series to 0.8 first, or drop this package.

Dropping it: `sudo pacman -S libcamera libcamera-ipa libcamera-tools`
brings Arch's packages back (pacman offers to remove `hyprnux-camera`; its
`provides` keep `hyprnux-camera-tuning`'s dependency satisfied only while it
is installed, so `hyprnux-camera-tuning` then needs a release that depends on
`libcamera` again). Add `gst-plugin-libcamera` if a GStreamer application
needs `libcamerasrc`.
