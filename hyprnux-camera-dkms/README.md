---
title: "hyprnux-camera-dkms"
audience: contributor
---

# hyprnux-camera-dkms

Laptop camera drivers of Linux 7.3.4 with Hyprnux fixes, rebuilt by DKMS
from one source tree, one folder per driver. Today they serve the OV08X40
laptop camera when it sits behind an Intel CVS chip (IPU6 or IPU7 camera;
the CVS bridge shows in `lsusb` as `06cb:0701`):

- `drivers/ov08x40/`: the OV08X40 sensor driver (`ov08x40`) of Linux 7.3.4,
  with five patches:
  - `0001-ov08x40-drop-2-lane-1928x1088.patch` removes the 2-lane 1928x1088
    binned mode, which gives broken frames when the sensor sits behind the
    Intel CVS bridge;
  - `0002-ov08x40-implement-get-selection.patch` is the upstream
    `get_selection` patch (v2), adapted to 7.3.4: libcamera reads the pixel
    array and each mode's crop from the driver instead of guessing them;
  - `0004-ov08x40-exposure-max-and-pixel-rate.patch` gives the exposure
    maximum in lines, not in half lines, and each mode's pixel rate from its
    own line time: the auto exposure no longer stalls in a dead upper half,
    and frame and exposure times are right on the 2-lane module;
  - `0005-ov08x40-drop-unused-1928x1088-register-list.patch` removes the
    register list that `0001` leaves unused;
  - `0006-ov08x40-client-info-for-7-4.patch` takes the `client_info`
    argument that Linux 7.4 adds to the pad operations, under a
    `LINUX_VERSION_CODE` guard: the 7.3 path is unchanged;
- `drivers/intel_cvs/`: the Intel CVS camera bridge driver (`intel_cvs`) of
  Linux 7.3.4, with two patches:
  - `0003-intel-cvs-cvs-firmware-drives-privacy-led.patch`: on the Synaptics
    CVS bridge (`06cb:0701`), the CVS firmware drives the camera privacy LED
    again, so the LED is on while the camera streams;
  - `0007-intel-cvs-client-info-for-7-4.patch` takes the same `client_info`
    argument in `cvs_csi_set_fmt`, under the same guard.

It depends on `dkms` and `linux-headers`. Up to pkgrel 2 it also
depended on [`hyprnux-camera-tuning`](../hyprnux-camera-tuning/README.md),
which brought `hyprnux-camera`, a patched libcamera (since removed). The drivers serve whichever camera service reads the sensor:
the Hyprnux camera stack (`hyprnux-camera-stack`), which the droplet
`camera-ov08x40-cvs` installs for this camera, or libcamera on the IPU6
machines that keep it. So no camera-side package is a dependency: the
droplet installs the service next to the drivers. `linux-headers` is one,
as for `hyprnux-camera-ir-dkms`: pacman's DKMS hook builds only for a
kernel whose headers are installed, and ends in success when it builds
nothing. These are the headers of Arch's `linux`; a machine that boots
another kernel needs that kernel's headers as well. The recipe lists
`linux-lts-headers` as an optional dependency only, for a machine that boots
`linux-lts`, so that it does not put LTS headers on a machine without that
kernel; `linux-zen` and the others, `linux-zen-headers` and so on.

## Why the drivers are a package of their own

The camera parts first came as three packages (`hyprnux-ov08x40-dkms`,
`hyprnux-intel-cvs-dkms`, `hyprnux-camera`), then as one package named after
the sensor, `hyprnux-camera-ov08x40`. They are generic packages now, with
no sensor in their names: `hyprnux-camera-tuning` (the defaults, one tuning file per sensor) and this
one (the fixed drivers, one folder per driver).

- A package named after one sensor means a new package for each camera. Here
  a new driver is a folder in `drivers/` (see « Add a driver »), and a new
  sensor a folder in `hyprnux-camera-tuning`'s `sensors/`. No new package.
- One DKMS source tree builds every driver: one `dkms status` line, one
  version to redo at each kernel series, one package to install or remove.
- The drivers and the defaults change at different times: a driver with each
  kernel series, a tuning file with a calibration. A sensor that the kernel
  drives well needs `hyprnux-camera-tuning` alone, so the defaults do not
  depend on this package. Up to pkgrel 2 this package depended on them (a
  fixed driver without its libcamera tuning gave libcamera's generic
  colors); from pkgrel 3 it does not, since the camera stack carries its own
  colour processing and the tuning package no longer holds libcamera files.
- A hardware droplet installs them only on the hardware they are made for:
  for the drivers of today, the Synaptics CVS bridge (USB `06cb:0701`) with an
  OV08X40 sensor behind it (see « On which machines »).

`replaces` and `conflicts` name `hyprnux-camera-ov08x40` and the two earlier
DKMS packages, `hyprnux-ov08x40-dkms` and `hyprnux-intel-cvs-dkms`, so pacman
swaps them for this one (see « Build, install, check »).

## What it installs

| Installed as | What it is |
|---|---|
| `/usr/src/hyprnux-camera-<pkgver>/` | The DKMS source tree: `dkms.conf`, `Kbuild` (the list of driver folders), and one folder per driver with its own `Kbuild`: `ov08x40/ov08x40.c`, `intel_cvs/core.c`, `intel_cvs/v4l2.c`, `intel_cvs/icvs.h` (patched as below) |
| `/usr/lib/modules/<kernel>/updates/dkms/ov08x40.ko.zst`, `intel_cvs.ko.zst` | Built by pacman's DKMS hook, not shipped in the package |

`dkms.conf` declares one DKMS package, `hyprnux-camera`, version `<pkgver>`,
with two modules: `ov08x40` (built in `ov08x40/`, destination
`/kernel/drivers/media/i2c`) and `intel_cvs` (built in `intel_cvs/`,
destination `/kernel/drivers/media/i2c/cvs`). The destinations are where the
kernel's own modules are: DKMS keeps those as the originals and puts them
back when this package goes.

### The DKMS name and version

pacman's DKMS hook finds a DKMS package by its folder,
`/usr/src/<name>-<version>/dkms.conf`, and splits the folder name at its last
dash. So the version has no dash: `pkgver` is the kernel tag, then the build
date, then `.N` for a second release on the same day
(`7.3.4.20261115.1`, then `7.3.4.20261115.2` for the release with `0004` and
`0005`), and `/usr/src/hyprnux-camera-7.3.4.20261115.2/` reads as
`hyprnux-camera`, version `7.3.4.20261115.2`. Each new release must sort
above the previous one (`vercmp`). `package()` writes `pkgver` into
`dkms.conf` and checks that it is there; it writes the kernel bound the same
way, from `kernel-series` (see « Kernel series »).

## The layout: one folder per driver

```
hyprnux-camera-dkms/
  PKGBUILD
  dkms.conf            PACKAGE_VERSION="@PKGVER@" and
                       BUILD_EXCLUSIVE_KERNEL="@KERNEL_SERIES_RE@", set by package()
  kernel-series        the kernel series built for, one per line
  hyprnux-camera-dkms.install
  Kbuild               obj-m += ov08x40/ intel_cvs/
  drivers/
    ov08x40/
      Kbuild           obj-m := ov08x40.o
      0001-ov08x40-drop-2-lane-1928x1088.patch
      0002-ov08x40-implement-get-selection.patch
      0004-ov08x40-exposure-max-and-pixel-rate.patch
      0005-ov08x40-drop-unused-1928x1088-register-list.patch
      0006-ov08x40-client-info-for-7-4.patch
    intel_cvs/
      Kbuild           obj-m := intel_cvs.o, intel_cvs-y := core.o v4l2.o
      0003-intel-cvs-cvs-firmware-drives-privacy-led.patch
      0007-intel-cvs-client-info-for-7-4.patch
```

`prepare()` first checks that the folders of `drivers/`, the folders that
`Kbuild` builds and the `BUILT_MODULE_LOCATION` lines of `dkms.conf` are the
same list: a driver added in one place only fails the build. Then it builds
`tree/`, the DKMS tree: each upstream file under its kernel name in its
driver's folder, the driver's `Kbuild`, then the driver's patches in name
order (`patch -p1`, the patches name `a/ov08x40.c` and `a/core.c`). It ends
with the sums of the patched files. `package()` installs `tree/` and
`dkms.conf` under `/usr/src/hyprnux-camera-<pkgver>/`.

A folder per driver keeps two drivers from clashing on a file name (`core.c`
is a common one), and gives `intel_cvs` the `srcversion` of the kernel tree
for the same source (see « Proof: srcversion »).

## The sensor driver: `ov08x40`

### Why

Measured on Linux 7.2.15 and 7.3.4, on raw frames of a 2-lane OV08X40
behind a CVS chip (statistics only, no picture kept):

| Mode | Frames |
|---|---|
| 1928x1088, 2 lanes, 2x2 binned | top and bottom halves alike, odd lines wrong, about 1390 pixels above 1023 (10-bit) in every frame, 3.59 frames/s |
| 3856x2176, 2 lanes, full size | 0 bad pixels, 28.6 frames/s |

libcamera 0.7.2 picks the smallest sensor mode that covers a request, so
every application asking for 1920x1080 or less (browsers, video calls) got
the broken mode: a doubled, noisy picture, and frames bad enough to crash
the software ISP. Without that mode, every size comes from 3856x2176, scaled
down on the GPU. Measured on the same machine with this driver: a 1920x1080
or 3840x2160 request gets 3856x2176 at 28.57 frames/s, 0 frames lost over
1400, with the software ISP on the Intel GPU (9.2 % of one CPU core, 5.3 % of
the GPU).

Why the binned mode breaks, as the upstream discussion of the patch reports
it: the CVS chip decodes and repacks the sensor's MIPI stream and handles
only 3856x2176 linear and 1928x1088 in sHDR; the driver programs 1928x1088
as linear, and Linux has no sHDR support for this sensor. It is a limit of
the CVS chip and its firmware, not a faulty sensor. The media maintainer
would rather have the CVS driver refuse the other sizes; no driver does
that, so the mode is dropped here. On boards without a CVS chip the binned
mode works, and this driver is not needed there.

### Selection rectangles (`0002`)

Without `get_selection`, libcamera writes this at every camera open:

```
Unable to get rectangle 0 on pad 0/0: Inappropriate ioctl for device
Unable to get rectangle 1 on pad 0/0: Inappropriate ioctl for device
Unable to get rectangle 2 on pad 0/0: Inappropriate ioctl for device
PixelArraySize property has been defaulted to 3856x2176
The sensor kernel driver needs to be fixed
```

With `0002`, the driver answers every selection target (targets 0 to 3 are
CROP, CROP_DEFAULT, CROP_BOUNDS and NATIVE_SIZE):

| Target | Rectangle (left, top, width x height) |
|---|---|
| `NATIVE_SIZE`, `CROP_BOUNDS` | (0, 0) 3872x2432 |
| `CROP_DEFAULT` | (0, 0) 3872x2432 |
| `CROP`, 3856x2176 mode (2 or 4 lanes) | (0, 112) 3872x2208 |
| `CROP`, 3856x2416 and 1928x1208 modes (4 lanes) | (0, 0) 3872x2432 |

The 2-lane modes left are 3856x2176 only; the 4-lane modes are unchanged.
`0002` applies after `0001`; its header says what changed from v2.

### Exposure maximum and pixel rate (`0004`)

#### What went wrong

Measured on the 2-lane module in 3856x2176, on raw frames (statistics only,
no picture kept): an exposure step from 4992 to 2496 lines changed the raw
signal by less than 1 % (ratio 0.99), while an analogue gain step of one
half halved it. So the auto exposure moved the gain alone: a dark, noisy
picture even with light in the room. Frames came 35.0 ms apart, not the
33.3 ms of 30 frames/s that the driver reports.

#### Cause

The sensor counts the line length, HTS, in periods of its clock, SCLK
(96 MHz). Its VTS (frame length) and exposure registers count periods of
HTS / SCLK. In the modes with `exposure_shift` = 1 (the full-size modes), a
line lasts two such periods, and the driver's vertical blanking and exposure
controls count lines:

- vertical blanking writes `VTS = (height + vblank) << exposure_shift`;
- exposure writes `(exposure << exposure_shift) - exposure_margin`.

Two values the driver gives userspace do not follow that unit:

- **The exposure maximum.** When the vertical blanking changes, the driver
  sets the maximum to `((height + vblank) << exposure_shift) - margin`: the
  frame length in register units (half lines), while the control counts
  lines. At the default vertical blanking of the 3856x2176 modes that is
  4992 lines for a frame of 2500 lines. Every exposure above 2496 asks for
  more than the frame and gives the image of 2496: the upper half of the
  range does nothing, and the auto exposure stalls there. At probe the
  driver sets yet another value, `vts_def - margin` = 2492.
- **The pixel rate.** Userspace computes the line time as
  `(width + hblank) / pixel_rate`, that is `llp / pixel_rate`. The driver
  derives the pixel rate from the link frequency, always for four lanes:
  320 MHz at 400 MHz, and 599.2 MHz at 749 MHz, which the control range
  clamps to 320 MHz. The 2-lane 3856x2176 mode runs at 749 MHz with an HTS
  of 0x2a0 (672), not 0x280: its line lasts 2 x 672 / 96 MHz = 14.0 us, but
  userspace reads 4266 / 320 MHz = 13.33 us. Frame and exposure times come
  out 5 % short.

#### The fix

`0004` computes the maximum in lines, at probe and at each vertical blanking
change, with the mode's margin in register units:

```
exposure_max = (((height + vblank) << exposure_shift) - margin) >> exposure_shift
```

and gives each mode the pixel rate of its own line time, from a new `hts`
field that holds the HTS its register list programs (0x380c-0x380d):

```
pixel_rate = llp * SCLK / (HTS << exposure_shift)
```

| Mode | `llp` | HTS | `exposure_shift` | Pixel rate before | Pixel rate with `0004` | Line time |
|---|---|---|---|---|---|---|
| 3856x2416, 4 lanes | 4266 | 0x280 | 1 | 320000000 | 319950000 | 13.33 us |
| 3856x2176, 4 lanes | 4266 | 0x280 | 1 | 320000000 | 319950000 | 13.33 us |
| 1928x1208, 4 lanes | 2400 | 0x2d0 | 0 | 320000000 | 320000000 | 7.5 us |
| 3856x2176, 2 lanes | 4266 | 0x2a0 | 1 | 320000000 (599.2 MHz clamped) | 304714285 | 14.0 us |

| Mode, default vertical blanking | Exposure maximum before | With `0004` |
|---|---|---|
| 3856x2176 and 3856x2416 (frame of 2500 lines) | 4992 after a vertical blanking change, 2492 at probe | 2496 (register 4984, VTS 5000) |
| 1928x1208 | 4442 after a vertical blanking change (no shift in this mode) | 4442 |

The 4-lane full-size modes move by 0.016 % (`llp` 0x10aa is 4266.67 rounded
down). The link frequency control does not change: the CVS bridge driver
reads it (`v4l2_get_link_freq()`), not the pixel rate. On the 2-lane module libcamera
then sees frames of 35.0 ms and an exposure maximum of 2496 lines
(34.9 ms), the real ones. The patch header has the full reasoning.

#### Check it

With the camera streaming in 3856x2176, on the sensor's sub-device (the one
`media-ctl -p` names `ov08x40`):

```bash
v4l2-ctl -d /dev/v4l-subdevN --list-ctrls | grep -E '^ *(exposure|pixel_rate) '
```

Expect `exposure` with `max=2496`, and `pixel_rate` with `value=304714285`
on a 2-lane module (`319950000` on a 4-lane one). Without `0004`: `max=4992`
(or 2492 just after the driver loads) and `value=320000000`. Then an
exposure step from 2496 to 1248 lines should halve the raw signal, as an
analogue gain step of one half does.

### Unused register list (`0005`)

`0001` removes the 2-lane 1928x1088 mode from `supported_modes[]` but leaves
its register list, `mode_1928x1088_regs_1500mbps[]`, which a `W=1` build
reports as « defined but not used ». `0005` removes the list; no code
changes. It belongs with `0001` and comes out with it.

The four patches build with `W=1` against 7.3.4-arch1-1 with no warning,
and `checkpatch.pl --strict` finds nothing in the patched file; on the
patches it reports only the missing `Signed-off-by` line, as for `0001` and
`0002`.

## The bridge driver: `intel_cvs`

### Why

With the kernel's own `intel_cvs`, the privacy LED stays off while the camera
streams.

`intel_cvs` reads the bridge's vendor and product IDs and applies the quirks
of its table. For `06cb:0701` the kernel journal says:

```
Quirks: 0x7a (VID:0x06cb PID:0x0701)
```

0x7a is `ICVS_SKIP_FW_RESET`, `ICVS_FW_BUF_SIZE_256`,
`ICVS_FW_HEADER_SIZE_256`, `ICVS_HOST_SENSOR_PWR_CTRL` and
`ICVS_HOST_PRIV_CTRL`. When the driver probes, and at each system resume, it
sends `SET_DEV_HOST_ID` (0x0805) to the CVS firmware. `ICVS_HOST_PRIV_CTRL`
sets bit 30 of it, which `icvs.h` documents as « Host owns privacy LED
gating ». No host code drives that LED, though: `intel_cvs` has no LED code,
and no privacy LED is registered for the camera sensor (`/sys/class/leds` has
none), so the V4L2 core has nothing to turn on when a stream starts. The
firmware leaves the LED to the host, and nobody turns it on.

Intel's own CVS driver made this change for the same bug:

- commit [fc4981411e140674b016a3d7dc062434848f5311](https://github.com/intel/vision-drivers/commit/fc4981411e140674b016a3d7dc062434848f5311)
  of `intel/vision-drivers`, « Change privacy LED bit (#105) », message
  « Privacy LED to be controlled by CV FW »: `privacy_led_host = 1` becomes
  `privacy_led_host = 0`, for every CVS chip;
- [Launchpad bug 2106807](https://bugs.launchpad.net/bugs/2106807):
  « Privacy LED off all the time. » and « With CVS firmware >= version
  132.39.66.9(0x84.0x27.0x42.0x9), SET_HOST_IDENTIFIER was added. »

The same bug says that an older CVS firmware answers that command with an
error. `intel_cvs` 7.3.4 then fails to probe (« configure dev caps failed »),
with or without this patch: the patch changes one bit of the command, not
whether it is sent.

### The patch (`0003`)

`0003` removes `ICVS_HOST_PRIV_CTRL`, and only it, from the `0x06CB, 0x0701`
entry of `cvs_quirk_table` in `core.c`, with a comment that cites the two
links above:

| | Quirks | `SET_DEV_HOST_ID` |
|---|---|---|
| Kernel's driver | `0x7a` | `0xc0000000` (bit 31 sensor power-up, bit 30 privacy LED) |
| This package | `0x3a` | `0x80000000` (bit 31 only) |

In the built module, the entry reads `cb 06 01 07 … 3a 00 00 00` in
`.rodata` (`7a` in the module built without the patch). The entry is the same
in Linux 7.3.4 and in the mainline tree read on 2026-11-15: this is not
upstream.

## On which machines

Only an OV08X40 behind the Intel CVS chip, whose bridge is `06cb:0701`: the
sensor fix is for the CVS chip (on boards without it the binned mode works),
and the LED fix is for that bridge's quirk entry. A machine whose camera
works as an ordinary V4L2 device (USB webcam) does not need this package.

The droplet `camera-ov08x40-cvs`, shipped by `hyprnux-droplet` in
`/usr/share/hyprnux/droplets/camera-ov08x40-cvs/droplet.yaml` (source:
`droplets/camera-ov08x40-cvs/droplet.yaml` in the hyprnux-droplet repository), asks for
`hyprnux-camera-dkms` and `hyprnux-camera-stack` (v4; it requires
`camera-ipu6` for the shared IPU6 settings, `hyprnux-camera-tuning`; no
libcamera is installed there; this
package does not bring `hyprnux-camera-tuning` itself) only when the machine has all three:

| Selector | What it is |
|---|---|
| PCI `8086:7d19` | The Intel IPU6 these drivers were measured with |
| ACPI `OVTI08F4` | The OV08X40 sensor (`ov08x40` binds `acpi*:OVTI08F4:*`) |
| ACPI `INTC10E0` | The CVS bridge node that `intel_cvs` binds (`acpi*:INTC10E0:*`) |

The engine has no USB selector, so the bridge is matched by its ACPI node,
not by `06cb:0701`. `OVTI08F4` alone would take OV08X40 machines without a
CVS chip, where `0001` would drop a mode that works. IPU7 machines are left
out until one is tested. Until the engine's real `install` reads
`/usr/share/hyprnux/droplets`, `hyprnux-droplet plan` and `install --dry-run`
list the droplet, and the packages go in with pacman.

## Sources

### Downloaded by makepkg

`drivers/media/i2c/cvs/Makefile` at tag v7.3.4 builds `intel_cvs` from two
objects, `intel_cvs-y := core.o v4l2.o`; `icvs.h` is their shared header.
`ov08x40` is one file, `drivers/media/i2c/ov08x40.c`. The `Kbuild` of each
driver folder builds it with the same objects.

| File | Driver | Where it comes from | sha256 |
|---|---|---|---|
| `ov08x40-7.3.4.c` | `ov08x40/ov08x40.c` | [stable tree, tag v7.3.4](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/drivers/media/i2c/ov08x40.c?h=v7.3.4), `drivers/media/i2c/ov08x40.c` | `a940b5257891cddf4df92030b9414e9c2db2f682614ff9c4452a7dbd2065b65b` |
| `intel-cvs-core-7.3.4.c` | `intel_cvs/core.c` | [stable tree, tag v7.3.4](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/drivers/media/i2c/cvs/core.c?h=v7.3.4), `drivers/media/i2c/cvs/core.c` | `cce0c302da894c8dd478504e77c55a1a7ade84095eedae36dea269ca8d3f3ee4` |
| `intel-cvs-v4l2-7.3.4.c` | `intel_cvs/v4l2.c` | [stable tree, tag v7.3.4](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/drivers/media/i2c/cvs/v4l2.c?h=v7.3.4), `drivers/media/i2c/cvs/v4l2.c` | `cc7acb016ea6c968554592caebf58241216143dab815a6ecb94f95db653b571b` |
| `intel-cvs-icvs-7.3.4.h` | `intel_cvs/icvs.h` | [stable tree, tag v7.3.4](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/drivers/media/i2c/cvs/icvs.h?h=v7.3.4), `drivers/media/i2c/cvs/icvs.h` | `75aff5076a24910b9a33e27e74e983b95eb76adcdfc3107f904f0b5f92895ccb` |
| `drivers/media/i2c/cvs/Makefile` (read, not shipped) | (`intel_cvs/Kbuild` has its objects) | [stable tree, tag v7.3.4](https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/drivers/media/i2c/cvs/Makefile?h=v7.3.4) | `67b798a3960d3f2e7eae475b88e03f562c00bd69235fadbd444af9f2260f968d` |

These are the files Arch's kernel runs: Arch's `linux` 7.3.4.arch1-1
PKGBUILD does not patch them, and the `srcversion` check below proves it.

### Hyprnux files

| File | What it is | sha256 |
|---|---|---|
| `drivers/ov08x40/0001-ov08x40-drop-2-lane-1928x1088.patch` | Hyprnux. The same change as upstream [[PATCH 2/2] media: i2c: ov08x40: Do not expose the broken 1928x1088 binned mode](https://patchwork.linuxtv.org/project/linux-media/patch/20260904134604.595685-1-pierre@pinon1.fr/) (Pierre Pinon, 2026-09-04) | `2981cee3e91057d4ea916949827a6f1dba57edfc67473876bee136ddbec0397a` |
| `drivers/ov08x40/0002-ov08x40-implement-get-selection.patch` | Upstream [[PATCH v2] media: i2c: ov08x40: Implement get_selection](https://patchwork.linuxtv.org/project/linux-media/patch/20261002094913.28722-1-pierre@pinon1.fr/) (Pierre Pinon, 2026-10-02; the latest version on patchwork on 2026-11-14), adapted to 7.3.4: its header says what changed | `1b7f20445ee1b050b6150ec65e54a0745dc728da8c81242782350cb34d845fd3` |
| `drivers/ov08x40/0004-ov08x40-exposure-max-and-pixel-rate.patch` | Hyprnux: the exposure maximum in lines and each mode's pixel rate from its line time (see « Exposure maximum and pixel rate ») | `3466b38a2197296fc656d1b589965318067f4d6f1443d8bbe5ed85897458463a` |
| `drivers/ov08x40/0005-ov08x40-drop-unused-1928x1088-register-list.patch` | Hyprnux: removes the register list `0001` leaves unused | `e633aa7a166ff92274570853b7f225ba52e7115604bc6230bd61259f74f05767` |
| `drivers/ov08x40/0006-ov08x40-client-info-for-7-4.patch` | Hyprnux: the `client_info` argument of Linux 7.4's pad operations, under `LINUX_VERSION_CODE >= 7.4.0` (the 7.3 path is unchanged) | `219a7ddbec384709769e0c43ac049f6022d640f7b8e5283c90c82f82bd417e47` |
| `drivers/intel_cvs/0003-intel-cvs-cvs-firmware-drives-privacy-led.patch` | Hyprnux, the same change as Intel's vision-drivers commit above | `a738cbfa79b57831864b0fc7e8e6645ae89a8d23789815d48e99c7db886c528a` |
| `drivers/intel_cvs/0007-intel-cvs-client-info-for-7-4.patch` | Hyprnux: the same `client_info` argument for `cvs_csi_set_fmt`, under the same guard | `c6c29b0699d5ce3d11404dfeed0d07c51cd5ff1684f41a9725cb664625217979` |
| `drivers/ov08x40/Kbuild` | Hyprnux: `ov08x40.o` | `35964411d834ef458246c86b8978c378a5ddc05d0e6fce6a72329f4416d759d7` |
| `drivers/intel_cvs/Kbuild` | Hyprnux: the objects of the kernel's `cvs/Makefile` | `3cd5bde504e55ecb873843c26bbefc026323ebb0fb492067a6bcb8cbf0c3062a` |
| `Kbuild` | Hyprnux: the driver folders (in the PKGBUILD's `sha256sums`) | `f64668e4aaf377f51be8b109eafb5cff233fe53690a7f9946e59b701a6663d17` |
| `dkms.conf` | Hyprnux (in the PKGBUILD's `sha256sums`) | `7f7899b275550dbdbae718dd1c786aa2512d14176b4cc53dff9c925bcf81e2ad` |

The upstream files, `Kbuild` and `dkms.conf` are checked by makepkg
(`sha256sums`). The patches are not in `source=()`: `prepare()` reads the
driver folders from the tree it is built from, which Hyprnux's packaging tooling
exports from one commit, and checks what the
patches give (`_patched_sha256sums`), so a changed patch fails the build:

| File after the patches | sha256 |
|---|---|
| `ov08x40/ov08x40.c` (`0001`, `0002`, `0004`, `0005`, `0006`) | `074d0adf86f206a08fa8f7e68a14126d461a104d3ec721010cc91b059b9f3f2b` |
| `intel_cvs/core.c` (`0003`) | `3341c95e6f38df6e7a7f3a8cf44f56909db4e6d20ea0ffca866780bb0c407dc8` |
| `intel_cvs/v4l2.c` (`0007`) | `fefde297446255a1976e68cb8b4091e9c11e9c7b00db34a00bdd6cb13cea19c6` |

Earlier states of `ov08x40/ov08x40.c`, for a check by hand:

| `ov08x40/ov08x40.c` after | sha256 |
|---|---|
| `0001`, `0002` (release `7.3.4.20261115.1`) | `fd0cf727298061ba4755cf249b4185078ab5c22a6cc8f9935eaade4aef027c30` |
| `0001`, `0002`, `0004` | `fc055122ab54765b1df45465530e3e2f9639f025a6ee201f9f9ea721d4f7918b` |
| `0001`, `0002`, `0004`, `0005` (release `7.3.4.20261115.2`) | `baf567a7b7930dd5f7ba960188db298a60e69bd3cf82e8f7fb652897f196b2a1` |

`intel_cvs/icvs.h` is the upstream file unchanged. `intel_cvs/v4l2.c` is the
upstream file with `0007` (its sum is above; the upstream sum is the one in
« Downloaded by makepkg »).

### Proof: `srcversion`

`modinfo -F srcversion` (or `/sys/module/<name>/srcversion` for a loaded
module) is a sum of the module's source, so the same source gives the same
value. Built without patches against `linux-headers` 7.3.4.arch1-1, the
downloaded files give the `srcversion` of Arch's own modules (read with
`modinfo -F srcversion` for `ov08x40`, and from
`/sys/module/intel_cvs/srcversion` with the kernel's driver loaded for
`intel_cvs`).

`ov08x40`:

| Build (7.3.4-arch1-1) | `srcversion` | `vermagic` |
|---|---|---|
| Arch's module, no patch | `C7E5BDDBCFE0590EE37D388` | 7.3.4-arch1-1 SMP preempt mod_unload |
| This file, no patch, `ov08x40/` folder (this package's layout) | `C7E5BDDBCFE0590EE37D388` | 7.3.4-arch1-1 SMP preempt mod_unload |
| `0001` only (first release of `hyprnux-ov08x40-dkms`) | `8B191DB7D3E3943D5F91A01` | 7.3.4-arch1-1 SMP preempt mod_unload |
| `0001` and `0002` (`hyprnux-camera-ov08x40`, flat tree) | `3D75BBD9ACEA5BACB292F04` | 7.3.4-arch1-1 SMP preempt mod_unload |
| `0001` and `0002`, `ov08x40/` folder (release `7.3.4.20261115.1`) | `3D75BBD9ACEA5BACB292F04` | 7.3.4-arch1-1 SMP preempt mod_unload |
| `0001`, `0002` and `0004`, flat tree, `W=1` | `D9246646B11FA21AC1890D2` | 7.3.4-arch1-1 SMP preempt mod_unload |
| `0001`, `0002`, `0004` and `0005`, flat tree, `W=1` | `D92A6978C62DC83406E187B` | 7.3.4-arch1-1 SMP preempt mod_unload |
| `0001`, `0002`, `0004` and `0005`, `ov08x40/` folder (release `7.3.4.20261115.2`) | `D92A6978C62DC83406E187B` | 7.3.4-arch1-1 SMP preempt mod_unload |
| `0001`, `0002`, `0004`, `0005` and `0006`, as packaged (build against the 7.3.6 headers: the `srcversion` depends on the source only, the `vermagic` is not that of the other rows) | `2301565F5B11F73A879D729` | 7.3.6-arch1-2 SMP preempt mod_unload |

`intel_cvs`:

| Build (7.3.4-arch1-1) | `srcversion` | `vermagic` |
|---|---|---|
| Arch's module, no patch | `F6D34413508D5BA23B26E7C` | 7.3.4-arch1-1 SMP preempt mod_unload |
| These files, no patch, `icvs.h` summed as in the kernel tree | `F6D34413508D5BA23B26E7C` | 7.3.4-arch1-1 SMP preempt mod_unload |
| These files, no patch, plain external build | `7CB860FE625C8A71925581B` | 7.3.4-arch1-1 SMP preempt mod_unload |
| These files, no patch, `intel_cvs/` folder (this package's layout) | `F6D34413508D5BA23B26E7C` | 7.3.4-arch1-1 SMP preempt mod_unload |
| With `0003`, plain external build and `dkms build` (`hyprnux-camera-ov08x40`, flat tree) | `31F67FEB0775F3180F570FE` | 7.3.4-arch1-1 SMP preempt mod_unload |
| With `0003`, `intel_cvs/` folder (release `7.3.4.20261115.2`) | `3AEFF043626403AD2D59D2E` | 7.3.4-arch1-1 SMP preempt mod_unload |
| With `0003` and `0007`, as packaged (build against the 7.3.6 headers: the `srcversion` depends on the source only, the `vermagic` is not that of the other rows) | `E2EB825826F9962E890F649` | 7.3.6-arch1-2 SMP preempt mod_unload |

The `intel_cvs` check needs one care. modpost sums into `srcversion` each
object's source file and the headers that sit in the object's own directory.
In the kernel tree the header is `drivers/media/i2c/cvs/icvs.h`, next to
`drivers/media/i2c/cvs/core.o`, so it is summed. In a flat external build, as
DKMS did it for `hyprnux-camera-ov08x40`, the objects are `./core.o` and
`./v4l2.o` but the header's dependency is written `icvs.h`, so modpost leaves
it out. To sum it as the kernel tree does, the unpatched check build put
`icvs.h` in `inc/` and found it through `-I<absolute path>/inc/.`, whose
dependency path ends in `./icvs.h`. `ov08x40.c` includes no local header, so
its `srcversion` is the same in either build.

This package's layout needs no such trick: the objects are
`intel_cvs/core.o` and `intel_cvs/v4l2.o`, the dependency is written
`intel_cvs/icvs.h`, in the objects' directory, so modpost sums it as in the
kernel tree. The witness proves it: the three upstream files, no patch, in an
`intel_cvs/` folder with the same `Kbuild`, give Arch's own
`F6D34413508D5BA23B26E7C`, and the same build gives `ov08x40` Arch's own
`C7E5BDDBCFE0590EE37D388`. With `0003` the value is
`3AEFF043626403AD2D59D2E`: it differs from the flat tree's
`31F67FEB0775F3180F570FE` only because `icvs.h` is now summed; `core.c`,
`v4l2.c` and `icvs.h` are the same files (sums above).

Both drivers built from this package's one DKMS tree, with the build DKMS
runs (`make -C /usr/lib/modules/<kernel>/build M=<tree>`), gave
`3D75BBD9ACEA5BACB292F04` (`ov08x40`) and `3AEFF043626403AD2D59D2E`
(`intel_cvs`) in release `7.3.4.20261115.1`. With `0004` and `0005`
(release `7.3.4.20261115.2`), the same build gives `D92A6978C62DC83406E187B`
(`ov08x40`) and still `3AEFF043626403AD2D59D2E` (`intel_cvs`, unchanged).
`ov08x40.c` includes no local header, so the flat tree and the `ov08x40/`
folder give the same value.

## Upstream status

| Fix | Upstream | State |
|---|---|---|
| `0001`, no 2-lane 1928x1088 mode | Posted to linux-media on 2026-09-04 (link above) | New on patchwork (read 2026-11-14), not merged, not in 7.3.4. The media maintainer found removing the mode « a bit drastic » and wrote that « The CVS driver should then reject other sizes than the above on that device »; Intel answered it never validated the binned mode with a CVS chip. The latest message (2026-10-17) confirms the broken mode on a second CVS machine and also points to a fix on the CVS side. No such CVS-side patch exists; until one does, this package drops the mode |
| `0002`, `get_selection` | v2 posted on 2026-10-02 (link above) | New on patchwork (read 2026-11-14), not merged, not in 7.3.4 |
| `0004`, exposure maximum in lines and pixel rate from the line time | Not sent. For upstream it would be two patches, the exposure maximum then the pixel rate, and the upstream 2-lane 1928x1088 mode (which `0001` removes here) would need its own `hts` (0x2f0) | No upstream fix known: 7.3.4 has the old code; no newer source was read. Open points for the maintainers, in the patch header: a pixel rate for the line time, or the same 320 MHz with a corrected `llp` (4480 for the 2-lane mode); the exposure margin counted twice at the maximum |
| `0005`, unused register list | Not sent: it only cleans up after `0001` | Goes with `0001` |
| `0003`, privacy LED left to the CVS firmware | Fixed by Intel in its own CVS driver (vision-drivers commit `fc4981411e140674b016a3d7dc062434848f5311`, Launchpad bug 2106807) | Not sent for the kernel: the quirk entry is the same in 7.3.4 and in mainline (read 2026-11-15) |

## Kernel series

`0006` and `0007` let the sources compile against the pad operations of
Linux 7.4 (a `LINUX_VERSION_CODE` guard).

The series the drivers are built for are listed in the file `kernel-series`,
one `MAJOR.MINOR` per line (blank lines and `#` lines are ignored): today
`6.18`, `7.3` and `7.4`. It is the only place that holds them. A series
enters the list only once this package has been built successfully against a
kernel of that series (6.18.67-1-lts, 7.3.8-arch1-1 and 7.4.0-rc6, the last
one compiled only, not loaded); a kernel of a series not in the list is not
built for. `dkms.conf` carries the marker
`BUILD_EXCLUSIVE_KERNEL="@KERNEL_SERIES_RE@"`, and `package()` replaces it, in
the same step as `@PKGVER@`, with the expression made from the list (for the
three series above, `^(6\.18|7\.3|7\.4)\.`, which DKMS matches to the kernel
version with bash's `=~`). `package()` fails, with a message, when the list
is missing, empty or has a line that is not of the form `MAJOR.MINOR`.

`hyprnux-camera-dkms.install` keeps no copy of the expression: it reads it at
install time in the installed `/usr/src/hyprnux-camera-<pkgver>/dkms.conf`.
At each install and update it says, in one line each, when no installed
kernel is of a listed series, and for each installed kernel of a listed
series that has no headers (no `build/include` in its modules folder), with
the headers package to install, named after the kernel's
`/usr/lib/modules/<kernel>/pkgbase` (`linux-lts-headers` for `linux-lts`). It
only reads, and when it cannot read the expression it says nothing, so a
kernel update that leaves the kernel's own drivers in place is not a
surprise. During a transaction that also updates a kernel, the headers and
the kernel do not arrive at the same moment, so the line about headers is
held back as soon as a modules folder has its headers but not its kernel
(`build/include` without `vmlinuz`); DKMS's own hook, which runs after the
transaction, reports missing headers itself. A known limit: the line is held
back as well when headers stay installed for a kernel that is not.

`dkms.conf` sets `AUTOINSTALL="yes"`, so DKMS rebuilds every driver for each
new kernel of a listed series. The sources are 7.3.4's: built for a series
nobody has checked they could fail against that kernel's media or IPU bridge
API, or replace newer drivers with these older copies. On a kernel of
another series DKMS builds nothing (`dkms build` exits with 77 and says the
BUILD_EXCLUSIVE directives do not match), and the kernel's own drivers load,
with the broken binned mode and the LED off, until that series is added to
the list, after a build against it. A series whose API changed needs the
sources redone first: `_kver`, `pkgver`, the sources and their sha256, the
patches rebased, `_patched_sha256sums`.

The bound is one for the whole package, not one per driver: every driver
comes from the same kernel tag, and pacman's DKMS hook reads
`BUILD_EXCLUSIVE_KERNEL` alone, not the per-module form
`BUILD_EXCLUSIVE_KERNEL[#]` that `dkms` itself knows.

At each new kernel series, first check the two upstream `ov08x40` patches,
how that series' `ov08x40` computes the exposure maximum and the pixel rate,
and the `06cb:0701` entry of that series' `intel_cvs` quirk table: a fix the
kernel has comes out of this package (see « When to remove each part »).

## Build, install, check

```bash
makepkg   # in an export of this folder with its recipe (hyprnux-packages) in it, never in a git checkout
sudo pacman -U <the package it built>
```

The drivers alone; the camera service comes with the droplet (the camera
stack, or Arch's `libcamera` with `pipewire-libcamera` on a libcamera
machine), built and installed on its own.

If `hyprnux-camera-ov08x40`, `hyprnux-ov08x40-dkms` or
`hyprnux-intel-cvs-dkms` is installed, pacman asks to remove it
(`conflicts`): answer yes. With `--noconfirm` the answer is no, and the
install stops. From a Hyprnux repository, `pacman -Syu` offers the swap
itself (`replaces`, default answer yes): answer yes for both packages.

The swap keeps a driver on disk at every step. Before pacman removes the
earlier package, its DKMS hook runs `dkms remove` on it, which puts the
kernel's own modules back; after pacman installs this one, the hook runs
`dkms install hyprnux-camera/<pkgver>`. Loaded modules are not touched: the
new ones load at the next boot, or with the reload below.

pacman's DKMS hook builds every driver for every installed kernel of a series
in `kernel-series` that has its headers (`linux-headers`, a dependency;
`linux-lts-headers` and the other kernels' headers are optional: for a kernel
without its headers it builds nothing, and says so only when that kernel is
installed in the same transaction, so the kernel's own drivers stay; the
`.install` says it for the kernels already installed). It installs
them as `/usr/lib/modules/<kernel>/updates/dkms/ov08x40.ko.zst` and
`intel_cvs.ko.zst`, and keeps the kernel's own modules in
`/var/lib/dkms/hyprnux-camera/original_module/` (`dkms status` says
« Original modules exist »); removing the package puts them back. After a
swap, the `.origin` files there must name `kernel/drivers/media/i2c/...`, not
`updates/`: an `updates/` path means the earlier package's copies were taken
for the originals.

### Load the drivers without a reboot

The new drivers load at the next boot. The CVS firmware gets the new LED bit
when `intel_cvs` probes. To load both at once, with the camera closed and
WirePlumber stopped (as root):

```bash
rmmod intel_ipu6_isys ov08x40 intel_cvs
modprobe -a intel_cvs ov08x40 intel_ipu6_isys
```

`rmmod`, not `modprobe -r`, which also unloads the dependencies left unused:
`intel_ipu6` and `ipu_bridge` stay loaded. A reload does not reset the CVS
firmware (the bridge has `ICVS_SKIP_FW_RESET`): if the LED stays off after a
reload, reboot before concluding.

### Check what runs

```bash
dkms status hyprnux-camera                  # installed (Original modules exist)
modinfo -n ov08x40                          # /lib/modules/<kernel>/updates/dkms/ov08x40.ko.zst
modinfo -n intel_cvs                        # /lib/modules/<kernel>/updates/dkms/intel_cvs.ko.zst
cat /sys/module/ov08x40/srcversion          # D92A6978C62DC83406E187B on 7.3.4-arch1-1
cat /sys/module/intel_cvs/srcversion        # 3AEFF043626403AD2D59D2E on 7.3.4-arch1-1
journalctl -k -b -o cat | grep -E 'Quirks: 0x|configure dev caps'
journalctl --user -b -o cat -u wireplumber | grep -E 'Unable to get rectangle|PixelArraySize'
```

- `ov08x40` prints `3D75BBD9ACEA5BACB292F04` while release
  `7.3.4.20261115.1` (without `0004` and `0005`) still runs: load the new
  driver (above) or reboot.
- The kernel journal line prints `Quirks: 0x3a (VID:0x06cb PID:0x0701)` and
  no « configure dev caps failed ».
- The WirePlumber line prints nothing once `0002` runs.
- With the camera streaming in 3856x2176, the sensor's controls show the
  exposure maximum and the pixel rate of `0004` (see « Check it » under
  « Exposure maximum and pixel rate »): `max=2496`, and `value=304714285`
  on a 2-lane module.
- `hyprnux-camera-tuning`'s README checks the IPU6 defaults and the
  browsers; the camera service's own README checks the picture.

Open the camera in any application: the LED is on while it streams, and off
once it is closed.

## Add a driver

1. `drivers/<driver>/`: a `Kbuild` with the objects of the driver's kernel
   `Makefile`, and its patches (`NNNN-<driver>-<what>.patch`, `-p1`, paths
   relative to the driver's folder), each with a header that says why, with
   links.
2. Its upstream files in `source=()` and `sha256sums=()`, from the same
   kernel tag, and one `install` line each in `prepare()`, to
   `tree/<driver>/<kernel name>`.
3. `<driver>/` in `Kbuild`; `BUILT_MODULE_NAME`, `BUILT_MODULE_LOCATION`
   and `DEST_MODULE_LOCATION` (the kernel's own place) in `dkms.conf`.
4. The sum of each file its patches change in `_patched_sha256sums`.
5. Here: the cause, every source with its URL, tag and sha256, the
   `srcversion` without patches (equal to the kernel's) and with them,
   upstream status, and when it comes out.
6. A hardware droplet (PCI and ACPI IDs, never a machine name) that asks for
   the packages on that hardware only.

## When to remove each part

A part that is no longer needed comes out of this package in its next
release: for a patch, its file; for a driver, its folder, its lines in the
PKGBUILD, `Kbuild` and `dkms.conf`. When no part is left,
`sudo pacman -R hyprnux-camera-dkms` removes the package: DKMS removes the
drivers and puts the kernel's back.

- `0001` and `0002`, then the `ov08x40` driver: when the kernel no longer
  offers the 2-lane 1928x1088 mode behind a CVS chip (the upstream patch
  merged, or the CVS driver refusing that mode) and has `get_selection`: the
  kernel's own driver is then enough. `0005` comes out with `0001`.
- `0004`: when the kernel's `ov08x40` gives the exposure maximum in lines
  (`max=2496`, not 4992, in 3856x2176 at the default vertical blanking) and
  a pixel rate that matches each mode's HTS (`304714285` on the 2-lane
  module, not `320000000`). If the kernel fixes only one of the two, keep
  the other half of `0004`. The `ov08x40` driver comes out only when no
  patch is left.
- `0003`, then the `intel_cvs` driver: when the kernel's `intel_cvs` no
  longer sets `ICVS_HOST_PRIV_CTRL` for `06cb:0701` (the firmware drives the
  LED, as with `privacy_led_host = 0`), or drives the LED from the host.
- `0003` also comes out if, with it, the LED stays on all the time or
  `intel_cvs` fails to probe (« configure dev caps failed »): that CVS
  firmware handles the bit otherwise.
