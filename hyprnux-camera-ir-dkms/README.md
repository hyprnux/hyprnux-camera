---
title: "hyprnux-camera-ir-dkms"
audience: contributor
---

# hyprnux-camera-ir-dkms

State: **research, packaged (pkgver 20261116.1).** The infrared camera driver,
rebuilt by DKMS from one source tree, one folder per driver, laid out like
[`hyprnux-camera-dkms`](../hyprnux-camera-dkms/README.md) (top `Kbuild`,
`drivers/<driver>/`, `dkms.conf`, `PKGBUILD`). Today it holds one driver:

- `drivers/hm1092/`: the Himax HM1092 monochrome infrared sensor driver
  (`hm1092`, ACPI HID `HIMX1092`, I2C), 648x368 10-bit at 30 fps over one
  CSI-2 lane, with the infrared flood illuminator. Face authentication reads
  this stream.

## What it installs

The source tree under `/usr/src/hyprnux-camera-ir-<pkgver>/`: `dkms.conf`,
`Kbuild`, `hm1092/Kbuild`, `hm1092/hm1092.c`. Nothing else: no file in
`/etc`, no module option, no change to the module search order. pacman's
DKMS hook then builds `hm1092` for each installed kernel of a series listed in
`kernel-series` that has its headers (`linux-headers`, a dependency;
`linux-lts-headers` is an optional dependency, for a machine that boots
`linux-lts`) and installs it as
`/usr/lib/modules/<kernel>/updates/dkms/hm1092.ko.zst`, then runs depmod.

The DKMS name is `hyprnux-camera-ir`, the version the package's pkgver (no
dash: the hook reads both from `/usr/src/<name>-<version>`).

## Loading at boot

The module carries the alias `acpi*:HIMX1092:*` (`modinfo`), and the sensor
shows as the ACPI device `i2c-HIMX1092:00` (modalias
`acpi:HIMX1092:HIMX1092:`). Once DKMS has installed it and run depmod, udev
loads `hm1092` at boot by that alias, with its kernel dependencies
(`videodev`, `v4l2-cci`, `v4l2-async`, `v4l2-fwnode`, `mc`). No file in
`/etc/modules-load.d` is needed.

Installing the package does not touch a module already loaded: a module
loaded by hand stays until the next reboot, then the packaged one loads.

What the driver does not do at load: enable the CSI-2 to capture link, set
the formats (`Y10_1X10` 648x368) on the sensor, CSI-2 and capture node, or
switch the illuminator. The program that reads the stream does that, as a
plain user of the `video` group; the illuminator control defaults to 0.

## Why a package of its own

The name has no sensor in it, like the other camera packages. It is not a
folder of `hyprnux-camera-dkms`: that package ships fixed drivers of the
running kernel, while this driver is not in Linux at all and is still in
research. It can move into `hyprnux-camera-dkms/drivers/` once it is proven.
The two packages share no file: different DKMS names, different modules.

## Cause

Linux 7.3.4 has no HM1092 driver. Without it the infrared sensor is not in
the media graph: no infrared stream, no face authentication. The driver as
posted also streams the image rotated by 180 degrees: its init table writes
0x0101 = 0x03 (mirror and flip).

## Sources

- The driver posted for review by its original author on linux-media,
  "[PATCH 1/2] media: i2c: add Himax HM1092 IR sensor driver", 2026-07-26
  (copyright line in `hm1092.c`), as carried by the GPL-2.0-only
  third-party Ubuntu camera project with its reset line patch
  (`0001-reset-gpio`).
  Every Hyprnux change is marked in the source with
  « Local change (date, not from the original author) »: chip clock check,
  digital gain maximum, Y10 media bus code, error returns, illuminator
  limits (pulses of at most 50 ms every 100 ms, stop 10 s after the stream
  start, re-armed only by a new stream start), orientation, test pattern,
  illuminator keepalive.
- Outside the init table, the driver writes standard registers only (MIPI
  CCS / SMIA addresses): 0x0100 mode, 0x0101 orientation, 0x0104 update,
  0x0202 exposure, 0x0205 and 0x020e gains, 0x0601 test pattern.
- The init table (`hm1092_init_regs`, 238 writes, 148 of them to vendor
  registers at 0x3000 and above) is the original author's, unchanged. The
  comment above it says the author extracted it from the vendor's Windows driver
  (`hm1092.sys`) and checked it against a bus capture. No Windows file is
  part of this package.
- Every source is a file of this folder; makepkg downloads nothing. The
  PKGBUILD checks the sum of each file of the DKMS tree
  (`_tree_sha256sums`) and refuses a file that is not listed.

## Orientation: `horizontal_flip` and `vertical_flip`

Two V4L2 controls, one cluster, written to register 0x0101 (bit 0 mirror,
bit 1 flip) after the init table at each stream start, and at once while
streaming:

| `horizontal_flip` | `vertical_flip` | 0x0101 | image |
|---|---|---|---|
| 0 | 0 | 0x00 | upright (default) |
| 1 | 0 | 0x01 | mirrored left-right |
| 0 | 1 | 0x02 | upside down |
| 1 | 1 | 0x03 | rotated by 180 degrees (the posted driver) |

The default 0/0 matches the sensor rotation the driver reports (0). The
four orientations need no rebuild.

## Test pattern

Written again, with the orientation, once the sensor streams: nothing in
the posted driver rewrote 0x0601 after the control setup, and the value did
not reach the frames. Menu entry 1 writes 0x03 as before; entry 2 writes the
CCS solid colour code 0x01.

## Illuminator keepalive: `illuminator_keepalive`

Why: the driver stops the illuminator 10 s after the stream start, so that
a client that froze with the stream on does not keep it pulsing. Face
authentication restarted the stream before 9 s to get it back, at about
0.7 s without frames each time. How: a client that still reads frames
presses the button control `illuminator_keepalive` (id 0x00982800) on the
`hm1092` subdev, with `VIDIOC_S_CTRL` like `illuminator_1`, as a plain user
of the `video` group, every few seconds. The guard stays: each press moves
the stop to 10 s after that press, never further; without a press the
illuminator stops 10 s after the stream start, as before; a press after the
stop or with no stream fails with `ETIME` and changes nothing; the stream
stop switches it off at once; only a new stream start arms it again. Pulses
stay at 40 ms every 100 ms. A client that never presses it sees no change.
Proof: `tests/hm1092-ir-test.sh <folder>` builds the illuminator functions
of `hm1092.c`, copied word for word, with stand-ins for the kernel and runs
the cases (no press, presses every 5 s then none, a press just before and
just after the stop, stream stop, presses every millisecond): pass, 0
failure. Tried on the sensor 2026-11-17: see Proof, 2026-11-17.

## Proof

Measured 2026-11-16, against 7.3.4-arch1-2:

- pkgver 20261116.1, the tree as packaged and built as below: rc 0, 0
  warning, `srcversion` E028DE6332CF09D6729E72F, `hm1092.c` sha256
  `53f80c8472feda12135a8fd3e37a77bd4b386a35669b2a694e19be2f6e465038`.
- pkgver 20261116, the tree as packaged (PKGBUILD `prepare()` and `package()`), built as
  DKMS 3.4.5 builds it (`make -j<n> KERNELRELEASE=<kernel> -C
  /usr/lib/modules/<kernel>/build M=<build>`, gcc kernel so no `LLVM=1`):
  rc 0, 0 warning, `srcversion` 8096832E6B5BC9F4CFE6604, alias
  `acpi*:HIMX1092:*`. The same `srcversion` as the module built by hand
  from the same `hm1092.c` (sha256
  `2f78085d59b3f64b8cd49e2625b9d3f50e96a396a43d3a9ce5c2e70e9151dc1c`).
- The posted source with the earlier local changes (sha256
  `8622630f3d84ad3b64cbdc48533dcc23391a17110f4be9caa57164eba25935cf`), loaded
  by hand: entity `hm1092 <bus>-0024`, linked to the CSI-2 receiver
  entity 1 of the IPU6 image processor, capture node 8 of its ISYS; 600 of 600 frames in 20 s,
  494592 bytes each; the illuminator pulses and stops after 10 s. Find the
  sensor by the `hm1092` prefix: the bus number changes.
- Not tried: a uniform test pattern (entry 1, else entry 2), and a torn
  frame when the orientation changes while streaming.

The packaged state now has the `client_info` argument of Linux 7.4 in
`hm1092_set_format` and `hm1092_get_selection` (and in the internal call of
`hm1092_init_state`, with `NULL`), under a `LINUX_VERSION_CODE >= 7.4.0`
guard; the 7.3 path is unchanged. Measured 2026-12-03, the tree as packaged
built once against the 7.3.6-arch1-2 headers: `hm1092.c` sha256
`5be68ace43f4005b8e03ae9a91d0ad1033149ad7e6eb0af08666d7d02aaaa455`,
`srcversion` `48D18FDE198547A36FC436F`, `vermagic` 7.3.6-arch1-2 SMP preempt
mod_unload. The `srcversion` depends on the source only; the `vermagic` is
not that of the builds above (7.3.4-arch1-2).

The tests on the real camera (2026-11-16 and 2026-11-17) stay attached to
the earlier source (`hm1092.c` `53f80c84…`, `srcversion`
E028DE6332CF09D6729E72F): none was run with the packaged state above.

Measured 2026-11-17 (10:41:57 to 10:46:56), on the loaded module with
`srcversion` E028DE6332CF09D6729E72F, against 7.3.4-arch1-2, on the machine
concerned:

- Keepalive: 1500 frames, 0 gap. Presses out of a stream and after the stop
  fail with `ETIME`; 10 presses from 3 s to 30 s, all accepted. The last lit
  frame came 9.98 s after the last accepted press, and the kernel log says
  the illuminator stopped 10000 ms after the last keepalive. Before the
  fix it stopped 10 s after the stream start: the light now holds as long
  as the client presses and goes out about 10 s after the last press.
- Continuous stream of 120 s (keepalive every 3 s): 3600 frames received,
  0 lost, 2424 lit, 39 presses, 0 refused. The light added by the
  illuminator stayed between 30.3 and 31.8 of 1023 per 10 s window, -1.3 %
  between the first and the second minute: lighting stable.
- Kernel log: 0 error, 0 oops, 0 « IR pulse lasted ».
- Orientation upright with 0/0 (register 0x0101 = 0x00), confirmed by eye
  in the preview.
- Face unlock reads with this driver.
- Checked on the machine concerned by the maintainer, 2026-11-17.

## Kernel series

The series the driver is built for are listed in the file `kernel-series`,
one `MAJOR.MINOR` per line (blank lines and `#` lines are ignored): today
`6.18`, `7.3` and `7.4`. It is the only place that holds them. A series
enters the list only once this package has been built successfully against a
kernel of that series (6.18.67-1-lts, 7.3.8-arch1-1 and 7.4.0-rc6, the last
one compiled only, not loaded); the stream itself was checked against 7.3.4
only. `dkms.conf` carries the marker
`BUILD_EXCLUSIVE_KERNEL="@KERNEL_SERIES_RE@"`, and `package()` replaces it, in
the same step as `@PKGVER@`, with the expression made from the list (for the
three series above, `^(6\.18|7\.3|7\.4)\.`, which DKMS matches to the kernel
version with bash's `=~`). `package()` fails, with a message, when the list
is missing, empty or has a line that is not of the form `MAJOR.MINOR`. On a
kernel of another series DKMS builds nothing and the infrared camera is
absent until that series is added to the list, after a build against it
(and, for the stream, `srcversion` and one capture).

`hyprnux-camera-ir-dkms.install` keeps no copy of the expression: it reads it
at install time in the installed
`/usr/src/hyprnux-camera-ir-<pkgver>/dkms.conf`. At each install and update
it says, in one line each, when no installed kernel is of a listed series,
and for each installed kernel of a listed series that has no headers (no
`build/include` in its modules folder), with the headers package to install,
named after the kernel's `/usr/lib/modules/<kernel>/pkgbase`
(`linux-lts-headers` for `linux-lts`). It reads and prints; it runs no
command, writes nothing, and says nothing when it cannot read the
expression. A kernel update that leaves the infrared camera off is then not
a surprise, and nothing is said about the series while a listed kernel is
still installed. During a transaction that also updates a kernel, the headers
and the kernel do not arrive at the same moment, so the line about headers is
held back as soon as a modules folder has its headers but not its kernel
(`build/include` without `vmlinuz`); DKMS's own hook, which runs after the
transaction, reports missing headers itself. A known limit: the line is held
back as well when headers stay installed for a kernel that is not.

## When to remove it

When Linux has its own HM1092 driver (the posted driver merged upstream,
or another one for `HIMX1092`) that streams upright and reaches the IPU6
capture node: remove this package (`sudo pacman -R hyprnux-camera-ir-dkms`,
DKMS removes the module) on the first Hyprnux kernel that has it. Until
then, each new kernel series needs this package built against it before it
enters `kernel-series`.
