---
title: "hyprnux-camera-tuning"
audience: contributor
---

# hyprnux-camera-tuning

The camera defaults Hyprnux gives a laptop camera on the Intel IPU6 (a
sensor behind the IPU, not a USB webcam), whatever drives it:

- the raw IPU6 capture nodes out of WirePlumber's device list (see
  « WirePlumber rules »);
- the camera through PipeWire in Firefox, Zen and Chromium (see
  « Browsers »);
- the camera's I2C buses for root only (see « Camera I2C buses: root
  only »);
- on the machines that keep libcamera, its tuning, the settings of its
  software ISP, the GPU that ISP uses and two WirePlumber rules for its
  camera (see « The libcamera route »).

This package has no library, no driver and no camera service. From
`20261120.1` it depends on neither libcamera (`hyprnux-camera`,
`pipewire-libcamera`) nor the Hyprnux camera stack (`hyprnux-camera-stack`):
the stack depends on it, and the libcamera route's droplet installs
libcamera next to it. A sensor or bridge whose kernel driver needs a fix
gets it from [`hyprnux-camera-dkms`](../hyprnux-camera-dkms/README.md).

## The libcamera route

An IPU6 machine with a sensor the Hyprnux camera stack does not describe
(the OV02E10 behind the IVSC bridge, the OV08X40 without the CVS bridge, or
any IPU6 ID other than 8086:7d19) stays on libcamera. The droplet
`camera-ipu6-libcamera` (v1) installs `hyprnux-camera` and
`pipewire-libcamera` there, on top of `camera-ipu6` (v2), which installs
this package on every IPU6 machine. These files of this package serve that
route:

| Installed as | What it does there | Without it |
|---|---|---|
| `/etc/libcamera/ipa/simple/ov08x40.yaml`, `/etc/libcamera/ipa/softisp/ov08x40.yaml` (`backup`) | libcamera tuning of the OV08X40 (black level), read by libcamera's simple IPA when that sensor is there | libcamera's generic `uncalibrated.yaml` |
| `/usr/share/hyprnux/camera/software-isp.conf` | Settings of the software ISP on the GPU: reduction `even-ceil` (a 4x4 block in 1080p), spatial denoise off, temporal denoise `t3`, no processed size under 1280x720. `hyprnux-camera`'s libcamera reads it at each start of the camera (patch 0009, fixed path) | the 2x2 block in 1080p, and 640x480 again by default in browsers |
| `/usr/lib/systemd/user/wireplumber.service.d/50-hyprnux-camera-isp.conf` | WirePlumber's software ISP gets the Mesa EGL only, so it debayers on the Intel GPU | on a hybrid NVIDIA laptop, glvnd tries NVIDIA's EGL first: `debayerGPU failed`, then WirePlumber aborts (SIGABRT), no camera |
| `monitor.libcamera.rules` of `50-hyprnux-camera.conf` | the front libcamera camera at `priority.session` 1100; no libcamera device for the infrared sensor `hm1092` | a v4l2loopback device at 1000 outranks the camera at 800; the infrared sensor shows as a second camera that offers no format |

**On the Hyprnux camera stack route they do nothing.** libcamera is not
installed there (droplet `camera-ov08x40-cvs` excludes
`camera-ipu6-libcamera`), so nothing reads the tuning files or
`software-isp.conf`, no software ISP runs inside WirePlumber for the EGL
drop-in to steer, and the stack's own
`packages/hyprnux-camera-stack/packaging/wireplumber/52-hyprnux-camera-stack.conf`
turns WirePlumber's libcamera monitor off, so `monitor.libcamera.rules`
matches nothing. The stack's node ranks itself (`priority.session` 2000).

**Proof.** `check()` runs `tests/test-software-isp-conf.sh`, which refuses a
line with an unknown key or value, requires exactly one `min-size` line
with the shipped `1280x720`, and first runs its checker on built-in witness
lines (7 good ones must pass, 19 broken ones must fail). It runs
`tests/test-wireplumber-conf.sh` on both sections (see « WirePlumber
rules »). The measurements behind each value (the noise of the 4x4 block
and of `t3`, the 640x480 default, the NVIDIA abort, the 48 IPU6 devices and
the v4l2loopback rank, all of 2026-11-14 to 2026-11-16) are in this README
as it stood at main `5f9389f1d`, sections « Camera defaults » and
« Sensors ».

**How a setting changes.** Through this package, never by a command to
type: change the line, build and release the package; the update replaces
the file. `software-isp.conf` and the EGL drop-in are under `/usr`, not in
`backup`. The tuning files are under `/etc`, in `backup`: an edited one
stays, and the package's version arrives next to it as `.pacnew`.
`hyprnux-camera` `20261116-2` is the first libcamera that reads every key of
`software-isp.conf`; an older one ignores the lines it does not know, with
a warning, and keeps its defaults.

**When each takes effect.** The tuning files and `software-isp.conf` at the
next start of the camera (`min-size` at WirePlumber's next start); the EGL
drop-in and the WirePlumber rules at WirePlumber's next start. The package
restarts nothing.

## What left in 20261120.1

Up to `20261119.2` this package depended on `hyprnux-camera` and
`pipewire-libcamera`, and carried tools and a Settings page for libcamera.
The OV08X40 behind the Intel CVS bridge now runs on the Hyprnux camera stack
(`hyprnux-camera-stack`, droplet `camera-ov08x40-cvs`), and libcamera is
removed from those machines. So these parts left the package; the
libcamera route's files above stayed:

| Part | Installed as (up to 20261119.2) | Who read it |
|---|---|---|
| Colour presets | `/usr/share/hyprnux/camera/presets/` | a program that names them |
| `hyprnux-camera-calib` and `BSD-2-Clause.txt` | `/usr/bin/hyprnux-camera-calib`, `/usr/share/licenses/hyprnux-camera-tuning/` | a person calibrating a libcamera tuning file |
| `hyprnux-camera-preview` | `/usr/bin/hyprnux-camera-preview` | the Camera page's « Open preview » (libcamera nodes only) |
| `hyprnux-camera-video` | `/usr/lib/hyprnux-camera/hyprnux-camera-video` | Settings' `video` control (libcamera nodes only) |
| The Camera page of Settings and its signing hook | `/usr/share/hyprnux/settings.d/hyprnux-camera/` | Settings; it wrote the user's `software-isp.conf` |

On the update, pacman removes those files. Their sources are in git at
`20261119.2` (commit `823fea4ec`, folder `packages/hyprnux-camera-tuning/`)
with their tests and their documentation.

## What it installs

| Installed as | What it is |
|---|---|
| `/usr/share/wireplumber/wireplumber.conf.d/50-hyprnux-camera.conf` | WirePlumber rules: no device for the raw IPU6 nodes (both routes); the front libcamera camera first and no infrared libcamera device (libcamera route) |
| `/etc/libcamera/ipa/simple/<sensor>.yaml`, `/etc/libcamera/ipa/softisp/<sensor>.yaml` | libcamera tuning for each sensor of `sensors/` (`backup`; libcamera route) |
| `/usr/share/hyprnux/camera/software-isp.conf` | Settings of libcamera's software ISP (libcamera route) |
| `/usr/lib/systemd/user/wireplumber.service.d/50-hyprnux-camera-isp.conf` | WirePlumber's software ISP gets the Mesa EGL only (libcamera route) |
| `/usr/lib/firefox/browser/defaults/preferences/hyprnux-camera.js` | Firefox: camera through PipeWire |
| `/etc/zen/defaults/pref/hyprnux-camera.js` | Zen: the same (`backup`) |
| `/etc/chromium-flags.conf` | Chromium: camera through PipeWire (`backup`) |
| `/usr/lib/udev/rules.d/70-hyprnux-camera-i2c.rules` | The `/dev/i2c-N` node of a camera bus: root only |
| `/usr/lib/hyprnux-camera/i2c-camera-bus` | The rule's helper: is this bus a camera bus, and closing its node |
| `/usr/lib/hyprnux-camera/check-i2c-rights` | Checks the rights of every `/dev/i2c-N` (read only) |

`depends`: `wireplumber` (reads the rule; brings `pipewire`, whose
`spa-json-dump` `check()` runs), `systemd` (udev runs the I2C rule,
`udevadm verify` checks it), `acl` (`setfacl` in the helper, `getfacl` in
the check), `bash`, `coreutils` and `util-linux` (`logger`) for the two
scripts. No browser is a dependency.

## WirePlumber rules

`/usr/share/wireplumber/wireplumber.conf.d/50-hyprnux-camera.conf`, two
sections, each rule with its cause and effect in its comments:

- `monitor.libcamera.rules`, for the libcamera route (see « The libcamera
  route »): a node whose `node.name` starts with `libcamera_input` and whose
  `api.libcamera.location` is `front` gets `priority.session = 1100`, and a
  libcamera device whose `device.product.name` or `device.description` is
  `hm1092` (the infrared sensor; two match objects, each with `device.api`
  `libcamera`, one is enough, and neither property is proven at libcamera)
  gets `device.disabled = true`. On the stack route nothing reads
  this section: the stack's `52-hyprnux-camera-stack.conf` turns the
  libcamera monitor off.
- `monitor.v4l2.rules`, for both routes: the raw IPU6 capture nodes, below.

**Cause.** Measured on 2026-11-16 on a laptop with this camera, WirePlumber
0.5.19 and PipeWire 1.6.11, read only: WirePlumber listed 48 V4L2 devices of
driver `isys` (« Intel IPU6 ISYS Capture 0 » to « 47 », `/dev/video1` to
`/dev/video48`) without any node. They clutter `wpctl status` and device
lists. They had no node then because their device numbers belonged to the
libcamera camera (`lib/monitor-utils.lua`, the arbitration between V4L2 and
libcamera). Without libcamera nothing claims them, so the V4L2 monitor
could also make a source of each one (not measured): the rule matters more
on a machine that runs the Hyprnux camera stack.

**What it does.** `monitor.v4l2.rules`: a device whose
`device.product.name` is `ipu6` gets `device.disabled = true`, read in
`monitors/v4l2/create-device.lua`: WirePlumber does not create it. It acts
on devices, and WirePlumber applies it before the device is opened, to the
properties PipeWire's udev enumerator gives (`spa/plugins/v4l2/v4l2-udev.c`,
`emit_object_info()`). Those include `device.product.name`: udev's model
name, or else its `ID_V4L_PRODUCT`; it is `ipu6` on the 48 IPU6 device
objects measured, and on nothing else. They do not include
`api.v4l2.cap.driver` or `api.v4l2.cap.card`: the opened device adds those
later (`spa/plugins/v4l2/v4l2-device.c`, `emit_info()`), so a rule on them
matches nothing, even though `pw-dump` shows them. A USB webcam carries its
model name from udev and v4l2loopback its own card name (« Dummy video
device (0x0000) » measured): neither is matched.

- No udev rule and no right change: the camera service (the stack's
  daemon, or libcamera) still opens every node, and face recognition
  (`gazed`, root) reads the infrared capture node directly over V4L2.
- An application that opens `/dev/video*` itself still sees the raw nodes
  (see « Applications that read V4L2 directly »).
- No priority is set for the stack. Its node « Hyprnux Camera » carries
  `priority.session` 2000, above any V4L2 source (1000 at most); the 1100
  of `monitor.libcamera.rules` only reaches a libcamera node.

**How to undo it.** WirePlumber reads the `wireplumber.conf.d` fragments
from `/usr/share/wireplumber`, then `/etc/wireplumber`, then
`~/.config/wireplumber`, and a fragment with the same file name in a higher
priority folder hides the lower one. So a copy of this file, named
`50-hyprnux-camera.conf`, in `~/.config/wireplumber/wireplumber.conf.d/`
(one user) or `/etc/wireplumber/wireplumber.conf.d/` (every user), with the
array of the unwanted rule left empty (`monitor.v4l2.rules = [ ]`),
replaces it. It takes effect when WirePlumber next starts.

**Proof.** `check()` runs `tests/test-wireplumber-conf.sh`, which checks the
two sections, once each; the front camera's three settings, the infrared
rule's `device.product.name = "hm1092"` and `device.description =
"hm1092"` and `device.product.name = "ipu6"` (each a whole line, once);
`device.api = "libcamera"` twice; the exact run of lines of the two match
objects (`{`, api, name, `}`, `{`, api, description, `}`);
`device.disabled = true` twice; that the libcamera rules sit in
`monitor.libcamera.rules` and the IPU6 rule in `monitor.v4l2.rules`; that
no priority but the 1100 is set and no node is disabled; that no line
names a path or a bus of one machine; that no product name but `ipu6` and
`hm1092` is matched and no description but `hm1092`; that no rule matches
an `api.v4l2.cap.*` key; that
brackets, braces and strings balance; and that PipeWire's `spa-json-dump`
parses the file. The file without its libcamera section (`20261120.1`)
fails it. After the install and WirePlumber's next start, read
only: `pw-dump` lists no device with `device.product.name` `ipu6`, and
WirePlumber's journal has one notice « V4L2 device … disabled » per IPU6
node; on the libcamera route, the libcamera node has `priority.session`
1100 and no libcamera device has the model `hm1092`.

**When it takes effect.** At WirePlumber's next start (the next login
session). The package restarts nothing.

**When to remove it.**

- `monitor.libcamera.rules`: when no IPU6 machine stays on libcamera, or
  when WirePlumber ranks a built-in libcamera camera above a V4L2 device on
  `/dev/video0` by itself and libcamera no longer makes a camera of the
  infrared sensor.
- `monitor.v4l2.rules`: when WirePlumber or PipeWire no longer creates a
  device for the IPU6 capture nodes, or the kernel no longer exposes them
  as V4L2 devices. Check: without the rule, `pw-dump` lists no device of
  driver `isys`. Also when udev names these nodes otherwise
  (`device.product.name` no longer `ipu6`): the rule then matches nothing
  and must change or go.

## Browsers

Without PipeWire, a browser opens the camera through V4L2 and lists the raw
nodes of the Intel IPU (dozens of « ipu6 » entries), none of which gives a
picture. Through PipeWire it sees one camera, already processed by the
camera service (« Hyprnux Camera » on the stack).

- **Firefox** ships `media.webrtc.camera.allow-pipewire` off
  (`StaticPrefList.yaml` of Firefox 160: `value: false`, `mirror: once`, so
  it is read when the browser starts). Firefox reads every `.js` file in
  `/usr/lib/firefox/browser/defaults/preferences/`, the folder where Arch's
  `firefox` keeps its `vendor.js`; `pref()` there sets the default value
  only.
- **Zen** inherits the same pref and default (its 1.23.2b release is built on
  Firefox 157, where the value is `false` too). It reads
  `/etc/zen/defaults/pref/*.js` after its own defaults, the folder
  `hyprnux-zen-defaults` already uses. That path holds for any Zen install
  folder.
- **Chromium** ships the `WebRtcPipeWireCamera` feature off (« PipeWire
  Camera support » in `chrome://flags`); we found no Chromium policy for it.
  Arch's launcher (`/usr/bin/chromium`) reads `/etc/chromium-flags.conf` for
  every user, then the user's `~/.config/chromium-flags.conf`; lines starting
  with `#` are skipped (`chromium --help` lists both files). This package
  owns `/etc/chromium-flags.conf`, so:
  - an existing `/etc/chromium-flags.conf` that no package owns stops the
    install (pacman: « exists in filesystem »): merge its lines into this
    one afterwards;
  - when several flag files pass `--enable-features`, Chromium may keep only
    the last one: a user file with its own `--enable-features` should list
    `WebRtcPipeWireCamera` too;
  - once another Hyprnux package needs Chromium flags for every machine,
    that line moves to it.
- Google Chrome (AUR) and other Chromium builds have their own launchers and
  do not read this file.

No browser is a dependency: a file for a browser that is not installed is
never read. The browsers read their setting at start: restart them after the
install.

The first comment lines of `hyprnux-camera.js` and `chromium-flags.conf`
still name `hyprnux-camera-ov08x40` and libcamera. Both are `backup` files
under `/etc`: a change would put a `.pacnew` next to every copy a user
edited, for a comment. They change the next time their settings change.

### Applications that read V4L2 directly

Applications that open `/dev/video*` themselves (many Electron apps without
the PipeWire camera feature, older video call clients) still see only the
raw IPU nodes: no picture. Nothing here changes that. The options, none of
them set up by this package:

- `hyprnux-camera-relay`: a V4L2 loopback device fed from PipeWire; every
  app sees one ordinary camera node;
- `pw-v4l2 <app>` (package `pipewire-v4l2`): the app's V4L2 calls go to
  PipeWire, per app;
- Electron apps built on a recent Chromium also accept
  `--enable-features=WebRtcPipeWireCamera`, through their own flags.

## Camera I2C buses: root only

### Cause

- i2c-tools' `45-i2c-tools.rules` gives every `/dev/i2c-N` to the `i2c`
  group, mode 0660: `KERNEL=="i2c-[0-9]*", GROUP="i2c", MODE="0660"`. A user
  in that group (ddcutil users are) can open the bus of the camera too.
- On that node, `I2C_SLAVE_FORCE` takes an address a driver already holds,
  and the ioctl checks no capability: the rights on the node are the only
  lock (`drivers/i2c/i2c-dev.c`, lines 409-418, kernel v7.3.4). Raw writes
  can then set the sensor's registers around its driver.
- The IPU6 input system opens its firmware stream, with its buffers, before
  it starts the sensor (`drivers/media/pci/intel/ipu6/ipu6-isys-video.c`,
  line 1029, then 1038, kernel v7.3.4). A sensor already started by raw I2C
  writes can deliver frames into that stream before anything on the sensor's
  side refuses the start.
- On laptops whose camera sits behind Intel's USB-IO bridge (`usbio-i2c.*`
  buses), the controller that drives the privacy LED is a client of the same
  bridge as the sensors: raw writes there could touch the LED too.

Not measured, from the sources only: at rest the sensor is runtime
suspended (power and reset off), and a write then reaches nothing.

### What the rule does

`70-hyprnux-camera-i2c.rules` comes after `45-i2c-tools.rules` and
`60-ddcutil-i2c.rules` and before `73-seat-late.rules` (which turns the
`uaccess` tag into an ACL). A camera bus gets `OWNER:="root"`,
`GROUP:="root"`, `MODE:="0600"` (`:=` so that no later rule changes them) and
`TAG-="uaccess"`, three ways:

1. **Intel's USB-IO bridge**: an `i2c-dev` node whose adapter is named
   `usbio-i2c.*`. The bridge only carries the camera; this needs no driver
   loaded, so the node is closed from the start.
2. **Any bus, camera already bound**: for every `i2c-dev` node,
   `PROGRAM=="/usr/lib/hyprnux-camera/i2c-camera-bus %k"`, which succeeds
   when a client of that adapter (also behind an I2C mux) has a
   `video4linux/` folder: a V4L2 subdevice, which a sensor's or lens motor's
   driver registers once bound.
3. **Any bus, camera bound later**: when a `v4l-subdev*` node appears under
   an I2C client, `RUN+="/usr/lib/hyprnux-camera/i2c-camera-bus --lock %p"`
   makes the `/dev/i2c-N` of its bus (and of the buses above a mux) root:root
   0600 and drops its ACL (`setfacl -b`), if the node already exists.

Between the bus node and the sensor's driver, ways 2 and 3 leave a short
window at boot where a camera bus outside the USB-IO bridge still has its
i2c-tools rights; way 1 has none.

Known weak point of that window, on a machine without the USB-IO bridge: a
member of the `i2c` group can open the camera bus before the sensor's driver
is bound, and keep that file open after the rule closes the node. Closing a
node changes who can open it, not who already has it open: that process can
still write the bus until it closes it or the machine restarts.
`check-i2c-rights` checks the rights, not open files; `sudo fuser -v
/dev/i2c-N` lists who holds a bus open. Laptops with the USB-IO bridge do not
have this window (way 1).

`i2c-camera-bus` reads sysfs only and writes nothing on any bus. It takes a
bus (`i2c-N`) or a sysfs path under `/devices/`, nothing else, and with
`--lock` it only acts on a bus it classes as a camera bus. It logs one line
per closed node (`journalctl -b -o cat -t hyprnux-camera-i2c`).

### What does not change

- The display buses (graphics card, DisplayPort AUX): `i2c` group, 0660, and
  ddcutil's `uaccess` ACL for the seat's user. ddcutil works as before.
- Touchpads, touchscreens, the SMBus and every other bus: `i2c` group, 0660.
- The camera itself: the camera service and the V4L2 nodes never use
  `/dev/i2c-N`.

### Proof

- At build, `check()` runs `tests/test-i2c-camera-bus.sh` on a fake sysfs
  and `/dev`: a USB-IO bridge bus, a bus with a sensor, a sensor behind a
  mux, a touchpad bus, a graphics card bus. It checks the classing, that
  `--lock` refuses bad arguments, a non-camera bus and a subdevice on no I2C
  bus, follows no symlinked node, and makes a camera node 0600 without ACL.
  Then `udevadm verify` checks the rule.
- After the install and a reboot, `check-i2c-rights` checks the real nodes.
  Before the install, on a laptop with the USB-IO bridge, it failed for the
  two camera buses (`root:i2c 660`) and passed for the 21 others.

### Check

```bash
/usr/lib/hyprnux-camera/check-i2c-rights
```

As your user, after a reboot: one line per bus, every one `OK`, exit 0. A
camera bus reads `camera root:root 600 acl=no OK`.

### When to remove it

When i2c-tools or the kernel no longer give raw access to a camera bus to a
group of users: check `45-i2c-tools.rules` (and any rule after it) and the
rights of the `/dev/i2c-N` of a camera bridge without this package.

## On which machines

Every file acts on every machine this package is installed on:

- the V4L2 rule keeps the raw capture nodes of any Intel IPU6 out of
  WirePlumber's devices; a machine without them is not matched;
- the libcamera route's files act only where libcamera runs: a tuning file
  only when a sensor of its model is there, the rest only with
  `hyprnux-camera` and WirePlumber's libcamera monitor;
- the browser files make Firefox, Zen and Chromium take every camera through
  PipeWire and the camera portal, a USB webcam too;
- the I2C rule closes only the buses that carry a camera; every other bus
  keeps its rights.

So `hyprnux-camera-tuning` is not part of `hyprnux-desktop` nor of the
installer image. It comes with the camera service of an IPU6 camera:
`hyprnux-camera-stack` depends on it (droplet `camera-ov08x40-cvs`), and the
droplet `camera-ipu6` (v2) installs it on every IPU6 machine, which both
routes require. A machine whose camera works as
an ordinary V4L2 device (USB webcam) does not need it.

## Sources

Every file is Hyprnux's (CC0-1.0); nothing is downloaded.

| File | What it is | sha256 |
|---|---|---|
| `hyprnux-camera.js` | Firefox and Zen default pref | `27bac88dc418dcfabe5ea4b18873d534ca645dd8bfdd1a9dead31edab286696a` |
| `chromium-flags.conf` | Chromium flags | `8140f94743a31eb41ce2d54b6a01e9b6f33752af6740ad1b30ddda6550aebf15` |
| `70-hyprnux-camera-i2c.rules` | udev rule: camera I2C buses root only | `c0731fb1c039eefd26fdfb2e7a6ca50bc67b4f5a16ddeb424181cc2783471023` |
| `i2c-camera-bus` | The rule's helper | `33b1bcd3f3ceb4dd40923c3ee987596e5bea068d8fcef5939ae5278b4f4ca9d0` |
| `check-i2c-rights.sh` | Check of the rights of every bus | `476de01506486ebbd9011565117281a04ef616871a569e6a57eab2e41689957b` |
| `50-hyprnux-camera.conf` | WirePlumber rules | `2fb148e7dcd4fafc43e3c79f92c46a77ecbde91a6ba05033931aba2de6bddc5c` |
| `50-hyprnux-camera-isp.conf` | WirePlumber drop-in: Mesa EGL for the software ISP | `5ddea67b5763023694625490ee1f78b3e1be12a298e5c38b89ce8131e8efc332` |
| `software-isp.conf` | Settings of libcamera's software ISP | `a2e49cfd6a1f1443a330e1a22b428f1983b674e0788733d96427fae508b8c0eb` |
| `sensors/ov08x40/ov08x40.yaml` | libcamera tuning of the OV08X40 | `d9172356bffb1ced0f16f40f5bf6070b3b7e9899aba491da79cfbaba41ee0c9b` |
| `tests/test-i2c-camera-bus.sh` | Build test of the helper | `0bcdeb995c1092c4b66a22976877e14dc716c8ce8992e69228aef5bf40347715` |
| `tests/test-software-isp-conf.sh` | Build test of `software-isp.conf` | `d37475167ccd76cd7d2a12ae2ebc45fed312546ced54b8b45b7ceb7e7a683a08` |
| `tests/test-wireplumber-conf.sh` | Build test of `50-hyprnux-camera.conf` | `cdcd4cdf7bbed47b7b46fd94dd605cd1f0dc3669c4b8610383729349b34e5023` |

All but the files under `sensors/` and `tests/` are in the PKGBUILD's
`sha256sums`. `package()` and `check()` read those two folders from the
tree it is built from, which
`scripts/build-package.sh` exports from one commit: the commit is what they
are checked against.

## Build, install, check

```bash
scripts/build-package.sh hyprnux-camera-tuning
```

It builds in a second (`arch=('any')`) and needs no signing key: the
Camera page and its signing hook left in `20261120.1`. On a machine that
switches to the camera stack, it is installed in the same pacman
transaction as `hyprnux-camera-stack`, `hyprnux-camera-relay` and
`hyprnux-camera-dkms` (see `hyprnux-camera-stack`'s README).

After the install and the next start of WirePlumber:

- `wpctl status` lists no « Intel IPU6 ISYS Capture » device;
- in Firefox and Zen, `about:config` shows
  `media.webrtc.camera.allow-pipewire` as `true`, unchanged by the user; in
  Chromium, `chrome://version` shows `--enable-features=WebRtcPipeWireCamera`
  on its command line;
- after a reboot, `/usr/lib/hyprnux-camera/check-i2c-rights` reads `OK` for
  every bus.

If `hyprnux-camera-ov08x40` is still installed, pacman asks to remove it
(`conflicts`): answer yes.

## When to remove each part

A part that is no longer needed comes out of this package in its next
release: its file and its lines in the PKGBUILD. When no part is left,
`sudo pacman -R hyprnux-camera-tuning` removes the package; an edited browser
or tuning file is kept as `.pacsave`.

- The WirePlumber rules: see « WirePlumber rules », « When to remove it ».
- The libcamera tuning files, `software-isp.conf` and the EGL drop-in: when
  no IPU6 machine stays on libcamera (droplet `camera-ipu6-libcamera`
  gone), or each one on its own once libcamera does the same by default.
- The browser files: when Firefox and Zen turn
  `media.webrtc.camera.allow-pipewire` on by default and Chromium turns
  `WebRtcPipeWireCamera` on.
- The I2C rule, its helper and its check: see « Camera I2C buses: root
  only », « When to remove it ».
