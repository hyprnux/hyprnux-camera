---
title: hyprnux-camera-stack
description: "The Hyprnux camera stack: what the package installs, the two user services, the folders it uses, how to check it and how to remove it."
audience: user
---

# hyprnux-camera-stack

Installed as `/usr/share/doc/hyprnux-camera-stack/README.md`.

Hyprnux's own camera stack for laptops with an Intel IPU6 camera. A daemon
drives the camera and turns its raw picture into a normal one on the Intel
GPU. A relay then publishes that picture in PipeWire as **Hyprnux Camera**,
where browsers, video-call applications and screen recorders find it.

It runs on every Intel IPU6 the kernel's `intel-ipu6` driver binds (PCI
8086:7d19, a75d, 462e, 465d, 4e19 and 9a19; not the IPU7). The colour
sensor is found in the camera graph, straight on the IPU6 or behind the
Intel CVS bridge (the OmniVision OV08X40 of 8086:7d19). A sensor the
package ships a file for gets its values from that file: the OV08X40's
are measured; the OV02E10, OV02C10, OV01A10, OV2740 and Hi-556 files
hold their kernel drivers' values, each with its driver line, and the
same neutral values as below where the driver says nothing. Another
colour sensor is described from its driver, with neutral values where
the driver says nothing, so it still gives a picture, straight on the IPU6
or behind the Intel CVS bridge (when the bridge's file does not list it, the
journal says so and the sensor's own modes pass); a sensor the stack has not been measured on starts
with generic values (see "Refining a sensor"). An infrared or monochrome
sensor is never taken as the colour camera. A camera the stack cannot serve
gets one sentence in the journal (what happened and what to do) and a short
message in the Camera page of Settings. It
replaces libcamera for the sensors it has been measured on; the other
sensors keep libcamera as their fallback when it is installed (see
"libcamera and the measured sensors").

Applications get the sensor's full image (3852x2176 on the OV08X40,
1928x1088 on the OV02E10) and every standard size inside it, down to
1280x720 (`min-size`, down to 320x240 with "off"), each made by scaling
the whole picture, never by cropping it: a browser no longer opens the
camera at 640x480. An application that asks for no size gets the
smallest of them from 1280x720 up. An application that fixes a whole
number of images per second (28 for 200/7) receives the sensor's real
cadence, and each image's timestamp carries it.

## What the package installs

| Path | What it is |
|---|---|
| `/usr/bin/hyprnux-camera-stack` | The camera daemon. |
| `/usr/bin/hyprnux-camera-stack-relay` | The relay that publishes the camera in PipeWire. |
| `/usr/bin/hyprnux-camera-stack-tool` | Checks a settings file (`settings --check FILE`), answers the Camera page (`settings provider`), prints a sensor's starting file (`sensor-file SENSOR`), or the colour matrix a settings file gives for one light (`sensor-file --config FILE --kelvin K`), renders a test scene with a preset (`isp-render --preset NAME`), and runs the benches. |
| `/usr/bin/hyprnux-camera-stack-preview` | The preview window of the Camera page's **Open preview** button: the colour camera and the infrared sensor. |
| `/usr/share/hyprnux/settings.d/hyprnux-camera/` | The Camera page and the Sensor calibration page of Settings, their translations, and their attestation. |
| `/usr/lib/hyprnux-camera-stack/settings-provider` | Starts `hyprnux-camera-stack-tool settings provider` for Settings. |
| `/usr/share/hyprnux/camera/config.toml` | The settings the package ships. Do not edit it: see `config.md`. |
| `/usr/share/hyprnux/camera/presets/` | The presets the package ships: `natural`, `vivid`, `faithful`, `contrasted`, `relief` and `contrast-1.15`. |
| `/usr/share/hyprnux/camera/sensors/ov08x40.toml` | The sensor's image data that can differ from one camera to another: its colour matrices, and the place for its white locus and lens shading. |
| `/usr/share/hyprnux/camera/sensor-defaults/unmeasured.toml` | The generic starting values (`matrix = 1`) of a sensor that has no file of its own and that the stack has not been measured on. Do not edit it: see `config.md`. |
| `/usr/share/hyprnux/camera/sensor-defaults/ov02e10.toml` | The settings the package ships for the OV02E10 camera alone (values tuned by eye, to be reviewed after a measurement). Do not edit it: see `config.md`. |
| `/usr/share/hyprnux/camera/sensors/`, `bridges/`, `platforms/` | The descriptions of the sensors (`ov08x40`, `ov02e10`, `ov02c10`, `ov01a10`, `ov2740`, `hi556`), the bridge chip and the IPU6. |
| `/usr/share/hyprnux/camera/measured-sensors.toml` | The sensors the stack has been measured on. See "libcamera and the measured sensors". |
| `/usr/lib/systemd/user/hyprnux-camera-stack.service` | The daemon's user service. |
| `/usr/lib/systemd/user/hyprnux-camera-stack-relay.service` | The relay's user service. |
| `/usr/lib/systemd/user/pipewire.service.wants/`, `hyprnux-session.target.wants/` | Links that start the relay with PipeWire and with each Hyprnux session. |
| `/usr/share/wireplumber/wireplumber.conf.d/52-hyprnux-camera-stack.conf` | Disables WirePlumber's libcamera device of each sensor the stack has been measured on (the OV08X40 today), so that sensor has one node in PipeWire when the rule matches. The other sensors keep libcamera as their fallback. See "libcamera and the measured sensors". |
| `/usr/share/doc/hyprnux-camera-stack/config.md`, `config.fr.md` | Every camera setting, in English and in French. |

## How it starts

Both services are **user** services: they run as you, in your session.

- The relay starts by itself at login, and again whenever PipeWire starts
  again. The package ships the links that do it, so there is nothing to
  enable.
- The relay starts the daemon. The daemon only accepts a relay that runs as
  the same user as itself.
- On a computer without an Intel IPU6, neither service starts, and neither
  fails.

## libcamera and the measured sensors

The package does not turn WirePlumber's libcamera monitor off. It disables
only the libcamera **device** of each sensor the stack has been measured on,
one rule per sensor, the way `50-hyprnux-camera.conf` (package
`hyprnux-camera-tuning`) disables the infrared sensor's device.

- The list is `data/measured-sensors.toml` in the package source: today
  `ov08x40` alone. A sensor enters it only after the stack has been measured
  on it (see the file's header). The package installs it as
  `/usr/share/hyprnux/camera/measured-sensors.toml`, and the daemon reads it
  to decide whether it may list the OV08X40 when it cannot read the camera
  graph (see "What the daemon lists").
- `packaging/wireplumber/52-hyprnux-camera-stack.conf` is made from that
  list by `measured::fragment` (crate `hyprnux-camera-stack-sensor`) and
  stays a committed file. The test `tests/wireplumber.rs` of that crate
  fails when the two differ, and says how to put the file right. A sensor
  that is not listed (the OV02E10, the Hi-556, any other) has no rule.
- On a computer with `pipewire-libcamera` installed, a sensor that is not
  listed keeps its libcamera device: applications then see two cameras, the
  stack's (`priority.session` 2000) and libcamera's (1100 at most). That is
  intended: libcamera stays the fallback until the stack has been measured
  on the sensor.
- Limits, not measured: the libcamera monitor now loads whenever
  `pipewire-libcamera` is installed, and libcamera lists the cameras before
  the rule applies, so it still looks at a measured sensor once at
  WirePlumber's start. What that does to a running stream of the stack is
  not known. The OV08X40 rule looks for the name `ov08x40` on
  `device.product.name` or on `device.description` of the libcamera device.
  The description was seen with that value on a computer with libcamera
  (2026-11-19); the product name is deduced from the infrared sensor's rule.
  A wrong name disables nothing: that sensor then has two nodes.
- WirePlumber reads the rule at its next start; the package restarts
  nothing. To undo it, copy the file under the same
  name into `/etc/wireplumber/wireplumber.conf.d/` (every user) or
  `~/.config/wireplumber/wireplumber.conf.d/` (one user), with
  `monitor.libcamera.rules = [ ]`; the file's header says how to turn the
  whole monitor off again.

## What the daemon lists

The daemon lists no camera when it starts. It reads the camera graph when a
client first asks for the cameras or opens one, and again at each such
request for as long as it has read no camera. Nothing else makes it read the
graph again: it has no timer and does not watch the graph, so a camera it
has read stays listed until the daemon restarts.

- A colour sensor found in the graph is listed.
- When the graph cannot be read, the daemon lists nothing, with one
  exception: the OV08X40 behind the CVS is listed anyway when the sensor is
  in `measured-sensors.toml` **and** its driver is bound to a device (a
  graph that was read and holds the OV08X40 proves it; otherwise the daemon
  looks for a device link in `/sys/bus/*/drivers/ov08x40/`). A driver that is
  loaded and bound to nothing, or a sensor the stack has not been measured
  on, lists nothing. The journal says which case it was.
- Each time what is listed changes, the daemon tells every client that may
  list cameras, the one that asked included, with a `CameraChanged` message
  (added, removed or changed), right after its answer. Nothing is said at
  start.

The file `$XDG_RUNTIME_DIR/hyprnux-camera-stack/served` (mode 0600) says what
is listed and why, as `key=value` lines:

```
serves=yes
reason=ok
sensor=ov08x40
colour=free
quad=yes
defaults=common
digital=yes
clamp=no
pid=1234
```

- `serves`: `yes` when a camera is listed, `no` when none is.
- `reason`: how the last read of the graph ended. `ok`; `no-camera` (the
  graph holds no colour sensor); `unread` (the graph, or the files that walk
  it, could not be read, or nothing has been read yet); `link-off` (the
  sensor's data link is off); `unknown-part` (a part of the graph the stack
  has no file for); `busy` (another process holds the graph);
  `stock-driver` (the sensor sits behind a bridge whose drivers must be the
  DKMS build and the modules loaded are the kernel's own, or cannot be told
  apart: nothing is listed, since the camera light would not turn on).
  `serves` and `reason` are independent: the OV08X40 can be listed while the
  reason is `unread`.
- `sensor`: the sensor read in the graph. Absent when nothing is listed, and
  for a camera listed without a read.
- `colour`: `file` when a calibration file exists for the camera listed,
  `free` when none does. Absent when nothing is listed. It is worked out
  when the file is written, so a calibration added later shows at the next
  read of the graph.
- `quad` (optional): `yes` when the sensor listed has a pattern correction
  field, `no` when it has none. It is a capacity of the sensor, known as
  soon as the graph is read, with no stream open; absent when nothing is
  listed. `yes` does not promise that the pattern is corrected on the
  stream that runs: the light path, the sense front and a sensor file of
  the user can leave the field unused. A value this version does not know
  reads as unknown.
- `defaults`: `sensor` when a defaults file is in force for the camera
  listed (`sensor-defaults/<sensor>.toml` of the shipped folder, holding at
  least one setting the sensor level accepts), `common` otherwise, and
  always `common` when nothing is listed. Like `colour`, it is worked out
  when the file is written. A value this version does not know reads as
  `common`: the file stays believed for its other lines.
- `digital` (optional): `yes` when the sensor has a digital gain the stack
  can drive (the four levels of `digital-gain` then mean something), `no`
  when it has none. The daemon learns it when a stream starts, so the line
  is absent before the first stream and for a camera with no read. A value
  this version does not know reads as unknown.
- `clamp` (optional): `yes` when the manual `gain` asked for is beyond the
  sensor's bound, so that the camera uses the next level down (the note the
  journal gives), `no` when it is inside. It is known only while a stream is
  open, refreshed at its start and each time the settings reload; absent
  otherwise. Neither line changes what the daemon does with a value out of
  bounds. A file without `quad`, `digital` and `clamp` still reads.
- `pid`: the daemon's process id.

The daemon writes the file once it listens, replaces it whole each time what
it says changes, and removes it when its main loop ends. A daemon that is
killed leaves it, and the next one replaces it at start. When the file
cannot be written, the daemon goes on and says so in the journal.

### The driver guard

Behind the Intel CVS bridge, the kernel's own `intel_cvs` and `ov08x40`
modules mean the camera light would not turn on. The fixed drivers come from the DKMS
package of this project, built for the running kernel series. The daemon
therefore refuses to list, or to stream from, a sensor served through that
bridge unless the modules are the DKMS build. The bridge file names them
(`dkms:` in `data/bridges/`); for the OV08X40 that is `intel_cvs` and
`ov08x40`, for another sensor behind the bridge `intel_cvs` alone, whether
or not the bridge file lists that sensor (a sensor the file does not list
passes with its own modes, and is held to the same drivers).

A bridge file holds a sensor in two cases, and asks the same modules in
both:

- the camera graph shows the bridge: the path goes through the entity the
  file names;
- the sensor is named in the file's `dkms` and the bridge's driver is
  loaded (`/sys/module/<driver>` exists), whether the graph shows the bridge
  or not: a sensor straight on the receiver, or behind an entity no file
  names, as when the kernel's driver names the bridge another way or fails
  to register it. A machine that has not loaded the bridge's driver has not
  the chip, and nothing is asked of it. A sensor the file does not name is
  asked nothing without the bridge.

A module passes when `/sys/module/<module>/taint` can be read and holds `O`
(out-of-tree), **and** `/usr/lib/modules/<release>/updates/dkms/` holds
`<module>.ko`, `.ko.zst`, `.ko.xz` or `.ko.gz` for the running kernel
(`/proc/sys/kernel/osrelease`). If `/usr/lib/modules/<release>` is gone (a
system update replaced the kernel and removed the tree of the one still
running, so the loaded modules are the ones from before the update), the `O`
taint alone is enough: a kernel's own module never holds it. A module that is
not loaded, has no taint, or has no DKMS file for this kernel is refused, and
so is any read that fails, including the read of whether the driver is
loaded: the guard asks for proof and treats doubt as a refusal. The check
runs when the graph is read, again just before a stream starts, and before
the OV08X40 is listed without a read of the graph (the phantom camera, only
on a machine whose `intel_cvs` is loaded). Nothing, no option, setting or
variable, turns it off.

What you see: no camera is listed, `served` says `reason=stock-driver`, the
journal says which module is not the DKMS build and that the camera light
would not turn on, and the Camera page shows « Camera blocked: its light
would not turn on. » with « Update the system, then restart. ». The line is
`<sensor> behind <bridge entity>: refused, <module> is not the DKMS build
(<why>); ...` when the graph shows the bridge, and `<sensor>: refused,
<driver> is loaded and <module> is not the DKMS build (<why>); ...` when it
does not. To get out, update the system so that the DKMS package builds for
the running kernel, then restart: the daemon reads the graph again at the
next request.

## Folders it uses

| Folder | What is in it |
|---|---|
| `$XDG_RUNTIME_DIR/hyprnux-camera-stack/` | The socket between the daemon and the relay, and `served`, the file that says what the daemon lists and why (see "What the daemon lists"). |
| `~/.local/state/hyprnux-camera-stack/` | The map of the sensor's defective pixels, found while the camera runs; in `probed/`, the description of a sensor without a shipped file, as its driver gave it. |
| `~/.cache/hyprnux-camera-stack/` | The GPU driver's compiled shaders. |
| `~/.config/hyprnux/camera/config.toml` | Your own settings, if you write some (see `config.md`). |
| `~/.config/hyprnux/camera/presets/`, `sensors/` | Your own presets and per-sensor values, if you write some. |
| `/etc/hyprnux/camera/config.toml` | Settings for every user of this computer, if the administrator writes some. |
| `/etc/hyprnux/camera/presets/`, `sensors/`, `calibration/` | Presets, per-sensor values and calibrations for every user of this computer. |

## The Camera page

**Settings → Hardware → Camera** edits your own settings file,
`~/.config/hyprnux/camera/config.toml`, the level the camera reads last
(after `/usr/share/hyprnux/camera/config.toml`, then
`/etc/hyprnux/camera/config.toml`). A missing file reads as empty, and each
control then shows the shipped value (the camera served's own, when its
sensor has defaults: see "Presets and per-sensor files"). A change reaches the running camera,
and the open preview, within a few images (see "Live changes" below).

The page holds every setting of `config.toml`, each range and each choice
the one the camera's reader accepts:

- « Image »: the preset, brightness (+0.75 EV by default), contrast,
  colours and sharpness.
- « Tones » and « Colour tuning »: gamma, vibrance, temperature, green /
  magenta, hue and the colour matrices' strength.
- « Free colours »: the red and blue gains and the six mixes of a free
  matrix (see "Free colour" below), for a camera with no colour calibration.
- « Light »: even out light, the mains frequency, protect bright areas, and
  a white balance that leaves the burnt areas out.
- « Noise »: noise over time and its strength, smoothing, pixel averaging
  (`reduction`) and the sensor's digital gain (`sensor`, `1x`, `2x`, `4x`).
- « Size »: the smallest size offered to applications, 1280x720 unless
  you pick another.
- « Exposure » and « White balance »: auto, locked or manual, with the
  exposure time and gain, slower images in the dark, and the light colour
  in kelvin.
- « Processing »: light or balanced, the light processing's detail, and
  the correction of the sensor's fine pattern.

A control shows only where it acts. Under the **light** processing, the
controls of the balanced one (sharpness, vibrance, strength over time,
smoothing, pixel averaging, the sensor pattern) are hidden, and « Detail »
shows; under **balanced**, « Detail » is hidden. The exposure time and gain
show with a manual exposure, the light colour with a manual white balance.

A control that has no effect on this camera is greyed, not hidden, and says
why under it: the mains frequency and « Slower in the dark » with a manual
exposure, the correction of the sensor's pattern on a sensor that has no
pattern field, the digital gain on a sensor that has none. A control stays
active while the page does not know (no camera served, an older daemon).

The page also says what the camera served is, in a line at the head of the
section it concerns: « Preview » says what is wrong when the camera is not
handled by Hyprnux (no camera found, the camera off, the camera unreadable,
a model not handled yet), with a line of advice to update the system or to
restart when that may help, when it is blocked because its drivers are the
kernel's own (with the advice to update the system and restart), when the
camera service is not running and when another app holds the camera;
« Image » says when the starting values are the sensor's own;
« Colour tuning » says when the colours are not calibrated; « Exposure » and
« Noise » say when a manual gain or a digital level is brought to the
sensor's limit. The provider reads these from the daemon's `served` file at
each read of the page, through six keys that are not lines of
`config.toml`: `state-reason`, `state-quad`, `state-digital`, `state-clamp`,
`state-colour` and `state-defaults`. Only the page reads them: `list` does
not name them and `apply` refuses them. Settings may keep its reading of
the page until `config.toml` changes, so a state that changes after the page
opened can show only at the next change of that file.

- **Preset.** The first control of « Image » picks `none` or a preset. A
  preset's values show on its sliders, and a slider's reset arrow goes back
  to the preset's value; a value you move wins over the preset. The list
  holds the shipped presets, then the computer's and your own
  (`~/.config/hyprnux/camera/presets/`), each by its label; your own
  preset's values show on the sliders too (Settings 0.1.0-17 or later sends
  the page's folder to the provider).

## Presets and per-sensor files

`config.md` describes both, with examples.

- **Presets.** A preset is a named set of settings, `<name>.toml`, in a
  `presets/` folder of any of the three levels; `preset = "<name>"` in a
  `config.toml` picks it. The package ships five styles: `natural` (the
  shipped colour matrices), `vivid` (`natural` with more colour),
  `faithful` (the published colour matrices of the OV08X40 at full
  strength), `contrasted` (`faithful` with deeper blacks and lighter
  whites) and `relief` (a strong look, with light sharpening and
  `flicker = "50"`); and `contrast-1.15`, the contrast of 1.15 alone.
- **Per-sensor files.** `sensors/<sensor>.toml` holds what differs from
  one camera module to another: the colour matrices (used at the strength
  of the `matrix` setting, none by default), the white locus, the lens
  shading, and the sensor's measured black level and noise. Each key wins
  alone, from your file, the computer's file, then the shipped one. A
  sensor with no colour matrices of its own takes a generic one at the
  strength of `matrix`: presets that dose the matrix
  (`natural`, `faithful`, `relief`) therefore now change the image on a
  sensor without colour data, where they changed nothing before. With
  `matrix = 0` nothing changes.
- **Free colour.** `red-gain` and `blue-gain` (0.5 to 2, 1 neutral) scale
  the red and blue white gains; six mixes, `mix-rg`, `mix-rb`, `mix-gr`,
  `mix-gb`, `mix-br`, `mix-bg` (-0.5 to 0.5, 0 neutral), form a free
  matrix. `mix-xy` is the share of channel y added to output x; the
  diagonal makes each row add up to 1. The order is hue after the mixes
  after the sensor's matrix. `digital-gain` has four levels: `sensor`,
  `unity`, `2x` and `4x` (the unity code times 2 or 4, cut to the sensor's
  range). `sensor-file --config FILE --kelvin K` prints the matrix such a
  file gives as `ccm-fallback-kelvin` and `ccm-K` lines of a per-sensor
  file.

- **Sensor defaults.** `sensor-defaults/<sensor>.toml` of the shipped
  folder holds the settings of one sensor that differ from the shipped
  `config.toml`. It is a level of its own, above the shipped file and under
  the computer's (`/etc`) and yours: shipped, sensor, computer, yours. Only
  the shipped folder has it. The package ships one, for the OV02E10; a
  sensor with no file reads the shipped values. A manual pose (`exposure`,
  `exposure-us`, `gain`, `white-balance`, `kelvin`), `min-size` and a preset
  other than `"none"` are not defaults: a line that sets one is ignored,
  with a note, and the other lines stay. The daemon reads the file at a
  stream start and with the shipped `config.toml`, never watching it alone;
  the journal line of the settings says `(sensor)` after a value that comes
  from it. `settings --sensor NAME` shows the settings of a camera with that
  sensor (without it, `settings` takes the camera the daemon serves, unless
  `--data-dir` or `--config-dir` names a folder), the Camera page's
  defaults follow the camera served, and `sensor-file SENSOR --defaults FILE`
  prints the lines of a tuned file that differ from the common defaults, as
  such a file.

`hyprnux-camera-stack-tool settings --check FILE` checks a preset, a
per-sensor file or a sensor's defaults file (a file in a `sensor-defaults`
folder) by the camera's own reader, as it does a `config.toml`.

`isp-render --synthetic 1 --scene chart --size 720p --preset NAME --out DIR`
renders a synthetic scene with a preset, or with `--settings FILE`, read by
that same reader (`--data-dir DIR` names the folder of the shipped
`config.toml` and `presets/`; the install's by default). The render takes the
look and the colour matrices, and names the settings it cannot show. The tests
keep the presets honest: each page control names a test (or says why none can) that proves its key
changes the picture (`tests/page.rs`), no shipped preset repeats the default
or another preset, and a user preset reaches a live stream (`tests/camera.rs`).

## Refining a sensor

A colour sensor without a shipped file still gives a picture: the daemon
reads its modes, timing and gain ranges from its driver, and assumes the
rest, each assumption written in the journal (`journalctl --user -u
hyprnux-camera-stack`): a black level of 64 at 10 bits, an analogue gain
linear in its code with 1x at the smallest code, two frames of delay for
the exposure and the gain, a noise level guessed, not measured (the OV08X40's
model brought to gain 1 and carried to the sensor's own gain range, its
largest analogue code and its held digital gain, in DN at 10 bits), and
neutral colour (no colour matrix of its own,
grey-world white balance, no lens shading). A sensor with no file of its own
that the stack has not been measured on also starts with `matrix = 1`, from
the package's `sensor-defaults/unmeasured.toml`, so the generic colour matrix
applies; the journal says so once (`not measured, generic starting values in
force`). The computer's and your own files still win. It keeps that
description in
`~/.local/state/hyprnux-camera-stack/probed/<sensor>.yaml`.

A tester refines one sensor with one TOML file, `sensors/<sensor>.toml`:

1. Open the camera once in any application, so that the daemon describes
   the sensor (the journal names it, e.g. `ov02e10`). A sensor with a
   shipped file needs no such step.
2. Print a starting file, the values in use now, each commented with where
   it comes from (`[file …]` a shipped file, `[driver]` its driver,
   `[assumption]` a value nobody measured):

   ```
   hyprnux-camera-stack-tool sensor-file ov02e10 > ov02e10.toml
   ```

3. Change the values you measured: `black-level = [R, Gr, Gb, B]` (at the
   bit depth the comment gives), `gain-unity-code`, `delay-exposure`,
   `delay-analogue-gain`, the `noise-*` keys, and colour with `ccm-<kelvin>`,
   `locus-<kelvin>` and `shading-*` (`config.md`). Delete the lines you did
   not measure.
4. Put it in `/etc/hyprnux/camera/sensors/` for every user, or in
   `~/.config/hyprnux/camera/sensors/` for yourself (4096 bytes at most
   there), and check it: `hyprnux-camera-stack-tool settings --check
   ~/.config/hyprnux/camera/sensors/ov02e10.toml`. It applies at the next
   stream start.

For the OV08X40 the Sensor calibration page of Settings (Hardware, with
Advanced settings on, shown while the camera in use has this sensor) does
steps 3 and 4 for your own file: it shows each value the camera uses and
where it comes from (the package, this computer, or you), writes one value
at a time and keeps the other lines and the comments, refuses a value the
camera would ignore, and a reset button per section takes its lines out
again. Any other sensor is still refined with a file written by hand.

To send a refined file back, send it to the Hyprnux team (an issue under
https://github.com/hyprnux, or the contact of https://www.hyprnux.org)
with the laptop's model, the sensor's name, the output of
`journalctl --user -u hyprnux-camera-stack -b | grep -E 'camera |assumed'`
(the sensor's size, rate and assumptions) and how each value was measured.
A sensor with real data then gets its own shipped file.

To check whether the stack serves a camera, record its media graph on the
computer: `for m in /dev/media*; do media-ctl -p -d "$m"; done > graph.txt`.
Then run `hyprnux-camera-stack-tool graph-check graph.txt` (add `--data-dir
DIR` to use another folder of description files). It runs the daemon's own
graph walk and start on a fake kernel and prints one line: `served <sensor>
<size> <entities>` (with what it had to assume for a sensor no file names),
or `refused: <sentence>`, the sentence the daemon would journal. The exit
status is 0 when served and 1 when refused. The kernel is simulated: the line
says what the stack makes of the graph, not that the hardware streams. The
check runs on a simulated kernel and does not go through the driver guard (see
"The driver guard"), which depends on the modules loaded on the machine. A
sensor whose pad shows no format in the recording cannot be judged. Send the
file with a refusal and the part can be added.

Two limits are known. Without a file, the line time probed from the
ov02e10's driver is about 10 % short (13.39 µs against 14.83 µs). The
frame clock replaces that line time after 8 frames for the manual
exposure, the flicker steps and the long frame. The shipped ov2740 file
keeps only its 360 MHz mode.

## Live changes

A saved change applies to the running camera without starting it again,
within a few images: no application loses the camera. The daemon watches
`/usr/share/hyprnux/camera` and `/etc/hyprnux/camera` (with their
`presets/`, `sensors/` and `calibration/` folders); the relay watches your
`~/.config/hyprnux/camera` (with `presets/` and `sensors/`) and sends your
settings to the daemon. Both use inotify: no timer, and a folder that does
not exist yet is watched from its parent until it appears. A file caught
half-written keeps its last good content.

- Most settings act on the next image. `treatment`, `detail`, `temporal`,
  `reduction`, and `black-level` and the `noise-` and `quad-` values of a
  per-sensor file change how the stream is built: the daemon builds the
  new processing beside the running one and switches between two images,
  with one journal line; a build that fails keeps the running one.
- `min-size` changes the sizes offered at once when no application uses
  the camera, otherwise as soon as the last one closes it, never during a
  stream.
- A relay and a daemon of different versions still work together; your
  changes then apply at the next start.

## The light processing

`treatment = "light"` runs the light path: fewer GPU passes, the least
power. It applies the exposure and brightness, contrast,
gamma, colours, the colour matrices, hue, temperature, tint, the white
balance, protect bright areas, even out light, the digital gain, the mains
frequency, noise over time and `detail`. It has no stage for sharpness,
vibrance, smoothing, the strength over time, pixel averaging or the
sensor-pattern correction: those act under `"balanced"`, and under `"light"`
on the streams the balanced processing serves (above 1080p, or in another
format than NV12; see below), and the page always shows them. At 1920x1080,
on a sensor whose file declares a site pattern, the light path reduces each
4x4 block of the sensor with equal weights per colour, which averages that
pattern out without a stage of its own. The light path serves 1280x720 and
1920x1080 in NV12; any other NV12 stream, or a per-sensor black level other
than 64, runs the economy profile, with a journal line: the full processing
with the light path's stages (noise over time, one `detail` step, no
vibrance, the automatic reduction, the sensor pattern always corrected).
Above 1080p (the sensor's full image, 3852x2176, and its reduction to
3840x2160), and for a stream in another format than NV12, the balanced
processing always runs, with every setting; under the choice the page says
"Balanced above 1080p or depending on the app."

The gain moves the smoothing. Under `"light"` (the light path and the
economy profile) it raises `detail`, never lowers it: `"sharp"` becomes
`"natural"` from a gain of 4 and every choice becomes `"smooth"` from a
gain of 8, by steps (a few images at the new level before it takes, a
release at 0.8 of each threshold), each step one live rebuild and one
journal line that says the gain imposes the detail. Under `"balanced"` the
smoothing follows the gain by value, with no rebuild: from a gain of 2 to
the sensor's highest, the spatial reach of `denoise` grows, and
`temporal-strength` grows by up to half (never above 2). At `denoise = 1`,
a gain of 2 or less gives the image it gave before.

## The provider

Settings has no TOML writer yet, so the page names its own:
`configFormat` `hyprnux-camera-toml`, run as
`/usr/lib/hyprnux-camera-stack/settings-provider`, a two-line script that
starts `hyprnux-camera-stack-tool settings provider` (a version 1 page's
provider entry names one program and no arguments). It speaks version 1 of
the Settings provider protocol (`hello`, `accepts`, `get`, `list`,
`apply`, JSON lines).

- **It keeps your file.** A save changes only the keys saved: every other
  byte stays, comments, order, blank lines and a comment after a value
  included. A key the file does not hold yet is added at its end.
- **It refuses what the camera would ignore.** The new content is read by
  the daemon's own reader before Settings writes it: a value out of range or
  of the wrong kind is refused (`value.invalid`), a key the camera does not
  know too (`key.unknown`), and nothing is written.
- **It tells the page what the camera served is.** `get` answers six keys
  that are not lines of the file (`state-reason`, `state-quad`,
  `state-digital`, `state-clamp`, `state-colour`, `state-defaults`), each one
  word, from the daemon's `served` file while the daemon it names runs;
  without a daemon they read `no-daemon` (the reason) and `unknown`, and
  `common` (the defaults). `state-reason` is `ok` whenever the daemon lists a
  camera. `list` does not name them and `apply` refuses them.
- **It only transforms bytes.** Settings reads and writes the file, as you.

The same program serves a second page, Sensor calibration, under the
format `hyprnux-camera-sensor-toml`: your own `sensors/ov08x40.toml`. A key
there is a key of the sensor files, a value is a number or numbers
separated by a comma and a space, and the daemon's own reader of those
files refuses what it would ignore (no second copy of its bounds), as it
does a file over 4096 bytes, the most the relay sends the daemon. `get`
answers the value the file holds (nothing when it holds none), the value in
force without that line as its default, `source-<key>` (`package`,
`computer`, `user` or `none`: which level gives the value now) and
`state-sensor`, the sensor of the camera served (`none` with no camera):
the page is shown only while it reads `ov08x40`. `list` names neither of
the last two.

The day Settings gets a built-in `toml` provider, the page moves to
`configFormat` `toml` and this provider is retired.

## The preview

**Open preview** runs `hyprnux-camera-stack-preview`, the window of the
old `hyprnux-camera-preview` (Python, GTK 4, GStreamer) ported to this
stack:

- **Where.** Hyprland starts it floating, centred on the screen of the
  Settings window, on the same workspace, without taking the focus. It
  stays open when Settings closes. One preview at a time (a lock in
  `$XDG_RUNTIME_DIR`).
- **Colour.** The picture of the node the relay publishes,
  `hyprnux-camera.<camera id>`, read with `pipewiresrc`; when the stack
  has no such node, the picture of the node libcamera serves (the stack's
  settings do not act on it). The bar lists the
  sizes the node offers, largest first, and shows the measured frame
  rate. The window opens at 1920x1080 (at the held size when another
  application holds the camera). The picture is drawn in native pixels,
  one image pixel per screen pixel, when it fits the screen; when it does
  not, one Lanczos pass reduces it, and **Native pixels** shows it
  unreduced with scroll bars.
- **Which sizes.** Only the sizes the node offers, which the key
  `min-size` cuts (see `docs/config.md`): with its default `1280x720`,
  the OV08X40's node offers 6 of its 12 sizes (3852x2176, 3840x2160,
  1920x1080, 1440x1080, 1280x960, 1280x720); the six smaller ones
  (1024x768, 960x540, 854x480, 640x480, 640x360, 320x240) show with
  `min-size = "off"` or a lower minimum. The full image, 3852x2176, is
  wider than a 3840-pixel screen: the window says it is reduced (by about
  0.3 % on a 3840x2400 screen), and **Native pixels** shows it whole with
  scroll bars. While another application holds the camera at a size, that
  is the only size the preview can stream.
- **Settings changes.** The service applies them to the running stream,
  and the relay says so on its node (`hyprnux.camera.live-options` =
  `true`): the picture follows without a restart. Without that property,
  a change of `~/.config/hyprnux/camera/config.toml` restarts the stream,
  so the camera opens again with the new file. On a libcamera node
  nothing restarts: the settings do not act on it.
- **Infrared.** The « Colour / Infrared » list shows the hm1092 infrared
  sensor, read directly (V4L2, 648x368, never through PipeWire), for 30 s
  at most (`--view-seconds` 10 to 90). The illuminator is kept on by a
  press of the driver's keepalive control every 3 s, and `illuminator_1`
  is put back on every way out. Nothing is written to disk.
- **Face unlock first.** The infrared view does not open while the sensor
  streams for another program. Once open, any other open of its nodes
  stops it at once (« Infrared taken by face unlock »), well within the
  2.5 s face unlock waits.

It answers 0 when the window opened, 1 when it did not start, 3 without a
Wayland session of Hyprland, 5 without a camera (neither the stack's node
nor a libcamera one), 6 when a preview is already open, and 7 when
Hyprland refused to start the window (`hyprctl` exits 0 even then, so only
its exact reply `ok` counts). For a trial without a window:
`hyprnux-camera-stack-preview --infrared --no-window --frames 90` prints
the frames received, the rate, and `illuminator_1` before and after. The
tests: `bash tests/preview.sh`.

## The signed page

The Camera page is a version 1 page of `org.hyprnux.camera`: Settings opens
it, and runs its button and its provider, only when it is attested and
signed. `package()` ends with Hyprnux's Settings pages hook (packaging
tooling, not part of this repository), which writes the attestation and
puts the signature back; without a signing key the package fails. The
package is built by Hyprnux's packaging tooling from one commit, with the
signing key.

Settings is optional (`optdepends`): the camera works without it, the page
is then read by no one, and `config.toml` is edited by hand (`config.md`).
`conflicts` keeps out a Settings older than 1.0.0-1, which cannot serve the
page. No file of this package reads the release anchor that checks the
signature: `hyprnux-settings-keyring` holds it, and Settings depends on that
package, so the page shows verified wherever Settings is installed.

## Check it

```
systemctl --user is-active hyprnux-camera-stack-relay.service hyprnux-camera-stack.service
journalctl --user -u hyprnux-camera-stack -u hyprnux-camera-stack-relay -b
wpctl status
```

The first command prints `active` twice. In `wpctl status`, **Hyprnux
Camera** is listed under the video sources. To check a settings file before
using it:

```
hyprnux-camera-stack-tool settings --check ~/.config/hyprnux/camera/config.toml
```

## Remove it

```
systemctl --user stop hyprnux-camera-stack-relay.service hyprnux-camera-stack.service
sudo pacman -R hyprnux-camera-stack
```

Your own `~/.config/hyprnux/camera/` and the folders under
`~/.local/state/` and `~/.cache/` stay; remove them by hand if you want.
At WirePlumber's next start, nothing disables libcamera's device of the OV08X40 any more.
