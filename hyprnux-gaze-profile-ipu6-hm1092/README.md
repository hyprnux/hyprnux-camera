# hyprnux-gaze-profile-ipu6-hm1092

Gaze (face authentication) settings for a laptop IR camera made of an Intel
IPU6 capture and a Himax hm1092 sensor. One file,
`/etc/gaze/config.d/50-ipu6-hm1092.toml`, that gazed merges over
`/etc/gaze/config.toml`: a key it sets wins, every other key stays the
owner's, and `gaze config set` keeps writing `config.toml` only.

On these laptops the `face-ipu6-hm1092` droplet installs this package with
`hyprnux-gaze`. It leaves `gazed.service` disabled: start it by hand, as root,
with `systemctl enable --now gazed.service`.

The manual route, as root, in one line:

    pacman -U hyprnux-gaze-*.pkg.tar.zst hyprnux-gaze-profile-ipu6-hm1092-*.pkg.tar.zst && systemctl enable --now gazed.service

From the repository, `pacman -Syu` first, then `hyprnux-camera-ir-dkms` before the two packages: see [Built-in camera](../docs/camera.md#the-infrared-camera-and-face-authentication).

Date: 2026-11-16.

## Cause

Gaze's defaults do not fit this camera, on five points.

- **Node names move.** The IR frames come from the IPU6 capture node
  "Intel IPU6 ISYS Capture 8". The sensor is the sub-device "hm1092 <bus>-0024".
  Their `/dev/videoN` and `/dev/v4l-subdevN` numbers follow the probe order,
  and the I2C bus number is dynamic. So both are named by entity name:
  `name:Intel IPU6 ISYS Capture 8` and `name:hm1092` (a prefix, the bus left
  out).
- **The emitter is a sub-device control.** It is not a UVC extension unit:
  the IR emitter is the "Illuminator 1" control of the sensor's sub-device
  (`illuminator_1`). Gaze turns it on only with `emitter_enabled = true` and
  `ir_emitter_device`.
- **It is cut after 10 s.** The sensor driver cuts the emitter 10 s into a
  stream, and setting the control to 1 again does not relight it until the
  next stream start. gazed (hyprnux-gaze patch 0008) restarts its stream
  before 9 s and sets the control to 0 when it stops. This needs no setting
  here.
- **Frames are dark.** The driver has no auto exposure and starts at 180
  exposure lines (8 ms of a 33 ms frame), while the emitter pulses 40 ms
  every 100 ms: few frames catch a pulse, and those are dim.
  `ir_sensor_controls = ["exposure=720"]` (32 ms) makes gazed set the
  sensor's `exposure` control before each stream start and put the old value
  back when it stops, as it does for the emitter.
- **Frames are upside down.** The sensor offers no hflip/vflip control, and
  its `camera_sensor_rotation` is 0, read only (firmware). The driver's init
  table writes register 0x0101 = 0x03, which is mirror and flip. Mirror and
  flip together are a 180° turn. This profile (pkgrel 17) goes with
  `hyprnux-camera-ir-dkms >= 20261116-1` (a dependency of this package), the
  fixed hm1092 driver that delivers the IR image upright: `ir_rotation = 0`,
  `ir_mirror = false`. Profile pkgrel 16 (`ir_rotation = 180`) stays the
  right one until that driver is installed. The effect starts after the
  reboot, once the driver is loaded.

## Sources

Camera team measurements on the laptop, 2026-11-16:

- **Emitter on.** With `illuminator_1=1` and a stream on the capture node,
  the emitter lit 18 pulses, 40 ms every 101 ms. Lit frames averaged 63.3
  against 32.4 dark, and 32 of 60 frames were lit against 0 of 60. A user in
  the video group can set it; no root is needed.
- **Cut-off.** Over 600 frames, 143 of 294 were lit before 9.8 s. After the
  cut-off: 0 of 54. After setting it to 1 again: 0 of 117. After setting 0
  then 1: 0 of 117. The last pulse came at 9.988 s, none after. The emitter
  also goes off when the stream stops or is killed, and with
  `illuminator_1=0`.
- **Entity names.** The entities are "hm1092 17-0024" and "Intel IPU6 ISYS
  Capture 8" (`media-ctl -e`). The log gives no node number.
- **Nodes stay shared.** WirePlumber keeps the capture node, the sub-device
  and the media device open. A direct V4L2 reader still got its 600 frames,
  so Gaze takes no exclusive hold.
- **Orientation.** There is no hflip/vflip control,
  `camera_sensor_rotation=0`, and the init table writes 0x0101=0x03.
- **Exposure.** Over 75 frames each, `exposure=720` lit 52 frames against 36
  at 180, at the same 30 frames/s. Lit frames averaged 29.98/255 against
  15.89; unlit frames stayed at 7.7, and at most 2.2 % of the pixels
  saturated. A user in the video group can set it.

## Proof

- The package's build test runs with its recipe: it builds hyprnux-gaze and
  this package against this machine's packages and installs both with one
  `pacman -U`. It checks the drop-in (root's, 0644), runs
  `systemctl enable --now gazed.service` in a systemd container without a
  camera, and reads the seven values back with `gaze config get`.
- hyprnux-gaze's own tests check the merge: lexical order, key by key, and
  skipping files that root does not own, that group or others can write, or
  that fail to parse. A save does not copy drop-in values into
  `config.toml`. The `name:` resolution and the 180° turn are tested there
  too.

## When to drop it

- The `face-ipu6-hm1092` droplet selects this profile by hardware (the IPU6 +
  hm1092 camera) and installs this package, so installing it by hand is the
  manual route. The droplet does not ship the file itself.
- When the sensor driver fixes the orientation (0x0101 = 0x00, or HFLIP and
  VFLIP controls), `ir_rotation` goes back to 0.
- When the driver stops cutting the emitter at 10 s, gazed's stream restart
  is no longer needed. That change is in hyprnux-gaze, not here.
- When the driver exposes long enough on its own (auto exposure, or a
  default that lights most frames), `ir_sensor_controls` goes.
