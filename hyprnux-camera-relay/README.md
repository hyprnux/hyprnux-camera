# hyprnux-camera-relay

Installed as `/usr/share/doc/hyprnux-camera-relay/README.md`.

A virtual camera named **Hyprnux Camera** for applications that open
`/dev/video*` themselves instead of asking PipeWire: Discord, and Electron
apps that do not use Chromium's PipeWire camera. It shows the built-in
camera's picture, the one PipeWire already gives to browsers: from the
Hyprnux camera stack (`hyprnux-camera-stack`) on the machines that switched
to it, or from libcamera on the IPU6 machines that keep it.
The camera only starts while an application watches the virtual camera.

Installed by the droplet `camera-ov08x40-cvs` (since version 6), which
runs no command for it: the package enables its own units, and one restart
of the computer makes the device. From 20261120.1 it
depends on neither camera route nor on `hyprnux-camera-tuning`: no file of
this package reads one of their files; it needs a colour camera node in
PipeWire, which the route the droplet installs brings. Without one, the
relay waits, asleep.

## Why

The built-in camera of IPU6 laptops is not a webcam. The kernel gives 48 raw
capture nodes named `ipu6` (Bayer data, no picture an app can show); the
picture only exists after a camera service turns the raw frames into a
picture (the Hyprnux camera stack, or libcamera's software ISP), and
PipeWire carries it.

- Browsers ask PipeWire (Firefox, Zen and Chromium are set up by
  `hyprnux-camera-tuning`).
- Discord does not. Its voice and video engine is its own WebRTC build: "The
  Discord app uses a Node plugin with its own custom WebRTC stack" (Arch bug
  FS#70989). WebRTC's Linux capture code lists `/dev/video0` to
  `/dev/video63` and opens them with V4L2. Discord has no flags file
  (`/usr/bin/discord` starts the binary with no option).
- Chromium's PipeWire camera (`WebRtcPipeWireCamera`) is off by default
  (`FEATURE_DISABLED_BY_DEFAULT`); Arch's Electron launchers read flags from
  the user's `~/.config` only, so the system cannot turn it on for them.

Without this package, those applications list only the raw `ipu6` nodes and
show no picture.

## How

```
                     boot (root)                       session (user)
 v4l2loopback ──> "Hyprnux Camera" /dev/videoN <── v4l2-relayd <── PipeWire <── camera stack or libcamera <── sensor
 (devices=0)       exclusive caps, YUYV 1280x720     (on demand)    default video source
                         ^
                         └── Discord, Electron apps (V4L2)
```

1. `hyprnux-camera-loopback.service` (system, before the udev coldplug)
   runs `camera-loopback check`: nothing happens without an Intel IPU6 or
   IPU7 on the PCI bus. Then `camera-loopback add` loads `v4l2loopback`
   with `devices=0` when nobody loaded it, and makes one device with
   `v4l2loopback-ctl add --name "Hyprnux Camera" --exclusive-caps 1`
   (on `/dev/video0` when it is free).
2. `72-hyprnux-camera-relay.rules` names it `/dev/hyprnux-camera`.
3. `51-hyprnux-camera-relay.conf` keeps it out of PipeWire: no second
   camera in PipeWire apps, and the relay can never read itself.
4. `hyprnux-camera-relay.service` (user, Hyprnux session) runs
   `camera-relay`, which runs `v4l2-relayd`:
   - at rest it writes one black still frame to the device, so the device
     says "capture" (exclusive caps) and applications list it; the camera is
     not opened;
   - when an application starts streaming, v4l2loopback sends a
     client-usage event (count 1); v4l2-relayd starts its input,
     `pipewiresrc` on the built-in colour camera, scaled and converted to
     YUYV 1280x720 at 30 frames per second;
   - when it stops or closes the device (count 0), the input goes back to
     NULL: the PipeWire stream ends, the camera node pauses, the camera
     service stops the sensor, the LED goes off.

## Which camera

`camera-relay` picks the camera from PipeWire's live state: a video source
(`Video/Source`) that offers a colour picture format, of one of two kinds:

- the Hyprnux camera stack's node: `node.name` matches
  `^hyprnux-camera\.[A-Za-z0-9_.:-]+$` (`hyprnux-camera.ov08x40` on the
  OV08X40), whatever its `device.api`. It sets `priority.session` 2000, so
  it ranks first;
- a libcamera node: `device.api` `libcamera` and `node.name`
  `libcamera_input...`, as before 20261120.1, for the IPU6 machines that
  keep libcamera.

Several colour cameras: the highest `priority.session` first, then the
lowest `object.serial`. An infrared sensor (for face login) offers no colour
format, so it is never sent to applications. Our own device is a V4L2 node
(`v4l2_input...`), neither kind, so the relay never reads itself, even at
priority 2000. A name that only looks like the stack's
(`hyprnux-camera.` with nothing after the dot, or `x-hyprnux-camera.cam`)
is refused. The default camera a user picks elsewhere (a USB webcam) does
not change it: that webcam is listed by Discord on its own.

The input is `pipewiresrc ! videoscale ! videoconvert`: `videoscale` takes
no DMABuf memory, so `pipewiresrc` asks for plain memory. The stack's node
offers its DMABuf formats only when the kernel's udmabuf allocator is there,
and always offers the same formats in shared memory (MemFd) too; a stream
whose formats carry no DMABuf modifier is given MemFd buffers
(`relay/src/params.rs` of the stack). Measured on the stack's sandbox, with
a `pipewiresrc` that asks for shared memory: "pipewiresrc negotiated
MemFd/MemPtr NV12_1280x720", and 300 frames out of 300 at 28.57 frames a
second (run `r10-apps-1`, 2026-11-19). This relay's own pipeline on the
stack's node is not measured yet: it is the first check after the switch.

## When the session starts

WirePlumber lists the cameras a little after the session starts. The relay
does not look once and give up: it follows PipeWire's events
(`pw-dump --monitor`, the whole state first, then each change) and starts
`v4l2-relayd` as soon as the colour camera is listed. It logs one line while
it waits, one when it starts.

The answer comes as the events come, never at the end of the stream (which
only ends with PipeWire): `pw-dump` prints each state as one line-buffered
JSON array; `jq` reads its input line by line (`fgets()`) and stops at the
first state that lists a colour camera (`first()`), so it prints its answer
and ends; its end closes the pipe the relay reads. The test proves it with a
stream that stays open.

- Camera listed at start: the relay starts at once.
- Camera listed later: the relay starts when it appears.
- No colour camera on the machine: the relay waits, asleep, for the whole
  session. `pw-dump` wakes only on a PipeWire change; no timer, no restart,
  one line in the journal.
- End of session: the unit stops with the session; systemd stops every
  process of the unit (the relay, or `pw-dump` and `jq` while it waits).

## PipeWire's life cycle

The relay's unit follows `pipewire.service` as `wireplumber.service` does:
`BindsTo=pipewire.service` with `After=`, and a link in
`pipewire.service.wants/` (`WantedBy=pipewire.service`). The relay has no
reconnection of its own.

- PipeWire restarted (while the relay waits, or while an application reads
  the device): systemd stops the relay before PipeWire stops and starts it
  again once PipeWire runs. The relay waits for the camera again; a reader
  that kept the device open gets the stream back when the new `v4l2-relayd`
  subscribes (v4l2loopback sends the current reader count at once), to
  prove with the camera.
- PipeWire dies without warning: systemd sees it, stops the relay (even a
  `pw-dump` that missed the end), and starts it again with PipeWire's own
  restart. If the relay saw the stream end first, it exits 74 and the unit
  starts it again.
- WirePlumber restarted: PipeWire stays, the relay stays; the cameras come
  back as events.
- No PipeWire (the unit masked): the relay does not start.
- `pw-dump` ending while PipeWire stays (not seen): exit 74, restarted after
  5 s; ten times in five minutes and the unit fails, the user is told.

## At rest

One sleeping process per session, waiting on a v4l2loopback event. No
PipeWire stream, the sensor stopped, the LED off. The module and its empty
device cost a few kilobytes of kernel memory.

## Another application on the camera

- A PipeWire application (a browser) uses the camera: the relay's stream
  shares it.
- On a libcamera machine, a program that opens libcamera directly (`cam`,
  `qcam`) holds the camera: the relay's input fails and the application on the virtual camera
  keeps the last picture it got, frozen (v4l2-relayd stops its input and
  does not go back to its black frame); the next start of streaming tries
  again.
- Two applications on the virtual camera at once: the second one gets
  "busy" (v4l2loopback gives each stream to one reader).

## Machines without this camera

The droplet does not install the package there. Installed by hand anyway:
`camera-loopback check` fails, the system service is skipped, no module is
loaded, no device appears; the user unit does not start
(`ConditionPathExists=/dev/hyprnux-camera`); the udev and WirePlumber rules
match nothing. USB webcams are not touched. The only cost is DKMS building
`v4l2loopback` for each new kernel.

## Only Hyprnux Camera in Discord and guvcview

Why the list is long. Discord and guvcview list the cameras themselves,
from the kernel. Discord's WebRTC opens `/dev/video0` to `/dev/video63` and
keeps each node whose `VIDIOC_QUERYCAP` says "capture"; guvcview asks udev
for every `video4linux` node and makes the same test. The IPU6 input system
(ISYS) registers 8 raw capture nodes per CSI-2 port, with a sensor behind
it or not ("Intel IPU6 ISYS Capture N", 48 on a 6-port IPU), and each one
says "capture": both applications list them (Discord as one `ipu6` entry,
guvcview node by node), and none gives a picture. A v4l2loopback device
made without a name ("Dummy video device (0x0000)": the module loaded with
no option) is listed as well, with no picture either.

Why the nodes stay as they are. On the machines that keep libcamera (this
paragraph was written for them; on the stack's machines the stack's daemon
opens the nodes, and the rights stay as they are too), libcamera runs in
PipeWire, under the user's own account, as Discord does. It opens every node of the camera's
graph and drops the whole camera when one of them does not open: rights or
udev rules on the raw nodes would stop the camera for everyone, browsers
included, and Unix rights cannot tell two programs of one account apart.

How. `/usr/lib/hyprnux-camera-relay/hide-raw-camera COMMAND` reads `/sys`
at each start, with no node number and no machine written in it, and hides
from COMMAND:

- the video nodes whose parent device is bound to the `intel-ipu6` driver;
- the v4l2loopback devices still named "Dummy video device (0x…)".

It keeps Hyprnux Camera, every node of another driver (a USB webcam), and a
v4l2loopback device with a name of its own (the virtual camera of OBS or of
another program). bubblewrap gives COMMAND a mount namespace of its own:
the whole system as it is (`--dev-bind / /`), with `/dev/null` bound on
each hidden node. There `VIDIOC_QUERYCAP` fails, so Discord, guvcview and
Chromium skip the node. Outside, nothing changes: libcamera, PipeWire and
every other program keep every node. No root (bubblewrap uses an
unprivileged user namespace), no network, no write.

It never blocks a start: without bubblewrap, when bubblewrap fails a dry
run with the same mounts, or with nothing to hide, COMMAND runs as before
(one line on stderr says why when bubblewrap is missing or fails its dry
run). `HYPRNUX_CAMERA_SHOW_ALL=1` hides nothing; `hide-raw-camera --list`
prints what it would hide and why.

The menus. This package's `discord.desktop` and `guvcview.desktop` are the
applications' own entries with their `Exec` going through the launcher;
guvcview opens the relay's device (`--device=/dev/hyprnux-camera`, the udev
rule's link) instead of `/dev/video0`. They live in
`/usr/share/hyprnux/camera-relay/<app>/applications/`. The Hyprland drop-in
`/usr/share/hyprnux/hyprland.d/60-hyprnux-camera-relay.lua` puts each
folder first in `XDG_DATA_DIRS`, only while that application's own entry is
installed: for one desktop file id, the first file in that order wins. No
file of another package changes. The session exports `XDG_DATA_DIRS` when
it starts, so the menus follow from the next session on. One account can
keep the plain entry: a copy of `/usr/share/applications/<app>.desktop` in
`~/.local/share/applications/` comes first. The drop-in never raises: on a
failure (an older base without its environment library, for one) the
menus keep the plain entries, and `hyprnux.report_text()` shows one `warn`
step for it, with no error banner.

## Limits

- Takes effect after a reboot (the device is made at boot).
- The raw `ipu6` nodes and the unnamed loopback device stay hidden only
  for Discord and guvcview started from the menu, from the next session
  on. Discord started at login runs its own program (the autostart entry
  Discord writes names its binary) and does not go through the launcher;
  nor does `discord` typed in a terminal. A Discord already running (in the
  tray) only shows its window when started again: quit it first.
- Other applications that read the kernel (OBS, other Electron apps,
  Chromium without its PipeWire camera) still list the raw nodes, until an
  entry is added for them.
- IPU6 only: an IPU7 registers its nodes through another driver, to read
  before adding it to `RAW_DRIVERS`.
- Discord or guvcview removed during a session: the launcher keeps this
  package's entry until the next session (it reads `NoDisplay` and
  `Hidden`, not `TryExec`); started, it fails, as the app is gone.
- In the launcher, files owned by root show as owned by `nobody` (user
  namespace). Discord's own sandbox, screen sharing through the portal and
  its update restart inside it are to prove with the application.
- Hyprnux Camera comes first in the lists only on `/dev/video0`. A
  v4l2loopback device made earlier by another tool (OBS, a modprobe.d file
  with `devices=1`) keeps its own number, and ours takes the next free one.
- Discord lists `/dev/video0` to `/dev/video63` only: a device above 63 is
  not seen (the service logs a warning).
- One relay for the machine: with two sessions open, the second one's relay
  waits until the first session ends.
- A new kernel without a v4l2loopback DKMS build: no device, no relay, the
  rest of the camera works as before. guvcview started from the menu still
  asks for `/dev/hyprnux-camera`, which is then missing, and the raw `ipu6`
  nodes stay hidden from it: it gets no picture from the built-in camera.
  What it does next (an error, or another camera such as a USB webcam) is
  guvcview's own, not checked here. `guvcview` typed in a terminal opens
  its default device, as before.

## Log

The relay logs GStreamer errors only. One category is off:
`v4l2allocator`. With v4l2loopback 0.15.x, `v4l2sink` logs
`buffer 0 was not queued, this indicate a driver bug` about 15 times a
second while an application watches (seen on the first Discord test: 2694
lines in under three minutes). The driver hands back, on its output, a
buffer the writer never queued (its output queue is filled when the
buffers are made); `v4l2sink` asks for one after each frame without
waiting, and logs what it gets. Each frame was already written to the
device before that question: nothing is lost, the picture is the same.

- The device keeps the module's 2 buffers on purpose: with more, the
  waiting question `v4l2sink` asks every second frame can get such a
  buffer too, and the relay would stop (deduced from both sources).
- Debug mode (`HYPRNUX_CAMERA_RELAY_DEBUG=1`) keeps the category, and logs
  one `render buffer` line per frame shown: counting them per second of
  their GStreamer time gives the frame rate of the device.
- What the filter hides: every line of the `v4l2allocator` category, so
  its other errors too. What it does not hide: the errors of every other
  category, `v4l2sink` and the relay's own `V4L2_RELAYD` among them. A real
  failure of the output still reaches the bus: the relay logs it and
  stops.
- When v4l2loopback ships its fix (pull request 656: the output queue only
  holds buffers the writer queued), the category can come back and the
  buffer count can grow. Check: the Arch `v4l2loopback-dkms` version above
  0.15.4 holds that change, and a debug run shows no `was not queued`.
- Takes effect the next time the relay starts (the next session, or a
  reboot).

## Cadence: 30 frames a second, no backlog

Written 2026-11-16, version 20261116.3.

What was seen with 20261116.2 (measured on the machine): when an
application read Hyprnux Camera directly (Discord at 17:07, a `v4l2-ctl`
read at 17:17), the relay wrote about 455 frames a second instead of 30,
took one processor core, grew up to 862 MB, and logged
`gst_mini_object_unlock: assertion 'state >= SHARE_ONE' failed` hundreds of
times a second, for minutes, after the reader had gone. The reader got the
camera's first frame over and over: a still picture. Totals of that line:
131072 for the first reader, 65536 for the second (2 x 65536 and 65536).
Nothing of the kind at 13:05 (relay just started) nor at 16:00.

Cause (from the sources, not seen frame by frame):

- v4l2-relayd gives its input pipeline the output pipeline's base time
  (`v4l2-relayd.c` 218-222); `pipewiresrc do-timestamp=true` stamps the
  first camera frame with the time since the relay started.
- `videorate` without `skip-to-first` fills from the segment start, 0
  (`gstvideorate.c`, `skip-to-first` default false, "Don't produce buffers
  before the first one we receive"; `max-duplication-time` default 0, no
  bound). A reader that arrives N seconds after the relay started gets
  N x 30 copies of the first frame, made at once. At 17:07:34 the relay had
  run about 4773 s: about 143000 copies.
- v4l2-relayd pushes each frame into the output `appsrc` without looking
  (`v4l2-relayd.c` 173-181); that appsrc had no bound (no `max-buffers`, no
  `leaky-type`); `v4l2sink sync=false` writes as fast as it can, and
  v4l2loopback never makes its writer wait (`vidioc_qbuf()`,
  `vidioc_dqbuf()`): the backlog went out at about 455 a second, for
  minutes, still after the reader left.
- The copies share one memory. GStreamer counts the buffers that hold a
  memory in 16 bits (`gstminiobject.c`, `SHARE_ONE (1 << 16)`, no bound):
  past 65535 the count wraps, and each buffer freed after it reaches 0 logs
  the assertion. Hence the totals in exact multiples of 65536. At 16:00 the
  relay had run about 750 s: about 22000 copies, under 65536, no line, but
  the same still picture for a while (deduced).

The fix, in `camera-relay` (no C change, no change to v4l2loopback or to
its options):

- input: `videorate skip-to-first=true max-duplication-time=1000000000`:
  no copies before the first frame, and none to fill a hole of more than
  1 s (a camera that stalls).
- output: `appsrc max-buffers=2 max-bytes=0 leaky-type=downstream`: at most
  2 frames wait; when full the oldest is dropped.

So at most 30 frames a second reach the device, at most 2 wait, nothing
piles up when a reader comes or goes, a second reader included (v4l2loopback
gives the capture stream to one reader at a time; the next one starts the
input again, from its own first frame). The rest is unchanged: the input
still stops when the last reader leaves (camera off), and browsers still use
PipeWire.

Proof available: the sources above, the totals in multiples of 65536, the
device's frame counter (166521 at 17:17:00, close to 22000 + 143000 copies
plus the live frames), the offline test (the exact command, with these
settings; red on the old command). To see after installing: the frame
counter grows by 30 a second while a reader watches, no `SHARE_ONE` line,
`MemoryPeak` of the unit stays near its rest value, the relay's processor
time stays low; and Discord's preview moves.

When to drop: never as such. `skip-to-first` and the bounded appsrc stay
right even once v4l2-relayd sets its own base time differently; drop them
only if v4l2-relayd is replaced.

## Turn it off

There is no switch yet: the package comes with the camera droplet. A
switch belongs in the camera page of Hyprnux Settings (not written yet).
At rest the relay does not open the camera: an unused Hyprnux Camera only
costs one sleeping process.

## Proof

Proven without a camera (`tests/test-sans-camera.sh`, run by `check()`):
the IPU detection, the device creation and removal on fake trees, the
colour camera chosen over an infrared one (fake PipeWire states), the
camera stack's node (`hyprnux-camera.ov08x40`, with the properties its
relay sets and those PipeWire adds) chosen first over a libcamera one, never
our own V4L2 device at the same priority, look-alike names refused, the
stack's node without a colour format not taken, the wait
for a camera listed after the relay started (a fake event stream the test
drives, no delay), the answer while that stream stays open, the wait with
no camera that starts nothing, its end (74) when the stream ends, the
lines that bind the unit to PipeWire, the exact
relay command (with the cadence settings: `videorate skip-to-first`, the
duplication bound, the appsrc kept to 2 leaky frames), its log levels
(only `v4l2allocator` off in the product,
kept in debug mode), the module's buffer count left as it is, and its exit
codes (an unusable output ends
it, it does not stay silent), and the lines of the units, the rule and the
WirePlumber file. For `hide-raw-camera`, on a fake `/sys`: the nodes it
hides and the ones it keeps (Hyprnux Camera, a USB webcam, a named virtual
camera, a default name on a device that is no loopback, sub-devices), in
number order; the bubblewrap command and its dry run; the start as before
without bubblewrap, after a failed dry run, with nothing to hide and with
`HYPRNUX_CAMERA_SHOW_ALL=1`; the exit code passed on; the menu entries and
the drop-in naming the same folders as the PKGBUILD. The drop-in, run by
Lua 5.5 on a fake base: the folders of the installed applications only, in
order, and no error when the base's environment library fails or is
missing.

Proven on a machine with an IPU6, no camera opened, no window: in the
launcher, `v4l2-ctl --list-devices` lists Hyprnux Camera as the only video
device (the IPU's `/dev/media0` stays: no application lists it as a
camera), and `v4l2-ctl --info` fails on each hidden node; outside, the list
is the same before and after.

To prove with the camera: Discord lists Hyprnux Camera and shows the
picture; the LED goes off when Discord stops; the relay costs nothing
measurable at rest; the boot order gives `/dev/video0`. Discord and
guvcview started from the menu list Hyprnux Camera only. The device gets
30 frames a second (debug mode, `render buffer` lines); no `was not
queued` line in the product log. On a machine switched to the camera
stack: `camera-relay --camera` prints `hyprnux-camera.ov08x40`, and the
relay's input negotiates shared memory (MemFd) with the stack's node.

## Sources

- WebRTC: `modules/video_capture/linux/device_info_v4l2.cc` (the 64-node
  loop, the capture-capability test).
- Chromium: `media/capture/capture_switches.cc` (`kWebRtcPipeWireCamera`
  off by default), `media/capture/video/linux/video_capture_device_factory_v4l2.cc`
  (devices with both capture and output capabilities are skipped).
- Arch bug FS#70989 (Discord's own WebRTC stack).
- v4l2loopback 0.15.4 source (`/usr/src/v4l2loopback-0.15.4/v4l2loopback.c`):
  client-usage event at stream start and stop, one reader per stream, MMAP
  only, exclusive caps; `prepare_buffer_queue()` and `vidioc_dqbuf()` (the
  output DQBUF returns the head of a list filled at REQBUFS), `vidioc_qbuf()`
  (the frame is written at QBUF).
- GStreamer 1.28.9, `sys/v4l2/gstv4l2allocator.c`
  (`gst_v4l2_allocator_dqbuf()`: "was not queued, this indicate a driver
  bug") and `sys/v4l2/gstv4l2bufferpool.c`
  (`gst_v4l2_buffer_pool_release_buffers()`, the non-waiting drain after
  each frame; `min_latency` 2 from `GST_V4L2_MIN_BUFFERS`).
- v4l2loopback issue 383 ("buffer 0 was not queued, this indicate a driver
  bug") and pull request 656 ("Fix OUTPUT DQBUF: buffer queue management");
  Ubuntu bug 2114127 (`fix-buffer-queue-management.patch`).
- v4l2-relayd, tag `upstream/0.2.0`: https://gitlab.com/vicamo/v4l2-relayd
  (`src/v4l2-relayd.c`: input base time 218-222, push into the appsrc
  173-181, appsrc settings 434-439).
- GStreamer 1.28.9: `gst-plugins-base/gst/videorate/gstvideorate.c`
  (`skip-to-first`, `max-duplication-time`, copies by `gst_buffer_ref()` and
  `gst_buffer_make_writable()`), `gstreamer/gst/gstminiobject.c`
  (`SHARE_ONE`, the shared count without bound, the `state >= SHARE_ONE`
  check), `gstreamer/gst/gstbuffer.c` (a copy takes the same memory with an
  exclusive lock); `gst-inspect-1.0 appsrc` (`max-buffers`, `leaky-type`
  downstream: "Leaky on downstream (old buffers)").
- NixOS module `services.v4l2-relayd` (devices=0, then `v4l2loopback-ctl
  add` at run time).
- PipeWire 1.6.11 `spa/plugins/libcamera/libcamera-source.cpp` (pause stops
  the camera) and `spa/plugins/v4l2/v4l2-udev.c` (product name from udev).
- Linux `drivers/media/v4l2-core/v4l2-subdev.c` (the privacy LED follows the
  sensor's streaming).
- pw-dump(1), PipeWire 1.6.11: `--monitor` "Monitor PipeWire state changes,
  and output JSON arrays describing changes".
- jq 1.8.2 `src/util.c` (`jq_util_input_read_more()`: input read with
  `fgets()`); jq(1): `first(expr)`, `-n`, `inputs`.
- `wireplumber.service` of WirePlumber 0.5.19 (`BindsTo=pipewire.service`,
  `WantedBy=pipewire.service`); systemd.unit(5): `BindsTo=`, `Wants=`,
  `.wants/` directories; systemd.service(5): `RestartMode=`.
- guvcview: `gview_v4l2core/v4l2_devices.c`, `enum_v4l2_devices()` (udev
  `video4linux`; a node that does not open or fails `VIDIOC_QUERYCAP` is
  skipped).
- Linux `drivers/media/pci/intel/ipu6/ipu6-isys.c`,
  `isys_register_video_devices()` (8 nodes per CSI-2 port, "Intel IPU%s
  ISYS Capture %u", no sensor test).
- libcamera `src/libcamera/pipeline/simple/simple.cpp`, `matchDevice()`
  (a node that does not open drops the whole camera).
- v4l2loopback 0.15.4 `v4l2loopback.c`: the default card name "Dummy video
  device (0x%04X)".
- bwrap(1), bubblewrap 0.13.1: `--dev-bind SRC DEST` "Bind mount the host
  path SRC on DEST, allowing device access"; "These are applied in the
  order they are given as arguments."
- Desktop Entry Specification, Desktop File ID: "If multiple files have the
  same desktop file ID, the first one in the $XDG_DATA_DIRS precedence
  order is used."

## When to drop it

When Discord takes cameras from PipeWire (its camera list shows the
built-in camera without this package), and Chromium's PipeWire camera is on
by default in the Electron versions Arch ships. Check: remove the package,
reboot, open Discord's camera list.

`hide-raw-camera` and its two menu entries can go on their own when
Discord and guvcview, started without it (`discord` or `guvcview` typed in
a terminal), no longer list the raw `ipu6` nodes: Discord through PipeWire,
or the kernel no longer giving those nodes as capture devices.

## Files

| Path | Role |
|------|------|
| `/usr/lib/hyprnux-camera-relay/camera-loopback` | check, add, remove the device (root) |
| `/usr/lib/hyprnux-camera-relay/camera-relay` | builds the v4l2-relayd command |
| `/usr/lib/hyprnux-camera-relay/v4l2-relayd` | the relay daemon (GPL-2.0) |
| `/usr/lib/systemd/system/hyprnux-camera-loopback.service` | the device at boot |
| `/usr/lib/systemd/user/hyprnux-camera-relay.service` | the relay in the session |
| `/usr/lib/systemd/user/hyprnux-session.target.wants/hyprnux-camera-relay.service` | link: starts with the session |
| `/usr/lib/systemd/user/pipewire.service.wants/hyprnux-camera-relay.service` | link: starts again with PipeWire |
| `/usr/lib/udev/rules.d/72-hyprnux-camera-relay.rules` | `/dev/hyprnux-camera` |
| `/usr/share/wireplumber/wireplumber.conf.d/51-hyprnux-camera-relay.conf` | out of PipeWire |
| `/usr/lib/hyprnux-camera-relay/hide-raw-camera` | starts an app with the raw nodes hidden |
| `/usr/share/hyprnux/camera-relay/discord/applications/discord.desktop` | Discord's menu entry, through it |
| `/usr/share/hyprnux/camera-relay/guvcview/applications/guvcview.desktop` | guvcview's menu entry, on `/dev/hyprnux-camera` |
| `/usr/share/hyprnux/hyprland.d/60-hyprnux-camera-relay.lua` | puts those entries first in the menus |
