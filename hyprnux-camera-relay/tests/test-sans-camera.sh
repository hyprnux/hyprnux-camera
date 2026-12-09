#!/usr/bin/env bash
# Tests of hyprnux-camera-relay without a camera, without root and without
# the v4l2loopback module. Run by the PKGBUILD's check().
#
#   tests/test-sans-camera.sh WORKDIR [SRCDIR]
#
# WORKDIR: a new folder (made here; refused when it holds anything). The fake
# trees and logs stay there: nothing is removed.
# SRCDIR: the folder of camera-loopback, camera-relay, the units, the udev
# rule and the WirePlumber file (default: this script's parent folder).
#
# What it proves:
# - camera-loopback check: says yes for an Intel IPU6 or IPU7 PCI modalias
#   only (a fake /sys/bus/pci), no when modinfo gives no alias.
# - camera-loopback add: loads the module with devices=0 only when nobody
#   loaded it, asks for the "Hyprnux Camera" device with exclusive caps and
#   asks for /dev/video0 when it is free, adds nothing when the device is
#   there, leaves another v4l2loopback device as it is, warns above
#   /dev/video63, fails when no device came.
# - camera-loopback remove: deletes our device only, leaves it when busy.
# - camera-loopback runs its tools from one folder (/usr/bin), not PATH.
# - camera-relay --camera and --print, on fake PipeWire states (pw-dump
#   JSON): the colour camera is chosen, never an infrared one
#   (GRAY formats, or no format at all) and never a V4L2 node (our own
#   device); the Hyprnux camera stack's node (hyprnux-camera.<id>) ranks
#   above a libcamera one, look-alike names are refused; exit 75 when no
#   colour camera is there; a target that is no colour camera is refused.
# - camera-relay --print: the exact v4l2-relayd command (input, output,
#   lock, GStreamer log level), the test settings, and its exit codes 75
#   and 78.
# - camera-relay with an output that is no usable device (not a v4l2loopback
#   device, not a character device): exit 69, which the unit restarts, and
#   v4l2-relayd (a fake here) is never started, so it cannot stay alive and
#   silent.
# - camera-relay waits for the colour camera on PipeWire's event stream (a
#   fake pw-dump --monitor that the test drives through a fifo, no delay):
#   a camera listed only after the relay got its first state is taken; with
#   no camera the relay waits and starts nothing, and ends with 74 (the
#   unit starts it again) when the stream ends, with no second connection
#   of its own; the unit's next run takes a camera listed in the new
#   stream; a removed object is dropped. The answer comes while the stream
#   stays open (case 9): the relay ends on its own, its command printed,
#   before the test closes the stream. In pw-dump's own form (PipeWire
#   1.6.11 src/tools/pw-dump.c:
#   each change prints the whole object again, type, props and params; a
#   removal prints {"id": N, "info": null}, or "props": null for an object
#   pw-dump has no class for): a colour camera listed first without its
#   formats, then printed again whole with them, is taken. A change that
#   carries part of an object (pw-dump never prints one) is merged too.
# - hide-raw-camera, on a fake /sys laid out as the kernel does: --list
#   gives the raw nodes of an IPU6 (parent bound to intel-ipu6) and the
#   v4l2loopback devices left with the module's default name, in number
#   order; it keeps Hyprnux Camera, a USB webcam, a virtual camera with a
#   name of its own, a default name on a device that is no v4l2loopback,
#   and the sub-devices. A run calls bubblewrap twice (a dry run, then the
#   application) with --dev-bind / / and /dev/null on each hidden node that
#   exists, and passes the arguments and the exit code on; with
#   HYPRNUX_CAMERA_SHOW_ALL=1, without bubblewrap, when its dry run fails,
#   or with nothing to hide, the application runs as is. The menu entries
#   (desktop-file-validate when installed) and the Hyprland drop-in name the
#   same folders, and the PKGBUILD installs them there. The drop-in, run by
#   Lua 5.5 on a fake base, puts first the folders of the installed
#   applications only, and never raises (skipped without Lua 5.5).
# - the units, the udev rule and the WirePlumber file: the lines the package
#   depends on, the same device name everywhere, the WirePlumber file
#   balanced and parsed by spa-json-dump when PipeWire is installed.
# - no GStreamer program ran: the GStreamer registry the runs point to (in
#   WORKDIR) was never made.
# What it cannot prove: everything that needs the kernel module, PipeWire,
# the camera or an application (tests of the essai with the camera).
#
# modinfo, modprobe, v4l2loopback-ctl, pw-dump and v4l2-relayd are fakes in
# WORKDIR; the test refuses to run as root, so a real modprobe could never
# load anything. jq is the real one (it only reads the fake JSON).
set -euo pipefail
export LC_ALL=C

if (( $# < 1 || $# > 2 )); then
    echo "usage: $0 WORKDIR [SRCDIR]" >&2
    exit 2
fi
if (( EUID == 0 )); then
    echo "$0: run as a user, not root" >&2
    exit 2
fi
work=$1
src=${2:-$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/..}
src=$(readlink -f -- "$src")
if [[ -e $work && -n $(find "$work" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
    echo "$0: $work is not empty: give a new folder" >&2
    exit 2
fi
mkdir -p -- "$work"
work=$(readlink -f -- "$work")
command -v jq >/dev/null || { echo "$0: jq is missing" >&2; exit 1; }

loopback=$src/camera-loopback
relay=$src/camera-relay
sysunit=$src/hyprnux-camera-loopback.service
userunit=$src/hyprnux-camera-relay.service
rules=$src/72-hyprnux-camera-relay.rules
wpconf=$src/51-hyprnux-camera-relay.conf
hide=$src/hide-raw-camera
desk_discord=$src/discord.desktop
desk_guvcview=$src/guvcview.desktop
dropin=$src/hyprnux-camera-relay.lua
for f in "$loopback" "$relay" "$sysunit" "$userunit" "$rules" "$wpconf" \
    "$hide" "$desk_discord" "$desk_guvcview" "$dropin"; do
    if [[ ! -r $f ]]; then
        echo "$0: cannot read $f" >&2
        exit 1
    fi
done

label="Hyprnux Camera"
# Any GStreamer program started by a run would make this file.
registry=$work/gst-registry.bin
pass=0
bad=0
ok() { pass=$((pass + 1)); }
fail() {
    echo "FAIL: $*" >&2
    bad=$((bad + 1))
}
expect_rc() {   # expect_rc WANT GOT WHAT
    if [[ $2 == "$1" ]]; then ok; else fail "$3: exit $2, expected $1"; fi
}
expect_line() { # expect_line FILE TEXT WHAT: a line equal to TEXT
    if grep -q -x -F -- "$2" "$1"; then ok; else fail "$3: no line \"$2\" in ${1##*/}"; fi
}
expect_text() { # expect_text FILE TEXT WHAT: TEXT somewhere
    if grep -q -F -- "$2" "$1"; then ok; else fail "$3: no \"$2\" in ${1##*/}"; fi
}
expect_none() { # expect_none FILE TEXT WHAT
    if grep -q -F -- "$2" "$1"; then fail "$3: \"$2\" found in ${1##*/}"; else ok; fi
}
expect_count() { # expect_count FILE TEXT N WHAT: lines holding TEXT
    local n
    n=$(grep -c -F -- "$2" "$1" || true)
    if [[ $n == "$3" ]]; then ok; else fail "$4: \"$2\" $n times, expected $3"; fi
}
expect_name() { # expect_name ROOT videoN NAME WHAT
    local file=$1/sys/devices/virtual/video4linux/$2/name
    if [[ -r $file && $(<"$file") == "$3" ]]; then ok; else fail "$4: $2 is not \"$3\""; fi
}
expect_stdout() { # expect_stdout ROOT TEXT WHAT: stdout is TEXT
    if [[ $(<"$1/stdout") == "$2" ]]; then ok; else fail "$3: printed \"$(<"$1/stdout")\", expected \"$2\""; fi
}

# The fakes. FAKE_ROOT is the case folder: sys/, dev/, calls.log.
bin=$work/bin
mkdir -p -- "$bin"
cat >"$bin/modinfo" <<'EOF'
#!/usr/bin/env bash
# fake: modinfo -F alias MODULE
printf 'modinfo %s\n' "$*" >>"$FAKE_ROOT/calls.log"
if [[ ${FAKE_NO_ALIASES:-0} == 1 ]]; then
    echo "modinfo: ERROR: Module ${3:-} not found." >&2
    exit 1
fi
case ${3:-} in
    intel_ipu6) printf '%s\n' 'pci:v00008086d00009A19sv*sd*bc*sc*i*' 'pci:v00008086d0000A75Dsv*sd*bc*sc*i*' ;;
    intel_ipu7) printf '%s\n' 'pci:v00008086d0000645Dsv*sd*bc*sc*i*' ;;
    *) exit 1 ;;
esac
EOF
cat >"$bin/modprobe" <<'EOF'
#!/usr/bin/env bash
# fake: records the call, "loads" v4l2loopback in the fake sysfs
printf 'modprobe %s\n' "$*" >>"$FAKE_ROOT/calls.log"
[[ ${1:-} == v4l2loopback ]] || exit 1
mkdir -p "$FAKE_ROOT/sys/module/v4l2loopback"
EOF
cat >"$bin/v4l2loopback-ctl" <<'EOF'
#!/usr/bin/env bash
# fake: add [options] [N] makes sys/.../videoN/name and dev/videoN;
# delete N records N. FAKE_ADD_NR_FAILS=1: "add N" fails;
# FAKE_ADD_FAILS=1: every add fails; FAKE_FIRST_FREE: first number tried;
# FAKE_DELETE_BUSY=1: delete fails (device open).
printf 'v4l2loopback-ctl %s\n' "$*" >>"$FAKE_ROOT/calls.log"
sys=$FAKE_ROOT/sys
dev=$FAKE_ROOT/dev
cmd=${1:-}
shift || true
case $cmd in
    add)
        name="Loopback video device"
        nr=
        while (( $# )); do
            case $1 in
                --name|-n) name=$2; shift 2 ;;
                --exclusive-caps|-x|--max-width|-w|--max-height|-h|--buffers|-b|--max-openers|-o) shift 2 ;;
                -*) echo "fake v4l2loopback-ctl: unknown option $1" >&2; exit 1 ;;
                *) nr=$1; shift ;;
            esac
        done
        [[ -d $sys/module/v4l2loopback ]] || { echo "fake: module not loaded" >&2; exit 1; }
        [[ ${FAKE_ADD_FAILS:-0} == 1 ]] && exit 1
        if [[ -n $nr ]]; then
            [[ ${FAKE_ADD_NR_FAILS:-0} == 1 ]] && exit 1
            [[ -e $dev/video$nr ]] && exit 1
        else
            nr=${FAKE_FIRST_FREE:-0}
            while [[ -e $dev/video$nr ]]; do nr=$((nr + 1)); done
        fi
        for d in "$sys/devices/virtual/video4linux/video$nr" "$sys/class/video4linux/video$nr"; do
            mkdir -p "$d"
            printf '%s\n' "$name" >"$d/name"
        done
        : >"$dev/video$nr"
        echo "/dev/video$nr"
        ;;
    delete)
        [[ ${FAKE_DELETE_BUSY:-0} == 1 ]] && { echo "fake: device busy" >&2; exit 1; }
        printf '%s\n' "${1:-}" >>"$FAKE_ROOT/deleted"
        ;;
    *) exit 1 ;;
esac
EOF
cat >"$bin/pw-dump" <<'EOF'
#!/usr/bin/env bash
# fake: pw-dump [--monitor --no-colors]
# Without FAKE_PW_STREAM: prints the PipeWire state of FAKE_PW_DUMP (a JSON
# file) and ends, with or without --monitor (a stream that ends at once).
# With FAKE_PW_STREAM=PREFIX: call number n (counted in calls.log) reads
# PREFIX.n, a file or a fifo the test writes to, one JSON file name per
# line; with --monitor it prints each file in turn (the state, then each
# change), without it the first one only. It ends at the end of PREFIX.n,
# and at once (exit 1, no connection) when PREFIX.n does not exist.
# FAKE_PW_ACK=1: tells the test on fd 9 "connected n", then "delivered
# NAME" after each file.
printf 'pw-dump %s\n' "$*" >>"$FAKE_ROOT/calls.log"
ack() {
    if [[ ${FAKE_PW_ACK:-0} == 1 ]]; then printf '%s\n' "$1" >&9; fi
}
if [[ -z ${FAKE_PW_STREAM:-} ]]; then
    [[ -n ${FAKE_PW_DUMP:-} && -r $FAKE_PW_DUMP ]] || exit 1
    cat -- "$FAKE_PW_DUMP"
    exit 0
fi
n=$(grep -c '^pw-dump' "$FAKE_ROOT/calls.log")
src=$FAKE_PW_STREAM.$n
[[ -e $src ]] || exit 1
ack "connected $n"
while read -r f; do
    cat -- "$f"
    ack "delivered ${f##*/}"
    [[ ${1:-} == --monitor ]] || break
done <"$src"
EOF
chmod 755 "$bin/modinfo" "$bin/modprobe" "$bin/v4l2loopback-ctl" "$bin/pw-dump"

# Fake PipeWire states. Built like pw-dump's output: the libcamera camera
# nodes carry device.api "libcamera" and node.name "libcamera_input...", the
# camera stack's node node.name "hyprnux-camera.<id>", and their formats in
# info.params.EnumFormat. Names are made up, but the stack's.
pw=$work/pw
mkdir -p -- "$pw"
# Two front cameras at the same priority, the infrared one (GRAY8 only)
# with the lowest serial, so a choice by priority and serial alone would
# take it; our own device as a V4L2 node, ranked above both.
cat >"$pw/two-cameras.json" <<'EOF'
[
  { "id": 40, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "libcamera",
                         "node.name": "libcamera_input.cam-ir", "node.nick": "ir-sensor",
                         "api.libcamera.location": "front", "priority.session": 1100,
                         "object.serial": 100 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "GRAY8" } ] } } },
  { "id": 41, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "libcamera",
                         "node.name": "libcamera_input.cam-colour", "node.nick": "colour-sensor",
                         "api.libcamera.location": "front", "priority.session": 1100,
                         "object.serial": 102 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw",
                  "format": { "default": "NV12", "alt1": "BGRx" } } ] } } },
  { "id": 42, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "v4l2",
                         "node.name": "v4l2_input.hyprnux-camera", "node.nick": "Hyprnux Camera",
                         "priority.session": 2000, "object.serial": 99 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "YUY2" } ] } } },
  { "id": 43, "type": "PipeWire:Interface:Device",
    "info": { "props": { "device.api": "libcamera", "media.class": "Video/Device" } } }
]
EOF
# The infrared sensor as PipeWire showed it on 2026-11-16: no format at all.
cat >"$pw/ir-no-format.json" <<'EOF'
[
  { "id": 40, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "libcamera",
                         "node.name": "libcamera_input.cam-ir", "priority.session": 1100,
                         "object.serial": 100 },
              "params": { "EnumFormat": [ ] } } },
  { "id": 41, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "libcamera",
                         "node.name": "libcamera_input.cam-colour", "priority.session": 1100,
                         "object.serial": 102 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "BGRx" },
                { "mediaType": "video", "mediaSubtype": "raw", "format": "RGBx" } ] } } }
]
EOF
# No colour camera: the infrared sensor and V4L2 devices only.
cat >"$pw/no-colour.json" <<'EOF'
[
  { "id": 40, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "libcamera",
                         "node.name": "libcamera_input.cam-ir", "priority.session": 1100,
                         "object.serial": 100 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "GRAY8" },
                { "mediaType": "video", "mediaSubtype": "raw", "format": "GRAY16_LE" } ] } } },
  { "id": 42, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "v4l2",
                         "node.name": "v4l2_input.webcam", "priority.session": 990,
                         "object.serial": 101 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "YUY2" } ] } } }
]
EOF
# Two colour cameras: the higher priority wins over the lower serial.
cat >"$pw/two-colour.json" <<'EOF'
[
  { "id": 50, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "libcamera",
                         "node.name": "libcamera_input.cam-external", "priority.session": 850,
                         "object.serial": 50 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "NV12" } ] } } },
  { "id": 51, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "libcamera",
                         "node.name": "libcamera_input.cam-front", "priority.session": 1100,
                         "object.serial": 120 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "BGRx" } ] } } }
]
EOF
# The Hyprnux camera stack's node (hyprnux-camera-stack): the
# properties its relay sets (relay/src/node.rs of the stack: media.class,
# media.role, node.name "hyprnux-camera.<id>", node.description, node.driver,
# device.icon-name, priority.session 2000; no device.api) and those PipeWire
# adds to a stream node (a pw-dump of the stack's sandbox run of
# 2026-11-19: media.name, library.name, port.group, stream.is-live, ...).
# Its formats as that dump shows them: NV12 at 1280x720 first, with a
# modifier, then P010_10LE, among others. Next to it: a libcamera colour
# camera and an infrared one at 1100 (a machine that has both, or the
# switch half done), and our own device as a V4L2 node at 2000 with a
# lower serial, which must never be taken.
cat >"$pw/stack-and-libcamera.json" <<'EOF'
[
  { "id": 40, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "libcamera",
                         "node.name": "libcamera_input.cam-ir", "priority.session": 1100,
                         "object.serial": 100 },
              "params": { "EnumFormat": [ ] } } },
  { "id": 41, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "libcamera",
                         "node.name": "libcamera_input.cam-colour", "priority.session": 1100,
                         "object.serial": 102 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "BGRx" } ] } } },
  { "id": 42, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "v4l2",
                         "node.name": "v4l2_input.hyprnux-camera", "node.nick": "Hyprnux Camera",
                         "priority.session": 2000, "object.serial": 99 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "YUY2" } ] } } },
  { "id": 77, "type": "PipeWire:Interface:Node",
    "info": { "props": { "adapt.follower.spa-node": "", "client.id": 76,
                         "clock.quantum-limit": 8192,
                         "device.icon-name": "camera-web", "factory.id": 7,
                         "library.name": "videoconvert/libspa-videoconvert",
                         "media.class": "Video/Source", "media.name": "hyprnux-camera",
                         "media.role": "Camera", "node.async": true,
                         "node.description": "Hyprnux Camera", "node.driver": "true",
                         "node.loop.class": "main", "node.loop.name": "main-loop",
                         "node.name": "hyprnux-camera.ov08x40", "node.want-driver": true,
                         "object.id": 77, "object.register": false,
                         "object.serial": 1203, "port.group": "stream.0",
                         "priority.session": "2000", "stream.is-live": true },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "NV12",
                  "modifier": 0, "size": { "width": 1280, "height": 720 },
                  "framerate": { "num": 200, "denom": 7 } },
                { "mediaType": "video", "mediaSubtype": "raw", "format": "P010_10LE",
                  "size": { "width": 320, "height": 240 },
                  "framerate": { "default": { "num": 30, "denom": 1 },
                                 "min": { "num": 1, "denom": 1 },
                                 "max": { "num": 30, "denom": 1 } } } ] } } }
]
EOF
# The stack's node alone (libcamera gone, as on the machines switched to the
# stack), next to names that only look like it: no id after the dot,
# something before the name, and a name GStreamer could not take. All
# three offer a colour format and rank at 2000 with a lower serial.
cat >"$pw/stack-only.json" <<'EOF'
[
  { "id": 60, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "node.name": "hyprnux-camera.",
                         "priority.session": 2000, "object.serial": 60 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "NV12" } ] } } },
  { "id": 61, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "node.name": "x-hyprnux-camera.cam",
                         "priority.session": 2000, "object.serial": 61 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "NV12" } ] } } },
  { "id": 62, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "node.name": "hyprnux-camera.a b",
                         "priority.session": 2000, "object.serial": 62 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "NV12" } ] } } },
  { "id": 77, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "media.role": "Camera",
                         "node.name": "hyprnux-camera.ov08x40",
                         "node.description": "Hyprnux Camera", "node.driver": "true",
                         "device.icon-name": "camera-web", "priority.session": "2000",
                         "object.serial": 1203 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "NV12",
                  "modifier": 0, "size": { "width": 1280, "height": 720 },
                  "framerate": { "num": 200, "denom": 7 } } ] } } }
]
EOF
# The stack's node before its formats are known, and an infrared (GRAY)
# node of the same naming: neither is a colour camera.
cat >"$pw/stack-no-colour.json" <<'EOF'
[
  { "id": 77, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "node.name": "hyprnux-camera.ov08x40",
                         "priority.session": "2000", "object.serial": 1203 },
              "params": { "EnumFormat": [ ] } } },
  { "id": 78, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "node.name": "hyprnux-camera.ir",
                         "priority.session": "2000", "object.serial": 1204 },
              "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "GRAY16_LE" } ] } } }
]
EOF
# Event stream pieces (pw-dump --monitor prints the objects that changed).
# The colour camera listed before its formats are known; then a change that
# carries its formats only (a form pw-dump never prints: robustness only);
# then its removal (pw-dump's form).
cat >"$pw/colour-no-format-yet.json" <<'EOF'
[
  { "id": 40, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "libcamera",
                         "node.name": "libcamera_input.cam-ir", "priority.session": 1100,
                         "object.serial": 100 },
              "params": { "EnumFormat": [ ] } } },
  { "id": 41, "type": "PipeWire:Interface:Node",
    "info": { "props": { "media.class": "Video/Source", "device.api": "libcamera",
                         "node.name": "libcamera_input.cam-colour", "priority.session": 1100,
                         "object.serial": 102 },
              "params": { "EnumFormat": [ ] } } }
]
EOF
cat >"$pw/colour-formats-only.json" <<'EOF'
[
  { "id": 41,
    "info": { "params": { "EnumFormat": [
                { "mediaType": "video", "mediaSubtype": "raw", "format": "BGRx" } ] } } }
]
EOF
cat >"$pw/colour-removed.json" <<'EOF'
[
  { "id": 41, "info": null }
]
EOF
# The same, in pw-dump's own form and layout (src/tools/pw-dump.c of
# PipeWire 1.6.11): every object printed whole (dump_objects: id, type,
# version, permissions, info; node_dump: ports, change-mask, state, error,
# props, params); params a node does not let read print as []; a removal
# prints {"id": N, "info": null} at once (registry_event_global_remove), or
# "props": null for an object of a type pw-dump has no class for. First
# state: the core, the infrared sensor (no EnumFormat at all), the colour
# camera with EnumFormat still empty.
cat >"$pw/real-colour-no-format.json" <<'EOF'
[
  {
    "id": 0,
    "type": "PipeWire:Interface:Core",
    "version": 4,
    "permissions": [ "r", "x", "m" ],
    "info": {
      "cookie": 1,
      "version": "1.6.11",
      "name": "pipewire-0",
      "change-mask": [ "props" ],
      "props": {
        "core.name": "pipewire-0",
        "object.id": 0,
        "object.serial": 0
      }
    }
  },
  {
    "id": 40,
    "type": "PipeWire:Interface:Node",
    "version": 3,
    "permissions": [ "r", "w", "x", "m" ],
    "info": {
      "max-input-ports": 0,
      "max-output-ports": 1,
      "change-mask": [ "input-ports", "output-ports", "state", "props", "params" ],
      "n-input-ports": 0,
      "n-output-ports": 1,
      "state": "suspended",
      "error": null,
      "props": {
        "api.libcamera.location": "front",
        "device.api": "libcamera",
        "media.class": "Video/Source",
        "node.name": "libcamera_input.cam-ir",
        "object.id": 40,
        "object.serial": 100,
        "priority.session": 1100
      },
      "params": {
      }
    }
  },
  {
    "id": 41,
    "type": "PipeWire:Interface:Node",
    "version": 3,
    "permissions": [ "r", "w", "x", "m" ],
    "info": {
      "max-input-ports": 0,
      "max-output-ports": 1,
      "change-mask": [ "input-ports", "output-ports", "state", "props", "params" ],
      "n-input-ports": 0,
      "n-output-ports": 1,
      "state": "suspended",
      "error": null,
      "props": {
        "api.libcamera.location": "front",
        "device.api": "libcamera",
        "media.class": "Video/Source",
        "node.name": "libcamera_input.cam-colour",
        "object.id": 41,
        "object.serial": 102,
        "priority.session": 1100
      },
      "params": {
        "EnumFormat": [ ],
        "PropInfo": [ ],
        "Props": [ ],
        "Format": [ ],
        "EnumPortConfig": [ ],
        "PortConfig": [ ],
        "Latency": [ ],
        "ProcessLatency": [ ],
        "Tag": [ ]
      }
    }
  }
]
EOF
# An object of a type pw-dump has no class for goes away.
cat >"$pw/real-other-removed.json" <<'EOF'
[
  {
    "id": 77,
    "props": null
  }
]
EOF
# The colour camera's params become readable: pw-dump prints the node again,
# whole, with its formats (node_event_info, then dump_objects).
cat >"$pw/real-colour-with-formats.json" <<'EOF'
[
  {
    "id": 41,
    "type": "PipeWire:Interface:Node",
    "version": 3,
    "permissions": [ "r", "w", "x", "m" ],
    "info": {
      "max-input-ports": 0,
      "max-output-ports": 1,
      "change-mask": [ "params" ],
      "n-input-ports": 0,
      "n-output-ports": 1,
      "state": "suspended",
      "error": null,
      "props": {
        "api.libcamera.location": "front",
        "device.api": "libcamera",
        "media.class": "Video/Source",
        "node.name": "libcamera_input.cam-colour",
        "object.id": 41,
        "object.serial": 102,
        "priority.session": 1100
      },
      "params": {
        "EnumFormat": [
          {
            "mediaType": "video",
            "mediaSubtype": "raw",
            "format": "BGRx",
            "size": { "width": 640, "height": 480 }
          },
          {
            "mediaType": "video",
            "mediaSubtype": "raw",
            "format": { "default": "NV12", "alt1": "NV12", "alt2": "YUY2" },
            "size": { "width": 1280, "height": 720 }
          }
        ],
        "PropInfo": [ ],
        "Props": [ ],
        "Format": [ ],
        "EnumPortConfig": [ ],
        "PortConfig": [ ],
        "Latency": [ ],
        "ProcessLatency": [ ],
        "Tag": [ ]
      }
    }
  }
]
EOF
# The colour camera, gone (pw-dump's form).
cat >"$pw/real-colour-removed.json" <<'EOF'
[
  {
    "id": 41,
    "info": null
  }
]
EOF

new_case() {    # new_case NAME: makes the case folder, prints its path
    local root=$work/cases/$1
    mkdir -p "$root/sys/bus/pci/devices" "$root/sys/devices/virtual/video4linux" \
        "$root/sys/class/video4linux" "$root/dev"
    : >"$root/calls.log"
    : >"$root/deleted"
    : >"$root/stderr"
    printf '%s\n' "$root"
}
pci() {         # pci ROOT SLOT MODALIAS
    mkdir -p "$1/sys/bus/pci/devices/$2"
    printf '%s\n' "$3" >"$1/sys/bus/pci/devices/$2/modalias"
}
v4l2dev() {     # v4l2dev ROOT videoN NAME: a device someone else made
    local d
    for d in "$1/sys/devices/virtual/video4linux/$2" "$1/sys/class/video4linux/$2"; do
        mkdir -p "$d"
        printf '%s\n' "$3" >"$d/name"
    done
    : >"$1/dev/$2"
}
loopdev() {     # loopdev ROOT videoN NAME: a v4l2loopback device (its attributes)
    v4l2dev "$@"
    : >"$1/sys/class/video4linux/$2/max_openers"
    : >"$1/sys/class/video4linux/$2/buffers"
}
capdev() {      # capdev ROOT videoN NAME: a camera's capture node (a "device" link)
    v4l2dev "$@"
    mkdir -p "$1/sys/class/video4linux/$2/device"
}
fake_relayd() { # fake_relayd ROOT: a v4l2-relayd that records its start
    cat >"$1/fake-relayd" <<'EOF'
#!/usr/bin/env bash
printf 'fake-relayd %s\n' "$*" >>"$FAKE_ROOT/calls.log"
EOF
    chmod 755 "$1/fake-relayd"
}
run_loopback() { # run_loopback ROOT ARG [VAR=value...]: sets rc
    local root=$1 arg=$2
    shift 2
    rc=0
    env "$@" FAKE_ROOT="$root" HYPRNUX_CAMERA_SYSFS="$root/sys" HYPRNUX_CAMERA_DEV="$root/dev" \
        HYPRNUX_CAMERA_TOOLS="$bin" \
        bash "$loopback" ${arg:+"$arg"} >"$root/stdout" 2>>"$root/stderr" || rc=$?
}
run_relay() {   # run_relay ROOT ARG [VAR=value...]: sets rc, the command in printed[]
    local root=$1 arg=$2
    shift 2
    rc=0
    env FAKE_PW_DUMP="$pw/two-cameras.json" "$@" FAKE_ROOT="$root" PATH="$bin:$PATH" \
        GST_REGISTRY_1_0="$registry" GST_REGISTRY="$registry" \
        HYPRNUX_CAMERA_SYSFS="$root/sys" HYPRNUX_CAMERA_RELAY_LINK="$root/dev/hyprnux-camera" \
        HYPRNUX_CAMERA_RELAY_BIN="$root/fake-relayd" \
        bash "$relay" ${arg:+"$arg"} >"$root/stdout" 2>>"$root/stderr" || rc=$?
    printed=()
    if (( rc == 0 )) && [[ $arg == --print && -s $root/stdout ]]; then
        # camera-relay --print writes the command quoted with printf %q.
        eval "printed=( $(<"$root/stdout") )"
    fi
}
# A relay in the background, driven by the test, never by a delay. Its fd 9
# is the write end of the fifo ROOT/ack, which the test reads: the fake
# pw-dump says there when it connects and what it delivered; the test
# reads the end of it once the relay and all its children have ended.
start_relay() { # start_relay ROOT ARG [VAR=value...]: sets relay_pid, ack_fd
    local root=$1 arg=$2 hold w
    shift 2
    mkfifo -- "$root/ack"
    exec {hold}<>"$root/ack"
    exec {w}>"$root/ack"
    env FAKE_PW_ACK=1 FAKE_PW_STREAM="$root/stream" "$@" FAKE_ROOT="$root" PATH="$bin:$PATH" \
        GST_REGISTRY_1_0="$registry" GST_REGISTRY="$registry" \
        HYPRNUX_CAMERA_SYSFS="$root/sys" HYPRNUX_CAMERA_RELAY_LINK="$root/dev/hyprnux-camera" \
        HYPRNUX_CAMERA_RELAY_BIN="$root/fake-relayd" \
        bash "$relay" ${arg:+"$arg"} >"$root/stdout" 2>>"$root/stderr" 9>&"$w" &
    relay_pid=$!
    exec {w}>&-
    exec {ack_fd}<"$root/ack"
    exec {hold}>&-
}
next_ack() {    # next_ack: the fake's next line in ack_line, "EOF" at the end
    ack_line=EOF
    IFS= read -r ack_line <&"$ack_fd" || ack_line=EOF
}
expect_ack() {  # expect_ack TEXT WHAT
    next_ack
    if [[ $ack_line == "$1" ]]; then ok; else fail "$2: fake pw-dump said \"$ack_line\", expected \"$1\""; fi
}
send() {        # send FD FILE: one PipeWire state (or change) on the fake stream
    ( trap '' PIPE; printf '%s\n' "$2" >&"$1" ) 2>/dev/null || true
}
end_relay() {   # end_relay ROOT: reads the fake's words to the end, then
                # sets rc (the relay's exit) and printed[] (--print)
    local root=$1
    while IFS= read -r ack_line <&"$ack_fd"; do
        printf '%s\n' "$ack_line" >>"$root/acks"
    done
    exec {ack_fd}<&-
    rc=0
    wait "$relay_pid" || rc=$?
    printed=()
    if (( rc == 0 )) && [[ -s $root/stdout ]]; then
        eval "printed=( $(<"$root/stdout") )"
    fi
}

ipu6='pci:v00008086d00009A19sv00000000sd00000000bc04sc80i00'
ipu7='pci:v00008086d0000645Dsv00000000sd00000000bc04sc80i00'
usb='pci:v00008086d0000A0EDsv00000000sd00000000bc0Csc03i30'
add_args="--name $label --exclusive-caps 1 --max-width 1920 --max-height 1080"

# check
r=$(new_case check-ipu6)
pci "$r" 0000:00:05.0 "$ipu6"
pci "$r" 0000:00:14.0 "$usb"
run_loopback "$r" check
expect_rc 0 "$rc" "check, IPU6 present"
r=$(new_case check-ipu7)
pci "$r" 0000:00:05.0 "$ipu7"
run_loopback "$r" check
expect_rc 0 "$rc" "check, IPU7 present"
r=$(new_case check-none)
pci "$r" 0000:00:14.0 "$usb"
run_loopback "$r" check
expect_rc 1 "$rc" "check, no IPU"
r=$(new_case check-no-alias)
pci "$r" 0000:00:05.0 "$ipu6"
run_loopback "$r" check FAKE_NO_ALIASES=1
expect_rc 1 "$rc" "check, modinfo knows no IPU module"
expect_none "$r/calls.log" "modprobe" "check loads nothing"

# add: nobody loaded the module
r=$(new_case add-fresh)
run_loopback "$r" add
expect_rc 0 "$rc" "add, module not loaded"
expect_line "$r/calls.log" "modprobe v4l2loopback devices=0" "add loads the module with no device of its own"
expect_line "$r/calls.log" "v4l2loopback-ctl add $add_args 0" "add asks for /dev/video0"
expect_name "$r" video0 "$label" "add, module not loaded"
# The module's 2 buffers stay: with v4l2loopback 0.15.x more buffers can
# end the relay (camera-loopback, ctl_add()).
expect_none "$r/calls.log" "--buffers" "add keeps the module's buffer count"
expect_none "$r/calls.log" " -b " "add keeps the module's buffer count"
expect_none "$r/calls.log" "max_buffers" "add loads the module with its default buffer count"
# add again: nothing new
run_loopback "$r" add
expect_rc 0 "$rc" "add, device already there"
expect_count "$r/calls.log" "v4l2loopback-ctl add" 1 "add, device already there"
expect_count "$r/calls.log" "modprobe" 1 "add, module already loaded"
expect_text "$r/stderr" "already there" "add, device already there"
# remove: our device
run_loopback "$r" remove
expect_rc 0 "$rc" "remove"
expect_line "$r/calls.log" "v4l2loopback-ctl delete 0" "remove deletes our device"

# add: someone else's device on /dev/video0 (the module loaded by another tool)
r=$(new_case add-next-to-other)
mkdir -p "$r/sys/module/v4l2loopback"
v4l2dev "$r" video0 "Dummy video device (0x0000)"
run_loopback "$r" add
expect_rc 0 "$rc" "add next to another device"
expect_none "$r/calls.log" "modprobe" "add next to another device: no modprobe"
expect_line "$r/calls.log" "v4l2loopback-ctl add $add_args" "add next to another device: first free number"
expect_name "$r" video0 "Dummy video device (0x0000)" "the other device stays"
expect_name "$r" video1 "$label" "add next to another device"
run_loopback "$r" remove
expect_line "$r/calls.log" "v4l2loopback-ctl delete 1" "remove deletes ours, not the other"
expect_count "$r/calls.log" "delete" 1 "remove deletes one device"

# add: "add 0" refused, then the first free number
r=$(new_case add-nr-refused)
run_loopback "$r" add FAKE_ADD_NR_FAILS=1
expect_rc 0 "$rc" "add when /dev/video0 is refused"
expect_count "$r/calls.log" "v4l2loopback-ctl add" 2 "add when /dev/video0 is refused"
expect_name "$r" video0 "$label" "add when /dev/video0 is refused"

# add: above /dev/video63, a warning (WebRTC's list ends there)
r=$(new_case add-high-number)
mkdir -p "$r/sys/module/v4l2loopback"
v4l2dev "$r" video0 "ipu6"
run_loopback "$r" add FAKE_FIRST_FREE=70
expect_rc 0 "$rc" "add above /dev/video63"
expect_name "$r" video70 "$label" "add above /dev/video63"
expect_text "$r/stderr" "Discord will not list it" "add above /dev/video63 warns"

# add: no device came
r=$(new_case add-fails)
run_loopback "$r" add FAKE_ADD_FAILS=1
if (( rc != 0 )); then ok; else fail "add when v4l2loopback-ctl fails: exit 0"; fi

# remove: nothing to remove, and a busy device
r=$(new_case remove-none)
run_loopback "$r" remove
expect_rc 0 "$rc" "remove with no device"
expect_none "$r/calls.log" "delete" "remove with no device"
r=$(new_case remove-busy)
mkdir -p "$r/sys/module/v4l2loopback"
v4l2dev "$r" video4 "$label"
run_loopback "$r" remove FAKE_DELETE_BUSY=1
expect_rc 0 "$rc" "remove, device open"
expect_text "$r/stderr" "left in place" "remove, device open"

# usage
r=$(new_case usage)
run_loopback "$r" ""
expect_rc 2 "$rc" "no argument"

# camera-relay
colour=libcamera_input.cam-colour
want_in="pipewiresrc client-name=hyprnux-camera-relay do-timestamp=true target-object=$colour ! videoscale ! videoconvert ! videorate skip-to-first=true max-duplication-time=1000000000"
want_out_a="appsrc name=appsrc max-buffers=2 max-bytes=0 leaky-type=downstream caps=video/x-raw,format=YUY2,width=1280,height=720,framerate=30/1,pixel-aspect-ratio=1/1"
gst_product='GST_DEBUG=*:1,v4l2allocator:0'
gst_debug='GST_DEBUG=*:2,V4L2_RELAYD:6,pipewiresrc:4,v4l2sink:5'
r=$(new_case relay)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
run_relay "$r" --print
expect_rc 0 "$rc" "relay --print"
if [[ ${#printed[@]} == 11 && ${printed[0]} == env && ${printed[1]} == "$gst_product" \
    && ${printed[2]} == GST_DEBUG_NO_COLOR=1 && ${printed[3]} == flock && ${printed[4]} == --no-fork \
    && ${printed[5]} == "$r/dev/video3" && ${printed[6]} == "$r/fake-relayd" \
    && ${printed[7]} == -i && ${printed[8]} == "$want_in" && ${printed[9]} == -o \
    && ${printed[10]} == "$want_out_a ! videoconvert ! v4l2sink name=v4l2sink device=$r/dev/video3 sync=false" ]]; then
    ok
else
    fail "relay --print: unexpected command: $(<"$r/stdout")"
fi
# Cadence (2026-11-16 loop): the input's videorate never fills from
# time 0 (skip-to-first) nor a long hole (max-duplication-time), and the
# output appsrc keeps 2 frames at most, dropping the oldest. Each element
# once, with its settings: no second videorate or appsrc without them.
in_words=" ${printed[8]:-} "
out_words=" ${printed[10]:-} "
if [[ $in_words == *" videorate skip-to-first=true max-duplication-time=1000000000 "* \
    && $(grep -o -w videorate <<<"$in_words" | wc -l) == 1 ]]; then
    ok
else
    fail "relay input: videorate without skip-to-first and a duplication bound (${printed[8]:-})"
fi
if [[ $out_words == *" appsrc name=appsrc max-buffers=2 max-bytes=0 leaky-type=downstream "* \
    && $(grep -o -w appsrc <<<"${out_words//name=appsrc/}" | wc -l) == 1 ]]; then
    ok
else
    fail "relay output: appsrc not bounded to 2 leaky frames (${printed[10]:-})"
fi
expect_none "$r/stdout" "skip-to-first=false" "relay never fills from time 0"
expect_none "$r/stdout" "max-buffers=0" "relay output never unbounded"
run_relay "$r" --print HYPRNUX_CAMERA_RELAY_TARGET=$colour HYPRNUX_CAMERA_RELAY_DEBUG=1
expect_rc 0 "$rc" "relay --print with a target and debug"
if [[ ${#printed[@]} == 12 && ${printed[1]} == "$gst_debug" \
    && ${printed[8]} == *" target-object=$colour ! videoscale "* && ${printed[11]} == -d ]]; then
    ok
else
    fail "relay --print with a target and debug: $(<"$r/stdout")"
fi
# The log: in the product, errors of every category but v4l2allocator (the
# v4l2loopback 0.15 "was not queued" line, about 15 a second); the last
# entry is v4l2allocator's, so it wins over "*" (left to right). Debug mode
# keeps that category and logs one v4l2sink line per frame (level 5).
gst_levels=${gst_product#GST_DEBUG=}
IFS=, read -r -a gst_entries <<<"$gst_levels"
if [[ ${#gst_entries[@]} == 2 && ${gst_entries[0]} == '*:1' \
    && ${gst_entries[1]} == 'v4l2allocator:0' ]]; then
    ok
else
    fail "product log: only v4l2allocator is off, after *:1 ($gst_levels)"
fi
expect_none "$relay" "V4L2_RELAYD:0" "camera-relay never turns off its own errors"
expect_none "$relay" "v4l2sink:0" "camera-relay never turns off v4l2sink errors"
expect_none "$relay" "*:0" "camera-relay never turns off every category"
if [[ $gst_debug != *v4l2allocator* && $gst_debug == *",v4l2sink:5"* ]]; then
    ok
else
    fail "debug log: keeps v4l2allocator, v4l2sink at 5 ($gst_debug)"
fi
run_relay "$r" --print "HYPRNUX_CAMERA_RELAY_TARGET=a b;c"
expect_rc 78 "$rc" "relay, bad target"
run_relay "$r" --print HYPRNUX_CAMERA_RELAY_DEBUG=2
expect_rc 78 "$rc" "relay, bad debug value"
run_relay "$r" --foo
expect_rc 78 "$rc" "relay, unknown argument"
# Without --print: dev/video3 is a plain file here, so the relay stops
# before flock and v4l2-relayd (69), and nothing is run.
run_relay "$r" ""
expect_rc 69 "$rc" "relay, not a character device"
r=$(new_case relay-no-device)
run_relay "$r" --print
expect_rc 75 "$rc" "relay, no device"
r=$(new_case relay-not-video)
: >"$r/dev/notvideo"
ln -s notvideo "$r/dev/hyprnux-camera"
run_relay "$r" --print
expect_rc 69 "$rc" "relay, link to a file that is no video device"
r=$(new_case relay-other-name)
loopdev "$r" video0 "Dummy video device (0x0000)"
ln -s video0 "$r/dev/hyprnux-camera"
run_relay "$r" --print
expect_rc 69 "$rc" "relay, device of another name"

# Case 1: two libcamera cameras, one of them infrared. The
# colour one is chosen, the infrared one never, our own V4L2 device never.
r=$(new_case relay-two-cameras)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
run_relay "$r" --camera
expect_rc 0 "$rc" "two cameras, --camera"
expect_stdout "$r" "$colour" "two cameras (infrared GRAY8 first): the colour one"
run_relay "$r" --print
expect_rc 0 "$rc" "two cameras, --print"
if [[ ${printed[8]:-} == "$want_in" ]]; then ok; else fail "two cameras, --print: input ${printed[8]:-none}"; fi
run_relay "$r" --camera FAKE_PW_DUMP="$pw/ir-no-format.json"
expect_rc 0 "$rc" "two cameras, infrared without formats, --camera"
expect_stdout "$r" "$colour" "two cameras (infrared without formats, as measured): the colour one"
run_relay "$r" --camera FAKE_PW_DUMP="$pw/two-colour.json"
expect_rc 0 "$rc" "two colour cameras, --camera"
expect_stdout "$r" "libcamera_input.cam-front" "two colour cameras: the higher priority"
run_relay "$r" --print HYPRNUX_CAMERA_RELAY_TARGET=libcamera_input.cam-ir
expect_rc 78 "$rc" "two cameras, target = the infrared one"
expect_text "$r/stderr" "is not a colour camera" "two cameras, target = the infrared one"
run_relay "$r" --print HYPRNUX_CAMERA_RELAY_TARGET=102
expect_rc 0 "$rc" "two cameras, target = the colour one's serial"
if [[ ${printed[8]:-} == "$want_in" ]]; then ok; else fail "two cameras, target serial: input ${printed[8]:-none}"; fi
r=$(new_case relay-no-colour)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
fake_relayd "$r"
run_relay "$r" --camera FAKE_PW_DUMP="$pw/no-colour.json"
expect_rc 75 "$rc" "no colour camera, --camera"
run_relay "$r" "" FAKE_PW_DUMP="$pw/no-colour.json"
expect_rc 74 "$rc" "no colour camera, relay (stream ended)"
expect_text "$r/stderr" "no colour camera" "no colour camera, relay"
expect_none "$r/calls.log" "fake-relayd" "no colour camera: v4l2-relayd not started"

# The Hyprnux camera stack's node (hyprnux-camera.<id>). It ranks
# first (priority.session 2000) above a libcamera colour camera, never
# loses to our own V4L2 device, and look-alike names are refused.
stack=hyprnux-camera.ov08x40
want_stack_in="pipewiresrc client-name=hyprnux-camera-relay do-timestamp=true target-object=$stack ! videoscale ! videoconvert ! videorate skip-to-first=true max-duplication-time=1000000000"
r=$(new_case relay-stack)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
run_relay "$r" --camera FAKE_PW_DUMP="$pw/stack-and-libcamera.json"
expect_rc 0 "$rc" "stack and libcamera, --camera"
expect_stdout "$r" "$stack" "stack and libcamera: the stack's node first"
run_relay "$r" --print FAKE_PW_DUMP="$pw/stack-and-libcamera.json"
expect_rc 0 "$rc" "stack and libcamera, --print"
if [[ ${printed[8]:-} == "$want_stack_in" ]]; then ok; else fail "stack and libcamera, --print: input ${printed[8]:-none}"; fi
run_relay "$r" --print FAKE_PW_DUMP="$pw/stack-and-libcamera.json" HYPRNUX_CAMERA_RELAY_TARGET="$colour"
expect_rc 0 "$rc" "stack and libcamera, target = the libcamera camera"
if [[ ${printed[8]:-} == "$want_in" ]]; then ok; else fail "stack and libcamera, target libcamera: input ${printed[8]:-none}"; fi
run_relay "$r" --print FAKE_PW_DUMP="$pw/stack-and-libcamera.json" HYPRNUX_CAMERA_RELAY_TARGET=1203
expect_rc 0 "$rc" "stack and libcamera, target = the stack's serial"
if [[ ${printed[8]:-} == "$want_stack_in" ]]; then ok; else fail "stack and libcamera, target serial: input ${printed[8]:-none}"; fi
run_relay "$r" --print FAKE_PW_DUMP="$pw/stack-and-libcamera.json" HYPRNUX_CAMERA_RELAY_TARGET=v4l2_input.hyprnux-camera
expect_rc 78 "$rc" "stack and libcamera, target = our own V4L2 device"
expect_text "$r/stderr" "is not a colour camera" "stack and libcamera, target = our own V4L2 device"
run_relay "$r" --camera FAKE_PW_DUMP="$pw/stack-only.json"
expect_rc 0 "$rc" "stack only, --camera"
expect_stdout "$r" "$stack" "stack only (look-alike names at 2000, lower serials): the stack's node"
for name in "hyprnux-camera." x-hyprnux-camera.cam; do
    run_relay "$r" --print FAKE_PW_DUMP="$pw/stack-only.json" HYPRNUX_CAMERA_RELAY_TARGET="$name"
    expect_rc 78 "$rc" "stack only, target = look-alike $name"
done
r=$(new_case relay-stack-no-colour)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
run_relay "$r" --camera FAKE_PW_DUMP="$pw/stack-no-colour.json"
expect_rc 75 "$rc" "stack without formats yet and a GRAY node, --camera"

# Case 2: an output that is no usable device. The relay ends
# with 69 (restarted by the unit) and never starts v4l2-relayd, which would
# stay alive and silent with an output pipeline that cannot start.
r=$(new_case relay-output-not-char)
loopdev "$r" video5 "$label"
ln -s video5 "$r/dev/hyprnux-camera"
fake_relayd "$r"
run_relay "$r" ""
expect_rc 69 "$rc" "output not a character device"
expect_text "$r/stderr" "is not a character device" "output not a character device"
expect_none "$r/calls.log" "fake-relayd" "output not a character device: v4l2-relayd not started"
r=$(new_case relay-output-not-loopback)
capdev "$r" video6 "$label"
ln -s video6 "$r/dev/hyprnux-camera"
fake_relayd "$r"
run_relay "$r" ""
expect_rc 69 "$rc" "output not a v4l2loopback device"
expect_text "$r/stderr" "is not a v4l2loopback device" "output not a v4l2loopback device"
expect_none "$r/calls.log" "fake-relayd" "output not a v4l2loopback device: v4l2-relayd not started"
# 69 and 74 are restarted by the unit: neither a success nor a "no restart"
# code.
for code in 69 74; do
    if grep -q -x -E "SuccessExitStatus=.*\\b$code\\b.*|RestartPreventExitStatus=.*\\b$code\\b.*" "$userunit"; then
        fail "hyprnux-camera-relay.service: $code would not be restarted"
    else
        ok
    fi
done
expect_line "$userunit" "Restart=always" "hyprnux-camera-relay.service restarts"

# The relay waits for the colour camera on PipeWire's event
# stream (pw-dump --monitor). The fake stream is driven by the test.
waiting="waiting for a colour camera in PipeWire"
monitor="pw-dump --monitor --no-colors"

# Case 1: the colour camera is listed after the relay got its first state.
# First state: the infrared sensor and a webcam, no colour camera (WirePlumber
# has not listed it yet). The test sends the colour camera only once the
# fake said it delivered that first state. The relay takes it (--print: the
# v4l2-relayd command on the colour camera), from the same stream.
r=$(new_case relay-camera-later)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
mkfifo -- "$r/stream.1"
start_relay "$r" --print
expect_ack "connected 1" "camera later: the relay follows PipeWire's events"
if [[ $ack_line == "connected 1" ]]; then
    exec {ctl}>"$r/stream.1"
    send "$ctl" "$pw/no-colour.json"
    expect_ack "delivered no-colour.json" "camera later: first state, no colour camera"
    send "$ctl" "$pw/two-cameras.json"
    exec {ctl}>&-
fi
end_relay "$r"
expect_rc 0 "$rc" "camera later, --print"
if [[ ${printed[8]:-} == "$want_in" ]]; then ok; else fail "camera later, --print: input ${printed[8]:-none}"; fi
expect_line "$r/calls.log" "$monitor" "camera later: pw-dump --monitor"
expect_count "$r/calls.log" "pw-dump" 1 "camera later: one stream"
expect_count "$r/stderr" "$waiting" 1 "camera later: one line while it waits"

# Case 2: no colour camera ever. The relay waits and starts nothing while
# the stream is open; when the stream ends it stops with 74 (the unit
# starts it again), without v4l2-relayd and without a second connection of
# its own: PipeWire's restarts are the unit's (BindsTo=, .wants/ link).
r=$(new_case relay-no-camera-waits)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
fake_relayd "$r"
mkfifo -- "$r/stream.1"
start_relay "$r" ""
expect_ack "connected 1" "no camera: the relay follows PipeWire's events"
if [[ $ack_line == "connected 1" ]]; then
    exec {ctl}>"$r/stream.1"
    send "$ctl" "$pw/no-colour.json"
    expect_ack "delivered no-colour.json" "no camera: first state"
    send "$ctl" "$pw/no-colour.json"
    expect_ack "delivered no-colour.json" "no camera: a change, still no colour camera"
    # The stream is open: the relay is still there, waiting; nothing
    # started, one line in its log.
    if kill -0 "$relay_pid" 2>/dev/null; then ok; else fail "no camera: the relay ended while waiting"; fi
    expect_none "$r/calls.log" "fake-relayd" "no camera, waiting: v4l2-relayd not started"
    expect_count "$r/stderr" "$waiting" 1 "no camera, waiting: one line in the log"
    expect_none "$r/stderr" "stream ended" "no camera, waiting: no end yet"
    exec {ctl}>&-
fi
end_relay "$r"
expect_rc 74 "$rc" "no camera, stream ended"
expect_text "$r/stderr" "event stream ended: started again by the unit" "no camera, stream ended"
expect_none "$r/calls.log" "fake-relayd" "no camera: v4l2-relayd never started"
expect_count "$r/calls.log" "$monitor" 1 "no camera: one stream, no reconnection of its own"
expect_count "$r/stderr" "$waiting" 1 "no camera: one line while it waits"

# Case 3: PipeWire restarted while the relay waits. The first stream ends
# with no colour camera: the relay ends with 74. The unit starts it again
# (here, a second run); the new stream lists the camera; it is taken.
r=$(new_case relay-pipewire-restarted)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
printf '%s\n' "$pw/no-colour.json" >"$r/stream.1"
printf '%s\n' "$pw/no-colour.json" "$pw/two-cameras.json" >"$r/stream.2"
run_relay "$r" --print FAKE_PW_STREAM="$r/stream"
expect_rc 74 "$rc" "PipeWire restarted: the first run ends with the stream"
expect_count "$r/calls.log" "$monitor" 1 "PipeWire restarted: the first run, one stream"
run_relay "$r" --print FAKE_PW_STREAM="$r/stream"
expect_rc 0 "$rc" "PipeWire restarted, the unit's next run, --print"
if [[ ${printed[8]:-} == "$want_in" ]]; then ok; else fail "PipeWire restarted, --print: input ${printed[8]:-none}"; fi
expect_count "$r/calls.log" "$monitor" 2 "PipeWire restarted: one stream per run"

# Case 4: camera listed at start, on the stream: taken from the first state.
r=$(new_case relay-camera-at-start)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
printf '%s\n' "$pw/two-cameras.json" >"$r/stream.1"
run_relay "$r" --print FAKE_PW_STREAM="$r/stream"
expect_rc 0 "$rc" "camera at start, --print"
if [[ ${printed[8]:-} == "$want_in" ]]; then ok; else fail "camera at start, --print: input ${printed[8]:-none}"; fi
expect_count "$r/calls.log" "$monitor" 1 "camera at start: one stream"

# Case 5: the camera's formats come in a later change that carries them
# only: merged with what the relay already knows, the camera is taken.
# pw-dump never prints part of an object (case 7 is its own form): this
# case only shows the relay does not depend on it.
r=$(new_case relay-formats-later)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
printf '%s\n' "$pw/colour-no-format-yet.json" "$pw/colour-formats-only.json" >"$r/stream.1"
run_relay "$r" --print FAKE_PW_STREAM="$r/stream"
expect_rc 0 "$rc" "formats in a later change, --print"
if [[ ${printed[8]:-} == "$want_in" ]]; then ok; else fail "formats in a later change: input ${printed[8]:-none}"; fi

# Case 6: the camera removed before its formats came: the change that
# follows is no camera (no node, no name), so none is taken.
r=$(new_case relay-camera-removed)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
printf '%s\n' "$pw/colour-no-format-yet.json" "$pw/colour-removed.json" \
    "$pw/colour-formats-only.json" >"$r/stream.1"
run_relay "$r" --print FAKE_PW_STREAM="$r/stream"
expect_rc 74 "$rc" "camera removed, stream ended, --print"

# Case 7 (pw-dump's own form, PipeWire 1.6.11): the colour camera listed
# with EnumFormat empty, an object of another type removed ("props": null),
# then the camera printed again whole with its formats: taken, from the
# same stream.
r=$(new_case relay-real-formats-later)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
printf '%s\n' "$pw/real-colour-no-format.json" "$pw/real-other-removed.json" \
    "$pw/real-colour-with-formats.json" >"$r/stream.1"
run_relay "$r" --print FAKE_PW_STREAM="$r/stream"
expect_rc 0 "$rc" "pw-dump's form, formats in a later whole object, --print"
if [[ ${printed[8]:-} == "$want_in" ]]; then ok; else fail "pw-dump's form, formats later: input ${printed[8]:-none}"; fi
expect_count "$r/calls.log" "$monitor" 1 "pw-dump's form, formats later: one stream"

# Case 8 (pw-dump's own form): the colour camera listed without formats,
# then removed; the stream ends: none taken, 74, one stream.
r=$(new_case relay-real-removed)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
printf '%s\n' "$pw/real-colour-no-format.json" "$pw/real-colour-removed.json" >"$r/stream.1"
run_relay "$r" --print FAKE_PW_STREAM="$r/stream"
expect_rc 74 "$rc" "pw-dump's form, camera removed before its formats, --print"
expect_text "$r/stderr" "event stream ended: started again by the unit" "pw-dump's form, camera removed"
expect_count "$r/calls.log" "$monitor" 1 "pw-dump's form, camera removed: one stream"

# Case 9: the answer comes while the stream stays open. The
# fake stream delivers a state with no colour camera, then the colour
# camera, and stays open: the test keeps its end of the fifo until the
# relay has ended. The relay must end on its own (--print: the v4l2-relayd
# command on the colour camera, exit 0) with the stream open; a filter that
# held its answer until the end of its input would keep it waiting. The
# relay's end is seen on the ack fifo: end of file once the relay and the
# fake pw-dump it stops have both ended. Nothing here waits for a delay:
# read -t is only a guard, so that a failure cannot block the test.
guard=30
r=$(new_case relay-stream-stays-open)
loopdev "$r" video3 "$label"
ln -s video3 "$r/dev/hyprnux-camera"
mkfifo -- "$r/stream.1"
start_relay "$r" --print
expect_ack "connected 1" "stream stays open: the relay follows PipeWire's events"
ended=no
if [[ $ack_line == "connected 1" ]]; then
    exec {ctl}>"$r/stream.1"
    send "$ctl" "$pw/no-colour.json"
    expect_ack "delivered no-colour.json" "stream stays open: first state, no colour camera"
    send "$ctl" "$pw/two-cameras.json"
    printf '%s\n' "test: sent two-cameras.json, stream left open" >>"$r/order"
    # The stream stays open here (ctl is not closed). The fake may still say
    # it delivered the camera, or be stopped by the relay before it does;
    # then the end of file.
    for step in 1 2; do
        if IFS= read -r -t "$guard" ack_line <&"$ack_fd"; then
            printf 'fake: %s\n' "$ack_line" >>"$r/order"
            if [[ $step == 1 && $ack_line == "delivered two-cameras.json" ]]; then
                continue
            fi
            ended="no: fake pw-dump said \"$ack_line\""
        elif (( $? > 128 )); then
            ended="no: still running after the ${guard} s guard"
        else
            ended=yes
        fi
        break
    done
    if [[ $ended == yes ]]; then
        printf '%s\n' "ack fifo: end of file, the relay and the fake pw-dump ended, stream still open" >>"$r/order"
    fi
    # Its command is printed before the stream ends.
    if [[ $ended == yes && -s $r/stdout ]]; then ok; else fail "stream stays open: nothing printed while the stream was open"; fi
    exec {ctl}>&-
    printf '%s\n' "test: closed the stream" >>"$r/order"
fi
if [[ $ended == yes ]]; then ok; else fail "stream stays open: the relay did not end with the stream open ($ended)"; fi
end_relay "$r"
expect_rc 0 "$rc" "stream stays open, --print"
if [[ ${printed[8]:-} == "$want_in" ]]; then ok; else fail "stream stays open, --print: input ${printed[8]:-none}"; fi
expect_count "$r/calls.log" "$monitor" 1 "stream stays open: one stream"
expect_count "$r/stderr" "$waiting" 1 "stream stays open: one line while it waits"

# --camera still looks once, without waiting.
r=$(new_case relay-camera-once)
printf '%s\n' "$pw/no-colour.json" "$pw/two-cameras.json" >"$r/stream.1"
run_relay "$r" --camera FAKE_PW_STREAM="$r/stream"
expect_rc 75 "$rc" "--camera looks once"
expect_line "$r/calls.log" "pw-dump " "--camera: pw-dump without --monitor"

# One device name everywhere.
expect_line "$loopback" "readonly LABEL=\"$label\"" "camera-loopback name"
expect_line "$relay" "readonly LABEL=\"$label\"" "camera-relay name"
expect_line "$rules" "ATTR{name}!=\"$label\", GOTO=\"hyprnux_camera_relay_end\"" "udev rule name"
expect_line "$wpconf" "        device.product.name = \"$label\"" "WirePlumber rule name"

# camera-loopback (root) runs its tools from /usr/bin, never through PATH.
expect_line "$loopback" 'readonly TOOLS=${HYPRNUX_CAMERA_TOOLS:-/usr/bin}' "camera-loopback tools folder"
if grep -v -E '^[[:space:]]*#' "$loopback" \
    | grep -q -E '(^|[[:space:](;|&])(modinfo|modprobe|v4l2loopback-ctl)[[:space:]]'; then
    fail "camera-loopback: a tool called through PATH"
else
    ok
fi
# camera-relay leaves the GStreamer registry to the user.
expect_none "$relay" "GST_REGISTRY=" "camera-relay sets no registry"
expect_none "$relay" "GST_REGISTRY_1_0=" "camera-relay sets no registry"

# The units: the lines the package depends on.
for want in \
    'DefaultDependencies=no' \
    'Before=systemd-udev-trigger.service sysinit.target shutdown.target' \
    'Type=oneshot' \
    'RemainAfterExit=yes' \
    'ExecCondition=/usr/lib/hyprnux-camera-relay/camera-loopback check' \
    'ExecStart=/usr/lib/hyprnux-camera-relay/camera-loopback add' \
    'ExecStop=-/usr/lib/hyprnux-camera-relay/camera-loopback remove' \
    'WantedBy=sysinit.target'; do
    expect_line "$sysunit" "$want" "hyprnux-camera-loopback.service"
done
# No mount namespace for the early boot service (PrivateNetwork makes one).
for word in 'PrivateNetwork=' 'ProtectSystem=' 'ProtectHome=' 'PrivateMounts='; do
    expect_none "$sysunit" "$word" "hyprnux-camera-loopback.service, no mount namespace"
done
for want in \
    'ConditionUser=!@system' \
    'ConditionPathExists=/dev/hyprnux-camera' \
    'PartOf=graphical-session.target' \
    'BindsTo=pipewire.service' \
    'After=graphical-session.target pipewire.service wireplumber.service' \
    'ExecStart=/usr/lib/hyprnux-camera-relay/camera-relay' \
    'RestartMode=direct' \
    'SuccessExitStatus=75' \
    'RestartPreventExitStatus=75 78' \
    'WantedBy=hyprnux-session.target' \
    'WantedBy=pipewire.service'; do
    expect_line "$userunit" "$want" "hyprnux-camera-relay.service"
done

# The udev rule: a link only; rights stay those of every camera; the link
# name never starts with "video" (apps would list the device twice).
expect_line "$rules" 'SYMLINK+="hyprnux-camera"' "udev rule link"
for word in 'MODE=' 'GROUP=' 'OWNER=' 'RUN' 'SYMLINK+="video'; do
    expect_none "$rules" "$word" "udev rule"
done

# The WirePlumber file: one section, one rule, balanced, parsed.
body=$(sed -e 's/#.*$//' -- "$wpconf")
n=$(grep -c -E '^monitor\.v4l2\.rules = \[' <<<"$body" || true)
if [[ $n == 1 ]]; then ok; else fail "51-hyprnux-camera-relay.conf: monitor.v4l2.rules $n times"; fi
n=$(grep -c -F 'device.disabled = true' <<<"$body" || true)
if [[ $n == 1 ]]; then ok; else fail "51-hyprnux-camera-relay.conf: device.disabled $n times"; fi
n=$(grep -c -E '^[a-z]' <<<"$body" || true)
if [[ $n == 1 ]]; then ok; else fail "51-hyprnux-camera-relay.conf: $n top-level sections, expected 1"; fi
if sed -e 's/"[^"]*"//g' <<<"$body" | awk '
    /"/ { err = 1 }
    {
        for (i = 1; i <= length($0); i++) {
            c = substr($0, i, 1)
            if (c == "[") sq++
            else if (c == "]") sq--
            else if (c == "{") br++
            else if (c == "}") br--
            if (sq < 0 || br < 0) exit 1
        }
    }
    END { exit (err || sq != 0 || br != 0) }'; then
    ok
else
    fail "51-hyprnux-camera-relay.conf: brackets, braces or strings do not balance"
fi
tool=${HYPRNUX_SPA_JSON_DUMP:-spa-json-dump}
if command -v -- "$tool" >/dev/null 2>&1; then
    if "$tool" "$wpconf" >/dev/null 2>&1; then
        parse=ok
        ok
    else
        parse=failed
        fail "$tool refuses 51-hyprnux-camera-relay.conf"
    fi
else
    parse="skipped ($tool not found)"
fi

# hide-raw-camera. A fake /sys laid out as the kernel does it:
# class/video4linux/videoN/name, a "device" link to the parent device, whose
# "driver" link names its driver; a v4l2loopback device has no "device" link
# and has max_openers and buffers (loopdev). bubblewrap, true and the
# application are fakes in hide-bin that record their arguments (%q).
hidebin=$work/hide-bin
nobwrap=$work/hide-bin-no-bwrap
mkdir -p -- "$hidebin" "$nobwrap"
cat >"$hidebin/bwrap" <<'EOF'
#!/usr/bin/env bash
# fake: records its arguments; FAKE_BWRAP_FAIL=1 fails (as bubblewrap does
# with no user namespaces); otherwise runs what follows "--".
printf 'bwrap%s\n' "$(printf ' %q' "$@")" >>"$FAKE_ROOT/calls.log"
[[ ${FAKE_BWRAP_FAIL:-0} == 1 ]] && exit 1
while (( $# )) && [[ $1 != -- ]]; do shift; done
shift
exec "$@"
EOF
cat >"$hidebin/true" <<'EOF'
#!/usr/bin/env bash
printf 'true\n' >>"$FAKE_ROOT/calls.log"
EOF
cat >"$nobwrap/true" <<'EOF'
#!/usr/bin/env bash
printf 'true\n' >>"$FAKE_ROOT/calls.log"
EOF
cat >"$hidebin/fake-app" <<'EOF'
#!/usr/bin/env bash
# fake: the application; records its arguments, exits FAKE_APP_RC.
printf 'fake-app%s\n' "$(printf ' %q' "$@")" >>"$FAKE_ROOT/calls.log"
exit "${FAKE_APP_RC:-0}"
EOF
chmod 755 "$hidebin/bwrap" "$hidebin/true" "$nobwrap/true" "$hidebin/fake-app"
app=$hidebin/fake-app

q_line() {      # q_line WORD ARG...: WORD and its arguments as the fakes log them
    printf '%s%s' "$1" "$(printf ' %q' "${@:2}")"
}
hide_node() {   # hide_node ROOT NODE NAME DRIVER [nodev]: a node of a device bound to DRIVER
    local root=$1 node=$2 name=$3 driver=$4
    local parent=$root/sys/devices/fake-$driver
    mkdir -p "$root/sys/bus/drivers/$driver" "$parent" "$root/sys/class/video4linux/$node"
    [[ -L $parent/driver ]] || ln -s -- "$root/sys/bus/drivers/$driver" "$parent/driver"
    ln -s -- "$parent" "$root/sys/class/video4linux/$node/device"
    printf '%s\n' "$name" >"$root/sys/class/video4linux/$node/name"
    [[ ${5:-} == nodev ]] || : >"$root/dev/$node"
}
hide_tree() {   # hide_tree ROOT: a machine with every kind of node
    loopdev "$1" video0 "Dummy video device (0x0000)"
    hide_node "$1" video1 "Intel IPU6 ISYS Capture 0" intel-ipu6
    hide_node "$1" video2 "Intel IPU6 ISYS Capture 1" intel-ipu6
    hide_node "$1" video3 "Intel IPU6 ISYS Capture 2" intel-ipu6
    loopdev "$1" video4 "$label"
    hide_node "$1" video5 "USB webcam" uvcvideo
    hide_node "$1" video6 "USB webcam" uvcvideo
    loopdev "$1" video7 "OBS Virtual Camera"
    # The default name on a device that is no v4l2loopback device: kept.
    hide_node "$1" video8 "Dummy video device (0x0008)" uvcvideo
    # The name Hyprnux Camera is never hidden, whatever its driver.
    hide_node "$1" video9 "$label" intel-ipu6
    loopdev "$1" video10 "Dummy video device (0x000A)"
    # Listed in /sys, no /dev node: listed, not bound.
    hide_node "$1" video12 "Intel IPU6 ISYS Capture 3" intel-ipu6 nodev
    # A sub-device of the IPU: not a video node, kept.
    hide_node "$1" v4l-subdev0 "Intel IPU6 CSI2 0" intel-ipu6
}
run_hide() {    # run_hide ROOT [VAR=value...] -- ARG...: sets rc
    local root=$1
    local -a vars=()
    shift
    while (( $# )) && [[ $1 != -- ]]; do
        vars+=("$1")
        shift
    done
    shift
    rc=0
    env HYPRNUX_CAMERA_SHOW_ALL=0 FAKE_ROOT="$root" HYPRNUX_CAMERA_SYSFS="$root/sys" \
        HYPRNUX_CAMERA_DEV="$root/dev" HYPRNUX_CAMERA_TOOLS="$hidebin" "${vars[@]}" \
        bash "$hide" "$@" >"$root/stdout" 2>>"$root/stderr" || rc=$?
}
expect_log() {  # expect_log ROOT TEXT WHAT: calls.log is TEXT
    if [[ $(<"$1/calls.log") == "$2" ]]; then ok; else fail "$3: calls \"$(<"$1/calls.log")\", expected \"$2\""; fi
}
hide_binds() {  # hide_binds ROOT N...: binds = the mounts for /dev/videoN of ROOT
    local root=$1 n
    shift
    binds=(--dev-bind / /)
    for n in "$@"; do
        binds+=(--dev-bind /dev/null "$root/dev/video$n")
    done
}

# --list: the nodes to hide, in number order (video10 after video3).
r=$(new_case hide-list)
hide_tree "$r"
run_hide "$r" -- --list
expect_rc 0 "$rc" "hide --list"
want=$(printf '%s\t%s\t%s\n' \
    "$r/dev/video0" "v4l2loopback, default name" "Dummy video device (0x0000)" \
    "$r/dev/video1" "raw node of intel-ipu6" "Intel IPU6 ISYS Capture 0" \
    "$r/dev/video2" "raw node of intel-ipu6" "Intel IPU6 ISYS Capture 1" \
    "$r/dev/video3" "raw node of intel-ipu6" "Intel IPU6 ISYS Capture 2" \
    "$r/dev/video10" "v4l2loopback, default name" "Dummy video device (0x000A)" \
    "$r/dev/video12" "raw node of intel-ipu6" "Intel IPU6 ISYS Capture 3")
expect_stdout "$r" "$want" "hide --list"
expect_log "$r" "" "hide --list runs nothing"

# A run: a dry run, then the application in bubblewrap, /dev/null on each
# hidden node that has a /dev node; the arguments as given.
r=$(new_case hide-run)
hide_tree "$r"
hide_binds "$r" 0 1 2 3 10
run_hide "$r" -- "$app" --url -- "a b" '%u'
expect_rc 0 "$rc" "hide, application run"
expect_log "$r" "$(q_line bwrap "${binds[@]}" -- "$hidebin/true")
true
$(q_line bwrap "${binds[@]}" -- "$app" --url -- "a b" '%u')
$(q_line fake-app --url -- "a b" '%u')" "hide, application run"
for n in 4 5 6 7 8 9 12; do
    expect_none "$r/calls.log" "$r/dev/video$n " "hide, video$n kept"
done
expect_none "$r/calls.log" "v4l-subdev0" "hide, sub-device kept"

# The application's exit code comes back through bubblewrap.
r=$(new_case hide-exit-code)
hide_tree "$r"
run_hide "$r" FAKE_APP_RC=3 -- "$app" x
expect_rc 3 "$rc" "hide, exit code of the application"

# Show everything: no bubblewrap, nothing listed.
r=$(new_case hide-show-all)
hide_tree "$r"
run_hide "$r" HYPRNUX_CAMERA_SHOW_ALL=1 -- "$app" x
expect_rc 0 "$rc" "hide, HYPRNUX_CAMERA_SHOW_ALL=1"
expect_log "$r" "fake-app x" "hide, HYPRNUX_CAMERA_SHOW_ALL=1"
run_hide "$r" HYPRNUX_CAMERA_SHOW_ALL=1 -- --list
expect_rc 0 "$rc" "hide --list, HYPRNUX_CAMERA_SHOW_ALL=1"
expect_stdout "$r" "" "hide --list, HYPRNUX_CAMERA_SHOW_ALL=1"
expect_text "$r/stderr" "nothing is hidden" "hide --list, HYPRNUX_CAMERA_SHOW_ALL=1"

# No bubblewrap: the application runs as is.
r=$(new_case hide-no-bwrap)
hide_tree "$r"
run_hide "$r" HYPRNUX_CAMERA_TOOLS="$nobwrap" -- "$app" x
expect_rc 0 "$rc" "hide, no bubblewrap"
expect_log "$r" "fake-app x" "hide, no bubblewrap"
expect_text "$r/stderr" "bubblewrap is missing" "hide, no bubblewrap"

# bubblewrap fails its dry run: the application runs as is, once.
r=$(new_case hide-bwrap-fails)
hide_tree "$r"
run_hide "$r" FAKE_BWRAP_FAIL=1 -- "$app" x
expect_rc 0 "$rc" "hide, dry run fails"
hide_binds "$r" 0 1 2 3 10
expect_log "$r" "$(q_line bwrap "${binds[@]}" -- "$hidebin/true")
fake-app x" "hide, dry run fails"
expect_text "$r/stderr" "failed a dry run" "hide, dry run fails"

# Nothing to hide: Hyprnux Camera, a USB webcam, a named virtual camera.
r=$(new_case hide-nothing)
loopdev "$r" video0 "$label"
hide_node "$r" video1 "USB webcam" uvcvideo
loopdev "$r" video2 "OBS Virtual Camera"
run_hide "$r" -- --list
expect_rc 0 "$rc" "hide --list, nothing to hide"
expect_stdout "$r" "" "hide --list, nothing to hide"
run_hide "$r" -- "$app" x
expect_rc 0 "$rc" "hide, nothing to hide"
expect_log "$r" "fake-app x" "hide, nothing to hide"

# Usage: no command.
r=$(new_case hide-usage)
run_hide "$r" --
expect_rc 2 "$rc" "hide, no argument"
run_hide "$r" -- --
expect_rc 2 "$rc" "hide, -- and no command"
run_hide "$r" -- --list extra
expect_rc 2 "$rc" "hide --list with an argument"
expect_log "$r" "" "hide, usage runs nothing"

# hide-raw-camera: the repo's shell conventions; no node number in its code;
# bubblewrap and true by their folder only.
expect_line "$hide" 'set -euo pipefail' "hide-raw-camera strict mode"
code=$(grep -v -E '^[[:space:]]*#' "$hide")
# (video4linux, the class, is no node.)
if grep -q -E 'video[0-9]+\b' <<<"$code"; then fail "hide-raw-camera: a node number in its code"; else ok; fi
if grep -E '^[A-Za-z_][A-Za-z0-9_]*\(\)' <<<"$code" | grep -q -v '^hide_'; then
    fail "hide-raw-camera: a function without the hide_ prefix"
else
    ok
fi
if grep -F 'bwrap' <<<"$code" | grep -q -v -F '$TOOLS/bwrap'; then
    fail "hide-raw-camera: bubblewrap called through PATH"
else
    ok
fi

# The menu entries: the launcher, the application's own program, the relay's
# device for guvcview (the udev rule's link).
expect_line "$desk_discord" 'Exec=/usr/lib/hyprnux-camera-relay/hide-raw-camera /usr/bin/discord --url -- %u' "discord.desktop Exec"
expect_line "$desk_discord" 'TryExec=/usr/bin/discord' "discord.desktop TryExec"
expect_line "$desk_guvcview" 'Exec=/usr/lib/hyprnux-camera-relay/hide-raw-camera /usr/bin/guvcview --device=/dev/hyprnux-camera' "guvcview.desktop Exec"
expect_line "$desk_guvcview" 'TryExec=/usr/bin/guvcview' "guvcview.desktop TryExec"
for f in "$desk_discord" "$desk_guvcview"; do
    expect_count "$f" 'Exec=' 2 "${f##*/}: one Exec and one TryExec"
done
tool=${HYPRNUX_DESKTOP_FILE_VALIDATE:-desktop-file-validate}
if command -v -- "$tool" >/dev/null 2>&1; then
    validate=ok
    for f in "$desk_discord" "$desk_guvcview"; do
        if out=$("$tool" "$f" 2>&1) && [[ -z $out ]]; then
            ok
        else
            validate=failed
            fail "$tool ${f##*/}: $out"
        fi
    done
else
    validate="skipped ($tool not found)"
fi
# The drop-in puts one folder per application first, the folders the
# entries say they are installed in.
expect_line "$dropin" 'local SHARE = "/usr/share/hyprnux/camera-relay"' "drop-in folder"
expect_line "$dropin" 'local APPS = { "discord", "guvcview" }' "drop-in applications"
expect_line "$dropin" '        hyprnux.lib.env.prepend_path("XDG_DATA_DIRS", first)' "drop-in puts the folders first"
expect_line "$dropin" 'local ok, err = pcall(function()' "drop-in runs under pcall"
expect_line "$desk_discord" '# Installed as /usr/share/hyprnux/camera-relay/discord/applications/discord.desktop' "discord.desktop folder"
expect_line "$desk_guvcview" '# Installed as /usr/share/hyprnux/camera-relay/guvcview/applications/guvcview.desktop' "guvcview.desktop folder"
expect_line "$dropin" '-- Installed as /usr/share/hyprnux/hyprland.d/60-hyprnux-camera-relay.lua' "drop-in name"
# The drop-in run by Lua 5.5 (the interpreter Hyprland links), with a fake
# hyprnux base and fake application entries: the folders of the installed
# applications only, in order; nothing without the base; and it never raises,
# even when the base's environment library fails or is missing (one "warn"
# step instead). Skipped, and said, without Lua 5.5.
luabin=
for c in lua5.5 lua; do
    if command -v "$c" >/dev/null 2>&1 && [[ $("$c" -v 2>&1) == "Lua 5.5"* ]]; then
        luabin=$c
        break
    fi
done
if [[ -n $luabin ]]; then
    luatest=ok
    cat >"$work/dropin-run.lua" <<'LUA'
-- dropin-run.lua DROPIN APPS MODE: APPS "a,b" have an entry; MODE ok, raise,
-- nolib or nobase. Prints: loaded|raised, what prepend_path got, warn steps.
local path, present, mode = arg[1], arg[2], arg[3]
local have = {}
for a in present:gmatch("[^,]+") do have["/usr/share/applications/" .. a .. ".desktop"] = true end
local fake_io = setmetatable({ open = function(p, m)
    if p:find("^/usr/share/applications/") then
        if have[p] then return { close = function() end } end
        return nil, p .. ": No such file or directory"
    end
    return io.open(p, m)
end }, { __index = io })
local got, steps = "-", {}
local lib = { env = { prepend_path = function(name, list)
    if mode == "raise" then error("prepend_path fails") end
    got = name .. "=" .. table.concat(list, ":")
end } }
if mode == "nolib" then lib = {} end
local base = mode ~= "nobase" and { lib = lib, steps = steps } or nil
local env = setmetatable({ io = fake_io, hyprnux = base }, { __index = _G })
local chunk = assert(loadfile(path, "t", env))
local ok, err = pcall(chunk)
local warn = 0
for _, s in ipairs(steps) do if s.status == "warn" then warn = warn + 1 end end
print((ok and "loaded" or ("raised: " .. tostring(err))) .. " " .. got .. " " .. warn)
LUA
    share=/usr/share/hyprnux/camera-relay
    while IFS='|' read -r apps mode want; do
        out=$("$luabin" "$work/dropin-run.lua" "$dropin" "$apps" "$mode" 2>&1) || true
        if [[ $out == "$want" ]]; then ok; else fail "drop-in run ($apps, $mode): \"$out\", expected \"$want\""; fi
    done <<EOF
discord,guvcview|ok|loaded XDG_DATA_DIRS=$share/discord:$share/guvcview 0
discord|ok|loaded XDG_DATA_DIRS=$share/discord 0
guvcview|ok|loaded XDG_DATA_DIRS=$share/guvcview 0
|ok|loaded - 0
discord,guvcview|raise|loaded - 1
discord,guvcview|nolib|loaded - 1
discord,guvcview|nobase|loaded - 0
EOF
else
    luatest="skipped (no Lua 5.5)"
fi
# The PKGBUILD installs them there: the one in the package's folder, else the
# one in the recipes repository beside it.
pkgfolder=$(readlink -f -- "$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")/..")
pkgbuild=$pkgfolder/PKGBUILD
[[ -r $pkgbuild ]] || pkgbuild=$pkgfolder/../../hyprnux-packages/hyprnux-camera-relay/PKGBUILD
if [[ -r $pkgbuild ]]; then
    for want in \
        '"$pkgdir$lib/hide-raw-camera"' \
        '"$pkgdir/usr/share/hyprnux/camera-relay/discord/applications/discord.desktop"' \
        '"$pkgdir/usr/share/hyprnux/camera-relay/guvcview/applications/guvcview.desktop"' \
        '"$pkgdir/usr/share/hyprnux/hyprland.d/60-hyprnux-camera-relay.lua"' \
        "'bubblewrap'"; do
        expect_text "$pkgbuild" "$want" "PKGBUILD"
    done
    pkg=checked
else
    echo "skipped: hyprnux-camera-relay/PKGBUILD is not in this repository" >&2
    pkg="skipped (no PKGBUILD)"
fi

# Shell syntax of the three programs.
for f in "$loopback" "$relay" "$hide"; do
    if bash -n "$f"; then ok; else fail "bash -n ${f##*/}"; fi
done

# No GStreamer program ran in any case.
if [[ -e $registry ]]; then fail "a GStreamer registry was made: $registry"; else ok; fi

echo "test-sans-camera: $pass passed, $bad failed, spa-json-dump $parse, desktop-file-validate $validate, Lua 5.5 drop-in $luatest, PKGBUILD $pkg; folder $work"
(( bad == 0 ))
