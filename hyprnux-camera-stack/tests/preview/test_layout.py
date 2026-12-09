#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause
"""Tests of hyprnux-camera-stack-preview's colour side, without screen,
camera, GStreamer or GTK: the relay's node chosen by name, else (second
lane) the node libcamera serves, the size list
read from a pw-dump (per sensor), the logical size at scales 1, 1.25, 1.5 and 2, native
or reduced by the screen's room, the drawing rectangle (one image pixel per
screen pixel), no scaling element in the native chain, the live-settings
property, the launcher's word with the window (FIFO) and the exit codes.

Ported from hyprnux-camera-tuning's tests/test-camera-preview-layout.py
(823fea4ec); the camera node is now the relay's (hyprnux-camera.<id>).

Usage: tests/preview/test_layout.py <hyprnux-camera-stack-preview> <work-dir> [--write-dump FILE]
  <work-dir>: an existing folder; the test writes only there (two small
  config files and a FIFO).
  --write-dump FILE: also write the synthetic pw-dumps used by
  tests/preview.sh: FILE (camera at the old stack's 29 sizes, infrared
  node, one reader at 1280x720), FILE.live.json (the live-settings
  variant), FILE.relay.json (the Rust relay's 12 sizes, no reader),
  FILE.libcamera.json (only a libcamera node) and FILE.lanes.json (the
  relay's node at priority 2000 and a libcamera node at 1100) and
  FILE.webcam.json (a USB webcam alone, device.api v4l2).
Exit code 1 on any FAIL line.
"""

import importlib.machinery
import importlib.util
import json
import os
import random
import sys
import threading

# What the Rust relay's node offers, per sensor: the sizes
# the daemon lists (served.rs, offered(): the sensor's full image, then the
# standard sizes of crates/isp/src/isp_pass.rs that fit in its active area),
# largest first; and those the default `min-size = 1280x720` leaves
# (crates/relay/src/params.rs, Offer::with_min_size: width >= 1280 AND
# height >= 720). Every list is written out here by hand: this file reads
# neither the isp crate nor the relay (the relay's own test of
# with_min_size is in params.rs). The program holds none of them: it reads
# the sizes on the node. {sensor: (sizes the daemon lists, sizes by default)}
SENSORS = {
    # Active area 3852x2176: 12 sizes, 6 by default.
    "OV08X40": (
        [(3852, 2176), (3840, 2160), (1920, 1080), (1440, 1080), (1280, 960),
         (1280, 720), (1024, 768), (960, 540), (854, 480), (640, 480), (640, 360),
         (320, 240)],
        [(3852, 2176), (3840, 2160), (1920, 1080), (1440, 1080), (1280, 960),
         (1280, 720)]),
    # Active area 1928x1088 (served.rs): no 3840x2160; 11 sizes, 5 by default.
    "OV02E10": (
        [(1928, 1088), (1920, 1080), (1440, 1080), (1280, 960), (1280, 720),
         (1024, 768), (960, 540), (854, 480), (640, 480), (640, 360), (320, 240)],
        [(1928, 1088), (1920, 1080), (1440, 1080), (1280, 960), (1280, 720)]),
}
# The sensor the dumps and most cases use.
RELAY_SIZES, RELAY_DEFAULT_SIZES = SENSORS["OV08X40"]
# The formats the relay announces, as pw-dump names them (params.rs,
# video_format): NV12, I420, YUY2, BGRA and P010_10LE. Only BGRA is a
# format the preview draws as it is.
RELAY_FORMATS = ("NV12", "I420", "YUY2", "BGRA", "P010_10LE")
# The 29 sizes a colour camera's PipeWire node offered on the old stack
# (libcamera, pw-dump, 2026-11-16 22:30), in its own order, 1280x720 twice
# as it lists it: kept as the many-sizes case, with its RGB formats.
OFFERED = [(1280, 720), (1280, 720), (1280, 800), (1360, 768), (1366, 768), (1440, 900),
           (1280, 1024), (1536, 864), (1280, 1080), (1600, 900), (1400, 1050), (1680, 1050),
           (1600, 1200), (1920, 1080), (2048, 1080), (1920, 1200), (2160, 1080), (2048, 1152),
           (2560, 1080), (2048, 1536), (2560, 1440), (2560, 1600), (3840, 1080), (2960, 1440),
           (3440, 1440), (2560, 2048), (3200, 1800), (3840, 1600), (3200, 2048), (3840, 2160)]
CAM = "hyprnux-camera.test-colour"
IR = "hyprnux-camera.test-ir"
# A node name as libcamera is thought to name it: written by hand, no real
# pw-dump of a libcamera node was read (the program also takes device.api).
LIBCAM = "libcamera_input.pci-0000_00_05.0"
WEBCAM = "v4l2_input.pci-0000_00_14.0-usb-0_5_1.0"


def load(path):
    loader = importlib.machinery.SourceFileLoader("pv", path)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("pv", loader))
    loader.exec_module(m)
    return m


def node(i, name, formats, prio, cls="Video/Source", extra=None):
    props = {"node.name": name, "media.class": cls, "priority.session": prio, "object.serial": i}
    props.update(extra or {})
    return {"id": i, "type": "PipeWire:Interface:Node",
            "info": {"state": "running", "props": props, "params": {"EnumFormat": formats}}}


def raw_pods(fmt, sizes):
    """Plain EnumFormat pods: one raw format, each size fixed."""
    return [{"mediaType": "video", "mediaSubtype": "raw", "format": fmt,
             "size": {"width": w, "height": h}} for w, h in sizes]


def many_pods():
    """The old stack's node: 4 RGB formats x 29 sizes (the many-sizes case)."""
    fmts = []
    for f in ("RGBA", "RGBx", "BGRA", "BGRx"):
        fmts += [{"mediaType": "video", "mediaSubtype": "raw", "format": f,
                  "size": {"width": w, "height": h}} for w, h in OFFERED]
    return fmts


def relay_order(sizes):
    """The order the relay lists a node's sizes in (Offer::sizes): the default
    first (the smallest of at least 1280x720, else the largest), then the
    others largest first."""
    by_area = sorted(sizes, key=lambda s: s[0] * s[1], reverse=True)
    from_720p = [s for s in by_area if s[0] >= 1280 and s[1] >= 720]
    first = from_720p[-1] if from_720p else by_area[0]
    return [first] + [s for s in by_area if s != first]


def relay_pods(sizes):
    """The EnumFormat pods of the relay's node as pw-dump reads them (written
    by hand, like the rest of this fixture, not a recorded dump): per format,
    per size in the relay's order, one pod with the DmaBuf modifier and one
    without (MemFd), each size fixed."""
    pods = []
    for f in RELAY_FORMATS:
        for w, h in relay_order(sizes):
            pod = {"mediaType": "video", "mediaSubtype": "raw", "format": f,
                   "size": {"width": w, "height": h}}
            pods += [dict(pod, modifier=0), pod]
    return pods


def make_dump(reader=True, live=False, pods=None):
    """The synthetic pw-dump; pods are the colour node's EnumFormat (by
    default the Rust relay's 12 sizes)."""
    fmts = relay_pods(RELAY_SIZES) if pods is None else pods
    extra = {"hyprnux.camera.live-options": "true"} if live else None
    objs = [node(67, CAM, fmts, "2000", extra=extra),
            node(59, IR, [{"mediaType": "video", "mediaSubtype": "raw", "format": "GRAY8",
                           "size": {"width": 640, "height": 480}}], 1)]
    if reader:
        objs += [
            {"id": 84, "type": "PipeWire:Interface:Client",
             "info": {"props": {"application.name": "Firefox", "application.process.id": 4242}}},
            {"id": 53, "type": "PipeWire:Interface:Node",
             "info": {"props": {"node.name": "firefox-cam", "media.class": "Stream/Input/Video",
                                "client.id": 84}}},
            {"id": 83, "type": "PipeWire:Interface:Link",
             "info": {"output-node-id": 67, "input-node-id": 53, "state": "active",
                      "format": {"mediaType": "video", "mediaSubtype": "raw", "format": "BGRA",
                                 "size": {"width": 1280, "height": 720}}}}]
    return objs


def device(i, api):
    """A Device object as pw-dump lists it, with only the property read."""
    return {"id": i, "type": "PipeWire:Interface:Device", "info": {"props": {"device.api": api}}}


def libcamera_node(i=70, name=LIBCAM, prio="1100", fmt="YUY2", extra=None):
    """A libcamera Video/Source node (hand-written): two sizes in one raw format."""
    return node(i, name, raw_pods(fmt, [(1920, 1080), (1280, 720)]), prio, extra=extra)


passed = failed = 0


def ok(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"ok   {name}")
    else:
        failed += 1
        print(f"FAIL {name}  {detail}")


def main():
    if len(sys.argv) not in (3, 5) or (len(sys.argv) == 5 and sys.argv[3] != "--write-dump"):
        print(__doc__.split("\n\n")[2], file=sys.stderr)
        return 2
    m = load(sys.argv[1])
    work = sys.argv[2]
    if not os.path.isdir(work):
        print(f"no such folder: {work}", file=sys.stderr)
        return 2
    if len(sys.argv) == 5:
        # The held, free and live dumps of tests/preview.sh keep the old
        # stack's 29 sizes; the relay's 12 sizes go in a fourth file.
        with open(sys.argv[4], "w") as f:
            json.dump(make_dump(pods=many_pods()), f)
        with open(sys.argv[4] + ".live.json", "w") as f:
            json.dump([o for o in make_dump(live=True, pods=many_pods())
                       if o["type"] != "PipeWire:Interface:Link"], f)
        with open(sys.argv[4] + ".relay.json", "w") as f:
            json.dump(make_dump(reader=False), f)
        with open(sys.argv[4] + ".libcamera.json", "w") as f:
            json.dump([device(40, "libcamera"), libcamera_node(extra={"device.id": 40})], f)
        with open(sys.argv[4] + ".lanes.json", "w") as f:
            json.dump(make_dump(reader=False) + [libcamera_node()], f)
        with open(sys.argv[4] + ".webcam.json", "w") as f:
            json.dump([device(50, "v4l2"),
                       node(51, WEBCAM, raw_pods("YUY2", [(1280, 720)]), "1000",
                            extra={"device.api": "v4l2", "device.id": 50})], f)

    print("== the relay's node, chosen by name")
    bad = [node(10, "hyprnux-camera.sink", [], 9000, cls="Video/Sink"),
           node(11, "other-camera.x", [], 9000),
           node(12, "hyprnux-camera.bad name", [], 9000),
           node(13, "hyprnux-camera.", [], 9000),
           node(14, "libcamera_input.pci-0000_00_05.0", [], 9000),
           node(15, "hyprnux-camera.x\n", [], 9000),
           node(16, "hyprnux-camera.x;rm", [], 9000)]
    colour = [{"mediaType": "video", "mediaSubtype": "raw", "format": "BGRA",
               "size": {"width": 1280, "height": 720}}]
    for o in bad:
        o["info"]["params"]["EnumFormat"] = colour
    objs = make_dump()
    ok("colour camera chosen, infrared and decoys left out", m.colour_cameras(bad + objs) == [CAM],
       m.colour_cameras(bad + objs))
    two = [node(20, "hyprnux-camera.b", colour, "100"), node(21, "hyprnux-camera.a", colour, "2000"),
           node(22, "hyprnux-camera.c", colour, "2000")]
    ok("priority.session high first, then object.serial low first",
       m.colour_cameras(two) == ["hyprnux-camera.a", "hyprnux-camera.c", "hyprnux-camera.b"],
       m.colour_cameras(two))
    names = {"hyprnux-camera.ov08x40": True, "hyprnux-camera.cam-0_1:2.x": True,
             "hyprnux-camera.": False, "hyprnux-camera": False, "Hyprnux-camera.x": False,
             "hyprnux-camera.a b": False, "hyprnux-camera.a'b": False, "hyprnux-camera.x\n": False,
             "x-hyprnux-camera.y": False, "hyprnux-camera.a/b": False}
    wrong = {n: want for n, want in names.items() if m.node_name_ok(n) != want}
    ok("node.name rule ^hyprnux-camera\\.[A-Za-z0-9_.:-]+$", not wrong, wrong)
    ok("the rule is the gst-launch script's", m.NODE_NAME.pattern == r"^hyprnux-camera\.[A-Za-z0-9_.:-]+$")

    print("== the second lane: a node libcamera serves, taken only when the stack has none")
    pick = lambda o: m.colour_cameras(o) or m.libcamera_cameras(o)   # launch() and run_locked()
    lcol = raw_pods("YUY2", [(1920, 1080), (1280, 720)])
    by_name = [libcamera_node()]
    ok("libcamera only, known by its node.name: not the stack's, the second lane's",
       m.colour_cameras(by_name) == [] and m.libcamera_cameras(by_name) == [LIBCAM] and pick(by_name) == [LIBCAM],
       m.libcamera_cameras(by_name))
    by_node_api = [node(31, "sensor-node.x", lcol, "1100", extra={"device.api": "libcamera"})]
    ok("libcamera only, known by device.api on the node",
       m.colour_cameras(by_node_api) == [] and m.libcamera_cameras(by_node_api) == ["sensor-node.x"],
       m.libcamera_cameras(by_node_api))
    for did in (40, "40"):
        by_device = [device(40, "libcamera"), device(41, "v4l2"),
                     node(32, "sensor-node.y", lcol, "1100", extra={"device.id": did})]
        ok(f"libcamera only, known by its Device's device.api (device.id {did!r})",
           m.colour_cameras(by_device) == [] and m.libcamera_cameras(by_device) == ["sensor-node.y"],
           m.libcamera_cameras(by_device))
    by_device_late = [node(32, "sensor-node.y", lcol, "1100", extra={"device.id": 40}),
                      device(40, "libcamera")]
    ok("the Device may come after the node in the dump", m.libcamera_cameras(by_device_late) == ["sensor-node.y"])
    stack_1100 = make_dump(reader=False)
    stack_1100[0]["info"]["props"]["priority.session"] = "1100"
    for label, objs2 in (("stack 2000, libcamera 1100", make_dump(reader=False) + [libcamera_node(prio="1100")]),
                         ("stack 1100, libcamera 2000", stack_1100 + [libcamera_node(prio="2000")]),
                         ("stack 1100, libcamera 5000", stack_1100 + [libcamera_node(prio="5000")])):
        ok(f"two nodes ({label}): the stack's node wins, libcamera's is never taken",
           pick(objs2) == [CAM] and m.colour_cameras(objs2) == [CAM] and m.libcamera_cameras(objs2) == [LIBCAM],
           (pick(objs2), m.libcamera_cameras(objs2)))
    usb = [device(50, "v4l2"), node(51, "v4l2_input.pci-0000_00_14.0-usb-0_5_1.0", lcol, "1000",
                                    extra={"device.api": "v4l2", "device.id": 50})]
    ok("a USB webcam (v4l2_input.*, device.api v4l2) alone: no camera", pick(usb) == [], pick(usb))
    usb_by_device = [device(50, "v4l2"), node(51, "usb-cam-node", lcol, "1000", extra={"device.id": 50})]
    ok("a webcam known only by a v4l2 Device: no camera", pick(usb_by_device) == [], pick(usb_by_device))
    ok("a node with no sign at all: no camera", pick([node(52, "plain-camera", lcol, "1000")]) == [])
    ok("the infrared stack node is not the second lane's either",
       m.libcamera_cameras(make_dump(reader=False)) == [])
    unsafe = ["libcamera_input.a b", "libcamera_input.x;rm", "libcamera_input.q'x", "libcamera_input.x\n",
              "libcamera_input.[x]", "libcamera_input.a/b", "libcamera_input.a\\b", 'libcamera_input.a"b',
              "-libcamera_input.x"]
    bad_lib = [node(60 + i, n, lcol, "1100", extra={"device.api": "libcamera"}) for i, n in enumerate(unsafe)]
    ok("libcamera nodes whose name is not safe for the command line are ignored",
       m.libcamera_cameras(bad_lib) == [] and m.libcamera_cameras(bad_lib + by_name) == [LIBCAM],
       m.libcamera_cameras(bad_lib + by_name))
    ok("a libcamera node in GRAY only: ignored",
       m.libcamera_cameras([node(70, LIBCAM, raw_pods("GRAY8", [(640, 480)]), "1100")]) == [])
    ok("a libcamera node with no raw format at all: ignored", m.libcamera_cameras([node(70, LIBCAM, [], "1100")]) == [])
    ok("a libcamera Video/Sink or another media class: ignored",
       m.libcamera_cameras([node(70, LIBCAM, lcol, "1100", cls="Video/Sink"),
                            node(71, "libcamera_input.y", lcol, "1100", cls="Stream/Output/Video")]) == [])
    two_lib = [libcamera_node(80, "libcamera_input.b", "100"), libcamera_node(81, "libcamera_input.a", "1100"),
               libcamera_node(82, "libcamera_input.c", "1100")]
    ok("same order as the stack's lane: priority.session high first, then object.serial low first",
       m.libcamera_cameras(two_lib) == ["libcamera_input.a", "libcamera_input.c", "libcamera_input.b"],
       m.libcamera_cameras(two_lib))
    names2 = {LIBCAM: True, "libcamera_input.x": True, "a:b-c_d.e": True, "0abc": True, "hyprnux-camera.x": True,
              "-x": False, "": False, "a b": False, "a\n": False, "a;b": False, "a]": False, "a'": False,
              "a/b": False, "a\\b": False, "é": False}
    wrong2 = {n: w for n, w in names2.items() if m.libcamera_name_ok(n) != w}
    ok("--target second rule: letters, digits, _ . : -, no leading dash", not wrong2, wrong2)
    ok("--target second rule is the second lane's only: the stack's own rule is unchanged",
       m.NODE_NAME.pattern == r"^hyprnux-camera\.[A-Za-z0-9_.:-]+$" and not m.node_name_ok(LIBCAM))
    lsizes, lfmts = m.camera_modes(by_name, LIBCAM)
    ok("a libcamera node's sizes and formats are read as any node's (camera_modes)",
       lsizes == [(1920, 1080), (1280, 720)] and lfmts == {"YUY2"}, (lsizes, lfmts))
    ok("its YUY2 is converted, never scaled (pipeline_desc as it is)",
       "videoconvert !" in m.pipeline_desc("camera", LIBCAM, (1920, 1080), (1920, 1080), lfmts)
       and f"target-object={LIBCAM} " in m.pipeline_desc("camera", LIBCAM, (1920, 1080), (1920, 1080), lfmts))
    ok("no live-settings property on it, no holder (read as any node)",
       not m.live_options(by_name, LIBCAM) and m.holders(by_name, LIBCAM) == [])

    class Opt:
        def __init__(self, watch, target):
            self.watch, self.target = watch, target
    cfg = "/x/config.toml"
    ok("the settings file is watched for the stack's node, and with the test pattern (no target)",
       m.watches_settings(Opt(cfg, CAM)) and m.watches_settings(Opt(cfg, "")))
    ok("it is not watched for a libcamera node (the stack's settings do not act on it), nor with no file",
       not m.watches_settings(Opt(cfg, LIBCAM)) and not m.watches_settings(Opt("", CAM)))

    print("== chosen_camera: the stack always wins, the second lane only counts when the stack has no node")
    both = make_dump(reader=False) + [libcamera_node()]
    only_lib = [device(40, "libcamera"), libcamera_node(extra={"device.id": 40})]
    webcam = usb + [node(53, "v4l2_input.other", lcol, "900", extra={"device.api": "v4l2"})]
    chosen = (
        ("no target, the stack's node and libcamera's: the stack's", both, "", CAM),
        ("no target, the stack's node alone: the stack's", make_dump(reader=False), "", CAM),
        ("no target, libcamera only: libcamera's", only_lib, "", LIBCAM),
        ("no target, libcamera only (by node.name): libcamera's", by_name, "", LIBCAM),
        ("no target, a webcam only: none", webcam, "", None),
        ("no target, nothing at all: none", [], "", None),
        ("the stack's own name as target: as before, itself", both, CAM, CAM),
        ("the stack's own name as target, absent from the dump: as before, itself", only_lib, CAM, CAM),
        ("a libcamera target and the stack's node: the stack's wins", both, LIBCAM, CAM),
        ("a libcamera target, libcamera only: that node", only_lib, LIBCAM, LIBCAM),
        ("a webcam target and the stack's node: the stack's wins", both + webcam, "v4l2_input.other", CAM),
        ("a webcam target, a webcam only: none (code 5)", webcam, "v4l2_input.other", None),
        ("a webcam target, a webcam and libcamera, no stack node: none", webcam + only_lib, "v4l2_input.other", None),
        ("a libcamera target absent from the dump, no stack node: none", webcam, LIBCAM, None),
        ("a libcamera target absent from a dump that has another libcamera node: none", only_lib,
         "libcamera_input.nope", None),
    )
    for label, objs3, target, want3 in chosen:
        got3 = m.chosen_camera(objs3, target)
        ok(f"chosen_camera: {label}", got3 == want3, got3)

    print("== size list read from the node: the Rust relay's 12 sizes")
    by_area = lambda sizes: sorted(set(sizes), key=lambda s: (s[0] * s[1], s[0]), reverse=True)
    pod_sizes = lambda dump: [(p["size"]["width"], p["size"]["height"])
                              for p in dump[0]["info"]["params"]["EnumFormat"]]
    ok("fixture check: pods in the relay's order (default first); the program sorts them itself",
       pod_sizes(objs)[:2] == [(1280, 720)] * 2 and pod_sizes(objs)[2:4] == [(3852, 2176)] * 2
       and m.camera_modes(objs, CAM)[0] == RELAY_SIZES, pod_sizes(objs)[:4])
    random.Random(7).shuffle(objs[0]["info"]["params"]["EnumFormat"])
    sizes, relay_fmts = m.camera_modes(objs, CAM)
    want = by_area(RELAY_SIZES)
    ok("fixture check: 120 pods (5 formats x 12 sizes x 2 kinds)", len(pod_sizes(objs)) == 2 * 5 * 12)
    ok("12 sizes read, each once", len(sizes) == 12 and len(set(sizes)) == 12, sizes)
    ok("largest first: 3852x2176, 3840x2160, 1920x1080 ... 320x240",
       sizes == RELAY_SIZES == want and sizes[0] == (3852, 2176) and sizes[-1] == (320, 240), sizes)
    ok("areas never grow down the list (relay)", all(a[0] * a[1] >= b[0] * b[1] for a, b in zip(sizes, sizes[1:])))
    ok("the relay's formats, all colour", relay_fmts == set(RELAY_FORMATS), relay_fmts)
    six = make_dump(pods=relay_pods(RELAY_DEFAULT_SIZES))
    random.Random(7).shuffle(six[0]["info"]["params"]["EnumFormat"])
    sizes6, _ = m.camera_modes(six, CAM)
    ok("default min-size 1280x720: 6 sizes, largest first, 3852x2176 still first",
       sizes6 == RELAY_DEFAULT_SIZES and len(sizes6) == 6 and sizes6[0] == (3852, 2176)
       and sizes6[-1] == (1280, 720), sizes6)
    ok("fixture check: the 6 are the 12 with width >= 1280 and height >= 720",
       [s for s in RELAY_SIZES if s[0] >= 1280 and s[1] >= 720] == RELAY_DEFAULT_SIZES)
    ok("fixture check: the 6 hidden are 1024x768 960x540 854x480 640x480 640x360 320x240",
       [s for s in RELAY_SIZES if s not in sizes6]
       == [(1024, 768), (960, 540), (854, 480), (640, 480), (640, 360), (320, 240)])

    print("== size list read from the node: the OV02E10's 11 sizes, 5 by default (active area 1928x1088)")
    ov_all, ov_default = SENSORS["OV02E10"]
    ok("fixture check: 11 sizes, the full image 1928x1088 first, no size larger than it",
       len(ov_all) == 11 and ov_all[0] == (1928, 1088) and all(w <= 1928 and h <= 1088 for w, h in ov_all)
       and ov_all == by_area(ov_all))
    ok("fixture check: the 5 are the 11 with width >= 1280 and height >= 720",
       [s for s in ov_all if s[0] >= 1280 and s[1] >= 720] == ov_default and len(ov_default) == 5)
    ov = make_dump(pods=relay_pods(ov_default))
    random.Random(11).shuffle(ov[0]["info"]["params"]["EnumFormat"])
    ok("fixture check: 50 pods (5 formats x 5 sizes x 2 kinds)", len(pod_sizes(ov)) == 2 * 5 * 5)
    ov_sizes, ov_fmts = m.camera_modes(ov, CAM)
    ok("OV02E10, default min-size: 5 sizes read, each once", len(ov_sizes) == 5 and len(set(ov_sizes)) == 5, ov_sizes)
    ok("largest first: 1928x1088, 1920x1080, 1440x1080, 1280x960, 1280x720",
       ov_sizes == ov_default == by_area(ov_default) and ov_sizes[0] == (1928, 1088)
       and ov_sizes[-1] == (1280, 720), ov_sizes)
    ok("areas never grow down the list (OV02E10)",
       all(a[0] * a[1] >= b[0] * b[1] for a, b in zip(ov_sizes, ov_sizes[1:])))
    ok("OV02E10: the relay's formats, all colour", ov_fmts == set(RELAY_FORMATS), ov_fmts)
    ok("OV02E10: opens at 1920x1080 (in the list, native on a roomy screen)",
       m.start_size(ov_sizes, 1, (8000, 8000), m.BAR_H) == (1920, 1080) == m.PREFERRED
       and m.start_size(ov_sizes, 2, (1920, 1160), m.BAR_H) == (1920, 1080))
    ok("OV02E10: opens at the held size when another application holds one",
       m.start_size(ov_sizes, 1, (8000, 8000), m.BAR_H, (1280, 720)) == (1280, 720))
    ov11 = make_dump(pods=relay_pods(ov_all))
    random.Random(5).shuffle(ov11[0]["info"]["params"]["EnumFormat"])
    ov11_sizes, _ = m.camera_modes(ov11, CAM)
    ok("OV02E10, min-size off: 11 sizes, largest first, 1928x1088 first, 320x240 last",
       ov11_sizes == ov_all and len(ov11_sizes) == 11 and ov11_sizes[0] == (1928, 1088)
       and ov11_sizes[-1] == (320, 240), ov11_sizes)
    ok("OV02E10: opens at 1920x1080 from the 11 sizes too", m.start_size(ov11_sizes, 1, (8000, 8000), m.BAR_H) == (1920, 1080))
    ok("one pipeline, any sensor: the node's own size, no list in the program",
       "target-object=" + CAM in m.pipeline_desc("camera", CAM, (1928, 1088), (1928, 1088), ov_fmts))

    print("== size list read from the node: the old stack's 29 sizes")
    many = make_dump(pods=many_pods())
    random.Random(7).shuffle(many[0]["info"]["params"]["EnumFormat"])
    msizes, fmts = m.camera_modes(many, CAM)
    want29 = by_area(OFFERED)
    ok("29 sizes, each once", len(msizes) == 29 and len(set(msizes)) == 29, msizes)
    ok("largest first: 3840x2160 ... 1280x720", msizes == want29 and msizes[0] == (3840, 2160)
       and msizes[-1] == (1280, 720), msizes)
    ok("areas never grow down the list", all(a[0] * a[1] >= b[0] * b[1] for a, b in zip(msizes, msizes[1:])))
    ok("colour formats", fmts == {"RGBA", "RGBx", "BGRA", "BGRx"}, fmts)
    ok("the infrared node offers no colour size", m.camera_modes(objs, IR) == ([], set()))
    enum = [{"mediaType": "video", "mediaSubtype": "raw",
             "format": {"default": "BGRx", "alt1": "GRAY8"},
             "size": [{"width": 640, "height": 480}, {"width": 1920, "height": 1080}]}]
    ok("enum choices read too", m.camera_modes([node(1, CAM, enum, 0)], CAM)
       == ([(1920, 1080), (640, 480)], {"BGRx"}))
    relay = [{"mediaType": "video", "mediaSubtype": "raw", "format": f, "modifier": 0,
              "size": {"width": w, "height": h}}
             for f in ("NV12", "YUY2", "BGRA", "P010_10LE") for w, h in ((1280, 720), (1920, 1080))]
    s2, f2 = m.camera_modes([node(2, CAM, relay, 0)], CAM)
    ok("the relay's formats: BGRA taken as it is, no conversion",
       s2 == [(1920, 1080), (1280, 720)] and "BGRA" in f2
       and "videoconvert" not in m.pipeline_desc("camera", CAM, (1920, 1080), (1920, 1080), f2), (s2, f2))
    src = open(sys.argv[1]).read()
    ok("no list in the program", "OFFERED" not in src and "3840, 2160" not in src)
    ok("no sensor and no size of a sensor in the program",
       not any(t in src for t in ("OV08X40", "OV02E10", "3852", "1928", "1088")))

    print("== logical size at scales 1, 1.25, 1.5, 2 (room enough)")
    big = (8000, 8000)
    for scale, pic in ((1, (1920, 1080)), (1.25, (1536, 864)), (1.5, (1280, 720)), (2, (960, 540))):
        lay = m.screen_layout((1920, 1080), scale, big, m.BAR_H)
        ok(f"1920x1080 at {scale}: native, {pic[0]}x{pic[1]} logical",
           lay["mode"] == "native" and lay["shown"] == (1920, 1080) and lay["pic"] == pic
           and lay["ratio"] == 1, lay)
    for scale in (1, 1.25, 1.5, 2):
        for count, sizes_at in ((12, want), (11, ov_all), (29, want29)):
            for w, h in sizes_at:
                lay = m.screen_layout((w, h), scale, big, m.BAR_H)
                if not (lay["mode"] == "native" and lay["shown"] == (w, h)
                        and lay["pic"][0] * scale >= w and (lay["pic"][0] - 1) * scale < w
                        and lay["pic"][1] * scale >= h and (lay["pic"][1] - 1) * scale < h):
                    ok(f"{w}x{h} at {scale}", False, lay)
                    break
            else:
                ok(f"all {count} sizes at {scale}: native, widget covers exactly the picture", True)

    print("== native or reduced by the screen's room")
    mon = {"width": 3840, "height": 2400, "scale": 2, "reserved": [0, 40, 0, 0], "transform": 0}
    scale, space = m.screen_space(mon)
    ok("3840x2400 at 2, top bar 40: room 1920x1160 logical", (scale, space) == (2.0, (1920, 1160)),
       (scale, space))
    for s in (2, 1.6, 1.5, 1.25, 1):
        mon_s = dict(mon, scale=s)
        sc, sp = m.screen_space(mon_s)
        lay = m.screen_layout((3840, 2160), sc, sp, m.BAR_H)
        ok(f"3840x2160 on 3840x2400 at {s}: native", lay["mode"] == "native"
           and lay["win"][0] <= sp[0] and lay["win"][1] <= sp[1], (sp, lay))
    small = {"width": 1920, "height": 1080, "scale": 1, "reserved": [0, 30, 0, 0]}
    sc, sp = m.screen_space(small)
    lay = m.screen_layout((1920, 1080), sc, sp, m.BAR_H)
    ok("1920x1080 on 1920x1080 at 1: reduced, one pass, smaller, same shape",
       lay["mode"] == "reduced" and lay["shown"][0] < 1920 and lay["shown"][1] <= sp[1] - m.BAR_H
       and abs(lay["shown"][0] / lay["shown"][1] - 16 / 9) < 0.01 and lay["ratio"] < 1, lay)
    ok("reduced ratio said: 93 %", round(lay["ratio"] * 100) == 93, lay["ratio"])
    ok("reduced window inside the screen", lay["win"][0] <= sp[0] and lay["win"][1] <= sp[1], lay)
    lay = m.screen_layout((1920, 1080), sc, sp, m.BAR_H, native=True)
    ok("native pixels asked: unreduced, scroll, window inside the screen",
       lay["mode"] == "scroll" and lay["shown"] == (1920, 1080) and lay["win"][1] <= sp[1], lay)
    lay = m.screen_layout((3840, 2160), 1.5, (1600, 900), m.BAR_H)
    ok("never enlarged: reduced size under the source", lay["shown"][0] <= 3840 and lay["shown"][1] <= 2160
       and lay["shown"][0] * lay["shown"][1] < 3840 * 2160, lay)
    ok("window centred in the free area", m.centre(mon, space, (960, 588)) == (480, 40 + 286))

    print("== the full image 3852x2176 on 3840x2400, by invariants")
    # No number is copied from screen_layout: the room is worked out here from
    # the logical area and the bar; what is checked is what must hold.
    full = (3852, 2176)
    eps = 1e-6
    for s in (1, 1.25, 1.6, 2):
        sc, sp = m.screen_space(dict(mon, scale=s))
        room = (sp[0] * sc, (sp[1] - m.BAR_H) * sc)
        lay = m.screen_layout(full, sc, sp, m.BAR_H)
        sw, sh = lay["shown"]
        fits = full[0] <= room[0] + eps and full[1] <= room[1] + eps
        ok(f"3852x2176 at {s}: 12 pixels wider than the 3840 of the screen, so it does not fit",
           not fits and room[0] < full[0], (room, lay))
        ok(f"3852x2176 at {s}: reduced (not native, not scroll)", lay["mode"] == "reduced", lay)
        ok(f"3852x2176 at {s}: never enlarged, ratio over 0.99 and at most 1",
           0.99 < lay["ratio"] <= 1 and sw <= full[0] and sh <= full[1], lay)
        ok(f"3852x2176 at {s}: even sizes, shown inside the room, same shape",
           sw % 2 == 0 and sh % 2 == 0 and sw <= room[0] + eps and sh <= room[1] + eps
           and abs(sw / sh - full[0] / full[1]) < 0.01, (room, lay))
        ok(f"3852x2176 at {s}: window inside the free area", lay["win"][0] <= sp[0] and lay["win"][1] <= sp[1], lay)
        # The shown width is the screen's 3840: 3840 / 3852 = 99.688 %, said
        # rounded down to one decimal, never « 100 ».
        pen, pfr = m.pct_text(full, lay, "en"), m.pct_text(full, lay, "fr")
        ok(f"3852x2176 at {s}: « Scaled to 99.6 % » in English, « Réduite à 99,6 % » in French",
           sw == 3840 and (pen, pfr) == ("99.6", "99,6")
           and m.tr("en", "reduced", pct=pen).startswith("Scaled to 99.6 %")
           and m.tr("fr", "reduced", pct=pfr).startswith("Réduite à 99,6 %"), (sw, pen, pfr))
        lay = m.screen_layout(full, sc, sp, m.BAR_H, native=True)
        ok(f"3852x2176 at {s}, Native pixels: scroll at 3852x2176, unreduced, window inside the area",
           lay["mode"] == "scroll" and lay["shown"] == full and lay["ratio"] == 1
           and lay["win"][0] <= sp[0] and lay["win"][1] <= sp[1]
           and m.tr("en", "native") == "Native pixels" and m.tr("en", "scroll") == "Native pixels: scroll", lay)
        lay = m.screen_layout((1920, 1080), sc, sp, m.BAR_H)
        ok(f"1920x1080 at {s}: native, unreduced, window inside the area",
           lay["mode"] == "native" and lay["shown"] == (1920, 1080) and lay["ratio"] == 1
           and lay["win"][0] <= sp[0] and lay["win"][1] <= sp[1], lay)
        ok(f"opens at 1920x1080 whenever the list has it, whatever the scale ({s} here), "
           "from the relay's 12 sizes and from its 6",
           m.start_size(sizes, sc, sp, m.BAR_H) == (1920, 1080)
           and m.start_size(sizes6, sc, sp, m.BAR_H) == (1920, 1080)
           and m.start_size(sizes, sc, sp, m.BAR_H) == m.PREFERRED)

    print("== the reduction percentage text: exact -> integer, else rounded down to one decimal")
    # (img width, shown width, English, French); integer sizes only, the height is not read.
    for iw, shw, en, fr in ((100, 50, "50", "50"), (1000, 996, "99.6", "99,6"),
                            (100000, 99999, "99.9", "99,9"), (10000, 1234, "12.3", "12,3"),
                            (100, 29, "29", "29"), (3852, 3840, "99.6", "99,6"),
                            (1920, 1792, "93.3", "93,3"), (200, 25, "12.5", "12,5")):
        lay = {"shown": (shw, 2)}
        got = (m.pct_text((iw, 2), lay, "en"), m.pct_text((iw, 2), lay, "fr"))
        ok(f"{shw}/{iw} said {en} (French {fr})", got == (en, fr), got)

    print("== drawing: one image pixel per screen pixel")
    bad = []
    for scale in (1, 1.25, 1.5, 2):
        for tex in ((1920, 1080), (1366, 768), (3840, 2160), (1280, 720)):
            for alloc in ((1920, 1200), (911, 513), (4000, 3000)):
                for origin in ((0, 48), (0.4, 37.6), (13.2, 0.8)):
                    x, y, w, h = m.draw_rect(tex, scale, alloc, origin)
                    px, py = (origin[0] + x) * scale, (origin[1] + y) * scale
                    if (abs(w * scale - tex[0]) > 1e-6 or abs(h * scale - tex[1]) > 1e-6
                            or abs(px - round(px)) > 1e-6 or abs(py - round(py)) > 1e-6):
                        bad.append((scale, tex, alloc, origin, (x, y, w, h)))
    ok("texture size x scale = image size, corner on a whole physical pixel (48 cases x 4 scales)",
       not bad, bad[:3])
    x, y, w, h = m.draw_rect((1280, 720), 2, (1000, 600), (0, 0))
    ok("centred in a larger window, never enlarged", (x, y, w, h) == (180, 120, 640, 360), (x, y, w, h))
    ok("drawn with the nearest filter at identity", m.DRAW_FILTER == "NEAREST")

    print("== chain: no scaling element in native mode")
    d = m.pipeline_desc("camera", CAM, (1920, 1080), (1920, 1080), fmts)
    ok("native: no videoscale, videoconvertscale nor videoconvert",
       not any(e in d for e in ("videoscale", "videoconvertscale", "videoconvert")), d)
    ok("native: the camera's own size and format", "width=1920,height=1080" in d
       and "format={BGRx,RGBx,BGRA,RGBA}" in d, d)
    ok("native: the relay's node as target", f"target-object={CAM} " in d
       and "client-name=hyprnux-camera-stack-preview" in d, d)
    d = m.pipeline_desc("camera", CAM, (1920, 1080), (1780, 1000), fmts)
    ok("reduced: one Lanczos pass to the shown size", d.count("videoscale") == 1
       and "method=lanczos" in d and "width=1780,height=1000" in d, d)
    try:
        m.pipeline_desc("camera", CAM, (1280, 720), (1920, 1080), fmts)
        ok("enlarging refused", False)
    except ValueError:
        ok("enlarging refused", True)
    d = m.pipeline_desc("camera", CAM, (1280, 720), (1280, 720), {"YUY2"})
    ok("a format the texture cannot read: converted, never scaled",
       "videoconvert !" in d and "videoscale" not in d, d)

    print("== start size, holders, live settings, texts")
    ok("start at 1080p", m.start_size(want, 2, space, m.BAR_H) == (1920, 1080))
    ok("start at the held size", m.start_size(want, 2, space, m.BAR_H, (1280, 720)) == (1280, 720))
    ok("start at 1080p with the relay's 6 sizes too", m.start_size(sizes6, 2, space, m.BAR_H) == (1920, 1080))
    no1080 = [s for s in want29 if s != (1920, 1080)]
    ok("without 1080p: the largest that fits", m.start_size(no1080, 1, (1920, 1050), m.BAR_H) == (1600, 900))
    ok("holder read: Firefox at 1280x720", m.holders(objs, CAM) == [("Firefox", 1280, 720)])
    ok("our own process is no holder", m.holders(objs, CAM, 4242) == [])
    ok("no reader, no holder", m.holders(make_dump(False), CAM) == [])
    ok("live settings: said by the relay's node", m.live_options(make_dump(live=True), CAM)
       and not m.live_options(make_dump(), CAM) and not m.live_options(make_dump(live=True), "hyprnux-camera.z"))
    off = make_dump()
    off[0]["info"]["props"]["hyprnux.camera.live-options"] = "false"
    ok("live settings: \"false\" is the fallback (restart)", not m.live_options(off, CAM))
    ok("language from the environment", m.lang({"LANG": "fr_FR.UTF-8"}, []) == "fr"
       and m.lang({"LC_ALL": "C", "LANG": "fr_FR.UTF-8"}, []) == "en" and m.lang({}, []) == "en"
       and m.lang({"LANG": "fr_FR.UTF-8", "LC_MESSAGES": "en_US.UTF-8"}, []) == "en")
    conf = os.path.join(work, "lang")
    for name, body in (("fr", {"i18n": {"language": "fr"}}), ("auto", {"i18n": {"language": "auto"}})):
        with open(f"{conf}-{name}.json", "w") as f:
            json.dump(body, f)
    ok("language chosen in Settings first (fr over LC_MESSAGES en)",
       m.lang({"LC_MESSAGES": "en_US.UTF-8"}, [f"{conf}-fr.json"]) == "fr"
       and m.lang({"LC_MESSAGES": "en_US.UTF-8"}, [f"{conf}-auto.json"]) == "en")
    ok("same texts in French and English", set(m.TEXTS["fr"]) == set(m.TEXTS["en"]))
    words = lambda v: [x for x in v.split() if any(c.isalpha() for c in x) and "{" not in x]
    ok("texts of a few words (6 at most)", all(len(words(v)) <= 6 for t in m.TEXTS.values() for v in t.values()))
    ok("busy said with the size", m.tr("fr", "busy", app="Firefox", w=1280, h=720)
       == "Prise par Firefox en 1280 × 720")
    ok("rate with a French comma", m.fps_text(29.94, "fr") == "29,9" and m.fps_text(29.94, "en") == "29.9")
    ok("the watched file is the page's config.toml",
       m.default_watch().endswith("/hyprnux/camera/config.toml"), m.default_watch())

    print("== exit codes, as the Camera page reads them")
    page = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "..", "..", "settings.d", "page.json")
    try:
        with open(page) as f:
            results = json.load(f)["actions"]["preview.open"]["results"]
        codes = {int(k) for k in results}
    except (OSError, ValueError, KeyError):
        codes = None
    # Every exit code the launcher can return: all its RC_* constants, and 2,
    # the usage error argparse exits with (RC_USAGE is the same number).
    rc_consts = {k: v for k, v in vars(m).items() if k.startswith("RC_") and isinstance(v, int)}
    returned = set(rc_consts.values()) | {2}
    ok("the RC_* constants: 0 1 2 3 5 6 7, each number once",
       sorted(rc_consts.values()) == [0, 1, 2, 3, 5, 6, 7] and len(rc_consts) == 7
       and (m.RC_OK, m.RC_FAILED, m.RC_USAGE, m.RC_NO_SESSION, m.RC_NO_CAMERA, m.RC_OPEN, m.RC_HYPR_REFUSED)
       == (0, 1, 2, 3, 5, 6, 7), rc_consts)
    ok("the codes the launcher can return are exactly the page's results",
       codes is not None and returned == codes, (sorted(returned), codes and sorted(codes)))
    ok("the codes 2 (usage) and 7 (Hyprland refused) are in the page",
       codes is not None and {2, 7} <= codes, codes)
    ok("the page lists no code the launcher cannot return", codes is not None and codes <= returned, codes)
    ok("a session needs Wayland and Hyprland",
       not m.session_ok({"WAYLAND_DISPLAY": "wayland-1", "PATH": "/nonexistent"})
       and not m.session_ok({"HYPRLAND_INSTANCE_SIGNATURE": "x", "PATH": "/usr/bin"})
       and not m.session_ok({}))

    print("== the window's word to the launcher (FIFO)")
    fifo = os.path.join(work, "ready.fifo")
    cases = (("0\n", 0), ("6\n", 6), ("5\n", 5), ("1\n", 1), ("", 1), ("7\n", 1), ("x\n", 1))
    for text, want_rc in cases:
        fd = m.open_ready(fifo)

        def writer(text=text):
            w = os.open(fifo, os.O_WRONLY)
            os.write(w, text.encode())
            os.close(w)
        t = threading.Thread(target=writer)
        t.start()
        got = m.wait_ready(fd, m.time.monotonic() + 5)
        t.join()
        os.close(fd)
        ok(f"word {text.strip() or '(none, closed)'}: launcher answers {want_rc}", got == want_rc, got)
    fd = m.open_ready(fifo)
    t0 = m.time.monotonic()
    got = m.wait_ready(fd, t0 + 0.3)
    dt = m.time.monotonic() - t0
    os.close(fd)
    ok("no window at all: nothing until the deadline, then None", got is None and 0.29 <= dt < 2, (got, dt))
    ok("the FIFO is the user's only (0600)", os.stat(fifo).st_mode & 0o777 == 0o600)

    class O:
        ready = fifo
    fd = m.open_ready(fifo)
    m.tell_ready(O, 6)
    m.tell_ready(O, 0)
    got = m.wait_ready(fd, m.time.monotonic() + 1)
    os.close(fd)
    ok("tell_ready says once: the first word counts", got == 6 and O.ready == "", got)
    O.ready = os.path.join(work, "no-such.fifo")
    m.tell_ready(O, 0)
    ok("tell_ready without a launcher: nothing made", not os.path.exists(os.path.join(work, "no-such.fifo")))
    plain = os.path.join(work, "plain.txt")
    with open(plain, "w") as f:
        f.write("keep me\n")
    O.ready = plain
    m.tell_ready(O, 0)
    with open(plain) as f:
        ok("tell_ready never writes into a plain file", f.read() == "keep me\n")

    print(f"pass={passed} fail={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
