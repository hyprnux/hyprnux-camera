#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause
"""Tests of hyprnux-camera-stack-preview's infrared view, without screen,
camera, infrared sensor, GTK or GStreamer: the nodes found by name in a
media-ctl text and a fake sysfs, the « after the restart » choice, the
keepalive presses and the IR_VIEW_SECONDS stop on a fake loop, clock and
device that copies the driver's rule (press + 10 s, ETIME after), the
stall rule, the Y10 to 8-bit conversion and the stretch table, the
lit-frame choice; and, new with the camera stack, the way it gives the
sensor to face unlock (an inotify IN_OPEN watch on fake node files), the
illuminator put back on every way out (a fake V4L2 ioctl layer), the
headless trial (--infrared --no-window --frames N) and its poll loop.

Ported from hyprnux-camera-tuning's tests/test-camera-preview-ir.py
(823fea4ec).

Usage: tests/preview/test_ir.py <hyprnux-camera-stack-preview> <work-dir>
  <work-dir>: an existing, empty folder; the fake sysfs, the fake device
  nodes and a lock file are made there. Exit code 1 on any FAIL line.
"""

import contextlib
import errno
import fcntl as real_fcntl
import importlib.machinery
import importlib.util
import io
import os
import random
import signal
import struct
import sys
import tempfile
import time


def load(path):
    loader = importlib.machinery.SourceFileLoader("pv", path)
    m = importlib.util.module_from_spec(importlib.util.spec_from_loader("pv", loader))
    loader.exec_module(m)
    return m


PASS = FAIL = 0
TMP = None   # this run's own folder under the work-dir, removed at the end


def check(cond, what):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"PASS {what}")
    else:
        FAIL += 1
        print(f"FAIL {what}")


# The IR part of `media-ctl -p` (2026-11-16, this machine), serials left out;
# {cap} and {sub} let a test renumber the nodes.
MEDIA = """Media controller API version 7.3.4

Media device information
------------------------
driver          intel-ipu6
model           ipu6
hw revision     0x0

Device topology
- entity 1: Intel IPU6 CSI2 0 (9 pads, 9 links, 8 routes)
            type V4L2 subdev subtype Unknown flags 0
            device node name /dev/v4l-subdev0
\tpad0: SINK
\tpad1: SOURCE
\t\t-> "Intel IPU6 ISYS Capture 0":0 []

- entity 33: Intel IPU6 ISYS Capture 8 (1 pad, 1 link)
             type Node subtype V4L flags 0
             device node name /dev/video{cap}
\tpad0: SINK,MUST_CONNECT
\t\t<- "Intel IPU6 CSI2 1":1 [{flags}]

- entity 37: Intel IPU6 ISYS Capture 9 (1 pad, 1 link)
             type Node subtype V4L flags 0
             device node name /dev/video{cap2}
\tpad0: SINK,MUST_CONNECT
\t\t<- "Intel IPU6 CSI2 1":2 []

- entity 300: Intel IPU6 CSI2 1 (9 pads, 9 links, 8 routes)
              type V4L2 subdev subtype Unknown flags 0
              device node name /dev/v4l-subdev1
\tpad0: SINK
\t\t[stream:0 fmt:Y10_1X10/648x368 field:none]
\t\t<- "hm1092 17-0024":0 [ENABLED,IMMUTABLE]
\tpad1: SOURCE
\t\t[stream:0 fmt:Y10_1X10/648x368 field:none
\t\t crop.bounds:(0,0)/648x368
\t\t crop:(0,0)/648x368]
\t\t-> "Intel IPU6 ISYS Capture 8":0 [{flags}]
\tpad2: SOURCE
\t\t-> "Intel IPU6 ISYS Capture 9":0 []

- entity 374: hm1092 17-0024 (1 pad, 1 link, 0 routes)
              type V4L2 subdev subtype Sensor flags 0
              device node name /dev/v4l-subdev{sub}
\tpad0: SOURCE
\t\t[stream:0 fmt:Y10_1X10/648x368 field:none colorspace:raw xfer:none]
\t\t-> "Intel IPU6 CSI2 1":0 [ENABLED,IMMUTABLE]
"""


def media(cap=9, cap2=10, sub=8, flags="ENABLED"):
    return MEDIA.format(cap=cap, cap2=cap2, sub=sub, flags=flags)


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def make_sysfs(root, sensor=True, runtime="suspended"):
    root = tempfile.mkdtemp(prefix=os.path.basename(root) + "-", dir=TMP)
    v = os.path.join(root, "class", "video4linux")
    for n, name in (("video9", "Intel IPU6 ISYS Capture 8"), ("v4l-subdev1", "Intel IPU6 CSI2 1"))\
            + ((("v4l-subdev8", "hm1092 17-0024"),) if sensor else ()):
        write(os.path.join(v, n, "name"), name + "\n")
    if sensor:
        write(os.path.join(v, "v4l-subdev8", "device", "power", "runtime_status"), runtime + "\n")
    for n, model in (("media0", "ipu6"), ("media1", "uvcvideo")):
        write(os.path.join(root, "bus", "media", "devices", n, "model"), model + "\n")
    return root


# --- fake loop, clock and device -------------------------------------------

class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Loop:
    """Timers and fd watches, run in time order by hand: each frame time,
    the device produces a frame and every fd source is called once."""

    def __init__(self, clock):
        self.clock, self.src, self.next_id, self.removed = clock, {}, 1, []

    def timeout_add(self, ms, cb):
        i = self.next_id
        self.next_id += 1
        self.src[i] = ["t", ms / 1000, self.clock.t + ms / 1000, cb]
        return i

    def fd_add(self, fd, cb):
        i = self.next_id
        self.next_id += 1
        self.src[i] = ["fd", fd, None, cb]
        return i

    def source_remove(self, i):
        if i not in self.src:
            raise AssertionError(f"source {i} removed twice")
        del self.src[i]
        self.removed.append(i)

    def run(self, until, dev, frame_dt=1 / 30):
        nxt = self.clock.t + frame_dt
        while self.src and self.clock.t < until:
            timers = [(v[2], i) for i, v in self.src.items() if v[0] == "t"]
            t_timer, i_timer = min(timers) if timers else (float("inf"), None)
            fds = [i for i, v in self.src.items() if v[0] == "fd"]
            if fds and nxt <= t_timer:
                self.clock.t = nxt
                nxt += frame_dt
                dev.produce(self.clock.t)
                for i in fds:
                    if i in self.src and not self.src[i][3](False):
                        self.src.pop(i, None)
            elif i_timer is not None:
                self.clock.t = t_timer
                v = self.src[i_timer]
                if v[3]():
                    if i_timer in self.src:
                        v[2] += v[1]
                else:
                    self.src.pop(i_timer, None)
            else:
                break


class Dev:
    """The driver's rule: emitter armed at STREAMON for 10 s; each press
    in time moves the limit to press + 10 s; a late press or a press with
    no stream gives ETIME; stream stop switches it off at once. With
    watch_paths, an OpenWatch is armed at open, like IrDevice; at
    open_at seconds a "face unlock" opens the first of those paths."""

    def __init__(self, clock, lit=True, frames_until=None, fail_open=None, pv=None,
                 watch_paths=(), open_at=None, kill_at=None):
        self.clock, self.fd, self.bpl = clock, 42, 1344
        self.closed = 0
        self.presses = []
        self.streaming = False
        self.deadline = None
        self.queue = []
        self.n = 0
        self.lit = lit
        self.frames_until = frames_until
        self.fail_open = fail_open
        self.light_log = []
        self.pv, self.watch_paths, self.watch = pv, watch_paths, None
        self.open_at, self.kill_at, self.t0 = open_at, kill_at, None
        self.t = {"sensor_node": "fake-subdev", "capture_node": "fake-video"}
        self.illum_saved = 0

    def open(self):
        if self.fail_open:
            raise self.fail_open
        self.streaming = True
        self.t0 = self.clock.t
        self.deadline = self.clock.t + 10
        if self.watch_paths:
            self.watch = self.pv.OpenWatch(self.watch_paths)
        return self

    def produce(self, now):
        if self.open_at is not None and now - self.t0 >= self.open_at:
            self.open_at = None
            os.close(os.open(self.watch_paths[0], os.O_RDONLY))   # face unlock's open
        if self.kill_at is not None and now - self.t0 >= self.kill_at:
            self.kill_at = None
            os.kill(os.getpid(), signal.SIGTERM)
        if not self.streaming or (self.frames_until and now > self.frames_until):
            return
        self.n += 1
        on = self.lit and self.emitter_on(now) and self.n % 2 == 0
        self.light_log.append((now, self.emitter_on(now)))
        v = 300 if on else 30
        row = v.to_bytes(2, "little") * 648 + b"\0" * (self.bpl - 1296)
        self.queue.append(row * 368)

    def emitter_on(self, now):
        return self.streaming and now <= self.deadline

    def read(self):
        return (self.queue.pop(0), self.n) if self.queue else None

    def keepalive(self):
        now = self.clock.t
        self.presses.append(now)
        if not self.streaming or now > self.deadline:
            return errno.ETIME
        self.deadline = now + 10
        return 0

    def close(self):
        if self.watch is not None:
            self.watch.close()
            self.watch = None
        self.closed += 1
        self.streaming = False


def view(pv, clock, loop, dev):
    ends = []
    v = pv.IrView(loop, dev.open, clock=clock, on_end=ends.append)
    return v, ends


# --- a fake V4L2 ioctl layer for IrDevice ----------------------------------

class FakeV4l2:
    """Stands for the fcntl module inside the program: ioctl answers like
    the hm1092 and the ISYS capture node, every call recorded; any other
    name (flock) is the real one. fail: {stage: errno} for stage in
    format, illum, reqbufs, streamon."""

    BUF = 1344 * 368
    ALIGN = (BUF + 4095) // 4096 * 4096

    def __init__(self, pv, illum=0, keepalive=True, fail=None):
        self.pv, self.illum, self.keepalive, self.fail = pv, illum, keepalive, dict(fail or {})
        self.calls = []
        self.illum_log = []

    def __getattr__(self, name):
        return getattr(real_fcntl, name)

    def _fail(self, stage):
        if stage in self.fail:
            raise OSError(self.fail[stage], os.strerror(self.fail[stage]))

    def ioctl(self, fd, req, arg, *rest):
        pv = self.pv
        if req == pv.VIDIOC_QUERYCTRL:
            self.calls.append("queryctrl")
            if not self.keepalive:
                raise OSError(errno.EINVAL, "no such control")
            return 0
        if req == pv.VIDIOC_G_CTRL:
            cid = struct.unpack_from("<I", arg, 0)[0]
            self.calls.append(f"g_ctrl {cid:#x}")
            struct.pack_into("<Ii", arg, 0, cid, self.illum)
            return 0
        if req == pv.VIDIOC_S_CTRL:
            cid, v = struct.unpack("<Ii", bytes(arg))
            self.calls.append(f"s_ctrl {cid:#x}={v}")
            if cid == pv.CID_ILLUMINATOR:
                if v == 1:
                    self._fail("illum")
                self.illum = v
                self.illum_log.append(v)
            return 0
        if req == pv.VIDIOC_S_FMT:
            self.calls.append("s_fmt")
            self._fail("format")
            struct.pack_into("<5I", arg, 8, pv.IR_W, pv.IR_H, pv.IR_FOURCC, 1, 1344)
            return 0
        if req == pv.VIDIOC_REQBUFS:
            n = struct.unpack_from("<I", arg, 0)[0]
            self.calls.append(f"reqbufs {n}")
            if n:
                self._fail("reqbufs")
            return 0
        if req == pv.VIDIOC_QUERYBUF:
            i = struct.unpack_from("<I", arg, 0)[0]
            self.calls.append(f"querybuf {i}")
            struct.pack_into("<I", arg, 64, i * self.ALIGN)
            struct.pack_into("<I", arg, 72, self.BUF)
            return 0
        if req == pv.VIDIOC_QBUF:
            self.calls.append("qbuf")
            return 0
        if req == pv.VIDIOC_DQBUF:
            raise BlockingIOError(errno.EAGAIN, "no frame")
        if req == pv.VIDIOC_STREAMON:
            self.calls.append("streamon")
            self._fail("streamon")
            return 0
        if req == pv.VIDIOC_STREAMOFF:
            self.calls.append("streamoff")
            return 0
        raise AssertionError(f"unexpected ioctl {req:#x}")


def fake_nodes(root):
    """Regular files standing for the capture node and the sensor subdev."""
    root = tempfile.mkdtemp(prefix=os.path.basename(root) + "-", dir=TMP)
    cap, sub = os.path.join(root, "video9"), os.path.join(root, "v4l-subdev8")
    with open(cap, "wb") as f:
        f.truncate(4 * FakeV4l2.ALIGN)
    with open(sub, "wb"):
        pass
    return cap, sub


def make_device(pv, sysroot, cap, sub):
    class TestDevice(pv.IrDevice):
        media_calls = []

        def _media(self, *args):
            self.media_calls.append(args)
            return 0, "[stream:0 fmt:Y10_1X10/648x368 field:none]"

    topo = {"sensor": "hm1092 17-0024", "sensor_node": sub, "csi2": "Intel IPU6 CSI2 1",
            "capture": "Intel IPU6 ISYS Capture 8", "capture_node": cap, "linked": True,
            "media": "/dev/media-fake"}
    return TestDevice(topo, sysroot)


def quiet(fn, *a, **kw):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        r = fn(*a, **kw)
    return r, out.getvalue()


def main():
    global TMP
    if len(sys.argv) != 3 or not os.path.isdir(sys.argv[2]):
        print(__doc__)
        return 2
    with tempfile.TemporaryDirectory(prefix="ir-", dir=sys.argv[2]) as TMP:
        return run()


def run():
    pv = load(sys.argv[1])
    scratch = sys.argv[2]

    # -- the guard constant, at the top of the file
    with open(sys.argv[1]) as f:
        head = f.read().split("T_START", 1)[0]
    check(pv.IR_VIEW_SECONDS == 30 and "\nIR_VIEW_SECONDS = 30\n" in head,
          "IR_VIEW_SECONDS = 30, in the file's head, before T_START")
    check(pv.IR_BEAT_MS == 3000, "keepalive every 3000 ms")
    check((pv.IR_VIEW_MIN, pv.IR_VIEW_MAX, pv.IR_STALL_S, pv.IR_W, pv.IR_H) == (10, 90, 2.0, 648, 368),
          "view 10..90 s, stall 2 s, 648x368")

    # -- nodes by name
    t = pv.ir_topology(media())
    check(t and t["sensor"] == "hm1092 17-0024" and t["csi2"] == "Intel IPU6 CSI2 1"
          and t["capture"] == "Intel IPU6 ISYS Capture 8" and t["capture_node"] == "/dev/video9"
          and t["sensor_node"] == "/dev/v4l-subdev8" and t["linked"],
          f"topology: hm1092 -> CSI2 1 -> Capture 8 = /dev/video9, subdev8, linked ({t})")
    t = pv.ir_topology(media(cap=23, cap2=24, sub=31, flags=""))
    check(t and t["capture_node"] == "/dev/video23" and t["sensor_node"] == "/dev/v4l-subdev31"
          and not t["linked"], "renumbered nodes after a boot: found by name, link off seen")
    check(pv.ir_topology(media().replace("hm1092 17-0024", "ov08x40 3-0036")) is None,
          "no hm1092 in the graph: None")
    check(pv.ir_topology(media().replace('-> "Intel IPU6 ISYS Capture 8":0', '-> "Elsewhere":0')) is None,
          "CSI2 pad 1 to an unknown entity: None")
    check(pv.ir_topology(media().replace("/dev/video9", "/dev/video9;rm")) is None,
          "odd device node name refused")
    check(pv.ir_topology(media().replace("/dev/v4l-subdev8", "/dev/video8")) is None,
          "sensor node not a subdevice: refused")

    root = make_sysfs(os.path.join(scratch, "sys-ok"))
    seen = []
    t = pv.ir_find(root, media_text=lambda m: (seen.append(m), media())[1])
    check(seen == ["/dev/media0"] and t["media"] == "/dev/media0" and t["capture_node"] == "/dev/video9",
          f"ir_find: only the ipu6 graph read ({seen}), media0")
    root2 = make_sysfs(os.path.join(scratch, "sys-nosensor"), sensor=False)
    try:
        pv.ir_find(root2, media_text=lambda m: media())
        check(False, "no hm1092 subdevice: IrError absent")
    except pv.IrError as e:
        check(e.kind == "absent", f"no hm1092 subdevice: IrError {e.kind}")
    try:
        pv.ir_find(root, media_text=lambda m: "")
        check(False, "empty graph: IrError absent")
    except pv.IrError as e:
        check(e.kind == "absent", f"empty graph: IrError {e.kind}")

    # -- the « after the restart » choice
    new, old = "E028DE6332CF09D6729E72F", "2D2D427F71BB283FD8EAFCB"
    check(pv.ir_missing_kind(old, new) == "reboot", "old loaded, new on disk: reboot")
    check(pv.ir_missing_kind(new, new) == "nobeat", "new loaded and on disk, no button: nobeat")
    check(pv.ir_missing_kind(old, "") == "reboot", "modinfo silent, old loaded: reboot")
    check(pv.ir_missing_kind(new, "") == "nobeat", "modinfo silent, new loaded: nobeat")
    for k in ("reboot", "nobeat", "busy", "absent", "failed", "time", "light", "stalled", "taken"):
        check(f"ir_{k}" in pv.TEXTS["fr"] and f"ir_{k}" in pv.TEXTS["en"], f"text ir_{k} fr and en")
    check(pv.TEXTS["fr"]["ir_reboot"] == "Infrarouge : après ton redémarrage", "exact text ir_reboot")
    check(pv.TEXTS["en"]["ir_taken"] == "Infrared taken by face unlock", "exact text ir_taken")
    check(not any("grain" in v for v in pv.TEXTS["fr"].values()), "no « grain » in the texts")

    # -- 30 s view: presses every 3 s, emitter never lapses, stop at 30 s
    clock = Clock()
    loop = Loop(clock)
    dev = Dev(clock)
    v, ends = view(pv, clock, loop, dev)
    v.start()
    t0 = clock.t
    check(len(loop.src) == 3, "start: three sources (keepalive, tick, fd)")
    loop.run(t0 + 60, dev)
    rel = [round(p - t0, 3) for p in dev.presses]
    check(ends == ["time"], f"ends by itself: {ends}")
    check(30.0 <= v.elapsed() <= 30.0 + pv.IR_TICK_MS / 1000 + 1e-6, f"stopped at {v.elapsed():.2f} s")
    npress = len(rel)  # 9, or 10 when the press due at 30 s runs before the guard
    check(npress in (9, 10) and rel == [3.0 * k for k in range(1, npress + 1)], f"presses at {rel}")
    check(all(rc == 0 for _, rc in v.beats), "every press accepted")
    check(dev.closed == 1 and not loop.src, f"device closed once ({dev.closed}), no source left ({loop.src})")
    lapses = [round(t - t0, 2) for t, on in dev.light_log if not on]
    check(not lapses, f"emitter on for every frame of the view (lapses {lapses[:3]})")
    check(v.beat() is False and len(dev.presses) == npress, "a press after stop: none sent")

    # -- --view-seconds 90: presses all along, stop at 90 s
    clock = Clock()
    loop = Loop(clock)
    dev = Dev(clock)
    ends = []
    v = pv.IrView(loop, dev.open, clock=clock, on_end=ends.append, limit=90)
    v.start()
    t0 = clock.t
    loop.run(t0 + 120, dev)
    rel = [round(p - t0, 3) for p in dev.presses]
    lapses = [round(t - t0, 2) for t, on in dev.light_log if not on]
    check(ends == ["time"] and 90.0 <= v.elapsed() <= 90.0 + pv.IR_TICK_MS / 1000 + 1e-6
          and len(rel) in (29, 30) and rel == [3.0 * k for k in range(1, len(rel) + 1)]
          and all(rc == 0 for _, rc in v.beats) and not lapses and dev.closed == 1 and not loop.src,
          f"90 s view: stopped at {v.elapsed():.2f} s, {len(rel)} presses, lapses {lapses[:3]}")
    check(v.beat() is False and len(dev.presses) == len(rel), "90 s view: a press after stop: none sent")
    check(v.frames.received > 850 and v.frames.shown >= v.frames.lit > 400,
          f"frames received {v.frames.received}, lit {v.frames.lit}, shown {v.frames.shown}")

    # -- back to colour at 12 s
    clock = Clock()
    loop = Loop(clock)
    dev = Dev(clock)
    v, ends = view(pv, clock, loop, dev)
    v.start()
    t0 = clock.t
    loop.run(t0 + 12.01, dev)
    v.stop("colour")
    n = len(dev.presses)
    loop.run(t0 + 60, dev)
    check(ends == ["colour"] and n == 4 and len(dev.presses) == 4 and dev.closed == 1 and not loop.src,
          f"back to colour at 12 s: presses {n} then {len(dev.presses)}, closed {dev.closed}")

    # -- window closed twice (stop twice): one close, no double removal
    v.stop("closed")
    check(ends == ["colour"] and dev.closed == 1, "second stop: nothing more")

    # -- a late press (ETIME): stop at once, reason light
    clock = Clock()
    loop = Loop(clock)
    dev = Dev(clock)
    v, ends = view(pv, clock, loop, dev)
    v.start()
    dev.deadline = clock.t + 2   # the driver's limit passed before the first press
    loop.run(clock.t + 60, dev)
    check(ends == ["light"] and v.beats and v.beats[0][1] == errno.ETIME and not loop.src
          and dev.closed == 1, f"ETIME: ends {ends}, beats {v.beats}")

    # -- the stall rule: no frame after 5 s: stop, reason stalled, 2 s later
    clock = Clock()
    loop = Loop(clock)
    dev = Dev(clock, frames_until=clock.t + 5)
    v, ends = view(pv, clock, loop, dev)
    v.start()
    t0 = clock.t
    loop.run(t0 + 60, dev)
    check(ends == ["stalled"] and 7.0 <= v.elapsed() <= 7.6 and not loop.src and dev.closed == 1,
          f"stream stopped at 5 s: ends {ends} at {v.elapsed():.2f} s")
    # -- no first frame at all: twice the stall time (sensor power-up)
    clock = Clock()
    loop = Loop(clock)
    dev = Dev(clock, frames_until=clock.t)
    v, ends = view(pv, clock, loop, dev)
    v.start()
    t0 = clock.t
    loop.run(t0 + 60, dev)
    check(ends == ["stalled"] and 4.0 <= v.elapsed() <= 4.6 and v.frames.received == 0,
          f"no first frame: stalled at {v.elapsed():.2f} s (4 s rule)")

    # -- capture node error (HUP): stop, reason stalled
    clock = Clock()
    loop = Loop(clock)
    dev = Dev(clock)
    v, ends = view(pv, clock, loop, dev)
    v.start()
    fd_cb = next(s[3] for s in loop.src.values() if s[0] == "fd")
    check(fd_cb(True) is False and ends == ["stalled"] and len(loop.src) == 1 and dev.closed == 1,
          "fd error: stops, removes the two timers (the fd source ends itself)")

    # -- no keepalive button: the view does not open (no old-driver path)
    check(not hasattr(pv, "IR_OLD_DRIVER_SECONDS") and "IR_OLD_DRIVER_SECONDS" not in head
          and all(k not in pv.TEXTS[lg] for lg in ("fr", "en") for k in ("ir_later", "ir_old_status")),
          "no old-driver guard nor texts")
    clock = Clock()
    loop = Loop(clock)
    dev = Dev(clock)
    v, ends = view(pv, clock, loop, dev)
    v.start()
    check(len(loop.src) == 3 and v.limit == pv.IR_VIEW_SECONDS,
          "a view always has its keepalive timer (three sources)")
    v.stop("closed")

    # -- open fails: no source, no press, error to the caller
    for kind in ("reboot", "nobeat", "busy", "absent", "failed"):
        clock = Clock()
        loop = Loop(clock)
        dev = Dev(clock, fail_open=pv.IrError(kind, "test"))
        v, ends = view(pv, clock, loop, dev)
        try:
            v.start()
            ok = False
        except pv.IrError as e:
            ok = e.kind == kind
        check(ok and not loop.src and not dev.presses and not v.running, f"open fails ({kind}): no source")

    # -- face unlock first: the IN_OPEN watch (fake node files)
    cap, sub = fake_nodes(os.path.join(scratch, "nodes-watch"))
    w = pv.OpenWatch((cap, sub))
    check(w.taken() is None, "watch armed after our opens: nothing pending")
    with open(cap, "rb"):
        pass
    check(w.taken() == "open" and w.who == cap, "another open of the capture node: seen")
    check(w.taken() is None, "events read once")
    os.close(os.open(sub, os.O_RDONLY))
    check(w.taken() == "open" and w.who == sub, "another open of the sensor subdevice: seen")
    os.stat(cap)
    check(w.taken() is None, "a stat is no open")
    w.close()
    w.close()
    check(w.fd == -1, "watch closed (twice is safe)")

    clock = Clock()
    loop = Loop(clock)
    dev = Dev(clock, pv=pv, watch_paths=(cap, sub), open_at=5.0)
    v, ends = view(pv, clock, loop, dev)
    quiet(v.start)
    t0 = clock.t
    check(len(loop.src) == 4 and "yield" in v.ids, "a view with its watch: four sources")
    _, out = quiet(loop.run, t0 + 60, dev)
    check(ends == ["taken"] and 5.0 <= v.elapsed() <= 5.1 and dev.closed == 1 and not loop.src,
          f"face unlock opens the node at 5 s: view stopped at {v.elapsed():.2f} s, reason {ends}")
    check(dev.watch is None and v.yield_ms is not None and "view stopped in" in out,
          f"watch closed, yield said ({out.strip()})")
    n = len(dev.presses)
    check(v.beat() is False and len(dev.presses) == n, "no press after the yield")

    # -- IrDevice through a fake V4L2 layer: the illuminator is put back on
    #    every way out, buffers freed, both nodes closed
    sysok = make_sysfs(os.path.join(scratch, "sys-dev"))
    sysact = make_sysfs(os.path.join(scratch, "sys-active"), runtime="active")
    real = pv.fcntl
    try:
        cap, sub = fake_nodes(os.path.join(scratch, "nodes-dev"))
        fk = pv.fcntl = FakeV4l2(pv, illum=0)
        d = make_device(pv, sysok, cap, sub)
        quiet(d.open)
        check(d.streaming and fk.illum == 1 and "streamon" in fk.calls and len(d.maps) == 4
              and d.watch is not None and d.illum_saved == 0,
              "open: Y10 648x368, emitter on, 4 buffers mapped, stream on, watch armed")
        check(d.watch.taken() is None, "our own opens (subdev, capture node) do not count")
        check(not d.media_calls or all(a[0] == "--get-v4l2" for a in d.media_calls),
              "formats already right: media-ctl only reads")
        ends = []
        loop = Loop(Clock())
        v = pv.IrView(loop, lambda: d, clock=loop.clock, on_end=ends.append)
        v.start()
        yid = v.ids["yield"]
        os.close(os.open(cap, os.O_RDWR))   # face unlock opens the capture node
        cb = loop.src[yid][3]
        r, _ = quiet(cb, False)
        tail = fk.calls[-3:]
        check(r is False and ends == ["taken"] and fk.illum == 0
              and tail == ["streamoff", "s_ctrl 0x980925=0", "reqbufs 0"],
              f"yield: stream off, illuminator back to 0, buffers freed ({tail})")
        check(d.fd == -1 and d.sd == -1 and not d.maps and d.watch is None,
              "yield: both nodes closed, maps gone, watch closed")
        d.close()
        check(fk.illum_log == [1, 0], f"close twice: illuminator set once, put back once ({fk.illum_log})")

        for stage, err, kind in (("streamon", errno.EBUSY, "busy"), ("reqbufs", errno.EBUSY, "busy"),
                                 ("illum", errno.EBUSY, "busy"), ("format", errno.EIO, "failed")):
            fk = pv.fcntl = FakeV4l2(pv, illum=0, fail={stage: err})
            d = make_device(pv, sysok, cap, sub)
            try:
                quiet(d.open)
                got = None
            except pv.IrError as e:
                got = e.kind
            back = fk.illum == 0 and (stage == "format" or fk.illum_log[-1:] == [0])
            check(got == kind and back and d.fd == -1 and d.sd == -1 and not d.maps and d.watch is None,
                  f"{err == errno.EBUSY and 'EBUSY' or 'EIO'} at {stage}: IrError {got}, "
                  f"illuminator {fk.illum} ({fk.illum_log}), nodes closed")
        fk = pv.fcntl = FakeV4l2(pv, illum=1, fail={"streamon": errno.EBUSY})
        d = make_device(pv, sysok, cap, sub)
        try:
            quiet(d.open)
        except pv.IrError:
            pass
        check(fk.illum == 1 and fk.illum_log == [1, 1], "an illuminator found on is put back on")

        fk = pv.fcntl = FakeV4l2(pv, illum=0)
        d = make_device(pv, sysact, cap, sub)
        try:
            quiet(d.open)
            got = None
        except pv.IrError as e:
            got = e.kind
        check(got == "busy" and "s_fmt" not in fk.calls and not fk.illum_log and d.sd == -1
              and not d.media_calls,
              "sensor runtime_status active (face unlock streams): busy, nothing touched")

        fk = pv.fcntl = FakeV4l2(pv, illum=0, keepalive=False)
        saved = pv.ir_srcversions
        pv.ir_srcversions = lambda sysroot: (old, new)
        d = make_device(pv, sysok, cap, sub)
        try:
            quiet(d.open)
            got = None
        except pv.IrError as e:
            got = e.kind
        pv.ir_srcversions = saved
        check(got == "reboot" and not fk.illum_log and d.sd == -1, "no keepalive button: no view, nothing set")
        with open(cap, "rb") as f:
            check(f.read(64) == bytes(64), "the fake node file is left as it was: nothing written")
    finally:
        pv.fcntl = real

    # -- the headless trial: --infrared --no-window --frames N
    class Opts:
        frames = 60
        view_seconds = 30
        lock = os.path.join(scratch, "preview.lock")

    class HeadLoop(Loop):
        def __init__(self, clock, dev):
            super().__init__(clock)
            self.dev = dev

        def run(self):
            super().run(self.clock.t + 120, self.dev)

    clock = Clock()
    dev = Dev(clock)
    rc, out = quiet(pv.run_ir_headless, Opts, open_device=dev.open, loop=HeadLoop(clock, dev),
                    read_back=lambda t: 0, clock=clock)
    line = [ln for ln in out.splitlines() if ln.startswith("infrared frames=")]
    check(rc == 0 and line and "frames=60 " in line[0] and "reason=frames" in line[0]
          and "illuminator_before=0" in line[0] and "illuminator_after=0" in line[0] and dev.closed == 1,
          f"headless --frames 60: rc {rc}, {line}")
    check(" fps=30.00 " in line[0] if line else False, "headless: the rate measured")

    clock = Clock()
    cap2, sub2 = fake_nodes(os.path.join(scratch, "nodes-head"))
    dev = Dev(clock, pv=pv, watch_paths=(cap2, sub2), open_at=2.0)
    Opts.frames = 300
    rc, out = quiet(pv.run_ir_headless, Opts, open_device=dev.open, loop=HeadLoop(clock, dev),
                    read_back=lambda t: 0, clock=clock)
    line = [ln for ln in out.splitlines() if ln.startswith("infrared frames=")]
    check(rc == 1 and line and "reason=taken" in line[0] and "yield_ms=" in line[0] and dev.closed == 1,
          f"headless, a second open at 2 s: gives way, rc {rc}, {line}")

    clock = Clock()
    dev = Dev(clock, kill_at=3.0)
    rc, out = quiet(pv.run_ir_headless, Opts, open_device=dev.open, loop=HeadLoop(clock, dev),
                    read_back=lambda t: 0, clock=clock)
    line = [ln for ln in out.splitlines() if ln.startswith("infrared frames=")]
    check(rc == 1 and line and "reason=signal_15" in line[0] and dev.closed == 1
          and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL,
          f"headless, SIGTERM: emitter put back, handler restored, {line}")

    clock = Clock()
    dev = Dev(clock, fail_open=pv.IrError("busy", "test"))
    rc, out = quiet(pv.run_ir_headless, Opts, open_device=dev.open, loop=HeadLoop(clock, dev),
                    read_back=lambda t: 0, clock=clock)
    check(rc == 1 and "reason=busy" in out, f"headless, busy: rc {rc}")

    held = pv.take_lock(Opts.lock)
    rc, out = quiet(pv.run_ir_headless, Opts, open_device=Dev(Clock()).open)
    os.close(held)
    check(rc == 6 and "already open" in out, f"headless, a preview already open: rc {rc}")

    # -- the poll loop of the headless trial (real time, a pipe)
    loop = pv.PollLoop()
    r, w = os.pipe()
    got, ticks = [], []

    def on_fd(bad):
        got.append(os.read(r, 16))
        return False

    def on_tick():
        ticks.append(time.monotonic())
        if len(ticks) == 2:
            os.write(w, b"x")
        return len(ticks) < 4
    loop.fd_add(r, on_fd)
    loop.timeout_add(20, on_tick)
    t1 = time.monotonic()
    loop.run()
    dt = time.monotonic() - t1
    os.close(r)
    os.close(w)
    check(got == [b"x"] and len(ticks) == 4 and not loop.src and 0.07 <= dt < 1.0,
          f"poll loop: fd and timer sources, ends when none is left ({dt:.3f} s)")

    # -- Y10 to 8 bits
    rnd = random.Random(132)
    vals = [rnd.randrange(1024) for _ in range(648 * 368)]
    bpl = 1344
    data = b"".join(b"".join(x.to_bytes(2, "little") for x in vals[r * 648:(r + 1) * 648])
                    + bytes([0xAB]) * (bpl - 1296) for r in range(368))
    t1 = time.perf_counter()
    g = pv.ir_gray8(data, bpl, 368)
    g = pv.ir_gray8(data, bpl, 368)
    dt = (time.perf_counter() - t1) / 2
    ok = len(g) == bpl // 2 * 368 and all(
        g[r * (bpl // 2) + c] == vals[r * 648 + c] >> 2 for r in range(0, 368, 7) for c in range(648))
    check(ok, f"Y10 -> v >> 2 exact, stride {bpl // 2}, padding kept apart")
    check(dt < 0.02, f"conversion {dt * 1000:.1f} ms per frame")
    fr = pv.IrFrames()
    t1 = time.perf_counter()
    for i in range(30):
        fr.take(g, i / 30)
    dt = (time.perf_counter() - t1) / 30
    check(dt < 0.02, f"stretch {dt * 1000:.1f} ms per frame")
    tab = pv.ir_stretch_table(10, 90)
    check(tab[10] == 0 and tab[90] == 255 and tab[5] == 0 and tab[200] == 255 and tab[50] == 128,
          "stretch table 10..90 -> 0..255")
    tab = pv.ir_stretch_table(100, 102)
    check(tab[100] == 0 and tab[104] == round(4 * 255 / 8) and tab[108] == 255,
          "stretch table: a span under 8 levels is widened to 8")

    # -- lit frames only, while they come
    fr = pv.IrFrames()
    dark, lit = bytes([8]) * 1000, bytes([60]) * 1000
    out = [fr.take(lit if i % 2 else dark, i / 30) is not None for i in range(60)]
    check(all(out[i] for i in range(1, 60, 2)) and not any(out[i] for i in range(2, 60, 2)),
          "alternating frames: lit shown, unlit skipped")
    fr = pv.IrFrames()
    out = [fr.take(dark, i / 30) is not None for i in range(30)]
    check(all(out), "no lit frame at all: every frame shown")

    print(f"pass={PASS} fail={FAIL}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
