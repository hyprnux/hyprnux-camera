//! The camera pipelines' daemon binary (service specification S4), driven
//! over its socket by the proto FakeRelay in this process.
//!
//! With the `fake-camera` feature: `--pipeline fake:steady` on the real GPU
//! (Intel only: the run needs VK_ICD_FILENAMES naming the Intel driver
//! alone) and real udmabufs as the relay's buffers.
//! - N1 at 1280x720, 1920x1080 and 3852x2176 NV12: 300 frames, contiguous
//!   sequences, no output skipped; the daemon's N6 line printed for each.
//! - N5: a second daemon, idle during the whole N1 run: no capture buffer,
//!   no DRM fd, 0 wakes and 0 voluntary context switches (a thread still
//!   in the daemon's start when first read may only end it).
//! - N16: the NVIDIA GPU's runtime power status unchanged (sysfs reads).
//! - N14: with `--check-exact`, the first frame's output as the relay reads
//!   it has the checksum the daemon's in-memory check printed, and the
//!   check passed.
//! - Raw save: `--save-raw` writes the bytes the GPU path was fed:
//!   with `--check-exact` the saved first frame has the input checksum N14
//!   printed for the frame it judged (and N14 passed), and without it the
//!   frames N..N+K are written, each with its sidecar.
//! - Settings: mistakes in config.toml and in the relay's
//!   options are journal notes, and the stream starts all the same.
//! - The shipped look: brightness 0.75 on `fake:wall` lands on
//!   its target without clipping the bright zone and settles; 0 gives the
//!   plain metered picture; under lock and manual it is the digital gain.
//!
//! - A colour sensor no file names, straight on a CSI2, gives an
//!   image; so does an ov02e10 with its shipped file; a mono sensor is
//!   never taken (`--fake-sensor`); the machine's recorded graph lists
//!   today's camera (`--fake-graph`).
//! - A fixed rate below the sensor's (the whole-number floor the
//!   relay offers libwebrtc, or 15/1) opens and is served at the sensor's
//!   rate; a rate above it is refused.
//! - The `served` file (`--served-file`) says what the daemon
//!   serves and why, read after a round trip: a camera read, no colour
//!   sensor, a graph that cannot be read (its platform file broken in a
//!   `--data-dir`), and the phantom OV08X40 kept only while its driver is
//!   bound in the tree `--sys-root` names. A camera that appears is told
//!   (CameraChanged, Added) to the relay and to a control client.
//!
//! With the `fault-injection` feature as well (`--inject-device-loss`): a GPU
//! device lost at frame 100 (at the completion or at the submission, at
//! 3852x2176, and under `treatment = "light"` at 1920x1080) is recreated
//! under the same stream: no stop, at most one gap in the sequences, one
//! recovery line in the journal; two losses less than 300 frames apart stop
//! the stream with `StreamStopped(Error)` and its journal line.
//!
//! Without the feature: N15, `--pipeline fake:steady` exits 64.
//!
//! Sockets go under `HYPRNUX_CAMERA_TEST_RUN_DIR` (else Cargo's per-target
//! scratch directory). The tests that open a stream on the GPU take turns
//! (`fake::GPU_TURN`): one at a time, whatever `--test-threads` says.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;

fn run_dir() -> PathBuf {
    std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")))
}

/// The daemon process, its stderr lines arriving on a channel.
struct Daemon {
    child: Child,
    socket: PathBuf,
    /// Where it keeps its `served` file: a name of its own, since
    /// every daemon's socket is in the one run directory.
    served: PathBuf,
    lines: Receiver<String>,
}

impl Daemon {
    /// `name` stays short: the socket path is at most 107 bytes.
    fn spawn(name: &str, args: &[&str]) -> Self {
        Self::spawn_env(name, args, &[])
    }

    /// [`Self::spawn`] with `env` added to the daemon's environment.
    fn spawn_env(name: &str, args: &[&str], env: &[(&str, &str)]) -> Self {
        let socket = run_dir().join(format!("{name}.sock"));
        let served = run_dir().join(format!("{name}.served"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_hyprnux-camera-stack"));
        command
            .args(args)
            .envs(env.iter().copied())
            .arg("--socket")
            .arg(&socket);
        // The flag exists in a fake-camera build only; the one test
        // without the feature (N15) expects exit 64 for another reason.
        #[cfg(feature = "fake-camera")]
        command.arg("--served-file").arg(&served);
        let mut child = command.stderr(Stdio::piped()).spawn().unwrap();
        let (send, lines) = mpsc::channel();
        let stderr = BufReader::new(child.stderr.take().unwrap());
        let name = name.to_owned();
        thread::spawn(move || {
            for line in stderr.lines().map_while(Result::ok) {
                eprintln!("[{name}] {line}");
                if send.send(line).is_err() {
                    break;
                }
            }
        });
        Self {
            child,
            socket,
            served,
            lines,
        }
    }

    /// Waits for a line holding every one of `parts`.
    #[cfg_attr(not(feature = "fake-camera"), allow(dead_code))]
    fn expect_line(&self, parts: &[&str]) -> String {
        loop {
            let line = self.lines.recv().expect("the daemon ended");
            if parts.iter().all(|part| line.contains(part)) {
                return line;
            }
        }
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.socket);
        // Killed, the daemon leaves its `served` file (and no more).
        let _ = std::fs::remove_file(&self.served);
    }
}

#[cfg(feature = "fake-camera")]
mod fake {
    use std::os::fd::{AsFd, OwnedFd};
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use hyprnux_camera_stack_proto::testing::{FakeError, FakeRelay};
    #[cfg(feature = "fault-injection")]
    use hyprnux_camera_stack_proto::StopReason;
    use hyprnux_camera_stack_proto::{
        AddBuffers, BufferCount, CameraChange, CameraId, Connection, Fraction, FrameRateRange,
        FrameReady, LayoutKind, MemoryKind, Message, OpenStream, PixelFormat, RefuseReason, Role,
        Size, SlotBuffer, SlotId, SocketPath, StreamOpened, StreamOptions, UserPreset,
    };
    use hyprnux_camera_stack_sensor::served_state::{Defaults, Reason, ServedState};
    use hyprnux_camera_stack_uapi::{
        store_fence, MappedMemfd, SealedMemfd, UdmabufDevice, UDMABUF_DEVICE,
    };

    use super::Daemon;

    const SIZES: [(u16, u16); 3] = [(1280, 720), (1920, 1080), (3852, 2176)];
    const FRAMES: usize = 300;

    /// The GPU's turn: the tests that open a stream on the GPU
    /// run one at a time, whatever the runner's thread count, so that no
    /// test measures the load of the others on the one integrated GPU.
    /// Each takes it through [`intel_only`] and holds it to its end; the
    /// tests that open no stream (the two graph-only ones) run beside them.
    static GPU_TURN: Mutex<()> = Mutex::new(());

    /// The Intel driver alone named: the GPU's turn, held while the guard
    /// lives (to the test's end; a test that panicked hands it on). Else
    /// `None`, and the test is skipped.
    fn intel_only() -> Option<MutexGuard<'static, ()>> {
        let icd = std::env::var("VK_ICD_FILENAMES").unwrap_or_default();
        if icd == "/usr/share/vulkan/icd.d/intel_icd.json" {
            return Some(GPU_TURN.lock().unwrap_or_else(PoisonError::into_inner));
        }
        eprintln!("SKIPPED: VK_ICD_FILENAMES is {icd:?}, not the Intel driver alone");
        None
    }

    fn start(name: &str, extra: &[&str]) -> Daemon {
        start_with(name, "fake:steady", extra)
    }

    fn start_with(name: &str, pipeline: &str, extra: &[&str]) -> Daemon {
        let mut args = vec!["--pipeline", pipeline];
        args.extend_from_slice(extra);
        let daemon = Daemon::spawn(name, &args);
        daemon.expect_line(&["hyprnux-camera-stack: serving"]);
        daemon
    }

    /// One stream of `count` frames at `w`x`h`, released as they come.
    fn stream(daemon: &Daemon, device: &UdmabufDevice, (w, h): (u16, u16), count: usize) {
        let mut relay = connect(daemon);
        let opened = relay.open_stream(open(w, h)).unwrap();
        let _ring = Ring::load(&mut relay, opened, device);
        relay.start().unwrap();
        for _ in 0..count {
            let frame = frame(&mut relay);
            relay.release(frame.slot).unwrap();
        }
        relay.stop().unwrap();
        relay.close().unwrap();
    }

    /// The hexadecimal value after `fnv1a64=` in `line`.
    fn fnv_of(line: &str) -> Option<u64> {
        let hex = line.split("fnv1a64=").nth(1)?;
        u64::from_str_radix(hex.get(..16)?, 16).ok()
    }

    /// The pixel count before ` pixels` in `line`.
    fn pixels_of(line: &str) -> Option<u64> {
        let before = line.split(" pixels").next()?;
        before.rsplit(' ').next()?.parse().ok()
    }

    /// N2 and N3: the loops on `fake:light-steps` (x4 up, /4 down every 60
    /// frames); the daemon prints both lines at the stream's end. At
    /// 1280x720, or at the size `HYPRNUX_CAMERA_N2_SIZE` names (`WxH`).
    /// At brightness 0 from the relay: N3 is the exposure loop's step
    /// criterion on the plain metered target, as in `aaa`'s own suite. At
    /// the shipped +0.75 EV a x4 step up clips most of the frame and is
    /// caught one frame later (11 frames).
    ///
    /// A timing test: on a quiet desktop (GPU at most 4.4 ms a
    /// frame) every call ends 2.4 ms or more before D and both pass, a x4
    /// step up caught after exactly 10 frames (the 0.03 EV stop leaves
    /// 1.976 EV, so the third AE step takes α 0.35), so one late write
    /// fails N3. Late GPU completions bring W2 within 1 ms of D, where the
    /// fake's 0.3-0.9 ms call crosses its latch (at D), unflagged.
    #[test]
    fn n2_n3_loops_on_light_steps() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let size = std::env::var("HYPRNUX_CAMERA_N2_SIZE")
            .ok()
            .and_then(|s| {
                let (w, h) = s.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?))
            })
            .unwrap_or((1280, 720));
        let device = udmabuf_device();
        let daemon = start_with("s5-ae", "fake:light-steps", &[]);
        stream_with(&daemon, &device, size, "brightness = 0\n", 1400);
        let n2 = daemon.expect_line(&["N2 "]);
        let n3 = daemon.expect_line(&["N3 "]);
        eprintln!("{n2}");
        eprintln!("{n3}");
        assert!(n2.starts_with("N2 PASS"), "{n2}");
        assert!(n3.starts_with("N3 PASS"), "{n3}");
    }

    /// N13: the seeded hot pixels promoted within 8 turns plus one, the map
    /// saved at the stream's end, loaded equal by the next daemon, and a
    /// wrong file refused whole.
    #[test]
    fn n13_defect_map_learnt_saved_loaded_and_refused() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = super::run_dir().join(format!("s5-n13-{}-{stamp}", std::process::id()));
        let (kept, wrong) = (base.join("kept"), base.join("wrong"));
        let device = udmabuf_device();

        let first = start("s5-dl", &["--state-dir", kept.to_str().unwrap()]);
        stream(&first, &device, (1280, 720), 320);
        let saved = first.expect_line(&["defect map", "saved to"]);
        let n13 = first.expect_line(&["N13 "]);
        eprintln!("{n13}");
        drop(first);
        let file = saved
            .split("saved to ")
            .nth(1)
            .and_then(|rest| rest.split(": ").next())
            .map(PathBuf::from)
            .unwrap();
        let (saved_fnv, saved_count) = (fnv_of(&saved), pixels_of(&saved));

        let second = start("s5-dr", &["--state-dir", kept.to_str().unwrap()]);
        stream(&second, &device, (1280, 720), 8);
        let loaded = second.expect_line(&["defect map loaded from"]);
        drop(second);
        let equal = fnv_of(&loaded) == saved_fnv
            && pixels_of(&loaded) == saved_count
            && saved_count.is_some_and(|n| n > 0);

        let name = file.file_name().unwrap();
        std::fs::create_dir_all(wrong.join("defects")).unwrap();
        std::fs::write(
            wrong.join("defects").join(name),
            "hyprnux-camera-defects/1 ov08x40 1x1\n0 0 1\n",
        )
        .unwrap();
        let third = start("s5-dw", &["--state-dir", wrong.to_str().unwrap()]);
        stream(&third, &device, (1280, 720), 8);
        let refused = third.expect_line(&["defect map", "refused"]);
        drop(third);

        let pass = n13.starts_with("N13 PASS") && equal && refused.contains("0 pixels");
        eprintln!(
            "N13 {} restart: saved {:?} pixels fnv1a64={:?}, loaded {:?} fnv1a64={:?}; a wrong file: {refused}",
            if pass { "PASS" } else { "FAIL" },
            saved_count,
            saved_fnv.map(|f| format!("{f:016x}")),
            pixels_of(&loaded),
            fnv_of(&loaded).map(|f| format!("{f:016x}"))
        );
        assert!(pass, "{n13} / {saved} / {loaded} / {refused}");
    }

    /// The map writes of a defect map line, and how many of them ran after
    /// the frame's FrameReady and control write.
    fn writes_of(line: &str) -> Option<(u64, u64)> {
        let (head, tail) = line.split_once(" GPU writes (")?;
        let writes = head.rsplit(' ').next()?.parse().ok()?;
        let after = tail.split(' ').next()?.parse().ok()?;
        Some((writes, after))
    }

    /// On the N13 stream (seeded hot pixels) the daemon writes the
    /// learnt map to the GPU after the frame's FrameReady and its control
    /// write, not between the loops and the FrameReady. A count, no clock.
    #[test]
    fn n13_defect_map_written_after_the_frame_controls() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = super::run_dir().join(format!("s5-c230-{}-{stamp}", std::process::id()));
        let device = udmabuf_device();

        let daemon = start("s5-ac", &["--state-dir", base.to_str().unwrap()]);
        stream(&daemon, &device, (1280, 720), 320);
        let line = daemon.expect_line(&["defect map", "GPU writes"]);
        drop(daemon);
        eprintln!("{line}");
        let (writes, after) = writes_of(&line).expect(&line);
        assert!(writes >= 1, "no map write on the N13 stream: {line}");
        assert_eq!(
            after, writes,
            "map writes made before the FrameReady or the control write: {line}"
        );
    }

    fn connect(daemon: &Daemon) -> FakeRelay {
        connect_as(daemon, Role::Relay)
    }

    /// A client of `role` after its Hello.
    fn connect_as(daemon: &Daemon, role: Role) -> FakeRelay {
        let path = SocketPath::new(daemon.socket.clone()).unwrap();
        let mut relay = FakeRelay::new(Connection::connect(&path).unwrap());
        relay.hello(role).unwrap();
        relay
    }

    fn open(w: u16, h: u16) -> OpenStream {
        let rate = Fraction::new(200, 7).unwrap();
        OpenStream {
            camera: CameraId::new("ov08x40").unwrap(),
            size: Size::new(w, h).unwrap(),
            format: PixelFormat::Nv12,
            memory: MemoryKind::MemfdUdmabuf,
            layout: LayoutKind::Linear,
            rates: FrameRateRange::new(rate, rate).unwrap(),
            buffers: BufferCount::new(4).unwrap(),
            options: StreamOptions::default(),
        }
    }

    /// The relay's buffers: sealed memfds, their udmabufs, the memfds mapped.
    struct Ring {
        slots: Vec<(SlotId, MappedMemfd)>,
    }

    impl Ring {
        fn load(relay: &mut FakeRelay, opened: StreamOpened, device: &UdmabufDevice) -> Self {
            let size = u64::from(opened.layout.buffer_size());
            let mut buffers = Vec::new();
            let mut slots = Vec::new();
            for slot in opened.slots.iter() {
                let memfd = SealedMemfd::create(c"hyprnux-camera-test-slot", size).unwrap();
                let udmabuf = device.create(&memfd).unwrap();
                buffers.push(SlotBuffer {
                    slot,
                    memfd: clone(&memfd),
                    udmabuf: Some(clone(&udmabuf)),
                });
                slots.push((slot, memfd.into_mapped().unwrap()));
            }
            let add = AddBuffers::new(MemoryKind::MemfdUdmabuf, buffers).unwrap();
            assert!(matches!(
                relay.request(Message::AddBuffers(add)),
                Ok(Message::Ack)
            ));
            Self { slots }
        }

        /// The bytes of `slot` as a consumer reads them (its cached lines
        /// evicted first).
        fn read(&self, slot: SlotId) -> Vec<u8> {
            let (_, mapping) = self.slots.iter().find(|(id, _)| *id == slot).unwrap();
            let len = mapping.len();
            let _ = mapping.write_back(0..len);
            store_fence();
            let mut bytes = Vec::with_capacity(len.div_ceil(8) * 8);
            for at in (0..len).step_by(8) {
                bytes.extend_from_slice(&mapping.load_u64(at).unwrap_or(0).to_le_bytes());
            }
            bytes
        }

        /// The NV12 sample bytes of `slot`, hashed as the daemon hashes
        /// them.
        fn checksum(&self, slot: SlotId, opened: &StreamOpened) -> u64 {
            let bytes = self.read(slot);
            let size = opened.layout.size();
            let (w, h) = (usize::from(size.width()), usize::from(size.height()));
            let planes = opened.layout.planes();
            // NV12: w bytes of luma on h rows, w bytes of interleaved chroma
            // on h/2 rows.
            let rows = [(planes[0], h), (planes[1], h / 2)];
            let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
            for (plane, count) in rows {
                for row in 0..count {
                    let at = plane.offset as usize + row * plane.stride as usize;
                    for &byte in &bytes[at..at + w] {
                        hash ^= u64::from(byte);
                        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                    }
                }
            }
            hash
        }
    }

    fn clone(fd: &impl AsFd) -> OwnedFd {
        fd.as_fd().try_clone_to_owned().unwrap()
    }

    fn udmabuf_device() -> UdmabufDevice {
        UdmabufDevice::open(Path::new(UDMABUF_DEVICE)).unwrap()
    }

    fn frame(relay: &mut FakeRelay) -> FrameReady {
        loop {
            match relay.next_event().unwrap() {
                Message::FrameReady(frame) => return frame,
                // The daemon tells a client that may list what its first
                // read of the graph found: it comes after the
                // reply that read answered, so before the first frame.
                Message::CameraChanged(_) => {}
                other => panic!("expected FrameReady, got {:?}", other.kind()),
            }
        }
    }

    /// What /proc says of a process: run periods (wakes) and voluntary
    /// context switches over every thread, each thread's, and its capture
    /// or GPU fds.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Idle {
        run_periods: u64,
        voluntary: u64,
        threads: usize,
        tasks: Vec<Task>,
        /// Capture buffers (the fake's memfds, exported dma-bufs) and DRM
        /// nodes (the udmabuf device the fake opens at its start is
        /// neither).
        held: Vec<String>,
    }

    /// One thread: its id, its state letter (`R` running or runnable, `S`
    /// asleep in a wait, `D` in an uninterruptible one), its run periods
    /// (times put on a CPU), its voluntary and involuntary context
    /// switches.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Task {
        tid: String,
        state: char,
        run_periods: u64,
        voluntary: u64,
        involuntary: u64,
    }

    fn idle_marks(pid: u32) -> Idle {
        let proc = PathBuf::from("/proc").join(pid.to_string());
        let mut idle = Idle {
            run_periods: 0,
            voluntary: 0,
            threads: 0,
            tasks: Vec::new(),
            held: Vec::new(),
        };
        for task in std::fs::read_dir(proc.join("task")).unwrap() {
            let task = task.unwrap().path();
            let stat = std::fs::read_to_string(task.join("schedstat")).unwrap();
            let run_periods = stat
                .split_whitespace()
                .nth(2)
                .and_then(|f| f.parse::<u64>().ok())
                .unwrap();
            let status = std::fs::read_to_string(task.join("status")).unwrap();
            let field = |name: &str| {
                status
                    .lines()
                    .find_map(|l| l.strip_prefix(name))
                    .map(str::trim)
                    .unwrap()
            };
            let task = Task {
                tid: task.file_name().unwrap().to_string_lossy().into_owned(),
                state: field("State:").chars().next().unwrap(),
                run_periods,
                voluntary: field("voluntary_ctxt_switches:").parse().unwrap(),
                involuntary: field("nonvoluntary_ctxt_switches:").parse().unwrap(),
            };
            idle.threads += 1;
            idle.run_periods += task.run_periods;
            idle.voluntary += task.voluntary;
            idle.tasks.push(task);
        }
        for fd in std::fs::read_dir(proc.join("fd")).unwrap() {
            let target = std::fs::read_link(fd.unwrap().path()).unwrap_or_default();
            let target = target.to_string_lossy();
            if target == "anon_inode:dmabuf"
                || target.starts_with("/dmabuf:")
                || target.contains("memfd:hyprnux-camera-paced")
                || target.starts_with("/dev/dri")
            {
                idle.held.push(target.into_owned());
            }
        }
        idle
    }

    /// N5's "no wake" from `before` to `after` (idle, 0 wake-ups,
    /// 0 capture buffers): no thread appeared, and each thread asleep at
    /// `before` has the same run periods and voluntary switches at
    /// `after`. A thread not asleep in a wait at `before` (`R` or `D`) is
    /// still in the daemon's start, which goes on after the "serving"
    /// line (main.rs: `serving` is printed before `CameraDaemon::new`):
    /// it may end that start, and only that. It is asleep at `after` with
    /// one voluntary switch more at most (a wake and a new wait would make
    /// two), and its run periods grew by its involuntary switches only,
    /// plus one if it was waiting for a CPU when read.
    fn no_wake(before: &Idle, after: &Idle) -> bool {
        after.tasks.len() == before.tasks.len()
            && before.tasks.iter().all(|b| {
                let Some(a) = after.tasks.iter().find(|a| a.tid == b.tid) else {
                    return false;
                };
                if b.state == 'S' {
                    return a.run_periods == b.run_periods && a.voluntary == b.voluntary;
                }
                a.state == 'S'
                    && a.voluntary <= b.voluntary + 1
                    && a.run_periods <= b.run_periods + (a.involuntary - b.involuntary) + 1
            })
    }

    /// The runtime power status of every NVIDIA PCI function (sysfs reads).
    fn nvidia_status() -> Vec<(String, String)> {
        let mut found = Vec::new();
        let Ok(devices) = std::fs::read_dir("/sys/bus/pci/devices") else {
            return found;
        };
        for device in devices.flatten() {
            let path = device.path();
            let vendor = std::fs::read_to_string(path.join("vendor")).unwrap_or_default();
            if vendor.trim() != "0x10de" {
                continue;
            }
            let status =
                std::fs::read_to_string(path.join("power/runtime_status")).unwrap_or_default();
            found.push((
                device.file_name().to_string_lossy().into_owned(),
                status.trim().to_owned(),
            ));
        }
        found.sort();
        found
    }

    /// One stream of `FRAMES` frames at `w`x`h`; returns the N1 verdict line.
    fn n1_stream(daemon: &Daemon, device: &UdmabufDevice, (w, h): (u16, u16)) -> (bool, String) {
        let mut relay = connect(daemon);
        let cameras = relay.list_cameras().unwrap();
        let camera = &cameras.as_slice()[0];
        assert!(camera.sizes.as_slice().contains(&Size::new(w, h).unwrap()));
        let opened = relay.open_stream(open(w, h)).unwrap();
        let _ring = Ring::load(&mut relay, opened, device);
        relay.start().unwrap();
        let mut frames: Vec<FrameReady> = Vec::with_capacity(FRAMES + 8);
        for _ in 0..FRAMES {
            let frame = frame(&mut relay);
            relay.release(frame.slot).unwrap();
            frames.push(frame);
        }
        relay.stop().unwrap();
        let status = relay.status().unwrap();
        // The FrameReady sent between the 300th and the Stop wait in the
        // relay's queue: each one counted.
        let extra = status.frames_ready.saturating_sub(FRAMES as u64);
        for _ in 0..extra {
            let frame = frame(&mut relay);
            frames.push(frame);
        }
        relay.close().unwrap();
        let holes: u64 = frames
            .windows(2)
            .map(|pair| pair[1].sequence.saturating_sub(pair[0].sequence + 1))
            .sum();
        // Where the holes fall: (index in the stream, frames missing).
        let at: Vec<(usize, u64)> = frames
            .windows(2)
            .enumerate()
            .filter_map(|(index, pair)| {
                let missing = pair[1].sequence.saturating_sub(pair[0].sequence + 1);
                (missing > 0).then_some((index + 1, missing))
            })
            .collect();
        let backwards = frames
            .windows(2)
            .filter(|pair| pair[1].sequence <= pair[0].sequence)
            .count();
        let skipped: u64 = frames.iter().map(|f| u64::from(f.outputs_skipped)).sum();
        let gaps: Vec<u64> = frames
            .windows(2)
            .map(|pair| pair[1].timestamp_ns - pair[0].timestamp_ns)
            .collect();
        let (min_gap, max_gap) = (
            gaps.iter().copied().min().unwrap_or(0),
            gaps.iter().copied().max().unwrap_or(0),
        );
        // Frames missing by the sensor stamps (the paced fake's sequence
        // counts filled buffers, so a starved queue shows only here): a gap
        // of n periods misses n - 1; within the first 8 frames and after.
        const PERIOD_NS: u64 = 35_000_000;
        const START_FRAMES: usize = 8;
        let missing = |range: std::ops::Range<usize>| -> u64 {
            gaps[range.start.min(gaps.len())..range.end.min(gaps.len())]
                .iter()
                .map(|gap| ((gap + PERIOD_NS / 2) / PERIOD_NS).saturating_sub(1))
                .sum()
        };
        let (missing_start, missing_after) = (
            missing(0..START_FRAMES - 1),
            missing(START_FRAMES - 1..gaps.len()),
        );
        let pass = holes == 0
            && backwards == 0
            && skipped == 0
            && missing_start == 0
            && missing_after == 0
            && status.outputs_skipped == 0
            && status.frames_ready == frames.len() as u64
            && frames.len() >= FRAMES;
        let line = format!(
            "N1 {} fake:steady {w}x{h} NV12: {} FrameReady (the first {FRAMES} and {extra} sent before the Stop), sequences {}..{} with {holes} holes (at {at:?}) and {backwards} out of order, by the stamps {missing_start} frames missing within the first {START_FRAMES} and {missing_after} after them, frames_ready={} outputs_skipped={} (in FrameReady {skipped}), timestamps {:.3}..{:.3} ms apart",
            if pass { "PASS" } else { "FAIL" },
            frames.len(),
            frames.first().map_or(0, |f| f.sequence),
            frames.last().map_or(0, |f| f.sequence),
            status.frames_ready,
            status.outputs_skipped,
            min_gap as f64 / 1e6,
            max_gap as f64 / 1e6
        );
        (pass, line)
    }

    /// The number just before `word` in `line` (`12 captured` gives 12).
    fn count_before(line: &str, word: &str) -> Option<u64> {
        let before = line.split(word).next()?;
        before
            .rsplit(|c: char| !c.is_ascii_digit() && c != '.')
            .next()?
            .parse::<f64>()
            .ok()
            .map(|n| n as u64)
    }

    /// The number just after `word` in `line`.
    fn value_after(line: &str, word: &str) -> Option<f64> {
        let after = line.split(word).nth(1)?;
        after
            .split(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
            .find(|s| !s.is_empty())?
            .parse()
            .ok()
    }

    /// Every daemon line up to the first holding every one of `parts`.
    fn lines_until(daemon: &Daemon, parts: &[&str]) -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            let line = daemon.lines.recv().expect("the daemon ended");
            let done = parts.iter().all(|part| line.contains(part));
            lines.push(line);
            if done {
                return lines;
            }
        }
    }

    /// A slow GPU never stops the stream: `fake:steady` (or the
    /// scenario `HYPRNUX_CAMERA_SLOW_SCENARIO` names) at 3852x2176 with
    /// `--slow-gpu` (`HYPRNUX_CAMERA_SLOW_GPU`, `MS` or `MS,FIRST_MS`,
    /// default 150: passes of at least 150 ms). The stream runs 10 s by the
    /// sensor stamps of its FrameReady and never stops; the frames the
    /// daemon drops are the holes in the sequences, every one counted
    /// (captured = published + skipped + at most the frames it held at the
    /// stop: the one on the GPU and the three a stream above 1080p queues,
    /// `frame::WAIT_DEPTH`), as many as the passes' length gives (a pass of P ms from
    /// submission to seen done, as the knob's line at the stop has it,
    /// spans P / 35 captured frames); the statistics feed the loops, and the
    /// exposure settles: under the 0.08 EV dead-band at the end of
    /// `steady`; on `light-steps`, every judged step caught before the
    /// next one (N3's measure, without its 10-frame bound) with at most 5 %
    /// overshoot and no flashed frame.
    #[test]
    fn a_slow_gpu_never_stops_the_stream() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        const PERIOD_MS: f64 = 35.0;
        const RUN_NS: u64 = 10_000_000_000;
        let knob = std::env::var("HYPRNUX_CAMERA_SLOW_GPU").unwrap_or_else(|_| "150".to_owned());
        let scenario =
            std::env::var("HYPRNUX_CAMERA_SLOW_SCENARIO").unwrap_or_else(|_| "steady".to_owned());
        let device = udmabuf_device();
        let pipeline = format!("fake:{scenario}");
        let daemon = start_with("s6-slow", &pipeline, &["--slow-gpu", &knob]);
        let mut relay = connect(&daemon);
        let opened = relay.open_stream(open(3852, 2176)).unwrap();
        let _ring = Ring::load(&mut relay, opened, &device);
        relay.start().unwrap();
        let mut frames: Vec<FrameReady> = Vec::new();
        loop {
            let event = relay.next_event().unwrap();
            if matches!(event, Message::CameraChanged(_)) {
                continue;
            }
            let Message::FrameReady(frame) = event else {
                panic!(
                    "the stream ended after {} FrameReady: {:?}",
                    frames.len(),
                    event.kind()
                );
            };
            relay.release(frame.slot).unwrap();
            frames.push(frame);
            if frame.timestamp_ns - frames[0].timestamp_ns >= RUN_NS {
                break;
            }
        }
        relay.stop().unwrap();
        let status = relay.status().unwrap();
        for _ in 0..status.frames_ready.saturating_sub(frames.len() as u64) {
            let frame = frame(&mut relay);
            frames.push(frame);
        }
        relay.close().unwrap();
        let lines = lines_until(&daemon, &["camera loops ", "3852x2176"]);
        let stopped: Vec<&String> = lines
            .iter()
            .filter(|l| l.contains("stopped by the daemon"))
            .collect();
        let end = lines
            .iter()
            .find(|l| l.contains("camera stream ") && l.contains(" captured, "))
            .unwrap();
        let n6 = lines.iter().find(|l| l.starts_with("N6 PRINT")).unwrap();
        let passes = lines
            .iter()
            .find(|l| l.contains("slow-GPU knob: ") && l.contains(" passes seen done"))
            .unwrap();
        let loops = lines.last().unwrap();
        // light-steps: N3's line, after N2's.
        let n3 = (scenario == "light-steps").then(|| daemon.expect_line(&["N3 "]));

        let captured = count_before(end, " captured").unwrap();
        let ready = count_before(end, " frames ready").unwrap();
        let skipped = count_before(end, " outputs skipped").unwrap();
        let held = captured.saturating_sub(ready + skipped);
        let gaps: Vec<u64> = frames
            .windows(2)
            .map(|pair| pair[1].sequence - pair[0].sequence)
            .collect();
        let holes: u64 = gaps.iter().map(|g| g - 1).sum();
        // For information: the GPU's own time (N6).
        let gpu_ms = value_after(n6, "GPU per frame ").unwrap_or(0.0);
        // Each pass spans its time from submission to seen done over the
        // period in captured frames: the next FrameReady is that many
        // sequences on (the first pass with its own time, the others with
        // the mean).
        let first_pass_ms = value_after(passes, "the first ").unwrap_or(0.0);
        let pass_ms = value_after(passes, "the others ").unwrap_or(0.0);
        let spans = |ms: f64| (ms / PERIOD_MS).max(1.0);
        let later = &gaps[1.min(gaps.len())..];
        let mean_later = later.iter().sum::<u64>() as f64 / later.len().max(1) as f64;
        let first_gap = gaps.first().copied().unwrap_or(0) as f64;
        let ae = value_after(loops, "AE error ").unwrap_or(f64::MAX);
        let fed = count_before(loops, " fed the loops").unwrap_or(0);
        let settled = match &n3 {
            // Every judged step caught, overshoot within 5 %, none flashed.
            Some(n3) => {
                n3.contains(" light steps judged")
                    && !n3.contains("caught after never")
                    && value_after(n3, "the largest overshoot ").is_some_and(|o| o <= 5.0)
                    && n3.contains(", 0 flashed frames")
            }
            None => ae <= 0.08,
        };
        let seconds = (frames.last().unwrap().timestamp_ns - frames[0].timestamp_ns) as f64 / 1e9;
        let pass = stopped.is_empty()
            && seconds >= 10.0
            && held <= 1 + 3
            && skipped >= holes
            && (first_gap - spans(first_pass_ms)).abs() <= 1.0
            && (mean_later - spans(pass_ms)).abs() <= 0.5
            && fed * 2 >= ready
            && settled;
        eprintln!(
            "SLOW-GPU {} {pipeline} 3852x2176 --slow-gpu {knob}: {} FrameReady over {seconds:.2} s by the stamps, sequences {}..{}, {holes} frames dropped between them; daemon: {captured} captured = {ready} ready + {skipped} skipped + {held} held at the stop; a pass {pass_ms:.1} ms from submission to seen done (the first {first_pass_ms:.1}; the GPU's own {gpu_ms:.3} ms), so a pass spans {:.2} frames (the first {:.2}): measured {mean_later:.2} (the first {first_gap}); {fed} frames fed the loops, AE error {ae:.3} EV at the end, settled {settled}; stopped by the daemon: {stopped:?}",
            if pass { "PASS" } else { "FAIL" },
            frames.len(),
            frames[0].sequence,
            frames.last().unwrap().sequence,
            spans(pass_ms),
            spans(first_pass_ms),
        );
        eprintln!("{end}");
        eprintln!("{n6}");
        eprintln!("{passes}");
        eprintln!("{loops}");
        if let Some(n3) = &n3 {
            eprintln!("{n3}");
        }
        assert!(pass);
    }

    /// One stream at `w`x`h` with the relay's `options` on a daemon told to
    /// lose its GPU device (`--inject-device-loss LOSS`, `point` the name of
    /// the point in the daemon's line) at frame 100, run for 220 FrameReady.
    /// The device is lost and recreated under the same stream: the relay
    /// sees no stop, the sequences have at most one gap, the stream is not
    /// opened again (one start line, the same size), the recovery has its one
    /// journal line, and the stream ends by the relay's Stop.
    #[cfg(feature = "fault-injection")]
    fn survives_a_device_loss(
        name: &str,
        (loss, point): (&str, &str),
        (w, h): (u16, u16),
        options: &str,
    ) {
        const COUNT: usize = 220;
        let device = udmabuf_device();
        let daemon = start(name, &["--inject-device-loss", loss]);
        let mut relay = connect(&daemon);
        let mut request = open(w, h);
        if !options.is_empty() {
            request.options = StreamOptions::new(options.into()).unwrap();
        }
        let opened = relay.open_stream(request).unwrap();
        let size = opened.layout.size();
        assert_eq!((size.width(), size.height()), (w, h));
        let _ring = Ring::load(&mut relay, opened, &device);
        relay.start().unwrap();
        let mut frames: Vec<FrameReady> = Vec::new();
        while frames.len() < COUNT {
            let frame = match relay.next_event().unwrap() {
                Message::FrameReady(frame) => frame,
                Message::CameraChanged(_) => continue,
                other => panic!(
                    "the stream ended after {} FrameReady: {:?}",
                    frames.len(),
                    other.kind()
                ),
            };
            relay.release(frame.slot).unwrap();
            frames.push(frame);
        }
        relay.stop().unwrap();
        relay.close().unwrap();

        let size_text = format!("{w}x{h}");
        let lines = lines_until(&daemon, &["camera loops ", size_text.as_str()]);
        let down = daemon.expect_line(&["camera stream down"]);
        let gaps: Vec<(u64, u64)> = frames
            .windows(2)
            .filter(|pair| pair[1].sequence != pair[0].sequence + 1)
            .map(|pair| (pair[0].sequence, pair[1].sequence))
            .collect();
        let armed: Vec<&String> = lines
            .iter()
            .filter(|line| line.contains("a device loss armed at"))
            .collect();
        let recovered: Vec<&String> = lines
            .iter()
            .filter(|line| {
                line.contains("device lost at frame")
                    && line.contains("recreated")
                    && !line.contains("describe stream:")
            })
            .collect();
        let started: Vec<&String> = lines
            .iter()
            .filter(|line| line.contains("camera stream started on"))
            .collect();
        eprintln!(
            "DEVICE-LOSS {name} {w}x{h} --inject-device-loss {loss}: {} FrameReady, sequences {}..{}, gaps {gaps:?}; {recovered:?}; {down}",
            frames.len(),
            frames[0].sequence,
            frames.last().unwrap().sequence
        );
        assert!(gaps.len() <= 1, "more than one gap: {gaps:?}");
        assert!(
            frames.last().unwrap().sequence >= 200,
            "the stream stopped short"
        );
        assert!(
            armed.len() == 1 && armed[0].contains(point),
            "the injection armed {armed:?}"
        );
        assert_eq!(recovered.len(), 1, "the recovery lines: {recovered:?}");
        assert!(
            started.len() == 1 && started[0].contains(&format!("{w}x{h}")),
            "the stream started again or at another size: {started:?}"
        );
        assert!(
            lines
                .iter()
                .all(|line| !line.contains("stopped by the daemon")),
            "the daemon stopped the stream: {lines:?}"
        );
        assert!(down.contains("Stop {"), "{down}");
    }

    /// A GPU device lost at the completion of frame 100 of a 3852x2176
    /// stream (the wait for the pass answers VK_ERROR_DEVICE_LOST) is
    /// recreated and the stream goes on: no stop, one gap in the sequences.
    #[cfg(feature = "fault-injection")]
    #[test]
    fn a_device_lost_at_the_completion_never_stops_the_stream() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        survives_a_device_loss("s6-lc", ("100", "Completion"), (3852, 2176), "");
    }

    /// The same, the submission itself answering VK_ERROR_DEVICE_LOST.
    #[cfg(feature = "fault-injection")]
    #[test]
    fn a_device_lost_at_the_submission_never_stops_the_stream() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        survives_a_device_loss("s6-ls", ("100:submit", "Submit"), (3852, 2176), "");
    }

    /// The same under `treatment = "light"` at 1920x1080 (the light path's
    /// pass: its lost device is recreated and its pass built again).
    #[cfg(feature = "fault-injection")]
    #[test]
    fn a_device_lost_on_the_light_path_never_stops_the_stream() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        survives_a_device_loss(
            "s6-ll",
            ("100", "Completion"),
            (1920, 1080),
            "treatment = \"light\"\n",
        );
    }

    /// Two device losses less than 300 frames apart (at frames 100 and 150)
    /// are the bound: the first is recovered, the second stops the stream
    /// with `StreamStopped(Error)` and its journal line (the stack has no
    /// CPU lane to move it to).
    #[cfg(feature = "fault-injection")]
    #[test]
    fn two_device_losses_less_than_300_frames_apart_stop_the_stream_with_an_error() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let daemon = start(
            "s6-l2",
            &[
                "--inject-device-loss",
                "100",
                "--inject-device-loss",
                "150:submit",
            ],
        );
        let mut relay = connect(&daemon);
        let opened = relay.open_stream(open(1920, 1080)).unwrap();
        let _ring = Ring::load(&mut relay, opened, &device);
        relay.start().unwrap();
        let mut frames = 0usize;
        let reason = loop {
            match relay.next_event().unwrap() {
                Message::FrameReady(frame) => {
                    relay.release(frame.slot).unwrap();
                    frames += 1;
                }
                Message::CameraChanged(_) => {}
                Message::StreamStopped(reason) => break reason,
                other => panic!("expected FrameReady, got {:?}", other.kind()),
            }
        };
        let lines = lines_until(&daemon, &["stopped by the daemon"]);
        let recovered = lines
            .iter()
            .filter(|line| {
                line.contains("device lost at frame")
                    && line.contains("recreated")
                    && !line.contains("describe stream:")
            })
            .count();
        let stop = lines.last().unwrap();
        eprintln!("DEVICE-LOSS-BOUND {frames} FrameReady, {reason:?}; {stop}");
        assert!(matches!(reason, StopReason::Error), "{reason:?}");
        assert!(frames > 100, "the first loss was not recovered");
        assert_eq!(recovered, 1, "{lines:?}");
        assert!(
            stop.contains("(Error)") && stop.contains("the second loss within 300 frames"),
            "{stop}"
        );
    }

    /// N1 at the three sizes, N6 printed for each, N5 on a second daemon
    /// idle all along, N16 around the whole run.
    #[test]
    fn n1_three_sizes_with_n5_n6_n16() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let nvidia_before = nvidia_status();
        let idle = start("s4-idle", &[]);
        let idle_before = idle_marks(idle.child.id());
        let device = udmabuf_device();
        let busy = start("s4-n1", &["--measure-cpu"]);
        let mut verdicts = Vec::new();
        for size in SIZES {
            let (pass, line) = n1_stream(&busy, &device, size);
            let n6 = busy.expect_line(&["N6 PRINT", &format!("{}x{}", size.0, size.1)]);
            eprintln!("{line}");
            eprintln!("{n6}");
            verdicts.push((pass, line));
        }
        let idle_after = idle_marks(idle.child.id());
        let nvidia_after = nvidia_status();
        let n5 = no_wake(&idle_before, &idle_after) && idle_after.held.is_empty();
        let states: Vec<String> = idle_before
            .tasks
            .iter()
            .map(|b| {
                let a = idle_after.tasks.iter().find(|a| a.tid == b.tid);
                format!(
                    "{} {} {}/{}/{} -> {}",
                    b.tid,
                    b.state,
                    b.run_periods,
                    b.voluntary,
                    b.involuntary,
                    a.map_or("gone".to_owned(), |a| format!(
                        "{} {}/{}/{}",
                        a.state, a.run_periods, a.voluntary, a.involuntary
                    ))
                )
            })
            .collect();
        eprintln!(
            "N5 {} idle daemon during the N1 run at three sizes: {} run periods and {} voluntary context switches before, {} and {} after ({} threads; each thread's state and run periods/voluntary/involuntary switches: {states:?}), capture buffers or DRM fds held {:?}",
            if n5 { "PASS" } else { "FAIL" },
            idle_before.run_periods,
            idle_before.voluntary,
            idle_after.run_periods,
            idle_after.voluntary,
            idle_after.threads,
            idle_after.held
        );
        let n16 = nvidia_before == nvidia_after;
        eprintln!(
            "N16 {} NVIDIA runtime_status before {:?}, after {:?}",
            if n16 { "PASS" } else { "FAIL" },
            nvidia_before,
            nvidia_after
        );
        // Red at 3852x2176 on this bench: the GPU time per frame is above
        // the 35 ms period (one stream at a time: 62.5 ms in the
        // whole step to 89.6 ms alone, longest 202.8 and 429.4 ms). The
        // real camera measured 26.65 ms per frame at 3852x2176 in a
        // release build, under the period: the bench's 62 to
        // 90 ms are NOT explained. The
        // size stays offered and tested, the verdict stays red, nothing
        // is lowered. The smaller sizes go red only when the desktop
        // raises their GPU time.
        for (pass, line) in &verdicts {
            assert!(pass, "{line}");
        }
        assert!(n5, "N5");
        assert!(n16, "N16");
    }

    /// The path and contents of the raw frame a `raw frame ... saved to`
    /// line names, and its sidecar's text.
    fn saved_raw(line: &str) -> (PathBuf, Vec<u8>, String) {
        let path = line
            .split("saved to ")
            .nth(1)
            .and_then(|rest| rest.split(": ").next())
            .map(PathBuf::from)
            .unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let mut text = path.clone().into_os_string();
        text.push(".txt");
        let text = std::fs::read_to_string(PathBuf::from(text)).unwrap();
        (path, bytes, text)
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }

    /// `--save-raw` in the fake pipeline writes the bytes it was fed.
    #[test]
    fn raw_save_writes_the_fed_bytes() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = super::run_dir().join(format!("raw-save-{}-{stamp}", std::process::id()));
        let (first_dir, burst_dir) = (base.join("first"), base.join("burst"));
        let device = udmabuf_device();

        // The first frame, kept by both N14 and --save-raw.
        let daemon = start(
            "raw-c",
            &[
                "--check-exact",
                "--save-raw",
                first_dir.to_str().unwrap(),
                "--save-raw-after",
                "0",
            ],
        );
        let mut relay = connect(&daemon);
        let opened = relay.open_stream(open(1280, 720)).unwrap();
        let _ring = Ring::load(&mut relay, opened, &device);
        relay.start().unwrap();
        let first = frame(&mut relay);
        relay.release(first.slot).unwrap();
        for _ in 0..4 {
            let next = frame(&mut relay);
            relay.release(next.slot).unwrap();
        }
        relay.stop().unwrap();
        relay.close().unwrap();
        let n14 = daemon.expect_line(&["N14", "1280x720"]);
        let saved = daemon.expect_line(&["raw frame", "saved to"]);
        drop(daemon);
        let input = n14
            .split("input checksum fnv1a64=")
            .nth(1)
            .and_then(|hex| u64::from_str_radix(hex.get(..16)?, 16).ok());
        let (path, bytes, text) = saved_raw(&saved);
        let stride: usize = text
            .lines()
            .find_map(|l| l.strip_prefix("stride = "))
            .and_then(|v| v.parse().ok())
            .unwrap();
        let named = path.file_name().and_then(|n| n.to_str()).map(str::to_owned);
        let first_pass = n14.contains("N14 PASS")
            && input == Some(fnv1a(&bytes))
            && n14.contains(&format!("frame {}:", first.sequence))
            && named == Some(format!("{}.raw", first.sequence))
            && bytes.len() == stride * 2176
            && text.contains(&format!("frame_bytes = {}\n", bytes.len()))
            && text.contains("frame_index = 0\n");
        eprintln!(
            "RAW-SAVE {} first frame: sequence {}, {} bytes ({} a line) fnv1a64={:016x}, N14's input checksum {:?}, N14 {}",
            if first_pass { "PASS" } else { "FAIL" },
            first.sequence,
            bytes.len(),
            stride,
            fnv1a(&bytes),
            input.map(|c| format!("{c:016x}")),
            if n14.contains("N14 PASS") { "passed" } else { "failed" }
        );

        // Frames 3 and 4 of a plain stream, with the landed controls.
        let daemon = start(
            "raw-b",
            &[
                "--save-raw",
                burst_dir.to_str().unwrap(),
                "--save-raw-after",
                "3",
                "--save-raw-count",
                "2",
            ],
        );
        stream(&daemon, &device, (1280, 720), 8);
        let one = saved_raw(&daemon.expect_line(&["raw frame", "saved to"]));
        let two = saved_raw(&daemon.expect_line(&["raw frame", "saved to"]));
        drop(daemon);
        let sequence = |text: &str| -> Option<u32> {
            text.lines()
                .find_map(|l| l.strip_prefix("sequence = "))
                .and_then(|v| v.parse().ok())
        };
        let files = std::fs::read_dir(&burst_dir).unwrap().count();
        let burst_pass = one.1.len() == bytes.len()
            && two.1.len() == bytes.len()
            && one.2.contains("frame_index = 3\n")
            && two.2.contains("frame_index = 4\n")
            && sequence(&one.2).map(|s| s + 1) == sequence(&two.2)
            && one.2.contains("gain_milli = ")
            && one.2.contains("white_balance = ")
            && files == 4;
        eprintln!(
            "RAW-SAVE {} frames 3 and 4: sequences {:?} and {:?}, {} and {} bytes, fnv1a64={:016x} and {:016x}, {files} files",
            if burst_pass { "PASS" } else { "FAIL" },
            sequence(&one.2),
            sequence(&two.2),
            one.1.len(),
            two.1.len(),
            fnv1a(&one.1),
            fnv1a(&two.1)
        );
        assert!(first_pass && burst_pass, "{n14} / {saved} / {}", one.2);
    }

    /// N14: the first frame of a `--check-exact` stream at each size.
    #[test]
    fn n14_first_frame_exact_at_three_sizes() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let daemon = start("s4-n14", &["--check-exact"]);
        let mut failed = Vec::new();
        for (w, h) in SIZES {
            let mut relay = connect(&daemon);
            let opened = relay.open_stream(open(w, h)).unwrap();
            let ring = Ring::load(&mut relay, opened, &device);
            relay.start().unwrap();
            let first = frame(&mut relay);
            let read = ring.checksum(first.slot, &opened);
            relay.release(first.slot).unwrap();
            for _ in 0..4 {
                let next = frame(&mut relay);
                relay.release(next.slot).unwrap();
            }
            relay.stop().unwrap();
            relay.close().unwrap();
            let line = daemon.expect_line(&["N14", &format!("{w}x{h}")]);
            let printed = line
                .rsplit("output sample checksum fnv1a64=")
                .next()
                .and_then(|hex| u64::from_str_radix(hex.trim(), 16).ok());
            let same_frame = line.contains(&format!("frame {}:", first.sequence));
            let pass = line.contains("N14 PASS") && printed == Some(read) && same_frame;
            eprintln!(
                "N14 {} fake:steady {w}x{h} NV12: the daemon's check {}, the relay's first frame (sequence {}) reads checksum fnv1a64={read:016x}, the daemon printed {}",
                if pass { "PASS" } else { "FAIL" },
                if line.contains("N14 PASS") { "passed" } else { "failed" },
                first.sequence,
                printed.map_or("none".to_owned(), |c| format!("{c:016x}"))
            );
            if !pass {
                failed.push(line);
            }
        }
        assert!(failed.is_empty(), "{failed:?}");
    }

    /// One stream of `count` frames at `w`x`h` with the relay's settings
    /// `options`.
    fn stream_with(
        daemon: &Daemon,
        device: &UdmabufDevice,
        (w, h): (u16, u16),
        options: &str,
        count: usize,
    ) {
        let mut relay = connect(daemon);
        let mut open = open(w, h);
        open.options = StreamOptions::new(options.into()).unwrap();
        let opened = relay.open_stream(open).unwrap();
        let _ring = Ring::load(&mut relay, opened, device);
        relay.start().unwrap();
        for _ in 0..count {
            let frame = frame(&mut relay);
            relay.release(frame.slot).unwrap();
        }
        relay.stop().unwrap();
        relay.close().unwrap();
    }

    /// Settings (TREATMENT.md 4.6), every row of its table in the fake
    /// pipeline: a machine file with one mistake of each kind, relay options
    /// with a manual exposure the sensor does not allow, then the machine
    /// file not TOML, then over 64 KiB, then gone, then relay options that
    /// are not TOML. Each gives its journal note, the good keys and the last
    /// good file hold, and every stream delivers its frames.
    #[test]
    fn settings_mistakes_give_notes_and_the_stream_starts() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let config = super::run_dir().join(format!("s8-cfg-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&config).unwrap();
        let file = config.join("config.toml");
        std::fs::write(
            &file,
            "# Mistakes, one of each kind.\nbrightness = 9\ncontrst = 1\ntemporal = \"yes\"\n\
             look = \"p1\"\nstyle.name = \"x\"\nflicker = \"60\"\n[camera]\ndetail = \"sharp\"\n",
        )
        .unwrap();
        std::fs::write(config.join("settings.yaml"), "ev_comp: 1.0\n").unwrap();
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
        let device = udmabuf_device();
        let daemon = start(
            "s8-set",
            &["--config-dir", config.to_str().unwrap(), "--data-dir", data],
        );
        const FRAMES: usize = 30;
        let mut streams = 0;
        let mut run = |options: &str| {
            stream_with(&daemon, &device, (1280, 720), options, FRAMES);
            streams += 1;
        };

        run("exposure = \"manual\"\nexposure-us = 66600\n");
        let mut seen = vec![
            daemon.expect_line(&["settings.yaml is not read; put its keys in config.toml"]),
            daemon.expect_line(&["config.toml:2: brightness = 9 is not a number from -2 to 2"]),
            daemon.expect_line(&["config.toml:3: unknown key \"contrst\""]),
            daemon.expect_line(&["config.toml:4: temporal = \"yes\" is not true or false"]),
            daemon.expect_line(&["config.toml:5: \"look\" is read by the libcamera stack only"]),
            daemon.expect_line(&["config.toml:6: dotted key style.name ignored"]),
            daemon.expect_line(&["config.toml:8: table [camera] ignored"]),
            daemon.expect_line(&["does not allow this manual exposure", "exposure auto"]),
            daemon.expect_line(&[
                "settings: ",
                "temporal = true (shipped)",
                "flicker = \"60\" (machine)",
            ]),
            daemon.expect_line(&["settings read but not applied yet: none"]),
        ];
        // Not TOML: the last good machine file holds.
        std::fs::write(&file, "brightness = 0.5\nflicker = 60hz\n").unwrap();
        run("");
        seen.push(daemon.expect_line(&["config.toml: not valid TOML at line 2, column"]));
        seen.push(daemon.expect_line(&["settings: ", "flicker = \"60\" (machine)"]));
        // Over 64 KiB: the same.
        std::fs::write(&file, "#\n".repeat(40 * 1024)).unwrap();
        run("");
        seen.push(daemon.expect_line(&["config.toml: not read (over 64 KiB)"]));
        seen.push(daemon.expect_line(&["settings: ", "flicker = \"60\" (machine)"]));
        // Gone: the level is empty, with no note; the shipped value holds.
        std::fs::remove_file(&file).unwrap();
        run("");
        seen.push(daemon.expect_line(&["settings: ", "flicker = \"auto\" (shipped)"]));
        // Relay options that are not TOML: a relay bug, noted; no refusal.
        run("{\"x\":1}");
        seen.push(daemon.expect_line(&["not valid TOML", "a relay bug"]));
        for line in &seen {
            eprintln!("S8 {line}");
        }
        eprintln!(
            "S8 PASS {} notes, {streams} streams of {FRAMES} frames each",
            seen.len()
        );
    }

    /// A running stream, its frames released as they come, the mean luma
    /// of each kept by sequence, the daemon's lines read between frames.
    struct Running<'a> {
        daemon: &'a Daemon,
        relay: FakeRelay,
        ring: Ring,
        opened: StreamOpened,
        means: Vec<(u64, f64)>,
        /// The mean Cb and Cr of each frame (every other row of the NV12
        /// chroma plane), by sequence.
        chroma: Vec<(u64, [f64; 2])>,
        /// Every daemon line `Running::until` read.
        log: Vec<String>,
    }

    impl Running<'_> {
        /// One frame: its sequence after the last, its mean luma (every
        /// other row and column of the Y plane) and chroma kept, then
        /// released.
        fn frame(&mut self) {
            let frame = frame(&mut self.relay);
            if let Some(&(last, _)) = self.means.last() {
                assert!(
                    frame.sequence > last,
                    "sequence {} after {last}",
                    frame.sequence
                );
            }
            let mean = self.ring.mean(frame.slot, &self.opened);
            self.means.push((frame.sequence, mean));
            if let Some(uv) = self.opened.layout.planes().get(1) {
                let bytes = self.ring.read(frame.slot);
                let size = self.opened.layout.size();
                let (w, h) = (usize::from(size.width()), usize::from(size.height()));
                let mut sums = [0u64; 2];
                let mut pairs = 0u64;
                for row in (0..h / 2).step_by(2) {
                    let at = uv.offset as usize + row * uv.stride as usize;
                    for [cb, cr] in bytes[at..at + w].as_chunks::<2>().0 {
                        sums[0] += u64::from(*cb);
                        sums[1] += u64::from(*cr);
                        pairs += 1;
                    }
                }
                let mean = sums.map(|s| s as f64 / pairs.max(1) as f64);
                self.chroma.push((frame.sequence, mean));
            }
            self.relay.release(frame.slot).unwrap();
        }

        /// The mean (Cb, Cr) of the last frame before `first` and of the
        /// first frame from it.
        fn chroma_around(&self, first: u64) -> ([f64; 2], [f64; 2]) {
            let before = self.chroma.iter().rev().find(|(seq, _)| *seq < first);
            let after = self.chroma.iter().find(|(seq, _)| *seq >= first);
            let (Some(&(_, before)), Some(&(_, after))) = (before, after) else {
                panic!("no frame around {first}");
            };
            (before, after)
        }

        /// Frames until a daemon line holds every one of `parts`, at most
        /// `limit` of them; every line read, that one last.
        fn until(&mut self, parts: &[&str], limit: usize) -> Vec<String> {
            let mut lines = Vec::new();
            for _ in 0..limit {
                self.frame();
                while let Ok(line) = self.daemon.lines.try_recv() {
                    let done = parts.iter().all(|part| line.contains(part));
                    self.log.push(line.clone());
                    lines.push(line);
                    if done {
                        return lines;
                    }
                }
            }
            panic!("no line with {parts:?} within {limit} frames: {lines:?}");
        }

        /// A reload in force: the reload line (stream 1, at the frame the
        /// in-force line names), the in-force line on the next frame
        /// submitted or the one after, and the luma of the first frame
        /// with the new tuning against the frame before it. Returns the
        /// change of the mean luma.
        fn reloaded(&mut self, what: &str) -> f64 {
            self.reloaded_at(what).0
        }

        /// [`Running::reloaded`], and the first frame with the new tuning.
        fn reloaded_at(&mut self, what: &str) -> (f64, u64) {
            let lines = self.until(&["camera stream 1: settings reloaded at frame", what], 60);
            let reload = lines.last().unwrap().clone();
            let lines = self.until(&["settings reload of frame", "in force from frame"], 30);
            let in_force = lines.last().unwrap().clone();
            let at = value_after(&in_force, "reload of frame").unwrap() as u64;
            let first = value_after(&in_force, "in force from frame").unwrap() as u64;
            assert!(
                reload.contains(&format!("at frame {at}:")),
                "{reload} / {in_force}"
            );
            // Counted in frames submitted (PARITY C.3: "the next frame
            // submitted"; C.6: "the Tuning of frame n+1 or n+2"): a frame
            // dropped before the GPU has no tuning. At most one frame
            // delivered with the old tuning after the reload's frame.
            // Delivered is submitted only when no output of the stream was
            // skipped after its GPU submit: a "GPU busy" skip is a waiting
            // frame dropped before the GPU (frame.rs `submit`, `drop_busy`),
            // so the test asks "no free slot 0, socket full 0" on the
            // stream's end line ([`reload_stream_end`]). The gap in capture
            // sequences is bounded only by the luma check below (`a - b <=
            // 3`, left as it is).
            for _ in 0..30 {
                if self.means.last().is_some_and(|&(seq, _)| seq >= first) {
                    break;
                }
                self.frame();
            }
            let old: Vec<u64> = self
                .means
                .iter()
                .map(|&(seq, _)| seq)
                .filter(|seq| (at + 1..first).contains(seq))
                .collect();
            assert!(
                first > at && old.len() <= 1,
                "the new tuning after {} frames submitted with the old one {old:?} \
                 (sequences {}..{first}): {in_force}",
                old.len(),
                at + 1
            );
            for _ in 0..4 {
                self.frame();
            }
            let before = self.means.iter().rev().find(|(seq, _)| *seq < first);
            let after = self.means.iter().find(|(seq, _)| *seq >= first);
            let (Some(&(b, before)), Some(&(a, after))) = (before, after) else {
                panic!("no frame around {first}: {:?}", self.means);
            };
            assert!(a - b <= 3, "frames {b} and {a} around {first}");
            eprintln!("C6 {reload} / {in_force} / luma {before:.2} at {b}, {after:.2} at {a}");
            (after - before, first)
        }

        /// A live rebuild in force (TREATMENT.md step 12): `what` changed
        /// and a pass built beside the running one (stream 1), then that
        /// pass running from a frame boundary, its first frame neither
        /// black nor a blend with the old pass's (within 2 codes of the
        /// next frame's mean luma, over half of the frame before it), and
        /// no frame lost around it. Returns the two lines.
        fn rebuilt(&mut self, what: &str) -> (String, String) {
            let lines = self.until(
                &[
                    &format!("camera stream 1: {what} changed: the "),
                    "built beside the running pass",
                ],
                60,
            );
            let built = lines.last().unwrap().clone();
            let lines = self.until(&["the rebuilt pass (", "runs from frame"], 30);
            let running = lines.last().unwrap().clone();
            let first = value_after(&running, "runs from frame").unwrap() as u64;
            for _ in 0..4 {
                self.frame();
            }
            let luma = |sequence: u64| {
                self.means
                    .iter()
                    .find(|(s, _)| *s == sequence)
                    .map(|&(_, mean)| mean)
            };
            // Red when a frame is dropped around the takeover (alone:
            // frame 52 dropped "the GPU is behind" just after the
            // pass ran from frame 51). The cause is NOT established: a busy
            // GPU, or the new pass's first frame (its GPU time is not
            // measured). Left red.
            let (Some(old), Some(new), Some(next)) =
                (luma(first - 1), luma(first), luma(first + 1))
            else {
                panic!("no frames around {first}: {:?}", self.means);
            };
            assert!(
                new > 0.5 * old && (new - next).abs() <= 2.0,
                "{what}: mean luma {old:.2} before the pass of frame {first}, {new:.2} on its \
                 first frame, {next:.2} on the next"
            );
            eprintln!("C6 {built} / {running} / luma {old:.2}, {new:.2}, {next:.2}");
            (built, running)
        }
    }

    /// The end line of a stream whose reloads [`Running::reloaded_at`]
    /// judged (read after its Stop): no output skipped after a GPU submit
    /// ("no free slot 0, socket full 0"), so every frame submitted was
    /// delivered and the reload lag counted in frames delivered is the
    /// lag in frames submitted; a missing sequence is a frame dropped
    /// before the GPU ("GPU busy"), which gets no tuning.
    fn reload_stream_end(daemon: &Daemon) -> String {
        let end = daemon.expect_line(&["camera stream fake:steady ", "outputs skipped (GPU busy "]);
        assert!(
            end.contains(", no free slot 0, socket full 0)"),
            "a frame submitted with no output delivered: the reload lag counted in frames \
             delivered is not the lag in frames submitted: {end}"
        );
        end
    }

    /// Live reload (PARITY C.6), on one `fake:steady` stream that never
    /// stops: the machine's config.toml written (gamma 1 over the shipped
    /// 2.2), then the relay's SetOptions (gamma 1.8 over it), each in the
    /// tuning of the frame after the reload's frame or the one after that,
    /// with a luma jump between those two frames; then a comment edited
    /// (nothing applied), a rebuild-class key the running pass runs
    /// already (`detail` under the full pipeline: nothing built),
    /// `matrix` (the calibration class, in force the same way), and the
    /// rebuild class live: `temporal`, then the machine's sensor file's
    /// `black-level`, `noise-k` and `quad-ema`, each a pass rebuilt while
    /// the stream runs, the GPU memory back to level at its end.
    #[test]
    fn settings_reload_while_the_stream_runs() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let config = super::run_dir().join(format!("c6-cfg-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(config.join("sensors")).unwrap();
        let file = config.join("config.toml");
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
        let device = udmabuf_device();
        let daemon = start(
            "c6-live",
            &["--config-dir", config.to_str().unwrap(), "--data-dir", data],
        );
        let mut relay = connect(&daemon);
        let opened = relay.open_stream(open(1280, 720)).unwrap();
        let ring = Ring::load(&mut relay, opened, &device);
        relay.start().unwrap();
        let mut live = Running {
            daemon: &daemon,
            relay,
            ring,
            opened,
            means: Vec::new(),
            chroma: Vec::new(),
            log: Vec::new(),
        };
        live.until(&["not applied yet"], 30);
        for _ in 0..20 {
            live.frame();
        }

        // The machine's file: the per-frame and look keys.
        std::fs::write(&file, "gamma = 1\n").unwrap();
        let machine = live.reloaded("the per-frame and look keys");
        // The relay's SetOptions, over the machine's file.
        live.relay
            .set_options(
                CameraId::new("ov08x40").unwrap(),
                StreamOptions::new("gamma = 1.8\n".into()).unwrap(),
            )
            .unwrap();
        let user = live.reloaded("the per-frame and look keys");
        assert!(
            machine.abs() > 4.0 && user.abs() > 4.0,
            "luma jumps {machine:.2} and {user:.2}"
        );

        // A comment: read again, nothing applied.
        std::fs::write(&file, "# A comment.\ngamma = 1 # the same\n").unwrap();
        let lines = live.until(
            &["camera stream 1: settings read again, nothing changed"],
            60,
        );
        assert!(
            !lines.iter().any(|line| line.contains("settings reloaded")),
            "{lines:?}"
        );
        // The rebuild class, a structure the running pass runs already
        // (`detail` is the light path's): nothing staged, nothing built.
        std::fs::write(&file, "gamma = 1\ndetail = \"sharp\"\n").unwrap();
        let lines = live.until(
            &["camera stream 1: detail changed; the running pass runs it already"],
            60,
        );
        assert!(
            !lines
                .iter()
                .any(|line| line.contains("settings reloaded") || line.contains("built beside")),
            "{lines:?}"
        );
        // The calibration class: the matrices' strength.
        std::fs::write(&file, "gamma = 1\ndetail = \"sharp\"\nmatrix = 1\n").unwrap();
        live.reloaded("the colour data and matrix");

        // The rebuild class live (TREATMENT.md step 12): `temporal` (S6 off
        // on the full pipeline), then the machine's sensor file's levels,
        // each a pass built beside the running one, in force at a frame
        // boundary.
        let base = "gamma = 1\ndetail = \"sharp\"\nmatrix = 1\n";
        std::fs::write(&file, format!("{base}temporal = false\n")).unwrap();
        let (built, _) = live.rebuilt("temporal");
        assert!(built.contains("temporal off: the full pipeline"), "{built}");
        // One key more at each write: the others keep their value.
        let sensor = config.join("sensors").join("ov08x40.toml");
        let mut text = String::new();
        for (line, what) in [
            // Over the 12.4 plane's 63 DN floor: a level under it keeps
            // the shipped one (a note, nothing built).
            ("black-level = [70, 70, 70, 70]\n", "black-level"),
            ("noise-k = 3.5\n", "noise-*"),
            ("quad-ema = 0.5\n", "quad-*"),
        ] {
            text.push_str(line);
            std::fs::write(&sensor, &text).unwrap();
            live.rebuilt(what);
        }

        let Running {
            mut relay, means, ..
        } = live;
        relay.stop().unwrap();
        relay.close().unwrap();
        let end = reload_stream_end(&daemon);
        eprintln!("C6 {end}");
        let rebuilds = daemon.expect_line(&["live rebuilds "]);
        assert!(
            rebuilds.contains(" 4 built, 0 failed") && rebuilds.contains(": back to level"),
            "{rebuilds}"
        );
        eprintln!("C6 {rebuilds}");
        eprintln!(
            "C6 PASS one stream, {} frames from sequence {} to {}",
            means.len(),
            means[0].0,
            means[means.len() - 1].0
        );
    }

    /// A preset reaches the live picture, at each level that can
    /// hold one, on one `fake:steady` stream that never stops (stream 1
    /// throughout; the machine's `presets/` folder is a temporary one, as
    /// the user's `presets/` folder is for the relay that reads it). The
    /// machine's `config.toml` picks the preset `night` (`gamma = 1`): the
    /// reload moves the luma. The preset file then breaks: its last good
    /// read holds, nothing is applied. The relay's SetOptions then picks
    /// the user's own preset `mine` (`gamma = 1.8`, sent with it) over the
    /// machine's pick: the luma moves again; and `preset = "none"` in the
    /// user's level takes both away (the shipped gamma is back).
    #[test]
    fn a_user_preset_reaches_the_live_stream() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let config = super::run_dir().join(format!("p125-cfg-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(config.join("presets")).unwrap();
        let file = config.join("config.toml");
        let night = config.join("presets").join("night.toml");
        std::fs::write(&night, "gamma = 1\n").unwrap();
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
        let device = udmabuf_device();
        let daemon = start(
            "p125-live",
            &["--config-dir", config.to_str().unwrap(), "--data-dir", data],
        );
        let mut relay = connect(&daemon);
        let opened = relay.open_stream(open(1280, 720)).unwrap();
        let ring = Ring::load(&mut relay, opened, &device);
        relay.start().unwrap();
        let mut live = Running {
            daemon: &daemon,
            relay,
            ring,
            opened,
            means: Vec::new(),
            chroma: Vec::new(),
            log: Vec::new(),
        };
        live.until(&["not applied yet"], 30);
        for _ in 0..20 {
            live.frame();
        }

        // The machine's file picks the preset: its gamma is in force.
        std::fs::write(&file, "preset = \"night\"\n").unwrap();
        let machine = live.reloaded("the per-frame and look keys");
        assert!(
            machine.abs() > 4.0,
            "the machine's preset: luma {machine:.2}"
        );

        // The preset file broken: the last good read holds. Written aside
        // and renamed, so that no read sees it half written (an empty file
        // is a good preset).
        let aside = config.join("presets").join("night.new");
        std::fs::write(&aside, "gamma = [\n").unwrap();
        std::fs::rename(&aside, &night).unwrap();
        let lines = live.until(
            &["camera stream 1: settings read again, nothing changed"],
            60,
        );
        assert!(
            !lines.iter().any(|line| line.contains("settings reloaded")),
            "{lines:?}"
        );

        // The user's own preset, sent with the user's pick over the
        // machine's.
        let options = StreamOptions::new("preset = \"mine\"\n".into())
            .unwrap()
            .with_preset(Some(
                UserPreset::new("mine", "gamma = 1.8\n".into()).unwrap(),
            ));
        live.relay
            .set_options(CameraId::new("ov08x40").unwrap(), options)
            .unwrap();
        let user = live.reloaded("the per-frame and look keys");
        assert!(user.abs() > 4.0, "the user's preset: luma {user:.2}");

        // `none` in the user's level: no preset at all.
        live.relay
            .set_options(
                CameraId::new("ov08x40").unwrap(),
                StreamOptions::new("preset = \"none\"\n".into()).unwrap(),
            )
            .unwrap();
        let none = live.reloaded("the per-frame and look keys");
        eprintln!("P125 luma moves {machine:.2}, {user:.2}, {none:.2}");
        // The shipped gamma (2.2) is back: the move goes the way of the
        // user's (1 to 1.8, then 1.8 to 2.2) and against the machine's
        // (2.2 to 1); not `night` again (1.8 to 1, the machine's way), not
        // `mine` still (no move: `reloaded` asks for one). The three moves
        // bring the picture back to where it started.
        assert!(
            user * machine < 0.0 && none * machine < 0.0,
            "the moves {machine:.2}, {user:.2}, {none:.2}: no preset goes the user's way"
        );
        assert!(
            (machine + user + none).abs() < 2.0,
            "the moves {machine:.2}, {user:.2}, {none:.2} do not bring the shipped luma back"
        );

        let Running { mut relay, .. } = live;
        relay.stop().unwrap();
        relay.close().unwrap();
        reload_stream_end(&daemon);
        eprintln!("P125 PASS the machine's, the user's and no preset, on one stream");
    }

    /// Lots L6 and L10 live, on one `fake:steady` stream that never stops
    /// (stream 1 throughout): the machine's config.toml gets `temperature`
    /// and `hue`, then the relay's SetOptions (the user's file) adds
    /// `digital-gain = "unity"`, `highlights = "off"` and `even-light =
    /// "off"`. Each is in the tuning of the frame after the reload's frame
    /// or the one after that (`Running::reloaded`); the warm cast moves
    /// the chroma between those two frames, and the sensor's digital gain
    /// is written (code 1024) with the analogue gain that keeps the
    /// picture's level.
    #[test]
    fn the_3a_and_sensor_keys_reload_while_the_stream_runs() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let config = super::run_dir().join(format!("l6-cfg-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&config).unwrap();
        let file = config.join("config.toml");
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
        let device = udmabuf_device();
        let daemon = start(
            "l6-live",
            &["--config-dir", config.to_str().unwrap(), "--data-dir", data],
        );
        let mut relay = connect(&daemon);
        let opened = relay.open_stream(open(1280, 720)).unwrap();
        let ring = Ring::load(&mut relay, opened, &device);
        relay.start().unwrap();
        let mut live = Running {
            daemon: &daemon,
            relay,
            ring,
            opened,
            means: Vec::new(),
            chroma: Vec::new(),
            log: Vec::new(),
        };
        live.until(&["not applied yet"], 30);
        for _ in 0..30 {
            live.frame();
        }

        // Warmer and turned: Cr up, Cb down on the next frames.
        std::fs::write(&file, "temperature = 0.8\nhue = 20\n").unwrap();
        let (luma, first) = live.reloaded_at("the per-frame and look keys");
        let (before, after) = live.chroma_around(first);
        eprintln!("L6 temperature 0.8, hue 20: Cb/Cr {before:.2?} -> {after:.2?}, luma {luma:.2}");
        assert!(
            after[1] - before[1] > 1.0 && before[0] - after[0] > 1.0,
            "Cb/Cr {before:?} -> {after:?}"
        );

        // The user's file through the relay: the sensor's digital gain.
        for _ in 0..10 {
            live.frame();
        }
        let was = live.means.last().unwrap().1;
        live.relay
            .set_options(
                CameraId::new("ov08x40").unwrap(),
                StreamOptions::new(
                    "digital-gain = \"unity\"\nhighlights = \"off\"\neven-light = \"off\"\n".into(),
                )
                .unwrap(),
            )
            .unwrap();
        let luma = live.reloaded("the per-frame and look keys");
        let written = "sensor digital gain written: code 1024";
        let line = match live.log.iter().find(|line| line.contains(written)) {
            Some(line) => line.clone(),
            None => live.until(&[written], 30).pop().unwrap(),
        };
        eprintln!("L10 digital-gain unity: luma {luma:.2}; {line}");
        // The analogue gain took over: a few frames on, the level is the
        // one before (within the exposure loop's own steps).
        for _ in 0..8 {
            live.frame();
        }
        let now = live.means.last().unwrap().1;
        eprintln!("L10 luma {was:.2} -> {now:.2}");
        assert!((now - was).abs() < 6.0, "luma {was:.2} -> {now:.2}");

        let Running {
            mut relay, means, ..
        } = live;
        relay.stop().unwrap();
        relay.close().unwrap();
        let end = reload_stream_end(&daemon);
        eprintln!("L6 {end}");
        eprintln!(
            "L6 PASS one stream, {} frames from sequence {} to {}",
            means.len(),
            means[0].0,
            means[means.len() - 1].0
        );
    }

    /// The luma of an NV12 frame, full range: w × h, the pixels at Y ≥ 250
    /// and at the top code (limited 235, full 255), the 98th percentile and
    /// the largest value.
    struct Luma {
        pixels: usize,
        at_250: usize,
        at_255: usize,
        p98: f64,
        max: f64,
    }

    impl Ring {
        /// The mean code of the Y plane of `slot` as a consumer reads it,
        /// over every other row and column.
        fn mean(&self, slot: SlotId, opened: &StreamOpened) -> f64 {
            let bytes = self.read(slot);
            let size = opened.layout.size();
            let (w, h) = (usize::from(size.width()), usize::from(size.height()));
            let plane = opened.layout.planes()[0];
            let (mut sum, mut count) = (0u64, 0u64);
            for row in (0..h).step_by(2) {
                let at = plane.offset as usize + row * plane.stride as usize;
                for &y in bytes[at..at + w].iter().step_by(2) {
                    sum += u64::from(y);
                    count += 1;
                }
            }
            sum as f64 / count as f64
        }

        /// The Y plane of `slot` as a consumer reads it, from BT.709
        /// limited range (16..=235) to full range (0..=255).
        fn luma(&self, slot: SlotId, opened: &StreamOpened) -> Luma {
            let bytes = self.read(slot);
            let size = opened.layout.size();
            let (w, h) = (usize::from(size.width()), usize::from(size.height()));
            let plane = opened.layout.planes()[0];
            let mut full: Vec<f64> = Vec::with_capacity(w * h);
            for row in 0..h {
                let at = plane.offset as usize + row * plane.stride as usize;
                full.extend(
                    bytes[at..at + w]
                        .iter()
                        .map(|&y| (f64::from(y) - 16.0) * 255.0 / 219.0),
                );
            }
            let at_250 = full.iter().filter(|&&y| y >= 250.0).count();
            let at_255 = full.iter().filter(|&&y| y >= 255.0).count();
            full.sort_by(f64::total_cmp);
            Luma {
                pixels: full.len(),
                at_250,
                at_255,
                p98: full[full.len() * 98 / 100],
                max: full[full.len() - 1],
            }
        }
    }

    /// One stream of `count` frames at 1280x720 with the relay's settings
    /// `options`; the luma of its last frame.
    fn stream_luma(daemon: &Daemon, device: &UdmabufDevice, options: &str, count: usize) -> Luma {
        let mut relay = connect(daemon);
        let mut open = open(1280, 720);
        open.options = StreamOptions::new(options.into()).unwrap();
        let opened = relay.open_stream(open).unwrap();
        let ring = Ring::load(&mut relay, opened, device);
        relay.start().unwrap();
        for _ in 1..count {
            let frame = frame(&mut relay);
            relay.release(frame.slot).unwrap();
        }
        let last = frame(&mut relay);
        let luma = ring.luma(last.slot, &opened);
        relay.release(last.slot).unwrap();
        relay.stop().unwrap();
        relay.close().unwrap();
        luma
    }

    /// One stream of the K2 proof: the numbers of its `LOOK` line and of
    /// its last frame's luma.
    struct LookRun {
        name: &'static str,
        target: f64,
        error_ev: f64,
        metered: f64,
        digital: f64,
        raw_clipped: f64,
        exposure_step: f64,
        lift_step: f64,
        at_250: f64,
        at_255: f64,
    }

    /// The shipped look: brightness 0.75 from the shipped
    /// `config.toml` (the repository's `data/`, an empty machine folder of
    /// the test's own), on `fake:wall` (three patches at reflectance 2.2,
    /// 3.5 % of the picture, over the 0.1..0.9 scene), or the scenario
    /// `HYPRNUX_CAMERA_LOOK_SCENARIO` names (`fake:lamp`: the patches at
    /// 4.0). The daemon's `LOOK` line and the luma of each stream's last
    /// frame:
    /// - auto at 0.75: the metered mid-tones, through the frame's lift and
    ///   look, within 0.1 EV of 0.18 · 2^0.75 of white; the bright patches
    ///   not clipped: at most `CLIP_SHARE` of the raw quads clipped, under
    ///   0.5 % of the output's pixels at the top code, and on `fake:wall`
    ///   under 0.5 % at Y ≥ 250 (full range); after the first 60 fed
    ///   frames, no exposure or lift step over 0.1 EV; no digital gain
    ///   (within 0.05 EV: the gain's own fine steps);
    /// - `brightness = 0` from the relay: the plain metered picture, within
    ///   0.1 EV of 0.18 of white, no digital gain;
    /// - lock and manual exposure: the brightness is the digital gain,
    ///   2^0.75 at 0.75 and 1 at 0; under manual, the metered output of
    ///   0.75 over 0's is 2^0.75 within 0.05 EV.
    #[test]
    fn default_look_on_a_bright_zone() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let scenario =
            std::env::var("HYPRNUX_CAMERA_LOOK_SCENARIO").unwrap_or_else(|_| "wall".to_owned());
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let config = super::run_dir().join(format!("s9-cfg-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&config).unwrap();
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
        let device = udmabuf_device();
        let pipeline = format!("fake:{scenario}");
        let daemon = start_with(
            "s9-look",
            &pipeline,
            &["--config-dir", config.to_str().unwrap(), "--data-dir", data],
        );
        const AUTO: usize = 240;
        const HELD: usize = 90;
        const MANUAL: &str = "exposure = \"manual\"\nexposure-us = 10000\ngain = 1\n";
        const LOCK: &str = "exposure = \"lock\"\n";
        let runs: [(&str, String, usize); 6] = [
            ("auto 0.75", String::new(), AUTO),
            ("lock 0.75", LOCK.to_owned(), HELD),
            ("auto 0", "brightness = 0\n".to_owned(), AUTO),
            ("lock 0", format!("{LOCK}brightness = 0\n"), HELD),
            ("manual 0.75", MANUAL.to_owned(), HELD),
            ("manual 0", format!("{MANUAL}brightness = 0\n"), HELD),
        ];
        let mut seen = Vec::new();
        for (name, options, count) in runs {
            let luma = stream_luma(&daemon, &device, &options, count);
            let line = daemon.expect_line(&["LOOK "]);
            let number = |word: &str| value_after(&line, word).unwrap_or(f64::NAN);
            let share = |n: usize| n as f64 / luma.pixels as f64;
            eprintln!(
                "K2 {scenario} {name}: {line}; last frame luma (full range): {:.4} % of {} pixels at Y >= 250, {:.4} % at 255, p98 {:.1}, max {:.1}",
                100.0 * share(luma.at_250),
                luma.pixels,
                100.0 * share(luma.at_255),
                luma.p98,
                luma.max
            );
            seen.push(LookRun {
                name,
                target: number("target_share="),
                error_ev: number("error_ev="),
                metered: number("metered_share="),
                digital: number("digital="),
                raw_clipped: number("raw_clipped_max="),
                exposure_step: number("exposure_step_ev="),
                lift_step: number("lift_step_ev="),
                at_250: share(luma.at_250),
                at_255: share(luma.at_255),
            });
        }
        let at = |name: &str| seen.iter().find(|s| s.name == name).unwrap();
        let near = |a: f64, b: f64, by: f64| (a - b).abs() <= by;
        let no_gain = |run: &LookRun| run.digital.log2().abs() <= 0.05;
        let lift = 0.75_f64.exp2();
        let mut failed = Vec::new();
        let mut check = |what: &str, ok: bool| {
            if !ok {
                failed.push(what.to_owned());
            }
        };
        let auto = at("auto 0.75");
        check(
            "auto 0.75 target",
            near(auto.target, 0.18 * lift, 5e-4) && auto.error_ev.abs() <= 0.1,
        );
        check(
            "auto 0.75 not clipped",
            auto.raw_clipped <= hyprnux_camera_stack_aaa::ae::CLIP_SHARE
                && auto.at_255 < 0.005
                && (scenario != "wall" || auto.at_250 < 0.005),
        );
        check(
            "auto 0.75 settled",
            auto.exposure_step <= 0.1 && auto.lift_step <= 0.1,
        );
        check("auto 0.75 no digital gain", no_gain(auto));
        let plain = at("auto 0");
        check(
            "auto 0 plain",
            near(plain.target, 0.18, 5e-4) && plain.error_ev.abs() <= 0.1 && no_gain(plain),
        );
        for name in ["lock 0.75", "manual 0.75"] {
            check(name, near(at(name).digital, lift, 2e-3));
        }
        for name in ["lock 0", "manual 0"] {
            check(name, near(at(name).digital, 1.0, 1e-3));
        }
        let gain_ev = (at("manual 0.75").metered / at("manual 0").metered).log2();
        check("manual gain", near(gain_ev, 0.75, 0.05));
        eprintln!(
            "K2 {} {scenario}: manual 0.75 over manual 0 metered {gain_ev:+.3} EV; failed {failed:?}",
            if failed.is_empty() { "PASS" } else { "FAIL" }
        );
        assert!(failed.is_empty(), "{failed:?}");
    }

    /// One stream of `count` frames at 1280x720 with the relay's settings
    /// `options`: the controls the last frame says it was taken with, and
    /// the mean of its luma.
    fn last_controls_and_mean(
        daemon: &Daemon,
        device: &UdmabufDevice,
        options: &str,
        count: usize,
    ) -> (Controls, f64) {
        let mut relay = connect(daemon);
        let mut open = open(1280, 720);
        open.options = StreamOptions::new(options.into()).unwrap();
        let opened = relay.open_stream(open).unwrap();
        let ring = Ring::load(&mut relay, opened, device);
        relay.start().unwrap();
        for _ in 1..count {
            let frame = frame(&mut relay);
            relay.release(frame.slot).unwrap();
        }
        let last = frame(&mut relay);
        let controls = (
            last.exposure_ns,
            last.gain_milli.get(),
            last.duration_ns.get(),
        );
        let mean = ring.mean(last.slot, &opened);
        relay.release(last.slot).unwrap();
        relay.stop().unwrap();
        relay.close().unwrap();
        (controls, mean)
    }

    /// `exposure-us` and `gain` each change the picture, one at a
    /// time, under `exposure = "manual"` on `fake:steady` (brightness 0:
    /// no lift of the look in the way). The shipped values (10 ms, gain 1)
    /// give a base; 20 ms alone makes the frame say a longer exposure,
    /// its gain unchanged, and its luma brighter; gain 2 alone makes it
    /// say a higher gain, its exposure unchanged, and its luma brighter.
    /// Neither value is the shipped one, so a daemon that stopped reading
    /// a key would fall back to the shipped value and fail here.
    #[test]
    fn manual_exposure_us_and_gain_change_the_picture() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let config = super::run_dir().join(format!("m239-cfg-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&config).unwrap();
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
        let device = udmabuf_device();
        let daemon = start(
            "m239-man",
            &["--config-dir", config.to_str().unwrap(), "--data-dir", data],
        );
        const HELD: usize = 90;
        let manual = |us: u32, gain: u32| {
            format!("exposure = \"manual\"\nexposure-us = {us}\ngain = {gain}\nbrightness = 0\n")
        };
        let (shipped, shipped_mean) =
            last_controls_and_mean(&daemon, &device, &manual(10000, 1), HELD);
        let (longer, longer_mean) =
            last_controls_and_mean(&daemon, &device, &manual(20000, 1), HELD);
        let (higher, higher_mean) =
            last_controls_and_mean(&daemon, &device, &manual(10000, 2), HELD);
        eprintln!(
            "M239 controls (exposure ns, gain, duration ns) and luma mean: shipped {shipped:?} \
             {shipped_mean:.2}, exposure-us 20000 {longer:?} {longer_mean:.2}, gain 2 {higher:?} \
             {higher_mean:.2}"
        );
        assert!(
            longer.0 > shipped.0 && longer.1 == shipped.1,
            "exposure-us 20000: {longer:?} against {shipped:?}"
        );
        assert!(
            longer_mean > shipped_mean + 1.0,
            "exposure-us 20000: luma {longer_mean:.2} against {shipped_mean:.2}"
        );
        assert!(
            higher.1 > shipped.1 && higher.0 == shipped.0,
            "gain 2: {higher:?} against {shipped:?}"
        );
        assert!(
            higher_mean > shipped_mean + 1.0,
            "gain 2: luma {higher_mean:.2} against {shipped_mean:.2}"
        );
    }

    /// One stream of `count` frames at `w`x`h` with the relay's settings
    /// `options`: each frame's checksum, in order.
    fn stream_sums(
        daemon: &Daemon,
        device: &UdmabufDevice,
        size: (u16, u16),
        options: &str,
        count: usize,
    ) -> Vec<u64> {
        stream_frames(daemon, device, size, options, count)
            .into_iter()
            .map(|(sum, _, _)| sum)
            .collect()
    }

    /// The controls a FrameReady says its frame was taken with: exposure
    /// (ns), total gain (thousandths) and frame duration (ns).
    type Controls = (u64, u32, u64);

    /// [`stream_sums`], each checksum with its frame's controls and the
    /// outputs skipped before it.
    fn stream_frames(
        daemon: &Daemon,
        device: &UdmabufDevice,
        (w, h): (u16, u16),
        options: &str,
        count: usize,
    ) -> Vec<(u64, Controls, u32)> {
        let mut relay = connect(daemon);
        let mut open = open(w, h);
        open.options = StreamOptions::new(options.into()).unwrap();
        let opened = relay.open_stream(open).unwrap();
        let ring = Ring::load(&mut relay, opened, device);
        relay.start().unwrap();
        let mut frames = Vec::with_capacity(count);
        for _ in 0..count {
            let frame = frame(&mut relay);
            let controls = (
                frame.exposure_ns,
                frame.gain_milli.get(),
                frame.duration_ns.get(),
            );
            frames.push((
                ring.checksum(frame.slot, &opened),
                controls,
                frame.outputs_skipped,
            ));
            relay.release(frame.slot).unwrap();
        }
        relay.stop().unwrap();
        relay.close().unwrap();
        frames
    }

    /// A stream's frames cut where their controls change: each run's
    /// controls and checksums, in order.
    fn control_runs(frames: &[(u64, Controls, u32)]) -> Vec<(Controls, Vec<u64>)> {
        let mut runs: Vec<(Controls, Vec<u64>)> = Vec::new();
        for &(sum, controls, _) in frames {
            match runs.last_mut() {
                Some((last, sums)) if *last == controls => sums.push(sum),
                _ => runs.push((controls, vec![sum])),
            }
        }
        runs
    }

    /// The light path (TREATMENT.md step 7) at the two sizes it serves:
    /// `treatment = "light"` and each `detail` and `temporal` value give
    /// other bytes than their neighbour (over a stream's first frames, the
    /// exposure loop still moving), `temporal = false` on the full pipeline
    /// too (S6 off, step 12), the journal names the path, and the stream's
    /// G5 passes. On the fake's noiseless picture the metrics do
    /// not move: the light module's own test measures them on noisy frames.
    #[test]
    fn light_path_values_change_the_picture() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        const COUNT: usize = 30;
        let device = udmabuf_device();
        let daemon = start("l8-val", &[]);
        let mut failed = Vec::new();
        // 1080p: the 4x4 block, the sensor file declaring a site pattern.
        for (w, h, reduction) in [(1280, 720, "mean3"), (1920, 1080, "block4")] {
            let size = format!("{w}x{h}");
            let mut run = |options: &str| {
                let sums = stream_sums(&daemon, &device, (w, h), options, COUNT);
                let processing = daemon.expect_line(&["processing: "]);
                let started = daemon.expect_line(&["camera stream started on"]);
                let g5 = daemon.expect_line(&["G5 ", &size]);
                eprintln!("L8 {size} {options:?}: {processing} / {g5}");
                if !g5.contains("G5 PASS") {
                    failed.push(g5);
                }
                (sums, processing, started)
            };
            let balanced = run("");
            let full_still = run("temporal = false\n");
            let auto = run("treatment = \"light\"\n");
            let natural = run("treatment = \"light\"\ndetail = \"natural\"\n");
            let smooth = run("treatment = \"light\"\ndetail = \"smooth\"\n");
            let sharp = run("treatment = \"light\"\ndetail = \"sharp\"\n");
            let still = run("treatment = \"light\"\ntemporal = false\n");
            for full in [&balanced, &full_still] {
                assert!(
                    full.1.contains("the full pipeline") && full.2.contains("front"),
                    "{full:?}"
                );
            }
            assert!(full_still.1.contains("temporal off"), "{full_still:?}");
            for light in [&auto, &natural, &smooth, &sharp, &still] {
                assert!(
                    light
                        .1
                        .contains(&format!("the light path ({reduction} reduction"))
                        && light.1.contains("rebuilds the pass while the stream runs")
                        && light.2.contains(&format!("light path ({reduction})")),
                    "{light:?}"
                );
            }
            assert!(auto.1.contains("detail natural, temporal on"), "{auto:?}");
            assert!(still.1.contains("temporal off"), "{still:?}");
            let pairs = [
                ("light / balanced", &auto, &balanced),
                ("smooth / natural", &smooth, &natural),
                ("sharp / natural", &sharp, &natural),
                ("sharp / smooth", &sharp, &smooth),
                ("temporal on / off", &auto, &still),
                ("full pipeline temporal on / off", &balanced, &full_still),
            ];
            for (name, a, b) in pairs {
                assert_ne!(a.0, b.0, "{size} {name}: the same bytes");
            }
        }
        assert!(failed.is_empty(), "{failed:?}");
        eprintln!("L8 PASS light path values at 1280x720 and 1920x1080");
    }

    /// G5 at the three sizes under `treatment = "light"`: the light path at
    /// 1280x720 and 1920x1080, the full pipeline at 3852x2176 with one
    /// note, above 1080p the full treatment (a stream the light
    /// path does not serve is never refused).
    #[test]
    fn light_path_g5_at_three_sizes() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let daemon = start("l8-g5", &[]);
        let mut lines = Vec::new();
        for (w, h) in SIZES {
            stream_with(&daemon, &device, (w, h), "treatment = \"light\"\n", 60);
            let processing = daemon.expect_line(&["processing: "]);
            let g5 = daemon.expect_line(&["G5 ", &format!("{w}x{h}")]);
            let light = (w, h) != (3852, 2176);
            assert_eq!(
                processing.contains("the light path ("),
                light,
                "{processing}"
            );
            if !light {
                assert!(
                    processing.contains(
                        "the full pipeline with all the settings (detail is the light path's): \
                         above 1080p the full treatment runs (3852x2176)"
                    ),
                    "{processing}"
                );
            }
            eprintln!("{g5}");
            lines.push(g5);
        }
        assert!(
            lines.iter().all(|line| line.contains("G5 PASS")),
            "{lines:?}"
        );
    }

    /// Packed lines on a padded pitch (the IPU6 hands 4820 bytes of
    /// SGRBG10P on a 4864-byte bytesperline): `treatment = "light"` still
    /// takes the light path at 1280x720 and 1920x1080, its G5 passes, and
    /// every frame has the unpadded fake's bytes, each taken with the same
    /// controls. The loops are held (exposure and white balance manual,
    /// even-light off), so the frames depend on no statistics, and the
    /// manual exposure is the sensor's at the stream's start (2143 lines,
    /// 30.002 ms), so no control lands while the streams run. A control
    /// landing mid-stream would tie the bytes to its frame: that frame is
    /// not fixed (a batch ready after D moves whole to the next SOF,
    /// one write per frame), and the temporal state after it
    /// depends on the frames before it (the ages of the temporal pass).
    #[test]
    fn light_path_on_padded_lines() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        const COUNT: usize = 20;
        let device = udmabuf_device();
        let padded = start("l8-pad", &["--fake-pitch", "4864"]);
        let plain = start("l8-pad0", &[]);
        let options = "treatment = \"light\"\nexposure = \"manual\"\nexposure-us = 30002\n\
                       white-balance = \"manual\"\neven-light = \"off\"\n";
        // 1080p: the 4x4 block, the sensor file declaring a site pattern.
        for (w, h, reduction) in [(1280, 720, "mean3"), (1920, 1080, "block4")] {
            let size = format!("{w}x{h}");
            let frames = stream_frames(&padded, &device, (w, h), options, COUNT);
            let processing = padded.expect_line(&["processing: "]);
            let g5 = padded.expect_line(&["G5 ", &size]);
            let unpadded = stream_frames(&plain, &device, (w, h), options, COUNT);
            let lengths = |frames: &[(u64, Controls, u32)]| -> Vec<(Controls, usize)> {
                control_runs(frames)
                    .into_iter()
                    .map(|(controls, sums)| (controls, sums.len()))
                    .collect()
            };
            let skipped = |frames: &[(u64, Controls, u32)]| -> u32 {
                frames.iter().map(|&(_, _, skipped)| skipped).sum()
            };
            eprintln!(
                "L8 padded 4864 {size}: controls (exposure ns, gain, duration ns) and their \
                 frames {:?}, unpadded {:?}; outputs skipped {} and {}; {processing} / {g5}",
                lengths(&frames),
                lengths(&unpadded),
                skipped(&frames),
                skipped(&unpadded)
            );
            assert!(
                processing.contains(&format!("the light path ({reduction} reduction")),
                "{processing}"
            );
            assert!(g5.contains("G5 PASS"), "{g5}");
            let controls = |frames: &[(u64, Controls, u32)]| -> Vec<Controls> {
                frames.iter().map(|&(_, controls, _)| controls).collect()
            };
            assert!(
                controls(&frames) == controls(&unpadded) && lengths(&frames).len() == 1,
                "{size}: the controls moved (padded {:?}, unpadded {:?})",
                lengths(&frames),
                lengths(&unpadded)
            );
            let sums = |frames: &[(u64, Controls, u32)]| -> Vec<u64> {
                frames.iter().map(|&(sum, _, _)| sum).collect()
            };
            assert_eq!(
                sums(&frames),
                sums(&unpadded),
                "{size}: padded lines give other bytes"
            );
        }
        eprintln!("L8 PASS the light path on 4864-byte lines at 1280x720 and 1920x1080");
    }

    /// What the daemon holds: open fds, mappings, threads, VmRSS (KiB).
    fn held(pid: u32) -> (usize, usize, usize, u64) {
        let proc = PathBuf::from(format!("/proc/{pid}"));
        let fds = std::fs::read_dir(proc.join("fd")).unwrap().count();
        let maps = std::fs::read_to_string(proc.join("maps"))
            .unwrap()
            .lines()
            .count();
        let threads = std::fs::read_dir(proc.join("task")).unwrap().count();
        let rss = std::fs::read_to_string(proc.join("status"))
            .unwrap()
            .lines()
            .find_map(|line| line.strip_prefix("VmRSS:"))
            .and_then(|rest| rest.split_whitespace().next()?.parse().ok())
            .unwrap();
        (fds, maps, threads, rss)
    }

    /// What each open descriptor of the daemon points at (`number=target`).
    fn fd_targets(pid: u32) -> Vec<String> {
        let Ok(entries) = std::fs::read_dir(format!("/proc/{pid}/fd")) else {
            return Vec::new();
        };
        let mut targets: Vec<String> = entries
            .filter_map(Result::ok)
            .map(|entry| {
                let target = std::fs::read_link(entry.path())
                    .map_or_else(|error| error.to_string(), |path| path.display().to_string());
                format!("{}={target}", entry.file_name().to_string_lossy())
            })
            .collect();
        targets.sort();
        targets
    }

    /// The light path's lifecycle (TREATMENT.md step 7, D:418): 50 starts
    /// and stops at 1280x720 with the private history, on one relay, after
    /// 50 of the full pipeline for comparison; after the last the daemon
    /// holds the fds, mappings and threads of after the first, its resident
    /// memory is back within 4 MiB, the last ten cycles stay within 1 MiB of
    /// the highest before them (a plateau, no growth), and every stream's G5
    /// passes with the same bytes.
    #[test]
    fn light_path_50_start_stop_cycles_back_to_level() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        const CYCLES: usize = 50;
        const RSS_SLACK_KIB: u64 = 4096;
        const PLATEAU_KIB: u64 = 1024;
        let device = udmabuf_device();
        let daemon = start("l8-cyc", &[]);
        let pid = daemon.child.id();
        let mut relay = connect(&daemon);
        let mut run = |options: &str, path: &str| {
            let mut g5 = Vec::with_capacity(CYCLES);
            let mut series = Vec::with_capacity(CYCLES);
            for cycle in 0..CYCLES {
                let mut open = open(1280, 720);
                open.options = StreamOptions::new(options.into()).unwrap();
                let opened = relay.open_stream(open).unwrap();
                let _ring = Ring::load(&mut relay, opened, &device);
                relay.start().unwrap();
                for _ in 0..8 {
                    let frame = frame(&mut relay);
                    relay.release(frame.slot).unwrap();
                }
                relay.stop().unwrap();
                relay.close().unwrap();
                let line = daemon.expect_line(&["G5 ", "1280x720"]);
                assert!(line.contains("G5 PASS"), "cycle {cycle}: {line}");
                // The measured part, the same every cycle.
                let measured = line.split_once(&format!("({path}): ")).map(|(_, m)| m);
                g5.push(measured.unwrap_or_default().to_owned());
                series.push(held(pid));
            }
            eprintln!(
                "L8 {path} {CYCLES} cycles: VmRSS KiB {:?}",
                series.iter().map(|h| h.3).collect::<Vec<_>>()
            );
            (g5, series)
        };
        let (_, full) = run("", "full pipeline");
        let (g5, series) = run("treatment = \"light\"\ndetail = \"smooth\"\n", "light path");
        eprintln!(
            "L8 full pipeline {CYCLES} cycles: after the first {:?}, after the last {:?}",
            full[0],
            full[CYCLES - 1]
        );
        let (first, last) = (series[0], series[CYCLES - 1]);
        eprintln!(
            "L8 {CYCLES} cycles: fds, mappings, threads, VmRSS KiB after the first {first:?}, after the last {last:?}"
        );
        let kept = |h: &(usize, usize, usize, u64)| (h.0, h.1, h.2);
        assert_eq!(kept(&first), kept(&last));
        assert_eq!(kept(&full[0]), kept(&full[CYCLES - 1]));
        assert!(
            last.3 <= first.3 + RSS_SLACK_KIB,
            "VmRSS {} KiB after the first cycle, {} after the last",
            first.3,
            last.3
        );
        let rss = |cycles: &[(usize, usize, usize, u64)]| cycles.iter().map(|h| h.3).max();
        let (before, tail) = series.split_at(CYCLES - 10);
        assert!(
            rss(tail).unwrap() <= rss(before).unwrap() + PLATEAU_KIB,
            "VmRSS still growing: {:?}",
            series.iter().map(|h| h.3).collect::<Vec<_>>()
        );
        assert!(
            !g5[0].is_empty() && g5.iter().all(|line| *line == g5[0]),
            "{g5:?}"
        );
    }

    /// The `detail` values the live gate goes through, and the `reduction`
    /// values: the planner's choice and `footprint`, a pass of each front
    /// (Sense, Passes) at 1280x720. The other modes worth offering stay
    /// out of the rotation, their frame cost being their own and not the
    /// switch's: `demosaic-area` (exact in the reduction test) demosaics the
    /// whole raw, about twice `footprint`'s GPU time at 1280x720, so its
    /// frame period follows the desktop's GPU load (one run of this gate
    /// skipped 147 outputs, all inside its stretches, none at a switch of
    /// the other modes). `block4` is the planner's own mode wherever it
    /// runs, so it changes nothing; the cubic, exact at the block's sizes,
    /// drops frames there at the fake's 35 ms (the reduction test's
    /// 1280x720 stream captured 13 frames for 6 ready, 5 outputs skipped
    /// with the GPU busy).
    const DETAILS: [&str; 4] = ["auto", "sharp", "smooth", "natural"];
    const REDUCTIONS: [&str; 2] = ["auto", "footprint"];

    /// The four structure keys of a stream, as the relay sends them.
    #[derive(Debug, Clone, Copy)]
    struct Structure {
        light: bool,
        detail: usize,
        temporal: bool,
        reduction: usize,
    }

    impl Structure {
        /// Today's: the full pipeline, every key at its default.
        const START: Structure = Structure {
            light: false,
            detail: 0,
            temporal: true,
            reduction: 0,
        };

        fn text(self) -> String {
            format!(
                "treatment = \"{}\"\ndetail = \"{}\"\ntemporal = {}\nreduction = \"{}\"\n",
                if self.light { "light" } else { "balanced" },
                DETAILS[self.detail],
                self.temporal,
                REDUCTIONS[self.reduction]
            )
        }

        /// Switch `n` (from 0): the four keys in turn, each moved.
        fn next(self, n: usize) -> (Structure, &'static str) {
            match n % 4 {
                0 => (
                    Structure {
                        light: !self.light,
                        ..self
                    },
                    "treatment",
                ),
                1 => (
                    Structure {
                        detail: (self.detail + 1) % DETAILS.len(),
                        ..self
                    },
                    "detail",
                ),
                2 => (
                    Structure {
                        temporal: !self.temporal,
                        ..self
                    },
                    "temporal",
                ),
                _ => (
                    Structure {
                        reduction: (self.reduction + 1) % REDUCTIONS.len(),
                        ..self
                    },
                    "reduction",
                ),
            }
        }
    }

    /// One stream at 1280x720 whose structure the relay switches every
    /// `every` frames over `count` frames ([`Structure::next`]): its
    /// FrameReady, each frame's mean luma by sequence, the daemon's lines
    /// up to the relay's departure (its rebuild line comes before), the
    /// switches sent (key, the last
    /// sequence before it), the daemon's VmRSS (KiB) at each and the outputs
    /// the daemon skipped. With `strict`, any output skipped fails the
    /// stream; without, they are only counted.
    #[allow(clippy::type_complexity)]
    fn switching_stream(
        daemon: &Daemon,
        device: &UdmabufDevice,
        count: usize,
        every: usize,
        strict: bool,
    ) -> (
        Vec<FrameReady>,
        Vec<(u64, f64)>,
        Vec<String>,
        Vec<(&'static str, u64)>,
        Vec<u64>,
        u64,
    ) {
        let pid = daemon.child.id();
        let mut relay = connect(daemon);
        let mut state = Structure::START;
        let mut open = open(1280, 720);
        open.options = StreamOptions::new(state.text()).unwrap();
        let opened = relay.open_stream(open).unwrap();
        let ring = Ring::load(&mut relay, opened, device);
        relay.start().unwrap();
        let mut frames: Vec<FrameReady> = Vec::with_capacity(count + 8);
        let mut means = Vec::with_capacity(count + 8);
        let mut lines = Vec::new();
        let mut sent = Vec::new();
        let mut rss = Vec::new();
        for index in 1..=count {
            let ready = frame(&mut relay);
            means.push((ready.sequence, ring.mean(ready.slot, &opened)));
            relay.release(ready.slot).unwrap();
            frames.push(ready);
            while let Ok(line) = daemon.lines.try_recv() {
                lines.push(line);
            }
            if index % every == 0 && index < count {
                let (next, key) = state.next(sent.len());
                state = next;
                relay
                    .set_options(
                        CameraId::new("ov08x40").unwrap(),
                        StreamOptions::new(state.text()).unwrap(),
                    )
                    .unwrap();
                sent.push((key, ready.sequence));
                rss.push(held(pid).3);
            }
        }
        relay.stop().unwrap();
        let status = relay.status().unwrap();
        // The FrameReady sent between the last one read and the Stop.
        let extra = status.frames_ready.saturating_sub(count as u64);
        for _ in 0..extra {
            frames.push(frame(&mut relay));
        }
        // Red when the desktop loads the GPU (one stream at a
        // time: 14 outputs skipped of 2000 in the whole step, 7 of 340 in
        // the first stream alone, all "GPU busy"; none in the quiet runs
        // of the TRI sorting). The drops fell between the takeovers, not
        // at them: a busy GPU, not the rebuild. Left red, not lowered. It
        // stays whole on the stream that checks the frames and the switches
        // (`strict`); the memory streams of L8b do not check frames, they
        // count the outputs skipped and print them.
        if strict {
            assert_eq!(status.outputs_skipped, 0, "outputs skipped: {status:?}");
        }
        relay.close().unwrap();
        lines.extend(lines_until(daemon, &["live rebuilds "]));
        // The relay leaves, and the daemon says so once its socket is closed:
        // what the caller reads of the daemon's descriptors is then settled.
        drop(relay);
        lines.extend(lines_until(daemon, &[" left: "]));
        (frames, means, lines, sent, rss, status.outputs_skipped)
    }

    /// TREATMENT.md step 12, the live rebuild's gate: on one `fake:steady`
    /// stream of 2000 frames at 1280x720, the relay switches the structure
    /// every 40 frames, `treatment`, `detail`, `temporal` and `reduction`
    /// in turn (each switch a pass built beside the running one, or the
    /// running pass that runs it already). No frame lost: contiguous
    /// sequences, no output skipped, no gap in the sensor stamps. At each
    /// pass that takes over, its first frame is neither black nor a blend
    /// with the old pass: its mean luma is within 2 codes of the next
    /// frame's (the new pass's own), and over half of the frame before it.
    /// The GPU memory comes back to the running pass's after each switch and
    /// to the idle level after the stream; the daemon's fds, mappings and
    /// threads are those of after a first switching stream and after the
    /// last of five identical ones (six streams in all). Its resident memory
    /// is flat over the last switches of streams 2 to 6; its rest level after
    /// a stop is stable from stream 4 to stream 6 within 1 MiB (the residue
    /// is taken once, a leak would keep growing), and stays within 16 MiB of
    /// stream 1's; its in-stream peak in stream 6 is within 4 MiB of stream
    /// 2's. The six rest levels, their growth and the in-stream peaks are
    /// printed. Only stream 2, which checks the frames and the switches, is
    /// held to no output skipped; the others count them and print
    /// them. The switch peak (both passes held) and the build times are
    /// printed.
    #[test]
    fn live_rebuild_2000_frames_switching_every_40() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        const FRAMES: usize = 2000;
        const EVERY: usize = 40;
        const PERIOD_NS: u64 = 35_000_000;
        const STREAMS: usize = 6;
        const RSS_GUARD_KIB: u64 = 16384;
        const PEAK_GUARD_KIB: u64 = 4096;
        const PLATEAU_KIB: u64 = 1024;
        let device = udmabuf_device();
        let daemon = start("l8-live", &[]);
        let pid = daemon.child.id();
        // A first switching stream: every pass kind built once.
        let (.., warm_skipped) = switching_stream(&daemon, &device, 8 * EVERY + 20, EVERY, false);
        let mut held_after = vec![held(pid)];
        let (frames, means, lines, sent, rss, second_skipped) =
            switching_stream(&daemon, &device, FRAMES, EVERY, true);
        held_after.push(held(pid));
        // Streams 3 to STREAMS, identical to stream 2: the frames each gave
        // and its VmRSS series. Only stream 2 is held to no output skipped.
        let mut skipped_by_stream = vec![warm_skipped, second_skipped];
        let mut later: Vec<(usize, Vec<u64>)> = Vec::new();
        for _ in 3..=STREAMS {
            let (more, _, _, _, series, dropped) =
                switching_stream(&daemon, &device, FRAMES, EVERY, false);
            held_after.push(held(pid));
            skipped_by_stream.push(dropped);
            later.push((more.len(), series));
        }
        let mut failed = Vec::new();

        // No frame lost.
        let holes: u64 = frames
            .windows(2)
            .map(|pair| pair[1].sequence.saturating_sub(pair[0].sequence + 1))
            .sum();
        let backwards = frames
            .windows(2)
            .filter(|pair| pair[1].sequence <= pair[0].sequence)
            .count();
        let skipped: u64 = frames.iter().map(|f| u64::from(f.outputs_skipped)).sum();
        let missing: u64 = frames
            .windows(2)
            .map(|pair| {
                let gap = pair[1].timestamp_ns - pair[0].timestamp_ns;
                ((gap + PERIOD_NS / 2) / PERIOD_NS).saturating_sub(1)
            })
            .sum();
        let lost = format!(
            "{} FrameReady, sequences {}..{}, {holes} holes, {backwards} out of order, {skipped} \
             outputs skipped, {missing} frames missing by the stamps",
            frames.len(),
            frames.first().map_or(0, |f| f.sequence),
            frames.last().map_or(0, |f| f.sequence)
        );
        if frames.len() < FRAMES || holes + skipped + missing > 0 || backwards > 0 {
            failed.push(lost.clone());
        }

        // Each switch: one line, a pass built or the running pass's.
        let outcomes: Vec<&String> = lines
            .iter()
            .filter(|line| line.contains("camera stream ") && line.contains(" changed"))
            .collect();
        let built: Vec<&&String> = outcomes
            .iter()
            .filter(|line| line.contains("built beside the running pass"))
            .collect();
        let kept = outcomes
            .iter()
            .filter(|line| line.contains("the running pass runs it already"))
            .count();
        if outcomes.len() != sent.len() || built.len() + kept != sent.len() {
            failed.push(format!(
                "{} switches sent, {} outcome lines, {} built, {kept} kept: {outcomes:?}",
                sent.len(),
                outcomes.len(),
                built.len()
            ));
        }
        for ((key, _), line) in sent.iter().zip(&outcomes) {
            if !line.contains(&format!(": {key} changed")) {
                failed.push(format!("switch of {key}: {line}"));
            }
            // `treatment` changes the path, `temporal` T or S6 on both.
            if matches!(*key, "treatment" | "temporal") && !line.contains("built beside") {
                failed.push(format!("a {key} switch built nothing: {line}"));
            }
        }

        // Each pass that took over: its first frame against its neighbours.
        let luma = |sequence: u64| {
            means
                .iter()
                .find(|(s, _)| *s == sequence)
                .map(|&(_, mean)| mean)
        };
        let took_over: Vec<u64> = lines
            .iter()
            .filter(|line| line.contains("the rebuilt pass ("))
            .filter_map(|line| value_after(line, "runs from frame").map(|n| n as u64))
            .collect();
        if took_over.len() != built.len() {
            failed.push(format!(
                "{} passes built, {} took over",
                built.len(),
                took_over.len()
            ));
        }
        let mut steps = Vec::new();
        for &first in &took_over {
            let (Some(old), Some(new), Some(next)) =
                (luma(first - 1), luma(first), luma(first + 1))
            else {
                failed.push(format!("no frames around {first}"));
                continue;
            };
            steps.push((first, old, new, next));
            if new < 0.5 * old || (new - next).abs() > 2.0 {
                failed.push(format!(
                    "the pass from frame {first}: mean luma {old:.2} before, {new:.2} on its \
                     first frame, {next:.2} on the next"
                ));
            }
        }
        let worst_first = steps
            .iter()
            .map(|(_, _, new, next)| (new - next).abs())
            .fold(0.0, f64::max);
        let worst_switch = steps
            .iter()
            .map(|(_, old, new, _)| (new - old).abs())
            .fold(0.0, f64::max);
        let latency: Vec<u64> = sent
            .iter()
            .filter_map(|(_, at)| took_over.iter().find(|&&n| n > *at).map(|n| n - at))
            .collect();

        // Memory.
        let rebuilds = lines
            .iter()
            .rev()
            .find(|line| line.contains("live rebuilds "))
            .cloned()
            .unwrap_or_default();
        if !rebuilds.contains(": back to level")
            || !rebuilds.contains("the GPU owns what it owned before the first pass")
            || !rebuilds.contains(" 0 failed")
        {
            failed.push(rebuilds.clone());
        }
        let g5 = lines
            .iter()
            .rev()
            .find(|line| line.contains("G5 ") && line.contains("1280x720"))
            .cloned()
            .unwrap_or_default();
        let kept_held = |h: &(usize, usize, usize, u64)| (h.0, h.1, h.2);
        // Between the first and the last reading, as the test always did. Each
        // reading follows the "left" line of the stream's relay, written once
        // the daemon has closed its socket, so none catches that descriptor
        // still open (it showed as 8 for 7); one open for a moment in
        // between is still not a leak.
        if held_after.first().map(kept_held) != held_after.last().map(kept_held) {
            failed.push(format!(
                "fds, mappings, threads differ between the first and the last stream: \
                 {held_after:?}; the descriptors now: {:?}",
                fd_targets(pid)
            ));
        }
        // The level the daemon rests at after each stream, and the highest
        // reading inside each of streams 2 to 6.
        let rest: Vec<u64> = held_after.iter().map(|h| h.3).collect();
        let rest_first = rest.first().copied().unwrap_or(0);
        let rest_high = rest.iter().skip(1).copied().max().unwrap_or(0);
        if rest_high > rest_first + RSS_GUARD_KIB {
            failed.push(format!(
                "VmRSS at rest {rest_high} KiB after streams 2 to {STREAMS}, over the \
                 {RSS_GUARD_KIB} KiB guard above the {rest_first} KiB after stream 1"
            ));
        }
        // The rest level settles: the last one against that of two streams
        // before it (stream 4 of 6).
        let mut latest = rest.iter().rev();
        if let (Some(&last), Some(&before)) = (latest.next(), latest.nth(1)) {
            if last > before + PLATEAU_KIB {
                failed.push(format!(
                    "VmRSS at rest still growing: {before} KiB after stream {}, {last} KiB after \
                     stream {STREAMS}",
                    STREAMS - 2
                ));
            }
        }
        let peak_of = |series: &[u64]| series.iter().copied().max().unwrap_or(0);
        let peaks: Vec<u64> = std::iter::once(&rss)
            .chain(later.iter().map(|(_, series)| series))
            .map(|series| peak_of(series.as_slice()))
            .collect();
        let peak_2 = peaks.first().copied().unwrap_or(0);
        let peak_last = peaks.last().copied().unwrap_or(0);
        if peak_last > peak_2 + PEAK_GUARD_KIB {
            failed.push(format!(
                "VmRSS in-stream peak grew from stream 2 to stream {STREAMS}: {peak_2} KiB then \
                 {peak_last} KiB, over the {PEAK_GUARD_KIB} KiB guard"
            ));
        }
        let still_growing = |series: &[u64]| {
            let (early, tail) = series.split_at(series.len().saturating_sub(10));
            let (early_max, tail_max) = (
                early.iter().copied().max().unwrap_or(0),
                tail.iter().copied().max().unwrap_or(0),
            );
            tail_max > early_max + PLATEAU_KIB
        };
        if still_growing(&rss) {
            failed.push(format!("VmRSS still growing: {rss:?}"));
        }
        for (index, (count, series)) in later.iter().enumerate() {
            let stream = index + 3;
            if *count < FRAMES {
                failed.push(format!(
                    "stream {stream} gave {count} FrameReady of {FRAMES}"
                ));
            }
            if still_growing(series) {
                failed.push(format!(
                    "VmRSS still growing in stream {stream}: {series:?}"
                ));
            }
        }
        let rest_growth: Vec<i64> = rest
            .windows(2)
            .map(|pair| pair[1] as i64 - pair[0] as i64)
            .collect();
        let peak_growth = peak_last as i64 - peak_2 as i64;

        eprintln!("L8b frames: {lost}");
        eprintln!(
            "L8b switches: {} sent, {} built, {kept} kept; the new pass ran {latency:?} frames \
             after its switch; first frames within {worst_first:.3} codes of the next, \
             {worst_switch:.3} codes from the frame before",
            sent.len(),
            built.len()
        );
        eprintln!("L8b {rebuilds}");
        eprintln!("L8b {g5}");
        eprintln!(
            "L8b fds, mappings, threads, VmRSS KiB after streams 1..{STREAMS}: {held_after:?}; \
             VmRSS at the switches of stream 2 {rss:?}"
        );
        if let Some((_, series)) = later.last() {
            eprintln!("L8b VmRSS at the switches of stream {STREAMS} {series:?}");
        }
        eprintln!(
            "L8b rest VmRSS KiB after streams 1..{STREAMS}: {rest:?}; growth {rest_growth:?}"
        );
        eprintln!(
            "L8b in-stream peak VmRSS KiB of streams 2..{STREAMS}: {peaks:?}; growth \
             2->{STREAMS} {peak_growth}"
        );
        eprintln!(
            "L8b outputs skipped in streams 1..{STREAMS}: {skipped_by_stream:?} (stream 2 is held \
             to 0)"
        );
        for line in &outcomes {
            eprintln!("L8b {line}");
        }
        eprintln!(
            "L8b {} live rebuild gate: {failed:?}",
            if failed.is_empty() { "PASS" } else { "FAIL" }
        );
        assert!(failed.is_empty(), "{failed:?}");
    }

    /// The live rebuild on a cold shader cache (on the camera the
    /// stream stood still while a pass was built beside the running one): a
    /// fresh daemon with the driver's disk cache off, so each pass kind
    /// compiles its pipelines at its first build. On one `fake:steady`
    /// stream at 1920x1080 the relay switches `reduction` to `footprint` (a
    /// full pipeline the planner does not run there), then `treatment` to
    /// `light` (the light path's block4). The running pass keeps serving
    /// while the new one is prepared: from each switch until its pass took
    /// over (60 frames at least, 600 at most), the longest wait between two
    /// FrameReady stays within 140 ms (four of the fake's 35 ms periods),
    /// and each new pass takes over. The waits, the sensor stamps' longest
    /// step, the build lines and the load are printed. A timing
    /// measurement: run it alone on the GPU (`--ignored`), not beside the
    /// suite's other streams.
    #[test]
    #[ignore = "a timing measurement: run it alone"]
    fn live_rebuild_on_a_cold_shader_cache_keeps_serving() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        const SETTLE: usize = 40;
        const AFTER: usize = 60;
        const LIMIT: usize = 600;
        const GAP_MS: f64 = 140.0;
        let load = || {
            std::fs::read_to_string("/proc/loadavg")
                .unwrap_or_default()
                .trim()
                .to_owned()
        };
        let load_before = load();
        let device = udmabuf_device();
        let daemon = Daemon::spawn_env(
            "l8-cold",
            &["--pipeline", "fake:steady"],
            &[("MESA_SHADER_CACHE_DISABLE", "true")],
        );
        daemon.expect_line(&["hyprnux-camera-stack: serving"]);
        let switches = [
            ("reduction footprint", "reduction = \"footprint\"\n"),
            (
                "treatment light",
                "treatment = \"light\"\nreduction = \"footprint\"\n",
            ),
        ];
        let mut relay = connect(&daemon);
        let opened = relay.open_stream(open(1920, 1080)).unwrap();
        let _ring = Ring::load(&mut relay, opened, &device);
        relay.start().unwrap();
        // Each FrameReady: when it came, its sequence and its stamp; the
        // journal's lines so far.
        let mut seen: Vec<(std::time::Instant, u64, u64)> = Vec::new();
        let mut lines = Vec::new();
        let next = |relay: &mut FakeRelay, seen: &mut Vec<_>, lines: &mut Vec<String>| {
            let ready = frame(relay);
            seen.push((
                std::time::Instant::now(),
                ready.sequence,
                ready.timestamp_ns,
            ));
            relay.release(ready.slot).unwrap();
            while let Ok(line) = daemon.lines.try_recv() {
                lines.push(line);
            }
        };
        while seen.len() < SETTLE {
            next(&mut relay, &mut seen, &mut lines);
        }
        // Each switch's window: the index of the last frame before it, and
        // of the last frame read for it.
        let mut windows = Vec::new();
        for (k, (_, options)) in switches.iter().enumerate() {
            relay
                .set_options(
                    CameraId::new("ov08x40").unwrap(),
                    StreamOptions::new((*options).into()).unwrap(),
                )
                .unwrap();
            let from = seen.len() - 1;
            loop {
                next(&mut relay, &mut seen, &mut lines);
                let read = seen.len() - 1 - from;
                let over = lines
                    .iter()
                    .filter(|line| line.contains("the rebuilt pass ("))
                    .count()
                    > k;
                if (over && read >= AFTER) || read >= LIMIT {
                    break;
                }
            }
            windows.push((from, seen.len() - 1));
        }
        relay.stop().unwrap();
        relay.close().unwrap();
        lines.extend(lines_until(&daemon, &["live rebuilds "]));
        let load_after = load();

        // The longest wait between two FrameReady over seen[from..=to], the
        // sensor stamps' longest step, and the frames the stamps miss.
        let waits = |from: usize, to: usize| {
            let window = &seen[from..=to.min(seen.len() - 1)];
            let mut wait = 0.0f64;
            let mut stamp = 0.0f64;
            let mut holes = 0;
            for pair in window.windows(2) {
                wait = wait.max(pair[1].0.duration_since(pair[0].0).as_secs_f64() * 1e3);
                stamp = stamp.max(pair[1].2.saturating_sub(pair[0].2) as f64 / 1e6);
                holes += pair[1].1.saturating_sub(pair[0].1 + 1);
            }
            (wait, stamp, holes)
        };
        let mut failed = Vec::new();
        let base = waits(10, SETTLE - 1);
        eprintln!(
            "L8c cold cache 1920x1080: load {load_before} before, {load_after} after; before \
             the switches the longest wait {:.1} ms, stamps {:.1} ms, {} frames missing",
            base.0, base.1, base.2
        );
        let outcomes: Vec<&String> = lines
            .iter()
            .filter(|line| line.contains("camera stream ") && line.contains(" changed"))
            .collect();
        for (k, &(from, to)) in windows.iter().enumerate() {
            let (wait, stamp, holes) = waits(from, to);
            let outcome = outcomes.get(k).map_or("no line", |line| line.as_str());
            eprintln!(
                "L8c {} (frames {from}..={to}): the longest wait {wait:.1} ms, stamps {stamp:.1} \
                 ms, {holes} frames missing; {outcome}",
                switches[k].0
            );
            if wait > GAP_MS || !outcome.contains("built beside the running pass") {
                failed.push(format!("{}: {wait:.1} ms, {outcome}", switches[k].0));
            }
        }
        let took_over = lines
            .iter()
            .filter(|line| line.contains("the rebuilt pass ("))
            .count();
        if took_over != switches.len() || outcomes.len() != switches.len() {
            failed.push(format!(
                "{} outcome lines, {took_over} passes took over",
                outcomes.len()
            ));
        }
        for line in lines.iter().filter(|line| line.contains("live rebuilds ")) {
            eprintln!("L8c {line}");
        }
        eprintln!(
            "L8c {} cold-cache rebuild: {failed:?}",
            if failed.is_empty() { "PASS" } else { "FAIL" }
        );
        assert!(failed.is_empty(), "{failed:?}");
    }

    /// The reduction key (TREATMENT.md step 12): each mode it offers, at
    /// every offered size where it is not the planner's own and runs (the
    /// planner's preference test lists them), runs in place of the
    /// planner's with its note; the stream's first frame is exact against
    /// the CPU reference on the forced plan (N14) and its G5 is printed
    /// (judged at 1280x720 and 1920x1080). Where a mode does not run, or is
    /// the planner's own, the planner's runs with its note, exact all the
    /// same.
    #[test]
    fn reduction_modes_exact_where_they_run() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let daemon = start("l8-red", &["--check-exact"]);
        const BLOCK: [(u16, u16); 5] = [
            (1920, 1080),
            (1440, 1080),
            (1280, 960),
            (1280, 720),
            (1024, 768),
        ];
        const AREA: [(u16, u16); 7] = [
            (1920, 1080),
            (1440, 1080),
            (1280, 960),
            (1280, 720),
            (960, 540),
            (854, 480),
            (640, 360),
        ];
        let cases: Vec<(&str, (u16, u16))> = BLOCK
            .iter()
            .map(|&s| ("footprint", s))
            .chain(AREA.iter().map(|&s| ("demosaic-area", s)))
            .chain(BLOCK.iter().map(|&s| ("demosaic-cubic", s)))
            .collect();
        let mut failed = Vec::new();
        for (mode, (w, h)) in cases {
            let size = format!("{w}x{h}");
            stream_with(
                &daemon,
                &device,
                (w, h),
                &format!("reduction = \"{mode}\"\n"),
                6,
            );
            let note = daemon.expect_line(&[&format!("reduction {mode} at {size}")]);
            let g5 = daemon.expect_line(&["G5 ", &size]);
            let n14 = daemon.expect_line(&["N14", &size]);
            let pass = note.contains("in place of the planner's")
                && n14.contains("N14 PASS")
                && !g5.contains("G5 FAIL");
            eprintln!(
                "L8b reduction {} {mode} {size}: {note} / {g5} / {n14}",
                if pass { "PASS" } else { "FAIL" }
            );
            if !pass {
                failed.push(format!("{mode} {size}"));
            }
        }
        // Where the mode does not run (an odd sensor rectangle, taps past
        // the kernels', no tile in the budgets) or is the planner's own:
        // the planner's mode, with its note, exact all the same.
        let planner: [(&str, (u16, u16), &str); 7] = [
            (
                "demosaic-area",
                (1024, 768),
                "does not run at 1024x768; the planner's block4 runs",
            ),
            (
                "demosaic-cubic",
                (960, 540),
                "does not run at 960x540; the planner's footprint runs",
            ),
            (
                "demosaic-area",
                (640, 480),
                "does not run at 640x480; the planner's footprint runs",
            ),
            (
                "demosaic-cubic",
                (640, 360),
                "does not run at 640x360; the planner's footprint runs",
            ),
            (
                "demosaic-cubic",
                (320, 240),
                "does not run at 320x240; the planner's footprint runs",
            ),
            ("block4", (1280, 720), "at 1280x720: the planner's own mode"),
            (
                "footprint",
                (640, 480),
                "at 640x480: the planner's own mode",
            ),
        ];
        for (mode, (w, h), expected) in planner {
            let size = format!("{w}x{h}");
            stream_with(
                &daemon,
                &device,
                (w, h),
                &format!("reduction = \"{mode}\"\n"),
                6,
            );
            let note = daemon.expect_line(&[&format!("reduction {mode} ")]);
            let g5 = daemon.expect_line(&["G5 ", &size]);
            let n14 = daemon.expect_line(&["N14", &size]);
            let pass = note.contains(expected) && n14.contains("N14 PASS");
            eprintln!(
                "L8b reduction {} {mode} {size}: {note} / {g5} / {n14}",
                if pass { "PASS" } else { "FAIL" }
            );
            if !pass {
                failed.push(format!("{mode} {size}"));
            }
        }
        assert!(failed.is_empty(), "{failed:?}");
    }

    /// One stream on the camera the daemon lists first, at 1280x720 NV12
    /// and its fastest rate: its id, then the Y means of `count` frames.
    fn listed_stream(daemon: &Daemon, device: &UdmabufDevice, count: usize) -> (String, Vec<f64>) {
        let mut relay = connect(daemon);
        let cameras = relay.list_cameras().unwrap();
        let camera = cameras.as_slice()[0].clone();
        let size = Size::new(1280, 720).unwrap();
        assert!(camera.sizes.as_slice().contains(&size), "{camera:?}");
        let rate = camera.rates.max();
        let open = OpenStream {
            camera: camera.id.clone(),
            rates: FrameRateRange::new(rate, rate).unwrap(),
            ..open(1280, 720)
        };
        let opened = relay.open_stream(open).unwrap();
        let ring = Ring::load(&mut relay, opened, device);
        relay.start().unwrap();
        let mut means = Vec::with_capacity(count);
        for _ in 0..count {
            let frame = frame(&mut relay);
            means.push(ring.mean(frame.slot, &opened));
            relay.release(frame.slot).unwrap();
        }
        relay.stop().unwrap();
        relay.close().unwrap();
        (camera.id.as_str().to_owned(), means)
    }

    /// An image: frames reached the client and the last ones'
    /// mean Y is neither black nor saturated (limited range 16..=235).
    fn an_image(means: &[f64]) -> bool {
        let last = &means[means.len().saturating_sub(10)..];
        !last.is_empty() && last.iter().all(|&m| m > 24.0 && m < 228.0)
    }

    /// A colour sensor no file names (the bench's
    /// `xx2000`, SRGGB10 at 2000x1500, mounted at 180 degrees), straight
    /// on CSI2 0 with no bridge, is described from its driver: the daemon
    /// lists it by its name, with the sizes that fit its active area and
    /// its own rate (500/11), and streams frames to the client whose mean
    /// is neither black nor saturated. The assumptions are in the journal.
    #[test]
    fn an_unknown_sensor_straight_on_a_csi2_gives_an_image() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let daemon = start("c200-a", &["--fake-sensor", "unknown"]);
        let (id, means) = listed_stream(&daemon, &device, 60);
        let described = daemon.expect_line(&["xx2000 5-0010: no sensor file names it"]);
        let served = daemon.expect_line(&["camera xx2000: 2000x1500"]);
        let started = daemon.expect_line(&["camera stream started", "capture 2000x1500"]);
        let pass = id == "xx2000" && an_image(&means) && described.contains("assumed");
        eprintln!(
            "unknown {} {id}: {} frames, Y means of the last 10 {:?}; {served}; {started}",
            if pass { "PASS" } else { "FAIL" },
            means.len(),
            &means[means.len().saturating_sub(10)..]
        );
        assert!(pass, "{described}");
    }

    /// The bench's ov02e10 (the mainline driver's
    /// answers: SGRBG10 1928x1088, HTS 534 below the width) straight on
    /// CSI2 3 with no bridge, with its shipped `data/sensors/ov02e10.yaml`,
    /// streams frames to the client whose mean is neither black nor
    /// saturated. The file, not the driver, gives the camera: its rate is
    /// the file's shortest frame, 2244 lines of 14833 ns (33.285252 ms,
    /// 250000000/8321313 frames a second). The capture pads each packed
    /// line to 64 bytes as the IPU6 does (4820 to 4864 for the OV08X40):
    /// 1928 pixels are 2410 bytes, 2432 a line.
    #[test]
    fn an_ov02e10_with_its_file_straight_on_a_csi2_gives_an_image() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
        let args = [
            "--fake-sensor",
            "ov02e10",
            "--fake-pitch",
            "2432",
            "--data-dir",
            data,
        ];
        let daemon = start("c200-b", &args);
        let (id, means) = listed_stream(&daemon, &device, 60);
        let served = daemon.expect_line(&["camera ov02e10: 1928x1088"]);
        let started = daemon.expect_line(&["camera stream started", "capture 1928x1088"]);
        let pass = id == "ov02e10" && an_image(&means) && served.contains("250000000/8321313");
        eprintln!(
            "ov02e10 {} {id}: {} frames, Y means of the last 10 {:?}; {served}; {started}",
            if pass { "PASS" } else { "FAIL" },
            means.len(),
            &means[means.len().saturating_sub(10)..]
        );
        assert!(pass, "{served}");
    }

    /// A mono sensor is never taken. Beside an unknown
    /// colour sensor, the colour one is listed and streams an image; alone,
    /// no camera is listed (the fix pass: no name the graph lacks), the
    /// journal says why, an open is refused and no image is made up.
    #[test]
    fn a_mono_sensor_is_never_taken() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let both = start("c200-d2", &["--fake-sensor", "mono,unknown"]);
        let (id, means) = listed_stream(&both, &device, 40);
        let listed = both.expect_line(&["camera xx2000:"]);
        drop(both);
        let alone = start("c200-d1", &["--fake-sensor", "mono"]);
        let mut relay = connect(&alone);
        let cameras = relay.list_cameras().unwrap();
        let unread = alone.expect_line(&[
            "the camera graph:",
            "xx0100 6-0010 (monochrome codes only)",
            "no camera listed",
        ]);
        let opened = relay.open_stream(open(1280, 720));
        let pass =
            id == "xx2000" && an_image(&means) && cameras.as_slice().is_empty() && opened.is_err();
        eprintln!(
            "mono {}: with mono,unknown {id} streams (Y means {:?}, {listed}); mono alone: {} camera(s), {unread}; open {opened:?}",
            if pass { "PASS" } else { "FAIL" },
            &means[means.len().saturating_sub(5)..],
            cameras.as_slice().len()
        );
        assert!(pass);
    }

    /// The machine's graph: the daemon on the `media-ctl
    /// -p` print recorded on the machine on 2026-11-19 (the capture crate's
    /// `tests/data/media-ctl-2026-11-19.txt`), read from the file with no
    /// device opened, lists exactly what it lists on the fixture's graph:
    /// one camera, the OV08X40 behind the CVS, today's sizes and rate.
    #[test]
    fn the_machine_s_graph_lists_today_s_ov08x40() {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../capture/tests/data/media-ctl-2026-11-19.txt"
        );
        let machine = start("c200-g1", &["--fake-graph", file]);
        let listed = connect(&machine).list_cameras().unwrap();
        let served = machine.expect_line(&["camera ov08x40:"]);
        drop(machine);
        let fixture = start("c200-g2", &[]);
        let today = connect(&fixture).list_cameras().unwrap();
        drop(fixture);
        let words: Vec<String> = listed
            .as_slice()
            .iter()
            .map(|c| {
                let sizes: Vec<String> = c
                    .sizes
                    .as_slice()
                    .iter()
                    .map(|s| format!("{}x{}", s.width(), s.height()))
                    .collect();
                format!(
                    "{} sizes {} up to {:?}",
                    c.id.as_str(),
                    sizes.join(" "),
                    c.rates.max()
                )
            })
            .collect();
        let pass = listed.as_slice() == today.as_slice()
            && served.contains("3856x2176 16-bit SGRBG10, 200/7 frames a second");
        eprintln!(
            "machine graph {}: listed {words:?}; {served}",
            if pass { "PASS" } else { "FAIL" }
        );
        assert!(pass, "{listed:?} / {today:?}");
    }

    /// Ends `daemon` and gives every line it printed that is still unread.
    fn ended(mut daemon: Daemon) -> Vec<String> {
        let _ = daemon.child.kill();
        let _ = daemon.child.wait();
        daemon.lines.iter().collect()
    }

    /// 8 bits: a colour sensor no file names whose
    /// driver offers 8-bit codes only (the bench's `xx0800`, SGBRG8 at
    /// 1600x1200) is described at 8 bits (black 16) and streams frames to
    /// the client whose mean is neither black nor saturated.
    #[test]
    fn an_8_bit_only_sensor_gives_an_image() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let daemon = start("c200-h", &["--fake-sensor", "unknown8"]);
        let (id, means) = listed_stream(&daemon, &device, 60);
        let lines = ended(daemon);
        let served = lines
            .iter()
            .find(|l| l.contains("camera xx0800: 1600x1200 8-bit SGBRG8"));
        let pass = id == "xx0800" && an_image(&means) && served.is_some();
        eprintln!(
            "8 bits {} {id}: {} frames, Y means of the last 10 {:?}; {served:?}",
            if pass { "PASS" } else { "FAIL" },
            means.len(),
            &means[means.len().saturating_sub(10)..]
        );
        assert!(pass);
    }

    /// A colour sensor no file names whose only path to the CSI2 runs through
    /// the Intel CVS bridge (the bench's `unknown-cvs`), a bridge whose file
    /// does not list it: it is taken, the graph's note says the file does
    /// not list it, the frames are an image, and the journal says once that
    /// the generic starting values of an unmeasured sensor are in force.
    #[test]
    fn an_unknown_sensor_behind_the_intel_cvs_gives_an_image() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let args = ["--fake-sensor", "unknown-cvs", "--data-dir", SHIPPED_DATA];
        let daemon = start("c200-l", &args);
        let (id, means) = listed_stream(&daemon, &device, 60);
        let lines = ended(daemon);
        let noted: Vec<&String> = lines
            .iter()
            .filter(|l| l.contains("does not list"))
            .collect();
        let generic: Vec<&String> = lines
            .iter()
            .filter(|l| l.contains("not measured, generic starting values in force (matrix = 1)"))
            .collect();
        let pass = an_image(&means) && !noted.is_empty() && generic.len() == 1;
        eprintln!(
            "unknown behind the CVS {} {id}: {} frames, Y means of the last 10 {:?}; {noted:?}; {generic:?}",
            if pass { "PASS" } else { "FAIL" },
            means.len(),
            &means[means.len().saturating_sub(10)..]
        );
        assert!(pass, "{lines:?}");
    }

    /// A colour sensor no file names whose driver offers 12-bit Bayer codes
    /// only (the bench's `unknown12`): the capture has no 12-bit packed
    /// lines, so the daemon says the packed lines were refused, goes on with
    /// 16-bit containers, and the frames are an image.
    #[test]
    fn a_12_bit_sensor_gives_an_image_after_packed_lines_are_refused() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let daemon = start("c200-m", &["--fake-sensor", "unknown12"]);
        let (id, means) = listed_stream(&daemon, &device, 60);
        let lines = ended(daemon);
        let refused = lines
            .iter()
            .find(|l| l.contains("packed lines refused") && l.contains("trying 16-bit"));
        let pass = an_image(&means) && refused.is_some();
        eprintln!(
            "12 bits {} {id}: {} frames, Y means of the last 10 {:?}; {refused:?}",
            if pass { "PASS" } else { "FAIL" },
            means.len(),
            &means[means.len().saturating_sub(10)..]
        );
        assert!(pass, "{lines:?}");
    }

    /// A readable graph with no colour sensor (the
    /// bench's mono sensor alone, beside gazed's hm1092): no camera is
    /// listed, no sensor named that is not in the graph, and one journal
    /// line says why.
    #[test]
    fn a_graph_without_a_colour_sensor_lists_no_camera() {
        let daemon = start("c200-i", &["--fake-sensor", "mono"]);
        let cameras = connect(&daemon).list_cameras().unwrap();
        let ids: Vec<String> = cameras
            .as_slice()
            .iter()
            .map(|c| c.id.as_str().to_owned())
            .collect();
        let lines = ended(daemon);
        let why: Vec<&String> = lines
            .iter()
            .filter(|l| l.contains("no camera listed"))
            .collect();
        let pass = ids.is_empty() && why.len() == 1;
        eprintln!(
            "no colour sensor {}: listed {ids:?}; {why:?}",
            if pass { "PASS" } else { "FAIL" }
        );
        assert!(pass, "{lines:?}");
    }

    /// Missing controls: a colour sensor no file names
    /// whose driver has no EXPOSURE and no VBLANK control (the bench's
    /// `xx3000`) streams frames to the client whose mean is neither black
    /// nor saturated, at the frame length the driver runs (1188 lines of
    /// 25 µs), with one journal line per missing control.
    #[test]
    fn a_sensor_without_exposure_and_vblank_gives_an_image() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let daemon = start("c200-j", &["--fake-sensor", "bare"]);
        let (id, means) = listed_stream(&daemon, &device, 60);
        let lines = ended(daemon);
        let missing: Vec<&String> = lines
            .iter()
            .filter(|l| {
                l.contains("xx3000 7-0010: no EXPOSURE control")
                    || l.contains("xx3000 7-0010: no VBLANK control")
            })
            .collect();
        let pass = id == "xx3000" && an_image(&means) && missing.len() == 2;
        eprintln!(
            "no EXPOSURE, no VBLANK {} {id}: {} frames, Y means of the last 10 {:?}; {missing:?}",
            if pass { "PASS" } else { "FAIL" },
            means.len(),
            &means[means.len().saturating_sub(10)..]
        );
        assert!(pass);
    }

    /// N2: the bench's ov02e10 whose driver answers
    /// EBUSY to every query of EXPOSURE and EIO to every query of
    /// ANALOGUE_GAIN, and takes their writes. Neither is held: no "no
    /// EXPOSURE control" line, the loops' control calls go through with
    /// none refused, and the frames are an image. The journal has one line
    /// per unread control naming its errno, once for the stream, not per
    /// frame.
    #[test]
    fn a_passing_query_error_leaves_the_control_driven() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
        let args = [
            "--fake-sensor",
            "ov02e10-busy",
            "--fake-pitch",
            "2432",
            "--data-dir",
            data,
        ];
        let daemon = start("c200-k", &args);
        let (id, means) = listed_stream(&daemon, &device, 60);
        let lines = ended(daemon);
        let count = |needle: &str| lines.iter().filter(|l| l.contains(needle)).count();
        let exposure = count("ov02e10 3-0010: EXPOSURE not read (errno 16");
        let gain = count("ov02e10 3-0010: ANALOGUE_GAIN not read (errno 5");
        let held = count("no EXPOSURE control") + count("no ANALOGUE_GAIN control");
        let loops: Vec<&String> = lines
            .iter()
            .filter(|l| l.contains("camera loops ") && l.contains(" control calls ("))
            .collect();
        let calls = loops.first().and_then(|l| {
            let (head, _) = l.split_once(" control calls (0 refused")?;
            head.rsplit(' ').next()?.parse::<u64>().ok()
        });
        let pass = id == "ov02e10"
            && an_image(&means)
            && (exposure, gain, held) == (1, 1, 0)
            && loops.len() == 1
            && calls.is_some_and(|c| c > 0);
        eprintln!(
            "N2 (passing query errors) {} {id}: {} frames, Y means of the last 10 {:?}; {exposure} EXPOSURE and {gain} ANALOGUE_GAIN lines, {held} held, {calls:?} control calls with none refused",
            if pass { "PASS" } else { "FAIL" },
            means.len(),
            &means[means.len().saturating_sub(10)..]
        );
        assert!(pass, "{loops:?}");
    }

    /// What a stream asked at one fixed rate gave: its frames' durations
    /// and the steps between their timestamps, or the open's refusal.
    type Asked = Result<(Vec<u64>, Vec<u64>), String>;

    /// One stream on the camera the daemon lists first, at
    /// 1280x720 NV12, asked at `num/den` alone, as the relay asks a rate
    /// PipeWire fixed: `count` frames' durations and the steps between
    /// their timestamps, or the refusal of the open.
    fn asked_stream(
        daemon: &Daemon,
        device: &UdmabufDevice,
        (num, den): (u32, u32),
        count: usize,
    ) -> Asked {
        let mut relay = connect(daemon);
        let cameras = relay.list_cameras().unwrap();
        let camera = cameras.as_slice()[0].clone();
        let rate = Fraction::new(num, den).unwrap();
        let open = OpenStream {
            camera: camera.id.clone(),
            rates: FrameRateRange::new(rate, rate).unwrap(),
            ..open(1280, 720)
        };
        let opened = relay.open_stream(open).map_err(|e| e.to_string())?;
        let _ring = Ring::load(&mut relay, opened, device);
        relay.start().unwrap();
        let mut durations = Vec::with_capacity(count);
        let mut stamps = Vec::with_capacity(count);
        for _ in 0..count {
            let frame = frame(&mut relay);
            durations.push(frame.duration_ns.get());
            stamps.push(frame.timestamp_ns);
            relay.release(frame.slot).unwrap();
        }
        relay.stop().unwrap();
        relay.close().unwrap();
        let steps = stamps
            .windows(2)
            .map(|pair| pair[1].saturating_sub(pair[0]))
            .collect();
        Ok((durations, steps))
    }

    /// How far `step` lies from a whole number (at least one) of
    /// `period`s, in ns: a frame the GPU had no time for is skipped, so
    /// two delivered frames may lie several sensor periods apart, never
    /// between two.
    fn off_cadence(step: u64, period: u64) -> u64 {
        let whole = ((step + period / 2) / period).max(1);
        step.abs_diff(whole * period)
    }

    /// The verdict on one daemon, from its journal `lines`: each
    /// `lower` stream opened, every frame's duration is the sensor's
    /// `period` and its timestamps step by whole sensor periods (within
    /// 0.1 % of one: the fake's clock is the sensor model's, and 30/1 on
    /// the ov02e10 is 0.14 % off), with one journal line each saying what
    /// was asked and what is served; the `higher` open is refused, the
    /// journal saying no rate is in both ranges.
    fn judge_rates(
        what: &str,
        period: u64,
        lower: &[((u32, u32), Asked)],
        higher: &Asked,
        lines: &[String],
    ) {
        let at_period = |asked: &Asked| {
            asked.as_ref().is_ok_and(|(durations, steps)| {
                durations.iter().all(|&d| d == period)
                    && steps
                        .iter()
                        .all(|&s| off_cadence(s, period) * 1000 <= period)
            })
        };
        let served: Vec<&String> = lines
            .iter()
            .filter(|l| l.contains(" served at the sensor's "))
            .collect();
        let refused: Vec<&String> = lines
            .iter()
            .filter(|l| l.contains("OpenStream refused"))
            .collect();
        let pass = lower.iter().all(|(_, asked)| at_period(asked))
            && higher.is_err()
            && served.len() == lower.len()
            && refused.len() == 1
            && refused[0].contains("no frame rate in both ranges");
        let shown: Vec<String> = lower
            .iter()
            .map(|((num, den), asked)| match asked {
                Ok((durations, steps)) => format!(
                    "{num}/{den} opened: {} frames, durations {:?}..{:?}, steps {:?}..{:?} ns, at most {:?} ns off the sensor's cadence",
                    durations.len(),
                    durations.iter().min(),
                    durations.iter().max(),
                    steps.iter().min(),
                    steps.iter().max(),
                    steps.iter().map(|&s| off_cadence(s, period)).max()
                ),
                Err(why) => format!("{num}/{den} {why}"),
            })
            .collect();
        eprintln!(
            "{what} {} (period {period} ns): {shown:?}; higher: {higher:?}; served {served:?}; refused {refused:?}",
            if pass { "PASS" } else { "FAIL" }
        );
        assert!(
            pass,
            "{what}: {shown:?}; higher: {higher:?}; served {served:?}; refused {refused:?}"
        );
    }

    /// On the OV08X40 (200/7 frames a second, 35 ms), the
    /// whole-number floor 28/1 the relay offers libwebrtc and a lower
    /// 15/1 open and are served at 200/7; 30/1, above it, is refused.
    #[test]
    fn the_ov08x40_serves_28_and_15_at_its_rate_and_refuses_30() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let daemon = start("c210-a", &[]);
        let lower = [
            ((28, 1), asked_stream(&daemon, &device, (28, 1), 30)),
            ((15, 1), asked_stream(&daemon, &device, (15, 1), 30)),
        ];
        let higher = asked_stream(&daemon, &device, (30, 1), 30);
        let lines = ended(daemon);
        judge_rates("ov08x40", 35_000_000, &lower, &higher, &lines);
    }

    /// On the bench's ov02e10 with its shipped file
    /// (250000000/8321313 frames a second, 33 285 252 ns), the whole-number
    /// floor 30/1 opens and is served at the sensor's rate; 31/1, above
    /// it, is refused.
    #[test]
    fn the_ov02e10_serves_30_at_its_rate_and_refuses_31() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
        let args = [
            "--fake-sensor",
            "ov02e10",
            "--fake-pitch",
            "2432",
            "--data-dir",
            data,
        ];
        let daemon = start("c210-b", &args);
        let lower = [((30, 1), asked_stream(&daemon, &device, (30, 1), 30))];
        let higher = asked_stream(&daemon, &device, (31, 1), 30);
        let lines = ended(daemon);
        judge_rates("ov02e10", 33_285_252, &lower, &higher, &lines);
    }

    /// The shipped data folder.
    const SHIPPED_DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");

    /// A folder of this test's own under the run directory, made empty.
    fn own_dir(name: &str) -> PathBuf {
        let dir = super::run_dir().join(format!("{name}.d"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// `path` as the text of an argument.
    fn arg(path: &Path) -> &str {
        path.to_str().unwrap()
    }

    /// A data folder whose platform file is no platform file: the catalog
    /// the graph walk needs cannot be loaded, so the graph is not read. The
    /// other files, and the measured list, are the daemon's built-in ones.
    fn broken_data(name: &str) -> PathBuf {
        let data = own_dir(name);
        std::fs::create_dir_all(data.join("platforms")).unwrap();
        std::fs::write(data.join("platforms/ipu6.yaml"), "platform: [unfinished\n").unwrap();
        data
    }

    /// A `/sys` of the test's own with the OV08X40's driver folder on the
    /// i2c bus: `bound` to a device (a link named for it, as the kernel
    /// makes one) or loaded and bound to nothing (the `module` link alone).
    fn sys_tree(name: &str, bound: bool) -> PathBuf {
        let root = own_dir(name);
        let driver = root.join("bus/i2c/drivers/ov08x40");
        std::fs::create_dir_all(&driver).unwrap();
        symlink("../../../../module/ov08x40", driver.join("module")).unwrap();
        if bound {
            let device = "i2c-OVTI08F4:00";
            symlink(format!("../../../../devices/{device}"), driver.join(device)).unwrap();
        }
        root
    }

    /// What the daemon's `served` file says now. The file is in place after
    /// any round trip with the daemon: it writes it when it is born, before
    /// it reads a request, and again before it answers a change.
    fn served_state(daemon: &Daemon) -> ServedState {
        let bytes = std::fs::read(&daemon.served).unwrap();
        ServedState::parse(&bytes).unwrap()
    }

    /// The sensor the file names, if it names one.
    fn sensor_of(state: &ServedState) -> Option<&str> {
        state.sensor.as_ref().map(|name| name.as_str())
    }

    /// The id of the camera `event` says was Added.
    fn added_camera(event: Message) -> String {
        match event {
            Message::CameraChanged(changed) if changed.change == CameraChange::Added => {
                changed.camera.id.as_str().to_owned()
            }
            other => panic!("not a camera Added: {:?}", other.kind()),
        }
    }

    /// The ids of the cameras a list holds.
    fn ids_of(cameras: &[hyprnux_camera_stack_proto::CameraInfo]) -> Vec<&str> {
        cameras.iter().map(|camera| camera.id.as_str()).collect()
    }

    /// A colour sensor read in the graph is served. Born, the
    /// daemon serves nothing and its `served` file says so (mode 0600, its
    /// own pid); the first list reads the graph, lists the camera, and the
    /// file names the sensor read. The asking client hears it Added.
    #[test]
    fn a_camera_read_is_served_and_the_file_says_so() {
        let args = [
            "--fake-sensor",
            "ov02e10",
            "--fake-pitch",
            "2432",
            "--data-dir",
            SHIPPED_DATA,
        ];
        let daemon = start("c259-a", &args);
        let mut relay = connect(&daemon);
        let born = served_state(&daemon);
        let mode = std::fs::metadata(&daemon.served)
            .unwrap()
            .permissions()
            .mode();
        let cameras = relay.list_cameras().unwrap();
        let read = served_state(&daemon);
        assert!(!born.serves, "{born:?}");
        assert_eq!(born.reason, Reason::Unread);
        assert_eq!(sensor_of(&born), None);
        assert!(born.colour.is_none(), "{born:?}");
        assert_eq!(born.pid, daemon.child.id());
        assert_eq!(mode & 0o777, 0o600);
        assert_eq!(ids_of(cameras.as_slice()), ["ov02e10"]);
        assert!(read.serves, "{read:?}");
        assert_eq!(read.reason, Reason::Ok);
        assert_eq!(sensor_of(&read), Some("ov02e10"));
        assert!(read.colour.is_some(), "{read:?}");
        assert_eq!(read.pid, daemon.child.id());
        // The shipped data holds sensor-defaults/ov02e10.toml:
        // born, the daemon serves nothing and says the common defaults.
        assert_eq!(born.defaults, Defaults::Common);
        assert_eq!(read.defaults, Defaults::Sensor, "{read:?}");
        assert_eq!(added_camera(relay.next_event().unwrap()), "ov02e10");
    }

    /// A graph read with no colour sensor in it serves nothing,
    /// and the file says why: `no-camera`, not that the graph was unread.
    #[test]
    fn a_graph_without_a_colour_sensor_says_no_camera() {
        let daemon = start("c259-b", &["--fake-sensor", "mono"]);
        let mut relay = connect(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let state = served_state(&daemon);
        assert!(cameras.as_slice().is_empty());
        assert!(!state.serves, "{state:?}");
        assert_eq!(state.reason, Reason::NoCamera);
        assert_eq!(sensor_of(&state), None);
        assert!(state.colour.is_none(), "{state:?}");
        assert_eq!(state.defaults, Defaults::Common);
    }

    /// Files the graph walk needs that cannot be loaded give an
    /// unread graph. With no `/sys` tree to say the driver is bound, nothing
    /// is served, the file says `unread`, and the journal says why.
    #[test]
    fn a_graph_that_cannot_be_read_serves_nothing_and_says_unread() {
        let data = broken_data("c259-c");
        let daemon = start("c259-c", &["--data-dir", arg(&data)]);
        let mut relay = connect(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let state = served_state(&daemon);
        daemon.expect_line(&["the camera graph:", "no camera listed"]);
        assert!(cameras.as_slice().is_empty());
        assert!(!state.serves, "{state:?}");
        assert_eq!(state.reason, Reason::Unread);
        assert_eq!(sensor_of(&state), None);
        assert!(state.colour.is_none(), "{state:?}");
    }

    /// The graph cannot be read, but the OV08X40 is measured
    /// and its driver is bound to a device in the tree `--sys-root` names:
    /// the phantom camera is listed, and the file says `serves=yes` with the
    /// reason `unread` and no sensor (none was read).
    #[test]
    fn the_phantom_is_kept_while_its_driver_is_bound() {
        let data = broken_data("c259-d");
        let sys = sys_tree("c259-d-sys", true);
        let args = ["--data-dir", arg(&data), "--sys-root", arg(&sys)];
        let daemon = start("c259-d", &args);
        let mut relay = connect(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let state = served_state(&daemon);
        daemon.expect_line(&["serving ov08x40 without a read"]);
        assert_eq!(ids_of(cameras.as_slice()), ["ov08x40"]);
        assert!(state.serves, "{state:?}");
        assert_eq!(state.reason, Reason::Unread);
        assert_eq!(sensor_of(&state), None);
        assert!(state.colour.is_some(), "{state:?}");
    }

    /// The file says `quad` from the sensor served, before any
    /// stream. A daemon that serves nothing says nothing; the OV02E10 read in
    /// the graph has no pattern field (`quad=no`).
    #[test]
    fn a_sensor_without_a_quad_field_says_no_and_nothing_served_says_nothing() {
        let args = [
            "--fake-sensor",
            "ov02e10",
            "--fake-pitch",
            "2432",
            "--data-dir",
            SHIPPED_DATA,
        ];
        let daemon = start("c259-quad-a", &args);
        let mut relay = connect(&daemon);
        let born = served_state(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let read = served_state(&daemon);
        assert_eq!(ids_of(cameras.as_slice()), ["ov02e10"]);
        assert_eq!(born.quad, None, "{born:?}");
        assert_eq!(read.quad, Some(false), "{read:?}");
    }

    /// The phantom is the OV08X40, which has a pattern field:
    /// `quad=yes`, with no stream and no read of the graph.
    #[test]
    fn the_phantom_says_quad_yes_before_any_stream() {
        let data = broken_data("c259-quad-b");
        let sys = sys_tree("c259-quad-b-sys", true);
        let args = ["--data-dir", arg(&data), "--sys-root", arg(&sys)];
        let daemon = start("c259-quad-b", &args);
        let mut relay = connect(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let state = served_state(&daemon);
        assert_eq!(ids_of(cameras.as_slice()), ["ov08x40"]);
        assert!(state.serves, "{state:?}");
        assert_eq!(state.quad, Some(true), "{state:?}");
    }

    /// The same unread graph with the driver loaded and bound
    /// to nothing (its folder holds the `module` link alone): no phantom.
    #[test]
    fn a_driver_bound_to_nothing_keeps_no_phantom() {
        let data = broken_data("c259-e");
        let sys = sys_tree("c259-e-sys", false);
        let args = ["--data-dir", arg(&data), "--sys-root", arg(&sys)];
        let daemon = start("c259-e", &args);
        let mut relay = connect(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let state = served_state(&daemon);
        assert!(cameras.as_slice().is_empty());
        assert!(!state.serves, "{state:?}");
        assert_eq!(state.reason, Reason::Unread);
        assert!(state.colour.is_none(), "{state:?}");
    }

    /// The OV08X40 behind the CVS while the drivers are the kernel's own
    /// (`--fake-stock-drivers`): no camera is listed, no stream can be
    /// opened (so no image is served), the file says `stock-driver` and the
    /// journal says why. Without the switch the same daemon lists the
    /// camera and says `ok`.
    #[test]
    fn the_kernel_s_own_drivers_behind_the_cvs_serve_no_camera_and_say_stock_driver() {
        let args = ["--fake-stock-drivers", "--data-dir", SHIPPED_DATA];
        let daemon = start("c307-a", &args);
        let mut relay = connect(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let state = served_state(&daemon);
        let line = daemon.expect_line(&[
            "ov08x40 behind Intel CVS: refused, intel_cvs is not the DKMS build",
            "the camera light would not turn on. Update the system, then restart.",
        ]);
        assert!(cameras.as_slice().is_empty(), "{line}");
        assert!(!state.serves, "{state:?}");
        assert_eq!(state.reason, Reason::StockDriver);
        assert_eq!(sensor_of(&state), None);
        assert!(state.colour.is_none(), "{state:?}");
        assert!(state.render().contains("reason=stock-driver\n"));
        let opened = relay.open_stream(open(1280, 720));
        assert!(
            matches!(opened, Err(FakeError::Refused(RefuseReason::UnknownCamera))),
            "a stream opened on a camera the guard refused"
        );
        // Asked again, it is read again and refused again.
        assert!(relay.list_cameras().unwrap().as_slice().is_empty());
        assert_eq!(served_state(&daemon).reason, Reason::StockDriver);

        let args = ["--data-dir", SHIPPED_DATA];
        let daemon = start("c307-b", &args);
        let cameras = connect(&daemon).list_cameras().unwrap();
        let state = served_state(&daemon);
        assert_eq!(ids_of(cameras.as_slice()), ["ov08x40"]);
        assert!(state.serves, "{state:?}");
        assert_eq!(state.reason, Reason::Ok);
    }

    /// The drivers change after the camera was listed: the fake says DKMS
    /// until a file exists (`--fake-stock-drivers-when`), the camera is
    /// listed, the file is created, and the guard that stands at the start
    /// of the stream refuses it. The `served` file then says `stock-driver`
    /// at once, the journal says why, and the next list gives no camera.
    /// The start goes as far as the GPU before the guard asks again, so the
    /// test takes the GPU's turn.
    #[test]
    fn the_kernel_s_own_drivers_found_at_the_start_refuse_the_stream_and_say_stock_driver() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let when = super::run_dir().join("c307-g.stock");
        let _ = std::fs::remove_file(&when);
        let args = [
            "--fake-stock-drivers-when",
            arg(&when),
            "--data-dir",
            SHIPPED_DATA,
        ];
        let daemon = start("c307-g", &args);
        let mut relay = connect(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let listed = served_state(&daemon);
        assert_eq!(ids_of(cameras.as_slice()), ["ov08x40"]);
        assert!(listed.serves, "{listed:?}");
        assert_eq!(listed.reason, Reason::Ok);

        // The kernel's own drivers are loaded from now on.
        std::fs::write(&when, "").unwrap();
        let opened = relay.open_stream(open(1280, 720)).unwrap();
        let _ring = Ring::load(&mut relay, opened, &device);
        let started = relay.start();
        assert!(
            matches!(
                started,
                Err(FakeError::Refused(RefuseReason::UnknownCamera))
            ),
            "a stream started on drivers the guard refuses: {started:?}"
        );
        let line = daemon.expect_line(&[
            "ov08x40 behind Intel CVS: refused, intel_cvs is not the DKMS build",
            "the camera light would not turn on. Update the system, then restart.",
        ]);
        // The file says it before anyone asks for the list again.
        let state = served_state(&daemon);
        assert!(!state.serves, "{line}: {state:?}");
        assert_eq!(state.reason, Reason::StockDriver);
        assert_eq!(sensor_of(&state), None);
        assert!(state.render().contains("reason=stock-driver\n"));
        relay.close().unwrap();

        // Asked again, the camera is read again: none is listed.
        assert!(relay.list_cameras().unwrap().as_slice().is_empty());
        assert_eq!(served_state(&daemon).reason, Reason::StockDriver);
        let _ = std::fs::remove_file(&when);
    }

    /// A sensor straight on a CSI2 receiver has no bridge: the switch asks
    /// nothing of it and it is listed.
    #[test]
    fn a_sensor_behind_no_bridge_is_served_with_the_kernel_s_own_drivers() {
        let args = [
            "--fake-stock-drivers",
            "--fake-sensor",
            "ov02e10",
            "--fake-pitch",
            "2432",
            "--data-dir",
            SHIPPED_DATA,
        ];
        let daemon = start("c307-c", &args);
        let cameras = connect(&daemon).list_cameras().unwrap();
        let state = served_state(&daemon);
        assert_eq!(ids_of(cameras.as_slice()), ["ov02e10"]);
        assert_eq!(state.reason, Reason::Ok);
    }

    /// The OV08X40 straight on CSI2 4 with no CVS in the graph (the
    /// `ov08x40-direct` bench: the kernel's driver named the bridge another
    /// way, or failed to register it), the CVS's driver loaded (the fake
    /// says every module is) and the drivers the kernel's own
    /// (`--fake-stock-drivers`): no camera is listed, no stream opens, the
    /// file says `stock-driver` and the journal names the loaded driver and
    /// no bridge. Without the switch the same bench is served as any
    /// camera.
    #[test]
    fn the_ov08x40_straight_on_the_receiver_with_the_kernel_s_own_drivers_is_refused() {
        let args = [
            "--fake-stock-drivers",
            "--fake-sensor",
            "ov08x40-direct",
            "--fake-pitch",
            "4864",
            "--data-dir",
            SHIPPED_DATA,
        ];
        let daemon = start("c307-e", &args);
        let mut relay = connect(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let state = served_state(&daemon);
        let line = daemon.expect_line(&[
            "ov08x40: refused, intel_cvs is loaded and intel_cvs is not the DKMS build",
            "the camera light would not turn on. Update the system, then restart.",
        ]);
        assert!(!line.contains("behind"), "{line}");
        assert!(cameras.as_slice().is_empty(), "{line}");
        assert!(!state.serves, "{state:?}");
        assert_eq!(state.reason, Reason::StockDriver);
        assert_eq!(sensor_of(&state), None);
        assert!(state.colour.is_none(), "{state:?}");
        let opened = relay.open_stream(open(1280, 720));
        assert!(
            matches!(opened, Err(FakeError::Refused(RefuseReason::UnknownCamera))),
            "a stream opened on a camera the guard refused"
        );

        let args = [
            "--fake-sensor",
            "ov08x40-direct",
            "--fake-pitch",
            "4864",
            "--data-dir",
            SHIPPED_DATA,
        ];
        let daemon = start("c307-f", &args);
        let cameras = connect(&daemon).list_cameras().unwrap();
        let state = served_state(&daemon);
        assert_eq!(ids_of(cameras.as_slice()), ["ov08x40"]);
        assert!(state.serves, "{state:?}");
        assert_eq!(state.reason, Reason::Ok);
        assert_eq!(sensor_of(&state), Some("ov08x40"));
    }

    /// A colour sensor no file names behind the CVS (the `unknown-cvs`
    /// bench: the bridge file does not list it, the graph passes it with its
    /// own modes) while the drivers are the kernel's own
    /// (`--fake-stock-drivers`): the guard holds it as any sensor behind that
    /// bridge, so no camera is listed, no stream opens, the file says
    /// `stock-driver` and the journal names the sensor and the bridge.
    #[test]
    fn an_unknown_sensor_behind_the_cvs_with_the_kernel_s_own_drivers_is_refused() {
        let args = [
            "--fake-stock-drivers",
            "--fake-sensor",
            "unknown-cvs",
            "--data-dir",
            SHIPPED_DATA,
        ];
        let daemon = start("c200-n", &args);
        let mut relay = connect(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let state = served_state(&daemon);
        let line = daemon.expect_line(&[
            "xx2100 behind Intel CVS: refused, intel_cvs is not the DKMS build",
            "the camera light would not turn on. Update the system, then restart.",
        ]);
        assert!(cameras.as_slice().is_empty(), "{line}");
        assert!(!state.serves, "{state:?}");
        assert_eq!(state.reason, Reason::StockDriver);
        assert_eq!(sensor_of(&state), None);
        assert!(state.colour.is_none(), "{state:?}");
        let opened = relay.open_stream(open(1280, 720));
        assert!(
            matches!(opened, Err(FakeError::Refused(RefuseReason::UnknownCamera))),
            "a stream opened on a camera the guard refused"
        );
    }

    /// The phantom OV08X40 (the graph unread, the driver bound) is not
    /// listed when the guard would refuse the OV08X40: the files that say
    /// which drivers it needs are the compiled-in ones, since the data
    /// folder here does not load.
    #[test]
    fn the_phantom_is_not_listed_when_the_guard_refuses_the_ov08x40() {
        let data = broken_data("c307-d");
        let sys = sys_tree("c307-d-sys", true);
        let args = [
            "--fake-stock-drivers",
            "--data-dir",
            arg(&data),
            "--sys-root",
            arg(&sys),
        ];
        let daemon = start("c307-d", &args);
        let mut relay = connect(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let state = served_state(&daemon);
        daemon.expect_line(&[
            "ov08x40: refused, intel_cvs is loaded and intel_cvs is not the DKMS build",
            "the camera light would not turn on. Update the system, then restart.",
        ]);
        assert!(cameras.as_slice().is_empty());
        assert!(!state.serves, "{state:?}");
        assert_eq!(state.reason, Reason::StockDriver);
        assert_eq!(sensor_of(&state), None);
    }

    /// A camera that appears is told to every client that may
    /// list, the one that asked included. The graph is unread (nothing is
    /// served, nothing is said); the platform file is mended by copying the
    /// shipped one over the broken one; the next list reads the graph, and
    /// the relay and a control client each hear the camera Added, first.
    #[test]
    fn a_camera_that_appears_is_told_to_every_client_that_lists() {
        let data = broken_data("c259-f");
        let daemon = start("c259-f", &["--data-dir", arg(&data)]);
        let mut relay = connect(&daemon);
        let mut control = connect_as(&daemon, Role::Control);
        let before = relay.list_cameras().unwrap();
        let unread = served_state(&daemon);
        std::fs::copy(
            format!("{SHIPPED_DATA}/platforms/ipu6.yaml"),
            data.join("platforms/ipu6.yaml"),
        )
        .unwrap();
        let after = relay.list_cameras().unwrap();
        let read = served_state(&daemon);
        assert!(before.as_slice().is_empty());
        assert!(!unread.serves, "{unread:?}");
        assert_eq!(unread.reason, Reason::Unread);
        assert_eq!(ids_of(after.as_slice()), ["ov08x40"]);
        assert!(read.serves, "{read:?}");
        assert_eq!(read.reason, Reason::Ok);
        assert_eq!(sensor_of(&read), Some("ov08x40"));
        assert_eq!(added_camera(relay.next_event().unwrap()), "ov08x40");
        assert_eq!(added_camera(control.next_event().unwrap()), "ov08x40");
        // No defaults file for the OV08X40, in this folder or the package's.
        assert_eq!(read.defaults, Defaults::Common);
    }

    /// A data folder that reads the graph (the shipped platform file) and
    /// holds `sensor-defaults/ov08x40.toml` with `text`.
    fn data_with_defaults(name: &str, text: &str) -> PathBuf {
        let data = broken_data(name);
        std::fs::copy(
            format!("{SHIPPED_DATA}/platforms/ipu6.yaml"),
            data.join("platforms/ipu6.yaml"),
        )
        .unwrap();
        std::fs::create_dir_all(data.join("sensor-defaults")).unwrap();
        std::fs::write(data.join("sensor-defaults/ov08x40.toml"), text).unwrap();
        data
    }

    /// A defaults file for the camera served, with a good
    /// key, is in force: the `served` file says `defaults=sensor`, whatever
    /// the data folder is (a file of its own here, a phantom's none).
    #[test]
    fn a_defaults_file_for_the_camera_served_is_said_in_the_file() {
        let data = data_with_defaults("c259-g", "gamma = 2.5\n");
        let daemon = start("c259-g", &["--data-dir", arg(&data)]);
        let mut relay = connect(&daemon);
        let born = served_state(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let read = served_state(&daemon);
        assert_eq!(born.defaults, Defaults::Common);
        assert_eq!(ids_of(cameras.as_slice()), ["ov08x40"]);
        assert!(read.serves, "{read:?}");
        assert_eq!(sensor_of(&read), Some("ov08x40"));
        assert_eq!(read.defaults, Defaults::Sensor, "{read:?}");
        let text = std::fs::read_to_string(&daemon.served).unwrap();
        assert!(text.contains("defaults=sensor"), "{text}");
    }

    /// A defaults file that holds no good key (a manual
    /// pose alone) is no level in force: the file says `common`.
    #[test]
    fn a_defaults_file_with_no_good_key_says_common() {
        let data = data_with_defaults("c259-h", "exposure = \"manual\"\nexposure-us = 5000\n");
        let daemon = start("c259-h", &["--data-dir", arg(&data)]);
        let mut relay = connect(&daemon);
        let cameras = relay.list_cameras().unwrap();
        let read = served_state(&daemon);
        assert_eq!(ids_of(cameras.as_slice()), ["ov08x40"]);
        assert_eq!(read.defaults, Defaults::Common, "{read:?}");
        let text = std::fs::read_to_string(&daemon.served).unwrap();
        assert!(text.contains("defaults=common"), "{text}");
    }

    /// The `--fake-sensor ov02e10` arguments of the E4 process tests, with
    /// an empty config folder of the test's own (no machine file reads).
    fn ov02e10_args(config: &Path) -> Vec<&str> {
        vec![
            "--fake-sensor",
            "ov02e10",
            "--fake-pitch",
            "2432",
            "--data-dir",
            SHIPPED_DATA,
            "--config-dir",
            arg(config),
        ]
    }

    /// One stream on the camera the daemon lists first, at 1280x720, with
    /// the relay's settings `options`: after `count` frames, the mean of
    /// the Y, U and V samples of the last one and the `served` file as it
    /// stands while that stream runs.
    fn stream_colour(
        daemon: &Daemon,
        device: &UdmabufDevice,
        options: &str,
        count: usize,
    ) -> ([f64; 3], ServedState) {
        let mut relay = connect(daemon);
        let cameras = relay.list_cameras().unwrap();
        let camera = cameras.as_slice()[0].clone();
        let rate = camera.rates.max();
        let mut open = OpenStream {
            camera: camera.id.clone(),
            rates: FrameRateRange::new(rate, rate).unwrap(),
            ..open(1280, 720)
        };
        open.options = StreamOptions::new(options.into()).unwrap();
        let opened = relay.open_stream(open).unwrap();
        let ring = Ring::load(&mut relay, opened, device);
        relay.start().unwrap();
        for _ in 1..count {
            let frame = frame(&mut relay);
            relay.release(frame.slot).unwrap();
        }
        let last = frame(&mut relay);
        let state = served_state(daemon);
        let bytes = ring.read(last.slot);
        let size = opened.layout.size();
        let (w, h) = (usize::from(size.width()), usize::from(size.height()));
        let planes = opened.layout.planes();
        let (mut y, mut u, mut v) = ((0u64, 0u64), (0u64, 0u64), (0u64, 0u64));
        for row in (0..h).step_by(2) {
            let at = planes[0].offset as usize + row * planes[0].stride as usize;
            for &sample in bytes[at..at + w].iter().step_by(2) {
                y = (y.0 + u64::from(sample), y.1 + 1);
            }
        }
        for row in 0..h / 2 {
            let at = planes[1].offset as usize + row * planes[1].stride as usize;
            for pair in bytes[at..at + w].as_chunks::<2>().0 {
                u = (u.0 + u64::from(pair[0]), u.1 + 1);
                v = (v.0 + u64::from(pair[1]), v.1 + 1);
            }
        }
        relay.release(last.slot).unwrap();
        relay.stop().unwrap();
        relay.close().unwrap();
        let mean = |(sum, count): (u64, u64)| sum as f64 / count as f64;
        ([mean(y), mean(u), mean(v)], state)
    }

    /// The ov02e10 has no colour matrix in its data, so
    /// the generic one answers a non-zero `matrix` (it did nothing before
    /// E4). On the same fake scene, `matrix = 1` gives another image than
    /// `matrix = 0`: the means of Y, U and V differ by more than half a
    /// code in total. At 0 the path is the neutral one.
    #[test]
    fn a_sensor_with_no_colour_data_takes_the_generic_matrix() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let config = own_dir("c259-i-cfg");
        let daemon = start("c259-i", &ov02e10_args(&config));
        let (plain, _) = stream_colour(&daemon, &device, "matrix = 0\n", 90);
        let (matrixed, _) = stream_colour(&daemon, &device, "matrix = 1\n", 90);
        let moved: f64 = plain
            .iter()
            .zip(&matrixed)
            .map(|(was, now)| (was - now).abs())
            .sum();
        eprintln!("generic matrix: matrix 0 {plain:?} matrix 1 {matrixed:?} moved {moved:.2}");
        assert!(moved > 0.5, "{plain:?} {matrixed:?}");
    }

    /// The `clamp` line. A manual `gain` of 30 is beyond
    /// the ov02e10's analogue bound (248/16 = 15.5): while that stream
    /// runs, the `served` file says `clamp=yes`. A gain of 2 is inside the
    /// bound: `clamp=no`. The daemon's handling of the value is unchanged.
    #[test]
    fn a_manual_gain_beyond_the_sensor_says_clamp_yes() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let config = own_dir("c259-j-cfg");
        let daemon = start("c259-j", &ov02e10_args(&config));
        let manual =
            |gain: u32| format!("exposure = \"manual\"\nexposure-us = 10000\ngain = {gain}\n");
        let (_, beyond) = stream_colour(&daemon, &device, &manual(30), 30);
        let (_, inside) = stream_colour(&daemon, &device, &manual(2), 30);
        assert_eq!(beyond.clamp, Some(true), "{beyond:?}");
        assert_eq!(inside.clamp, Some(false), "{inside:?}");
    }

    /// The `digital` line. Born, nothing says whether the
    /// sensor has a digital gain, so the file omits the line; once a stream
    /// has started, the ov02e10 (it has the control) says `digital=yes`.
    /// Born, `clamp` is not known either (the line is omitted); it is
    /// known while a stream runs. The file after the stream's end is not
    /// read for `clamp`: the daemon drops it a moment after the close.
    #[test]
    fn the_served_file_says_digital_once_a_stream_started() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let config = own_dir("c259-k-cfg");
        let daemon = start("c259-k", &ov02e10_args(&config));
        // The file is in place once the daemon answered a connection.
        let born = {
            let _relay = connect(&daemon);
            served_state(&daemon)
        };
        let (_, running) = stream_colour(&daemon, &device, "", 30);
        let text = std::fs::read_to_string(&daemon.served).unwrap();
        assert_eq!(born.digital, None, "{born:?}");
        assert_eq!(born.clamp, None, "{born:?}");
        assert_eq!(running.digital, Some(true), "{running:?}");
        assert!(running.clamp.is_some(), "{running:?}");
        assert!(text.contains("digital=yes"), "{text}");
    }

    /// One stream like [`stream_colour`]'s (the camera listed first, at
    /// 1280x720, the relay's settings `options`): the checksum of the
    /// NV12 bytes of the last of `count` frames, and the daemon's
    /// `processing:` line of that stream.
    fn stream_last_frame(
        daemon: &Daemon,
        device: &UdmabufDevice,
        options: &str,
        count: usize,
    ) -> (u64, String) {
        let mut relay = connect(daemon);
        let cameras = relay.list_cameras().unwrap();
        let camera = cameras.as_slice()[0].clone();
        let rate = camera.rates.max();
        let mut open = OpenStream {
            camera: camera.id.clone(),
            rates: FrameRateRange::new(rate, rate).unwrap(),
            ..open(1280, 720)
        };
        open.options = StreamOptions::new(options.into()).unwrap();
        let opened = relay.open_stream(open).unwrap();
        let ring = Ring::load(&mut relay, opened, device);
        relay.start().unwrap();
        for _ in 1..count {
            let frame = frame(&mut relay);
            relay.release(frame.slot).unwrap();
        }
        let last = frame(&mut relay);
        let sum = ring.checksum(last.slot, &opened);
        relay.release(last.slot).unwrap();
        relay.stop().unwrap();
        relay.close().unwrap();
        (sum, daemon.expect_line(&["processing: "]))
    }

    /// `treatment = "light"` on a sensor the light path does
    /// not serve (the ov02e10: not the packed lines of the OV08X40) runs
    /// the economy profile. The journal names it and the light path's
    /// reason; `detail` (smooth, sharp) changes the picture; the values of
    /// the balanced processing (vibrance, sharpness, denoise, strength over
    /// time, site pattern, reduction) change nothing, while under
    /// `balanced` the same values do change it. The exposure and the white
    /// balance are manual, so that the frames of two streams are the same.
    #[test]
    fn light_without_the_light_path_runs_the_economy() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        const COUNT: usize = 40;
        let device = udmabuf_device();
        let config = own_dir("c259-l-cfg");
        let daemon = start("c259-l", &ov02e10_args(&config));
        let fixed = "exposure = \"manual\"\nexposure-us = 10000\ngain = 2\n\
                     white-balance = \"manual\"\neven-light = \"off\"\n";
        let balanced_only = "vibrance = 1\nsharpness = 3\ndenoise = 2\n\
                             temporal-strength = 1.8\nsite-pattern = false\n\
                             reduction = \"footprint\"\n";
        let run = |treatment: &str, detail: &str, extra: &str| {
            let options =
                format!("{fixed}treatment = \"{treatment}\"\ndetail = \"{detail}\"\n{extra}");
            stream_last_frame(&daemon, &device, &options, COUNT)
        };
        let natural = run("light", "natural", "");
        let natural_loud = run("light", "natural", balanced_only);
        let smooth = run("light", "smooth", "");
        let smooth_loud = run("light", "smooth", balanced_only);
        let sharp = run("light", "sharp", "");
        let sharp_loud = run("light", "sharp", balanced_only);
        let balanced = run("balanced", "auto", "");
        let balanced_loud = run("balanced", "auto", balanced_only);
        for (name, (sum, line)) in [
            ("natural", &natural),
            ("natural, loud", &natural_loud),
            ("smooth", &smooth),
            ("smooth, loud", &smooth_loud),
            ("sharp", &sharp),
            ("sharp, loud", &sharp_loud),
        ] {
            eprintln!("economy profile {name}: {sum:016x}; {line}");
            // The journal names the profile, with the light path's reason.
            assert!(
                line.contains("the full pipeline as the economy profile: "),
                "{name}: {line}"
            );
            assert!(line.contains("the light path"), "{name}: {line}");
        }
        for (name, (_, line)) in [("balanced", &balanced), ("balanced, loud", &balanced_loud)] {
            assert!(
                line.contains("the full pipeline") && !line.contains("economy"),
                "{name}: {line}"
            );
        }
        // Nothing of the balanced processing acts under the profile.
        assert_eq!(natural.0, natural_loud.0, "natural: a hidden value acted");
        assert_eq!(smooth.0, smooth_loud.0, "smooth: a hidden value acted");
        assert_eq!(sharp.0, sharp_loud.0, "sharp: a hidden value acted");
        // `detail` acts, one step at a time.
        assert_ne!(natural.0, smooth.0, "smooth does not change natural");
        assert_ne!(natural.0, sharp.0, "sharp does not change natural");
        assert_ne!(smooth.0, sharp.0, "sharp does not change smooth");
        // Under `balanced`, the same values do act: the picture above had
        // them to ignore.
        assert_ne!(balanced.0, balanced_loud.0, "balanced ignores its values");
    }

    /// The gain raises the light path's `detail`, and its fall gives the
    /// person's choice back, on one stream that never stops: a manual
    /// exposure whose `gain` the machine's `config.toml` moves (5, 12, then
    /// 1), under `treatment = "light"` and `detail = "sharp"`. A gain of 5
    /// takes `sharp` to `natural`, a gain of 12 takes it to `smooth`: each a
    /// pass built beside the running one, with a journal line that says the
    /// gain imposes the detail. The gain back at 1 brings `sharp` back,
    /// with a line that no longer says so.
    #[test]
    fn the_gain_raises_the_light_paths_detail_and_its_fall_gives_it_back() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let config = own_dir("gfl-cfg");
        let file = config.join("config.toml");
        let aside = config.join("config.toml.new");
        let held = "exposure = \"manual\"\nexposure-us = 10000\nwhite-balance = \"manual\"\n\
                    even-light = \"off\"\ntreatment = \"light\"\ndetail = \"sharp\"\n";
        // Written aside and renamed, so that no read sees a half-written
        // file (an empty one is a good file: the balanced processing).
        let put = |gain: u32| {
            std::fs::write(&aside, format!("{held}gain = {gain}\n")).unwrap();
            std::fs::rename(&aside, &file).unwrap();
        };
        put(1);
        let daemon = start(
            "gfl",
            &["--config-dir", arg(&config), "--data-dir", SHIPPED_DATA],
        );
        let mut relay = connect(&daemon);
        let opened = relay.open_stream(open(1280, 720)).unwrap();
        let ring = Ring::load(&mut relay, opened, &device);
        relay.start().unwrap();
        let mut live = Running {
            daemon: &daemon,
            relay,
            ring,
            opened,
            means: Vec::new(),
            chroma: Vec::new(),
            log: Vec::new(),
        };
        // The start: the person's choice, no floor.
        let lines = live.until(&["processing: "], 30);
        let start = lines.last().unwrap();
        assert!(
            start.contains("the light path (")
                && start.contains("detail sharp, temporal on")
                && !start.contains("because of the gain"),
            "{start}"
        );
        for _ in 0..30 {
            live.frame();
        }

        put(5);
        let (built, _) = live.rebuilt("the gain's detail floor");
        assert!(
            built.contains("detail natural, temporal on")
                && built.contains("detail natural because of the gain (asked: sharp)")
                && built.contains("it takes over at the next frame boundary"),
            "{built}"
        );
        put(12);
        let (built, _) = live.rebuilt("the gain's detail floor");
        assert!(
            built.contains("detail smooth, temporal on")
                && built.contains("detail smooth because of the gain (asked: sharp)"),
            "{built}"
        );
        put(1);
        let (built, _) = live.rebuilt("the gain's detail floor");
        assert!(
            built.contains("the light path (")
                && built.contains("detail sharp, temporal on")
                && !built.contains("because of the gain"),
            "{built}"
        );

        let Running {
            mut relay, means, ..
        } = live;
        relay.stop().unwrap();
        relay.close().unwrap();
        let rebuilds = daemon.expect_line(&["live rebuilds "]);
        assert!(rebuilds.contains(" 3 built, 0 failed"), "{rebuilds}");
        eprintln!(
            "G PASS the gain's detail steps, {} frames from sequence {} to {}: {rebuilds}",
            means.len(),
            means[0].0,
            means[means.len() - 1].0
        );
    }

    /// `treatment = "light"` on a stream that is not NV12 runs the full
    /// pipeline with every setting, in place of the economy profile: the
    /// journal says so, with the light path's reason.
    #[test]
    fn light_on_a_stream_that_is_not_nv12_runs_the_full_pipeline() {
        let Some(_gpu) = intel_only() else {
            return;
        };
        let device = udmabuf_device();
        let daemon = start("gfl-bgra", &[]);
        let mut relay = connect(&daemon);
        let mut request = OpenStream {
            format: PixelFormat::Bgra,
            ..open(1280, 720)
        };
        request.options =
            StreamOptions::new("treatment = \"light\"\ndetail = \"sharp\"\ndenoise = 2\n".into())
                .unwrap();
        let opened = relay.open_stream(request).unwrap();
        let _ring = Ring::load(&mut relay, opened, &device);
        relay.start().unwrap();
        for _ in 0..20 {
            let frame = frame(&mut relay);
            relay.release(frame.slot).unwrap();
        }
        relay.stop().unwrap();
        relay.close().unwrap();
        let line = daemon.expect_line(&["processing: "]);
        assert!(
            line.contains("the full pipeline with all the settings (detail is the light path's): ")
                && line.contains("not Bgra")
                && !line.contains("economy"),
            "{line}"
        );
    }
}

/// N15: a build without `fake-camera` refuses the fake with exit 64.
#[cfg(not(feature = "fake-camera"))]
#[test]
fn n15_the_fake_is_refused_without_the_feature() {
    let mut daemon = Daemon::spawn("s4-n15", &["--pipeline", "fake:steady"]);
    let status = daemon.child.wait().unwrap();
    let mut lines = Vec::new();
    while let Ok(line) = daemon.lines.recv() {
        lines.push(line);
    }
    let pass = status.code() == Some(64) && lines.len() == 1 && lines[0].contains("fake-camera");
    eprintln!(
        "N15 {} exit {:?}, {} stderr line(s): {:?}",
        if pass { "PASS" } else { "FAIL" },
        status.code(),
        lines.len(),
        lines
    );
    assert!(pass);
}
