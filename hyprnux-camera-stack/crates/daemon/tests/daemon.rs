//! The daemon binary, `--pipeline virtual`, served over its socket to fake
//! relays in this process (no PipeWire): connection caps, open/close cycles
//! without a leaked descriptor or mapping, the test frame's lines, and two
//! measurements (`--ignored`, best with `--release`): wake-ups while idle,
//! CPU time per frame.
//!
//! Sockets go under `HYPRNUX_CAMERA_TEST_RUN_DIR` (else Cargo's per-target
//! scratch directory). The daemon is counted through /proc/<pid>:
//! `task/*/schedstat` (CPU ns run, run periods: one per wake-up) and `fd/`,
//! `maps`.

#[cfg(test)]
mod binary {
    use std::io::{BufRead, BufReader};
    use std::os::fd::{AsFd, OwnedFd};
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Stdio};
    use std::sync::mpsc::{self, Receiver};
    use std::thread;
    use std::time::Instant;

    use hyprnux_camera_stack_proto::testing::{open_720p, FakeRelay};
    use hyprnux_camera_stack_proto::{
        AddBuffers, Connection, FrameReady, MemoryKind, Message, Role, SlotBuffer, SocketPath,
        StreamOpened,
    };
    use hyprnux_camera_stack_uapi::{
        EventSet, FrameClock, MappedMemfd, SealedMemfd, UdmabufDevice, UDMABUF_DEVICE,
    };

    /// The daemon process, its stderr lines arriving on a channel.
    struct Daemon {
        child: Child,
        socket: SocketPath,
        lines: Receiver<String>,
    }

    impl Daemon {
        fn start(name: &str) -> Self {
            let dir = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
            let socket = SocketPath::new(dir.join(format!("{name}.sock"))).unwrap();
            let mut child = Command::new(env!("CARGO_BIN_EXE_hyprnux-camera-stack"))
                .args(["--pipeline", "virtual", "--socket"])
                .arg(socket.as_path())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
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
            let daemon = Self {
                child,
                socket,
                lines,
            };
            daemon.expect_line(&["hyprnux-camera-stack: serving"]);
            daemon
        }

        fn connect(&self) -> FakeRelay {
            FakeRelay::new(Connection::connect(&self.socket).unwrap())
        }

        /// Waits for a line holding every one of `parts`; the lines before it
        /// are passed over.
        fn expect_line(&self, parts: &[&str]) -> String {
            loop {
                let line = self.lines.recv().expect("the daemon ended");
                if parts.iter().all(|part| line.contains(part)) {
                    return line;
                }
            }
        }

        fn proc(&self, entry: &str) -> PathBuf {
            Path::new("/proc")
                .join(self.child.id().to_string())
                .join(entry)
        }

        fn fds(&self) -> usize {
            std::fs::read_dir(self.proc("fd")).unwrap().count()
        }

        fn mappings(&self) -> usize {
            std::fs::read_to_string(self.proc("maps"))
                .unwrap()
                .lines()
                .count()
        }

        /// CPU ns run and run periods (wake-ups), all threads together.
        fn schedstat(&self) -> (u64, u64) {
            let mut total = (0, 0);
            for task in std::fs::read_dir(self.proc("task")).unwrap() {
                let stat = std::fs::read_to_string(task.unwrap().path().join("schedstat")).unwrap();
                let fields: Vec<u64> = stat
                    .split_whitespace()
                    .map(|f| f.parse().unwrap())
                    .collect();
                total.0 += fields[0];
                total.1 += fields[2];
            }
            total
        }

        fn threads(&self) -> usize {
            std::fs::read_dir(self.proc("task")).unwrap().count()
        }
    }

    impl Drop for Daemon {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
            let _ = std::fs::remove_file(self.socket.as_path());
        }
    }

    /// The relay's buffers: sealed memfds, their udmabufs, the memfds mapped.
    struct Ring {
        slots: Vec<(hyprnux_camera_stack_proto::SlotId, MappedMemfd)>,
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

        /// Whether the stamp's first 8 luma bytes are `frame`'s level.
        fn stamped(&self, frame: &FrameReady) -> bool {
            let (_, mapping) = self
                .slots
                .iter()
                .find(|(slot, _)| *slot == frame.slot)
                .unwrap();
            let level = ((frame.sequence % 8) * 32 + 16) as u8;
            mapping.load_u64(0) == Some(u64::from_le_bytes([level; 8]))
        }
    }

    fn clone(fd: &impl AsFd) -> OwnedFd {
        fd.as_fd().try_clone_to_owned().unwrap()
    }

    fn udmabuf_device() -> UdmabufDevice {
        UdmabufDevice::open(Path::new(UDMABUF_DEVICE)).unwrap()
    }

    fn frame(relay: &mut FakeRelay) -> FrameReady {
        match relay.next_event().unwrap() {
            Message::FrameReady(frame) => frame,
            other => panic!("expected FrameReady, got {:?}", other.kind()),
        }
    }

    /// Opens 720p NV12 over udmabufs, starts, reads `count` frames releasing
    /// each at once; returns the frames whose stamp was wrong.
    fn stream(relay: &mut FakeRelay, device: &UdmabufDevice, count: u64) -> u64 {
        let opened = relay
            .open_stream(open_720p(MemoryKind::MemfdUdmabuf).unwrap())
            .unwrap();
        let ring = Ring::load(relay, opened, device);
        relay.start().unwrap();
        let mut wrong = 0;
        for _ in 0..count {
            let frame = frame(relay);
            wrong += u64::from(!ring.stamped(&frame));
            relay.release(frame.slot).unwrap();
        }
        relay.stop().unwrap();
        relay.close().unwrap();
        wrong
    }

    /// The four TEST-FRAME lines of one stream end ("stream N" scope).
    fn test_frame_lines(daemon: &Daemon) -> Vec<String> {
        (0..4)
            .map(|_| daemon.expect_line(&["TEST-FRAME item=", " daemon stream "]))
            .collect()
    }

    /// 40 connections from this uid: the per-uid cap takes 8, the others are
    /// closed at once; the daemon serves a new connection afterwards.
    #[test]
    fn a_connection_flood_is_capped() {
        let daemon = Daemon::start("flood");
        let mut flood: Vec<FakeRelay> = (0..40).map(|_| daemon.connect()).collect();
        let served = flood
            .iter_mut()
            .map(|relay| relay.hello(Role::Control).is_ok())
            .filter(|&served| served)
            .count();
        assert_eq!(served, 8);
        for _ in 0..32 {
            daemon.expect_line(&["refused: 8 connections from uid"]);
        }
        drop(flood);
        // The 8 leave before the next connection, or it would be the 9th.
        for _ in 0..8 {
            daemon.expect_line(&["control pid", "left: closed by the peer"]);
        }
        let mut late = daemon.connect();
        late.hello(Role::Control).unwrap();
        assert_eq!(late.list_cameras().unwrap().as_slice().len(), 1);
    }

    /// 100 streams opened, run one frame and closed: the daemon holds the same
    /// descriptors and mappings after as before, and each stream end prints
    /// its test frame lines, all PASS.
    #[test]
    fn open_close_cycles_leak_nothing() {
        let daemon = Daemon::start("cycles");
        let device = udmabuf_device();
        let mut relay = daemon.connect();
        relay.hello(Role::Relay).unwrap();
        // One cycle first, so that lazily created state is in the baseline.
        assert_eq!(stream(&mut relay, &device, 1), 0);
        test_frame_lines(&daemon);
        let before = (daemon.fds(), daemon.mappings(), daemon.threads());
        for _ in 0..100 {
            assert_eq!(stream(&mut relay, &device, 1), 0);
            for line in test_frame_lines(&daemon) {
                assert!(line.contains(" PASS "), "{line}");
            }
        }
        let after = (daemon.fds(), daemon.mappings(), daemon.threads());
        eprintln!("fds, mappings, threads before {before:?} after {after:?} 100 cycles");
        assert_eq!(before, after);
    }

    /// Idle: a relay connected, a stream opened and closed, then 60 s with no
    /// stream. Wake-ups are the run periods of every daemon thread in
    /// /proc/<pid>/task/*/schedstat (third field), read before and after.
    #[test]
    #[ignore = "a 60 s measurement"]
    fn idle_means_no_wake_up() {
        let daemon = Daemon::start("idle");
        let device = udmabuf_device();
        let mut relay = daemon.connect();
        relay.hello(Role::Relay).unwrap();
        assert_eq!(stream(&mut relay, &device, 3), 0);
        test_frame_lines(&daemon);
        let (_, before) = daemon.schedstat();
        let start = Instant::now();
        pause(60_000_000_000);
        let (_, after) = daemon.schedstat();
        let window = start.elapsed();
        eprintln!(
            "IDLE wake-ups {} over {:.3} s ({} threads)",
            after - before,
            window.as_secs_f64(),
            daemon.threads()
        );
        assert_eq!(after - before, 0);
    }

    /// CPU time of the daemon over 300 frames at 720p NV12, 200/7 fps, over
    /// udmabufs, measured from the first FrameReady to the 300th.
    #[test]
    #[ignore = "a measurement: run it with --release"]
    fn cpu_per_frame_at_720p() {
        let load = std::fs::read_to_string("/proc/loadavg").unwrap();
        let daemon = Daemon::start("cpu");
        let device = udmabuf_device();
        let mut relay = daemon.connect();
        relay.hello(Role::Relay).unwrap();
        let opened = relay
            .open_stream(open_720p(MemoryKind::MemfdUdmabuf).unwrap())
            .unwrap();
        let ring = Ring::load(&mut relay, opened, &device);
        relay.start().unwrap();
        let first = frame(&mut relay);
        relay.release(first.slot).unwrap();
        let (cpu_before, wakes_before) = daemon.schedstat();
        let wall = Instant::now();
        let mut wrong = 0;
        let mut last = first;
        for _ in 0..300 {
            last = frame(&mut relay);
            wrong += u64::from(!ring.stamped(&last));
            relay.release(last.slot).unwrap();
        }
        let elapsed = wall.elapsed().as_nanos() as f64;
        let (cpu_after, wakes_after) = daemon.schedstat();
        relay.stop().unwrap();
        relay.close().unwrap();
        let lines = test_frame_lines(&daemon);
        let cpu = (cpu_after - cpu_before) as f64;
        let frames = last.sequence - first.sequence;
        eprintln!(
            "CPU load average at start: {}; {frames} frames in {:.3} s: daemon {:.1} us per frame, {:.3} % of one core, {} wake-ups ({:.2} per frame), {wrong} wrong stamps",
            load.trim(),
            elapsed / 1e9,
            cpu / frames as f64 / 1e3,
            cpu / elapsed * 100.0,
            wakes_after - wakes_before,
            (wakes_after - wakes_before) as f64 / frames as f64,
        );
        for line in &lines {
            eprintln!("{line}");
            assert!(line.contains(" PASS "), "{line}");
        }
        assert_eq!(wrong, 0);
    }

    /// Blocks for `ns` on a timerfd (no sleep: the workspace forbids it).
    fn pause(ns: u64) {
        let clock = FrameClock::start(ns).unwrap();
        let events = EventSet::new().unwrap();
        events.add(clock.as_fd(), 0).unwrap();
        events.wait(&mut Vec::new()).unwrap();
    }
}
