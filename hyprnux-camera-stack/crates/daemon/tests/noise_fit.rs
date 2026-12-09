//! The noise fit of each frame follows the gain that landed for it,
//! on the paced fake camera with the real GPU (Intel only: the
//! run needs VK_ICD_FILENAMES naming the Intel driver alone).
//!
//! `fake:light-steps` moves the light x4 up and /4 down every 60 frames, so
//! the exposure loop steps the analogue gain. At the stream's end the daemon
//! prints, for every frame at its W2, whether the noise fit the GPU was
//! given was taken at the gain that landed (the FrameReady's `gain_milli`
//! over the frame's digital gain). The test asks for every frame, at least
//! two gain steps, and a landed range wide enough that the fit moved; the
//! relay's side checks that the FrameReady gains did step.
//!
//! Sockets go under `HYPRNUX_CAMERA_TEST_RUN_DIR` (else Cargo's per-target
//! scratch directory).

#![cfg(feature = "fake-camera")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeSet;
use std::io::{BufRead, BufReader};
use std::os::fd::{AsFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;

use hyprnux_camera_stack_proto::testing::FakeRelay;
use hyprnux_camera_stack_proto::{
    AddBuffers, BufferCount, CameraId, Connection, Fraction, FrameRateRange, LayoutKind,
    MemoryKind, Message, OpenStream, PixelFormat, Role, Size, SlotBuffer, SocketPath,
    StreamOptions,
};
use hyprnux_camera_stack_uapi::{MappedMemfd, SealedMemfd, UdmabufDevice, UDMABUF_DEVICE};

/// Frames streamed: past 6 light steps.
const FRAMES: usize = 420;

fn run_dir() -> PathBuf {
    std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")))
}

/// The daemon process, its stderr lines arriving on a channel.
struct Daemon {
    child: Child,
    socket: PathBuf,
    /// Its `served` file, a name of its own in the run directory.
    served: PathBuf,
    lines: Receiver<String>,
}

impl Daemon {
    fn spawn(name: &str, pipeline: &str) -> Self {
        let socket = run_dir().join(format!("{name}.sock"));
        let served = run_dir().join(format!("{name}.served"));
        let mut child = Command::new(env!("CARGO_BIN_EXE_hyprnux-camera-stack"))
            .args(["--pipeline", pipeline, "--socket"])
            .arg(&socket)
            .arg("--served-file")
            .arg(&served)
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
            served,
            lines,
        };
        daemon.expect_line("hyprnux-camera-stack: serving");
        daemon
    }

    /// Waits for a line holding `part`.
    fn expect_line(&self, part: &str) -> String {
        loop {
            let line = self.lines.recv().expect("the daemon ended");
            if line.contains(part) {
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
        // Killed, the daemon leaves its `served` file.
        let _ = std::fs::remove_file(&self.served);
    }
}

fn intel_only() -> bool {
    let icd = std::env::var("VK_ICD_FILENAMES").unwrap_or_default();
    if icd == "/usr/share/vulkan/icd.d/intel_icd.json" {
        return true;
    }
    eprintln!("SKIPPED: VK_ICD_FILENAMES is {icd:?}, not the Intel driver alone");
    false
}

fn clone(fd: &impl AsFd) -> OwnedFd {
    fd.as_fd().try_clone_to_owned().unwrap()
}

/// Streams `count` frames at 1280x720 NV12; returns each FrameReady's
/// `gain_milli`.
fn stream(daemon: &Daemon, count: usize) -> Vec<u32> {
    let device = UdmabufDevice::open(Path::new(UDMABUF_DEVICE)).unwrap();
    let path = SocketPath::new(daemon.socket.clone()).unwrap();
    let mut relay = FakeRelay::new(Connection::connect(&path).unwrap());
    relay.hello(Role::Relay).unwrap();
    let rate = Fraction::new(200, 7).unwrap();
    let opened = relay
        .open_stream(OpenStream {
            camera: CameraId::new("ov08x40").unwrap(),
            size: Size::new(1280, 720).unwrap(),
            format: PixelFormat::Nv12,
            memory: MemoryKind::MemfdUdmabuf,
            layout: LayoutKind::Linear,
            rates: FrameRateRange::new(rate, rate).unwrap(),
            buffers: BufferCount::new(4).unwrap(),
            options: StreamOptions::default(),
        })
        .unwrap();
    let size = u64::from(opened.layout.buffer_size());
    let mut buffers = Vec::new();
    let mut mapped: Vec<MappedMemfd> = Vec::new();
    for slot in opened.slots.iter() {
        let memfd = SealedMemfd::create(c"hyprnux-camera-test-slot", size).unwrap();
        let udmabuf = device.create(&memfd).unwrap();
        buffers.push(SlotBuffer {
            slot,
            memfd: clone(&memfd),
            udmabuf: Some(clone(&udmabuf)),
        });
        mapped.push(memfd.into_mapped().unwrap());
    }
    let add = AddBuffers::new(MemoryKind::MemfdUdmabuf, buffers).unwrap();
    assert!(matches!(
        relay.request(Message::AddBuffers(add)),
        Ok(Message::Ack)
    ));
    relay.start().unwrap();
    let mut gains = Vec::with_capacity(count);
    while gains.len() < count {
        match relay.next_event().unwrap() {
            Message::FrameReady(frame) => {
                gains.push(frame.gain_milli.get());
                relay.release(frame.slot).unwrap();
            }
            // What the daemon's first read of the graph found,
            // told after the reply that read answered.
            Message::CameraChanged(_) => {}
            other => panic!("expected FrameReady, got {:?}", other.kind()),
        }
    }
    relay.stop().unwrap();
    relay.close().unwrap();
    gains
}

/// The number before `of` and after it in "N of M frames".
fn counts(line: &str) -> (u64, u64) {
    let (before, after) = line.split_once(" of ").unwrap();
    let followed = before.rsplit(' ').next().unwrap().parse().unwrap();
    let frames = after.split(' ').next().unwrap().parse().unwrap();
    (followed, frames)
}

/// `lo..hi with N steps` after "landed analogue gain ".
fn landed(line: &str) -> (f64, f64, u64) {
    let rest = line.split("landed analogue gain ").nth(1).unwrap();
    let (range, rest) = rest.split_once(" with ").unwrap();
    let (lo, hi) = range.split_once("..").unwrap();
    let steps = rest.split(' ').next().unwrap().parse().unwrap();
    (lo.parse().unwrap(), hi.parse().unwrap(), steps)
}

#[test]
fn the_noise_fit_follows_the_landed_gain_frame_for_frame() {
    if !intel_only() {
        return;
    }
    let daemon = Daemon::spawn("nf-steps", "fake:light-steps");
    let gains = stream(&daemon, FRAMES);
    let line = daemon.expect_line("noise fit ");
    let distinct: BTreeSet<u32> = gains.iter().copied().collect();
    let (followed, frames) = counts(&line);
    let (lo, hi, steps) = landed(&line);
    eprintln!(
        "NF {} {line}; the relay saw {} FrameReady with {} distinct gain_milli ({:?}..{:?})",
        if followed == frames && steps >= 2 && hi >= 1.5 * lo {
            "PASS"
        } else {
            "FAIL"
        },
        gains.len(),
        distinct.len(),
        distinct.first(),
        distinct.last()
    );
    assert!(distinct.len() >= 2, "the gain never stepped: {distinct:?}");
    assert!(frames >= FRAMES as u64, "{line}");
    assert_eq!(followed, frames, "{line}");
    assert!(steps >= 2 && hi >= 1.5 * lo, "{line}");
}
