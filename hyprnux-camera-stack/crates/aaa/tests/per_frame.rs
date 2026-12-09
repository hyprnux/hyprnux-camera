//! The loops' per-frame path after start: no heap allocation, no system
//! call. Measured on a closed-loop stream of the simulated sensor (light
//! steps, a ramp, a 120 Hz flicker, a moving object, drops, late calls),
//! after its first 200 frames, with the loops (AE, flicker detector,
//! white balance on a calibrated locus while the light's colour steps and
//! ramps, colour tables), a metering and the flash counter run as the
//! daemon runs them, and the IR loop (Y10 statistics and the mono AE) run
//! as gazed runs it:
//!
//! - allocation: this binary counts the heap allocations of the test's own
//!   thread; the frames make 0 (the sensor's scheduler and the simulator
//!   around the loops included);
//! - system calls: a thread runs the same stream in seccomp strict mode,
//!   where any system call but read, write, exit and sigreturn kills the
//!   thread, and reads its own read and write counts
//!   (/proc/thread-self/io) just before and just after the frames: the
//!   frames add none. A killed thread is seen by joining it.
//!
//! The counting allocator and the calls to `prctl` and `pthread_join` are
//! this binary's only unsafe code; the library forbids unsafe code.

// A test unwraps freely (clippy.toml), its helpers included.
#![allow(clippy::unwrap_used)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ffi::c_void;
use std::fs::File;
use std::io::{PipeReader, PipeWriter, Read, Write};
use std::os::unix::thread::{JoinHandleExt, RawPthread};

use hyprnux_camera_stack_aaa::meter::Metering;
use hyprnux_camera_stack_aaa::{FlashCounter, Loops, MonoAe, MonoStats};
use hyprnux_camera_stack_sensor::io::Step;
use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::settings::{CameraSettings, EvComp};
use hyprnux_camera_stack_sensor::sim::{FlickerHz, Scene, SimConfig, SimSensor};
use hyprnux_camera_stack_sensor::units::Rect;
use hyprnux_camera_stack_sensor::units::{Fraction, Positive};
use hyprnux_camera_stack_sensor::{drive, FrameStats, SensorControl};

mod common;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: every call forwards to the system allocator with the caller's
// arguments; the count is a const-initialised thread-local `Cell`, which
// neither allocates nor runs a destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System` through `alloc` or `realloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        // SAFETY: the caller upholds `GlobalAlloc::realloc`'s contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

fn allocations() -> u64 {
    ALLOCATIONS.with(Cell::get)
}

extern "C" {
    fn prctl(option: i32, ...) -> i32;
    fn pthread_join(thread: RawPthread, retval: *mut *mut c_void) -> i32;
}

const PR_SET_SECCOMP: i32 = 22;
const SECCOMP_MODE_STRICT: u64 = 1;
const START_FRAMES: u64 = 200;

/// One stream: the simulated sensor, the scheduler, the loops.
struct Stream {
    sim: SimSensor,
    control: SensorControl,
    loops: Loops,
    stats: Box<FrameStats>,
    meter: Metering,
    flash: FlashCounter,
    ir: Ir,
}

/// The IR loop as gazed runs it, one frame per colour frame: statistics
/// of a Y10 frame (two rendered at start, alternating: a dim face, and a
/// bright one with 3 % clipped samples), then the loop.
struct Ir {
    frames: [Vec<u16>; 2],
    stats: MonoStats,
    ae: MonoAe,
    control: SensorControl,
    commanded: ControlState,
    face: Rect,
    n: usize,
}

impl Ir {
    fn new() -> Ir {
        let sensor = common::ir_sensor();
        let mode = sensor.modes()[0].clone();
        let render = |level: u16, clipped: bool| {
            let mut f = vec![64 + level; 648 * 368];
            if clipped {
                f.iter_mut().take(648 * 20).for_each(|v| *v = 1023);
            }
            f
        };
        let ae = MonoAe::new(&sensor, &mode).unwrap();
        let control = SensorControl::new(&sensor, &mode, ae.initial_request());
        Ir {
            frames: [render(60, false), render(400, true)],
            stats: MonoStats::new(&sensor, &mode).unwrap(),
            commanded: control.wanted(),
            control,
            ae,
            face: Rect::new(224, 104, 200, 160).unwrap(),
            n: 0,
        }
    }

    fn frame(&mut self) {
        self.n += 1;
        let frame = &self.frames[self.n % 2];
        self.stats.compute(frame, 648, Some(self.face)).unwrap();
        let had = self.commanded;
        if let Some(r) = self.ae.on_frame(had, self.commanded, &self.stats) {
            self.commanded = self.control.clamp(r);
        }
    }
}

impl Stream {
    fn new() -> Stream {
        let sensor = common::sensor();
        let mode = sensor.modes()[0].clone();
        let mut config = SimConfig::new(&mode, 5).unwrap();
        config.late_calls = Some(Fraction::new(0.2).unwrap());
        config.late_dispatch = Some(Fraction::new(0.1).unwrap());
        config.drops = vec![40, 400, 401, 1500, 2500];
        let x = |f: f64| Positive::new(f).unwrap();
        let scene = Scene::new(x(0.08))
            .step(300, x(16.0))
            .step(600, x(1.0 / 64.0))
            .step(900, x(4.0))
            .ramp(1200, 120, 0.05)
            .unwrap()
            .flicker(FlickerHz::Hz120, Fraction::new(0.05).unwrap())
            .moving()
            .lit(common::locus(), common::mired(351.0))
            .white_step(500, common::mired(154.0))
            .unwrap()
            .white_ramp(1700, 300, common::mired(300.0))
            .unwrap()
            .colourful(Fraction::new(0.3).unwrap());
        let calibration = common::calibration("test", 0.3);
        // At 0 EV: the targets here are mid-grey.
        let settings = CameraSettings {
            ev_comp: EvComp::NEUTRAL,
            ..CameraSettings::default()
        };
        let loops = Loops::new(&sensor, &mode, None, None, settings, Some(calibration)).unwrap();
        let control = SensorControl::new(&sensor, &mode, loops.ae().initial_request());
        let sim = SimSensor::new(&sensor, &mode, config, scene, control.wanted()).unwrap();
        let stats = Box::new(sim.new_stats().unwrap());
        Stream {
            sim,
            control,
            loops,
            stats,
            meter: Metering::new(None),
            flash: FlashCounter::new(),
            ir: Ir::new(),
        }
    }

    /// Up to `frames` more delivered frames; returns how many.
    fn run(&mut self, frames: u64) -> u64 {
        let mut n = 0;
        while n < frames {
            match drive(
                &mut self.sim,
                &mut self.control,
                &mut self.loops,
                &mut self.stats,
            )
            .unwrap()
            {
                Step::End => break,
                Step::Frame(Some(view)) => {
                    n += 1;
                    self.ir.frame();
                    if let Some(r) = self.meter.read(&self.stats) {
                        let level = r.mean * self.loops.ae().digital_gain();
                        self.flash.push(view.landing.frame, level);
                    }
                }
                _ => {}
            }
        }
        n
    }
}

#[test]
fn the_loops_allocate_nothing_after_start() {
    let mut stream = Stream::new();
    assert_eq!(stream.run(START_FRAMES), START_FRAMES);
    let before = allocations();
    let frames = stream.run(u64::MAX);
    let after = allocations();
    println!(
        "per-frame path: {} allocations over {frames} delivered frames ({} control calls)",
        after - before,
        stream.control.counters().calls
    );
    assert!(frames > 2700);
    assert_eq!(after - before, 0);
}

/// The /proc/thread-self/io text's size bound.
const IO: usize = 512;
/// The strict thread's report: 1 if strict mode started (2: the thread
/// died), the frames run, the io text before, the io text after.
const MSG: usize = 1 + 8 + 2 * IO;

/// The thread in strict mode. Never returns: a thread's exit makes system
/// calls strict mode forbids, so it ends blocked on `hold`.
fn strict(mut out: PipeWriter, mut hold: PipeReader) {
    let mut stream = Stream::new();
    stream.run(START_FRAMES);
    let mut before = File::open("/proc/thread-self/io").unwrap();
    let mut after = File::open("/proc/thread-self/io").unwrap();
    let mut msg = [0u8; MSG];
    // SAFETY: prctl(PR_SET_SECCOMP, SECCOMP_MODE_STRICT) reads no memory
    // of ours; it restricts this thread's later system calls to read,
    // write, exit and sigreturn.
    let rc = unsafe { prctl(PR_SET_SECCOMP, SECCOMP_MODE_STRICT, 0u64, 0u64, 0u64) };
    if rc == 0 {
        msg[0] = 1;
        let (head, texts) = msg.split_at_mut(9);
        let (a, b) = texts.split_at_mut(IO);
        let read_before = before.read(a).is_ok();
        let frames = stream.run(u64::MAX);
        let read_after = after.read(b).is_ok();
        head[1..].copy_from_slice(&frames.to_le_bytes());
        if !(read_before && read_after) {
            msg[0] = 3;
        }
    }
    let _ = out.write_all(&msg);
    let _ = hold.read(&mut [0u8; 1]);
}

/// The value of `field` in a /proc/<pid>/io text.
fn io_field(text: &[u8], field: &str) -> u64 {
    let text = std::str::from_utf8(text).unwrap().trim_end_matches('\0');
    let line = text.lines().find(|l| l.starts_with(field)).unwrap();
    line[field.len() + 1..].trim().parse().unwrap()
}

/// True when /proc/self/status shows `Seccomp:` 2 (a filter is in place);
/// false for any other value, a missing line or an unreadable status.
fn under_seccomp_filter() -> bool {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|text| {
            text.lines()
                .find_map(|l| l.strip_prefix("Seccomp:").map(|v| v.trim() == "2"))
        })
        .unwrap_or(false)
}

#[test]
fn the_loops_make_no_system_call_after_start() {
    let (mut rx, tx) = std::io::pipe().unwrap();
    let (hold_rx, hold_tx) = std::io::pipe().unwrap();
    let mut died = tx.try_clone().unwrap();
    let thread = std::thread::spawn(move || strict(tx, hold_rx)).into_pthread_t();
    // The write end of `hold` stays open: the strict thread's read never ends.
    std::mem::forget(hold_tx);
    // Seccomp kills a thread that makes a forbidden call: then the join
    // returns and the watcher reports it.
    std::thread::spawn(move || {
        // SAFETY: `thread` is a joinable thread handed over by
        // `into_pthread_t`, joined only here; a null `retval` is allowed.
        unsafe { pthread_join(thread, std::ptr::null_mut()) };
        let _ = died.write_all(&[2u8; MSG]);
    });
    let mut msg = [0u8; MSG];
    rx.read_exact(&mut msg).unwrap();
    assert_ne!(msg[0], 2, "strict mode killed the stream: a system call");
    assert_ne!(msg[0], 3, "a /proc/thread-self/io read failed");
    // Under a seccomp filter already in place (the build container), the
    // kernel refuses strict mode: the test degrades, it does not fail. Any
    // other refusal, or a status that cannot be read, still fails.
    if msg[0] == 0 && under_seccomp_filter() {
        eprintln!(
            "skipped: seccomp strict mode is refused under an existing seccomp filter (build container)"
        );
        return;
    }
    assert_eq!(msg[0], 1, "prctl(PR_SET_SECCOMP, STRICT) refused");
    let frames = u64::from_le_bytes(msg[1..9].try_into().unwrap());
    let (a, b) = msg[9..].split_at(IO);
    // The first io read counts after its own text is made.
    let reads = io_field(b, "syscr:") - io_field(a, "syscr:") - 1;
    let writes = io_field(b, "syscw:") - io_field(a, "syscw:");
    println!(
        "per-frame path under seccomp strict: {frames} delivered frames, \
         {reads} reads, {writes} writes, no other system call (the thread lives)"
    );
    assert!(frames > 2700);
    assert_eq!((reads, writes), (0, 0));
}
