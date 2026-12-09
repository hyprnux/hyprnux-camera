//! The per-frame path allocates nothing after start and makes no system
//! call of its own.
//!
//! - Allocation: this test binary counts the heap allocations of the test's
//!   own thread; over 2 800 frames of a stream with drops, late calls,
//!   deferred batches, flicker and a moving scene, the frame clock, the
//!   ledger, the scheduler, the simulator and a scripted controller make 0.
//! - System calls: the modules on that path name no part of std that
//!   reaches the kernel (files, I/O, time, threads, processes, network,
//!   environment), and the crate depends on no system-call crate.
//!
//! The counting allocator is this test binary's only unsafe code; the
//! library forbids unsafe code.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;

use hyprnux_camera_stack_sensor::io::Step;
use hyprnux_camera_stack_sensor::sim::{FlickerHz, Scene, SimConfig, SimSensor, SplitMix64};
use hyprnux_camera_stack_sensor::units::{Fraction, Positive};
use hyprnux_camera_stack_sensor::{
    drive, Controller, FrameStats, FrameView, Request, SensorControl, SensorDescription,
};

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

struct Scripted(SplitMix64);

impl Controller for Scripted {
    fn on_frame(&mut self, _: &FrameView, stats: &FrameStats) -> Option<Request> {
        // Read the statistics as a 3A would.
        let green: i64 = stats.zones().iter().map(|z| i64::from(z.sums[1])).sum();
        (green != 0 && self.0.range(0, 2) == 0).then(|| {
            let fl = self.0.range(2500, 4760);
            Request {
                frame_length: fl as u32,
                exposure: self.0.range(4, fl) as u32,
                analogue_gain: self.0.range(128, 1984) as u32,
            }
        })
    }
}

#[test]
fn the_per_frame_path_allocates_nothing_after_start() {
    let bytes = include_bytes!("../../../data/sensors/ov08x40.yaml");
    let sensor = SensorDescription::from_yaml(Path::new("ov08x40.yaml"), bytes).unwrap();
    let mode = sensor.modes()[0].clone();
    let mut config = SimConfig::new(&mode, 3).unwrap();
    config.late_calls = Some(Fraction::new(0.2).unwrap());
    config.late_dispatch = Some(Fraction::new(0.1).unwrap());
    config.drops = vec![40, 400, 401, 1500, 2500];
    let scene = Scene::new(Positive::new(0.08).unwrap())
        .step(100, Positive::new(16.0).unwrap())
        .ramp(1000, 120, -0.05)
        .unwrap()
        .flicker(FlickerHz::Hz120, Fraction::new(0.05).unwrap())
        .moving();
    let start = Request {
        frame_length: 2500,
        exposure: 1200,
        analogue_gain: 256,
    };
    let mut control = SensorControl::new(&sensor, &mode, start);
    let mut sim = SimSensor::new(&sensor, &mode, config, scene, control.wanted()).unwrap();
    let mut stats = Box::new(sim.new_stats().unwrap());
    let mut controller = Scripted(SplitMix64::new(9));

    // Start: the first 200 frames.
    let mut frames = 0;
    while frames < 200 {
        let step = drive(&mut sim, &mut control, &mut controller, &mut stats).unwrap();
        frames += u64::from(matches!(step, Step::Frame(_)));
    }
    let before = allocations();
    loop {
        match drive(&mut sim, &mut control, &mut controller, &mut stats).unwrap() {
            Step::End => break,
            Step::Frame(_) => frames += 1,
            _ => {}
        }
    }
    let after = allocations();
    println!(
        "per-frame path: {} allocations over {} delivered frames ({} calls)",
        after - before,
        frames - 200,
        control.counters().calls
    );
    assert!(frames > 2900);
    assert_eq!(after - before, 0);
}

#[test]
fn the_per_frame_modules_make_no_system_call() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let forbidden = [
        "std::fs",
        "std::io",
        "std::net",
        "std::process",
        "std::thread",
        "std::time",
        "std::env",
        "std::os",
        "Instant",
        "SystemTime",
        "File",
        "print!",
        "println!",
        "eprint",
        "libc",
        "rustix",
        "nix::",
    ];
    for module in [
        "clock",
        "ledger",
        "scheduler",
        "io",
        "stats",
        "sim",
        "units",
    ] {
        let text = std::fs::read_to_string(src.join(format!("{module}.rs"))).unwrap();
        for word in forbidden {
            assert!(!text.contains(word), "{module}.rs names {word}");
        }
    }
    let manifest =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")).unwrap();
    let deps = manifest.split("[dependencies]").nth(1).unwrap_or("");
    let deps = deps.split("\n[").next().unwrap_or("");
    for line in deps.lines().filter(|l| l.contains('=')) {
        let name = line.split('=').next().unwrap_or("").trim();
        assert!(
            // `toml`: the settings reader (config.rs), read at stream start
            // only, never per frame.
            ["serde", "serde_yaml", "thiserror", "toml"].contains(&name),
            "dependency {name}"
        );
    }
}
