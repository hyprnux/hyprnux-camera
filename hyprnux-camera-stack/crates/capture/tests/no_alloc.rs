//! P32: the capture path allocates nothing after start. This test binary
//! counts the heap allocations of the test's own thread over the P10, P11
//! and P26 runs: the stream, the events, the control writes, the scheduler,
//! the fake kernel's frame path and the simulator, from the first wait to
//! the end of the stream.
//!
//! The counting allocator is this test binary's only unsafe code; the
//! library forbids unsafe code.

#![allow(clippy::unwrap_used)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use hyprnux_camera_stack_capture::fake::{rig, Rig, Script};
use hyprnux_camera_stack_sensor::sim::{SimConfig, SplitMix64};
use hyprnux_camera_stack_sensor::units::Fraction;
use hyprnux_camera_stack_sensor::{Controller, FrameStats, FrameView, Request, Step};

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

const START: Request = Request {
    frame_length: 2500,
    exposure: 1200,
    analogue_gain: 256,
};

/// Random requests every 1 to 10 frames (SR:15), or none.
struct Scripted {
    rng: SplitMix64,
    active: bool,
    wait: u64,
}

impl Controller for Scripted {
    fn on_frame(&mut self, _: &FrameView, _: &FrameStats) -> Option<Request> {
        if !self.active {
            return None;
        }
        if self.wait > 0 {
            self.wait -= 1;
            return None;
        }
        self.wait = self.rng.range(0, 9);
        let fl = self.rng.range(2500, 4760);
        Some(Request {
            frame_length: fl as u32,
            exposure: self.rng.range(4, fl) as u32,
            analogue_gain: self.rng.range(128, 1984) as u32,
        })
    }
}

/// Allocations from the first event to the end, and the frames seen.
fn count(config: SimConfig, active: bool) -> (u64, u64) {
    let mut rig = Rig::start(Script::default(), config, START).unwrap();
    let mut controller = Scripted {
        rng: SplitMix64::new(11),
        active,
        wait: 0,
    };
    let mut frames = 0;
    let before = allocations();
    loop {
        match rig.step(&mut controller).unwrap() {
            Step::End => break,
            Step::Frame(_) => frames += 1,
            _ => {}
        }
    }
    let made = allocations() - before;
    rig.finish().unwrap();
    (made, frames)
}

#[test]
fn p32_no_allocation_after_start() {
    let mut p10 = rig::sim_config(1).unwrap();
    p10.frames = 300;
    let mut p11 = rig::sim_config(1).unwrap();
    p11.drops = (1..=30).map(|i| i * 97).collect();
    let mut p26 = rig::sim_config(2).unwrap();
    p26.late_calls = Some(Fraction::new(0.01).unwrap());
    for (name, config, active) in [("P10", p10, false), ("P11", p11, false), ("P26", p26, true)] {
        let (made, frames) = count(config, active);
        println!("P32 {name}: {made} allocations over {frames} frames after start");
        assert_eq!(made, 0, "{name}");
    }
}
