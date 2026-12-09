//! The golden baseline of the camera's default picture (parity
//! plan lot L0): what the daemon's code at 63bc6ef45 gives, recorded once,
//! so that every later lot proves the default rendering byte-identical.
//!
//! - **Tuning words**: [`Tuning`] per frame (`f32::to_bits` of the white
//!   balance, the digital gain, the colour matrix and the analogue gain;
//!   `f64::to_bits` of the lift's gain and of the look's contrast, gamma,
//!   saturation and shoulder, which are `f64`), from the daemon's own
//!   loops ([`CameraLoops`]) on three statistics sequences: the simulated
//!   sensor's own statistics (light steps, a 100 Hz flicker, coloured
//!   zones), and the statistics of the `fake:steady` and `fake:lamp`
//!   frames through the CPU sensor domain (S1-S4). `fake:lamp` (a bright
//!   zone) wakes the highlight guard and the mid-tone lift, which
//!   `fake:steady` never moves.
//! - **CPU lane** on `fake:steady` (and `fake:lamp`): the frames the paced
//!   fake paints, run in a closed loop as the daemon runs them (the loops,
//!   the look's tone table, the quad field, the per-frame noise fit), the
//!   output of the CPU lane (`L2Lane`, what N14 judges the GPU against)
//!   checksummed as `frame::sample_checksum` does, with the frame's
//!   statistics and tone table.
//! - **CPU render** of fixed synthetic raws: the ISP crate's CPU reference
//!   (the sensor domain, then the CPU lane with the look's tone in the
//!   stream's tables, as `isp-render` takes a look), called as a library
//!   since `isp-render` is a binary; several sizes, formats, looks and
//!   lifts.
//! - **GPU** (this machine): the same paced closed loops and the same
//!   synthetic raws through the ISP pass on the Intel GPU. Skipped, with a
//!   line saying why, when `HYPRNUX_CAMERA_GOLDEN_GPU=off`, when
//!   `VK_ICD_FILENAMES` does not name the Intel driver alone, when no Intel
//!   render node or Vulkan device opens, or when the reference was recorded
//!   on another adapter or driver version (its `# gpu:` line). The
//!   package's `check()` needs no GPU. A part skipped for another adapter
//!   or driver is counted: `gpu_on_this_machine` ends with ONE summary line
//!   written to `stderr` directly (so libtest does not capture it) with
//!   the parts run, the parts skipped for another driver, the recorded
//!   `# gpu:` values and the installed one. A skip never fails the test.
//!
//! The closed loops run twice: the shipped settings (the **baseline** set,
//! `tests/golden/baseline/`) and the same with `brightness = 0.5` from the
//! user (the **overrides** set, `tests/golden/overrides/brightness-0.5/`),
//! so a later lot proves an override still reaches the picture. Lots L6
//! and L10 add one overrides set per 3A or sensor key (`temperature`,
//! `tint`, `hue`, `highlights`, `even-light`, `awb-clip`, `digital-gain`;
//! [`CASES`]), on the CPU only, each proving it changes the frames it
//! must. The look adds seven to [`CASES`], one key each: `contrast`,
//! `gamma`, `saturation`, `matrix`, `flicker`, `white-balance` (manual, at
//! `kelvin = 3200`) and `slow-in-dark`. Lot L7 adds one overrides set per
//! frame control (`vibrance`, `sharpness`, `denoise`, `temporal`, and
//! `even-light = "strong"`'s tone headroom; [`CONTROL_CASES`]), on the CPU
//! lane and the GPU, each proving it changes the frames it must. The
//! synthetic renders take no settings:
//! baseline only. A size offered after L0 gets its own synthetic renders,
//! CPU and GPU, in the **sizes** set (`tests/golden/sizes/`, shipped
//! settings): the 3840x2160 (`cpu-render-3840x2160`,
//! `gpu-render-3840x2160`), recorded once by that lot.
//!
//! The test compares each run line by line with its reference and fails on
//! the first difference (`#` lines are comments). References are written
//! only when `HYPRNUX_CAMERA_GOLDEN_WRITE` says so:
//!
//! - `HYPRNUX_CAMERA_GOLDEN_WRITE=overrides` rewrites the overrides set
//!   only: a lot that changes what an override does on purpose (the
//!   `exposure-bias` split, say) records its new override references,
//!   and the commit says why.
//! - `HYPRNUX_CAMERA_GOLDEN_WRITE=sizes` writes the sizes set's missing
//!   files only and compares the rest: the lot that offers a new size
//!   records its references once; an existing one is never rewritten.
//! - `HYPRNUX_CAMERA_GOLDEN_WRITE=baseline` rewrites everything. It was run
//!   once, by lot L0 at 63bc6ef45. **Later lots must NEVER regenerate the
//!   baseline (default-settings) references**: a difference there is a
//!   change of the default picture, which the plan forbids. Should a
//!   baseline need recording again (another machine or GPU driver for the
//!   GPU part), it is recorded by this file's code at the L0 commit, in a
//!   separate checkout of that commit, never by a later lot's
//!   code. The same holds for the GPU files of the overrides and sizes
//!   sets: each one is recorded again by the code of the commit that last
//!   wrote it (`git log -1 --format=%h -- <file>`), in a detached checkout
//!   of that commit (a second working tree, never a clone), with the
//!   write value that commit's own doc names; only the GPU files that
//!   commit wrote are copied back, each carrying the installed driver's
//!   `# gpu:` line.
//!
//! The daemon is a binary crate: its modules below are compiled into this
//! test from their own sources (`#[path]`), so the loops, the look, the
//! noise fit, the quad field and the settings reader are the daemon's
//! code, not copies. A lot that moves or splits one of them adapts these
//! `mod` lines and the calls below; it never touches the references. The
//! few constants and steps of `camera/mod.rs` and `camera/frame.rs` used
//! here (the raw layout, the period, the stream shape, the per-frame
//! parameters, the output checksum) are mirrored, each saying where from;
//! the paced fake's painter (`capture/src/fake/paced.rs`, private) is
//! mirrored too, with its seed, so the frames are the ones `fake:steady`
//! and `fake:lamp` paint.
//!
//! Frame counts stay under 256: the defect map's learning promotes nothing
//! before (`camera/defects.rs`), so the static map stays the empty one the
//! daemon starts with when no state directory holds a map.
//!
//! Scratch files go under `HYPRNUX_CAMERA_TEST_RUN_DIR` (else Cargo's
//! per-target scratch directory).

#![allow(clippy::unwrap_used, clippy::expect_used)]

/// One journal line on stderr (the daemon's `main.rs` macro, which the
/// modules below use).
macro_rules! note {
    ($($arg:tt)*) => {
        eprintln!("hyprnux-camera-stack: {}", format_args!($($arg)*))
    };
}

// The daemon's modules, from their sources. `loops` reaches `files`,
// `line_time` and `look` through `super::`, which is this crate's root here
// as in the daemon's `camera` module.
#[allow(dead_code)]
#[path = "../src/camera/files.rs"]
mod files;
#[allow(dead_code)]
#[path = "../src/camera/line_time.rs"]
mod line_time;
#[allow(dead_code)]
#[path = "../src/camera/look.rs"]
mod look;
#[allow(dead_code)]
#[path = "../src/camera/loops.rs"]
mod loops;
#[allow(dead_code)]
#[path = "../src/camera/noise.rs"]
mod noise;
#[allow(dead_code)]
#[path = "../src/camera/quad.rs"]
mod quad;
#[allow(dead_code)]
#[path = "../src/camera/sensor_files.rs"]
mod sensor_files;

use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use hyprnux_camera_stack_aaa::colour::{ColourTuning, MatrixStrength};
use hyprnux_camera_stack_capture::controls::CID_DIGITAL_GAIN;
use hyprnux_camera_stack_capture::kernel::ControlInfo;
use hyprnux_camera_stack_gpu::{
    ComputeDevice, ImportMemoryType, RenderMinor, VulkanInstance, VENDOR_INTEL,
};
use hyprnux_camera_stack_isp::abi::slot_word;
use hyprnux_camera_stack_isp::cpu::{run_sensor_domain, L2Lane, SensorInput};
use hyprnux_camera_stack_isp::{
    front_of, ov08x40, stream_plan, DefectMap, DefectThresholds, Finish, FrameParams, Front,
    GainGrid, HistogramBins, IspPass, IspStream, Lift, Look, NoiseAtGain, OutputFormat,
    OutputLayout, Packing, Plan, PlanRequest, RawLayout, Rect as IspRect, SensorConfig,
    SensorTables, SlotError, SlotHeader, SlotShape, StatsSlot, StreamConfig, StreamTables,
    ToneCurve, RING_SLOTS,
};
use hyprnux_camera_stack_proto::StreamOptions;
use hyprnux_camera_stack_sensor::description::Mode;
use hyprnux_camera_stack_sensor::ledger::{Control, ControlWrite};
use hyprnux_camera_stack_sensor::sim::{FlickerHz, Scene, SimConfig, SimSensor, SplitMix64};
use hyprnux_camera_stack_sensor::stats::MAX_ROW_PAIRS;
use hyprnux_camera_stack_sensor::units::{Fraction, GainCode, Lines, Positive};
use hyprnux_camera_stack_sensor::{FrameStats, SensorDescription, SensorEvent, SensorIo};
use hyprnux_camera_stack_uapi::{store_fence, SealedMemfd};

use crate::look::LookState;
use crate::loops::{CameraLoops, Tuning};
use crate::noise::FrameNoise;
use crate::quad::QuadPath;

// ---------------------------------------------------------------------------
// Mirrors of the daemon's constants (camera/mod.rs).

/// The capture size (`FULL`).
const FULL: (u32, u32) = (3856, 2176);
/// The packed capture's line (`PACKED_STRIDE`).
const PACKED_STRIDE: u32 = 4820;
/// The capture period at 200/7 frames a second (`rate_period()`).
const PERIOD_NS: u64 = 35_000_000;
/// The CPU reference's threads (`REFERENCE_THREADS`).
const THREADS: NonZeroUsize = NonZeroUsize::MIN.saturating_add(3);
/// The size a relay asks by default (ListCameras' default).
const STREAM_SIZE: (u32, u32) = (1280, 720);

/// Frames of the `fake:steady` closed loop (under the defect map's 256).
const STEADY_FRAMES: usize = 90;
/// Frames of the simulated statistics sequence.
const SIM_FRAMES: usize = 600;

/// The user's override of the first overrides set (lot L0).
const OVERRIDE: Case = Case {
    name: "brightness-0.5",
    options: "brightness = 0.5",
};

/// The overrides sets of lots L6 and L10 (3A and sensor controls), each
/// recorded by its lot (`tests/golden/overrides/<name>/`): one key each,
/// the rest at its default. `site-pattern = false` has none: the 1280x720
/// stream recorded here runs on the sense front, which has no quad field
/// (`camera/quad.rs` proves the key on the passes front).
///
/// The look adds the keys the page shows that no daemon-level case took
/// to the bytes: `contrast`, `gamma`, `saturation` and `matrix` (the look
/// and the colour data), then `flicker`, the manual white balance with its
/// `kelvin`, and `slow-in-dark`. `exposure`, `site-pattern` and
/// `reduction` stay where they were proven (`tests/camera.rs`,
/// `camera/quad.rs`).
const CASES: [Case; 14] = [
    Case {
        name: "temperature-0.5",
        options: "temperature = 0.5",
    },
    Case {
        name: "hue-30",
        options: "hue = 30",
    },
    Case {
        name: "highlights-off",
        options: "highlights = \"off\"",
    },
    Case {
        name: "even-light-off",
        options: "even-light = \"off\"",
    },
    Case {
        name: "awb-clip-false",
        options: "awb-clip = false",
    },
    Case {
        name: "digital-gain-unity",
        options: "digital-gain = \"unity\"",
    },
    Case {
        name: "tint-0.5",
        options: "tint = 0.5",
    },
    Case {
        name: "contrast-1.3",
        options: "contrast = 1.3",
    },
    Case {
        name: "gamma-2.6",
        options: "gamma = 2.6",
    },
    Case {
        name: "saturation-1.5",
        options: "saturation = 1.5",
    },
    Case {
        name: "matrix-1",
        options: "matrix = 1",
    },
    Case {
        name: "flicker-60",
        options: "flicker = \"60\"",
    },
    Case {
        name: "white-balance-manual-3200",
        options: "white-balance = \"manual\"\nkelvin = 3200",
    },
    Case {
        name: "slow-in-dark-false",
        options: "slow-in-dark = false",
    },
];

/// The manual white balance at the default `kelvin` (5000), not recorded:
/// what the `kelvin` of `white-balance-manual-3200` is compared with.
static MANUAL_AT_5000: Case = Case {
    name: "white-balance-manual-5000",
    options: "white-balance = \"manual\"",
};

/// The overrides sets of lot L7 (the frame's controls), each recorded by
/// its lot (`tests/golden/overrides/<name>/`): one key each, the rest at
/// its default.
const CONTROL_CASES: [Case; 5] = [
    Case {
        name: "vibrance-0.5",
        options: "vibrance = 0.5",
    },
    Case {
        name: "sharpness-1",
        options: "sharpness = 1",
    },
    Case {
        name: "denoise-0",
        options: "denoise = 0",
    },
    Case {
        name: "temporal-false",
        options: "temporal = false",
    },
    Case {
        name: "even-light-strong",
        options: "even-light = \"strong\"",
    },
];

// ---------------------------------------------------------------------------
// References.

/// One user override: its directory under `overrides/` and its options.
#[derive(Debug, PartialEq, Eq)]
struct Case {
    name: &'static str,
    options: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Set {
    /// The shipped settings: never regenerated after L0.
    Baseline,
    /// A user override.
    Overrides(&'static Case),
    /// A size offered after L0, with the shipped settings (3840x2160):
    /// each file recorded once, by the lot that adds the size
    /// ([`SIZES_WRITE`]), never rewritten.
    Sizes,
}

impl Set {
    fn dir(self) -> String {
        match self {
            Set::Baseline => "baseline".to_owned(),
            Set::Overrides(case) => format!("overrides/{}", case.name),
            Set::Sizes => "sizes".to_owned(),
        }
    }

    /// The user's options of the set's runs.
    fn options(self) -> Option<&'static str> {
        match self {
            Set::Baseline | Set::Sizes => None,
            Set::Overrides(case) => Some(case.options),
        }
    }
}

/// The environment variable that rewrites references.
const WRITE_VAR: &str = "HYPRNUX_CAMERA_GOLDEN_WRITE";
/// The environment variable that turns the GPU part off.
const GPU_VAR: &str = "HYPRNUX_CAMERA_GOLDEN_GPU";
/// The value of [`WRITE_VAR`] that records the sizes set's missing files
/// only, and compares everything else.
const SIZES_WRITE: &str = "sizes";

/// Whether this run rewrites `set`'s references (the sizes set: writes
/// the missing ones, [`check`]).
fn writes(set: Set) -> bool {
    match std::env::var(WRITE_VAR).as_deref() {
        Err(_) | Ok("") => false,
        Ok("overrides") => matches!(set, Set::Overrides(_)),
        Ok(SIZES_WRITE) => set == Set::Sizes,
        Ok("baseline") => true,
        Ok(other) => {
            panic!("{WRITE_VAR}={other}: \"overrides\", \"{SIZES_WRITE}\" or \"baseline\" expected")
        }
    }
}

fn reference_path(set: Set, name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(set.dir())
        .join(format!("{name}.txt"))
}

/// The comment heading every reference file.
fn header(set: Set, what: &str) -> String {
    let rule = match set {
        Set::Baseline => "# Baseline (shipped settings), recorded by tests/golden.rs at the L0\n\
             # commit, code of 63bc6ef45. NEVER regenerate it from a later lot:\n\
             # a difference is a change of the default picture.\n"
            .to_owned(),
        Set::Overrides(case) => format!(
            "# Overrides (the user's `{}`). A lot that changes an\n\
             # override's effect on purpose may rewrite this set\n\
             # (HYPRNUX_CAMERA_GOLDEN_WRITE=overrides) and says why.\n",
            case.options.replace('\n', "; ")
        ),
        Set::Sizes => "# A size offered after L0 (shipped settings), recorded once by\n\
             # the lot that adds it (HYPRNUX_CAMERA_GOLDEN_WRITE=sizes writes a\n\
             # missing file only). NEVER rewrite it: a difference is a change\n\
             # of that size's picture.\n"
            .to_owned(),
    };
    format!("# hyprnux-camera-stack golden reference: {what}\n{rule}")
}

/// Compares `lines` with the reference `name` of `set`, or writes it (the
/// sizes set: only when the file is missing).
fn check(set: Set, name: &str, comments: &str, lines: &[String]) {
    let path = reference_path(set, name);
    if writes(set) && !(set == Set::Sizes && path.exists()) {
        let mut text = comments.to_owned();
        for line in lines {
            text.push_str(line);
            text.push('\n');
        }
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, text).unwrap();
        eprintln!("golden: wrote {} ({} lines)", path.display(), lines.len());
        return;
    }
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "golden: no reference {} ({e}); references are recorded once, at L0",
            path.display()
        )
    });
    let want: Vec<&str> = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .collect();
    let differ = want
        .iter()
        .zip(lines)
        .filter(|(w, g)| **w != g.as_str())
        .count();
    if let Some(at) = (0..want.len().max(lines.len()))
        .find(|&i| want.get(i).copied() != lines.get(i).map(String::as_str))
    {
        panic!(
            "golden: {} differs from its reference ({} of {} lines differ, {} lines now); \
             first at line {at}:\n  reference: {}\n  now:       {}",
            path.display(),
            differ + want.len().abs_diff(lines.len()),
            want.len(),
            lines.len(),
            want.get(at).copied().unwrap_or("(none)"),
            lines.get(at).map_or("(none)", String::as_str)
        );
    }
    eprintln!("golden: {} equal ({} lines)", path.display(), lines.len());
}

// ---------------------------------------------------------------------------
// Words and checksums.

/// FNV-1a (64-bit) over bytes.
fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

fn fnv1a_words(words: &[u32]) -> u64 {
    fnv1a(words.iter().flat_map(|w| w.to_le_bytes()))
}

fn fnv1a_f32(values: &[f32]) -> u64 {
    fnv1a(values.iter().flat_map(|v| v.to_bits().to_le_bytes()))
}

/// The output's sample checksum: `camera/frame.rs`'s `sample_checksum`
/// (FNV-1a over the sample bytes of every plane's rows; a row's padding
/// and the buffer's tail are not the frame's).
fn sample_checksum(layout: &OutputLayout, bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for plane in layout.planes() {
        for row in 0..u64::from(plane.rows) {
            let Ok(at) = usize::try_from(plane.offset + row * u64::from(plane.stride)) else {
                continue;
            };
            let end = (at + plane.row_bytes as usize).min(bytes.len());
            for &byte in bytes.get(at..end).unwrap_or(&[]) {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    hash
}

/// One frame's tuning as words.
fn tuning_words(t: &Tuning) -> String {
    let mut s = String::new();
    let f = |s: &mut String, v: f32| {
        let _ = write!(s, " {:08x}", v.to_bits());
    };
    s.push_str("wb");
    t.white_balance.iter().for_each(|&v| f(&mut s, v));
    s.push_str(" dg");
    f(&mut s, t.digital_gain);
    s.push_str(" ccm");
    t.ccm.iter().flatten().for_each(|&v| f(&mut s, v));
    let look = &t.look;
    let shoulder = look.shoulder();
    let _ = write!(
        s,
        " lift {:016x} look {:016x} {:016x} {:016x} {:016x} {:?} again",
        t.lift.gain().to_bits(),
        look.contrast().to_bits(),
        look.gamma().to_bits(),
        look.saturation().to_bits(),
        shoulder.knee_ev().to_bits(),
        shoulder.bend()
    );
    f(&mut s, t.analogue_gain);
    s
}

// ---------------------------------------------------------------------------
// The sensor, the settings, the stream's shape.

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

fn run_dir() -> PathBuf {
    std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")))
}

/// The shipped sensor file and its full mode (the mode the daemon streams).
fn sensor() -> (SensorDescription, Mode) {
    let path = data_dir().join("sensors/ov08x40.yaml");
    let bytes = std::fs::read(&path).unwrap();
    let sensor = SensorDescription::from_yaml(Path::new("ov08x40.yaml"), &bytes).unwrap();
    let mode = sensor
        .modes()
        .iter()
        .find(|m| (m.size().w(), m.size().h()) == FULL)
        .unwrap()
        .clone();
    (sensor, mode)
}

/// The loops of a stream as the daemon builds them: the shipped
/// `config.toml`, an empty machine directory, and the user's options as
/// the relay sends them (`files::from_relay`), through `files::read`.
fn camera_loops(sensor: &SensorDescription, mode: &Mode, set: Set) -> CameraLoops {
    let config_dir = run_dir().join("golden-empty-config");
    std::fs::create_dir_all(&config_dir).unwrap();
    let user = set
        .options()
        .map(|text| files::from_relay(&StreamOptions::new(text.to_owned()).unwrap()));
    let mut settings = files::Settings::default();
    let mut tuning = files::read(
        &mut settings,
        (Some(&data_dir()), &config_dir),
        (sensor, mode),
        user.as_ref(),
        files::Reread::ALL,
    );
    assert_eq!(tuning.refused, 0, "the shipped files are refused");
    // The per-sensor levels as `camera/mod.rs` reads them at a stream
    // start (lot L2): the shipped `sensors/ov08x40.toml` at the strength
    // of `matrix` (lot L3), none by default.
    let module = tuning.calibration.take();
    let layered = sensor_files::SensorFiles::default().read(
        Some(&data_dir()),
        &config_dir,
        sensor,
        module.as_ref(),
        None,
    );
    assert_eq!(layered.refused, 0, "the shipped sensor files are refused");
    assert_eq!(&layered.sensor, sensor);
    assert_eq!(layered.colour.ccm().len(), 10);
    let strength = files::matrix_strength(&tuning.effective);
    // The shipped `matrix` is 0 (none); only a set that names `matrix`
    // moves it.
    if !set.options().is_some_and(|text| text.contains("matrix")) {
        assert_eq!(strength, MatrixStrength::NONE);
    }
    // The digital gain range the fake's QUERY_EXT_CTRL gives, read by
    // `camera/mod.rs` before the warm batch.
    let digital = ControlInfo {
        id: CID_DIGITAL_GAIN,
        minimum: 1024,
        maximum: 4095,
        step: 1,
        default_value: 2560,
        flags: 0,
    };
    CameraLoops::new(sensor, mode, tuning)
        .unwrap()
        .with_colour(ColourTuning::new(layered.colour, strength))
        .with_digital_control(Some(&digital))
}

/// The ISP side of a stream: `camera/mod.rs`'s `IspShape::new`.
struct Shape {
    raw: RawLayout,
    plan: Plan,
    config: StreamConfig,
    tables: StreamTables,
    front: Front,
}

fn shape(format: OutputFormat, (w, h): (u32, u32)) -> Shape {
    let raw = ov08x40(Packing::Csi2Raw10, PACKED_STRIDE).unwrap();
    let plan = stream_plan(
        &raw,
        &PlanRequest::new(w, h),
        &SensorConfig::default(),
        true,
    )
    .unwrap();
    let config = StreamConfig {
        format,
        period_ns: PERIOD_NS,
        ..StreamConfig::default()
    };
    let tables = StreamTables::new(&raw, &plan, config.clone()).unwrap();
    let (front, _) = front_of(&raw, &plan, &SensorConfig::default(), true);
    Shape {
        raw,
        plan,
        config,
        tables,
        front,
    }
}

/// The stream's tables besides the shape (`camera/mod.rs`'s start): the
/// identity grid, the dynamic thresholds at the highest measured gain, the
/// histogram bins, the empty static map.
struct Stream {
    grid: GainGrid,
    noise: FrameNoise,
    thresholds: DefectThresholds,
    bins: HistogramBins,
    map: DefectMap,
}

impl Stream {
    fn new(raw: &RawLayout) -> Stream {
        let noise = FrameNoise::ov08x40();
        let thresholds = DefectThresholds::new(
            &noise.highest(),
            DefectThresholds::DEFAULT_K,
            DefectThresholds::DEFAULT_T0_DN,
        )
        .unwrap();
        Stream {
            grid: GainGrid::identity(1, raw.width(), raw.height()).unwrap(),
            noise,
            thresholds,
            bins: HistogramBins::default(),
            map: DefectMap::new(raw.width(), raw.height()),
        }
    }
}

/// What every frame is processed with besides its input (`camera/frame.rs`
/// `FramePath::submit`): the look's tone table and saturation, the
/// parameters, the noise fit at the frame's gain, the quad field's grid.
struct Frames {
    look: LookState,
    quad: Option<QuadPath>,
    /// The checksum of the tone table in force.
    tone: u64,
    /// The table to write before the next frame, when it changed.
    new_curve: Option<ToneCurve>,
}

impl Frames {
    fn new(shape: &Shape, sensor: &SensorDescription, stream: &Stream) -> Frames {
        let transfer = shape.config.colorimetry.transfer;
        // Before any `set_tone`, the pass's table is the stream's own.
        let tone = fnv1a_f32(&shape.tables.lut);
        Frames {
            look: LookState::new(transfer),
            quad: QuadPath::new(&shape.raw, &shape.plan, shape.front, sensor, &stream.grid)
                .unwrap(),
            tone,
            new_curve: None,
        }
    }

    /// The frame's parameters and noise; the tone table to write, if any,
    /// waits in `new_curve`.
    fn params(
        &mut self,
        index: u32,
        ts_ns: u64,
        t: &Tuning,
        noise: &FrameNoise,
    ) -> (FrameParams, NoiseAtGain) {
        self.look.set_look(t.look);
        // `camera/frame.rs`: the frame's `site-pattern` before its grid.
        if let Some(quad) = self.quad.as_mut() {
            quad.set_pattern(t.site_pattern);
        }
        let params = FrameParams {
            frame_index: index,
            timestamp_ns: ts_ns,
            white_balance: t.white_balance,
            digital_gain: t.digital_gain,
            ccm: self.look.colour(t.ccm),
            controls: t.controls,
            ..FrameParams::default()
        };
        self.new_curve = self.look.curve_for(t.lift);
        if let Some(curve) = &self.new_curve {
            self.tone = fnv1a_f32(curve.lut());
        }
        (params, noise.at(t.analogue_gain))
    }

    fn grid<'a>(&'a self, base: &'a GainGrid) -> &'a GainGrid {
        self.quad.as_ref().map_or(base, QuadPath::grid)
    }
}

// ---------------------------------------------------------------------------
// The paced fake's painter (capture/src/fake/paced.rs, `Painter`, private
// there): seed 1, `steady` (no bright zone) and `lamp` (a bright zone of
// reflectance 4 over three patches of the top row, which wakes the
// highlight guard and the mid-tone lift).

/// The scene's light: DN per exposure line at unity gain (`SCENE_LEVEL`).
const SCENE_LEVEL: f64 = 0.08;
const REFLECTANCE: (f64, f64) = (0.1, 0.9);
const WHITE: [f64; 3] = [1.0 / 1.6738, 1.0, 1.0 / 1.7645];
const WHITE_DN: u16 = 1023;
const HOT_PIXELS: usize = 16;
/// `PacedConfig::new`'s seed.
const PACED_SEED: u64 = 1;
/// The bright zone of `wall` and `lamp`: patch row band 1, columns 3..6.
const BRIGHT_BAND: usize = 1;
const BRIGHT_COLUMNS: std::ops::Range<usize> = 3..6;

/// The paced fake's scenarios recorded here (`Scenario`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Paced {
    Steady,
    Lamp,
}

impl Paced {
    fn name(self) -> &'static str {
        match self {
            Paced::Steady => "steady",
            Paced::Lamp => "lamp",
        }
    }

    /// `Scenario::bright`.
    fn bright(self) -> Option<f64> {
        match self {
            Paced::Steady => None,
            Paced::Lamp => Some(4.0),
        }
    }
}

struct Painter {
    width: usize,
    height: usize,
    bytesperline: usize,
    black: u16,
    unity: f64,
    columns: [(usize, usize); 6],
    rows: [(usize, usize); 4],
    patches: [[f64; 3]; 24],
    hot: [(usize, usize); HOT_PIXELS],
    samples: Vec<u16>,
}

impl Painter {
    fn new(sensor: &SensorDescription, bright: Option<f64>) -> Painter {
        let (w, h) = (FULL.0 as usize, FULL.1 as usize);
        let columns = std::array::from_fn(|i| {
            let start = w / 8 + i * (w * 3 / 4) / 6;
            (start, start + (w * 3 / 4) / 6 * 3 / 4)
        });
        let rows = std::array::from_fn(|j| {
            let start = h / 6 + j * (h * 2 / 3) / 4;
            (start, start + (h * 2 / 3) / 4 * 3 / 4)
        });
        let mut rng = SplitMix64::new(PACED_SEED ^ 0x7061_7463_6865_7321);
        let (lo, hi) = REFLECTANCE;
        let mut patches: [[f64; 3]; 24] =
            std::array::from_fn(|_| std::array::from_fn(|_| lo + (hi - lo) * rng.unit()));
        if let Some(r) = bright {
            for column in BRIGHT_COLUMNS {
                patches[(BRIGHT_BAND - 1) * 6 + column] = [r; 3];
            }
        }
        let mut hot = [(0, 0); HOT_PIXELS];
        let mut n = 0;
        while n < HOT_PIXELS {
            let at = (
                rng.range(0, w.saturating_sub(1) as u64) as usize,
                rng.range(0, h.saturating_sub(1) as u64) as usize,
            );
            if !hot[..n].contains(&at) {
                hot[n] = at;
                n += 1;
            }
        }
        let black = sensor.black_level().levels()[1];
        Painter {
            width: w,
            height: h,
            bytesperline: PACKED_STRIDE as usize,
            black: u16::try_from(black).unwrap_or(0),
            unity: f64::from(sensor.analogue_gain().unity().get()),
            columns,
            rows,
            patches,
            hot,
            samples: vec![0; w],
        }
    }

    fn band(&self, y: usize) -> usize {
        self.rows
            .iter()
            .position(|&(a, b)| (a..b).contains(&y))
            .map_or(0, |j| j + 1)
    }

    fn reflectance(&self, x: usize, band: usize, c: usize) -> f64 {
        if band > 0 {
            if let Some(i) = self.columns.iter().position(|&(a, b)| (a..b).contains(&x)) {
                return self.patches[(band - 1) * 6 + i][c];
            }
        }
        let (lo, hi) = REFLECTANCE;
        lo + (hi - lo) * x as f64 / (self.width.max(2) - 1) as f64
    }

    /// `digital`: the sensor's digital gain over the driver's default (1
    /// at the default).
    fn paint(&mut self, light: f64, exposure: u32, gain: u32, digital: f64, bytes: &mut [u8]) {
        let scale = 2.0 * light * f64::from(exposure) * f64::from(gain) / self.unity * digital;
        let black = f64::from(self.black);
        let stride = self.bytesperline;
        let mut previous: [Option<usize>; 2] = [None, None];
        for y in 0..self.height {
            if (y + 1) * stride > bytes.len() {
                return;
            }
            let band = self.band(y);
            let parity = y % 2;
            if y >= 2 && previous[parity] == Some(band) {
                let from = (y - 2) * stride;
                bytes.copy_within(from..from + stride, y * stride);
                continue;
            }
            previous[parity] = Some(band);
            for x in 0..self.width {
                let c = match (parity, x % 2) {
                    (0, 1) => 0,
                    (1, 0) => 2,
                    _ => 1,
                };
                let dn = black + self.reflectance(x, band, c) * WHITE[c] * scale;
                self.samples[x] = dn.round().min(f64::from(WHITE_DN)) as u16;
            }
            pack(&self.samples, &mut bytes[y * stride..(y + 1) * stride]);
        }
        for &(x, y) in &self.hot {
            set_sample(&mut bytes[y * stride..(y + 1) * stride], x, WHITE_DN);
        }
    }
}

/// SGRBG10P: 4 samples in 5 bytes (`paced.rs`'s `pack`, packed).
fn pack(samples: &[u16], line: &mut [u8]) {
    for (d, s) in line
        .as_chunks_mut::<5>()
        .0
        .iter_mut()
        .zip(samples.chunks(4))
    {
        let mut low = 0u8;
        for (i, byte) in d[..4].iter_mut().enumerate() {
            let v = s.get(i).copied().unwrap_or(0);
            *byte = (v >> 2) as u8;
            low |= ((v & 3) as u8) << (2 * i);
        }
        d[4] = low;
    }
}

fn set_sample(line: &mut [u8], x: usize, value: u16) {
    let (group, i) = (x / 4 * 5, x % 4);
    if let Some(d) = line.get_mut(group..group + 5) {
        d[i] = (value >> 2) as u8;
        d[4] = (d[4] & !(3 << (2 * i))) | (((value & 3) as u8) << (2 * i));
    }
}

// ---------------------------------------------------------------------------
// The closed loop: the simulated sensor's timing and latches, the daemon's
// loops, a per-frame step that returns the frame's statistics.

/// A frame handed to the per-frame step.
struct FrameIn<'a> {
    index: u32,
    ts_ns: u64,
    tuning: &'a Tuning,
    /// The painted raw frame (the paced runs only).
    raw: &'a [u8],
}

/// The sensor side of a run: its simulator and scene, and the painter
/// when the frames are painted.
struct Run {
    sensor: SensorDescription,
    sim: SimSensor,
    scene: Scene,
    loops: CameraLoops,
    painter: Option<Painter>,
    raw: Vec<u8>,
}

fn positive(v: f64) -> Positive {
    Positive::new(v).unwrap()
}

/// The digital gain the daemon writes before STREAMON (`warm()`'s batch,
/// lot L10's `digital-gain`), else the driver's default the sensor keeps.
fn written_digital_gain(sensor: &SensorDescription, loops: &CameraLoops) -> GainCode {
    match loops.warm().get(Control::DigitalGain) {
        Some(ControlWrite::DigitalGain(code)) => code,
        _ => sensor.digital_gain().driver_default(),
    }
}

impl Run {
    /// `fake:steady` or `fake:lamp` as the paced fake builds it
    /// (`Paced::new`, `Paced::simulator`, `Paced::initial_state`): seed 1,
    /// no jitter, latch at half the frame, the scene's level 0.08 (the same
    /// light for both); the first controls the shortest frame, half of its
    /// exposure maximum, unity gain.
    fn paced(set: Set, scenario: Paced) -> Run {
        let (sensor, mode) = sensor();
        let loops = camera_loops(&sensor, &mode, set);
        let mut config = SimConfig::new(&mode, PACED_SEED).unwrap();
        config.jitter_ns = 0;
        config.latch = Fraction::new(0.5).unwrap();
        config.frames = u64::MAX;
        let scene = Scene::new(positive(SCENE_LEVEL));
        let frame_length = mode.frame_length().min();
        let exposure = mode.exposure().max_for(frame_length);
        let initial = hyprnux_camera_stack_sensor::ledger::ControlState {
            frame_length,
            exposure: Lines::new(exposure.get() / 2).unwrap(),
            analogue_gain: GainCode::new(sensor.analogue_gain().unity().get()).unwrap(),
            digital_gain: written_digital_gain(&sensor, &loops),
        };
        let sim = SimSensor::new(&sensor, &mode, config, scene.clone(), initial).unwrap();
        let painter = Painter::new(&sensor, scenario.bright());
        let raw = ov08x40(Packing::Csi2Raw10, PACKED_STRIDE).unwrap();
        Run {
            raw: vec![0; usize::try_from(raw.frame_bytes()).unwrap()],
            sensor,
            sim,
            scene,
            loops,
            painter: Some(painter),
        }
    }

    /// The simulator's own statistics: light steps of x4 and /16, a 100 Hz
    /// flicker, coloured zones, its default timing (jitter, late
    /// dispatches); nothing painted.
    fn simulated(set: Set) -> Run {
        let (sensor, mode) = sensor();
        let loops = camera_loops(&sensor, &mode, set);
        let mut config = SimConfig::new(&mode, 3).unwrap();
        config.late_dispatch = Some(Fraction::new(0.1).unwrap());
        let scene = Scene::new(positive(SCENE_LEVEL))
            .step(120, positive(4.0))
            .step(240, positive(1.0 / 16.0))
            .step(360, positive(4.0))
            .step(480, positive(8.0))
            .flicker(FlickerHz::Hz100, Fraction::new(0.05).unwrap())
            .colourful(Fraction::new(0.3).unwrap());
        let initial = {
            let frame_length = mode.frame_length().min();
            hyprnux_camera_stack_sensor::ledger::ControlState {
                frame_length,
                exposure: Lines::new(mode.exposure().max_for(frame_length).get() / 2).unwrap(),
                analogue_gain: GainCode::new(sensor.analogue_gain().unity().get()).unwrap(),
                digital_gain: written_digital_gain(&sensor, &loops),
            }
        };
        let sim = SimSensor::new(&sensor, &mode, config, scene.clone(), initial).unwrap();
        Run {
            sensor,
            sim,
            scene,
            loops,
            painter: None,
            raw: Vec::new(),
        }
    }

    /// `frames` delivered frames: the loops' events in the simulator's
    /// order, each frame's tuning taken before its processing
    /// (`tuning_for`), its statistics given to the loops after
    /// (`on_frame`), as the daemon's W1 and W2. `step` processes a frame
    /// and returns its statistics (none: the frame ran without S4) and the
    /// rest of its line. Returns one line per frame.
    fn run(
        &mut self,
        frames: usize,
        empty: &StatsSlot,
        mut step: impl FnMut(&FrameIn<'_>, &FrameStats) -> (Option<StatsSlot>, String),
    ) -> Vec<String> {
        let mut lines = Vec::with_capacity(frames);
        let mut scratch = self.sim.new_stats().unwrap();
        let mut index = 0u32;
        while lines.len() < frames {
            match self.sim.next_event(&mut scratch).unwrap() {
                SensorEvent::StartOfFrame(sof) => {
                    if let Some(batch) = self.loops.on_start_of_frame(sof, self.sim.now()) {
                        self.sim.submit(batch).unwrap();
                    }
                }
                SensorEvent::Frame(ts) => {
                    let (k, state) = self.sim.truth().last_frame.unwrap();
                    let sequence = u32::try_from(k).unwrap();
                    let tuning = self.loops.tuning_for(sequence);
                    if let Some(painter) = &mut self.painter {
                        painter.paint(
                            self.scene.level_at(k),
                            state.exposure.get(),
                            state.analogue_gain.get(),
                            self.sensor.digital_gain().ratio(state.digital_gain),
                            &mut self.raw,
                        );
                    }
                    let input = FrameIn {
                        index,
                        ts_ns: ts.ns(),
                        tuning: &tuning,
                        raw: &self.raw,
                    };
                    let (stats, rest) = step(&input, &scratch);
                    let stats_on = stats.is_some();
                    let slot = stats.as_ref().unwrap_or(empty);
                    self.loops
                        .on_frame(ts, sequence, tuning.digital_gain, slot, stats_on);
                    if let Some(batch) = self.loops.request_ready(self.sim.now()) {
                        self.sim.submit(batch).unwrap();
                    }
                    lines.push(format!(
                        "frame {index} seq {sequence} exp {} gain {} {}{rest}",
                        state.exposure.get(),
                        state.analogue_gain.get(),
                        tuning_words(&tuning)
                    ));
                    index += 1;
                }
                SensorEvent::CallDone(span) => {
                    if let Some(batch) = self.loops.call_done(span, None) {
                        self.sim.submit(batch).unwrap();
                    }
                }
                SensorEvent::CallFailed(span, applied) => {
                    if let Some(batch) = self.loops.call_done(span, Some(applied)) {
                        self.sim.submit(batch).unwrap();
                    }
                }
                SensorEvent::End => break,
            }
        }
        assert_eq!(lines.len(), frames, "the simulator ended early");
        lines
    }
}

/// A slot of `stats` as the GPU's S4 writes it (the inverse of
/// `loops::copy_stats`).
fn slot_of(stats: &FrameStats, index: u32, ts_ns: u64) -> StatsSlot {
    let w = stats.window();
    let shape = SlotShape {
        zones_x: stats.zones_x(),
        zones_y: stats.zones_y(),
        row_pairs: (w.h() / 2).min(MAX_ROW_PAIRS),
        phase_sums: false,
    };
    let header = SlotHeader {
        frame_index: index,
        timestamp_ns: ts_ns,
        window: IspRect {
            x: w.x(),
            y: w.y(),
            width: w.w(),
            height: w.h(),
        },
        gain_grid_id: 0,
    };
    let mut slot = StatsSlot::new(shape, &header);
    let word = |v: i32| u32::from_ne_bytes(v.to_ne_bytes());
    slot.refill(|words: &mut [u32]| -> Result<(), SlotError> {
        for (z, zone) in stats.zones[..shape.zones()].iter().enumerate() {
            let at = shape.zone_offset(z);
            words[at..at + 4].copy_from_slice(&zone.sums.map(word));
            words[at + 4] = zone.valid;
            words[at + 5] = zone.clipped;
            words[at + 6] = zone.max;
        }
        let h = shape.histogram_offset();
        words[h..h + stats.histogram.len()].copy_from_slice(&stats.histogram);
        let r = shape.rows_offset();
        for (pair, &sum) in stats.rows[..shape.row_pairs as usize].iter().enumerate() {
            words[r + pair] = word(sum);
        }
        let c = slot_word::COUNTERS;
        words[c] = stats.quads;
        words[c + 1] = stats.valid_quads;
        words[c + 2..c + 6].copy_from_slice(&stats.clipped);
        Ok(())
    })
    .unwrap();
    slot
}

/// A slot with no statistics, for frames that ran without S4.
fn empty_slot(plan: &Plan) -> StatsSlot {
    StatsSlot::new(
        SlotShape::from_window(&plan.window),
        &SlotHeader {
            frame_index: 0,
            timestamp_ns: 0,
            window: plan.window.rect,
            gain_grid_id: 0,
        },
    )
}

// ---------------------------------------------------------------------------
// The CPU lane on `fake:steady` and `fake:lamp`.

/// The daemon's frame on the CPU: the sensor domain (S1-S4, its
/// statistics feed the loops), the quad field, the CPU lane (S5-S8) with
/// the stream's tables as N14 runs it (`camera/frame.rs` `judge`; the
/// 3A's tone table is the GPU's, recorded here as its checksum).
fn paced_cpu(set: Set, scenario: Paced) -> Vec<String> {
    paced_cpu_with(set, scenario, false)
}

/// [`paced_cpu`]; with `toned`, each frame's tone table is also put in
/// force on the CPU lane before the frame runs, as the GPU's pass takes
/// `set_tone` (the look's `contrast` and `gamma` reach the output
/// bytes only through that table). The references are recorded with
/// `toned` off, as at L0.
fn paced_cpu_with(set: Set, scenario: Paced, toned: bool) -> Vec<String> {
    let mut run = Run::paced(set, scenario);
    let shape = shape(OutputFormat::Nv12, STREAM_SIZE);
    let stream = Stream::new(&shape.raw);
    let mut frames = Frames::new(&shape, &run.sensor, &stream);
    let mut lane =
        L2Lane::new(shape.raw, shape.plan.clone(), shape.config.clone(), THREADS).unwrap();
    let mut out = vec![0u8; usize::try_from(shape.tables.output.size()).unwrap()];
    let empty = empty_slot(&shape.plan);
    let sensor_config = SensorConfig::default();
    run.run(STEADY_FRAMES, &empty, |input, _| {
        let (params, noise) = frames.params(input.index, input.ts_ns, input.tuning, &stream.noise);
        let grid = frames.grid(&stream.grid).clone();
        if toned {
            if let Some(curve) = frames.new_curve.take() {
                lane.set_tone(&curve).unwrap();
            }
        }
        let domain = run_sensor_domain(
            &SensorInput {
                layout: &shape.raw,
                frame: input.raw,
                plan: &shape.plan,
                grid: &grid,
                thresholds: &stream.thresholds,
                bins: &stream.bins,
                static_map: Some(&stream.map),
                config: &sensor_config,
                frame_params: &params,
                slot_bands: 1,
            },
            THREADS,
        )
        .unwrap();
        lane.process_plane(
            &domain.plane,
            domain.corrupt,
            &params,
            &noise,
            grid.mean_gain(),
            &mut out,
        )
        .unwrap();
        let checksum = sample_checksum(lane.output_layout(), &out);
        if let (Some(quad), Some(stats)) = (frames.quad.as_mut(), domain.stats.as_ref()) {
            quad.update(stats);
        }
        let stats = domain.stats.as_ref().map_or(0, |s| fnv1a_words(s.words()));
        let rest = format!(
            " | tone {:016x} grid {:08x} stats {stats:016x} out {checksum:016x}",
            frames.tone,
            grid.id()
        );
        (domain.stats, rest)
    })
}

// ---------------------------------------------------------------------------
// Fixed synthetic raws through the CPU render.

#[derive(Debug, Clone, Copy)]
enum Raw {
    /// A grey ramp and 24 patches under a daylight cast, with shot and
    /// read noise.
    Chart,
    /// Fine stripes and rings, a clipped square, samples under black, hot
    /// and cold pixels.
    Edges,
    /// A dim scene at high gain: 18 DN above black and its noise.
    Dim,
}

impl Raw {
    fn name(self) -> &'static str {
        match self {
            Raw::Chart => "chart",
            Raw::Edges => "edges",
            Raw::Dim => "dim",
        }
    }

    /// The packed raw frame, from a fixed seed.
    fn bytes(self) -> Vec<u8> {
        let (w, h) = (FULL.0 as usize, FULL.1 as usize);
        let stride = PACKED_STRIDE as usize;
        let mut bytes = vec![0u8; stride * h];
        let mut rng = SplitMix64::new(0x676f_6c64_656e ^ self as u64);
        let mut patches = [[0.0f64; 3]; 24];
        for p in &mut patches {
            for c in p.iter_mut() {
                *c = 0.05 + 0.9 * rng.unit();
            }
        }
        let black = 64.0;
        let mut samples = vec![0u16; w];
        for y in 0..h {
            for (x, sample) in samples.iter_mut().enumerate() {
                let c = match (y % 2, x % 2) {
                    (0, 1) => 0,
                    (1, 0) => 2,
                    _ => 1,
                };
                let (fx, fy) = (x as f64 / w as f64, y as f64 / h as f64);
                let signal = match self {
                    Raw::Chart => {
                        let (px, py) = ((fx - 0.1) / 0.8 * 6.0, (fy - 0.15) / 0.7 * 4.0);
                        let r = if (0.0..6.0).contains(&px)
                            && (0.0..4.0).contains(&py)
                            && px.fract() < 0.8
                            && py.fract() < 0.8
                        {
                            patches[py as usize * 6 + px as usize][c]
                        } else {
                            0.05 + 0.9 * fx
                        };
                        700.0 * r * WHITE[c]
                    }
                    Raw::Edges => {
                        let (dx, dy) = (fx - 0.5, (fy - 0.5) * h as f64 / w as f64);
                        let ring = (900.0 * (dx * dx + dy * dy)).sin();
                        let stripe = ((x / (1 + y / 400)) % 2) as f64;
                        let base = 300.0 + 250.0 * ring + 120.0 * stripe;
                        if (0.6..0.75).contains(&fx) && (0.2..0.4).contains(&fy) {
                            2000.0
                        } else if fy > 0.92 {
                            -6.0
                        } else {
                            base
                        }
                    }
                    Raw::Dim => 18.0 * (0.5 + fx) * WHITE[c],
                };
                let variance = 2.93 * signal.max(0.0) + 13.81;
                let noisy = black + signal + variance.sqrt() * rng.gauss();
                *sample = noisy.round().clamp(0.0, 1023.0) as u16;
            }
            pack(&samples, &mut bytes[y * stride..(y + 1) * stride]);
        }
        if let Raw::Edges = self {
            for i in 0..64u64 {
                let x = rng.range(0, w as u64 - 1) as usize;
                let y = rng.range(0, h as u64 - 1) as usize;
                let value = if i % 2 == 0 { 1023 } else { 0 };
                set_sample(&mut bytes[y * stride..(y + 1) * stride], x, value);
            }
        }
        bytes
    }
}

/// One render: a raw, an output, a look and lift, the frame's colour and
/// gains, the analogue gain of its noise fit.
struct Render {
    raw: Raw,
    format: OutputFormat,
    size: (u32, u32),
    look: (f64, f64, f64),
    lift: f64,
    white_balance: [f32; 4],
    digital_gain: f32,
    analogue_gain: f32,
}

impl Render {
    fn name(&self) -> String {
        format!(
            "{} {:?} {}x{} look {:?} lift {} wb {:?} dg {} again {}",
            self.raw.name(),
            self.format,
            self.size.0,
            self.size.1,
            self.look,
            self.lift,
            self.white_balance,
            self.digital_gain,
            self.analogue_gain
        )
    }

    fn look(&self) -> Look {
        Look::new(self.look.0, self.look.1, self.look.2).unwrap()
    }

    fn params(&self, look: &Look) -> FrameParams {
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        FrameParams {
            white_balance: self.white_balance,
            digital_gain: self.digital_gain,
            ccm: look.saturate(identity),
            ..FrameParams::default()
        }
    }
}

const DAYLIGHT: [f32; 4] = [1.6738, 1.0, 1.0, 1.7645];

/// The neutral look of the renders.
const NEUTRAL: (f64, f64, f64) = (1.0, 2.2, 1.0);

/// A render in daylight.
fn render(
    raw: Raw,
    format: OutputFormat,
    size: (u32, u32),
    look: (f64, f64, f64),
    lift: f64,
    digital_gain: f32,
    analogue_gain: f32,
) -> Render {
    Render {
        raw,
        format,
        size,
        look,
        lift,
        white_balance: DAYLIGHT,
        digital_gain,
        analogue_gain,
    }
}

/// The sizes set's renders: the offered 3840x2160, demosaic and
/// a cubic step of 321/320 from the full image, on the chart and the edges.
fn size_renders() -> Vec<Render> {
    vec![
        render(
            Raw::Chart,
            OutputFormat::Nv12,
            (3840, 2160),
            NEUTRAL,
            1.0,
            1.0,
            1.0,
        ),
        render(
            Raw::Edges,
            OutputFormat::Nv12,
            (3840, 2160),
            NEUTRAL,
            1.0,
            1.0,
            1.0,
        ),
    ]
}

fn renders() -> Vec<Render> {
    let neutral = NEUTRAL;
    vec![
        render(
            Raw::Chart,
            OutputFormat::Nv12,
            (1280, 720),
            neutral,
            1.0,
            1.0,
            1.0,
        ),
        render(
            Raw::Chart,
            OutputFormat::Nv12,
            (1920, 1080),
            (1.15, 2.6, 1.2),
            1.5,
            1.25,
            1.0,
        ),
        render(
            Raw::Chart,
            OutputFormat::Nv12,
            (3852, 2176),
            neutral,
            1.0,
            1.0,
            1.0,
        ),
        render(
            Raw::Edges,
            OutputFormat::Bgra,
            (1280, 720),
            neutral,
            1.0,
            1.0,
            1.0,
        ),
        render(
            Raw::Edges,
            OutputFormat::Nv12,
            (640, 480),
            (1.3, 2.6, 1.2),
            1.0,
            1.0,
            1.0,
        ),
        render(
            Raw::Dim,
            OutputFormat::P010,
            (1280, 720),
            neutral,
            2.0,
            2.0,
            8.0,
        ),
        render(
            Raw::Dim,
            OutputFormat::I420,
            (1920, 1080),
            neutral,
            1.0,
            1.0,
            8.0,
        ),
    ]
}

/// The look's 3A tone into the stream's tables, as `isp-render`'s CPU path
/// takes it (`StreamConfig::tone`, `ToneCurve::tone_of_look`).
fn render_shape(r: &Render) -> Shape {
    let mut shape = shape(r.format, r.size);
    let lift = Lift::new(r.lift).unwrap();
    shape.config.tone = ToneCurve::tone_of_look(lift, &r.look());
    shape.tables = StreamTables::new(&shape.raw, &shape.plan, shape.config.clone()).unwrap();
    shape
}

fn cpu_renders(renders: Vec<Render>) -> Vec<String> {
    let mut lines = Vec::new();
    let mut raws: Vec<(u8, Vec<u8>)> = Vec::new();
    for r in renders {
        let key = r.raw as u8;
        if !raws.iter().any(|(k, _)| *k == key) {
            raws.push((key, r.raw.bytes()));
        }
        let bytes = &raws.iter().find(|(k, _)| *k == key).unwrap().1;
        let shape = render_shape(&r);
        let stream = Stream::new(&shape.raw);
        let params = r.params(&r.look());
        let noise = stream.noise.at(r.analogue_gain);
        let domain = run_sensor_domain(
            &SensorInput {
                layout: &shape.raw,
                frame: bytes,
                plan: &shape.plan,
                grid: &stream.grid,
                thresholds: &stream.thresholds,
                bins: &stream.bins,
                static_map: Some(&stream.map),
                config: &SensorConfig::default(),
                frame_params: &params,
                slot_bands: 1,
            },
            THREADS,
        )
        .unwrap();
        let mut lane =
            L2Lane::new(shape.raw, shape.plan.clone(), shape.config.clone(), THREADS).unwrap();
        let mut out = vec![0u8; usize::try_from(shape.tables.output.size()).unwrap()];
        lane.process_plane(
            &domain.plane,
            domain.corrupt,
            &params,
            &noise,
            stream.grid.mean_gain(),
            &mut out,
        )
        .unwrap();
        lines.push(format!(
            "{} | raw {:016x} tone {:016x} stats {:016x} out {:016x}",
            r.name(),
            fnv1a(bytes.iter().copied()),
            fnv1a_f32(&shape.tables.lut),
            domain.stats.as_ref().map_or(0, |s| fnv1a_words(s.words())),
            sample_checksum(lane.output_layout(), &out)
        ));
    }
    lines
}

// ---------------------------------------------------------------------------
// The tests without a GPU.

fn simulated(set: Set) -> Vec<String> {
    let mut run = Run::simulated(set);
    let empty = {
        let stats = run.sim.new_stats().unwrap();
        slot_of(&stats, 0, 0)
    };
    run.run(SIM_FRAMES, &empty, |input, stats| {
        (
            Some(slot_of(stats, input.index, input.ts_ns)),
            String::new(),
        )
    })
}

#[test]
fn tuning_on_simulated_statistics_baseline() {
    let set = Set::Baseline;
    check(
        set,
        "tuning-simulated",
        &header(set, "Tuning words per frame on the simulator's statistics"),
        &simulated(set),
    );
}

#[test]
fn tuning_on_simulated_statistics_overrides() {
    let set = Set::Overrides(&OVERRIDE);
    check(
        set,
        "tuning-simulated",
        &header(set, "Tuning words per frame on the simulator's statistics"),
        &simulated(set),
    );
}

/// The control write's deadline is the write's own time. W2
/// works between a frame's statistics and its control write (the
/// FrameReady, the defect map): 3.6 to 4.5 ms measured on the paced fake
/// after a light step. A batch whose statistics come before D but whose
/// write would start after D moves whole to the next start of frame:
/// nothing is written between D and the next SOF (design §4, "One write
/// per frame"). The paced fake's simulator (latch at half the period, no
/// jitter), each frame's statistics 15 ms after the next start of frame
/// and 4 ms of work before the write (D is 17.5 ms): no call lands late.
#[test]
fn a_control_write_past_the_deadline_waits_for_the_next_frame() {
    const STATS_AFTER_SOF_NS: u64 = 15_000_000;
    const WORK_NS: u64 = 4_000_000;
    let (sensor, mode) = sensor();
    let mut loops = camera_loops(&sensor, &mode, Set::Baseline);
    let mut config = SimConfig::new(&mode, PACED_SEED).unwrap();
    config.jitter_ns = 0;
    config.latch = Fraction::new(0.5).unwrap();
    config.frame_after_next_sof = true;
    config.frames = 240;
    let scene = Scene::new(positive(SCENE_LEVEL))
        .step(60, positive(4.0))
        .step(120, positive(0.25))
        .step(180, positive(4.0));
    let frame_length = mode.frame_length().min();
    let initial = hyprnux_camera_stack_sensor::ledger::ControlState {
        frame_length,
        exposure: Lines::new(mode.exposure().max_for(frame_length).get() / 2).unwrap(),
        analogue_gain: GainCode::new(sensor.analogue_gain().unity().get()).unwrap(),
        digital_gain: written_digital_gain(&sensor, &loops),
    };
    let mut sim = SimSensor::new(&sensor, &mode, config, scene, initial).unwrap();
    let mut stats = sim.new_stats().unwrap();
    loop {
        match sim.next_event(&mut stats).unwrap() {
            SensorEvent::StartOfFrame(sof) => {
                if let Some(batch) = loops.on_start_of_frame(sof, sim.now()) {
                    sim.submit(batch).unwrap();
                }
            }
            SensorEvent::Frame(ts) => {
                let (k, _) = sim.truth().last_frame.unwrap();
                let sequence = u32::try_from(k).unwrap();
                let tuning = loops.tuning_for(sequence);
                let slot = slot_of(&stats, sequence, ts.ns());
                sim.advance_to(sim.now().plus_ns(STATS_AFTER_SOF_NS));
                loops.on_frame(ts, sequence, tuning.digital_gain, &slot, true);
                sim.advance_to(sim.now().plus_ns(WORK_NS));
                if let Some(batch) = loops.request_ready(sim.now()) {
                    sim.submit(batch).unwrap();
                }
            }
            SensorEvent::CallDone(span) => {
                if let Some(batch) = loops.call_done(span, None) {
                    sim.submit(batch).unwrap();
                }
            }
            SensorEvent::CallFailed(span, applied) => {
                if let Some(batch) = loops.call_done(span, Some(applied)) {
                    sim.submit(batch).unwrap();
                }
            }
            SensorEvent::End => break,
        }
    }
    let truth = sim.truth().counters;
    let report = loops.report();
    assert!(
        truth.calls >= 20,
        "too few calls to judge: {truth:?}; {report}"
    );
    assert_eq!(
        truth.slipped_calls, 0,
        "calls landed after their frame: {truth:?}; {report}"
    );
    // And the run went through the deferral: no slipped call proves
    // nothing if no write was ever past D. The scheduler's `deferred`
    // count is on the loops' report line ("scheduler: N deferred past the
    // deadline"). This drives the loops' calls in their order; the order
    // inside mod.rs `publish()` (the defect map, the FrameReady, then the
    // time read for `request_ready`) is guarded only by the bench
    // (tests/camera.rs).
    let deferred: u64 = report
        .split("scheduler: ")
        .nth(1)
        .and_then(|rest| rest.split(' ').next())
        .and_then(|count| count.parse().ok())
        .unwrap_or_else(|| panic!("no scheduler count on the report: {report}"));
    eprintln!("golden: write past the deadline: {truth:?}; {deferred} deferred; {report}");
    assert!(
        deferred >= 1,
        "no write deferred past the deadline: {truth:?}; {report}"
    );
}

fn check_paced_cpu(set: Set, scenario: Paced) {
    let what = format!(
        "fake:{} on the CPU: Tuning words, tone table, grid, statistics, CPU-lane output",
        scenario.name()
    );
    check(
        set,
        &format!("cpu-{}", scenario.name()),
        &header(set, &what),
        &paced_cpu(set, scenario),
    );
}

#[test]
fn cpu_lane_on_fake_steady_baseline() {
    check_paced_cpu(Set::Baseline, Paced::Steady);
}

#[test]
fn cpu_lane_on_fake_steady_overrides() {
    check_paced_cpu(Set::Overrides(&OVERRIDE), Paced::Steady);
}

/// A bright zone: the highlight guard and the mid-tone lift at work.
#[test]
fn cpu_lane_on_fake_lamp_baseline() {
    check_paced_cpu(Set::Baseline, Paced::Lamp);
}

#[test]
fn cpu_lane_on_fake_lamp_overrides() {
    check_paced_cpu(Set::Overrides(&OVERRIDE), Paced::Lamp);
}

#[test]
fn cpu_render_of_synthetic_raws() {
    let set = Set::Baseline;
    check(
        set,
        "cpu-render",
        &header(set, "the CPU render of fixed synthetic raws"),
        &cpu_renders(renders()),
    );
}

/// The sizes offered after L0, through the same CPU render.
#[test]
fn cpu_render_of_the_new_sizes() {
    let set = Set::Sizes;
    check(
        set,
        "cpu-render-3840x2160",
        &header(set, "the CPU render of fixed synthetic raws at 3840x2160"),
        &cpu_renders(size_renders()),
    );
}

/// The override reaches the picture: the two sets differ where they must.
#[test]
fn the_override_changes_the_tuning() {
    let (base, over) = (
        simulated(Set::Baseline),
        simulated(Set::Overrides(&OVERRIDE)),
    );
    let differ = base.iter().zip(&over).filter(|(a, b)| a != b).count();
    assert!(
        differ > SIM_FRAMES / 2,
        "brightness 0.5 changed {differ} frames"
    );
}

// ---------------------------------------------------------------------------
// Lots L6 and L10: one override each, on the simulated statistics and the
// CPU lane on `fake:steady` and `fake:lamp`. Lot L7: one frame control
// each, on the CPU lane on `fake:steady` (and `fake:lamp` for the strong
// even light's headroom); the GPU part runs the same sets
// ([`gpu_on_this_machine`]). The Tuning words carry no control, so the
// simulated statistics would equal the baseline's: not recorded.

/// The lines of a baseline reference.
fn baseline_lines(name: &str) -> Vec<String> {
    let text = std::fs::read_to_string(reference_path(Set::Baseline, name)).unwrap();
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(str::to_owned)
        .collect()
}

/// A control case by name.
fn control_case(name: &str) -> &'static Case {
    CONTROL_CASES.iter().find(|c| c.name == name).unwrap()
}

/// The paced scenarios a control case records: `fake:lamp` too for the
/// strong even light (its bright zone is what the headroom keeps).
fn control_scenarios(case: &Case) -> &'static [Paced] {
    if case.name == "even-light-strong" {
        &[Paced::Steady, Paced::Lamp]
    } else {
        &[Paced::Steady]
    }
}

/// The frames whose line differs from the baseline's.
fn changed(lines: &[String], name: &str) -> usize {
    let base = baseline_lines(name);
    lines.iter().zip(&base).filter(|(a, b)| a != b).count()
}

/// Checks the case's references (simulated statistics, CPU lane on
/// `fake:steady` and `fake:lamp`) and returns how many frames of each
/// differ from the baseline.
fn check_case(name: &str) -> [usize; 3] {
    check_case_moved(name).lines
}

/// How a case's CPU references differ from the baseline's, frame by frame.
#[derive(Debug)]
struct Moved {
    /// Frames whose whole line differs: simulated, `fake:steady`,
    /// `fake:lamp`.
    lines: [usize; 3],
    /// Frames whose CPU-lane output differs: `fake:steady`, `fake:lamp`.
    out: [usize; 2],
    /// Frames whose tone table differs: `fake:steady`, `fake:lamp`.
    tone: [usize; 2],
}

/// [`check_case`], with the frames whose CPU-lane output and tone table
/// differ from the baseline's too.
fn check_case_moved(name: &str) -> Moved {
    let case = CASES.iter().find(|c| c.name == name).unwrap();
    let set = Set::Overrides(case);
    let sim = simulated(set);
    check(
        set,
        "tuning-simulated",
        &header(set, "Tuning words per frame on the simulator's statistics"),
        &sim,
    );
    let mut moved = Moved {
        lines: [changed(&sim, "tuning-simulated"), 0, 0],
        out: [0; 2],
        tone: [0; 2],
    };
    for (i, scenario) in [Paced::Steady, Paced::Lamp].into_iter().enumerate() {
        let what = format!(
            "fake:{} on the CPU: Tuning words, tone table, grid, statistics, CPU-lane output",
            scenario.name()
        );
        let name = format!("cpu-{}", scenario.name());
        let lines = paced_cpu(set, scenario);
        check(set, &name, &header(set, &what), &lines);
        moved.lines[i + 1] = changed(&lines, &name);
        let base = baseline_lines(&name);
        let differ = |key: &str| {
            lines
                .iter()
                .zip(&base)
                .filter(|(a, b)| column(a, key) != column(b, key))
                .count()
        };
        moved.out[i] = differ("out");
        moved.tone[i] = differ("tone");
    }
    eprintln!(
        "golden: {name} changes {moved:?} frames (lines of simulated, steady, lamp; output; tone)"
    );
    moved
}

/// The baseline's `fake:steady` run with each frame's tone table in force
/// on the CPU lane ([`paced_cpu_with`]), run once for the cases below.
fn toned_baseline() -> &'static [String] {
    static LINES: OnceLock<Vec<String>> = OnceLock::new();
    LINES.get_or_init(|| paced_cpu_with(Set::Baseline, Paced::Steady, true))
}

/// How many `fake:steady` frames' CPU-lane output differs from the
/// baseline's when both put the tone table in force, as the GPU's pass
/// does (not recorded).
fn toned_output_moved(name: &str) -> usize {
    let case = CASES.iter().find(|c| c.name == name).unwrap();
    let lines = paced_cpu_with(Set::Overrides(case), Paced::Steady, true);
    let moved = lines
        .iter()
        .zip(toned_baseline())
        .filter(|(a, b)| column(a, "out") != column(b, "out"))
        .count();
    eprintln!("golden: {name} with the table in force: {moved} of {STEADY_FRAMES} outputs differ");
    moved
}

/// `contrast = 1.3`: the tone table moves on every frame, so the picture
/// does once the table is in force (the recorded CPU lane keeps the
/// stream's table, as at L0).
#[test]
fn case_contrast() {
    let moved = check_case_moved("contrast-1.3");
    assert!(moved.lines[0] > SIM_FRAMES / 2, "{moved:?}");
    assert!(
        moved.tone.iter().all(|&t| t > STEADY_FRAMES / 2),
        "{moved:?}"
    );
    assert!(toned_output_moved("contrast-1.3") > STEADY_FRAMES / 2);
}

/// `gamma = 2.6`: the tone table moves on every frame, so the picture does
/// once the table is in force.
#[test]
fn case_gamma() {
    let moved = check_case_moved("gamma-2.6");
    assert!(moved.lines[0] > SIM_FRAMES / 2, "{moved:?}");
    assert!(
        moved.tone.iter().all(|&t| t > STEADY_FRAMES / 2),
        "{moved:?}"
    );
    assert!(toned_output_moved("gamma-2.6") > STEADY_FRAMES / 2);
}

/// `saturation = 1.5`: the colour matrix moves, so the CPU lane's output
/// does on every frame (the table stays).
#[test]
fn case_saturation() {
    let moved = check_case_moved("saturation-1.5");
    assert!(moved.lines[0] > SIM_FRAMES / 2, "{moved:?}");
    assert!(
        moved.out.iter().all(|&o| o > STEADY_FRAMES / 2),
        "{moved:?}"
    );
}

/// `matrix = 1`: the sensor's colour matrices come in (none by default),
/// so the colour matrix and the CPU lane's output move on every frame.
#[test]
fn case_matrix() {
    let moved = check_case_moved("matrix-1");
    assert!(moved.lines[0] > SIM_FRAMES / 2, "{moved:?}");
    assert!(
        moved.out.iter().all(|&o| o > STEADY_FRAMES / 2),
        "{moved:?}"
    );
}

/// `flicker = "60"`: on the simulator's 100 Hz flicker (a 50 Hz mains) the
/// exposure takes the 60 Hz steps instead.
#[test]
fn case_flicker_60() {
    let [sim, _, _] = check_case("flicker-60");
    assert!(sim > 0, "flicker = \"60\" changed no frame");
}

/// `white-balance = "manual"` and `kelvin = 3200`: the white balance is
/// the manual one on every frame, and `kelvin` moves it (the manual white
/// balance at the default 5000 K is another one).
#[test]
fn case_white_balance_manual_and_kelvin() {
    let [sim, steady, lamp] = check_case("white-balance-manual-3200");
    assert!(sim > SIM_FRAMES / 2 && steady > 0 && lamp > 0);
    let case = CASES
        .iter()
        .find(|c| c.name == "white-balance-manual-3200")
        .unwrap();
    let warm = simulated(Set::Overrides(case));
    let plain = simulated(Set::Overrides(&MANUAL_AT_5000));
    let differ = warm.iter().zip(&plain).filter(|(a, b)| a != b).count();
    eprintln!("golden: kelvin 3200 against 5000 changes {differ} of {SIM_FRAMES} frames");
    assert!(differ > SIM_FRAMES / 2, "kelvin moved {differ} frames");
}

/// `slow-in-dark = false`: in the simulator's dark step the exposure stops
/// at the frame's time instead of a 1/15 s one.
#[test]
fn case_slow_in_dark_false() {
    let [sim, _, _] = check_case("slow-in-dark-false");
    assert!(sim > 0, "slow-in-dark = false changed no frame");
}

/// `temperature = 0.5`: the white balance moves on every frame.
#[test]
fn case_temperature() {
    let [sim, steady, lamp] = check_case("temperature-0.5");
    assert!(sim > SIM_FRAMES / 2 && steady > 0 && lamp > 0);
}

/// `tint = 0.5`: the white balance moves on every frame.
#[test]
fn case_tint() {
    let [sim, steady, lamp] = check_case("tint-0.5");
    assert!(sim > SIM_FRAMES / 2 && steady > 0 && lamp > 0);
}

/// `hue = 30`: the colour matrix turns on every frame.
#[test]
fn case_hue() {
    let [sim, steady, lamp] = check_case("hue-30");
    assert!(sim > SIM_FRAMES / 2 && steady > 0 && lamp > 0);
}

/// `highlights = "off"`: no guard, so the bright zone of `fake:lamp`
/// exposes as the mid-tones ask.
#[test]
fn case_highlights_off() {
    let [_, _, lamp] = check_case("highlights-off");
    assert!(lamp > 0);
}

/// `even-light = "off"`: no guard and no lift.
#[test]
fn case_even_light_off() {
    let [_, _, lamp] = check_case("even-light-off");
    assert!(lamp > 0);
}

/// `awb-clip = false`: clipped zones vote; `fake:lamp`'s bright zone moves
/// the white.
#[test]
fn case_awb_clip_false() {
    let [sim, _, lamp] = check_case("awb-clip-false");
    assert!(sim + lamp > 0);
}

/// `digital-gain = "unity"`: the analogue gain takes over the sensor's
/// digital gain.
#[test]
fn case_digital_gain_unity() {
    let [sim, steady, lamp] = check_case("digital-gain-unity");
    assert!(sim > 0 && steady > 0 && lamp > 0);
}

/// The value after `key` in a frame's line (`tone`, `out`).
fn column<'a>(line: &'a str, key: &str) -> &'a str {
    line.split_once(&format!(" {key} "))
        .and_then(|(_, rest)| rest.split_whitespace().next())
        .unwrap_or("")
}

/// Checks a control case's CPU references and returns, per scenario, how
/// many frames' CPU-lane output and tone table differ from the baseline.
fn check_control(name: &str) -> Vec<(usize, usize)> {
    let case = control_case(name);
    let set = Set::Overrides(case);
    control_scenarios(case)
        .iter()
        .map(|&scenario| {
            let what = format!(
                "fake:{} on the CPU: Tuning words, tone table, grid, statistics, CPU-lane output",
                scenario.name()
            );
            let file = format!("cpu-{}", scenario.name());
            let lines = paced_cpu(set, scenario);
            check(set, &file, &header(set, &what), &lines);
            let base = baseline_lines(&file);
            let differ = |key: &str| {
                lines
                    .iter()
                    .zip(&base)
                    .filter(|(a, b)| column(a, key) != column(b, key))
                    .count()
            };
            let (out, tone) = (differ("out"), differ("tone"));
            eprintln!(
                "golden: {name} on fake:{}: {out} outputs and {tone} tone tables of {} frames differ",
                scenario.name(),
                lines.len()
            );
            (out, tone)
        })
        .collect()
}

/// `vibrance = 0.5`: every frame's colours move (the fake's patches are
/// coloured).
#[test]
fn control_vibrance() {
    let [(out, tone)] = check_control("vibrance-0.5")[..] else {
        unreachable!()
    };
    assert!(out == STEADY_FRAMES && tone == 0, "{out} {tone}");
}

/// `sharpness = 1`: every frame's edges move.
#[test]
fn control_sharpness() {
    let [(out, tone)] = check_control("sharpness-1")[..] else {
        unreachable!()
    };
    assert!(out == STEADY_FRAMES && tone == 0, "{out} {tone}");
}

/// `denoise = 0`: S7 passes S6's result through on every frame.
#[test]
fn control_denoise_off() {
    let [(out, tone)] = check_control("denoise-0")[..] else {
        unreachable!()
    };
    assert!(out == STEADY_FRAMES && tone == 0, "{out} {tone}");
}

/// How many of a control case's `fake:steady` frames keep the baseline's
/// output, measured on both lanes. Under `temporal = false`, three: frame
/// 0 (no history either way) and frames 3 and 4, where the 3A's first
/// gain steps (×2, then ×1.4) restart the default's history too (S7 and
/// the sharpening read the ages, so an equal output is an equal age: 0).
/// Every other case moves every frame.
fn unmoved_frames(case: &Case) -> usize {
    if case.name == "temporal-false" {
        3
    } else {
        0
    }
}

/// `temporal = false`: S6 passes each frame through.
#[test]
fn control_temporal_off() {
    let case = control_case("temporal-false");
    let [(out, tone)] = check_control(case.name)[..] else {
        unreachable!()
    };
    assert!(
        out == STEADY_FRAMES - unmoved_frames(case) && tone == 0,
        "{out} {tone}"
    );
}

/// `even-light = "strong"`: the tone table takes the headroom on every
/// frame (the CPU lane here keeps the stream's table, as at L0, so only the
/// table's checksum moves; the GPU part shows the picture).
#[test]
fn control_even_light_strong() {
    for (out, tone) in check_control("even-light-strong") {
        assert!(tone == STEADY_FRAMES && out == 0, "{out} {tone}");
    }
}

// ---------------------------------------------------------------------------
// The GPU part.

/// The Intel render node, or why the GPU part does not run.
fn gpu_node() -> Result<RenderMinor, String> {
    if std::env::var(GPU_VAR).as_deref() == Ok("off") {
        return Err(format!("{GPU_VAR}=off"));
    }
    match std::env::var("VK_ICD_FILENAMES") {
        Ok(icd) if icd.contains("intel_icd") && !icd.contains(':') => {}
        _ => {
            return Err(
                "VK_ICD_FILENAMES does not name the Intel driver alone (set it to \
                 /usr/share/vulkan/icd.d/intel_icd.json; no other GPU is woken)"
                    .into(),
            )
        }
    }
    let mut names: Vec<String> = std::fs::read_dir("/sys/class/drm")
        .map_err(|e| format!("/sys/class/drm: {e}"))?
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("renderD"))
        .collect();
    names.sort();
    for name in names {
        let vendor = std::fs::read_to_string(format!("/sys/class/drm/{name}/device/vendor"))
            .unwrap_or_default();
        if vendor.trim() == "0x8086" {
            let minor: i64 = name
                .trim_start_matches("renderD")
                .parse()
                .map_err(|_| format!("{name}: not a render node"))?;
            return RenderMinor::new(minor).map_err(|e| e.to_string());
        }
    }
    Err("no Intel render node".into())
}

/// The adapter line of a GPU reference.
fn adapter_line(device: &ComputeDevice<'_>) -> String {
    let facts = device.facts();
    format!(
        "# gpu: {} (driver version {:#x})\n",
        facts.adapter.name, facts.driver_version
    )
}

/// The GPU reference was recorded on another adapter or driver: not
/// comparable.
fn other_adapter(set: Set, name: &str, line: &str) -> Option<String> {
    let text = std::fs::read_to_string(reference_path(set, name)).ok()?;
    let recorded = text.lines().find(|l| l.starts_with("# gpu: "))?;
    (format!("{recorded}\n") != line).then(|| recorded.trim_start_matches("# gpu: ").to_owned())
}

fn skip(why: &str) {
    eprintln!("golden: the GPU part is skipped: {why}");
}

/// A paced run through the ISP pass as the daemon runs it (L1 lane: one
/// staging memfd imported once and bound to every slot; the warm-up runs,
/// flagged corrupt; then per frame the look, the tone table, the quad
/// field's grid, the noise fit, the submit, the finish with one rerun at
/// most, the statistics for the loops and the quad field).
fn paced_gpu(device: &ComputeDevice<'_>, set: Set, scenario: Paced) -> Vec<String> {
    let mut run = Run::paced(set, scenario);
    let shape = shape(OutputFormat::Nv12, STREAM_SIZE);
    let stream = Stream::new(&shape.raw);
    let mut frames = Frames::new(&shape, &run.sensor, &stream);
    let frame_bytes = shape.raw.frame_bytes();
    let memfd = SealedMemfd::create(
        c"hyprnux-camera-golden-staging",
        frame_bytes.div_ceil(4096) * 4096,
    )
    .unwrap();
    let mapping = memfd.map_for_device().unwrap();
    let mut staging = memfd.into_mapped().unwrap();
    let import = device
        .import_host_mapping(&mapping, ImportMemoryType::Lowest)
        .unwrap();
    let mut pass = IspPass::new(
        device,
        &IspStream {
            layout: &shape.raw,
            plan: &shape.plan,
            tables: &shape.tables,
            sensor: SensorConfig::default(),
            static_map: Some(&stream.map),
            bands: 1,
            host_state: false,
        },
    )
    .unwrap();
    assert_eq!(pass.front(), shape.front);
    let tables = SensorTables {
        grid: &stream.grid,
        thresholds: &stream.thresholds,
        bins: &stream.bins,
    };
    for slot in 0..RING_SLOTS {
        pass.write_tables(slot, &tables).unwrap();
        pass.bind_input(slot, &import).unwrap();
    }
    // The warm-up (`FramePath::warm_up`): neutral tuning, flagged corrupt.
    for slot in 0..RING_SLOTS {
        let t = Tuning::default();
        let params = FrameParams {
            frame_index: slot as u32,
            white_balance: t.white_balance,
            digital_gain: t.digital_gain,
            ccm: t.ccm,
            controls: t.controls,
            ..FrameParams::default()
        };
        pass.prepare(
            slot,
            &stream.grid,
            &stream.noise.at(t.analogue_gain),
            &params,
            Some(true),
        )
        .unwrap();
        let gpu = pass.submit(slot).unwrap();
        pass.complete(gpu).unwrap();
        assert!(matches!(pass.finish(slot, true).unwrap(), Finish::Done(_)));
    }
    let (mut stats, mut defects) = pass.stats_buffers();
    let mut out = vec![0u8; usize::try_from(shape.tables.output.size()).unwrap()];
    let empty = empty_slot(&shape.plan);
    let len = usize::try_from(frame_bytes).unwrap();
    run.run(STEADY_FRAMES, &empty, |input, _| {
        let slot = input.index as usize % RING_SLOTS;
        staging.as_mut_slice()[..len].copy_from_slice(&input.raw[..len]);
        let _ = staging.write_back(0..len);
        store_fence();
        let (params, noise) = frames.params(input.index, input.ts_ns, input.tuning, &stream.noise);
        if let Some(curve) = frames.new_curve.take() {
            pass.set_tone(&curve).unwrap();
        }
        if let Some(quad) = &frames.quad {
            quad.write(&mut pass, slot).unwrap();
        }
        let grid = frames.grid(&stream.grid).clone();
        pass.prepare(slot, &grid, &noise, &params, Some(false))
            .unwrap();
        let gpu = pass.submit(slot).unwrap();
        pass.complete(gpu).unwrap();
        let mut reruns = 0;
        loop {
            match pass.finish(slot, false).unwrap() {
                Finish::Done(_) => break,
                Finish::Rerun if reruns == 0 => {
                    reruns += 1;
                    let gpu = pass.submit(slot).unwrap();
                    pass.complete(gpu).unwrap();
                }
                Finish::Rerun => panic!("a second rerun of frame {}", input.index),
            }
        }
        let stats_on = pass
            .read_stats_into(slot, &mut stats, &mut defects)
            .unwrap();
        if let Some(quad) = frames.quad.as_mut().filter(|_| stats_on) {
            quad.update(&stats);
        }
        pass.read_output(slot, &mut out).unwrap();
        let rest = format!(
            " | tone {:016x} grid {:08x} stats {:016x} reruns {reruns} out {:016x}",
            frames.tone,
            grid.id(),
            if stats_on {
                fnv1a_words(stats.words())
            } else {
                0
            },
            sample_checksum(pass.output_layout(), &out)
        );
        (stats_on.then(|| stats.clone()), rest)
    })
}

fn gpu_renders(device: &ComputeDevice<'_>, renders: Vec<Render>) -> Vec<String> {
    let mut lines = Vec::new();
    let mut raws: Vec<(u8, Vec<u8>)> = Vec::new();
    for r in renders {
        let key = r.raw as u8;
        if !raws.iter().any(|(k, _)| *k == key) {
            raws.push((key, r.raw.bytes()));
        }
        let bytes = &raws.iter().find(|(k, _)| *k == key).unwrap().1;
        // The pass takes the look as the daemon gives it: `set_tone` of
        // `ToneCurve::of_look` over the stream's own tables.
        let shape = shape(r.format, r.size);
        let stream = Stream::new(&shape.raw);
        let look = r.look();
        let params = r.params(&look);
        let noise = stream.noise.at(r.analogue_gain);
        let frame_bytes = usize::try_from(shape.raw.frame_bytes()).unwrap();
        let memfd = SealedMemfd::create(
            c"hyprnux-camera-golden-render",
            (frame_bytes as u64).div_ceil(4096) * 4096,
        )
        .unwrap();
        let mapping = memfd.map_for_device().unwrap();
        let mut staging = memfd.into_mapped().unwrap();
        staging.as_mut_slice()[..frame_bytes].copy_from_slice(&bytes[..frame_bytes]);
        let _ = staging.write_back(0..frame_bytes);
        store_fence();
        let import = device
            .import_host_mapping(&mapping, ImportMemoryType::Lowest)
            .unwrap();
        let mut pass = IspPass::new(
            device,
            &IspStream {
                layout: &shape.raw,
                plan: &shape.plan,
                tables: &shape.tables,
                sensor: SensorConfig::default(),
                static_map: Some(&stream.map),
                bands: 1,
                host_state: false,
            },
        )
        .unwrap();
        pass.write_tables(
            0,
            &SensorTables {
                grid: &stream.grid,
                thresholds: &stream.thresholds,
                bins: &stream.bins,
            },
        )
        .unwrap();
        pass.bind_input(0, &import).unwrap();
        let curve = ToneCurve::of_look(Lift::new(r.lift).unwrap(), &look, pass.transfer());
        let tone = fnv1a_f32(curve.lut());
        pass.set_tone(&curve).unwrap();
        pass.prepare(0, &stream.grid, &noise, &params, Some(false))
            .unwrap();
        let gpu = pass.submit(0).unwrap();
        pass.complete(gpu).unwrap();
        assert!(matches!(pass.finish(0, false).unwrap(), Finish::Done(_)));
        let (mut stats, mut defects) = pass.stats_buffers();
        let stats_on = pass.read_stats_into(0, &mut stats, &mut defects).unwrap();
        let mut out = vec![0u8; usize::try_from(shape.tables.output.size()).unwrap()];
        pass.read_output(0, &mut out).unwrap();
        // The BGRA the relay offers is opaque (the live-picture
        // helper converts it to RGBA in one pass and trusts the byte).
        if r.format == OutputFormat::Bgra {
            let plane = &pass.output_layout().planes()[0];
            let mut pixels = 0usize;
            for j in 0..plane.rows as usize {
                let at = plane.offset as usize + j * plane.stride as usize;
                for (i, px) in out[at..at + plane.row_bytes as usize]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .enumerate()
                {
                    assert_eq!(px[3], 255, "{}: row {j}, pixel {i}", r.name());
                    pixels += 1;
                }
            }
            assert!(pixels > 0, "{}: no pixel checked", r.name());
        }
        lines.push(format!(
            "{} | raw {:016x} tone {tone:016x} stats {:016x} out {:016x}",
            r.name(),
            fnv1a(bytes.iter().copied()),
            if stats_on {
                fnv1a_words(stats.words())
            } else {
                0
            },
            sample_checksum(pass.output_layout(), &out)
        ));
    }
    lines
}

/// The GPU's BGRA render is opaque, every pixel (the live-picture
/// helper converts the relay's BGRA to RGBA in one pass and trusts the alpha
/// byte). It needs no reference, so it runs on any Intel driver; the check
/// itself is in [`gpu_renders`].
#[test]
fn gpu_bgra_alpha_is_255() {
    let minor = match gpu_node() {
        Ok(minor) => minor,
        Err(why) => return skip(&why),
    };
    let instance = match VulkanInstance::new() {
        Ok(instance) => instance,
        Err(error) => return skip(&format!("no Vulkan instance ({error})")),
    };
    let device = match ComputeDevice::open(&instance, minor) {
        Ok(device) => device,
        Err(error) => return skip(&format!("no Vulkan device on {minor:?} ({error})")),
    };
    if device.facts().adapter.vendor_id != VENDOR_INTEL {
        return skip("the render node is not an Intel GPU");
    }
    let bgra: Vec<Render> = renders()
        .into_iter()
        .filter(|r| r.format == OutputFormat::Bgra)
        .collect();
    assert!(!bgra.is_empty(), "no BGRA render in the set");
    let lines = gpu_renders(&device, bgra);
    eprintln!(
        "golden: {} GPU BGRA render(s), every alpha byte is 255",
        lines.len()
    );
}

/// The GPU part: `fake:steady` with both sets, and the synthetic raws (the
/// baseline's sizes, then the sizes set's); then lot L7's control cases
/// (their GPU output must move on every frame but the [`unmoved_frames`]
/// ones).
#[test]
fn gpu_on_this_machine() {
    let minor = match gpu_node() {
        Ok(minor) => minor,
        Err(why) => return skip(&why),
    };
    let instance = match VulkanInstance::new() {
        Ok(instance) => instance,
        Err(error) => return skip(&format!("no Vulkan instance ({error})")),
    };
    let device = match ComputeDevice::open(&instance, minor) {
        Ok(device) => device,
        Err(error) => return skip(&format!("no Vulkan device on {minor:?} ({error})")),
    };
    if device.facts().adapter.vendor_id != VENDOR_INTEL {
        return skip("the render node is not an Intel GPU");
    }
    let adapter = adapter_line(&device);
    eprintln!(
        "golden: GPU {} (driver version {:#x})",
        device.facts().adapter.name,
        device.facts().driver_version
    );
    // (set, the paced scenario or none for the synthetic raws); then lot
    // L7's control cases.
    let mut parts: Vec<(Set, Option<Paced>)> = vec![
        (Set::Baseline, Some(Paced::Steady)),
        (Set::Overrides(&OVERRIDE), Some(Paced::Steady)),
        (Set::Baseline, Some(Paced::Lamp)),
        (Set::Overrides(&OVERRIDE), Some(Paced::Lamp)),
        (Set::Baseline, None),
        (Set::Sizes, None),
    ];
    for case in &CONTROL_CASES {
        for &scenario in control_scenarios(case) {
            parts.push((Set::Overrides(case), Some(scenario)));
        }
    }
    // The control parts whose output did not move as measured, reported
    // after every part ran (so a write records them all).
    let mut still = Vec::new();
    // The parts run, and the parts skipped for another adapter or driver
    // with the distinct `# gpu:` values their references carry.
    let mut ran = 0usize;
    let mut skipped = 0usize;
    let mut recorded: Vec<String> = Vec::new();
    for (set, scenario) in parts {
        let (name, what) = match scenario {
            Some(s) => (
                format!("gpu-{}", s.name()),
                format!("fake:{} on the GPU (this machine)", s.name()),
            ),
            None if set == Set::Sizes => (
                "gpu-render-3840x2160".to_owned(),
                "the GPU render of fixed synthetic raws at 3840x2160 (this machine)".to_owned(),
            ),
            None => (
                "gpu-render".to_owned(),
                "the GPU render of fixed synthetic raws (this machine)".to_owned(),
            ),
        };
        if !writes(set) {
            if let Some(other) = other_adapter(set, &name, &adapter) {
                skip(&format!(
                    "{name}: its reference is from another GPU or driver ({other})"
                ));
                skipped += 1;
                if !recorded.contains(&other) {
                    recorded.push(other);
                }
                continue;
            }
        }
        ran += 1;
        let lines = match scenario {
            Some(s) => paced_gpu(&device, set, s),
            None if set == Set::Sizes => gpu_renders(&device, size_renders()),
            None => gpu_renders(&device, renders()),
        };
        check(set, &name, &(header(set, &what) + &adapter), &lines);
        if let Set::Overrides(case) = set {
            if CONTROL_CASES.contains(case)
                && other_adapter(Set::Baseline, &name, &adapter).is_none()
            {
                let base = baseline_lines(&name);
                let out = lines
                    .iter()
                    .zip(&base)
                    .filter(|(a, b)| column(a, "out") != column(b, "out"))
                    .count();
                eprintln!(
                    "golden: {} on the GPU, {name}: {out} of {} outputs differ from the baseline",
                    case.name,
                    lines.len()
                );
                if out != lines.len() - unmoved_frames(case) {
                    still.push(format!("{} {name}: {out} of {}", case.name, lines.len()));
                }
            }
        }
    }
    gpu_summary(ran, skipped, &recorded, &adapter);
    assert!(
        still.is_empty(),
        "control cases that did not move: {still:?}"
    );
}

/// The one summary line of the GPU part, on `stderr` directly: `eprintln!`
/// is captured by libtest, this is not, so a skip for another driver shows
/// in a plain `cargo test` run. It never fails the test.
fn gpu_summary(ran: usize, skipped: usize, recorded: &[String], adapter: &str) {
    use std::io::Write as _;
    let installed = adapter.trim_end().trim_start_matches("# gpu: ");
    let recorded = if recorded.is_empty() {
        "no reference from another driver".to_owned()
    } else {
        recorded.join(" | ")
    };
    let line = format!(
        "golden: GPU summary: {ran} parts run, {skipped} skipped for another driver; \
         recorded: {recorded}; installed: {installed}\n"
    );
    // A closed stderr is not a failure of the golden test.
    let _ = std::io::stderr().write_all(line.as_bytes());
}
