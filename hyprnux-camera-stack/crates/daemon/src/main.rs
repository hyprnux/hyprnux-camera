//! `hyprnux-camera-stack`: the camera daemon, the one process that holds the
//! camera.
//!
//! ```text
//! hyprnux-camera-stack --pipeline virtual|ipu6|fake:<scenario> --socket PATH
//!     [--data-dir DIR] [--config-dir DIR] [--state-dir DIR]
//!     [--capture-lane ladder|l1] [--measure-cpu] [--check-exact]
//!     [--save-raw DIR [--save-raw-after N] [--save-raw-count K]]
//!     [--slow-gpu MS[,FIRST_MS]] [--fake-pitch BYTES]
//!     [--fake-sensor PRESET[,PRESET] | --fake-graph FILE]
//!     [--sys-root DIR] [--served-file FILE]
//!     [--fake-stock-drivers | --fake-stock-drivers-when FILE]
//!                                  (fake:<scenario> in a fake-camera build only)
//!     [--inject-device-loss FRAME[:submit|completion]]...
//!                                  (fake:<scenario> in a fault-injection build only)
//! ```
//!
//! `--fake-pitch` pads the fake camera's packed lines to BYTES per line, as
//! the IPU6 pads the sensor's 4820 bytes to 4864. `--fake-sensor` puts the
//! bench's sensors (`unknown`, `mono`, `ov02e10`, `ov08x40-direct`)
//! straight on the fake IPU6's CSI2 receivers in place of the OV08X40
//! behind the CVS.
//! `--fake-graph` gives the fake a machine's graph as `media-ctl -p`
//! printed it (FILE is read once, nothing else is opened).
//!
//! `--inject-device-loss` loses the GPU device on purpose, just before the
//! submission of the frame FRAME (the buffer sequence), at the `submit` or at
//! the `completion` (the default): the stream must recover from it. It
//! repeats, in order. A build with the `fault-injection` feature only has it,
//! and it works with `--pipeline fake:<scenario>` only.
//!
//! `--fake-stock-drivers` makes the fake camera answer that the drivers behind
//! the CVS bridge are the kernel's own, not the DKMS build, as a machine whose
//! kernel DKMS did not build for would: the daemon must then serve no camera.
//! `--fake-stock-drivers-when FILE` makes it answer so only once FILE exists
//! (looked up at each question), and with the DKMS build until then: the
//! drivers change while the daemon runs. Giving both is giving the first.
//!
//! `--sys-root` gives a fake pipeline the tree its bound drivers are looked
//! up in, in place of `/sys` (without it a fake pipeline has no driver
//! bound), and `--served-file` the place of the `served` file, in place of
//! `served` next to the socket. The real pipeline has neither:
//! it reads `/sys`, and keeps the file beside its socket.
//!
//! `--pipeline virtual` is the development mode: unprivileged, a test
//! pattern written into the relay's buffers, no device opened. `ipu6` is
//! the camera through the kernel; `fake:<scenario>` (a build with the
//! `fake-camera` feature only) the paced fake camera behind the same code,
//! with the real GPU and the real loop. A command line the daemon refuses
//! is one line on stderr and exit 64. The seat owner (the one uid that may
//! run the relay) is the daemon's own uid.

#![forbid(unsafe_code)]

/// One journal line on stderr.
macro_rules! note {
    ($($arg:tt)*) => {
        eprintln!("hyprnux-camera-stack: {}", format_args!($($arg)*))
    };
}

mod camera;
mod client;
mod daemon;
mod modules;
mod pattern;
mod pipeline;
mod stream;
#[cfg(test)]
mod tests;

use std::io;
use std::os::unix::fs::FileTypeExt;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{bail, Context, Result};
use hyprnux_camera_stack_proto::{Connection, Listener, SocketPath};

use crate::camera::lanes::LanePolicy;
use crate::camera::raw_save::{RawSaveFlags, RawSaveOptions};
use crate::camera::{CameraDaemon, CameraOptions};
use crate::daemon::Daemon;
use crate::pipeline::{parse_choice, DataFiles, PipelineChoice, Usage};

/// The configuration directory (S5 reads it; logged until then).
const CONFIG_DIR: &str = "/etc/hyprnux/camera";
/// The Intel Vulkan driver, the only one a camera pipeline loads unless the
/// environment names one (enumerating another driver can wake its GPU).
const INTEL_ICD: &str = "/usr/share/vulkan/icd.d/intel_icd.json";
/// Where the kernel shows its drivers and the devices bound to them.
const SYS_ROOT: &str = "/sys";
/// The file where the daemon says what it serves, next to its socket: the
/// name every reader of it uses too (the sensor crate's `served_state`).
const SERVED_FILE: &str = hyprnux_camera_stack_sensor::served_state::FILE_NAME;

struct Options {
    pipeline: PipelineChoice,
    socket: SocketPath,
    data_dir: Option<PathBuf>,
    config_dir: PathBuf,
    state_dir: Option<PathBuf>,
    lanes: LanePolicy,
    measure_cpu: bool,
    check_exact: bool,
    save_raw: Option<RawSaveOptions>,
    #[cfg(feature = "fake-camera")]
    slow_gpu: Option<camera::slow::SlowGpu>,
    /// `--inject-device-loss`: the device losses to inject, in the order given.
    #[cfg(feature = "fault-injection")]
    inject_device_loss: Vec<camera::inject::Loss>,
    /// `--fake-pitch`: the fake camera's packed line pitch.
    #[cfg(feature = "fake-camera")]
    fake_pitch: Option<u32>,
    /// `--fake-sensor`: the bench's sensors (empty: the OV08X40 fixture).
    #[cfg(feature = "fake-camera")]
    fake_sensors: Vec<hyprnux_camera_stack_capture::fake::BenchSensor>,
    /// `--fake-graph`: a machine's recorded `media-ctl -p` print.
    #[cfg(feature = "fake-camera")]
    fake_graph: Option<String>,
    /// `--sys-root`: the tree a fake pipeline's bound drivers are read in.
    #[cfg(feature = "fake-camera")]
    sys_root: Option<PathBuf>,
    /// `--served-file`: where the `served` file is kept.
    #[cfg(feature = "fake-camera")]
    served_file: Option<PathBuf>,
    /// `--fake-stock-drivers`: the fake answers that the drivers are the
    /// kernel's own.
    #[cfg(feature = "fake-camera")]
    fake_stock_drivers: bool,
    /// `--fake-stock-drivers-when`: the fake answers so once this file exists.
    #[cfg(feature = "fake-camera")]
    fake_stock_drivers_when: Option<PathBuf>,
}

/// `--fake-sensor`'s presets, comma-separated.
#[cfg(feature = "fake-camera")]
fn fake_sensors(
    value: &str,
) -> Result<Vec<hyprnux_camera_stack_capture::fake::BenchSensor>, Usage> {
    use hyprnux_camera_stack_capture::fake::BenchSensor;
    value
        .split(',')
        .map(|name| {
            BenchSensor::preset(name.trim()).ok_or_else(|| {
                Usage(format!(
                    "--fake-sensor {name:?}: one of {}",
                    BenchSensor::PRESETS.join(", ")
                ))
            })
        })
        .collect()
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Options, Usage> {
    let (mut pipeline, mut socket) = (None, None);
    let (mut data_dir, mut config_dir, mut state_dir) = (None, PathBuf::from(CONFIG_DIR), None);
    let (mut lanes, mut measure_cpu, mut check_exact) = (LanePolicy::default(), false, false);
    let mut save_raw = RawSaveFlags::default();
    #[cfg(feature = "fake-camera")]
    let (mut slow_gpu, mut fake_pitch, mut sensors) = (None, None, Vec::new());
    #[cfg(feature = "fake-camera")]
    let mut fake_graph = None;
    #[cfg(feature = "fake-camera")]
    let (mut sys_root, mut served_file) = (None, None);
    #[cfg(feature = "fake-camera")]
    let mut fake_stock_drivers = false;
    #[cfg(feature = "fake-camera")]
    let mut fake_stock_drivers_when = None;
    #[cfg(feature = "fault-injection")]
    let mut inject_device_loss = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--measure-cpu" => {
                measure_cpu = true;
                continue;
            }
            "--check-exact" => {
                check_exact = true;
                continue;
            }
            #[cfg(feature = "fake-camera")]
            "--fake-stock-drivers" => {
                fake_stock_drivers = true;
                continue;
            }
            _ => {}
        }
        let value = args
            .next()
            .ok_or_else(|| Usage(format!("{arg} needs a value")))?;
        if save_raw.take(&arg, &value).map_err(Usage)? {
            continue;
        }
        match arg.as_str() {
            "--pipeline" => pipeline = Some(parse_choice(&value)?),
            "--socket" => {
                socket = Some(SocketPath::new(value).map_err(|e| Usage(format!("--socket: {e}")))?)
            }
            "--data-dir" => data_dir = Some(PathBuf::from(value)),
            "--config-dir" => config_dir = PathBuf::from(value),
            "--state-dir" => state_dir = Some(PathBuf::from(value)),
            "--capture-lane" => {
                lanes = LanePolicy::parse(&value)
                    .ok_or_else(|| Usage(format!("unknown capture lane {value:?}: ladder or l1")))?
            }
            #[cfg(feature = "fake-camera")]
            "--slow-gpu" => {
                slow_gpu = Some(camera::slow::SlowGpu::parse(&value).ok_or_else(|| {
                    Usage(format!(
                        "--slow-gpu {value:?}: MS or MS,FIRST_MS, whole milliseconds up to 60000"
                    ))
                })?)
            }
            #[cfg(feature = "fault-injection")]
            "--inject-device-loss" => {
                inject_device_loss.push(camera::inject::Loss::parse(&value).ok_or_else(|| {
                    Usage(format!(
                        "--inject-device-loss {value:?}: FRAME or FRAME:submit or FRAME:completion"
                    ))
                })?)
            }
            #[cfg(feature = "fake-camera")]
            "--fake-pitch" => {
                fake_pitch =
                    Some(value.parse::<u32>().map_err(|_| {
                        Usage(format!("--fake-pitch {value:?}: whole bytes per line"))
                    })?)
            }
            #[cfg(feature = "fake-camera")]
            "--fake-sensor" => sensors = fake_sensors(&value)?,
            #[cfg(feature = "fake-camera")]
            "--fake-graph" => {
                fake_graph = Some(
                    std::fs::read_to_string(&value)
                        .map_err(|e| Usage(format!("--fake-graph {value:?}: {e}")))?,
                )
            }
            #[cfg(feature = "fake-camera")]
            "--sys-root" => sys_root = Some(PathBuf::from(value)),
            #[cfg(feature = "fake-camera")]
            "--served-file" => served_file = Some(PathBuf::from(value)),
            #[cfg(feature = "fake-camera")]
            "--fake-stock-drivers-when" => fake_stock_drivers_when = Some(PathBuf::from(value)),
            _ => return Err(Usage(format!("unknown argument {arg:?}"))),
        }
    }
    let pipeline = pipeline.ok_or_else(|| Usage("--pipeline is required".into()))?;
    #[cfg(feature = "fake-camera")]
    for (flag, set) in [
        ("--slow-gpu", slow_gpu.is_some()),
        ("--fake-pitch", fake_pitch.is_some()),
        ("--fake-sensor", !sensors.is_empty()),
        ("--fake-graph", fake_graph.is_some()),
        ("--sys-root", sys_root.is_some()),
        ("--served-file", served_file.is_some()),
        ("--fake-stock-drivers", fake_stock_drivers),
        (
            "--fake-stock-drivers-when",
            fake_stock_drivers_when.is_some(),
        ),
    ] {
        if set && !matches!(pipeline, PipelineChoice::Fake(_)) {
            return Err(Usage(format!(
                "{flag} works with --pipeline fake:<scenario> only"
            )));
        }
    }
    #[cfg(feature = "fault-injection")]
    if !inject_device_loss.is_empty() && !matches!(pipeline, PipelineChoice::Fake(_)) {
        return Err(Usage(
            "--inject-device-loss works with --pipeline fake:<scenario> only".into(),
        ));
    }
    #[cfg(feature = "fake-camera")]
    if fake_graph.is_some() && !sensors.is_empty() {
        return Err(Usage(
            "--fake-graph and --fake-sensor: one graph or the other".into(),
        ));
    }
    Ok(Options {
        pipeline,
        socket: socket.ok_or_else(|| Usage("--socket is required".into()))?,
        data_dir,
        config_dir,
        state_dir,
        lanes,
        measure_cpu,
        check_exact,
        save_raw: save_raw.finish().map_err(Usage)?,
        #[cfg(feature = "fake-camera")]
        slow_gpu,
        #[cfg(feature = "fault-injection")]
        inject_device_loss,
        #[cfg(feature = "fake-camera")]
        fake_pitch,
        #[cfg(feature = "fake-camera")]
        fake_sensors: sensors,
        #[cfg(feature = "fake-camera")]
        fake_graph,
        #[cfg(feature = "fake-camera")]
        sys_root,
        #[cfg(feature = "fake-camera")]
        served_file,
        #[cfg(feature = "fake-camera")]
        fake_stock_drivers,
        #[cfg(feature = "fake-camera")]
        fake_stock_drivers_when,
    })
}

/// Listens on `path`. A socket left by a daemon that ended (no handler
/// removes it on SIGTERM) is replaced; a socket a live daemon answers on,
/// or any other file, is not. The name appears only once it listens
/// (`Listener::bind` renames a listening socket onto it).
fn listen(path: &SocketPath) -> Result<Listener> {
    let shown = path.as_path().display();
    match Listener::bind(path) {
        Err(error) if error.kind() == io::ErrorKind::AddrInUse => {
            if Connection::connect(path).is_ok() {
                bail!("another daemon serves {shown}");
            }
            let kind = std::fs::symlink_metadata(path.as_path())
                .with_context(|| format!("cannot inspect {shown}"))?
                .file_type();
            if !kind.is_socket() {
                bail!("{shown} exists and is not a socket");
            }
            std::fs::remove_file(path.as_path())
                .with_context(|| format!("cannot remove the stale socket {shown}"))?;
            note!("replaced the stale socket {shown}");
            Listener::bind(path).with_context(|| format!("cannot listen on {shown}"))
        }
        result => result.with_context(|| format!("cannot listen on {shown}")),
    }
}

fn main() -> ExitCode {
    let options = match parse(std::env::args().skip(1)) {
        Ok(options) => options,
        Err(Usage(line)) => {
            eprintln!("hyprnux-camera-stack: {line}");
            return ExitCode::from(64);
        }
    };
    match run(options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("hyprnux-camera-stack: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(options: Options) -> Result<()> {
    let owner = rustix::process::getuid().as_raw();
    if options.pipeline == PipelineChoice::Virtual {
        let listener = listen(&options.socket)?;
        note!(
            "serving {} with the virtual pipeline; the relay's uid is {owner}",
            options.socket.as_path().display()
        );
        return Daemon::new(Some(listener), Some(owner))?.run();
    }
    intel_vulkan_only();
    let camera = CameraOptions {
        data: DataFiles::new(options.data_dir.clone()),
        lanes: options.lanes,
        measure_cpu: options.measure_cpu,
        check_exact: options.check_exact,
        state_dir: options.state_dir.clone(),
        config_dir: options.config_dir.clone(),
        save_raw: options.save_raw.clone(),
        #[cfg(feature = "fake-camera")]
        slow_gpu: options.slow_gpu,
        #[cfg(feature = "fault-injection")]
        inject_device_loss: options.inject_device_loss.clone(),
        sys_root: sys_root(&options),
        served_file: served_file(&options),
    };
    note!(
        "data files: {}; configuration directory {} (settings and calibration, read at each stream start); state directory {} (the defect map)",
        camera.data.describe(),
        options.config_dir.display(),
        options
            .state_dir
            .as_ref()
            .map_or("none".to_owned(), |dir| dir.display().to_string())
    );
    match &options.pipeline {
        PipelineChoice::Virtual => Ok(()),
        PipelineChoice::Ipu6 => {
            let listener = listen(&options.socket)?;
            serving(&options, "ipu6", owner);
            let kernel = hyprnux_camera_stack_capture::Uapi::new()
                .map_err(|error| anyhow::anyhow!("the kernel event set: {error}"))?;
            CameraDaemon::new(kernel, listener, Some(owner), camera)?.run()
        }
        PipelineChoice::Fake(scenario) => run_fake(&options, scenario, owner, camera),
    }
}

/// The tree the bound drivers are looked up in: `/sys` for the
/// real pipeline; for a fake pipeline the `--sys-root` it was given, and
/// none without one, so that it never reads the machine's own `/sys`.
fn sys_root(options: &Options) -> Option<PathBuf> {
    if matches!(options.pipeline, PipelineChoice::Fake(_)) {
        fake_sys_root(options)
    } else {
        Some(PathBuf::from(SYS_ROOT))
    }
}

#[cfg(feature = "fake-camera")]
fn fake_sys_root(options: &Options) -> Option<PathBuf> {
    options.sys_root.clone()
}

#[cfg(not(feature = "fake-camera"))]
fn fake_sys_root(_: &Options) -> Option<PathBuf> {
    None
}

/// Where the `served` file is kept: the `--served-file` of a fake-camera
/// build, else `served` in the socket's folder.
fn served_file(options: &Options) -> Option<PathBuf> {
    #[cfg(feature = "fake-camera")]
    if let Some(file) = &options.served_file {
        return Some(file.clone());
    }
    options
        .socket
        .as_path()
        .parent()
        .map(|folder| folder.join(SERVED_FILE))
}

fn serving(options: &Options, pipeline: &str, owner: u32) {
    note!(
        "serving {} with the {pipeline} pipeline; the relay's uid is {owner}",
        options.socket.as_path().display()
    );
}

#[cfg(feature = "fake-camera")]
fn run_fake(options: &Options, scenario: &str, owner: u32, camera: CameraOptions) -> Result<()> {
    use hyprnux_camera_stack_capture::fake::{Paced, PacedConfig, Scenario};
    let scenario = Scenario::parse(scenario).context("unknown fake scenario")?;
    let paced = Paced::new(PacedConfig {
        packed_pitch: options.fake_pitch,
        bench: options.fake_sensors.clone(),
        recorded: options.fake_graph.clone(),
        stock_drivers: options.fake_stock_drivers,
        stock_drivers_when: options.fake_stock_drivers_when.clone(),
        ..PacedConfig::new(scenario)
    })?;
    let listener = listen(&options.socket)?;
    serving(options, &format!("fake:{}", scenario.name()), owner);
    CameraDaemon::new(paced, listener, Some(owner), camera)?.run()
}

#[cfg(not(feature = "fake-camera"))]
fn run_fake(_: &Options, scenario: &str, _: u32, _: CameraOptions) -> Result<()> {
    bail!("--pipeline fake:{scenario} needs a build with the fake-camera feature")
}

/// A camera pipeline loads the Intel Vulkan driver alone unless the
/// environment already names the drivers (VK_ICD_FILENAMES or
/// VK_DRIVER_FILES): the pipeline runs on the Intel GPU only, and loading
/// another vendor's driver can wake its GPU. Single-threaded here, before
/// any library reads the environment.
fn intel_vulkan_only() {
    let named = ["VK_ICD_FILENAMES", "VK_DRIVER_FILES"]
        .iter()
        .any(|name| std::env::var_os(name).is_some());
    if !named && std::path::Path::new(INTEL_ICD).is_file() {
        std::env::set_var("VK_DRIVER_FILES", INTEL_ICD);
        note!("Vulkan drivers: {INTEL_ICD} only");
    }
}
