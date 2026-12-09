//! `sensor-file`: prints a tester's starting `sensors/<sensor>.toml` for
//! one sensor, the values the stack uses now, each commented with
//! where it comes from (the sensor crate's `tester`).
//!
//! ```text
//! hyprnux-camera-stack-tool sensor-file SENSOR [--data-dir DIR] [--state-dir DIR]
//! hyprnux-camera-stack-tool sensor-file SENSOR --defaults FILE [--data-dir DIR]
//! hyprnux-camera-stack-tool sensor-file --config FILE --kelvin K
//! ```
//!
//! With `--config FILE --kelvin K`, `FILE` is a `config.toml`
//! a tester set the colour in (`matrix` and the six `mix-*`): the command
//! prints `ccm-fallback-kelvin = K` and the line `ccm-K = [...]` of the
//! matrix the camera used, `mixes x (I + s (MG - I))` with MG the generic
//! matrix and s the file's `matrix`, ready for a `sensors/<sensor>.toml`
//! (the colour then goes from `free` to `file`). `K` is the light the
//! tester worked under: a `config.toml` does not carry it, the maintainer
//! gives it, one file and one light each. `red-gain`, `blue-gain` and the
//! hue are comments, and a named `preset` gets a "not applied" comment. No
//! sensor name is taken; `--config` without `--kelvin` is a command-line
//! mistake (status 2).
//!
//! With `--defaults FILE`, `FILE` is a settings file the tester tuned (the
//! lines of a `config.toml`): the command prints the keys of it that differ
//! from the common defaults (the package's `<data>/config.toml` over the
//! built-in values) as the text of `sensor-defaults/SENSOR.toml`, the file
//! the camera reads as the sensor's own level. A key that level refuses (a
//! manual exposure or white balance, a preset other than "none", `min-size`)
//! is left out of the text and named in a comment, as is every other line
//! the reader ignored. The sensor's description is not needed for this.
//!
//! It reads files and nothing else: no device, no GPU, no socket. The
//! sensor's description is the shipped `<data>/sensors/<sensor>.yaml`
//! (`/usr/share/hyprnux/camera` by default), else the one the daemon read
//! from the sensor's driver and kept in its state folder,
//! `<state>/probed/<sensor>.yaml` (`$XDG_STATE_HOME/hyprnux-camera-stack`,
//! `~/.local/state/hyprnux-camera-stack` without it: the daemon's
//! `StateDirectory`). Exit status: 0 printed, 2 a command-line mistake, 65
//! a sensor file that does not read, 66 no sensor file for this sensor.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use std::fmt::Write as _;

use hyprnux_camera_stack_aaa::colour::{free_matrix, mix_matrix, GENERIC_MATRIX};
use hyprnux_camera_stack_sensor::config::{self, Key, Note, Source, Value};
use hyprnux_camera_stack_sensor::tester::{starting_file, Origin};
use hyprnux_camera_stack_sensor::tuning::{KELVIN_MAX, KELVIN_MIN};
use hyprnux_camera_stack_sensor::units::Name;
use hyprnux_camera_stack_sensor::SensorDescription;

use crate::settings::{EXIT_NOT_TOML, EXIT_UNREADABLE, EXIT_USAGE};

/// The usage text.
pub const USAGE: &str = "usage: hyprnux-camera-stack-tool sensor-file SENSOR [--data-dir DIR] [--state-dir DIR]\n       hyprnux-camera-stack-tool sensor-file SENSOR --defaults FILE [--data-dir DIR]\n       hyprnux-camera-stack-tool sensor-file --config FILE --kelvin K";

/// The installed data folder, the daemon's default.
const DATA_DIR: &str = "/usr/share/hyprnux/camera";
/// The daemon's state folder under the person's state home.
const STATE_NAME: &str = "hyprnux-camera-stack";

/// What the command line asks for.
#[derive(Debug, PartialEq, Eq)]
pub struct Request {
    pub sensor: Name,
    pub data_dir: PathBuf,
    /// `None` when no state home is known (no `XDG_STATE_HOME`, no `HOME`).
    pub state_dir: Option<PathBuf>,
    /// `--defaults FILE`: print the sensor's defaults file from `FILE`
    /// instead of the starting `sensors/<sensor>.toml`.
    pub defaults: Option<PathBuf>,
}

/// What `--config FILE --kelvin K` asks for: the colour a
/// tester set by the mixes of `config.toml`, as the `ccm-<K>` line of a
/// `sensors/<sensor>.toml`. It names no sensor and reads no description.
#[derive(Debug, PartialEq, Eq)]
pub struct ConfigRequest {
    /// The tester's `config.toml`.
    pub config: PathBuf,
    /// The illuminant the matrix is for, in kelvin: the file does not carry
    /// it, the maintainer who has the tester's file gives it.
    pub kelvin: u32,
}

/// The command: parses, reads, prints the file to stdout (a mistake to
/// stderr) and gives the exit status.
pub fn main(args: impl Iterator<Item = String>) -> ExitCode {
    let args: Vec<String> = args.collect();
    if args.iter().any(|arg| arg == "--config") {
        return match parse_config(args.into_iter()) {
            Ok(request) => match config_file(&request) {
                Ok(text) => {
                    print!("{text}");
                    ExitCode::SUCCESS
                }
                Err((status, message)) => {
                    eprintln!("error: {message}");
                    ExitCode::from(status)
                }
            },
            Err(message) => {
                eprintln!("error: {message}\n{USAGE}");
                ExitCode::from(EXIT_USAGE)
            }
        };
    }
    let state = state_dir(std::env::var_os("XDG_STATE_HOME"), std::env::var_os("HOME"));
    match parse(args.into_iter(), state) {
        Ok(request) => match run_any(&request) {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err((status, message)) => {
                eprintln!("error: {message}");
                ExitCode::from(status)
            }
        },
        Err(message) => {
            eprintln!("error: {message}\n{USAGE}");
            ExitCode::from(EXIT_USAGE)
        }
    }
}

/// The daemon's state folder: `$XDG_STATE_HOME/hyprnux-camera-stack`, else
/// `$HOME/.local/state/hyprnux-camera-stack` (absolute paths only).
pub fn state_dir(xdg_state_home: Option<OsString>, home: Option<OsString>) -> Option<PathBuf> {
    let absolute = |dir: OsString| Some(PathBuf::from(dir)).filter(|p| p.is_absolute());
    xdg_state_home
        .and_then(absolute)
        .or_else(|| {
            home.and_then(absolute)
                .map(|home| home.join(".local/state"))
        })
        .map(|base| base.join(STATE_NAME))
}

/// Reads the command line; `state` is the state folder when no flag names
/// one.
pub fn parse(
    args: impl Iterator<Item = String>,
    state: Option<PathBuf>,
) -> Result<Request, String> {
    let mut args = args;
    let (mut sensor, mut data_dir, mut state_dir) = (None, None, state);
    let mut defaults = None;
    let mut state_named = false;
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--data-dir" => data_dir = Some(PathBuf::from(value("--data-dir")?)),
            "--state-dir" => {
                state_dir = Some(PathBuf::from(value("--state-dir")?));
                state_named = true;
            }
            "--defaults" => defaults = Some(PathBuf::from(value("--defaults")?)),
            other if other.starts_with('-') || sensor.is_some() => {
                return Err(format!("sensor-file takes no argument {other:?}"));
            }
            other => sensor = Some(Name::new(other).map_err(|e| e.to_string())?),
        }
    }
    if defaults.is_some() && state_named {
        return Err("--defaults takes no --state-dir: it reads no sensor description".into());
    }
    Ok(Request {
        sensor: sensor.ok_or("sensor-file needs a sensor name")?,
        data_dir: data_dir.unwrap_or_else(|| PathBuf::from(DATA_DIR)),
        state_dir,
        defaults,
    })
}

/// Reads the command line of `--config FILE --kelvin K`: both are needed,
/// each once, and nothing else is taken (no sensor name: the colour of a
/// `config.toml` is not a sensor's).
pub fn parse_config(args: impl Iterator<Item = String>) -> Result<ConfigRequest, String> {
    let mut args = args;
    let (mut config, mut kelvin) = (None, None);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--config" => {
                if config.replace(PathBuf::from(value("--config")?)).is_some() {
                    return Err("--config is given once".into());
                }
            }
            "--kelvin" => {
                let text = value("--kelvin")?;
                let k = text
                    .parse::<u32>()
                    .ok()
                    .filter(|k| (KELVIN_MIN..=KELVIN_MAX).contains(k))
                    .ok_or_else(|| {
                        format!(
                            "--kelvin {text:?}: a whole number from {KELVIN_MIN} to {KELVIN_MAX}"
                        )
                    })?;
                if kelvin.replace(k).is_some() {
                    return Err("--kelvin is given once: one file, one light".into());
                }
            }
            other => return Err(format!("sensor-file --config takes no argument {other:?}")),
        }
    }
    Ok(ConfigRequest {
        config: config.ok_or("sensor-file needs --config FILE")?,
        kelvin: kelvin.ok_or(
            "--config needs --kelvin K: the file does not say which light it was tuned under",
        )?,
    })
}

/// The colour of `request.config` as the lines of a `sensors/<sensor>.toml`:
/// `ccm-fallback-kelvin` and `ccm-<K>`, the matrix being what the daemon
/// builds when the sensor has no colour data: the six mixes of the file
/// over the generic matrix at the file's `matrix` strength, `mixes ×
/// (I + s (MG − I))`. The hue (applied after, on every frame), the two white
/// gains (not a matrix) and a named preset (its keys are not read here) are
/// comments, never lines. Each row is printed to four decimals and sums to 1
/// as printed, as the reader asks.
pub fn config_file(request: &ConfigRequest) -> Result<String, (u8, String)> {
    let file = request.config.as_path();
    if !file.is_file() {
        return Err((
            EXIT_UNREADABLE,
            format!("{}: not read (no such file)", file.display()),
        ));
    }
    let given = config::read_file(Source::User, file);
    if let Some(whole) = given.notes.iter().find(|note| note.is_whole_file()) {
        let status = if matches!(whole, Note::Syntax { .. }) {
            EXIT_NOT_TOML
        } else {
            EXIT_UNREADABLE
        };
        return Err((status, whole.to_string()));
    }
    let effective = config::merge(&[given]);
    let settings = &effective.settings;
    let strength = match effective.value(Key::Matrix) {
        Value::Matrix(matrix) => matrix.get(),
        _ => 0.0,
    };
    let base: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let identity = if i == j { 1.0 } else { 0.0 };
            if strength == 0.0 {
                identity
            } else {
                identity + strength * (GENERIC_MATRIX[i][j] - identity)
            }
        })
    });
    let mix = mix_matrix(
        settings.mix_rg.get(),
        settings.mix_rb.get(),
        settings.mix_gr.get(),
        settings.mix_gb.get(),
        settings.mix_br.get(),
        settings.mix_bg.get(),
    );
    let product = free_matrix(None, mix, &base);
    let numbers = printed_rows(&product);
    let kelvin = request.kelvin;
    let mut text = format!(
        "# Colour of {} for the light of {kelvin} K, as the lines of a\n\
         # sensors/<sensor>.toml: the six mixes of the file over the generic\n\
         # matrix at its `matrix` strength. mix-xy is the share of the colour y\n\
         # added to the output x; each row sums to 1.\n",
        one_line(&file.display().to_string())
    );
    let _ = writeln!(
        text,
        "# matrix = {strength}; mix-rg = {}, mix-rb = {}, mix-gr = {}, mix-gb = {}, mix-br = {}, mix-bg = {}.",
        settings.mix_rg.get(),
        settings.mix_rb.get(),
        settings.mix_gr.get(),
        settings.mix_gb.get(),
        settings.mix_br.get(),
        settings.mix_bg.get()
    );
    let _ = writeln!(text, "ccm-fallback-kelvin = {kelvin}");
    let _ = writeln!(text, "ccm-{kelvin} = [{}]", numbers.join(", "));
    let _ = writeln!(
        text,
        "# red-gain = {}, blue-gain = {}: white gains, not part of a matrix; the\n\
         # `locus-*` lines that would carry them are not written here.",
        settings.red_gain.get(),
        settings.blue_gain.get()
    );
    if settings.hue.get() != 0.0 {
        let _ = writeln!(
            text,
            "# hue = {}: turned after the matrix on every frame, not in the line above.",
            settings.hue.get()
        );
    }
    if let Value::Preset(Some(name)) = effective.value(Key::Preset) {
        let _ = writeln!(
            text,
            "# preset = \"{name}\": not applied here, its keys are not read; set the keys in the file itself."
        );
    }
    Ok(text)
}

/// The nine numbers of `m` as printed, four decimals, row by row. Each
/// diagonal is 1 minus the rest of its printed row, so a printed row sums to
/// 1 whatever the rounding did.
fn printed_rows(m: &[[f64; 3]; 3]) -> Vec<String> {
    let round = |v: f64| (v * 10_000.0).round() / 10_000.0;
    let mut out = Vec::with_capacity(9);
    for (i, row) in m.iter().enumerate() {
        let mut cells = [round(row[0]), round(row[1]), round(row[2])];
        let others: f64 = (0..3).filter(|&j| j != i).map(|j| cells[j]).sum();
        cells[i] = round(1.0 - others);
        out.extend(cells.iter().map(|v| format!("{v:.4}")));
    }
    out
}

/// What the request asks for: the sensor's defaults file when `--defaults`
/// names a file, else the starting `sensors/<sensor>.toml`.
pub fn run_any(request: &Request) -> Result<String, (u8, String)> {
    match &request.defaults {
        Some(file) => defaults_file(request, file),
        None => run(request),
    }
}

/// The text of `sensor-defaults/<sensor>.toml` for the keys of `file` that
/// differ from the common defaults: the built-in values under the package's
/// `config.toml` of the request's data folder. `file` is read as the sensor
/// level is, so the keys that level refuses are left out (named in a
/// comment, with the reason), as is every line the reader ignored. The
/// keys are written in the order of the shipped file, so the text reads
/// back, as a sensor level, to the same keys and values.
pub fn defaults_file(request: &Request, file: &Path) -> Result<String, (u8, String)> {
    if !file.is_file() {
        return Err((
            EXIT_UNREADABLE,
            format!("{}: not read (no such file)", file.display()),
        ));
    }
    let given = config::read_file(Source::Sensor, file);
    if let Some(whole) = given.notes.iter().find(|note| note.is_whole_file()) {
        let status = if matches!(whole, Note::Syntax { .. }) {
            EXIT_NOT_TOML
        } else {
            EXIT_UNREADABLE
        };
        return Err((status, whole.to_string()));
    }
    let common = config::merge(&[config::read_file(
        Source::Shipped,
        &request.data_dir.join(config::FILE_NAME),
    )]);
    let name = request.sensor.as_str();
    let mut text = format!(
        "# Defaults for the {name} camera: the lines of {} that differ from the\n\
         # common defaults. Install as sensor-defaults/{name}.toml in the\n\
         # package's data folder. Values tuned by hand are to be reviewed after\n\
         # a measurement.\n",
        one_line(&file.display().to_string())
    );
    let mut left_out = Vec::new();
    for note in given.notes.iter().filter(|note| note.is_warning()) {
        match note {
            Note::SensorLevel { key, why, .. } => {
                left_out.push(format!("{} ({})", key.name(), why.why()));
            }
            other => {
                let _ = writeln!(text, "# ignored: {}", one_line(&other.to_string()));
            }
        }
    }
    if !left_out.is_empty() {
        let _ = writeln!(
            text,
            "# Left out, a sensor's defaults cannot set them: {}.",
            left_out.join(", ")
        );
    }
    let mut lines = 0;
    for key in Key::ALL {
        if let Some(value) = given.get(key).filter(|value| *value != common.value(key)) {
            let _ = writeln!(text, "{} = {value}", key.name());
            lines += 1;
        }
    }
    if lines == 0 {
        text.push_str("# No line differs from the common defaults.\n");
    }
    Ok(text)
}

/// `text` on one line: a comment must not run onto the next line.
fn one_line(text: &str) -> String {
    text.replace(['\n', '\r'], " ")
}

/// The starting file, or the exit status and why there is none.
pub fn run(request: &Request) -> Result<String, (u8, String)> {
    let name = request.sensor.as_str();
    let sensors = request.data_dir.join("sensors");
    let shipped = sensors.join(format!("{name}.yaml"));
    let probed = request
        .state_dir
        .as_ref()
        .map(|state| state.join("probed").join(format!("{name}.yaml")));
    let (path, from_driver) = if shipped.is_file() {
        (shipped, false)
    } else if let Some(probed) = probed.clone().filter(|p| p.is_file()) {
        (probed, true)
    } else {
        let probed = probed.map_or_else(
            || "no state folder is known".to_owned(),
            |p| p.display().to_string(),
        );
        return Err((
            EXIT_UNREADABLE,
            format!(
                "no sensor file names {name}: not {} nor {probed}. The daemon writes \
                 the second when it first describes the sensor from its driver: \
                 open the camera once in any application, then run this again.",
                sensors.join(format!("{name}.yaml")).display()
            ),
        ));
    };
    let bytes = read(&path)?;
    let sensor =
        SensorDescription::from_yaml(&path, &bytes).map_err(|e| (EXIT_NOT_TOML, e.to_string()))?;
    let shown = path.display().to_string();
    let origin = if from_driver {
        Origin::Driver
    } else {
        Origin::File(&shown)
    };
    let toml = sensors.join(format!("{name}.toml"));
    let toml = toml.is_file().then(|| toml.display().to_string());
    Ok(starting_file(&sensor, origin, toml.as_deref()))
}

fn read(path: &Path) -> Result<Vec<u8>, (u8, String)> {
    std::fs::read(path).map_err(|e| (EXIT_UNREADABLE, format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use hyprnux_camera_stack_sensor::description::BusCode;
    use hyprnux_camera_stack_sensor::probe::{describe, DriverFacts, DriverMode, Range};
    use hyprnux_camera_stack_sensor::tuning::{self, Levels};

    use super::*;

    /// The package's data folder.
    const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");

    fn fresh(name: &str) -> PathBuf {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("{name}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(dir.join("probed")).unwrap();
        dir
    }

    fn args(text: &str) -> impl Iterator<Item = String> + '_ {
        text.split_whitespace().map(str::to_owned)
    }

    #[test]
    fn the_command_line_names_one_sensor() {
        let state = Some(PathBuf::from("/s"));
        let request = parse(args("ov08x40 --data-dir data"), state.clone()).unwrap();
        assert_eq!(request.sensor.as_str(), "ov08x40");
        assert_eq!(request.data_dir, PathBuf::from("data"));
        assert_eq!(request.state_dir, state);
        let request = parse(args("xx2000 --state-dir /t"), None).unwrap();
        assert_eq!(request.data_dir, PathBuf::from(DATA_DIR));
        assert_eq!(request.state_dir, Some(PathBuf::from("/t")));
        for bad in [
            "",
            "../x",
            "ov08x40 ov2740",
            "--json ov08x40",
            "x --data-dir",
        ] {
            assert!(parse(args(bad), None).is_err(), "{bad:?}");
        }
        assert_eq!(
            state_dir(None, Some("/home/t".into())),
            Some(PathBuf::from("/home/t/.local/state/hyprnux-camera-stack"))
        );
        assert_eq!(
            state_dir(Some("/x".into()), Some("/home/t".into())),
            Some(PathBuf::from("/x/hyprnux-camera-stack"))
        );
        assert_eq!(state_dir(Some("rel".into()), None), None);
    }

    #[test]
    fn a_shipped_sensor_starts_from_its_file() {
        let request = parse(args(&format!("ov08x40 --data-dir {DATA}")), None).unwrap();
        let text = run(&request).unwrap();
        assert!(text.contains("[file "), "{text}");
        assert!(text.contains("ov08x40.toml gives it"), "{text}");
        assert!(text.contains("black-level = "));
    }

    #[test]
    fn a_probed_sensor_starts_from_its_driver_s_description_and_none_is_66() {
        let state = fresh("sensor-file-state");
        let range = |min, max, default| Range {
            min,
            max,
            step: 1,
            default,
        };
        let probed = describe(&DriverFacts {
            name: "xx2000".into(),
            modes: vec![DriverMode {
                code: BusCode::Sbggr10,
                width: 2000,
                height: 1500,
                active: Some((8, 8, 1984, 1484)),
                pixel_rate: Some(160_000_000),
                hblank: Some(range(200, 200, 200)),
                vblank: Some(range(60, 31_267, 100)),
                exposure: Some(range(4, 1592, 1000)),
            }],
            analogue: Some(range(16, 248, 16)),
            digital: Some(range(256, 4095, 1024)),
            flipped: false,
        })
        .unwrap();
        let state_arg = format!("--state-dir {}", state.display());
        let request = parse(args(&format!("xx2000 --data-dir {DATA} {state_arg}")), None).unwrap();
        let missing = run(&request).unwrap_err();
        assert_eq!(missing.0, EXIT_UNREADABLE, "{}", missing.1);
        std::fs::write(state.join("probed/xx2000.yaml"), &probed.text).unwrap();
        let text = run(&request).unwrap();
        assert!(text.contains("# [assumption] two frames."), "{text}");
        assert!(text.contains("neutral colour"), "{text}");
        assert!(!text.contains("[file "), "{text}");
        // A file that is not a sensor file.
        std::fs::write(state.join("probed/xx2000.yaml"), "schema: no\n").unwrap();
        assert_eq!(run(&request).unwrap_err().0, EXIT_NOT_TOML);
    }

    /// A tuned file with keys that differ from the common defaults, one
    /// that does not, the keys a sensor level refuses and a typo.
    const TUNED: &str = "# my tuning\nbrightness = 0.65\ngamma = 2.7\ncontrast = 1\n\
                         exposure = \"manual\"\nexposure-us = 5000\npreset = \"natural\"\n\
                         min-size = \"off\"\ntemperature = -0.2\ntypo-key = 1\n";

    /// The keys a layer sets, with their values, in the order of the keys.
    fn keys_of(layer: &config::Layer) -> Vec<(&'static str, String)> {
        Key::ALL
            .into_iter()
            .filter_map(|key| Some((key.name(), layer.get(key)?.to_string())))
            .collect()
    }

    fn tuned_in(name: &str, text: &str) -> (PathBuf, PathBuf) {
        let dir = fresh(name);
        let file = dir.join("tuned.toml");
        std::fs::write(&file, text).unwrap();
        (dir, file)
    }

    #[test]
    fn the_command_line_takes_defaults_with_a_file_and_no_state_folder() {
        let request = parse(args("ov02e10 --defaults /t.toml --data-dir /d"), None).unwrap();
        assert_eq!(request.defaults, Some(PathBuf::from("/t.toml")));
        assert_eq!(request.sensor.as_str(), "ov02e10");
        assert_eq!(request.data_dir, PathBuf::from("/d"));
        assert_eq!(parse(args("ov02e10"), None).unwrap().defaults, None);
        for bad in [
            "ov02e10 --defaults",
            "--defaults /t.toml",
            "ov02e10 --defaults /t.toml --state-dir /s",
            "../x --defaults /t.toml",
        ] {
            assert!(parse(args(bad), None).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn defaults_print_the_keys_that_differ_and_name_the_ones_left_out() {
        let (_dir, file) = tuned_in("sensor-file-defaults", TUNED);
        let request = parse(
            args(&format!(
                "ov02e10 --defaults {} --data-dir {DATA}",
                file.display()
            )),
            None,
        )
        .unwrap();
        let text = run_any(&request).unwrap();
        // Differing keys only, in the shipped file's order.
        let lines: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(
            lines,
            ["brightness = 0.65", "gamma = 2.7", "temperature = -0.2"]
        );
        // The comment names the target, and each key left out with why.
        assert!(
            text.starts_with("# Defaults for the ov02e10 camera"),
            "{text}"
        );
        assert!(text.contains("sensor-defaults/ov02e10.toml"), "{text}");
        for left_out in [
            "exposure (a manual pose is not a default)",
            "exposure-us (a manual pose is not a default)",
            "preset (only \"none\" is read here)",
            "min-size (only the relay reads it)",
        ] {
            assert!(text.contains(left_out), "{left_out}: {text}");
        }
        assert!(text.contains("# ignored: "), "{text}");
        assert!(text.contains("typo-key"), "{text}");
        // `contrast = 1` equals the common default: not printed.
        assert!(!text.contains("contrast"), "{text}");
        // Printed, not written: nothing else was touched.
        assert!(text.ends_with('\n'));
    }

    #[test]
    fn the_defaults_printed_read_back_as_the_sensor_level_to_the_same_camera() {
        let (_dir, file) = tuned_in("sensor-file-roundtrip", TUNED);
        let request = Request {
            sensor: Name::new("ov02e10").unwrap(),
            data_dir: PathBuf::from(DATA),
            state_dir: None,
            defaults: Some(file.clone()),
        };
        let text = run_any(&request).unwrap();
        let back = config::read_layer(
            Source::Sensor,
            Path::new("sensor-defaults/ov02e10.toml"),
            text.as_bytes(),
        );
        // No note: nothing in the text is a line the sensor level refuses.
        assert_eq!(back.notes, Vec::new(), "{text}");
        assert_eq!(
            keys_of(&back),
            [
                ("brightness", "0.65".to_owned()),
                ("gamma", "2.7".to_owned()),
                ("temperature", "-0.2".to_owned())
            ]
        );
        // The camera the printed file makes is the one the tuned file made,
        // for every key the sensor level takes.
        let shipped = config::read_file(Source::Shipped, &Path::new(DATA).join(config::FILE_NAME));
        let given = config::read_file(Source::Sensor, &file);
        let want = config::merge(&[shipped.clone(), given]);
        let got = config::merge(&[shipped, back]);
        assert_eq!(got.settings, want.settings);
        // Printing the printed text again gives it back.
        let (_dir, again) = tuned_in("sensor-file-again", &text);
        let second = Request {
            defaults: Some(again),
            ..request
        };
        let lines = |text: &str| -> Vec<String> {
            text.lines()
                .filter(|l| !l.starts_with('#'))
                .map(str::to_owned)
                .collect()
        };
        assert_eq!(lines(&run_any(&second).unwrap()), lines(&text));
    }

    #[test]
    fn the_shipped_ov02e10_file_reads_back_from_its_own_print() {
        let shipped = Path::new(DATA).join("sensor-defaults/ov02e10.toml");
        let request = Request {
            sensor: Name::new("ov02e10").unwrap(),
            data_dir: PathBuf::from(DATA),
            state_dir: None,
            defaults: Some(shipped.clone()),
        };
        let text = run_any(&request).unwrap();
        // The six keys of the file that equal the common defaults are not
        // printed; the eight that differ are.
        let printed: Vec<&str> = text
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| l.split(" = ").next().unwrap())
            .collect();
        assert_eq!(
            printed,
            [
                "temporal-strength",
                "brightness",
                "contrast",
                "gamma",
                "saturation",
                "vibrance",
                "temperature",
                "tint"
            ]
        );
        let back = config::read_layer(Source::Sensor, Path::new("x.toml"), text.as_bytes());
        assert_eq!(back.notes, Vec::new(), "{text}");
        let common = config::read_file(Source::Shipped, &Path::new(DATA).join(config::FILE_NAME));
        let own = config::read_file(Source::Sensor, &shipped);
        assert_eq!(
            config::merge(&[common.clone(), back]).settings,
            config::merge(&[common, own]).settings
        );
    }

    #[test]
    fn defaults_with_a_file_that_is_missing_or_not_toml_or_holds_nothing_new() {
        let missing = Request {
            sensor: Name::new("ov02e10").unwrap(),
            data_dir: PathBuf::from(DATA),
            state_dir: None,
            defaults: Some(PathBuf::from("/no/such/tuned.toml")),
        };
        assert_eq!(run_any(&missing).unwrap_err().0, EXIT_UNREADABLE);
        let with = |name: &str, text: &str| {
            let (dir, file) = tuned_in(name, text);
            (
                dir,
                Request {
                    defaults: Some(file),
                    ..Request {
                        sensor: Name::new("ov02e10").unwrap(),
                        data_dir: PathBuf::from(DATA),
                        state_dir: None,
                        defaults: None,
                    }
                },
            )
        };
        let (_dir, broken) = with("sensor-file-broken", "gamma = [\n");
        assert_eq!(run_any(&broken).unwrap_err().0, EXIT_NOT_TOML);
        // A file whose lines all equal the common defaults, or that holds
        // only comments: no key, and the text says so.
        for text in ["contrast = 1\ngamma = 2.2\n", "# nothing\n"] {
            let (_dir, same) = with("sensor-file-same", text);
            let printed = run_any(&same).unwrap();
            assert!(printed.lines().all(|l| l.starts_with('#')), "{printed}");
            assert!(printed.contains("No line differs"), "{printed}");
        }
    }

    /// The colour a tester set: the full generic matrix, two mixes, both
    /// white gains, a hue and a named preset.
    const COLOURED: &str = "matrix = 1\nmix-rg = 0.2\nmix-bg = -0.1\nred-gain = 1.25\n\
                            blue-gain = 0.8\nhue = 10\npreset = \"natural\"\n";

    #[test]
    fn config_needs_a_kelvin_takes_no_sensor_and_names_a_mistake() {
        let request = parse_config(args("--config /c.toml --kelvin 4000")).unwrap();
        assert_eq!(
            request,
            ConfigRequest {
                config: PathBuf::from("/c.toml"),
                kelvin: 4000
            }
        );
        // The order of the flags does not matter.
        assert_eq!(
            parse_config(args("--kelvin 4000 --config /c.toml")).unwrap(),
            request
        );
        for bad in [
            "--config /c.toml",
            "--kelvin 4000",
            "--config",
            "--config /c.toml --kelvin",
            "--config /c.toml --kelvin abc",
            "--config /c.toml --kelvin 100",
            "--config /c.toml --kelvin 99999",
            "--config /c.toml --kelvin 4000 --kelvin 5000",
            "--config /a.toml --config /b.toml --kelvin 4000",
            "ov02e10 --config /c.toml --kelvin 4000",
            "--config /c.toml --kelvin 4000 --defaults /d.toml",
        ] {
            assert!(parse_config(args(bad)).is_err(), "{bad:?}");
        }
        let no_kelvin = parse_config(args("--config /c.toml")).unwrap_err();
        assert!(no_kelvin.contains("--kelvin"), "{no_kelvin}");
        // `--kelvin` alone is no sensor-file request of the other forms.
        assert!(parse(args("ov02e10 --kelvin 4000"), None).is_err());
        assert!(USAGE.contains("sensor-file --config FILE --kelvin K"));
    }

    #[test]
    fn config_prints_the_mixes_over_the_generic_matrix_and_reads_back_as_colour_data() {
        let (_dir, file) = tuned_in("sensor-file-config", COLOURED);
        let request = ConfigRequest {
            config: file,
            kelvin: 4000,
        };
        let text = config_file(&request).unwrap();
        assert!(text.contains("\nccm-fallback-kelvin = 4000\n"), "{text}");
        assert_eq!(
            text.lines()
                .filter(|l| l.starts_with("ccm-4000 = ["))
                .count(),
            1,
            "{text}"
        );
        // The gains, the hue and the preset are comments, never lines.
        let lines: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(lines.len(), 2, "{text}");
        assert!(
            text.contains("# red-gain = 1.25, blue-gain = 0.8"),
            "{text}"
        );
        assert!(text.contains("# hue = 10"), "{text}");
        assert!(
            text.contains("# preset = \"natural\": not applied"),
            "{text}"
        );
        // Read back by the calibration reader, no note, one matrix at 4000 K.
        let layer = tuning::read_layer(Path::new("sensors/x.toml"), text.as_bytes());
        assert!(layer.notes.is_empty(), "{:?}", layer.notes);
        let levels = Levels {
            general: Some(&layer),
            ..Levels::default()
        };
        let (colour, refused) = levels.colour(&Name::new("ov02e10").unwrap());
        assert!(refused.is_empty(), "{refused:?}");
        assert_eq!(colour.fallback_kelvin(), 4000);
        assert_eq!(colour.ccm().len(), 1);
        assert!((colour.ccm()[0].mired.get() - 1e6 / 4000.0).abs() < 1e-6);
        // The matrix is the mixes times the generic matrix, multiplied out
        // here by hand: row r = 0.8 MG_r + 0.2 MG_g, row g = MG_g, row b =
        // -0.1 MG_g + 1.1 MG_b.
        let g = GENERIC_MATRIX;
        let want: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| match i {
                0 => 0.8 * g[0][j] + 0.2 * g[1][j],
                1 => g[1][j],
                _ => -0.1 * g[1][j] + 1.1 * g[2][j],
            })
        });
        let got = colour.ccm()[0].m.rows();
        for (i, (got_row, want_row)) in got.iter().zip(&want).enumerate() {
            for (j, (a, b)) in got_row.iter().zip(want_row).enumerate() {
                assert!((a - b).abs() < 3e-4, "[{i}][{j}] {a} vs {b}: {text}");
            }
            // A grey stays grey, as printed.
            assert!((got_row.iter().sum::<f64>() - 1.0).abs() < 1e-9, "row {i}");
        }
    }

    #[test]
    fn config_with_the_strength_at_zero_and_no_mix_prints_the_identity() {
        let (_dir, file) = tuned_in("sensor-file-config-neutral", "red-gain = 1.1\n");
        let text = config_file(&ConfigRequest {
            config: file,
            kelvin: 6500,
        })
        .unwrap();
        assert!(
            text.contains("ccm-6500 = [1.0000, 0.0000, 0.0000, 0.0000, 1.0000, 0.0000, 0.0000, 0.0000, 1.0000]"),
            "{text}"
        );
        assert!(!text.contains("preset"), "{text}");
        assert!(!text.contains("# hue"), "{text}");
        // The strength alone, no mix: the generic matrix at that strength.
        let (_dir, half) = tuned_in("sensor-file-config-half", "matrix = 0.5\n");
        let text = config_file(&ConfigRequest {
            config: half,
            kelvin: 6500,
        })
        .unwrap();
        let layer = tuning::read_layer(Path::new("x.toml"), text.as_bytes());
        assert!(layer.notes.is_empty(), "{:?}", layer.notes);
        let levels = Levels {
            general: Some(&layer),
            ..Levels::default()
        };
        let (colour, _) = levels.colour(&Name::new("ov02e10").unwrap());
        let got = colour.ccm()[0].m.rows();
        for (i, row) in got.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                let identity = if i == j { 1.0 } else { 0.0 };
                let want = identity + 0.5 * (GENERIC_MATRIX[i][j] - identity);
                assert!((value - want).abs() < 3e-4, "[{i}][{j}]: {text}");
            }
        }
    }

    #[test]
    fn config_with_a_file_that_is_missing_or_not_toml_has_its_status() {
        let missing = ConfigRequest {
            config: PathBuf::from("/no/such/config.toml"),
            kelvin: 4000,
        };
        assert_eq!(config_file(&missing).unwrap_err().0, EXIT_UNREADABLE);
        let (_dir, broken) = tuned_in("sensor-file-config-broken", "mix-rg = [\n");
        let request = ConfigRequest {
            config: broken,
            kelvin: 4000,
        };
        assert_eq!(config_file(&request).unwrap_err().0, EXIT_NOT_TOML);
    }
}
