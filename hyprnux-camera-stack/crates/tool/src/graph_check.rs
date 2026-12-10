//! `graph-check`: what the stack makes of a recorded camera graph, in one
//! line, with no camera and no device.
//!
//! ```text
//! hyprnux-camera-stack-tool graph-check FILE [--data-dir DIR]
//! ```
//!
//! `FILE` is what `media-ctl -p` printed for each `/dev/media*` of a
//! computer, put end to end. The command runs the daemon's graph walk and
//! start on the fake kernel (the capture crate's `fake::replay`) and prints
//! `served <sensor> <size> <entities>` (with what it had to assume, for a
//! sensor no file names) or `refused: <sentence>`, the sentence the daemon
//! journals. The kernel is the fake: the line says what the stack makes of
//! the graph, not that the hardware streams.
//!
//! The sensor, bridge and platform files are the compiled-in copies, each
//! replaced by the file of the same name in the data folder (`--data-dir`,
//! else the installed `/usr/share/hyprnux/camera` when it exists), plus the
//! folder's other `sensors/*.yaml` and `bridges/*.yaml`, as the daemon reads
//! them. Exit status: 0 served, 1 refused, 2 a command-line mistake, 65 a
//! description file that does not load, 66 a file that cannot be read.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use hyprnux_camera_stack_capture::fake::{check_recording, Verdict};
use hyprnux_camera_stack_sensor::Catalog;

use crate::settings::{EXIT_NOT_TOML, EXIT_UNREADABLE, EXIT_USAGE};

/// The usage text.
pub const USAGE: &str = "usage: hyprnux-camera-stack-tool graph-check FILE [--data-dir DIR]";

/// The installed data folder, the daemon's default.
const DATA_DIR: &str = "/usr/share/hyprnux/camera";

/// The shipped description files, compiled in as the daemon has them.
const SHIPPED: [(&str, &str); 8] = [
    (
        "sensors/ov08x40.yaml",
        include_str!("../../../data/sensors/ov08x40.yaml"),
    ),
    (
        "sensors/ov02e10.yaml",
        include_str!("../../../data/sensors/ov02e10.yaml"),
    ),
    (
        "sensors/ov02c10.yaml",
        include_str!("../../../data/sensors/ov02c10.yaml"),
    ),
    (
        "sensors/ov01a10.yaml",
        include_str!("../../../data/sensors/ov01a10.yaml"),
    ),
    (
        "sensors/ov2740.yaml",
        include_str!("../../../data/sensors/ov2740.yaml"),
    ),
    (
        "sensors/hi556.yaml",
        include_str!("../../../data/sensors/hi556.yaml"),
    ),
    (
        "bridges/intel-cvs.yaml",
        include_str!("../../../data/bridges/intel-cvs.yaml"),
    ),
    (
        "platforms/ipu6.yaml",
        include_str!("../../../data/platforms/ipu6.yaml"),
    ),
];

/// What the command line asks for.
#[derive(Debug, PartialEq, Eq)]
pub struct Request {
    pub file: PathBuf,
    pub data_dir: PathBuf,
}

/// The command: parses, reads, prints the verdict to stdout (a mistake to
/// stderr) and gives the exit status.
pub fn main(args: impl Iterator<Item = String>) -> ExitCode {
    let request = match parse(args) {
        Ok(request) => request,
        Err(message) => {
            eprintln!("error: {message}\n{USAGE}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    match run(&request) {
        Ok(verdict) => {
            println!("{verdict}");
            if verdict.is_served() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err((status, message)) => {
            eprintln!("error: {message}");
            ExitCode::from(status)
        }
    }
}

/// `FILE [--data-dir DIR]`.
pub fn parse(args: impl Iterator<Item = String>) -> Result<Request, String> {
    let mut file = None;
    let mut data_dir = None;
    let mut args = args;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--data-dir" => {
                let value = args.next().ok_or("--data-dir needs a folder")?;
                if data_dir.replace(PathBuf::from(value)).is_some() {
                    return Err("--data-dir is given twice".to_owned());
                }
            }
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            _ => {
                if file.replace(PathBuf::from(&arg)).is_some() {
                    return Err("one recorded graph at a time".to_owned());
                }
            }
        }
    }
    Ok(Request {
        file: file.ok_or("the recorded graph FILE is missing")?,
        data_dir: data_dir.unwrap_or_else(|| PathBuf::from(DATA_DIR)),
    })
}

/// Reads the recording and judges it; the error is the exit status and the
/// message.
pub fn run(request: &Request) -> Result<Verdict, (u8, String)> {
    let bytes = std::fs::read(&request.file)
        .map_err(|e| (EXIT_UNREADABLE, format!("{}: {e}", request.file.display())))?;
    let text = String::from_utf8(bytes).map_err(|_| {
        (
            EXIT_UNREADABLE,
            format!("{}: not a text file", request.file.display()),
        )
    })?;
    let catalog = catalog(&request.data_dir)?;
    Ok(check_recording(&text, &catalog))
}

/// The catalog: each shipped file, the data folder's copy of it when there
/// is one, then the folder's other sensor and bridge files.
fn catalog(dir: &Path) -> Result<Catalog, (u8, String)> {
    let mut catalog = Catalog::new();
    let bad = |path: &Path, why: String| (EXIT_NOT_TOML, format!("{}: {why}", path.display()));
    for (name, shipped) in SHIPPED {
        let on_disk = dir.join(name);
        let (path, bytes) = if on_disk.is_file() {
            let bytes = std::fs::read(&on_disk)
                .map_err(|e| (EXIT_UNREADABLE, format!("{}: {e}", on_disk.display())))?;
            (on_disk, bytes)
        } else {
            (
                PathBuf::from(format!("(built in) {name}")),
                shipped.as_bytes().to_vec(),
            )
        };
        let loaded = if name.starts_with("sensors/") {
            catalog.load_sensor(&path, &bytes).map(|_| ())
        } else if name.starts_with("bridges/") {
            catalog.load_bridge(&path, &bytes).map(|_| ())
        } else {
            catalog.load_platform(&path, &bytes).map(|_| ())
        };
        loaded.map_err(|e| bad(&path, e.to_string()))?;
    }
    for kind in ["sensors", "bridges"] {
        let Ok(entries) = std::fs::read_dir(dir.join(kind)) else {
            continue;
        };
        let mut paths: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|e| e == "yaml") && path.is_file())
            .filter(|path| {
                let file = path
                    .file_name()
                    .map_or(String::new(), |n| n.to_string_lossy().into());
                SHIPPED
                    .iter()
                    .all(|(shipped, _)| *shipped != format!("{kind}/{file}"))
            })
            .collect();
        paths.sort();
        for path in paths {
            // As the daemon: a file that does not load is skipped.
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let _ = if kind == "sensors" {
                catalog.load_sensor(&path, &bytes).map(|_| ())
            } else {
                catalog.load_bridge(&path, &bytes).map(|_| ())
            };
        }
    }
    Ok(catalog)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> impl Iterator<Item = String> {
        list.iter()
            .map(|s| (*s).to_owned())
            .collect::<Vec<_>>()
            .into_iter()
    }

    #[test]
    fn the_file_and_the_data_folder_are_parsed() {
        let request = parse(args(&["graph.txt"])).unwrap();
        assert_eq!(request.file, PathBuf::from("graph.txt"));
        assert_eq!(request.data_dir, PathBuf::from(DATA_DIR));
        let request = parse(args(&["--data-dir", "/d", "graph.txt"])).unwrap();
        assert_eq!(request.data_dir, PathBuf::from("/d"));
    }

    #[test]
    fn a_mistake_on_the_command_line_is_named() {
        assert!(parse(args(&[])).is_err());
        assert!(parse(args(&["a", "b"])).is_err());
        assert!(parse(args(&["a", "--bogus"])).is_err());
        assert!(parse(args(&["a", "--data-dir"])).is_err());
    }
}
