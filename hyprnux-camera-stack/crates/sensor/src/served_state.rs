//! What the daemon says it serves, and why: the text of the
//! `served` file in the daemon's runtime folder.
//!
//! The text is `key=value` lines, one key a line:
//!
//! ```text
//! serves=yes
//! reason=ok
//! sensor=ov02e10
//! colour=file
//! quad=no
//! defaults=common
//! digital=yes
//! clamp=no
//! pid=1234
//! ```
//!
//! - `serves`: `yes` when the daemon lists a camera, `no` when it lists
//!   none;
//! - `reason`: how the last read of the media graph ended, `ok`,
//!   `no-camera` (no colour sensor in the graph), `unread` (the graph or the
//!   files that walk it could not be read), `link-off` (the sensor's data
//!   link is off), `unknown-part` (a part of the graph the stack has no file
//!   for), `busy` (another process holds the graph) or `stock-driver` (the
//!   sensor sits behind a bridge whose drivers must be the DKMS build and
//!   the modules loaded are the kernel's own: nothing is served, since the
//!   camera light would not turn on). `serves` and `reason` are independent:
//!   a camera can be listed while the graph is unread;
//! - `sensor`: the sensor read in the graph. Absent when nothing is served,
//!   and for a camera listed without the graph having been read;
//! - `colour`: `file` when a calibration file exists for the camera listed,
//!   `free` when none does. Absent when nothing is served;
//! - `quad`: `yes` when the sensor served has a pattern
//!   correction field (a capability of the sensor, known at the graph survey,
//!   with no stream open), `no` when it has none. Absent when nothing is
//!   served. `yes` does not promise that the pattern is corrected on the
//!   stream that runs: the light path, the sense front and a sensor file of
//!   the user can leave the field unused. A value this version does not know
//!   reads as unknown;
//! - `defaults`: `sensor` when a defaults file is in force for the sensor
//!   served (`sensor-defaults/<sensor>.toml`), `common`
//!   otherwise. A value this version does not know reads as `common`;
//! - `digital`: `yes` when the sensor has a digital gain the
//!   stack can drive (the four levels of `digital-gain` mean something), `no`
//!   when it has none. Absent when unknown (nothing served, no query made
//!   yet). A value this version does not know reads as unknown;
//! - `clamp`: `yes` when the manual `gain` asked for exceeds
//!   what the sensor can do (the settling then gives the exposure of the
//!   level below), `no` when it fits. Known only while a stream runs,
//!   refreshed when the stream starts (its settings are read) and each time
//!   they are read again; absent without a running stream. A value this
//!   version does not know reads as unknown;
//! - `pid`: the daemon's process id.
//!
//! An older file (without `quad`, `digital` and `clamp`) still reads: each is
//! unknown. The file stays well under [`MAX_BYTES`].
//!
//! The rendering and the parsing are pure: they open no file. The daemon
//! writes the file ([`ServedState::render`]). Every other reader goes
//! through [`read_file`], which opens the file with a bound, parses it, and
//! believes it only while its `pid` is alive: a daemon that ended without
//! removing the file (a stop by signal, a crash) leaves a text that would
//! now say something false. [`default_path`] is where the daemon keeps it.

use std::ffi::OsString;
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::units::Name;

/// The most bytes [`ServedState::parse`] reads.
pub const MAX_BYTES: usize = 1024;

/// The file's name, in the daemon's runtime folder next to its socket.
pub const FILE_NAME: &str = "served";

/// The daemon's runtime folder under `$XDG_RUNTIME_DIR` (the unit's
/// `RuntimeDirectory`, which holds `stack.sock` and `served`).
pub const RUNTIME_SUBDIR: &str = "hyprnux-camera-stack";

/// The root of the process tree a reader checks a `pid` in.
pub const PROC_ROOT: &str = "/proc";

/// Which defaults the settings of the camera served start from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Defaults {
    /// The shipped `config.toml` alone.
    Common,
    /// The shipped file, then the sensor's own defaults file.
    Sensor,
}

impl Defaults {
    /// The word the file spells it with.
    pub fn word(self) -> &'static str {
        match self {
            Defaults::Common => "common",
            Defaults::Sensor => "sensor",
        }
    }

    /// The defaults a word spells, if it spells one.
    pub fn from_word(word: &str) -> Option<Defaults> {
        [Defaults::Common, Defaults::Sensor]
            .into_iter()
            .find(|defaults| defaults.word() == word)
    }
}

/// How the last read of the media graph ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// A colour sensor was read and can be served.
    Ok,
    /// The graph holds no colour sensor.
    NoCamera,
    /// The graph, or the files that walk it, could not be read.
    Unread,
    /// The sensor's data link is off.
    LinkOff,
    /// A part of the graph the stack has no file for.
    UnknownPart,
    /// Another process holds the graph's lock.
    Busy,
    /// The sensor sits behind a bridge whose drivers must be the DKMS
    /// build, and the modules loaded are the kernel's own (or cannot be
    /// told): the camera light would stay off, so nothing is served.
    StockDriver,
}

impl Reason {
    /// Every reason.
    pub const ALL: [Reason; 7] = [
        Reason::Ok,
        Reason::NoCamera,
        Reason::Unread,
        Reason::LinkOff,
        Reason::UnknownPart,
        Reason::Busy,
        Reason::StockDriver,
    ];

    /// The word the file spells it with.
    pub fn word(self) -> &'static str {
        match self {
            Reason::Ok => "ok",
            Reason::NoCamera => "no-camera",
            Reason::Unread => "unread",
            Reason::LinkOff => "link-off",
            Reason::UnknownPart => "unknown-part",
            Reason::Busy => "busy",
            Reason::StockDriver => "stock-driver",
        }
    }

    /// The reason a word spells, if it spells one.
    pub fn from_word(word: &str) -> Option<Reason> {
        Reason::ALL.into_iter().find(|reason| reason.word() == word)
    }
}

/// Where the camera's colour comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colour {
    /// A calibration file exists for the sensor.
    File,
    /// None does.
    Free,
}

impl Colour {
    /// The word the file spells it with.
    pub fn word(self) -> &'static str {
        match self {
            Colour::File => "file",
            Colour::Free => "free",
        }
    }

    /// The colour a word spells, if it spells one.
    pub fn from_word(word: &str) -> Option<Colour> {
        [Colour::File, Colour::Free]
            .into_iter()
            .find(|colour| colour.word() == word)
    }
}

/// What the `served` file says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServedState {
    /// A camera is listed.
    pub serves: bool,
    /// How the last read of the graph ended.
    pub reason: Reason,
    /// The sensor read in the graph (`None`: nothing served, or a camera
    /// listed without a read).
    pub sensor: Option<Name>,
    /// Where the colour comes from (`None`: nothing served).
    pub colour: Option<Colour>,
    /// The sensor served has a pattern correction field (`None`: nothing
    /// served). A capacity of the sensor, not a promise that the pattern is
    /// corrected on the stream that runs (the light path, the sense front and
    /// a sensor file of the user can leave the field unused).
    pub quad: Option<bool>,
    /// Which defaults the camera served starts from.
    pub defaults: Defaults,
    /// The sensor has a digital gain the stack can drive (`None`: unknown).
    pub digital: Option<bool>,
    /// The manual gain asked for exceeds the sensor's bound (`None`:
    /// unknown, which is every time no stream is open).
    pub clamp: Option<bool>,
    /// The daemon's process id.
    pub pid: u32,
}

/// Why a text is not a [`ServedState`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StateError {
    #[error("over 1 KiB")]
    TooBig,
    #[error("not UTF-8 text")]
    NotText,
    #[error("line {0}: key=value expected")]
    Line(usize),
    #[error("line {line}: {key} has no valid value")]
    Value { line: usize, key: &'static str },
    #[error("line {line}: {key} twice")]
    Twice { line: usize, key: &'static str },
    #[error("{0} is missing")]
    Missing(&'static str),
}

impl ServedState {
    /// The text of the file: one line a key, in the order of the module's
    /// header, the optional keys left out when they are `None`.
    pub fn render(&self) -> String {
        let mut text = String::new();
        text.push_str(if self.serves {
            "serves=yes\n"
        } else {
            "serves=no\n"
        });
        text.push_str(&format!("reason={}\n", self.reason.word()));
        if let Some(sensor) = &self.sensor {
            text.push_str(&format!("sensor={sensor}\n"));
        }
        if let Some(colour) = self.colour {
            text.push_str(&format!("colour={}\n", colour.word()));
        }
        if let Some(quad) = self.quad {
            text.push_str(if quad { "quad=yes\n" } else { "quad=no\n" });
        }
        text.push_str(&format!("defaults={}\n", self.defaults.word()));
        if let Some(digital) = self.digital {
            text.push_str(if digital {
                "digital=yes\n"
            } else {
                "digital=no\n"
            });
        }
        if let Some(clamp) = self.clamp {
            text.push_str(if clamp { "clamp=yes\n" } else { "clamp=no\n" });
        }
        text.push_str(&format!("pid={}\n", self.pid));
        text
    }

    /// Whether the daemon that wrote the file is still there: the folder of
    /// its `pid` exists under `proc_root` (which is [`PROC_ROOT`], or a
    /// folder standing for it in a test).
    pub fn pid_alive(&self, proc_root: &Path) -> bool {
        proc_root.join(self.pid.to_string()).exists()
    }

    /// Reads the bytes of a file: at most [`MAX_BYTES`], `key=value` lines
    /// (empty lines skipped). `serves`, `reason` and `pid` are required;
    /// each known key may appear once; a key this version does not know is
    /// ignored. `defaults` is optional and reads as `common` when absent or
    /// when its value is not one this version knows: a later daemon may
    /// name another, and its file must still give the sensor and the pid.
    /// `quad`, `digital` and `clamp` are optional too: absent, or with a
    /// value other than `yes` or `no`, they read as unknown (`None`) and the
    /// file is kept.
    pub fn parse(bytes: &[u8]) -> Result<ServedState, StateError> {
        if bytes.len() > MAX_BYTES {
            return Err(StateError::TooBig);
        }
        let text = std::str::from_utf8(bytes).map_err(|_| StateError::NotText)?;
        let mut serves = None;
        let mut reason = None;
        let mut sensor = None;
        let mut colour = None;
        let mut defaults = None;
        let mut quad: Option<Option<bool>> = None;
        let mut digital: Option<Option<bool>> = None;
        let mut clamp: Option<Option<bool>> = None;
        let mut pid = None;
        for (at, line) in text.lines().enumerate() {
            let number = at + 1;
            if line.is_empty() {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                return Err(StateError::Line(number));
            };
            match key {
                "serves" => put(&mut serves, yes_no(value), number, "serves")?,
                "reason" => put(&mut reason, Reason::from_word(value), number, "reason")?,
                "sensor" => put(&mut sensor, Name::new(value).ok(), number, "sensor")?,
                "colour" => put(&mut colour, Colour::from_word(value), number, "colour")?,
                "defaults" => {
                    let known = Defaults::from_word(value).unwrap_or(Defaults::Common);
                    put(&mut defaults, Some(known), number, "defaults")?;
                }
                "quad" => put(&mut quad, Some(yes_no(value)), number, "quad")?,
                "digital" => put(&mut digital, Some(yes_no(value)), number, "digital")?,
                "clamp" => put(&mut clamp, Some(yes_no(value)), number, "clamp")?,
                "pid" => put(&mut pid, value.parse::<u32>().ok(), number, "pid")?,
                _ => {}
            }
        }
        Ok(ServedState {
            serves: serves.ok_or(StateError::Missing("serves"))?,
            reason: reason.ok_or(StateError::Missing("reason"))?,
            sensor,
            colour,
            quad: quad.flatten(),
            defaults: defaults.unwrap_or(Defaults::Common),
            digital: digital.flatten(),
            clamp: clamp.flatten(),
            pid: pid.ok_or(StateError::Missing("pid"))?,
        })
    }
}

/// The `served` file at `path` as a reader may believe it: read with a bound
/// (at most [`MAX_BYTES`] bytes are taken, a longer file is refused), parsed,
/// and kept only if its daemon is alive ([`ServedState::pid_alive`] under
/// `proc_root`). `None` for a file that is missing, cannot be read, is not a
/// state, or is a dead daemon's: the reader then knows nothing, and uses what
/// it uses with no daemon.
pub fn read_file(path: &Path, proc_root: &Path) -> Option<ServedState> {
    let file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    let state = ServedState::parse(&bytes).ok()?;
    state.pid_alive(proc_root).then_some(state)
}

/// The user id of the process that runs this, from the metadata of
/// `<proc_root>/self` (no system call of its own: the crate forbids
/// `unsafe`). `None` when that cannot be read.
pub fn uid_in(proc_root: &Path) -> Option<u32> {
    std::fs::metadata(proc_root.join("self"))
        .ok()
        .map(|meta| meta.uid())
}

/// The place of the file, given `$XDG_RUNTIME_DIR` and the user id:
/// `$XDG_RUNTIME_DIR/hyprnux-camera-stack/served` when the variable is an
/// absolute path, else `/run/user/<uid>/hyprnux-camera-stack/served`, which
/// is what `%t` of the daemon's user unit stands for. `None` with neither.
pub fn path_in(runtime_dir: Option<OsString>, uid: Option<u32>) -> Option<PathBuf> {
    let base = runtime_dir
        .map(PathBuf::from)
        .filter(|dir| dir.is_absolute())
        .or_else(|| uid.map(|uid| PathBuf::from(format!("/run/user/{uid}"))))?;
    Some(base.join(RUNTIME_SUBDIR).join(FILE_NAME))
}

/// The place of the daemon's `served` file for this process: [`path_in`]
/// with the environment and the user id of `/proc/self`.
pub fn default_path() -> Option<PathBuf> {
    path_in(
        std::env::var_os("XDG_RUNTIME_DIR"),
        uid_in(Path::new(PROC_ROOT)),
    )
}

/// Stores a key's value, which must be valid and the key's first.
fn put<T>(
    slot: &mut Option<T>,
    value: Option<T>,
    line: usize,
    key: &'static str,
) -> Result<(), StateError> {
    let value = value.ok_or(StateError::Value { line, key })?;
    if slot.replace(value).is_some() {
        return Err(StateError::Twice { line, key });
    }
    Ok(())
}

fn yes_no(value: &str) -> Option<bool> {
    match value {
        "yes" => Some(true),
        "no" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(
        serves: bool,
        reason: Reason,
        sensor: Option<&str>,
        colour: Option<Colour>,
    ) -> ServedState {
        ServedState {
            serves,
            reason,
            sensor: sensor.map(|name| Name::new(name).unwrap()),
            colour,
            quad: None,
            defaults: Defaults::Common,
            digital: None,
            clamp: None,
            pid: 4242,
        }
    }

    #[test]
    fn a_read_camera_renders_the_documented_lines() {
        let text = state(true, Reason::Ok, Some("ov02e10"), Some(Colour::File)).render();
        assert_eq!(
            text,
            "serves=yes\nreason=ok\nsensor=ov02e10\ncolour=file\ndefaults=common\npid=4242\n"
        );
    }

    #[test]
    fn nothing_served_has_no_sensor_and_no_colour() {
        let text = state(false, Reason::NoCamera, None, None).render();
        assert_eq!(
            text,
            "serves=no\nreason=no-camera\ndefaults=common\npid=4242\n"
        );
    }

    #[test]
    fn every_state_comes_back_equal() {
        for reason in Reason::ALL {
            for serves in [false, true] {
                for sensor in [None, Some("ov08x40")] {
                    for colour in [None, Some(Colour::File), Some(Colour::Free)] {
                        for defaults in [Defaults::Common, Defaults::Sensor] {
                            let mut want = state(serves, reason, sensor, colour);
                            want.defaults = defaults;
                            let back = ServedState::parse(want.render().as_bytes()).unwrap();
                            assert_eq!(back, want, "{}", want.render());
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_reason_words_are_distinct_and_read_back() {
        let mut words: Vec<&str> = Reason::ALL.iter().map(|reason| reason.word()).collect();
        for reason in Reason::ALL {
            assert_eq!(Reason::from_word(reason.word()), Some(reason));
        }
        words.sort_unstable();
        words.dedup();
        assert_eq!(words.len(), Reason::ALL.len());
        assert_eq!(Reason::from_word("Ok"), None);
        assert_eq!(Reason::from_word(""), None);
    }

    #[test]
    fn a_key_this_version_does_not_know_is_ignored() {
        let text = "serves=yes\nfuture=1\nreason=unread\n\ndefaults=other\npid=7\nlight=on\n";
        let read = ServedState::parse(text.as_bytes()).unwrap();
        assert_eq!(
            read,
            ServedState {
                serves: true,
                reason: Reason::Unread,
                sensor: None,
                colour: None,
                quad: None,
                defaults: Defaults::Common,
                digital: None,
                clamp: None,
                pid: 7
            }
        );
    }

    #[test]
    fn each_fault_is_refused_with_what_it_is() {
        let big = "#".repeat(MAX_BYTES + 1);
        let cases: [(&[u8], StateError); 12] = [
            (big.as_bytes(), StateError::TooBig),
            (b"serves=yes\n\xff\n", StateError::NotText),
            (b"serves=yes\nreason\n", StateError::Line(2)),
            (
                b"serves=maybe\nreason=ok\npid=1\n",
                StateError::Value {
                    line: 1,
                    key: "serves",
                },
            ),
            (
                b"serves=yes\nreason=fine\npid=1\n",
                StateError::Value {
                    line: 2,
                    key: "reason",
                },
            ),
            (
                b"serves=yes\nreason=ok\nsensor=Bad Name\npid=1\n",
                StateError::Value {
                    line: 3,
                    key: "sensor",
                },
            ),
            (
                b"serves=yes\nreason=ok\ncolour=blue\npid=1\n",
                StateError::Value {
                    line: 3,
                    key: "colour",
                },
            ),
            (
                b"serves=yes\nreason=ok\npid=-1\n",
                StateError::Value {
                    line: 3,
                    key: "pid",
                },
            ),
            (
                b"serves=yes\nserves=no\nreason=ok\npid=1\n",
                StateError::Twice {
                    line: 2,
                    key: "serves",
                },
            ),
            (
                b"serves=yes\nreason=ok\ndefaults=common\ndefaults=sensor\npid=1\n",
                StateError::Twice {
                    line: 4,
                    key: "defaults",
                },
            ),
            (b"reason=ok\npid=1\n", StateError::Missing("serves")),
            (b"serves=no\nreason=ok\n", StateError::Missing("pid")),
        ];
        for (bytes, want) in cases {
            assert_eq!(ServedState::parse(bytes).unwrap_err(), want, "{bytes:?}");
        }
    }

    #[test]
    fn a_text_at_the_limit_is_read() {
        let mut text = String::from("serves=no\nreason=unread\npid=1\n");
        text.push_str(&"#=\n".repeat((MAX_BYTES - text.len()) / 3));
        assert!(text.len() <= MAX_BYTES);
        assert!(ServedState::parse(text.as_bytes()).is_ok());
    }

    #[test]
    fn the_defaults_line_says_sensor_or_common() {
        let mut served = state(true, Reason::Ok, Some("ov02e10"), Some(Colour::File));
        served.defaults = Defaults::Sensor;
        assert_eq!(
            served.render(),
            "serves=yes\nreason=ok\nsensor=ov02e10\ncolour=file\ndefaults=sensor\npid=4242\n"
        );
        served.defaults = Defaults::Common;
        assert!(served.render().contains("\ndefaults=common\n"));
        for defaults in [Defaults::Common, Defaults::Sensor] {
            assert_eq!(Defaults::from_word(defaults.word()), Some(defaults));
        }
        assert_eq!(Defaults::from_word("Sensor"), None);
        assert_eq!(Defaults::from_word(""), None);
    }

    #[test]
    fn a_defaults_value_this_version_does_not_know_reads_as_common_and_keeps_the_file() {
        let text = "serves=yes\nreason=ok\nsensor=ov02e10\ndefaults=machine\npid=9\n";
        let read = ServedState::parse(text.as_bytes()).unwrap();
        assert_eq!(read.defaults, Defaults::Common);
        assert_eq!(read.sensor.as_ref().map(Name::as_str), Some("ov02e10"));
        assert_eq!(read.pid, 9);
        // Absent reads as common too, and `sensor` is read.
        let text = "serves=yes\nreason=ok\ndefaults=sensor\npid=9\n";
        assert_eq!(
            ServedState::parse(text.as_bytes()).unwrap().defaults,
            Defaults::Sensor
        );
        let text = "serves=no\nreason=no-camera\npid=9\n";
        assert_eq!(
            ServedState::parse(text.as_bytes()).unwrap().defaults,
            Defaults::Common
        );
    }

    #[test]
    fn the_digital_and_clamp_lines_are_written_only_when_known() {
        let mut served = state(true, Reason::Ok, Some("ov02e10"), Some(Colour::File));
        assert!(!served.render().contains("digital"));
        assert!(!served.render().contains("clamp"));
        served.digital = Some(true);
        served.clamp = Some(false);
        assert_eq!(
            served.render(),
            "serves=yes\nreason=ok\nsensor=ov02e10\ncolour=file\ndefaults=common\ndigital=yes\nclamp=no\npid=4242\n"
        );
        served.digital = Some(false);
        served.clamp = Some(true);
        assert!(served.render().contains("\ndigital=no\nclamp=yes\n"));
        served.digital = None;
        assert!(!served.render().contains("digital"));
        assert!(served.render().contains("\nclamp=yes\n"));
        assert!(served.render().len() < MAX_BYTES / 4);
    }

    #[test]
    fn every_digital_and_clamp_state_comes_back_equal() {
        for digital in [None, Some(false), Some(true)] {
            for clamp in [None, Some(false), Some(true)] {
                let mut want = state(true, Reason::Ok, Some("ov02e10"), Some(Colour::Free));
                want.digital = digital;
                want.clamp = clamp;
                let back = ServedState::parse(want.render().as_bytes()).unwrap();
                assert_eq!(back, want, "{}", want.render());
            }
        }
    }

    #[test]
    fn an_older_file_without_digital_and_clamp_still_reads() {
        let text = "serves=yes\nreason=ok\nsensor=ov02e10\ncolour=file\ndefaults=sensor\npid=5\n";
        let read = ServedState::parse(text.as_bytes()).unwrap();
        assert_eq!(read.digital, None);
        assert_eq!(read.clamp, None);
        assert_eq!(read.defaults, Defaults::Sensor);
        assert_eq!(read.pid, 5);
    }

    #[test]
    fn a_digital_or_clamp_value_this_version_does_not_know_reads_as_unknown() {
        let text = "serves=yes\nreason=ok\nsensor=ov02e10\ndigital=maybe\nclamp=2x\npid=6\n";
        let read = ServedState::parse(text.as_bytes()).unwrap();
        assert_eq!(read.digital, None);
        assert_eq!(read.clamp, None);
        assert_eq!(read.sensor.as_ref().map(Name::as_str), Some("ov02e10"));
        assert_eq!(read.pid, 6);
        // A key given twice is still a fault.
        let twice = "serves=yes\nreason=ok\ndigital=yes\ndigital=no\npid=6\n";
        assert_eq!(
            ServedState::parse(twice.as_bytes()).unwrap_err(),
            StateError::Twice {
                line: 4,
                key: "digital"
            }
        );
    }

    #[test]
    fn the_quad_line_is_written_only_when_known() {
        let mut served = state(true, Reason::Ok, Some("ov08x40"), Some(Colour::File));
        assert!(!served.render().contains("quad"));
        served.quad = Some(true);
        assert_eq!(
            served.render(),
            "serves=yes\nreason=ok\nsensor=ov08x40\ncolour=file\nquad=yes\ndefaults=common\npid=4242\n"
        );
        served.quad = Some(false);
        assert_eq!(
            served.render(),
            "serves=yes\nreason=ok\nsensor=ov08x40\ncolour=file\nquad=no\ndefaults=common\npid=4242\n"
        );
        served.quad = None;
        assert!(!served.render().contains("quad"));
        served.quad = Some(true);
        assert!(served.render().len() < MAX_BYTES / 4);
    }

    #[test]
    fn every_quad_state_comes_back_equal() {
        for quad in [None, Some(false), Some(true)] {
            for digital in [None, Some(true)] {
                let mut want = state(true, Reason::Ok, Some("ov08x40"), Some(Colour::Free));
                want.quad = quad;
                want.digital = digital;
                let back = ServedState::parse(want.render().as_bytes()).unwrap();
                assert_eq!(back, want, "{}", want.render());
            }
        }
    }

    #[test]
    fn an_older_file_without_quad_still_reads() {
        let text = "serves=yes\nreason=ok\nsensor=ov08x40\ncolour=file\ndigital=yes\npid=5\n";
        let read = ServedState::parse(text.as_bytes()).unwrap();
        assert_eq!(read.quad, None);
        assert_eq!(read.digital, Some(true));
        assert_eq!(read.pid, 5);
    }

    #[test]
    fn a_quad_value_this_version_does_not_know_reads_as_unknown() {
        let text = "serves=yes\nreason=ok\nsensor=ov08x40\nquad=maybe\npid=6\n";
        let read = ServedState::parse(text.as_bytes()).unwrap();
        assert_eq!(read.quad, None);
        assert_eq!(read.sensor.as_ref().map(Name::as_str), Some("ov08x40"));
        assert_eq!(read.pid, 6);
        // A key given twice is still a fault.
        let twice = "serves=yes\nreason=ok\nquad=yes\nquad=no\npid=6\n";
        assert_eq!(
            ServedState::parse(twice.as_bytes()).unwrap_err(),
            StateError::Twice {
                line: 4,
                key: "quad"
            }
        );
    }

    /// A fresh test folder (never /tmp when the run names its own).
    fn fresh(name: &str) -> PathBuf {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("served-{name}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A folder standing for `/proc`, with the folders of `pids`.
    fn proc_with(name: &str, pids: &[u32]) -> PathBuf {
        let root = fresh(name);
        for pid in pids {
            std::fs::create_dir_all(root.join(pid.to_string())).unwrap();
        }
        root
    }

    #[test]
    fn a_file_is_believed_only_while_its_pid_is_alive() {
        let dir = fresh("alive");
        let file = dir.join(FILE_NAME);
        let mut served = state(true, Reason::Ok, Some("ov02e10"), Some(Colour::File));
        served.defaults = Defaults::Sensor;
        std::fs::write(&file, served.render()).unwrap();
        // Its daemon (pid 4242) is there.
        let alive = proc_with("alive-proc", &[1, 4242]);
        assert_eq!(read_file(&file, &alive), Some(served.clone()));
        assert!(served.pid_alive(&alive));
        // Its daemon is gone: the text is a dead daemon's, never believed.
        let dead = proc_with("dead-proc", &[1, 4243]);
        assert!(!served.pid_alive(&dead));
        assert_eq!(read_file(&file, &dead), None);
        // A proc folder that does not exist holds no daemon either.
        assert_eq!(read_file(&file, &dir.join("no-proc")), None);
    }

    #[test]
    fn a_file_that_is_missing_too_big_or_not_a_state_is_no_state() {
        let dir = fresh("unread");
        let proc = proc_with("unread-proc", &[4242]);
        assert_eq!(read_file(&dir.join("missing"), &proc), None);
        let big = dir.join("big");
        let mut text = state(false, Reason::Unread, None, None).render();
        text.push_str(&"#=\n".repeat(MAX_BYTES));
        std::fs::write(&big, &text).unwrap();
        assert!(text.len() > MAX_BYTES);
        assert_eq!(read_file(&big, &proc), None);
        let junk = dir.join("junk");
        std::fs::write(&junk, "no equal sign here\n").unwrap();
        assert_eq!(read_file(&junk, &proc), None);
        // A folder where the file should be cannot be read.
        assert_eq!(read_file(&dir, &proc), None);
        // A file at the limit, with a live pid, is read.
        let limit = dir.join("limit");
        let mut text = String::from("serves=no\nreason=unread\npid=4242\n");
        text.push_str(&"#=\n".repeat((MAX_BYTES - text.len()) / 3));
        std::fs::write(&limit, &text).unwrap();
        assert!(read_file(&limit, &proc).is_some());
    }

    #[test]
    fn the_place_is_the_runtime_folder_then_the_uid() {
        let tail = "hyprnux-camera-stack/served";
        assert_eq!(
            path_in(Some("/run/user/1000".into()), Some(7)),
            Some(PathBuf::from(format!("/run/user/1000/{tail}")))
        );
        // No variable, an empty one or a relative one: the uid's folder.
        for runtime in [None, Some(OsString::new()), Some(OsString::from("rel"))] {
            assert_eq!(
                path_in(runtime, Some(1234)),
                Some(PathBuf::from(format!("/run/user/1234/{tail}")))
            );
        }
        assert_eq!(path_in(None, None), None);
        assert_eq!(
            path_in(Some("rel".into()), None),
            None,
            "a relative folder is no place"
        );
        assert_eq!(FILE_NAME, "served");
        assert_eq!(RUNTIME_SUBDIR, "hyprnux-camera-stack");
    }

    #[test]
    fn the_uid_is_the_owner_of_proc_self() {
        // A folder standing for /proc, with a `self` made by this process.
        let proc = proc_with("uid-proc", &[]);
        std::fs::create_dir_all(proc.join("self")).unwrap();
        let owner = std::fs::metadata(proc.join("self")).unwrap().uid();
        assert_eq!(uid_in(&proc), Some(owner));
        assert_eq!(uid_in(&proc.join("nothing")), None);
        // The real one answers too.
        assert!(uid_in(Path::new(PROC_ROOT)).is_some());
    }
}
