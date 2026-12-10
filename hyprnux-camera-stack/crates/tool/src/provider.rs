//! `settings provider`: the external provider of the Camera page of
//! Settings, format `hyprnux-camera-toml`.
//!
//! ```text
//! hyprnux-camera-stack-tool settings provider
//! ```
//!
//! It speaks version 1 of the Settings provider protocol
//! (`docs/standard/provider-protocol.md`): one JSON request per line on
//! standard input, one answer per line on standard output, ops `hello`,
//! `accepts`, `get`, `list`, `apply` and the optional `choices`. It only
//! transforms bytes: Settings sends the content of the page's `configFile`
//! (`~/.config/hyprnux/camera/config.toml`, the user level the daemon reads
//! last) and writes the answer itself.
//!
//! Two additions to version 1 (PARITY.md B.7) read the levels under that
//! file, never writing them:
//!
//! - `choices` with `key` `preset`: `none`, then every preset of the
//!   shipped, computer and user `presets/` folders (the user's is
//!   `configDir`'s, which Settings sends: a provider has no `HOME`), a
//!   higher level winning by name, in level then name order, each with its
//!   label, its French label and its level. Any other key: no choice.
//! - `get`'s `defaults`: for each key asked, the value it takes once its
//!   line is removed from the file, as the camera merges it: the preset's,
//!   else the lower levels', else the built-in one. A key whose preset is
//!   in no folder known here (a user preset before any `configDir`) gets
//!   none, so the page keeps its own default. When the daemon serves a
//!   camera (its `served` file in the user's runtime folder, believed only
//!   while the daemon it names runs) and the package holds
//!   `sensor-defaults/<sensor>.toml`, those values stand between the
//!   shipped file's and the computer's; a sensor with no such file that the
//!   stack has not been measured on has the package's generic
//!   `sensor-defaults/unmeasured.toml` in its place ([`config::sensor_level`],
//!   the choice the daemon makes).
//!
//! `list` names every key of the file, then every key the reader knows that
//! the file does not hold, so that Settings reads the whole page in one
//! batch. The rule of the providers standard that setting the keys to the
//! values `get` returned leaves the bytes unchanged does not hold for this
//! provider: a listed key the file lacks reads `null`, and `null` is not
//! written.
//!
//! `get` also answers six state keys, [`STATE_KEYS`], that
//! name no line of the file: what the camera served says, from the daemon's
//! `served` file ([`served_state::read_file`], believed only while the daemon
//! it names runs), so that the page greys a control or shows a notice. Each
//! is a word of the closed set [`STATE_VALUES`] gives, never `null`: a daemon
//! that is not there reads `no-daemon` (`state-reason`) and `unknown` (the
//! rest), `common` for the defaults. `list` names none of them and `apply`
//! refuses them (`key.unknown`).
//!
//! The page reads two keys in its own form: `highlights = "off"` is `0`
//! (its slider's lowest stop, which `apply` writes back as `"off"`), and
//! the old `denoise` and `sharpness` booleans are `1` and `0`, as the
//! reader takes them.
//!
//! An `apply` edits the file with `toml_edit`: the keys saved change, every
//! other byte (comments, order, blank lines, a comment after a value) stays.
//! The result is then read by the daemon's own reader
//! ([`hyprnux_camera_stack_sensor::config::read_layer`]): a value that
//! reader would ignore is refused with `value.invalid`, a key it does not
//! know with `key.unknown`, so Settings never writes a file the camera
//! would read differently.
//!
//! The day Settings has a built-in `toml` provider, the page moves
//! to `configFormat: toml` and this provider is retired.
//!
//! # The sensor calibration format
//!
//! A second format, `hyprnux-camera-sensor-toml`, serves the page that shows
//! and edits the OV08X40's calibration (the user's `sensors/ov08x40.toml`).
//! Same protocol, same rules (bytes in, bytes out, comments and order kept),
//! with these differences:
//!
//! - a page key is a key of the sensor files ([`tuning::knows`]); `apply`
//!   gives it a number, or numbers written `a, b, c`, and the daemon's own
//!   reader ([`tuning::read_user`]) judges the result, so no bound is
//!   written twice. The file may not pass [`tuning::USER_MAX_BYTES`], the
//!   most the relay sends the daemon;
//! - `get` gives the text of the file's own value of a key (`null` when the
//!   file has none), as one line: what was set reads back exactly. Its
//!   `defaults` give the value in force once that line is out of the file,
//!   as the loader merges the levels ([`Levels::in_force`]), so a key the
//!   file lacks still shows what the camera uses, and the reset arrow goes
//!   back to it;
//! - `get` also answers `source-<key>`, which level gives that value now
//!   ([`SOURCE_WORDS`]), and [`SENSOR_STATE_KEY`], the sensor of the camera
//!   served. `list` names none of them.
//!
//! The module's calibration is not read here (no camera is open): the levels
//! are the sensor file, the package's and the computer's files, and the
//! user's. No `configDir` is learned from this format.

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use hyprnux_camera_stack_sensor::config::{self, preset, Folders, Key, Layer, Source, Value};
use hyprnux_camera_stack_sensor::description::SensorDescription;
use hyprnux_camera_stack_sensor::served_state;
use hyprnux_camera_stack_sensor::tuning::{self, Level, Levels, TuningLayer};
use serde_json::{json, Map, Value as Json};
use toml_edit::{Decor, DocumentMut, Item, Value as Toml};

/// The format id the page names in `configFormat`.
pub const FORMAT: &str = "hyprnux-camera-toml";

/// The format id of the sensor calibration page.
pub const SENSOR_FORMAT: &str = "hyprnux-camera-sensor-toml";

/// The sensor the calibration page is for.
const SENSOR: &str = "ov08x40";

/// The sensor file of [`SENSOR`], the lowest level of the values the page
/// shows, as the package ships it.
const SENSOR_YAML: &[u8] = include_bytes!("../../../data/sensors/ov08x40.yaml");

/// The state key that answers the sensor of the camera served: its name, or
/// `none` while no daemon serves a camera. No other op knows it.
pub const SENSOR_STATE_KEY: &str = "state-sensor";

/// `source-<key>` answers the level that gives the value of `<key>`.
pub const SOURCE_PREFIX: &str = "source-";

/// The words of a `source-<key>` answer: the package (its sensor file, its
/// per-sensor file, its calibration), this computer's file, the user's file,
/// or `none` when no level gives the key a value.
pub const SOURCE_WORDS: [&str; 4] = ["package", "computer", "user", "none"];

/// The keys `list` names after the file's own: the sensor files' keys of a
/// fixed name, then the colour keys at the temperatures the page shows (a
/// file may hold others, which it names itself). Settings reads the keys the
/// page binds in one batch only if every one is announced.
const SENSOR_KEYS: [&str; 32] = [
    "ccm-2700",
    "ccm-2900",
    "ccm-3700",
    "ccm-4600",
    "ccm-4800",
    "ccm-5900",
    "ccm-6500",
    "ccm-6900",
    "ccm-7100",
    "ccm-7200",
    "locus-2850",
    "locus-4000",
    "locus-6500",
    "ccm-fallback-kelvin",
    "shading-red",
    "shading-green",
    "shading-blue",
    "shading-centre",
    "shading-strength",
    "black-level",
    "noise-k",
    "noise-read",
    "noise-at-analogue",
    "noise-at-digital",
    "quad-min-level",
    "quad-warm-up",
    "quad-ema",
    "quad-cap",
    "quad-bound",
    "gain-unity-code",
    "delay-exposure",
    "delay-analogue-gain",
];

/// The most numbers one value holds: a colour matrix.
const MAX_NUMBERS: usize = 9;

/// The protocol version spoken.
pub const PROTOCOL: u64 = 1;

/// The longest content accepted or produced, as Settings sends: 1 MiB.
const MAX_CONTENT: usize = 1024 * 1024;

/// The six state keys `get` answers from the daemon's `served` file, and
/// that no other op knows. The page reads them in conditions
/// and in `info` lines; none is a line of the user's file.
pub const STATE_KEYS: [&str; 6] = [
    "state-reason",
    "state-quad",
    "state-digital",
    "state-clamp",
    "state-colour",
    "state-defaults",
];

/// The closed set of words each of [`STATE_KEYS`] answers, in the same
/// order: what a page condition may name.
pub const STATE_VALUES: [(&str, &[&str]); 6] = [
    (
        "state-reason",
        &[
            "ok",
            "no-camera",
            "unread",
            "link-off",
            "unknown-part",
            "stock-driver",
            "busy",
            "no-daemon",
            "unknown",
        ],
    ),
    ("state-quad", &["yes", "no", "unknown"]),
    ("state-digital", &["yes", "no", "unknown"]),
    ("state-clamp", &["yes", "no", "unknown"]),
    ("state-colour", &["file", "free", "unknown"]),
    ("state-defaults", &["sensor", "common"]),
];

/// `yes`, `no` or `unknown`, as a state key says a fact the daemon may not
/// know.
const fn yes_no_unknown(fact: Option<bool>) -> &'static str {
    match fact {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unknown",
    }
}

/// What a failed request answers: a protocol error code, a message for the
/// log, and the key it is about.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Failure {
    code: &'static str,
    message: String,
    key: Option<String>,
}

impl Failure {
    fn new(code: &'static str, message: impl Into<String>) -> Failure {
        Failure {
            code,
            message: message.into(),
            key: None,
        }
    }

    fn on(mut self, key: &str) -> Failure {
        self.key = Some(key.to_owned());
        self
    }
}

/// The command: answers each line of standard input until it closes.
pub fn main() -> ExitCode {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    match serve(stdin.lock(), stdout.lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(1)
        }
    }
}

/// Answers every request line of `input` on `output` with the installed
/// folders ([`Provider::installed`]).
pub fn serve(input: impl BufRead, output: impl Write) -> std::io::Result<()> {
    Provider::installed().serve(input, output)
}

/// One run of the provider: the folders of the levels under the user's
/// file. The user's folder is the last `configDir` a request gave.
#[derive(Debug, Clone)]
pub struct Provider {
    folders: Folders,
    served: ServedFile,
}

/// Where the provider learns which camera is served: the daemon's `served`
/// file, and the `/proc` that says whether the daemon it names still runs.
#[derive(Debug, Clone)]
struct ServedFile {
    /// `None`: the sensor is not asked (no runtime folder to look in).
    path: Option<PathBuf>,
    proc_root: PathBuf,
}

impl Provider {
    /// The installed levels (`/usr/share/hyprnux/camera`,
    /// `/etc/hyprnux/camera`); the user's folder from the environment, which
    /// Settings' clean environment does not give, until a `configDir`. The
    /// camera served is the one the daemon's `served` file in the user's
    /// runtime folder names ([`served_state::default_path`]).
    pub fn installed() -> Provider {
        Provider {
            folders: Folders::installed(),
            served: ServedFile {
                path: served_state::default_path(),
                proc_root: PathBuf::from(served_state::PROC_ROOT),
            },
        }
    }

    /// The levels in other folders (tests): `shipped` holds the package's
    /// `config.toml` and `presets/`, `machine` the computer's; the user's
    /// folder comes with a `configDir`. No camera is served: it never reads
    /// the `served` file of the session it runs in.
    pub fn with_folders(shipped: Option<PathBuf>, machine: PathBuf) -> Provider {
        Provider {
            folders: Folders {
                shipped,
                machine,
                user: None,
            },
            served: ServedFile {
                path: None,
                proc_root: PathBuf::from(served_state::PROC_ROOT),
            },
        }
    }

    /// The same provider reading the camera served from `path` (a `served`
    /// file), believed while `<proc_root>/<pid>` exists (tests).
    #[must_use]
    pub fn with_served(mut self, path: PathBuf, proc_root: PathBuf) -> Provider {
        self.served = ServedFile {
            path: Some(path),
            proc_root,
        };
        self
    }

    /// The sensor of the camera served now: the one the daemon's `served`
    /// file names while the daemon runs and serves a camera it read. Read
    /// at each request, as the daemon may serve another camera since.
    fn sensor(&self) -> Option<String> {
        let path = self.served.path.as_deref()?;
        let state = served_state::read_file(path, &self.served.proc_root)?;
        state
            .sensor
            .filter(|_| state.serves)
            .map(|name| name.as_str().to_owned())
    }

    /// Answers every request line of `input` on `output`, one line each,
    /// until `input` ends.
    pub fn serve(&mut self, input: impl BufRead, mut output: impl Write) -> std::io::Result<()> {
        for line in input.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let answer = self.answer(&line);
            serde_json::to_writer(&mut output, &answer)?;
            output.write_all(b"\n")?;
            output.flush()?;
        }
        Ok(())
    }

    /// The answer to one request line.
    pub fn answer(&mut self, line: &str) -> Json {
        let request: Json = match serde_json::from_str(line) {
            Ok(request) => request,
            Err(error) => {
                return error_answer(Json::Null, &Failure::new("internal", error.to_string()))
            }
        };
        let id = request.get("id").cloned().unwrap_or(Json::Null);
        match self.respond(&request) {
            Ok(result) => json!({ "id": id, "result": result }),
            Err(failure) => error_answer(id, &failure),
        }
    }

    fn respond(&mut self, request: &Json) -> Result<Json, Failure> {
        if request.get("hyprnuxProvider").and_then(Json::as_u64) != Some(PROTOCOL) {
            return Err(Failure::new(
                "protocol.unsupported",
                "this provider speaks protocol 1 only",
            ));
        }
        let empty = Json::Object(Map::new());
        let params = request.get("params").unwrap_or(&empty);
        let op = request.get("op").and_then(Json::as_str).unwrap_or("");
        match op {
            "hello" => Ok(hello()),
            "accepts" | "get" | "list" | "apply" | "choices" => {
                let format = params.get("format").and_then(Json::as_str).unwrap_or("");
                if format != FORMAT && format != SENSOR_FORMAT {
                    return Err(Failure::new(
                        "format.unsupported",
                        format!(
                            "this provider writes {FORMAT} and {SENSOR_FORMAT} only, not {format:?}"
                        ),
                    ));
                }
                let bytes = content(params)?;
                if format == SENSOR_FORMAT {
                    // Its `configDir` is the sensors' folder, never the
                    // camera's: it is not learned.
                    return match op {
                        "accepts" => Ok(accepts(bytes.as_deref())),
                        "get" => self.get_sensor(bytes.as_deref(), params.get("keys")),
                        "list" => list_sensor(bytes.as_deref()),
                        "choices" => Ok(json!({ "choices": [] })),
                        _ => apply_sensor(bytes.as_deref(), params.get("edits")),
                    };
                }
                self.learn_config_dir(params);
                match op {
                    "accepts" => Ok(accepts(bytes.as_deref())),
                    "get" => self.get(bytes.as_deref(), params.get("keys")),
                    "list" => list(bytes.as_deref()),
                    "choices" => self.choices(params.get("key")),
                    _ => apply(bytes.as_deref(), params.get("edits")),
                }
            }
            other => Err(Failure::new(
                "op.unsupported",
                format!("unknown op {other:?}"),
            )),
        }
    }

    /// Keeps `params.configDir`, the folder of the page's file, as the user
    /// level's folder: `choices` carries it, and a later request of the
    /// same run without one keeps it. A relative path is not one.
    fn learn_config_dir(&mut self, params: &Json) {
        if let Some(dir) = params.get("configDir").and_then(Json::as_str) {
            let dir = PathBuf::from(dir);
            if dir.is_absolute() {
                self.folders.user = Some(dir);
            }
        }
    }

    fn get(&self, text: Option<&str>, keys: Option<&Json>) -> Result<Json, Failure> {
        let doc = document(text)?;
        let keys = keys
            .and_then(Json::as_array)
            .ok_or_else(|| Failure::new("internal", "keys is not a list"))?;
        let mut names = Vec::with_capacity(keys.len());
        let mut values = Map::new();
        for key in keys {
            let key = key
                .as_str()
                .ok_or_else(|| Failure::new("key.invalid", "a key is not text"))?;
            let value = if STATE_KEYS.contains(&key) {
                // What the camera served says, never a line of the file.
                json!(self.state(key))
            } else {
                doc.get(key)
                    .and_then(Item::as_value)
                    .map_or(Json::Null, |value| {
                        for_page(Key::from_name(key), to_json(value))
                    })
            };
            values.insert(key.to_owned(), value);
            names.push(key);
        }
        let defaults = self.defaults(&doc, &names);
        Ok(json!({ "values": values, "defaults": defaults }))
    }

    /// The word a state key of [`STATE_KEYS`] answers, from the `served` file
    /// read now ([`served_state::read_file`]: believed only while its daemon
    /// runs). Without a place to look (`path` is `None`): `unknown`, and
    /// `common` defaults. With no daemon: `no-daemon` for the reason, and the
    /// same for the rest. A fact the file does not give is `unknown`. A
    /// camera listed (`serves=yes`) is `ok` whatever the last read of the
    /// graph says: the daemon lists a camera it did not read (the OV08X40's
    /// phantom), and the page has nothing to say of it.
    fn state(&self, key: &str) -> &'static str {
        let Some(path) = self.served.path.as_deref() else {
            return if key == "state-defaults" {
                "common"
            } else {
                "unknown"
            };
        };
        let Some(state) = served_state::read_file(path, &self.served.proc_root) else {
            return match key {
                "state-reason" => "no-daemon",
                "state-defaults" => "common",
                _ => "unknown",
            };
        };
        match key {
            "state-reason" if state.serves => "ok",
            "state-reason" => state.reason.word(),
            "state-quad" => yes_no_unknown(state.quad),
            "state-digital" => yes_no_unknown(state.digital),
            "state-clamp" => yes_no_unknown(state.clamp),
            "state-colour" => state.colour.map_or("unknown", |colour| colour.word()),
            "state-defaults" => state.defaults.word(),
            _ => "unknown",
        }
    }

    /// For each key of `names` the camera reads, the value it takes once
    /// its line is out of `doc` (the user's file): the lower levels' files,
    /// the user's other lines and the preset they pick, merged as the
    /// camera merges them. A key whose picked preset is in no folder known
    /// here, while the user's folder is unknown, is left out.
    fn defaults(&self, doc: &DocumentMut, names: &[&str]) -> Map<String, Json> {
        let below = self.below();
        let shelves = self.folders.presets();
        let mut defaults = Map::new();
        for &name in names {
            let Some(key) = Key::from_name(name) else {
                continue;
            };
            let mut without = doc.clone();
            without.remove(name);
            let mut layers = below.clone();
            layers.push(config::read_layer(
                Source::User,
                Path::new(config::FILE_NAME),
                without.to_string().as_bytes(),
            ));
            let found = match preset::wanted(&layers) {
                None => None,
                Some(wanted) => match shelves.read(wanted.name) {
                    Some(found) => Some(found),
                    // Perhaps a user preset: the page's own default is
                    // better than a guess. `preset` itself needs no file.
                    None if self.folders.user.is_none() && key != Key::Preset => continue,
                    None => None,
                },
            };
            layers.extend(preset::layer(&layers, found.as_ref(), None));
            let effective = config::merge(&layers);
            defaults.insert(name.to_owned(), page_value(key, effective.value(key)));
        }
        defaults
    }

    /// The files of the levels under the user's: shipped, then the sensor
    /// served's defaults (`sensor-defaults/<sensor>.toml` of the shipped
    /// folder, or the generic `unmeasured.toml` for a sensor with no file
    /// the stack has not been measured on, none for a measured sensor with
    /// no file or no camera served), then computer.
    fn below(&self) -> Vec<Layer> {
        let mut layers = Vec::with_capacity(3);
        if let Some(dir) = &self.folders.shipped {
            layers.push(config::read_file(
                Source::Shipped,
                &dir.join(config::FILE_NAME),
            ));
            let sensor = self.sensor();
            layers.extend(
                sensor
                    .as_deref()
                    .and_then(|sensor| config::sensor_level(dir, sensor)),
            );
        }
        layers.push(config::read_file(
            Source::Machine,
            &self.folders.machine.join(config::FILE_NAME),
        ));
        layers
    }

    /// The sensor calibration page's `get`: for each key asked, the text of
    /// the file's own value (`null` without one) and, in `defaults`, the
    /// value in force once that line is out; `source-<key>` and
    /// [`SENSOR_STATE_KEY`] are answered from the levels and the served
    /// file, never from the file.
    fn get_sensor(&self, text: Option<&str>, keys: Option<&Json>) -> Result<Json, Failure> {
        let doc = document(text)?;
        let keys = keys
            .and_then(Json::as_array)
            .ok_or_else(|| Failure::new("internal", "keys is not a list"))?;
        let base = SensorDescription::from_yaml(Path::new("ov08x40.yaml"), SENSOR_YAML)
            .map_err(|error| Failure::new("internal", error.to_string()))?;
        let general = sensor_layer(self.folders.shipped.as_deref());
        let computer = sensor_layer(Some(self.folders.machine.as_path()));
        let user = tuning::read_user(
            Path::new(&tuning::file_name(SENSOR)),
            text.unwrap_or_default(),
        );
        let with_user = Levels {
            general: general.as_ref(),
            computer: computer.as_ref(),
            user: Some(&user),
            ..Levels::default()
        };
        let without_user = Levels {
            user: None,
            ..with_user
        };
        let mut values = Map::new();
        let mut defaults = Map::new();
        for key in keys {
            let key = key
                .as_str()
                .ok_or_else(|| Failure::new("key.invalid", "a key is not text"))?;
            if key == SENSOR_STATE_KEY {
                let sensor = self.sensor().unwrap_or_else(|| "none".to_owned());
                values.insert(key.to_owned(), json!(sensor));
            } else if let Some(wanted) = key.strip_prefix(SOURCE_PREFIX) {
                values.insert(key.to_owned(), json!(source_word(with_user.winner(wanted))));
            } else {
                let own = doc
                    .get(key)
                    .and_then(Item::as_value)
                    .map_or(Json::Null, |value| json!(literal(value)));
                values.insert(key.to_owned(), own);
                if let Some(in_force) = without_user.in_force(key, &base) {
                    defaults.insert(key.to_owned(), json!(in_force));
                }
            }
        }
        Ok(json!({ "values": values, "defaults": defaults }))
    }

    /// The choices of `key`: for `preset`, `none` then every preset of the
    /// three folders, each from the highest that holds it, in level then
    /// name order; no choice for any other key.
    fn choices(&self, key: Option<&Json>) -> Result<Json, Failure> {
        let name = key
            .and_then(Json::as_str)
            .ok_or_else(|| Failure::new("key.invalid", "key is not text"))?;
        if Key::from_name(name) != Some(Key::Preset) {
            return Ok(json!({ "choices": [] }));
        }
        let mut found = self.folders.presets().list();
        // By text: a name's own order puts the shorter first.
        found.sort_by(|(a, a_level, _), (b, b_level, _)| {
            (a_level, a.as_str()).cmp(&(b_level, b.as_str()))
        });
        let mut choices = vec![json!({
            "value": preset::NONE,
            "label": "None",
            "labels": { "fr": "Aucun" },
        })];
        for (name, source, path) in found {
            let read = preset::read_file(source, &path);
            choices.push(json!({
                "value": name.as_str(),
                "label": read.label("en"),
                "labels": { "fr": read.label("fr") },
                "level": level_name(source),
            }));
        }
        Ok(json!({ "choices": choices }))
    }
}

/// A level's name in `choices`: the `level` field of each preset listed.
/// A preset is read from the shipped, computer or user folder only, so
/// `sensor` (whose level holds no preset) never reaches the page; its arm
/// is there so that the match stays exhaustive.
const fn level_name(source: Source) -> &'static str {
    match source {
        Source::BuiltIn => "built-in",
        Source::Shipped => "shipped",
        Source::Sensor => "sensor",
        Source::Machine => "system",
        Source::User => "user",
    }
}

/// `key`'s `value` as the page reads it: the JSON of its TOML form
/// ([`for_page`]).
pub fn page_value(key: Key, value: Value) -> Json {
    let json = value
        .to_string()
        .parse::<Toml>()
        .map_or(Json::Null, |value| to_json(&value));
    for_page(Some(key), json)
}

/// A file's value of `key` as the page's control reads it: `highlights`
/// `"off"` is `0`, the slider's lowest stop; `denoise` and `sharpness`
/// `true` and `false` are `1` and `0`, as the reader takes them.
fn for_page(key: Option<Key>, value: Json) -> Json {
    match (key, value) {
        (Some(Key::Highlights), Json::String(word)) if word == "off" => json!(0),
        (Some(Key::Denoise | Key::Sharpness), Json::Bool(on)) => json!(u8::from(on)),
        (_, value) => value,
    }
}

fn error_answer(id: Json, failure: &Failure) -> Json {
    let mut error = Map::new();
    error.insert("code".into(), json!(failure.code));
    error.insert("message".into(), json!(failure.message));
    if let Some(key) = &failure.key {
        error.insert("key".into(), json!(key));
    }
    json!({ "id": id, "error": error })
}

fn hello() -> Json {
    json!({
        "protocol": PROTOCOL,
        "name": FORMAT,
        "version": env!("CARGO_PKG_VERSION"),
        "formats": [FORMAT, SENSOR_FORMAT],
        "ops": ["accepts", "get", "list", "apply", "choices"],
        "preservesComments": true,
    })
}

/// The file's content from `params.bytes`: `None` for a file that does not
/// exist.
fn content(params: &Json) -> Result<Option<String>, Failure> {
    let encoded = match params.get("bytes") {
        None | Some(Json::Null) => return Ok(None),
        Some(Json::String(encoded)) => encoded,
        Some(_) => return Err(Failure::new("internal", "bytes is not a string")),
    };
    let raw = base64_decode(encoded)
        .ok_or_else(|| Failure::new("internal", "bytes is not standard base64"))?;
    if raw.len() > MAX_CONTENT {
        return Err(Failure::new("internal", "the file is over 1 MiB"));
    }
    String::from_utf8(raw)
        .map(Some)
        .map_err(|_| Failure::new("format.unparsable", "the file is not UTF-8 text"))
}

/// The document of `text`, an empty one for a missing file.
fn document(text: Option<&str>) -> Result<DocumentMut, Failure> {
    text.unwrap_or("")
        .parse::<DocumentMut>()
        .map_err(|error| Failure::new("format.unparsable", error.to_string()))
}

fn accepts(text: Option<&str>) -> Json {
    match document(text) {
        Ok(_) => json!({ "ok": true }),
        Err(failure) => json!({ "ok": false, "reason": failure.message }),
    }
}

fn list(text: Option<&str>) -> Result<Json, Failure> {
    let doc = document(text)?;
    let mut keys: Vec<&str> = doc
        .iter()
        .filter(|(_, item)| item.is_value())
        .map(|(key, _)| key)
        .collect();
    // Then the keys the reader knows that the file does not hold (a key
    // that is a table in the file is not a value above), once each.
    for key in Key::ALL {
        if !keys.contains(&key.name()) {
            keys.push(key.name());
        }
    }
    Ok(json!({ "keys": keys }))
}

fn apply(text: Option<&str>, edits: Option<&Json>) -> Result<Json, Failure> {
    let mut doc = document(text)?;
    let edits = edits
        .and_then(Json::as_array)
        .ok_or_else(|| Failure::new("internal", "edits is not a list"))?;
    let mut set = Vec::new();
    for edit in edits {
        let name = edit
            .get("key")
            .and_then(Json::as_str)
            .ok_or_else(|| Failure::new("key.invalid", "an edit has no key"))?;
        let key = Key::from_name(name)
            .ok_or_else(|| Failure::new("key.unknown", "the camera reads no such key").on(name))?;
        if edit.get("delete").and_then(Json::as_bool) == Some(true) {
            doc.remove(name);
            continue;
        }
        let value = edit
            .get("value")
            .ok_or_else(|| Failure::new("internal", "an edit has neither value nor delete"))?;
        let mut new = to_toml(key, value).ok_or_else(|| {
            Failure::new("value.invalid", format!("{name}: {}", key.allowed())).on(name)
        })?;
        match doc.get_mut(name) {
            Some(item) if item.is_value() => {
                // The value's own spaces and trailing comment stay.
                if let Some(old) = item.as_value() {
                    *new.decor_mut() = old.decor().clone();
                }
                *item = Item::Value(new);
            }
            _ => {
                doc.insert(name, Item::Value(new));
            }
        }
        set.push(key);
    }
    let written = doc.to_string();
    if written.len() as u64 > config::MAX_BYTES {
        return Err(Failure::new(
            "value.invalid",
            format!(
                "the file would be over {} KiB, the camera would ignore it",
                config::MAX_BYTES / 1024
            ),
        ));
    }
    // The daemon's own reader: every key set must read back as a good value.
    let layer = config::read_layer(
        Source::User,
        Path::new(config::FILE_NAME),
        written.as_bytes(),
    );
    if layer.ignored_whole() {
        return Err(Failure::new(
            "format.unparsable",
            "the camera would ignore the whole file",
        ));
    }
    if let Some(key) = set.into_iter().find(|&key| layer.get(key).is_none()) {
        return Err(Failure::new(
            "value.invalid",
            format!("{}: {}", key.name(), key.allowed()),
        )
        .on(key.name()));
    }
    Ok(json!({ "bytes": base64_encode(written.as_bytes()) }))
}

/// The sensor file of `dir` (`<dir>/sensors/ov08x40.toml`) as a level: an
/// empty one for a missing file, none for no folder.
fn sensor_layer(dir: Option<&Path>) -> Option<TuningLayer> {
    dir.map(|dir| tuning::read_file(&dir.join(tuning::DIR).join(tuning::file_name(SENSOR))))
}

/// The word of the level that wins a key, as a `source-<key>` answers it
/// ([`SOURCE_WORDS`]).
const fn source_word(level: Option<Level>) -> &'static str {
    match level {
        Some(Level::Base | Level::General | Level::Module) => "package",
        Some(Level::Computer) => "computer",
        Some(Level::User) => "user",
        None => "none",
    }
}

/// A sensor file's value as the page edits it: one line of text, each
/// number as the file spells it, separated by `, `. Comments and spaces of
/// the value are not part of it.
fn literal(value: &Toml) -> String {
    let bare = |value: &Toml| {
        let mut value = value.clone();
        *value.decor_mut() = Decor::default();
        value.to_string()
    };
    match value {
        Toml::Array(items) => items.iter().map(bare).collect::<Vec<_>>().join(", "),
        other => bare(other),
    }
}

/// Whether `token` is a plain decimal number as TOML spells one: an
/// optional `-`, digits with no useless leading zero, an optional fraction.
fn is_plain_number(token: &str) -> bool {
    let digits = token.strip_prefix('-').unwrap_or(token);
    let (whole, fraction) = match digits.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (digits, None),
    };
    let whole_ok = whole == "0"
        || (!whole.starts_with('0')
            && !whole.is_empty()
            && whole.bytes().all(|b| b.is_ascii_digit()));
    whole_ok
        && fraction.is_none_or(|fraction| {
            !fraction.is_empty() && fraction.bytes().all(|b| b.is_ascii_digit())
        })
}

/// The TOML value of the page's text: a number, or numbers separated by
/// `, ` (an array). `None` for any other text, so that what `get` reads
/// back is exactly what was set. Whether the numbers suit the key is the
/// reader's to say.
fn sensor_value(text: &str) -> Option<Toml> {
    let tokens: Vec<&str> = text.split(", ").collect();
    if tokens.len() > MAX_NUMBERS || !tokens.iter().all(|token| is_plain_number(token)) {
        return None;
    }
    let source = match tokens.as_slice() {
        [one] => (*one).to_owned(),
        many => format!("[{}]", many.join(", ")),
    };
    let doc = format!("v = {source}\n").parse::<DocumentMut>().ok()?;
    doc.get("v")?.as_value().cloned()
}

/// The sensor calibration page's `list`: the file's own keys, then the keys
/// of a fixed name it does not hold.
fn list_sensor(text: Option<&str>) -> Result<Json, Failure> {
    let doc = document(text)?;
    let mut keys: Vec<&str> = doc
        .iter()
        .filter(|(_, item)| item.is_value())
        .map(|(key, _)| key)
        .collect();
    for key in SENSOR_KEYS {
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    Ok(json!({ "keys": keys }))
}

/// The sensor calibration page's `apply`: each edit sets one key of the
/// sensor files to the page's text ([`sensor_value`]) or takes it out, and
/// the result is judged by the reader the daemon uses, with the size the
/// relay sends at most: a value it would ignore, or a file it would not
/// take, is refused.
fn apply_sensor(text: Option<&str>, edits: Option<&Json>) -> Result<Json, Failure> {
    let mut doc = document(text)?;
    let edits = edits
        .and_then(Json::as_array)
        .ok_or_else(|| Failure::new("internal", "edits is not a list"))?;
    let mut set: Vec<&str> = Vec::new();
    for edit in edits {
        let name = edit
            .get("key")
            .and_then(Json::as_str)
            .ok_or_else(|| Failure::new("key.invalid", "an edit has no key"))?;
        if !tuning::knows(name) {
            return Err(Failure::new("key.unknown", "the camera reads no such key").on(name));
        }
        if edit.get("delete").and_then(Json::as_bool) == Some(true) {
            doc.remove(name);
            set.retain(|key| *key != name);
            continue;
        }
        let value = edit
            .get("value")
            .ok_or_else(|| Failure::new("internal", "an edit has neither value nor delete"))?;
        let mut new = value.as_str().and_then(sensor_value).ok_or_else(|| {
            Failure::new("value.invalid", "Values out of range, not saved").on(name)
        })?;
        // An existing key keeps its place, the comments above it and the
        // spaces and comment after its value: only the value is replaced.
        let old_decor = doc
            .get(name)
            .and_then(Item::as_value)
            .map(|old| old.decor().clone());
        match old_decor {
            Some(decor) => {
                *new.decor_mut() = decor;
                if let Some(item) = doc.get_mut(name) {
                    *item = Item::Value(new);
                }
            }
            None => {
                *new.decor_mut() = Decor::default();
                doc.insert(name, Item::Value(new));
            }
        }
        set.push(name);
    }
    let written = doc.to_string();
    if written.len() > tuning::USER_MAX_BYTES {
        return Err(Failure::new("value.invalid", "File too long, not saved"));
    }
    let layer = tuning::read_user(Path::new(&tuning::file_name(SENSOR)), &written);
    if layer.ignored_whole() {
        // The camera would ignore the whole file (too long or not TOML,
        // both already ruled out above, so this is a guard): the page says
        // only that the file is not saved.
        return Err(Failure::new(
            "format.unparsable",
            "File too long, not saved",
        ));
    }
    if let Some(name) = set.into_iter().find(|name| !layer.names(name)) {
        return Err(Failure::new("value.invalid", "Values out of range, not saved").on(name));
    }
    Ok(json!({ "bytes": base64_encode(written.as_bytes()) }))
}

/// A TOML value as JSON: text, whole number, number or true/false; anything
/// else as its TOML text.
fn to_json(value: &Toml) -> Json {
    match value {
        Toml::String(text) => json!(text.value()),
        Toml::Integer(int) => json!(*int.value()),
        Toml::Float(float) => {
            serde_json::Number::from_f64(*float.value()).map_or(Json::Null, Json::Number)
        }
        Toml::Boolean(on) => json!(*on.value()),
        other => json!(other.to_string().trim()),
    }
}

/// A JSON value as TOML, of the kind `key` reads: `None` for a value of
/// another kind. The range is the reader's to judge. `highlights` at `0`,
/// its slider's lowest stop, is `"off"` ([`for_page`] reads it back).
fn to_toml(key: Key, value: &Json) -> Option<Toml> {
    if key == Key::Highlights && value.as_f64() == Some(0.0) {
        return Some(Toml::from("off"));
    }
    let whole = matches!(key, Key::ExposureUs | Key::Kelvin);
    match value {
        Json::String(text) => Some(Toml::from(text.as_str())),
        Json::Bool(on) => Some(Toml::from(*on)),
        Json::Number(number) => {
            if let Some(int) = number.as_i64() {
                Some(Toml::from(int))
            } else {
                let float = number.as_f64()?;
                if whole {
                    // A whole number sent as 5000.0 is still a whole number.
                    (float.fract() == 0.0 && float.abs() < 1e15).then(|| Toml::from(float as i64))
                } else {
                    float.is_finite().then(|| Toml::from(float))
                }
            }
        }
        _ => None,
    }
}

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64, padded.
pub fn base64_encode(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for (i, shift) in [18u32, 12, 6, 0].into_iter().enumerate() {
            if i <= chunk.len() {
                text.push(char::from(ALPHABET[((n >> shift) & 63) as usize]));
            } else {
                text.push('=');
            }
        }
    }
    text
}

/// Standard base64, padded; `None` when `text` is not.
pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let text = text.as_bytes();
    if !text.len().is_multiple_of(4) {
        return None;
    }
    let sextet = |c: u8| ALPHABET.iter().position(|&a| a == c).map(|p| p as u32);
    let mut bytes = Vec::with_capacity(text.len() / 4 * 3);
    let quads = text.len() / 4;
    for (index, quad) in text.chunks(4).enumerate() {
        let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 || (pad > 0 && index + 1 != quads) {
            return None;
        }
        let mut n = 0u32;
        for &c in &quad[..4 - pad] {
            n = (n << 6) | sextet(c)?;
        }
        n <<= 6 * pad as u32;
        let decoded = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        bytes.extend_from_slice(&decoded[..3 - pad]);
    }
    Some(bytes)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// A commented user file, as a person writes one.
    const COMMENTED: &str = "# My camera.\n\n# A bit brighter.\nbrightness = 0.5   # was 0.75\n\n\
                             contrast = 1.1\n# Warm light at home.\nwhite-balance = \"manual\"\nkelvin = 3200\n";

    fn request(id: u64, op: &str, params: Json) -> String {
        json!({ "hyprnuxProvider": 1, "id": id, "op": op, "params": params }).to_string()
    }

    fn bytes_of(text: Option<&str>) -> Json {
        text.map_or(Json::Null, |t| json!(base64_encode(t.as_bytes())))
    }

    /// The package's `data/` folder: the shipped level's `config.toml` and
    /// `presets/`.
    const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");

    /// A provider over the package's own files, with no computer file and
    /// no user folder: no answer depends on what is installed.
    fn provider() -> Provider {
        provider_over(&PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        )))
    }

    /// The same, with `machine` as the computer's folder.
    fn provider_over(machine: &Path) -> Provider {
        Provider::with_folders(Some(PathBuf::from(DATA)), machine.to_owned())
    }

    fn answer(line: &str) -> Json {
        provider().answer(line)
    }

    fn apply_edits(text: Option<&str>, edits: Json) -> Json {
        apply_with(&mut provider(), text, edits)
    }

    fn apply_with(provider: &mut Provider, text: Option<&str>, edits: Json) -> Json {
        provider.answer(&request(
            3,
            "apply",
            json!({ "format": FORMAT, "options": {}, "bytes": bytes_of(text), "edits": edits }),
        ))
    }

    fn applied(text: Option<&str>, edits: Json) -> String {
        applied_with(&mut provider(), text, edits)
    }

    fn applied_with(provider: &mut Provider, text: Option<&str>, edits: Json) -> String {
        let answer = apply_with(provider, text, edits);
        let bytes = answer["result"]["bytes"].as_str().expect("an apply result");
        String::from_utf8(base64_decode(bytes).unwrap()).unwrap()
    }

    /// `get`'s whole result.
    fn got(provider: &mut Provider, text: Option<&str>, keys: Json) -> Json {
        provider.answer(&request(
            4,
            "get",
            json!({ "format": FORMAT, "options": {}, "bytes": bytes_of(text), "keys": keys }),
        ))["result"]
            .clone()
    }

    fn get_values(text: &str, keys: Json) -> Json {
        got(&mut provider(), Some(text), keys)["values"].clone()
    }

    fn defaults_of(provider: &mut Provider, text: Option<&str>, keys: Json) -> Json {
        got(provider, text, keys)["defaults"].clone()
    }

    fn choices_of(provider: &mut Provider, key: &str, config_dir: &Path) -> Json {
        provider.answer(&request(
            5,
            "choices",
            json!({
                "format": FORMAT,
                "options": {},
                "bytes": null,
                "key": key,
                "configDir": config_dir,
            }),
        ))
    }

    /// `(value, level)` of each choice, `""` for none.
    fn listed(answer: &Json) -> Vec<(String, String)> {
        answer["result"]["choices"]
            .as_array()
            .expect("a choices result")
            .iter()
            .map(|choice| {
                (
                    choice["value"].as_str().unwrap().to_owned(),
                    choice["level"].as_str().unwrap_or("").to_owned(),
                )
            })
            .collect()
    }

    /// A fresh test folder (never /tmp when the run names its own) holding
    /// `files`, `(path in it, text)`.
    fn folder(name: &str, files: &[(&str, &str)]) -> PathBuf {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("provider-{name}-{}-{stamp}", std::process::id()));
        for (path, text) in files {
            let path = dir.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Every field of `expected` is in `actual` with that value; an array
    /// holds every element `expected` lists (the conformance rule).
    fn contains(actual: &Json, expected: &Json) -> bool {
        match (actual, expected) {
            (Json::Object(a), Json::Object(e)) => e
                .iter()
                .all(|(k, v)| a.get(k).is_some_and(|got| contains(got, v))),
            (Json::Array(a), Json::Array(e)) => e.iter().all(|v| a.contains(v)),
            _ => actual == expected,
        }
    }

    /// `docs/standard/examples/provider-protocol/conformance.json`, its
    /// cases with the format `myfmt` declared as this provider's.
    #[test]
    fn conformance_cases() {
        let cases = [
            (
                r#"{"hyprnuxProvider":1,"id":0,"op":"hello","params":{"engine":"hyprnux-settings/0.9.0","protocols":[1]}}"#,
                json!({"id": 0, "result": {"protocol": 1, "formats": [FORMAT], "ops": ["accepts", "get", "apply"]}}),
            ),
            (
                r#"{"hyprnuxProvider":1,"id":1,"op":"rename","params":{}}"#,
                json!({"id": 1, "error": {"code": "op.unsupported"}}),
            ),
            (
                r#"{"hyprnuxProvider":2,"id":2,"op":"accepts","params":{"bytes":null,"format":"hyprnux-camera-toml","options":{}}}"#,
                json!({"id": 2, "error": {"code": "protocol.unsupported"}}),
            ),
            (
                r#"{"hyprnuxProvider":1,"id":3,"op":"accepts","params":{"bytes":null,"format":"yourfmt","options":{}}}"#,
                json!({"id": 3, "error": {"code": "format.unsupported"}}),
            ),
            (
                r#"{"hyprnuxProvider":1,"id":4,"op":"accepts","params":{"bytes":null,"format":"hyprnux-camera-toml","options":{}}}"#,
                json!({"id": 4, "result": {"ok": true}}),
            ),
            (
                r#"{"hyprnuxProvider":1,"id":5,"op":"get","params":{"bytes":null,"format":"hyprnux-camera-toml","keys":["absent"],"options":{}}}"#,
                json!({"id": 5, "result": {"values": {"absent": null}}}),
            ),
        ];
        let input: String = cases.iter().map(|(line, _)| format!("{line}\n")).collect();
        let mut output = Vec::new();
        provider().serve(input.as_bytes(), &mut output).unwrap();
        let lines: Vec<Json> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), cases.len());
        for ((line, expected), got) in cases.iter().zip(&lines) {
            assert!(
                contains(got, expected),
                "{line}\n answered {got}\n expected {expected}"
            );
        }
    }

    #[test]
    fn a_save_of_one_key_keeps_every_other_byte() {
        let written = applied(
            Some(COMMENTED),
            json!([{ "key": "contrast", "value": 1.4 }]),
        );
        assert_eq!(
            written,
            COMMENTED.replace("contrast = 1.1", "contrast = 1.4")
        );
        // The value's own trailing comment stays too.
        let written = applied(
            Some(COMMENTED),
            json!([{ "key": "brightness", "value": 1 }]),
        );
        assert_eq!(
            written,
            COMMENTED.replace("brightness = 0.5", "brightness = 1")
        );
    }

    #[test]
    fn the_shipped_file_round_trips_byte_for_byte() {
        let shipped = include_str!("../../../data/config.toml");
        let values = get_values(
            shipped,
            json!(["brightness", "kelvin", "flicker", "slow-in-dark"]),
        );
        let edits: Vec<Json> = values
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| json!({ "key": key, "value": value }))
            .collect();
        assert_eq!(applied(Some(shipped), Json::Array(edits)), shipped);
    }

    #[test]
    fn a_new_key_goes_into_an_empty_or_missing_file() {
        for text in [None, Some("")] {
            let written = applied(text, json!([{ "key": "kelvin", "value": 4000 }]));
            assert_eq!(written, "kelvin = 4000\n");
        }
        let written = applied(
            Some(COMMENTED),
            json!([{ "key": "flicker", "value": "60" }]),
        );
        assert_eq!(written, format!("{COMMENTED}flicker = \"60\"\n"));
    }

    #[test]
    fn an_invalid_value_is_refused() {
        for (key, value) in [
            ("brightness", json!(3)),
            ("gamma", json!(0)),
            ("kelvin", json!(9000)),
            ("kelvin", json!(3200.5)),
            ("flicker", json!("100")),
            ("exposure", json!("sometimes")),
            ("contrast", json!("high")),
            ("slow-in-dark", json!(1)),
            ("highlights", json!(-1)),
            ("highlights", json!(0.05)),
            ("highlights", json!("sometimes")),
            ("min-size", json!("100x100")),
            ("treatment", json!("full")),
        ] {
            let answer = apply_edits(Some(COMMENTED), json!([{ "key": key, "value": value }]));
            assert_eq!(answer["error"]["code"], "value.invalid", "{key} = {value}");
            assert_eq!(answer["error"]["key"], key);
        }
        let answer = apply_edits(None, json!([{ "key": "sharpen", "value": 1 }]));
        assert_eq!(answer["error"]["code"], "key.unknown");
        let answer = apply_edits(Some("brightness = [oops"), json!([]));
        assert_eq!(answer["error"]["code"], "format.unparsable");
    }

    #[test]
    fn get_after_apply_returns_what_was_applied() {
        let edits = json!([
            { "key": "brightness", "value": -0.25 },
            { "key": "gain", "value": 4 },
            { "key": "kelvin", "value": 6000 },
            { "key": "exposure", "value": "manual" },
            { "key": "slow-in-dark", "value": false },
        ]);
        let written = applied(Some(COMMENTED), edits.clone());
        let values = get_values(
            &written,
            json!([
                "brightness",
                "gain",
                "kelvin",
                "exposure",
                "slow-in-dark",
                "contrast"
            ]),
        );
        for edit in edits.as_array().unwrap() {
            assert_eq!(values[edit["key"].as_str().unwrap()], edit["value"]);
        }
        assert_eq!(values["contrast"], json!(1.1));
        // A delete leaves the key absent.
        let written = applied(Some(&written), json!([{ "key": "gain", "delete": true }]));
        assert_eq!(get_values(&written, json!(["gain"]))["gain"], Json::Null);
    }

    /// The shipped presets, as the package installs them.
    const SHIPPED_PRESETS: [(&str, &str); 2] = [
        (
            "contrast-1.15",
            include_str!("../../../data/presets/contrast-1.15.toml"),
        ),
        (
            "faithful",
            include_str!("../../../data/presets/faithful.toml"),
        ),
    ];

    /// What the camera makes of a user file over the built-in defaults,
    /// with the shipped preset it names (on an OV08X40): the file's lines,
    /// then the preset's keys under them.
    fn effective(text: &str) -> config::Effective {
        let user = config::read_layer(Source::User, Path::new(config::FILE_NAME), text.as_bytes());
        assert!(user.warnings().next().is_none(), "{text}");
        let mut layers = vec![user];
        let found = config::preset::wanted(&layers).and_then(|wanted| {
            SHIPPED_PRESETS
                .iter()
                .find(|(name, _)| *name == wanted.name.as_str())
                .map(|(name, bytes)| {
                    let path = format!("{name}.{}", config::preset::EXTENSION);
                    config::preset::read(Source::Shipped, Path::new(&path), bytes.as_bytes())
                })
        });
        layers.extend(config::preset::layer(
            &layers,
            found.as_ref(),
            Some("ov08x40"),
        ));
        config::merge(&layers)
    }

    #[test]
    fn a_preset_round_trips() {
        for name in ["contrast-1.15", "faithful", "none", "bureau"] {
            let written = applied(None, json!([{ "key": "preset", "value": name }]));
            assert_eq!(written, format!("preset = \"{name}\"\n"));
            assert_eq!(
                get_values(&written, json!(["preset"]))["preset"],
                json!(name)
            );
            // The same value written again changes no byte.
            let again = applied(Some(&written), json!([{ "key": "preset", "value": name }]));
            assert_eq!(again, written);
        }
        // A name the reader would refuse is never written.
        for value in [
            json!("Bureau"),
            json!(""),
            json!("-dark"),
            json!("a/b"),
            json!("x".repeat(49)),
            json!(1),
        ] {
            let answer = apply_edits(
                Some(COMMENTED),
                json!([{ "key": "preset", "value": value }]),
            );
            assert_eq!(answer["error"]["code"], "value.invalid", "{value}");
            assert_eq!(answer["error"]["key"], "preset");
        }
        // A delete takes the line out: no preset, as `none`.
        let written = applied(
            Some("preset = \"contrast-1.15\"\n"),
            json!([{ "key": "preset", "delete": true }]),
        );
        assert_eq!(written, "");
        assert_eq!(effective(&written).preset(), None);
    }

    /// B.5: a slider moved after a preset is picked is its own line, which
    /// beats the preset; its reset arrow (`delete: true`) takes the line out
    /// and the preset's value applies again at the next read.
    #[test]
    fn a_deleted_slider_line_gives_back_the_preset_value() {
        let text = "# My camera.\npreset = \"contrast-1.15\"\ncontrast = 1.4   # moved\nsaturation = 1.1\n";
        let before = effective(text);
        assert_eq!(before.value(Key::Contrast).to_string(), "1.4");
        assert!(!before.from_preset(Key::Contrast));

        let written = applied(Some(text), json!([{ "key": "contrast", "delete": true }]));
        assert_eq!(
            written,
            "# My camera.\npreset = \"contrast-1.15\"\nsaturation = 1.1\n"
        );
        let values = get_values(&written, json!(["preset", "contrast", "saturation"]));
        assert_eq!(values["preset"], json!("contrast-1.15"));
        assert_eq!(values["contrast"], Json::Null);
        assert_eq!(values["saturation"], json!(1.1));

        let after = effective(&written);
        assert_eq!(after.value(Key::Contrast).to_string(), "1.15");
        assert!(after.from_preset(Key::Contrast));
        assert_eq!(
            after.preset().map(|name| name.to_string()).as_deref(),
            Some("contrast-1.15")
        );
        assert_eq!(after.value(Key::Saturation).to_string(), "1.1");

        // Without a preset, the same delete gives back the built-in value.
        let written = applied(
            Some("contrast = 1.4\n"),
            json!([{ "key": "contrast", "delete": true }]),
        );
        assert_eq!(
            effective(&written).value(Key::Contrast),
            Key::Contrast.default_value()
        );
    }

    /// B.5: picking another preset writes only the `preset` line, so a
    /// moved slider keeps its value.
    #[test]
    fn picking_another_preset_writes_only_the_preset_line() {
        let text = "# My camera.\npreset = \"contrast-1.15\"   # the P3 look\n\n# Softer.\nsaturation = 1.1\ncontrast = 1.3\n";
        let written = applied(
            Some(text),
            json!([{ "key": "preset", "value": "faithful" }]),
        );
        assert_eq!(written, text.replace("\"contrast-1.15\"", "\"faithful\""));
        let after = effective(&written);
        assert_eq!(
            after.preset().map(|name| name.to_string()).as_deref(),
            Some("faithful")
        );
        assert_eq!(after.value(Key::Matrix).to_string(), "2");
        assert!(after.from_preset(Key::Matrix));
        assert_eq!(after.value(Key::Saturation).to_string(), "1.1");
        assert_eq!(after.value(Key::Contrast).to_string(), "1.3");

        // Into a file without a preset: one line more, every other byte kept.
        let written = applied(
            Some(COMMENTED),
            json!([{ "key": "preset", "value": "contrast-1.15" }]),
        );
        assert_eq!(written, format!("{COMMENTED}preset = \"contrast-1.15\"\n"));
        // The file's own contrast line still beats the preset.
        assert_eq!(effective(&written).value(Key::Contrast).to_string(), "1.1");
    }

    #[test]
    fn hello_announces_choices() {
        let answer = answer(&request(0, "hello", json!({ "protocols": [1] })));
        let ops = answer["result"]["ops"].as_array().unwrap();
        assert!(ops.contains(&json!("choices")), "{answer}");
        assert!(ops.contains(&json!("list")), "{answer}");
    }

    /// B.7: `none`, then every preset of the three folders, the highest
    /// level winning by name, in level then name order, each with its
    /// labels and level.
    #[test]
    fn choices_list_every_preset_by_level_then_name() {
        let machine = folder(
            "choices-machine",
            &[
                (
                    "presets/natural.toml",
                    "label = \"Office\"\nlabel-fr = \"Bureau\"\ncontrast = 1.05\n",
                ),
                ("presets/zeta.toml", "label = \"Zeta\"\nsaturation = 0.9\n"),
            ],
        );
        let user = folder(
            "choices-user",
            &[
                (
                    "presets/vivid.toml",
                    "label = \"My vivid\"\nsaturation = 2\n",
                ),
                ("presets/desk.toml", "contrast = 1.2\n"),
                // Neither is a preset: a text file, a name with a capital.
                ("presets/notes.txt", "not a preset\n"),
                ("presets/Bad.toml", "contrast = 1\n"),
            ],
        );
        let mut provider = provider_over(&machine);
        let answer = choices_of(&mut provider, "preset", &user);
        let pairs: Vec<(String, String)> = [
            ("none", ""),
            ("contrast-1.15", "shipped"),
            ("contrasted", "shipped"),
            ("faithful", "shipped"),
            ("relief", "shipped"),
            ("natural", "system"),
            ("zeta", "system"),
            ("desk", "user"),
            ("vivid", "user"),
        ]
        .iter()
        .map(|(value, level)| ((*value).to_owned(), (*level).to_owned()))
        .collect();
        assert_eq!(listed(&answer), pairs);

        let choice = |value: &str| {
            answer["result"]["choices"]
                .as_array()
                .unwrap()
                .iter()
                .find(|choice| choice["value"] == value)
                .cloned()
                .unwrap()
        };
        assert_eq!(
            choice("none"),
            json!({ "value": "none", "label": "None", "labels": { "fr": "Aucun" } })
        );
        assert_eq!(
            choice("faithful"),
            json!({ "value": "faithful", "label": "Faithful", "labels": { "fr": "Fidèle" }, "level": "shipped" })
        );
        assert_eq!(choice("natural")["label"], "Office");
        assert_eq!(choice("natural")["labels"]["fr"], "Bureau");
        // No French label: the English one; no label at all: the name.
        assert_eq!(choice("vivid")["labels"]["fr"], "My vivid");
        assert_eq!(choice("desk")["label"], "desk");
    }

    #[test]
    fn choices_of_another_key_are_none() {
        let user = folder("other-key", &[]);
        let mut provider = provider();
        for key in ["brightness", "flicker", "sharpen"] {
            let answer = choices_of(&mut provider, key, &user);
            assert_eq!(answer["result"], json!({ "choices": [] }), "{key}");
        }
        let answer = provider.answer(&request(
            6,
            "choices",
            json!({ "format": FORMAT, "options": {}, "bytes": null, "configDir": user }),
        ));
        assert_eq!(answer["error"]["code"], "key.invalid");
        let answer = provider.answer(&request(
            7,
            "choices",
            json!({ "format": "yourfmt", "options": {}, "bytes": null, "key": "preset", "configDir": user }),
        ));
        assert_eq!(answer["error"]["code"], "format.unsupported");
    }

    /// B.7: `get`'s `defaults`, the value a key takes once its line is
    /// removed: the preset's, else the lower levels', else built in.
    #[test]
    fn get_gives_the_value_each_key_takes_without_its_line() {
        let mut provider = provider();
        // No file: the shipped file's values; a key the camera does not
        // read has none.
        let result = got(
            &mut provider,
            None,
            json!([
                "preset",
                "brightness",
                "contrast",
                "highlights",
                "min-size",
                "matrix",
                "kelvin",
                "absent"
            ]),
        );
        assert_eq!(result["values"]["absent"], Json::Null);
        assert_eq!(
            result["defaults"],
            json!({
                "preset": "none",
                "brightness": 0.75,
                "contrast": 1,
                "highlights": 0.5,
                "min-size": "1280x720",
                "matrix": 0,
                "kelvin": 5000,
            })
        );
        // Under a preset: its values for its keys, the shipped file's for
        // the others; the file's own lines do not count for themselves.
        let text = "preset = \"vivid\"\nsaturation = 1.1\ncontrast = 1.4\nbrightness = 0.5\n";
        let result = got(
            &mut provider,
            Some(text),
            json!(["saturation", "contrast", "matrix", "brightness", "preset"]),
        );
        assert_eq!(
            result["values"],
            json!({ "saturation": 1.1, "contrast": 1.4, "matrix": null, "brightness": 0.5, "preset": "vivid" })
        );
        assert_eq!(
            result["defaults"],
            json!({ "saturation": 1.3, "contrast": 1, "matrix": 1, "brightness": 0.75, "preset": "none" })
        );
        // Relief's own values, as its file sets them.
        let defaults = defaults_of(
            &mut provider,
            Some("preset = \"relief\"\n"),
            json!([
                "temporal-strength",
                "denoise",
                "sharpness",
                "reduction",
                "highlights",
                "flicker",
                "min-size"
            ]),
        );
        assert_eq!(
            defaults,
            json!({
                "temporal-strength": 0.57,
                "denoise": 0,
                "sharpness": 1,
                "reduction": "block4",
                "highlights": 1,
                "flicker": "50",
                "min-size": "1280x720",
            })
        );
    }

    /// A `served` file of the test's own, written as the daemon writes it,
    /// and a `/proc` holding the pid 4242: a provider over the package's
    /// files that reads it.
    fn served_over(name: &str, machine: &Path, text: &str) -> (Provider, PathBuf) {
        let dir = folder(name, &[("served", text), ("proc/4242/alive", "")]);
        let provider = provider_over(machine).with_served(dir.join("served"), dir.join("proc"));
        (provider, dir)
    }

    /// The text of a `served` file of a daemon that runs (pid 4242).
    fn served_text(serves: bool, sensor: Option<&str>) -> String {
        let mut text = format!("serves={}\nreason=ok\n", if serves { "yes" } else { "no" });
        if let Some(sensor) = sensor {
            text.push_str(&format!("sensor={sensor}\n"));
        }
        text.push_str("defaults=sensor\npid=4242\n");
        text
    }

    /// The keys of the OV02E10's file, as `defaults` gives them.
    fn ov02e10_defaults() -> Json {
        json!({
            "temporal-strength": 1.7,
            "gamma": 2.7,
            "contrast": 1.2,
            "brightness": 0.65,
            "saturation": 1.4,
            "vibrance": 0.55,
            "temperature": -0.2,
            "tint": 0.05,
            "temporal": true,
            "digital-gain": "sensor",
            "treatment": "balanced",
            "site-pattern": true,
            "preset": "none",
            "awb-clip": true,
        })
    }

    fn all_keys_of(defaults: &Json) -> Json {
        Json::Array(
            defaults
                .as_object()
                .unwrap()
                .keys()
                .map(|key| json!(key))
                .collect(),
        )
    }

    #[test]
    fn get_gives_the_served_sensors_defaults_and_the_common_ones_without_a_camera() {
        let machine = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        ));
        let keys = all_keys_of(&ov02e10_defaults());
        let text = served_text(true, Some("ov02e10"));
        let (mut provider, _dir) = served_over("served-sensor", &machine, &text);
        // The OV02E10 is served: its file's values.
        assert_eq!(
            defaults_of(&mut provider, None, keys.clone()),
            ov02e10_defaults()
        );
        // The user's own lines do not count for themselves: the sensor's
        // value is what a deleted line gives back.
        let own = "brightness = 0.1\ngamma = 2\n";
        let defaults = defaults_of(&mut provider, Some(own), json!(["brightness", "gamma"]));
        assert_eq!(defaults, json!({ "brightness": 0.65, "gamma": 2.7 }));
        // A sensor with no file, no camera served, or no provider told:
        // the common values of the shipped file.
        let common = defaults_of(&mut self::provider(), None, keys.clone());
        assert_eq!(common["brightness"], json!(0.75));
        assert_ne!(common, ov02e10_defaults());
        let other = served_text(true, Some("ov08x40"));
        let (mut other, _dir) = served_over("served-other", &machine, &other);
        assert_eq!(defaults_of(&mut other, None, keys.clone()), common);
        let nothing = served_text(false, None);
        let (mut nothing, _dir) = served_over("served-nothing", &machine, &nothing);
        assert_eq!(defaults_of(&mut nothing, None, keys.clone()), common);
        // A daemon that serves a camera it did not read names no sensor.
        let phantom = "serves=yes\nreason=unread\ndefaults=common\npid=4242\n";
        let (mut phantom, _dir) = served_over("served-phantom", &machine, phantom);
        assert_eq!(defaults_of(&mut phantom, None, keys), common);
    }

    #[test]
    fn the_served_file_is_believed_only_while_its_daemon_runs() {
        let machine = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        ));
        let text = served_text(true, Some("ov02e10"));
        let (provider, dir) = served_over("served-dead", &machine, &text);
        let ask = |provider: &Provider| {
            defaults_of(&mut provider.clone(), None, json!(["gamma", "brightness"]))
        };
        assert_eq!(ask(&provider), json!({ "gamma": 2.7, "brightness": 0.65 }));
        // Another proc folder: no pid 4242 in it, the daemon is gone.
        let gone = folder("served-gone-proc", &[("1/x", "")]);
        let dead = provider.clone().with_served(dir.join("served"), gone);
        assert_eq!(ask(&dead), json!({ "gamma": 2.2, "brightness": 0.75 }));
        // No file, a file that is not a state, a folder in its place.
        let missing = provider
            .clone()
            .with_served(dir.join("missing"), dir.join("proc"));
        assert_eq!(ask(&missing), ask(&dead));
        let junk = folder(
            "served-junk",
            &[("served", "nothing\n"), ("proc/4242/x", "")],
        );
        let junk = provider
            .clone()
            .with_served(junk.join("served"), junk.join("proc"));
        assert_eq!(ask(&junk), ask(&dead));
        let odd = provider.clone().with_served(dir.clone(), dir.join("proc"));
        assert_eq!(ask(&odd), ask(&dead));
        // The provider of the tests never reads a session's file.
        assert_eq!(ask(&self::provider()), ask(&dead));
    }

    #[test]
    fn the_served_sensor_is_asked_at_each_request_and_ranks_under_the_computer() {
        let machine = folder("served-computer", &[("config.toml", "contrast = 1.05\n")]);
        let text = served_text(true, Some("ov02e10"));
        let (mut provider, dir) = served_over("served-moves", &machine, &text);
        let keys = json!(["contrast", "gamma"]);
        // The computer's line wins over the sensor's; the sensor's wins
        // over the shipped file for the key the computer is silent on.
        assert_eq!(
            defaults_of(&mut provider, None, keys.clone()),
            json!({ "contrast": 1.05, "gamma": 2.7 })
        );
        // The daemon serves another camera since: the next request follows.
        std::fs::write(dir.join("served"), served_text(true, Some("ov08x40"))).unwrap();
        assert_eq!(
            defaults_of(&mut provider, None, keys.clone()),
            json!({ "contrast": 1.05, "gamma": 2.2 })
        );
        std::fs::write(dir.join("served"), served_text(true, Some("ov02e10"))).unwrap();
        assert_eq!(
            defaults_of(&mut provider, None, keys),
            json!({ "contrast": 1.05, "gamma": 2.7 })
        );
        // Only `defaults` moves: `values` are the file's, as ever; `list`
        // and `apply` do not depend on the camera.
        let result = got(&mut provider, Some("gamma = 2\n"), json!(["gamma"]));
        assert_eq!(result["values"], json!({ "gamma": 2 }));
        let plain = self::provider();
        let edits = json!([{ "key": "gamma", "value": 2.2 }]);
        assert_eq!(
            apply_with(&mut provider.clone(), Some("gamma = 2\n"), edits.clone()),
            apply_with(&mut plain.clone(), Some("gamma = 2\n"), edits)
        );
    }

    #[test]
    fn a_sensor_level_never_names_a_preset_choice() {
        // `choices` is the one place `level_name` feeds; a sensor served
        // changes none of it.
        let text = served_text(true, Some("ov02e10"));
        let machine = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        ));
        let (mut served, _dir) = served_over("served-choices", &machine, &text);
        let config = folder("served-choices-config", &[]);
        let with = listed(&choices_of(&mut served, "preset", &config));
        let without = listed(&choices_of(&mut self::provider(), "preset", &config));
        assert_eq!(with, without);
        assert!(with.iter().all(|(_, level)| level != "sensor"));
        assert_eq!(level_name(Source::Sensor), "sensor");
    }

    /// B.5 through `defaults`: the computer's file and preset rank under
    /// the user's lines and over the shipped file.
    #[test]
    fn the_computer_level_counts_under_the_users() {
        let machine = folder(
            "computer",
            &[("config.toml", "preset = \"natural\"\ncontrast = 1.05\n")],
        );
        let mut provider = provider_over(&machine);
        let defaults = defaults_of(
            &mut provider,
            Some("saturation = 1.5\n"),
            json!(["preset", "contrast", "matrix", "saturation"]),
        );
        // The computer's own contrast line beats the preset it picks.
        assert_eq!(
            defaults,
            json!({ "preset": "natural", "contrast": 1.05, "matrix": 1, "saturation": 1 })
        );
        // The user's preset beats the computer's lines.
        let defaults = defaults_of(
            &mut provider,
            Some("preset = \"vivid\"\n"),
            json!(["preset", "contrast", "saturation"]),
        );
        assert_eq!(
            defaults,
            json!({ "preset": "natural", "contrast": 1, "saturation": 1.3 })
        );
    }

    #[test]
    fn a_user_preset_beats_a_shipped_one() {
        let user = folder(
            "user-preset",
            &[
                (
                    "presets/vivid.toml",
                    "label = \"My vivid\"\nsaturation = 2\n",
                ),
                ("presets/desk.toml", "contrast = 1.2\n"),
            ],
        );
        let text = "preset = \"vivid\"\n";
        let mut provider = provider();
        // Before Settings names the user's folder, the shipped vivid.
        assert_eq!(
            defaults_of(&mut provider, Some(text), json!(["saturation"])),
            json!({ "saturation": 1.3 })
        );
        let answer = choices_of(&mut provider, "preset", &user);
        assert!(listed(&answer).contains(&("vivid".to_owned(), "user".to_owned())));
        assert!(!listed(&answer).contains(&("vivid".to_owned(), "shipped".to_owned())));
        // The same run then reads the user's folder: the user's vivid, whole
        // (its file replaces the shipped one, it does not merge with it).
        assert_eq!(
            defaults_of(
                &mut provider,
                Some(text),
                json!(["saturation", "contrast", "matrix"])
            ),
            json!({ "saturation": 2, "contrast": 1, "matrix": 0 })
        );

        // A preset only the user has, in a run that does not know the
        // folder: no guess but the preset's own default.
        let mut fresh = provider_over(&user.join("no-computer-folder"));
        assert_eq!(
            defaults_of(
                &mut fresh,
                Some("preset = \"desk\"\n"),
                json!(["contrast", "preset"])
            ),
            json!({ "preset": "none" })
        );
        // A get that names the folder itself.
        let answer = fresh.answer(&request(
            8,
            "get",
            json!({
                "format": FORMAT,
                "options": {},
                "bytes": bytes_of(Some("preset = \"desk\"\n")),
                "keys": ["contrast"],
                "configDir": user,
            }),
        ));
        assert_eq!(answer["result"]["defaults"], json!({ "contrast": 1.2 }));
    }

    /// A user preset picked, a slider moved over it, its arrow, then the
    /// preset taken out: what the page shows at each step.
    #[test]
    fn a_picked_preset_round_trips_and_delete_gives_back_the_lower_levels() {
        let user = folder("round-trip", &[("presets/desk.toml", "contrast = 1.2\n")]);
        let mut provider = provider();
        let answer = choices_of(&mut provider, "preset", &user);
        assert!(listed(&answer).contains(&("desk".to_owned(), "user".to_owned())));

        let written = applied_with(
            &mut provider,
            None,
            json!([{ "key": "preset", "value": "desk" }]),
        );
        assert_eq!(written, "preset = \"desk\"\n");
        let result = got(&mut provider, Some(&written), json!(["preset", "contrast"]));
        assert_eq!(
            result["values"],
            json!({ "preset": "desk", "contrast": null })
        );
        assert_eq!(
            result["defaults"],
            json!({ "preset": "none", "contrast": 1.2 })
        );

        let moved = applied_with(
            &mut provider,
            Some(&written),
            json!([{ "key": "contrast", "value": 1.4 }]),
        );
        let result = got(&mut provider, Some(&moved), json!(["contrast"]));
        assert_eq!(result["values"], json!({ "contrast": 1.4 }));
        // The arrow names the preset's value.
        assert_eq!(result["defaults"], json!({ "contrast": 1.2 }));

        let back = applied_with(
            &mut provider,
            Some(&moved),
            json!([{ "key": "contrast", "delete": true }]),
        );
        assert_eq!(back, written);
        let none = applied_with(
            &mut provider,
            Some(&back),
            json!([{ "key": "preset", "delete": true }]),
        );
        assert_eq!(none, "");
        let result = got(&mut provider, Some(&none), json!(["preset", "contrast"]));
        assert_eq!(
            result["values"],
            json!({ "preset": null, "contrast": null })
        );
        assert_eq!(
            result["defaults"],
            json!({ "preset": "none", "contrast": 1 })
        );
    }

    /// The page's slider stops `highlights` at 0 for "off", and reads the
    /// old `denoise` and `sharpness` booleans as the reader does.
    #[test]
    fn highlights_off_and_old_booleans_read_as_the_page_does() {
        let written = applied(None, json!([{ "key": "highlights", "value": 0 }]));
        assert_eq!(written, "highlights = \"off\"\n");
        assert_eq!(
            get_values(&written, json!(["highlights"]))["highlights"],
            json!(0)
        );
        let written = applied(
            Some(&written),
            json!([{ "key": "highlights", "value": 0.5 }]),
        );
        assert_eq!(written, "highlights = 0.5\n");
        assert_eq!(
            get_values(
                "denoise = true\nsharpness = false\n",
                json!(["denoise", "sharpness"])
            ),
            json!({ "denoise": 1, "sharpness": 0 })
        );
        // A lower level's "off" is a default of 0 too.
        let machine = folder("highlights", &[("config.toml", "highlights = \"off\"\n")]);
        assert_eq!(
            defaults_of(&mut provider_over(&machine), None, json!(["highlights"])),
            json!({ "highlights": 0 })
        );
    }

    /// What `list` names for `text`, in order.
    fn listed_keys(provider: &mut Provider, text: Option<&str>) -> Vec<String> {
        let answer = provider.answer(&request(
            2,
            "list",
            json!({ "format": FORMAT, "options": {}, "bytes": bytes_of(text) }),
        ));
        answer["result"]["keys"]
            .as_array()
            .expect("a list result")
            .iter()
            .map(|key| key.as_str().unwrap().to_owned())
            .collect()
    }

    /// Every key of the reader, in its order.
    fn reader_keys() -> Vec<String> {
        Key::ALL.iter().map(|key| key.name().to_owned()).collect()
    }

    /// Whether the file `text` holds `name`, as a value or as a table.
    fn holds(text: &str, name: &str) -> bool {
        text.parse::<DocumentMut>().unwrap().get(name).is_some()
    }

    /// No file and an empty one hold no key: every key of the reader is
    /// listed, once, in the reader's order.
    #[test]
    fn list_names_every_reader_key_for_a_missing_or_empty_file() {
        for text in [None, Some("")] {
            let keys = listed_keys(&mut provider(), text);
            assert_eq!(keys.len(), Key::ALL.len(), "{text:?}");
            let set: BTreeSet<String> = keys.iter().cloned().collect();
            let all: BTreeSet<String> = reader_keys().into_iter().collect();
            assert_eq!(set, all, "{text:?}");
            assert_eq!(keys, reader_keys(), "{text:?}");
        }
    }

    /// The file's keys first, in its order; then the others, in the reader's.
    #[test]
    fn list_gives_the_files_keys_then_the_other_reader_keys() {
        let file = ["brightness", "contrast", "white-balance", "kelvin"];
        let keys = listed_keys(&mut provider(), Some(COMMENTED));
        let mut expected: Vec<String> = file.iter().map(|name| (*name).to_owned()).collect();
        expected.extend(
            reader_keys()
                .into_iter()
                .filter(|name| !file.contains(&name.as_str())),
        );
        assert_eq!(keys, expected);
        assert_eq!(keys.len(), Key::ALL.len());
        // The file's order is kept, not the reader's: `kelvin` is listed
        // before `brightness` here.
        let keys = listed_keys(&mut provider(), Some("kelvin = 3200\nbrightness = 0.5\n"));
        assert_eq!(keys[..2].to_vec(), ["kelvin", "brightness"]);
        assert_eq!(keys[2], "preset");
    }

    /// A key the reader does not know stays listed, once, where the file
    /// puts it, and costs no duplicate.
    #[test]
    fn list_keeps_a_key_the_reader_does_not_know_once_in_place() {
        let text = "kelvin = 3200\nexposure-bias = 1\nbrightness = 0.5\nlook = \"x\"\n";
        let keys = listed_keys(&mut provider(), Some(text));
        let file = ["kelvin", "exposure-bias", "brightness", "look"];
        assert_eq!(keys[..4].to_vec(), file);
        let mut expected: Vec<String> = file.iter().map(|name| (*name).to_owned()).collect();
        expected.extend(
            reader_keys()
                .into_iter()
                .filter(|name| name != "kelvin" && name != "brightness"),
        );
        assert_eq!(keys, expected);
        assert_eq!(keys.len(), Key::ALL.len() + 2);
        let set: BTreeSet<&String> = keys.iter().collect();
        assert_eq!(set.len(), keys.len());
    }

    /// A key of the reader that is a table in the file is not a value, yet
    /// is announced once.
    #[test]
    fn list_names_a_key_that_is_a_table_once() {
        let text = "contrast = 1.1\n\n[brightness]\nextra = 1\n";
        let keys = listed_keys(&mut provider(), Some(text));
        assert_eq!(keys[0], "contrast");
        assert_eq!(keys.iter().filter(|key| *key == "brightness").count(), 1);
        assert_eq!(keys.len(), Key::ALL.len());
        assert!(!keys.iter().any(|key| key == "extra"));
    }

    /// A file that holds every key of the reader (written here in the
    /// reverse of its order, any value: `list` only reads the file's
    /// names): one listing each, in the file's order.
    #[test]
    fn list_of_a_file_with_every_reader_key_names_each_once() {
        let mut names = reader_keys();
        names.reverse();
        let text: String = names.iter().map(|name| format!("{name} = 1\n")).collect();
        let keys = listed_keys(&mut provider(), Some(&text));
        assert_eq!(keys.len(), Key::ALL.len());
        let set: BTreeSet<&String> = keys.iter().collect();
        assert_eq!(set.len(), Key::ALL.len());
        assert_eq!(keys, names);
    }

    /// On an empty file, one `get` of every listed key reads `null` for
    /// each and gives each a default.
    #[test]
    fn get_of_every_listed_key_of_an_empty_file_reads_null_with_defaults() {
        let mut provider = provider();
        let keys = listed_keys(&mut provider, Some(""));
        let result = got(&mut provider, Some(""), json!(keys));
        let values = result["values"].as_object().unwrap();
        assert_eq!(values.len(), Key::ALL.len());
        for name in reader_keys() {
            assert_eq!(values.get(&name), Some(&Json::Null), "{name}");
        }
        let defaults = result["defaults"].as_object().unwrap();
        assert_eq!(defaults.len(), Key::ALL.len());
        for name in reader_keys() {
            assert!(defaults.contains_key(&name), "{name}");
        }
    }

    /// Deleting a listed key the file lacks is no error and no change.
    #[test]
    fn deleting_a_listed_key_the_file_lacks_changes_no_byte() {
        for text in [None, Some(COMMENTED)] {
            let mut absent = 0;
            for name in listed_keys(&mut provider(), text) {
                if text.is_some_and(|text| holds(text, &name)) {
                    continue;
                }
                absent += 1;
                let written = applied(text, json!([{ "key": name, "delete": true }]));
                assert_eq!(written, text.unwrap_or(""), "{name}");
            }
            assert!(absent > 0, "{text:?}");
        }
    }

    /// Locality: saving one key changes what `get` reads for no other
    /// listed key.
    #[test]
    fn saving_one_key_changes_no_other_listed_key() {
        let keys = listed_keys(&mut provider(), Some(COMMENTED));
        let written = applied(
            Some(COMMENTED),
            json!([{ "key": "brightness", "value": 0.25 }]),
        );
        assert_ne!(written, COMMENTED);
        assert_eq!(
            get_values(&written, json!(["brightness"]))["brightness"],
            json!(0.25)
        );
        let others: Vec<&String> = keys
            .iter()
            .filter(|key| key.as_str() != "brightness")
            .collect();
        assert_eq!(others.len(), Key::ALL.len() - 1);
        assert_eq!(
            get_values(COMMENTED, json!(others)),
            get_values(&written, json!(others))
        );
    }

    /// `list` announces no state key: each name is the reader's or the
    /// file's own.
    #[test]
    fn list_names_no_state_key_and_only_known_or_file_keys() {
        let unknown = "kelvin = 3200\nexposure-bias = 1\nlook = \"x\"\n";
        for text in [None, Some(""), Some(COMMENTED), Some(unknown)] {
            for name in listed_keys(&mut provider(), text) {
                assert!(!name.starts_with("state-"), "{name}");
                assert!(
                    Key::from_name(&name).is_some() || text.is_some_and(|t| holds(t, &name)),
                    "{name}"
                );
            }
        }
    }

    /// What `get` answers for the state keys alone, from `provider`.
    fn states_of(provider: &mut Provider) -> Json {
        got(provider, None, json!(STATE_KEYS))["values"].clone()
    }

    /// The six state keys' words in the order of [`STATE_KEYS`].
    fn state_words(values: &Json) -> Vec<&str> {
        STATE_KEYS
            .iter()
            .map(|key| values[*key].as_str().unwrap_or("<not text>"))
            .collect()
    }

    /// The state keys and the words each may answer are one table; every
    /// answer, whatever the file, is a word of its set.
    #[test]
    fn the_state_keys_and_their_words_are_one_closed_table() {
        let names: Vec<&str> = STATE_VALUES.iter().map(|(key, _)| *key).collect();
        assert_eq!(names, STATE_KEYS);
        for (key, words) in STATE_VALUES {
            assert!(key.starts_with("state-"), "{key}");
            assert!(Key::from_name(key).is_none(), "{key} is a reader key");
            let once: BTreeSet<&&str> = words.iter().collect();
            assert_eq!(once.len(), words.len(), "{key}: a word twice");
        }
        // Every reason the daemon writes is a word of `state-reason`.
        let reasons = STATE_VALUES[0].1;
        for reason in served_state::Reason::ALL {
            assert!(reasons.contains(&reason.word()), "{}", reason.word());
        }
        assert!(reasons.contains(&"no-daemon") && reasons.contains(&"unknown"));
        // The answers, with a daemon, without one, and with no place to look.
        let text = "serves=yes\nreason=ok\nsensor=ov02e10\ncolour=free\nquad=yes\n\
                    defaults=sensor\ndigital=no\nclamp=yes\npid=4242\n";
        let machine = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        ));
        let (mut live, dir) = served_over("state-table", &machine, text);
        let gone = folder("state-table-gone", &[("1/x", "")]);
        let mut dead = live.clone().with_served(dir.join("served"), gone);
        for provider in [&mut live, &mut dead, &mut self::provider()] {
            let values = states_of(provider);
            for (key, words) in STATE_VALUES {
                let answer = values[key].as_str().unwrap_or("<not text>");
                assert!(words.contains(&answer), "{key} answered {answer:?}");
            }
        }
    }

    /// A daemon that runs and serves a camera: each key says what the file
    /// says, and a reason is the daemon's word when no camera is served.
    #[test]
    fn get_gives_the_state_keys_from_a_live_served_file() {
        let machine = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        ));
        let text = "serves=yes\nreason=ok\nsensor=ov02e10\ncolour=free\nquad=yes\n\
                    defaults=sensor\ndigital=no\nclamp=yes\npid=4242\n";
        let (mut provider, dir) = served_over("state-live", &machine, text);
        assert_eq!(
            state_words(&states_of(&mut provider)),
            ["ok", "yes", "no", "yes", "free", "sensor"]
        );
        // The other way round, and the file's own lines read as ever.
        let text = "serves=yes\nreason=ok\nsensor=ov02e10\ncolour=file\nquad=no\n\
                    defaults=common\ndigital=yes\nclamp=no\npid=4242\n";
        std::fs::write(dir.join("served"), text).unwrap();
        let both = got(
            &mut provider,
            Some("brightness = 0.5\n"),
            json!(["brightness", "state-quad", "state-reason"]),
        );
        assert_eq!(
            both["values"],
            json!({ "brightness": 0.5, "state-quad": "no", "state-reason": "ok" })
        );
        // A state key has no default of its own.
        assert!(both["defaults"].get("state-quad").is_none(), "{both}");
        assert_eq!(
            state_words(&states_of(&mut provider)),
            ["ok", "no", "yes", "no", "file", "common"]
        );
        // No camera served: the daemon's word, whichever it is.
        for reason in served_state::Reason::ALL {
            let text = format!(
                "serves=no\nreason={}\ndefaults=common\npid=4242\n",
                reason.word()
            );
            std::fs::write(dir.join("served"), text).unwrap();
            let values = states_of(&mut provider);
            assert_eq!(values["state-reason"], json!(reason.word()));
            assert_eq!(values["state-colour"], json!("unknown"));
        }
        // It follows the daemon at each request, as the sensor does.
        let again = "serves=yes\nreason=ok\nsensor=ov02e10\ncolour=free\nquad=yes\n\
                     defaults=sensor\npid=4242\n";
        std::fs::write(dir.join("served"), again).unwrap();
        assert_eq!(states_of(&mut provider)["state-quad"], json!("yes"));
    }

    /// No daemon (no file, a file that is not a state, a daemon that is
    /// gone) reads `no-daemon` and `unknown`, `common` for the defaults; a
    /// provider with no place to look reads the reason `unknown`.
    #[test]
    fn a_dead_or_missing_served_file_gives_no_daemon_and_unknown() {
        let machine = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        ));
        let text = served_text(true, Some("ov02e10"));
        let (provider, dir) = served_over("state-dead", &machine, &text);
        let none = [
            "no-daemon",
            "unknown",
            "unknown",
            "unknown",
            "unknown",
            "common",
        ];
        // The daemon is gone: no pid 4242 in this proc folder.
        let gone = folder("state-dead-proc", &[("1/x", "")]);
        let dead = provider.clone().with_served(dir.join("served"), gone);
        assert_eq!(state_words(&states_of(&mut dead.clone())), none);
        // No file, a file that is not a state, a folder in its place.
        let missing = provider
            .clone()
            .with_served(dir.join("missing"), dir.join("proc"));
        assert_eq!(state_words(&states_of(&mut missing.clone())), none);
        let junk = folder(
            "state-junk",
            &[("served", "nothing\n"), ("proc/4242/x", "")],
        );
        let junk = provider
            .clone()
            .with_served(junk.join("served"), junk.join("proc"));
        assert_eq!(state_words(&states_of(&mut junk.clone())), none);
        let odd = provider.clone().with_served(dir.clone(), dir.join("proc"));
        assert_eq!(state_words(&states_of(&mut odd.clone())), none);
        // The provider of the tests never reads a session's file: it knows
        // nothing of the daemon, which is not the same as no daemon.
        assert_eq!(
            state_words(&states_of(&mut self::provider())),
            ["unknown", "unknown", "unknown", "unknown", "unknown", "common"]
        );
    }

    /// The OV08X40's phantom: a camera listed with no graph read says
    /// `serves=yes` and a reason that is not `ok`. The page has nothing to
    /// say of a camera that is served, so the reason reads `ok`.
    #[test]
    fn a_camera_listed_with_an_unread_graph_reads_as_ok() {
        let machine = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        ));
        for reason in served_state::Reason::ALL {
            let text = format!(
                "serves=yes\nreason={}\ndefaults=common\npid=4242\n",
                reason.word()
            );
            let (mut provider, _dir) = served_over("state-phantom", &machine, &text);
            let values = states_of(&mut provider);
            assert_eq!(values["state-reason"], json!("ok"), "{}", reason.word());
            // No sensor was read: nothing else is known.
            assert_eq!(
                state_words(&values),
                ["ok", "unknown", "unknown", "unknown", "unknown", "common"]
            );
        }
    }

    /// An older file (no `quad`, `digital` or `clamp`) and a value this
    /// version does not know read as `unknown`, the file kept.
    #[test]
    fn a_served_file_without_quad_digital_or_clamp_reads_unknown() {
        let machine = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        ));
        let older = "serves=yes\nreason=ok\nsensor=ov02e10\ncolour=file\n\
                     defaults=sensor\npid=4242\n";
        let (mut provider, dir) = served_over("state-older", &machine, older);
        assert_eq!(
            state_words(&states_of(&mut provider)),
            ["ok", "unknown", "unknown", "unknown", "file", "sensor"]
        );
        let odd = "serves=yes\nreason=ok\nsensor=ov02e10\ncolour=file\nquad=maybe\n\
                   defaults=sensor\ndigital=2\nclamp=\npid=4242\n";
        std::fs::write(dir.join("served"), odd).unwrap();
        assert_eq!(
            state_words(&states_of(&mut provider)),
            ["ok", "unknown", "unknown", "unknown", "file", "sensor"]
        );
    }

    /// A name that looks like a state key and is not one of the six is no
    /// state: it reads `null` as any key the file lacks.
    #[test]
    fn an_unknown_state_key_reads_null() {
        let machine = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        ));
        let (mut provider, _dir) = served_over("state-unknown", &machine, &served_text(true, None));
        let values = got(
            &mut provider,
            None,
            json!(["state-serves", "state-light", "state-", "state"]),
        )["values"]
            .clone();
        assert_eq!(
            values,
            json!({ "state-serves": null, "state-light": null, "state-": null, "state": null })
        );
    }

    /// A state key is the daemon's to say: `apply` refuses it, set or
    /// deleted, as any key the camera does not read.
    #[test]
    fn apply_refuses_a_state_key() {
        for key in STATE_KEYS {
            for edit in [
                json!({ "key": key, "value": "yes" }),
                json!({ "key": key, "delete": true }),
            ] {
                let answer = apply_edits(Some("brightness = 0.5\n"), json!([edit]));
                assert_eq!(answer["error"]["code"], json!("key.unknown"), "{key}");
                assert_eq!(answer["error"]["key"], json!(key), "{key}");
            }
        }
    }

    /// The requests Settings sends for a save, in its order: one `list`,
    /// one `get` of every key listed, then one `apply` of `edits` alone.
    /// Gives the file `apply` renders and `get`'s result.
    fn settings_save(text: Option<&str>, edits: Json) -> (String, Json) {
        let mut provider = provider();
        let keys = listed_keys(&mut provider, text);
        let read = got(&mut provider, text, json!(keys));
        let written = applied_with(&mut provider, text, edits);
        (written, read)
    }

    /// The names a file holds at its top level.
    fn file_keys(text: &str) -> BTreeSet<String> {
        text.parse::<DocumentMut>()
            .unwrap()
            .iter()
            .map(|(key, _)| key.to_owned())
            .collect()
    }

    fn key_set(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| (*name).to_owned()).collect()
    }

    /// A save writes only the key sent: on a missing file, one key leaves a
    /// file of that key alone, though `get` read a default for each of the
    /// others. Were `apply` to write one more key, the key set would differ.
    #[test]
    fn saving_one_key_of_a_missing_file_writes_only_that_key() {
        let edits = json!([{ "key": "brightness", "value": 1.25 }]);
        let (written, read) = settings_save(None, edits);
        // The test means something only if `get` read defaults to write.
        let values = read["values"].as_object().unwrap();
        assert_eq!(values.len(), Key::ALL.len());
        assert!(values.values().all(Json::is_null));
        let defaults = read["defaults"].as_object().unwrap();
        assert_eq!(defaults.len(), Key::ALL.len());
        assert_ne!(defaults["brightness"], json!(1.25));
        assert_eq!(file_keys(&written), key_set(&["brightness"]));
        assert_eq!(
            get_values(&written, json!(["brightness"]))["brightness"],
            json!(1.25)
        );
        for name in defaults.keys() {
            if name != "brightness" {
                assert!(!holds(&written, name), "{name}");
            }
        }
    }

    /// On a file of a comment and two keys, a save of a third key adds it
    /// alone, after the original bytes (`apply` appends a new key and edits
    /// no other line); a save of one of the two leaves the other line and
    /// the comments as they were (the saved key keeps its own trailing
    /// comment).
    #[test]
    fn saving_one_key_of_a_file_of_two_keys_writes_only_that_key() {
        let file =
            "# My camera.\n\ncontrast = 1.1   # punchier\n# Less colour.\nsaturation = 0.8\n";
        let edits = json!([{ "key": "brightness", "value": 1.25 }]);
        let (written, read) = settings_save(Some(file), edits);
        let values = read["values"].as_object().unwrap();
        assert_eq!(values.len(), Key::ALL.len());
        assert_eq!(values["contrast"], json!(1.1));
        assert_eq!(values["saturation"], json!(0.8));
        assert_eq!(values["brightness"], Json::Null);
        assert_eq!(
            file_keys(&written),
            key_set(&["contrast", "saturation", "brightness"])
        );
        assert_eq!(written, format!("{file}brightness = 1.25\n"));
        assert_eq!(
            get_values(&written, json!(["brightness"]))["brightness"],
            json!(1.25)
        );

        let edits = json!([{ "key": "contrast", "value": 1.5 }]);
        let (written, _) = settings_save(Some(file), edits);
        assert_eq!(file_keys(&written), key_set(&["contrast", "saturation"]));
        assert_eq!(written, file.replace("contrast = 1.1", "contrast = 1.5"));
        assert!(written.contains("# Less colour.\nsaturation = 0.8\n"));
        assert!(written.starts_with("# My camera.\n\ncontrast = 1.5   # punchier\n"));
    }

    /// Back to the default: deleting the only key of a file leaves a file of
    /// no key, so no default `get` reads is written in its place.
    #[test]
    fn deleting_the_only_key_of_a_file_leaves_no_key() {
        let edits = json!([{ "key": "brightness", "value": 1.25 }]);
        let (saved, _) = settings_save(None, edits);
        assert_eq!(file_keys(&saved), key_set(&["brightness"]));
        let edits = json!([{ "key": "brightness", "delete": true }]);
        let (written, read) = settings_save(Some(&saved), edits);
        assert_eq!(read["values"]["brightness"], json!(1.25));
        assert_eq!(file_keys(&written), key_set(&[]));
    }

    // The sensor calibration format (`hyprnux-camera-sensor-toml`).

    fn sensor_got(provider: &mut Provider, text: Option<&str>, keys: Json) -> Json {
        provider.answer(&request(
            6,
            "get",
            json!({ "format": SENSOR_FORMAT, "options": {}, "bytes": bytes_of(text), "keys": keys }),
        ))["result"]
            .clone()
    }

    fn sensor_apply(text: Option<&str>, edits: Json) -> Json {
        provider().answer(&request(
            7,
            "apply",
            json!({ "format": SENSOR_FORMAT, "options": {}, "bytes": bytes_of(text), "edits": edits }),
        ))
    }

    /// The file an apply of the sensor format wrote.
    fn sensor_applied(text: Option<&str>, edits: Json) -> String {
        let answer = sensor_apply(text, edits);
        let bytes = answer["result"]["bytes"].as_str().expect("an apply result");
        String::from_utf8(base64_decode(bytes).unwrap()).unwrap()
    }

    /// `(code, key)` of the error an apply of the sensor format answered.
    fn sensor_refused(text: Option<&str>, edits: Json) -> (String, Option<String>) {
        let answer = sensor_apply(text, edits);
        let error = &answer["error"];
        (
            error["code"].as_str().expect("an error answer").to_owned(),
            error["key"].as_str().map(str::to_owned),
        )
    }

    fn sensor_values(text: &str, keys: Json) -> Json {
        sensor_got(&mut provider(), Some(text), keys)["values"].clone()
    }

    /// The keys `list` gives for a sensor file's text.
    fn sensor_keys(text: Option<&str>) -> Vec<String> {
        let answer = provider().answer(&request(
            8,
            "list",
            json!({ "format": SENSOR_FORMAT, "options": {}, "bytes": bytes_of(text) }),
        ));
        answer["result"]["keys"]
            .as_array()
            .expect("a list result")
            .iter()
            .map(|key| key.as_str().unwrap().to_owned())
            .collect()
    }

    /// A user's sensor file, as a person writes one.
    const SENSOR_COMMENTED: &str =
        "# My calibration.\n\nnoise-k = 3.5   # measured\n# Dark room.\nblack-level = [60, 61, 62, 63]\n";

    #[test]
    fn the_sensor_format_is_announced_beside_the_camera_one_and_others_are_refused() {
        let hello = answer(&request(1, "hello", json!({ "protocols": [1] })));
        let expected = json!({ "result": {
            "formats": [FORMAT, SENSOR_FORMAT],
            "ops": ["accepts", "get", "list", "apply", "choices"],
        } });
        assert!(contains(&hello, &expected), "{hello}");
        let other = provider().answer(&request(
            2,
            "get",
            json!({ "format": "other-toml", "bytes": null, "keys": [] }),
        ));
        assert_eq!(other["error"]["code"], json!("format.unsupported"));
        // Each format has its own keys: the camera's reader knows no `noise-k`.
        let sensor = sensor_got(&mut provider(), None, json!(["noise-k"]));
        assert_eq!(sensor["values"]["noise-k"], Json::Null);
        assert_eq!(sensor["defaults"]["noise-k"], json!("2.93"));
        let camera = got(&mut provider(), None, json!(["noise-k"]));
        assert_eq!(camera["defaults"].get("noise-k"), None);
        // Text that is not TOML is not accepted; a file that is, is. No choice.
        let accepts = |text: &str| {
            provider().answer(&request(
                3,
                "accepts",
                json!({ "format": SENSOR_FORMAT, "options": {}, "bytes": bytes_of(Some(text)) }),
            ))["result"]["ok"]
                .clone()
        };
        assert_eq!(accepts("noise-k = 3.5\n"), json!(true));
        assert_eq!(accepts("noise-k = [\n"), json!(false));
        let choices = provider().answer(&request(
            4,
            "choices",
            json!({ "format": SENSOR_FORMAT, "options": {}, "bytes": null, "key": "preset" }),
        ));
        assert_eq!(choices["result"], json!({ "choices": [] }));
    }

    /// `get` says the file's own text of a key, the value in force without
    /// that line, and the level that gives the value now: the user's, then the
    /// computer's, then the package's; `none` where no level gives one.
    #[test]
    fn the_sensor_get_gives_the_values_with_their_sources() {
        let computer = folder(
            "sensor-levels",
            &[(
                "sensors/ov08x40.toml",
                "noise-k = 4.5\nblack-level = [60, 61, 62, 63]\n",
            )],
        );
        let user = "# mine\nccm-2700 = [1, 0, 0, 0, 1, 0, 0, 0, 1]   # flat\nnoise-k = 3.5\n\
                    shading-strength = 0.5\n";
        let keys = json!([
            "ccm-2700",
            "ccm-2900",
            "noise-k",
            "noise-read",
            "black-level",
            "shading-strength",
            "shading-red",
            "locus-2850",
            "source-ccm-2700",
            "source-ccm-2900",
            "source-noise-k",
            "source-noise-read",
            "source-black-level",
            "source-shading-strength",
            "source-shading-red",
            "source-locus-2850",
        ]);
        let read = sensor_got(&mut provider_over(&computer), Some(user), keys);
        // The file's own values, as one line, without the comment after them.
        assert_eq!(
            read["values"],
            json!({
                "ccm-2700": "1, 0, 0, 0, 1, 0, 0, 0, 1",
                "ccm-2900": null,
                "noise-k": "3.5",
                "noise-read": null,
                "black-level": null,
                "shading-strength": "0.5",
                "shading-red": null,
                "locus-2850": null,
                "source-ccm-2700": "user",
                "source-ccm-2900": "package",
                "source-noise-k": "user",
                "source-noise-read": "package",
                "source-black-level": "computer",
                "source-shading-strength": "user",
                "source-shading-red": "none",
                "source-locus-2850": "none",
            })
        );
        // What each key takes once its line is out: the level below's value;
        // nothing where no level has one, and nothing for a source key.
        assert_eq!(
            read["defaults"],
            json!({
                "ccm-2700": "1.3536, -0.2567, -0.0969, -0.1974, 1.3102, -0.1128, -0.1205, -0.6913, 1.8117",
                "ccm-2900": "1.363, -0.2748, -0.0882, -0.1792, 1.3188, -0.1396, -0.0829, -0.6268, 1.7096",
                "noise-k": "4.5",
                "noise-read": "13.81",
                "black-level": "60, 61, 62, 63",
            })
        );
        // Every `source-` answer is a word of the table the page names.
        for (key, word) in read["values"].as_object().unwrap() {
            if key.starts_with(SOURCE_PREFIX) {
                let word = word.as_str().unwrap();
                assert!(SOURCE_WORDS.contains(&word), "{key} answered {word:?}");
            }
        }
        // A value the camera's reader ignores gives its level up to the one
        // below, though the file still holds it.
        let ignored = sensor_got(
            &mut provider(),
            Some("noise-k = 0\n"),
            json!(["noise-k", "source-noise-k"]),
        );
        assert_eq!(ignored["values"]["noise-k"], json!("0"));
        assert_eq!(ignored["values"]["source-noise-k"], json!("package"));
        // No file at all: the package's values, the sensor file's own where
        // the package's file has none.
        let none = sensor_got(
            &mut provider(),
            None,
            json!([
                "noise-k",
                "source-noise-k",
                "source-ccm-7200",
                "source-ccm-3000"
            ]),
        );
        assert_eq!(none["values"]["noise-k"], Json::Null);
        assert_eq!(none["values"]["source-noise-k"], json!("package"));
        assert_eq!(none["values"]["source-ccm-7200"], json!("package"));
        assert_eq!(none["values"]["source-ccm-3000"], json!("none"));
    }

    #[test]
    fn the_sensor_state_key_names_the_sensor_served_while_its_daemon_runs() {
        let machine = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        ));
        let state = |provider: &mut Provider| {
            sensor_got(provider, None, json!([SENSOR_STATE_KEY]))["values"][SENSOR_STATE_KEY]
                .clone()
        };
        let text = served_text(true, Some("ov08x40"));
        let (mut live, dir) = served_over("sensor-state", &machine, &text);
        assert_eq!(state(&mut live), json!("ov08x40"));
        // Asked at each request: another camera may be served since.
        std::fs::write(dir.join("served"), served_text(true, Some("ov02e10"))).unwrap();
        assert_eq!(state(&mut live), json!("ov02e10"));
        // No camera served, or a sensor the daemon did not read: none.
        std::fs::write(dir.join("served"), served_text(false, Some("ov08x40"))).unwrap();
        assert_eq!(state(&mut live), json!("none"));
        std::fs::write(dir.join("served"), served_text(true, None)).unwrap();
        assert_eq!(state(&mut live), json!("none"));
        // A daemon that is gone, and no served file to look in.
        std::fs::write(dir.join("served"), &text).unwrap();
        let gone = folder("sensor-state-gone", &[("1/x", "")]);
        let mut dead = live.clone().with_served(dir.join("served"), gone);
        assert_eq!(state(&mut dead), json!("none"));
        assert_eq!(state(&mut provider()), json!("none"));
        // It is no line of the file, and `list` does not name it.
        let keys = sensor_keys(Some("noise-k = 3.5\n"));
        assert!(!keys.iter().any(|key| key == SENSOR_STATE_KEY), "{keys:?}");
        assert!(!keys.iter().any(|key| key.starts_with(SOURCE_PREFIX)));
        // The camera's own format does not answer it.
        let camera = got(&mut live, None, json!([SENSOR_STATE_KEY]));
        assert_eq!(camera["values"][SENSOR_STATE_KEY], Json::Null);
    }

    #[test]
    fn the_sensor_list_names_the_files_keys_then_the_fixed_ones_once_each() {
        // A temperature the page does not show, and one it does.
        let file = "ccm-3000 = [1, 0, 0, 0, 1, 0, 0, 0, 1]\nnoise-k = 3.5\n[table]\nx = 1\n";
        let keys = sensor_keys(Some(file));
        assert_eq!(keys[..2], ["ccm-3000", "noise-k"]);
        // `noise-k` once, the table is no value, the rest are the fixed names.
        assert_eq!(keys.len(), 1 + SENSOR_KEYS.len(), "{keys:?}");
        let distinct: BTreeSet<&String> = keys.iter().collect();
        assert_eq!(distinct.len(), keys.len());
        for key in SENSOR_KEYS {
            assert!(keys.iter().any(|listed| listed == key), "{key}");
            assert!(tuning::knows(key), "{key} is a key of the sensor files");
        }
        // No file: the fixed names alone.
        assert_eq!(sensor_keys(None).len(), SENSOR_KEYS.len());
    }

    /// One save changes one key: the others, the comments and the order stay,
    /// and the key reads back as the text that was set.
    #[test]
    fn a_sensor_save_sets_one_key_and_keeps_every_other_byte() {
        let written = sensor_applied(
            Some(SENSOR_COMMENTED),
            json!([{ "key": "noise-read", "value": "12.5" }]),
        );
        assert_eq!(written, format!("{SENSOR_COMMENTED}noise-read = 12.5\n"));
        // An existing value keeps its own spaces and trailing comment.
        let written = sensor_applied(
            Some(SENSOR_COMMENTED),
            json!([{ "key": "noise-k", "value": "4" }]),
        );
        assert_eq!(
            written,
            SENSOR_COMMENTED.replace("noise-k = 3.5", "noise-k = 4")
        );
        // Numbers in a row, as one text.
        let written = sensor_applied(
            Some(SENSOR_COMMENTED),
            json!([{ "key": "black-level", "value": "64, 64, 64, 64" }]),
        );
        assert_eq!(
            written,
            SENSOR_COMMENTED.replace("[60, 61, 62, 63]", "[64, 64, 64, 64]")
        );
        // On no file at all, a matrix is one line.
        let matrix = "1.35, -0.25, -0.1, -0.2, 1.3, -0.1, -0.12, -0.69, 1.81";
        let written = sensor_applied(None, json!([{ "key": "ccm-2700", "value": matrix }]));
        assert_eq!(
            written,
            "ccm-2700 = [1.35, -0.25, -0.1, -0.2, 1.3, -0.1, -0.12, -0.69, 1.81]\n"
        );
        // The round-trip laws on one save: the key reads back, every other
        // key of the file reads as it did.
        let keys = json!(sensor_keys(Some(SENSOR_COMMENTED)));
        let before = sensor_values(SENSOR_COMMENTED, keys.clone());
        let set = "1.35, -0.25, -0.1, -0.2, 1.3, -0.1, -0.12, -0.69, 1.81";
        let written = sensor_applied(
            Some(SENSOR_COMMENTED),
            json!([{ "key": "ccm-4600", "value": set }]),
        );
        let mut after = sensor_values(&written, keys);
        assert_eq!(after["ccm-4600"], json!(set));
        // Nothing else moved: with the key put back to what it was, the same.
        after["ccm-4600"] = Json::Null;
        assert_eq!(before, after);
    }

    /// What `get` reads back is exactly the text that was set, in each shape
    /// the page writes.
    #[test]
    fn a_sensor_value_reads_back_as_the_text_that_was_set() {
        for (key, text) in [
            ("noise-k", "2.930"),
            ("noise-k", "3"),
            ("noise-read", "13.81"),
            ("black-level", "64, 65, 66, 67"),
            ("shading-red", "0.5, 0, 0"),
            ("shading-green", "-0.25, 0.1, -0"),
            ("shading-centre", "0.25, -0.5"),
            ("shading-strength", "0.5"),
            ("locus-2850", "0.7, 0.4"),
            ("ccm-fallback-kelvin", "4000"),
            ("ccm-5900", "1, 0, 0, 0, 1, 0, 0, 0, 1"),
        ] {
            let written = sensor_applied(
                Some(SENSOR_COMMENTED),
                json!([{ "key": key, "value": text }]),
            );
            let read = sensor_values(&written, json!([key]));
            assert_eq!(read[key], json!(text), "{key}");
        }
    }

    /// Taking a key out (the reset of a section takes several): the key reads
    /// `null`, the other lines stay, a key not there changes nothing.
    #[test]
    fn a_sensor_key_is_taken_out_and_the_others_stay() {
        let written = sensor_applied(
            Some(SENSOR_COMMENTED),
            json!([{ "key": "black-level", "delete": true }]),
        );
        assert!(written.contains("noise-k = 3.5   # measured"), "{written}");
        assert!(!written.contains("black-level"), "{written}");
        let read = sensor_values(&written, json!(["noise-k", "black-level"]));
        assert_eq!(read, json!({ "noise-k": "3.5", "black-level": null }));
        // Several keys in one batch, as a section's reset does.
        let written = sensor_applied(
            Some(SENSOR_COMMENTED),
            json!([
                { "key": "noise-k", "delete": true },
                { "key": "noise-read", "delete": true },
                { "key": "black-level", "delete": true },
            ]),
        );
        let read = sensor_values(&written, json!(["noise-k", "noise-read", "black-level"]));
        assert_eq!(
            read,
            json!({ "noise-k": null, "noise-read": null, "black-level": null })
        );
        // A key the file does not hold: the same bytes.
        let same = sensor_applied(
            Some(SENSOR_COMMENTED),
            json!([{ "key": "noise-read", "delete": true }]),
        );
        assert_eq!(same, SENSOR_COMMENTED);
        // A key set then taken out in one batch is not there.
        let written = sensor_applied(
            None,
            json!([
                { "key": "noise-k", "value": "3.5" },
                { "key": "noise-k", "delete": true },
            ]),
        );
        assert_eq!(
            sensor_values(&written, json!(["noise-k"]))["noise-k"],
            Json::Null
        );
    }

    /// A value the daemon's reader would ignore is refused, whatever the
    /// bound: the page has none of its own.
    #[test]
    fn a_sensor_value_out_of_range_is_refused_and_nothing_is_written() {
        let bad = |key: &str, text: &str| {
            sensor_refused(
                Some(SENSOR_COMMENTED),
                json!([{ "key": key, "value": text }]),
            )
        };
        for (key, text) in [
            // Out of the reader's range, too few numbers, a row not summing to 1.
            ("noise-k", "0"),
            ("black-level", "64, 64, 64"),
            ("black-level", "64.5, 64, 64, 64"),
            ("black-level", "99999, 64, 64, 64"),
            ("ccm-2700", "1, 0, 0, 0, 1, 0, 0, 0, 2"),
            ("shading-centre", "2, 0"),
            ("locus-2850", "0.001, 0.4"),
            ("ccm-fallback-kelvin", "50"),
            // A number where numbers are expected, and the other way round.
            ("ccm-2700", "1"),
            ("noise-k", "1, 2"),
        ] {
            assert_eq!(
                bad(key, text),
                ("value.invalid".to_owned(), Some(key.to_owned())),
                "{key} = {text}"
            );
        }
        // Text that is no plain number list never reaches the file.
        for text in [
            "",
            "abc",
            "1,2",
            "1;2",
            "[1, 2]",
            "1 , 2",
            " 1",
            "1 ",
            "1,  2",
            "1e3",
            "0x10",
            "01",
            "1.",
            ".5",
            "+1",
            "1_0",
            "--1",
            "1.5.2",
            "\"1\"",
            "1\n",
            "1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
        ] {
            assert_eq!(
                bad("noise-k", text),
                ("value.invalid".to_owned(), Some("noise-k".to_owned())),
                "{text:?}"
            );
        }
        // Not text at all.
        let numeric = sensor_refused(None, json!([{ "key": "noise-k", "value": 3.5 }]));
        assert_eq!(numeric.0, "value.invalid");
        // A key the files do not have.
        for key in [
            "bogus",
            "ccm-90",
            "ccm-10001",
            "state-sensor",
            "source-noise-k",
        ] {
            assert_eq!(
                sensor_refused(None, json!([{ "key": key, "value": "1" }])),
                ("key.unknown".to_owned(), Some(key.to_owned())),
                "{key}"
            );
        }
        // One bad edit refuses the batch: the good one before it is not written.
        let batch = sensor_apply(
            None,
            json!([
                { "key": "noise-read", "value": "12.5" },
                { "key": "noise-k", "value": "0" },
            ]),
        );
        assert_eq!(batch["error"]["code"], json!("value.invalid"));
        assert!(batch.get("result").is_none(), "{batch}");
    }

    /// The relay sends the daemon at most 4096 bytes: a save that would pass
    /// it is refused, one that reaches it exactly is not.
    #[test]
    fn a_sensor_file_over_the_relays_limit_is_not_saved() {
        let line = "noise-k = 3.5\n";
        let filler = |bytes: usize| format!("{}\n", "#".repeat(bytes - 1));
        let edit = json!([{ "key": "noise-k", "value": "3.5" }]);
        let at_limit = filler(tuning::USER_MAX_BYTES - line.len());
        let written = sensor_applied(Some(&at_limit), edit.clone());
        assert_eq!(written.len(), tuning::USER_MAX_BYTES);
        // (A file of comments only keeps them after the keys.)
        assert!(written.contains(line), "{}", written.len());
        let over = filler(tuning::USER_MAX_BYTES - line.len() + 1);
        let refused = sensor_refused(Some(&over), edit);
        assert_eq!(refused.0, "value.invalid");
        // The limit is the protocol's, not a number of this provider's.
        assert_eq!(tuning::USER_MAX_BYTES, 4096);
    }

    /// The sensor format never learns the camera's folder: its `configDir`
    /// is the sensors' folder.
    #[test]
    fn the_sensor_format_never_learns_a_config_dir() {
        let mut provider = provider();
        provider.answer(&request(
            9,
            "get",
            json!({
                "format": SENSOR_FORMAT, "options": {}, "bytes": null,
                "keys": ["noise-k"], "configDir": "/home/someone/.config/hyprnux/camera/sensors",
            }),
        ));
        assert!(provider.folders.user.is_none());
        provider.answer(&request(
            10,
            "get",
            json!({
                "format": FORMAT, "options": {}, "bytes": null,
                "keys": ["brightness"], "configDir": "/home/someone/.config/hyprnux/camera",
            }),
        ));
        assert!(provider.folders.user.is_some());
    }

    #[test]
    fn base64_round_trips() {
        for text in ["", "a", "ab", "abc", "abcd", "# netbox\nport=8080\n"] {
            let encoded = base64_encode(text.as_bytes());
            assert_eq!(base64_decode(&encoded).unwrap(), text.as_bytes());
        }
        assert_eq!(
            base64_encode(b"# netbox\nport=8080\n"),
            "IyBuZXRib3gKcG9ydD04MDgwCg=="
        );
        assert!(base64_decode("abc").is_none());
        assert!(base64_decode("a===").is_none());
    }
}
