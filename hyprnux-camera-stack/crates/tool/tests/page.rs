//! The Camera page against the camera's reader and the package's presets
//! (PARITY.md A and B.7):
//!
//! - every key the camera reads is on the page once, in the old page's
//!   order, then the Rust stack's own keys;
//! - each control's default, range and choices are the reader's, through
//!   the page's own provider (what Settings writes is what the camera
//!   reads);
//! - a control shows only where it acts (decision 10);
//! - the `preset` dropdown lists every shipped preset, each under the
//!   label its file gives, and asks the provider for the others; every
//!   `defaultWhen` value equals the value the matching
//!   `data/presets/*.toml` sets, so a control shows what the camera does
//!   and its reset arrow names it;
//! - every text is in both catalogs, short enough, and none says a change
//!   waits for the next start (decision 13);
//! - every control names the test that proves its key changes the picture
//!   (or says why none does), and the sources it names are searched for
//!   that test;
//! - no shipped preset is a preset for nothing: each one's resolved
//!   settings differ from "none" and from every other preset's;
//! - the page reads the camera's state through the provider's six state
//!   keys: a control is greyed where its key has no effect and
//!   says why, the notices of the state show where they apply, every state
//!   word the page names is one the provider answers, and the preview's
//!   results cover every code the launcher returns;
//! - the sensor calibration page, a second page over the same provider
//!   (its own format): it asks for what it uses, shows only for the sensor
//!   it is about, binds only keys of the sensor files, names the source of
//!   each value in the provider's words, and has its texts in both
//!   catalogs.
//!
//! The pages, their catalogs and the preset files are read as the package
//! installs them; no Settings app, no camera and no daemon is involved.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use hyprnux_camera_stack_sensor::config::preset::{self, Preset};
use hyprnux_camera_stack_sensor::config::{self, Key, NoEffect, Source, Value};
use hyprnux_camera_stack_sensor::served_state::Reason;
use hyprnux_camera_stack_sensor::settings::{CameraSettings, ExposureMode, Treatment};
use hyprnux_camera_stack_sensor::tuning;
use hyprnux_camera_stack_tool::provider::{self, Provider};
use serde_json::{json, Value as Json};

const PAGE: &str = include_str!("../../../settings.d/page.json");
/// The sensor calibration page, which shares the catalogs below.
const SENSOR_PAGE: &str = include_str!("../../../settings.d/sensor.json");
/// The package's own file of the OV08X40's values, which the sensor page
/// shows where nobody changed them.
const SENSOR_TOML: &str = include_str!("../../../data/sensors/ov08x40.toml");
/// The package's data folder, the provider's shipped level.
const SHIPPED_DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
const LOCALE_EN: &str = include_str!("../../../settings.d/locales/en.json");
const LOCALE_FR: &str = include_str!("../../../settings.d/locales/fr.json");
/// The package's presets folder.
const PRESETS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/presets");
/// The package's shipped settings.
const SHIPPED_CONFIG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/config.toml");

// The sources the proofs of a control are searched in (the tests that take
// a key to the picture); read as text, so that a test renamed or removed
// fails the bridge below.
const GOLDEN: &str = include_str!("../../daemon/tests/golden.rs");
const CAMERA: &str = include_str!("../../daemon/tests/camera.rs");
const LOOK: &str = include_str!("../../daemon/src/camera/look.rs");
const QUAD: &str = include_str!("../../daemon/src/camera/quad.rs");
const FILES: &str = include_str!("../../daemon/src/camera/files.rs");
const RELAY_PARAMS: &str = include_str!("../../relay/src/params.rs");
const FINE: &str = include_str!("../../aaa/tests/fine.rs");
// The exposure loop's own tests of the colour keys and of the digital levels.
const FREE_COLOUR: &str = include_str!("../../aaa/tests/free_colour.rs");
const DIGITAL_LEVELS: &str = include_str!("../../aaa/tests/digital_levels.rs");
const LOOPS: &str = include_str!("../../aaa/src/loops.rs");

/// The page's keys, in order (PARITY.md A: the old page's order, without
/// `exposure-bias`, which is read as `brightness`; then the Rust stack's
/// own keys).
const ORDER: [&str; 38] = [
    "preset",
    "brightness",
    "contrast",
    "saturation",
    "sharpness",
    "gamma",
    "vibrance",
    "temperature",
    "tint",
    "hue",
    "matrix",
    // The « Free colors » section, in the order of `Key::ALL`.
    "red-gain",
    "blue-gain",
    "mix-rg",
    "mix-rb",
    "mix-gr",
    "mix-gb",
    "mix-br",
    "mix-bg",
    "even-light",
    "flicker",
    "highlights",
    "awb-clip",
    "temporal",
    "temporal-strength",
    "denoise",
    "reduction",
    "digital-gain",
    "min-size",
    "exposure",
    "exposure-us",
    "gain",
    "slow-in-dark",
    "white-balance",
    "kelvin",
    "treatment",
    "detail",
    "site-pattern",
];

fn page() -> Json {
    serde_json::from_str(PAGE).unwrap()
}

/// Every shipped preset, by name.
fn shipped() -> BTreeMap<String, Preset> {
    let mut found = BTreeMap::new();
    for entry in std::fs::read_dir(PRESETS).expect("the presets folder") {
        let path: PathBuf = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some(preset::EXTENSION) {
            continue;
        }
        let read = preset::read_file(Source::Shipped, &path);
        assert!(
            read.layer.warnings().next().is_none(),
            "{} reads with notes",
            path.display()
        );
        let name = read.name.expect("a preset's name").to_string();
        found.insert(name, read);
    }
    assert!(!found.is_empty(), "no preset in {PRESETS}");
    found
}

/// Every control of the page, in order, with no `group` nesting.
fn controls(page: &Json) -> Vec<&Json> {
    fn walk<'a>(controls: &'a Json, out: &mut Vec<&'a Json>) {
        for control in controls.as_array().into_iter().flatten() {
            out.push(control);
            walk(&control["controls"], out);
        }
    }
    let mut out = Vec::new();
    for section in page["sections"].as_array().expect("sections") {
        walk(&section["controls"], &mut out);
    }
    out
}

/// The controls that set a key: every control with a `key` but the `info`
/// lines, which only read one (a state key of the provider, never a line of
/// the file) and write nothing.
fn keyed_controls(page: &Json) -> Vec<&Json> {
    controls(page)
        .into_iter()
        .filter(|control| control["type"] != "info" && control["key"].is_string())
        .collect()
}

/// The page's control of `key`.
fn control<'a>(page: &'a Json, key: &str) -> &'a Json {
    keyed_controls(page)
        .into_iter()
        .find(|control| control["key"] == key)
        .unwrap_or_else(|| panic!("no control of {key}"))
}

/// The `info` controls of the page: the notices and the status lines.
fn infos(page: &Json) -> Vec<&Json> {
    controls(page)
        .into_iter()
        .filter(|control| control["type"] == "info")
        .collect()
}

/// The text of a `$key` in a catalog: its dotted path, each object's key
/// taken whole when it holds a dot (`options.contrast-1.15`), as the
/// catalog flattens them.
fn text<'a>(catalog: &'a Json, key: &str) -> Option<&'a str> {
    fn find<'a>(value: &'a Json, rest: &str) -> Option<&'a str> {
        if rest.is_empty() {
            return value.as_str();
        }
        value.as_object()?.iter().find_map(|(name, child)| {
            let tail = rest.strip_prefix(name.as_str())?;
            if tail.is_empty() {
                find(child, "")
            } else {
                find(child, tail.strip_prefix('.')?)
            }
        })
    }
    find(catalog, key.strip_prefix('$')?)
}

/// The preset names a `defaultWhen` rule's condition holds for: `eq` one
/// name, or `in` a list.
fn rule_presets(rule: &Json) -> Vec<String> {
    let condition = &rule["condition"];
    assert_eq!(
        condition["key"], "preset",
        "a defaultWhen rule that is not about the preset: {rule}"
    );
    assert!(
        rule.get("set").is_none() && rule.get("valueFrom").is_none(),
        "{rule}"
    );
    if let Some(name) = condition["eq"].as_str() {
        vec![name.to_owned()]
    } else {
        condition["in"]
            .as_array()
            .unwrap_or_else(|| panic!("a condition with neither eq nor in: {rule}"))
            .iter()
            .map(|name| name.as_str().expect("a preset's name").to_owned())
            .collect()
    }
}

/// The same value: numbers as numbers (`1` is `1.0`), anything else
/// exactly.
fn same(a: &Json, b: &Json) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(a), Some(b)) => a == b,
        _ => a == b,
    }
}

/// The provider's answer to applying `value` to `key` in a missing file:
/// `Ok` with the file written, `Err` with the error code.
fn apply(key: &str, value: Json) -> Result<String, String> {
    let line = json!({
        "hyprnuxProvider": 1,
        "id": 1,
        "op": "apply",
        "params": {
            "format": provider::FORMAT,
            "options": {},
            "bytes": null,
            "edits": [{ "key": key, "value": value }],
        },
    })
    .to_string();
    let mut provider = Provider::with_folders(
        None,
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        )),
    );
    let answer = provider.answer(&line);
    match answer["result"]["bytes"].as_str() {
        Some(bytes) => Ok(String::from_utf8(provider::base64_decode(bytes).unwrap()).unwrap()),
        None => Err(answer["error"]["code"].as_str().unwrap_or("").to_owned()),
    }
}

/// The words a key's [`Key::allowed`] quotes.
fn quoted_words(key: Key) -> BTreeSet<String> {
    key.allowed()
        .split('"')
        .skip(1)
        .step_by(2)
        .map(str::to_owned)
        .collect()
}

/// Every `$camera…` text the page names, wherever it is.
fn page_texts(value: &Json, out: &mut BTreeSet<String>) {
    match value {
        Json::String(text) if text.starts_with("$camera.") => {
            out.insert(text.clone());
        }
        Json::Array(items) => items.iter().for_each(|item| page_texts(item, out)),
        Json::Object(fields) => fields.values().for_each(|field| page_texts(field, out)),
        _ => {}
    }
}

/// Every text of a catalog.
fn catalog_texts<'a>(value: &'a Json, out: &mut Vec<&'a str>) {
    match value {
        Json::String(text) => out.push(text),
        Json::Object(fields) => fields.values().for_each(|field| catalog_texts(field, out)),
        _ => {}
    }
}

#[test]
fn the_page_shows_every_key_once_in_order() {
    let page = page();
    // The controls that write a key (the `info` lines read one, and are
    // not on this list).
    let keys: Vec<&str> = keyed_controls(&page)
        .iter()
        .filter_map(|control| control["key"].as_str())
        .collect();
    assert_eq!(keys, ORDER);
    // Every key the camera reads, each once: the page has no key to leave
    // out any more (the eight colour keys are on it).
    let all: BTreeSet<&str> = Key::ALL.iter().map(|key| key.name()).collect();
    let shown: BTreeSet<&str> = keys.iter().copied().collect();
    assert_eq!(shown, all);
    assert_eq!(Key::ALL.len(), ORDER.len());
    assert_eq!(shown.len(), keys.len(), "a key shown twice");
    // The treatment's detail right under it.
    let at = |key: &str| keys.iter().position(|k| *k == key).unwrap();
    assert_eq!(at("detail"), at("treatment") + 1);
}

/// Every text a `key` field holds, at any depth: the controls, their
/// conditions and rules, and the choices' sources.
fn page_keys(value: &Json, out: &mut BTreeSet<String>) {
    match value {
        Json::Array(items) => items.iter().for_each(|item| page_keys(item, out)),
        Json::Object(fields) => {
            for (name, field) in fields {
                if name.as_str() == "key" {
                    if let Some(key) = field.as_str() {
                        out.insert(key.to_owned());
                    }
                }
                page_keys(field, out);
            }
        }
        _ => {}
    }
}

/// What the provider's `list` names for a missing file: Settings reads the
/// page's keys in one batch only if every one is announced.
#[test]
fn the_provider_lists_every_key_the_page_names() {
    let mut named = BTreeSet::new();
    page_keys(&page(), &mut named);
    assert!(!named.is_empty());
    // Every key the page names, a condition included, is a key the reader
    // knows or one of the provider's state keys (`provider::STATE_KEYS`,
    // answered by `get` from the daemon's `served` file): nothing else.
    for name in &named {
        let state = provider::STATE_KEYS.contains(&name.as_str());
        assert!(
            state || Key::from_name(name).is_some(),
            "{name}: neither a reader key nor a state key"
        );
        assert!(
            !(state && Key::from_name(name).is_some()),
            "{name}: a state key that is also a reader key"
        );
    }
    let line = json!({
        "hyprnuxProvider": 1,
        "id": 1,
        "op": "list",
        "params": { "format": provider::FORMAT, "options": {}, "bytes": null },
    })
    .to_string();
    let mut provider = Provider::with_folders(
        None,
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        )),
    );
    let answer = provider.answer(&line);
    let listed: BTreeSet<String> = answer["result"]["keys"]
        .as_array()
        .expect("a list result")
        .iter()
        .map(|key| key.as_str().expect("a key name").to_owned())
        .collect();
    // The state keys are not announced: `list` names the file's keys and the
    // reader's (the cost of a state key is a batch of its own in Settings).
    for state in provider::STATE_KEYS {
        assert!(!listed.contains(state), "list names {state}");
    }
    let missing: Vec<&String> = named
        .iter()
        .filter(|name| !provider::STATE_KEYS.contains(&name.as_str()))
        .filter(|name| !listed.contains(*name))
        .collect();
    assert!(
        missing.is_empty(),
        "the page names, list does not: {missing:?}"
    );
}

#[test]
fn every_key_of_the_page_is_read_by_the_camera() {
    let page = page();
    for control in keyed_controls(&page) {
        let name = control["key"].as_str().unwrap();
        assert!(Key::from_name(name).is_some(), "{name}");
    }
}

/// Each control's default is the camera's own when no file names the key,
/// as the provider gives it to the page.
#[test]
fn every_default_is_the_readers() {
    let page = page();
    for control in keyed_controls(&page) {
        let name = control["key"].as_str().unwrap();
        let key = Key::from_name(name).unwrap();
        let code = provider::page_value(key, key.default_value());
        assert!(
            same(&control["default"], &code),
            "{name}: the page says {}, the camera {code}",
            control["default"]
        );
    }
}

/// A slider's ends are the reader's: both are written and read back, and a
/// hair past either is refused. `highlights` stops at 0 for "off".
#[test]
fn every_range_is_the_readers() {
    let page = page();
    let mut checked = 0;
    for control in keyed_controls(&page) {
        if control["type"] != "slider" {
            continue;
        }
        let name = control["key"].as_str().unwrap();
        let key = Key::from_name(name).unwrap();
        let (min, max) = (
            control["min"].as_f64().unwrap(),
            control["max"].as_f64().unwrap(),
        );
        let whole = matches!(key, Key::ExposureUs | Key::Kelvin);
        let past = if whole { 1.0 } else { 1e-6 };
        let low = if key == Key::Highlights {
            // The slider's 0 is "off"; its first step is the reader's least
            // share.
            assert_eq!(min, 0.0);
            assert_eq!(apply(name, json!(0)).unwrap(), "highlights = \"off\"\n");
            min + control["step"].as_f64().unwrap()
        } else {
            min
        };
        for good in [low, max] {
            let value = if whole {
                json!(good as i64)
            } else {
                json!(good)
            };
            assert!(apply(name, value).is_ok(), "{name} = {good}");
        }
        for bad in [low - past, max + past] {
            let value = if whole { json!(bad as i64) } else { json!(bad) };
            assert_eq!(
                apply(name, value),
                Err("value.invalid".to_owned()),
                "{name} = {bad}"
            );
        }
        checked += 1;
    }
    // The 16 of before, and the eight of « Free colors ».
    assert_eq!(checked, 24, "the page's sliders");
}

/// A dropdown's or segmented control's choices are the reader's words,
/// every one of them (the preset's and the size's aside: their words are
/// names), and each is written as it reads.
#[test]
fn every_choice_is_the_readers() {
    let page = page();
    for control in keyed_controls(&page) {
        let Some(options) = control["options"].as_array() else {
            continue;
        };
        let name = control["key"].as_str().unwrap();
        let key = Key::from_name(name).unwrap();
        let values: BTreeSet<String> = options
            .iter()
            .map(|option| option["value"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(values.len(), options.len(), "{name}: a choice twice");
        for value in &values {
            assert!(apply(name, json!(value)).is_ok(), "{name} = {value}");
        }
        if !matches!(key, Key::Preset | Key::MinSize) {
            // `digital-gain` offers its four levels (E8): every word.
            assert_eq!(values, quoted_words(key), "{name}");
        }
    }
}

/// Decision 10: a control shows only where it acts. The full pipeline's own
/// (the frame controls the light path has no stage for, `reduction`, and
/// `site-pattern`, the quad field) show under both treatments: under
/// `treatment = "light"` the full treatment serves a stream that is not NV12
/// and a stream above 1080p, and the page does not know the stream. The
/// light path's own, `detail`, shows under `light` only. `temporal` acts on
/// both paths (T on the light path, S6 on the full pipeline), its strength
/// where `temporal` is on.
#[test]
fn a_control_shows_only_where_it_acts() {
    let page = page();
    let mut expected: BTreeMap<&str, Json> = BTreeMap::new();
    expected.insert(
        "temporal-strength",
        json!({ "key": "temporal", "eq": true }),
    );
    expected.insert("detail", json!({ "key": "treatment", "eq": "light" }));
    expected.insert("kelvin", json!({ "key": "white-balance", "eq": "manual" }));
    for key in ["exposure-us", "gain"] {
        expected.insert(key, json!({ "key": "exposure", "eq": "manual" }));
    }
    for control in keyed_controls(&page) {
        let name = control["key"].as_str().unwrap();
        match expected.get(name) {
            Some(condition) => assert_eq!(&control["condition"], condition, "{name}"),
            None => assert!(control.get("condition").is_none(), "{name}"),
        }
    }
}

#[test]
fn the_preset_dropdown_lists_every_shipped_preset_under_its_label() {
    let page = page();
    let en: Json = serde_json::from_str(LOCALE_EN).unwrap();
    let fr: Json = serde_json::from_str(LOCALE_FR).unwrap();
    let presets = shipped();

    let dropdown = control(&page, "preset");
    assert_eq!(dropdown["type"], "dropdown");
    assert_eq!(dropdown["default"], "none");
    // The provider lists the computer's and the user's presets too.
    assert_eq!(
        dropdown["optionsFrom"],
        json!({ "source": "provider", "key": "preset" })
    );
    let requires = page["requires"].as_array().unwrap();
    for capability in ["providers@1", "provider-choices@1"] {
        assert!(requires.contains(&json!(capability)), "{capability}");
    }
    // At the top of « Image », where the sliders it sets are: first of the
    // controls that write, after the notice of the sensor's own defaults
    // (an `info`, which writes nothing).
    let image = page["sections"]
        .as_array()
        .unwrap()
        .iter()
        .find(|section| section["id"] == "image")
        .expect("the image section");
    let first_written = image["controls"]
        .as_array()
        .unwrap()
        .iter()
        .find(|control| control["type"] != "info")
        .expect("a control of the image section");
    assert_eq!(first_written["key"], "preset");

    let options = dropdown["options"].as_array().expect("static options");
    let values: Vec<&str> = options
        .iter()
        .map(|option| option["value"].as_str().expect("a text value"))
        .collect();
    assert_eq!(values[0], preset::NONE, "none first");
    let listed: BTreeSet<&str> = values[1..].iter().copied().collect();
    let files: BTreeSet<&str> = presets.keys().map(String::as_str).collect();
    assert_eq!(listed, files, "each shipped preset, once");
    assert_eq!(values.len(), presets.len() + 1);

    for option in options {
        let value = option["value"].as_str().unwrap();
        let label = option["label"].as_str().unwrap();
        assert_eq!(label, format!("$camera.preset.options.{value}"));
        let shown_en = text(&en, label).unwrap_or_else(|| panic!("en has no {label}"));
        let shown_fr = text(&fr, label).unwrap_or_else(|| panic!("fr has no {label}"));
        if let Some(read) = presets.get(value) {
            assert_eq!(shown_en, read.label("en"), "{value}: the file's label");
            assert_eq!(shown_fr, read.label("fr"), "{value}: the file's label-fr");
        }
    }
}

#[test]
fn every_default_when_value_is_the_presets_own() {
    let page = page();
    let presets = shipped();
    let mut checked = 0;
    for control in keyed_controls(&page) {
        let name = control["key"].as_str().unwrap();
        let rules = control["defaultWhen"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let key = Key::from_name(name);
        let mut ruled: Vec<String> = Vec::new();
        for rule in &rules {
            let key = key.unwrap_or_else(|| panic!("{name}: a key the camera does not read"));
            let value = &rule["value"];
            for preset_name in rule_presets(rule) {
                let read = presets
                    .get(&preset_name)
                    .unwrap_or_else(|| panic!("{name}: no shipped preset {preset_name}"));
                let set = read
                    .layer
                    .get(key)
                    .unwrap_or_else(|| panic!("{name}: {preset_name} does not set it"));
                let want = provider::page_value(key, set);
                assert!(
                    same(value, &want),
                    "{name} under {preset_name}: the page says {value}, the preset {want}"
                );
                assert!(
                    !ruled.contains(&preset_name),
                    "{name}: two rules for {preset_name}"
                );
                ruled.push(preset_name);
                checked += 1;
            }
        }
        // The other way round: a shipped preset that sets a key the page
        // shows has its rule, or the control would show a value the camera
        // does not use.
        let Some(key) = key.filter(|&key| key != Key::Preset) else {
            continue;
        };
        for (preset_name, read) in &presets {
            if read.layer.get(key).is_some() {
                assert!(
                    ruled.contains(preset_name),
                    "{name}: no defaultWhen rule for {preset_name}"
                );
            }
        }
    }
    assert!(checked >= 25, "{checked} defaultWhen values checked");
}

/// The most words (as `split_whitespace` counts them) and characters of a
/// short text: a reason a control is greyed, the value and the choices of an
/// `info` line, a result of an action (the owner's rule).
const SHORT_WORDS: usize = 12;
const SHORT_CHARS: usize = 50;

/// The `$` keys of the page's short texts: every `disabledReason`, every
/// `info` line's fixed `value` and its options' labels, and every action's
/// results.
fn short_texts(page: &Json) -> Vec<&str> {
    let mut names = Vec::new();
    for control in controls(page) {
        if let Some(name) = control["disabledReason"].as_str() {
            names.push(name);
        }
        if control["type"] == "info" {
            if let Some(name) = control["value"].as_str() {
                names.push(name);
            }
            for option in control["options"].as_array().into_iter().flatten() {
                names.push(option["label"].as_str().expect("an option's label"));
            }
        }
    }
    for action in page["actions"].as_object().expect("actions").values() {
        for result in action["results"].as_object().into_iter().flatten() {
            names.push(result.1.as_str().expect("a result's text"));
        }
    }
    names
}

/// Every text the page names is in both catalogs, within Settings' lengths
/// (`--check-locales`: a description up to 50 characters, an info up to
/// 220) and the owner's (a reason, an `info` line's value and options, an
/// action's results: 12 words and 50 characters), and no text says a change
/// waits for the camera's next start.
#[test]
fn every_text_is_in_both_catalogs() {
    let page = page();
    let mut names = BTreeSet::new();
    page_texts(&page, &mut names);
    assert!(names.len() > 100, "{} texts", names.len());
    let short = short_texts(&page);
    // 4 reasons, 5 fixed values, 7 options of the status line and 4 of the
    // advice line, 7 results.
    assert!(short.len() >= 27, "{} short texts", short.len());
    for (language, source) in [("en", LOCALE_EN), ("fr", LOCALE_FR)] {
        let catalog: Json = serde_json::from_str(source).unwrap();
        for name in &names {
            assert!(text(&catalog, name).is_some(), "{language} has no {name}");
        }
        for name in &short {
            let shown = text(&catalog, name)
                .unwrap_or_else(|| panic!("{language}: {name} is not a $key of the catalog"));
            assert!(
                shown.split_whitespace().count() <= SHORT_WORDS,
                "{language} {name}: {} words",
                shown.split_whitespace().count()
            );
            assert!(
                shown.chars().count() <= SHORT_CHARS,
                "{language} {name}: {} characters",
                shown.chars().count()
            );
        }
        for control in controls(&page) {
            for (field, most) in [("description", 50), ("info", 220)] {
                let Some(name) = control[field].as_str() else {
                    continue;
                };
                let shown = text(&catalog, name).unwrap();
                assert!(
                    shown.chars().count() <= most,
                    "{language} {name}: {} characters",
                    shown.chars().count()
                );
            }
        }
        let mut all = Vec::new();
        catalog_texts(&catalog, &mut all);
        for shown in all {
            let lower = shown.to_lowercase();
            assert!(
                !lower.contains("next time") && !lower.contains("prochain démarrage"),
                "{language}: {shown}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Each control and the proof that its key changes the picture.

/// A test function, by the source it is written in.
#[derive(Clone, Copy)]
struct Test {
    /// The source's path under `crates/`, for the messages.
    file: &'static str,
    source: &'static str,
    name: &'static str,
}

const fn golden(name: &'static str) -> Test {
    Test {
        file: "daemon/tests/golden.rs",
        source: GOLDEN,
        name,
    }
}

const fn camera(name: &'static str) -> Test {
    Test {
        file: "daemon/tests/camera.rs",
        source: CAMERA,
        name,
    }
}

/// What shows a control's key changes the picture.
enum Proof {
    /// These tests, each of which must exist and be a `#[test]`.
    Tests(&'static [Test]),
    /// None, and why.
    Exempt(&'static str),
}

/// What proves a look key reaches the tone table and the colour matrix.
const LOOK_TABLE: Test = Test {
    file: "daemon/src/camera/look.rs",
    source: LOOK,
    name: "each_look_key_moves_the_table_as_its_page_says",
};
/// What proves the light path's and the full pipeline's values differ.
const LIGHT_PATH: &[Test] = &[camera("light_path_values_change_the_picture")];
/// What proves the manual exposure's keys reach the exposure.
const MANUAL_EXPOSURE: &[Test] = &[camera("default_look_on_a_bright_zone")];
/// What proves `exposure-us` and `gain` each change the exposure the sensor
/// is told and the picture: it runs each at a value other than the shipped
/// one, one at a time.
const MANUAL_VALUES: &[Test] = &[camera("manual_exposure_us_and_gain_change_the_picture")];

/// The free colour of the exposure loop: the test of the free
/// factors' order, in the loop's own tests (`free_colour.rs`).
const FREE_FACTORS: Test = Test {
    file: "aaa/tests/free_colour.rs",
    source: FREE_COLOUR,
    name: "the_free_factors_multiply_as_hue_then_mixes_then_the_sensor_matrix",
};
/// What proves `red-gain` and `blue-gain` multiply the white gain and keep a
/// grey's luminance, and reach the free factors.
const RED_BLUE_GAINS: &[Test] = &[
    Test {
        file: "aaa/src/loops.rs",
        source: LOOPS,
        name: "the_red_and_blue_gains_multiply_their_white_gain_and_keep_a_grey_s_luminance",
    },
    FREE_FACTORS,
];
/// What proves the six `mix-*` make a matrix of unit rows (none at zero) and
/// reach the free factors.
const MIXES: &[Test] = &[
    Test {
        file: "aaa/src/loops.rs",
        source: LOOPS,
        name: "six_mixes_at_zero_are_no_matrix_and_any_other_is_a_matrix_of_unit_rows",
    },
    FREE_FACTORS,
];

/// For each key of the page, in the page's order: the tests that take the
/// key from its file to the picture (or the tuning that makes it), written
/// where they are, or the written reason none can.
const PROOFS: &[(&str, Proof)] = &[
    (
        "preset",
        Proof::Tests(&[
            camera("a_user_preset_reaches_the_live_stream"),
            Test {
                file: "daemon/src/camera/files.rs",
                source: FILES,
                name: "presets_come_from_the_highest_folder_or_the_relay",
            },
        ]),
    ),
    (
        "brightness",
        Proof::Tests(&[golden("the_override_changes_the_tuning")]),
    ),
    (
        "contrast",
        Proof::Tests(&[golden("case_contrast"), LOOK_TABLE]),
    ),
    (
        "saturation",
        Proof::Tests(&[golden("case_saturation"), LOOK_TABLE]),
    ),
    ("sharpness", Proof::Tests(&[golden("control_sharpness")])),
    (
        "gamma",
        Proof::Tests(&[
            golden("case_gamma"),
            camera("settings_reload_while_the_stream_runs"),
        ]),
    ),
    ("vibrance", Proof::Tests(&[golden("control_vibrance")])),
    ("temperature", Proof::Tests(&[golden("case_temperature")])),
    ("tint", Proof::Tests(&[golden("case_tint")])),
    ("hue", Proof::Tests(&[golden("case_hue")])),
    ("matrix", Proof::Tests(&[golden("case_matrix")])),
    ("red-gain", Proof::Tests(RED_BLUE_GAINS)),
    ("blue-gain", Proof::Tests(RED_BLUE_GAINS)),
    ("mix-rg", Proof::Tests(MIXES)),
    ("mix-rb", Proof::Tests(MIXES)),
    ("mix-gr", Proof::Tests(MIXES)),
    ("mix-gb", Proof::Tests(MIXES)),
    ("mix-br", Proof::Tests(MIXES)),
    ("mix-bg", Proof::Tests(MIXES)),
    (
        "even-light",
        Proof::Tests(&[
            golden("case_even_light_off"),
            golden("control_even_light_strong"),
        ]),
    ),
    ("flicker", Proof::Tests(&[golden("case_flicker_60")])),
    ("highlights", Proof::Tests(&[golden("case_highlights_off")])),
    ("awb-clip", Proof::Tests(&[golden("case_awb_clip_false")])),
    ("temporal", Proof::Tests(&[golden("control_temporal_off")])),
    (
        "temporal-strength",
        Proof::Exempt(
            "measured by isp-output's settings section (a GPU tool, not a cargo \
                 test: the flat field's noise falls through the strengths); the key \
                 reaches the frame's controls in look.rs \
                 (the_shipped_controls_are_todays_frame)",
        ),
    ),
    ("denoise", Proof::Tests(&[golden("control_denoise_off")])),
    (
        "reduction",
        Proof::Tests(&[camera("reduction_modes_exact_where_they_run")]),
    ),
    (
        "digital-gain",
        Proof::Tests(&[
            golden("case_digital_gain_unity"),
            Test {
                file: "aaa/tests/digital_levels.rs",
                source: DIGITAL_LEVELS,
                name: "the_four_levels_on_the_ov02e10_are_256_256_512_and_1020",
            },
        ]),
    ),
    (
        "min-size",
        Proof::Tests(&[Test {
            file: "relay/src/params.rs",
            source: RELAY_PARAMS,
            name: "min_size_drops_the_smaller_sizes",
        }]),
    ),
    ("exposure", Proof::Tests(MANUAL_EXPOSURE)),
    ("exposure-us", Proof::Tests(MANUAL_VALUES)),
    ("gain", Proof::Tests(MANUAL_VALUES)),
    (
        "slow-in-dark",
        Proof::Tests(&[golden("case_slow_in_dark_false")]),
    ),
    (
        "white-balance",
        Proof::Tests(&[golden("case_white_balance_manual_and_kelvin")]),
    ),
    (
        "kelvin",
        Proof::Tests(&[
            golden("case_white_balance_manual_and_kelvin"),
            Test {
                file: "aaa/tests/fine.rs",
                source: FINE,
                name: "a_manual_temperature_without_a_measured_locus_is_approximate",
            },
        ]),
    ),
    ("treatment", Proof::Tests(LIGHT_PATH)),
    ("detail", Proof::Tests(LIGHT_PATH)),
    (
        "site-pattern",
        Proof::Tests(&[Test {
            file: "daemon/src/camera/quad.rs",
            source: QUAD,
            name: "the_field_follows_the_front_and_its_first_frame",
        }]),
    ),
];

/// Whether `source` has a `#[test]` function `name`: the attributes and
/// doc lines right above its `fn` hold the `#[test]`.
fn is_test(source: &str, name: &str) -> bool {
    let Some(at) = source.find(&format!("fn {name}(")) else {
        return false;
    };
    for line in source[..at].rsplit('\n').skip(1) {
        let line = line.trim();
        if line == "#[test]" {
            return true;
        }
        if !(line.starts_with("///") || line.starts_with("#[")) {
            return false;
        }
    }
    false
}

/// The bridge between the page and the proofs: a control added to the page
/// without a test that takes its key to the picture, or with a test that
/// no longer exists, fails here. Each test named is searched in its source
/// (the page cannot run the daemon's tests, so it checks they are there);
/// an exemption says why a key has none.
#[test]
fn every_control_names_the_test_that_changes_the_picture() {
    let page = page();
    let keys: Vec<&str> = keyed_controls(&page)
        .iter()
        .filter_map(|control| control["key"].as_str())
        .collect();
    let proved: Vec<&str> = PROOFS.iter().map(|(key, _)| *key).collect();
    assert_eq!(
        proved, keys,
        "the proofs are the page's keys, in the page's order"
    );
    let mut exempt = 0;
    for (key, proof) in PROOFS {
        match proof {
            Proof::Tests(tests) => {
                assert!(!tests.is_empty(), "{key}: no test named");
                for test in *tests {
                    assert!(
                        is_test(test.source, test.name),
                        "{key}: no #[test] fn {} in crates/{}",
                        test.name,
                        test.file
                    );
                }
            }
            Proof::Exempt(reason) => {
                assert!(reason.len() > 40, "{key}: say why");
                exempt += 1;
            }
        }
    }
    assert_eq!(exempt, 1, "the exemptions: temporal-strength only");
}

// ---------------------------------------------------------------------------
// No preset for nothing.

/// Every setting in effect under the shipped file and the preset `name`
/// picked from the user's level (none: the shipped file alone), as the
/// camera merges them; the `preset` line itself left out. `read` is the
/// preset's file as read.
fn resolved(name: Option<(&str, &Preset)>) -> Vec<(Key, Value)> {
    let effective = merged(name);
    Key::ALL
        .into_iter()
        .filter(|key| *key != Key::Preset)
        .map(|key| (key, effective.value(key)))
        .collect()
}

/// The merge [`resolved`] reads: the shipped file, then the preset `name`
/// picked from the user's level.
fn merged(name: Option<(&str, &Preset)>) -> config::Effective {
    let mut layers = vec![config::read_file(
        Source::Shipped,
        Path::new(SHIPPED_CONFIG),
    )];
    if let Some((name, read)) = name {
        layers.push(config::read_layer(
            Source::User,
            Path::new("config.toml"),
            format!("preset = \"{name}\"\n").as_bytes(),
        ));
        let layer = preset::layer(&layers, Some(read), None).expect("a layer of the preset");
        assert!(layer.notes.is_empty(), "{name}: {:?}", layer.notes);
        layers.push(layer);
    }
    config::merge(&layers)
}

/// The keys whose value differs between two resolved settings.
fn differing(a: &[(Key, Value)], b: &[(Key, Value)]) -> Vec<&'static str> {
    a.iter()
        .zip(b)
        .filter(|(a, b)| a.1 != b.1)
        .map(|(a, _)| a.0.name())
        .collect()
}

/// The owner's rule is "no preset kept for nothing": a shipped preset whose
/// resolved settings (the shipped file with the preset over it) equal the
/// plain default's, or another preset's, gives the same picture and has no
/// reason to be there. The guard names the preset and the one it repeats;
/// removing it is the owner's word, not the test's. `contrast-1.15` and
/// `contrasted` differ by `matrix`, so neither is a copy of the other.
#[test]
fn no_shipped_preset_is_a_preset_for_nothing() {
    let presets = shipped();
    let none = resolved(None);
    let all: Vec<(&String, Vec<(Key, Value)>)> = presets
        .iter()
        .map(|(name, read)| (name, resolved(Some((name, read)))))
        .collect();
    for (name, settings) in &all {
        assert_ne!(
            settings, &none,
            "preset {name} resolves to the same settings as \"none\": it is a preset for nothing"
        );
    }
    for (i, (first, a)) in all.iter().enumerate() {
        for (second, b) in &all[i + 1..] {
            assert_ne!(
                a, b,
                "presets {first} and {second} resolve to the same settings: one is a preset \
                 for nothing"
            );
        }
    }
    // What each one changes from "none", for the record.
    for (name, settings) in &all {
        eprintln!("preset {name} sets {:?}", differing(settings, &none));
    }
}

// ---------------------------------------------------------------------------
// A key a preset sets shows where it acts.

/// The package's data folder.
const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");

/// Whether `condition` (a control's, `eq`, `in` or `all`) holds on
/// `settings`; any other form fails the test, so that a new kind of
/// condition is met here and not passed over.
fn condition_holds(condition: &Json, settings: &CameraSettings) -> bool {
    let object = condition
        .as_object()
        .unwrap_or_else(|| panic!("a condition that is not an object: {condition}"));
    let names: BTreeSet<&str> = object.keys().map(String::as_str).collect();
    if names == BTreeSet::from(["all"]) {
        return condition["all"]
            .as_array()
            .unwrap_or_else(|| panic!("an all that is not a list: {condition}"))
            .iter()
            .all(|part| condition_holds(part, settings));
    }
    let name = condition["key"]
        .as_str()
        .unwrap_or_else(|| panic!("a condition with no key: {condition}"));
    let key = Key::from_name(name).unwrap_or_else(|| panic!("{name}: a key the camera lacks"));
    let value = key
        .in_settings(settings)
        .unwrap_or_else(|| panic!("{name}: no value in these settings: {condition}"));
    let shown = provider::page_value(key, value);
    if names == BTreeSet::from(["key", "eq"]) {
        same(&shown, &condition["eq"])
    } else if names == BTreeSet::from(["key", "in"]) {
        condition["in"]
            .as_array()
            .unwrap_or_else(|| panic!("an in that is not a list: {condition}"))
            .iter()
            .any(|want| same(&shown, want))
    } else {
        panic!("a form of condition this test does not read: {condition}")
    }
}

/// The faults of `page` for the keys `set` (the keys a preset or a defaults
/// file sets) under `settings`, on a sensor with or without a pattern field
/// (`quad_field`): a key that acts there (no [`Key::no_effect`] reason)
/// whose control, when the page has one, is hidden by its condition. One
/// sentence a fault; none when the page shows each key where it acts.
fn hidden_where_it_acts(
    page: &Json,
    set: &[Key],
    settings: &CameraSettings,
    quad_field: bool,
) -> Vec<String> {
    let mut faults = Vec::new();
    for &key in set {
        if key.no_effect(settings, quad_field).is_some() {
            continue;
        }
        let Some(control) = controls(page)
            .into_iter()
            .find(|control| control["key"] == key.name())
        else {
            continue;
        };
        let Some(condition) = control.get("condition") else {
            continue;
        };
        if !condition_holds(condition, settings) {
            faults.push(format!(
                "{} acts under treatment {} and its control is hidden: {condition}",
                key.name(),
                settings.treatment.word()
            ));
        }
    }
    faults
}

/// The keys `layer` sets, in the order of [`Key::ALL`].
fn keys_set(layer: &config::Layer) -> Vec<Key> {
    Key::ALL
        .into_iter()
        .filter(|&key| layer.get(key).is_some())
        .collect()
}

/// The page against the keys' own rule. Every key a shipped
/// preset sets, and every key a `sensor-defaults` file sets, shows its
/// control wherever [`Key::no_effect`] says the key acts, under each
/// treatment, with the settings the preset (or the file) resolves to and
/// the sensor's pattern field present (a preset) or absent (the OV02E10's
/// file). "Acts" comes from the sensor crate, not from the page's own
/// conditions, so that the test is not the page read twice.
///
/// The page shows `reduction`, `site-pattern` and the other keys the rules
/// call ignored under Light everywhere, since the full treatment applies them
/// to a stream that is not NV12 or is above 1080p: this test does not look at
/// a control that is shown where its key has no effect.
#[test]
fn every_key_a_shipped_preset_sets_shows_where_it_acts() {
    let page = page();
    let treatments = [Treatment::Balanced, Treatment::Light];
    let mut faults = Vec::new();
    let mut checked = 0;
    for (name, read) in &shipped() {
        let effective = merged(Some((name, read)));
        let set = keys_set(&read.layer);
        assert!(!set.is_empty(), "{name} sets no key");
        for treatment in treatments {
            let settings = CameraSettings {
                treatment,
                ..effective.settings
            };
            for fault in hidden_where_it_acts(&page, &set, &settings, true) {
                faults.push(format!("preset {name}: {fault}"));
            }
            checked += 1;
        }
    }
    // The defaults of each sensor: the layer the camera reads for it, over
    // the shipped file, on a sensor with no pattern field (the OV02E10;
    // the only shipped sensor with one is the OV08X40, which has no file).
    let shipped_file = config::read_file(Source::Shipped, Path::new(SHIPPED_CONFIG));
    let folder = Path::new(DATA).join("sensor-defaults");
    for entry in std::fs::read_dir(&folder).expect("the sensor-defaults folder") {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("toml") {
            continue;
        }
        let sensor = path.file_stem().and_then(|s| s.to_str()).expect("a name");
        let layer = config::read_sensor_defaults(Path::new(DATA), sensor)
            .unwrap_or_else(|| panic!("{sensor}: no defaults read"));
        let set = keys_set(&layer);
        assert!(!set.is_empty(), "{sensor} sets no key");
        let effective = config::merge(&[shipped_file.clone(), layer]);
        for treatment in treatments {
            let settings = CameraSettings {
                treatment,
                ..effective.settings
            };
            for fault in hidden_where_it_acts(&page, &set, &settings, false) {
                faults.push(format!("sensor {sensor}: {fault}"));
            }
            checked += 1;
        }
    }
    assert!(checked >= 4, "{checked} cases");
    assert!(faults.is_empty(), "{faults:#?}");
}

/// The helper fails on a page that hides a key where it acts: a control of
/// `contrast` shown only under `treatment = "balanced"`, with the settings
/// under Light, where `contrast` acts.
#[test]
fn a_control_hidden_where_its_key_acts_is_a_fault() {
    let hidden = |condition: Json| {
        json!({ "sections": [{ "controls": [
            { "key": "contrast", "type": "slider", "condition": condition },
            { "key": "vibrance", "type": "slider", "condition": { "key": "treatment", "eq": "balanced" } },
        ] }] })
    };
    let light = CameraSettings {
        treatment: Treatment::Light,
        ..CameraSettings::default()
    };
    let balanced = CameraSettings::default();
    let only_balanced = hidden(json!({ "key": "treatment", "eq": "balanced" }));
    let faults = hidden_where_it_acts(&only_balanced, &[Key::Contrast], &light, true);
    assert_eq!(faults.len(), 1, "{faults:?}");
    assert!(
        faults[0].starts_with("contrast acts under treatment light"),
        "{faults:?}"
    );
    // Where the page shows it, there is nothing to say.
    assert!(hidden_where_it_acts(&only_balanced, &[Key::Contrast], &balanced, true).is_empty());
    // The same fault through `in` and `all`.
    let not_light = hidden(json!({ "key": "treatment", "in": ["balanced"] }));
    assert_eq!(
        hidden_where_it_acts(&not_light, &[Key::Contrast], &light, true).len(),
        1
    );
    let both = hidden(json!({ "all": [
        { "key": "treatment", "eq": "light" },
        { "key": "temporal", "eq": false },
    ] }));
    assert_eq!(
        hidden_where_it_acts(&both, &[Key::Contrast], &light, true).len(),
        1
    );
    assert!(hidden_where_it_acts(
        &both,
        &[Key::Contrast],
        &CameraSettings {
            temporal: false,
            ..light
        },
        true
    )
    .is_empty());
    // A key that does not act there is no fault, hidden or not: `vibrance`
    // under Light (up to 1080p).
    assert!(hidden_where_it_acts(&only_balanced, &[Key::Vibrance], &light, true).is_empty());
    // A key with no control on the page is not this test's business.
    assert!(hidden_where_it_acts(&only_balanced, &[Key::Hue], &light, true).is_empty());
}

// ---------------------------------------------------------------------------
// The state keys, what is greyed and why, the notices.

/// The values a condition is evaluated on: key name to value.
fn given(pairs: &[(&'static str, Json)]) -> BTreeMap<&'static str, Json> {
    pairs.iter().cloned().collect()
}

/// Whether `condition` (`eq`, `ne`, `in` or `all`) holds on `values`: Settings'
/// own reading of a condition, for the forms the page uses. Any other form,
/// and a key `values` does not give, fail the test.
fn state_holds(condition: &Json, values: &BTreeMap<&'static str, Json>) -> bool {
    let object = condition
        .as_object()
        .unwrap_or_else(|| panic!("a condition that is not an object: {condition}"));
    if let Some(parts) = object.get("all") {
        assert_eq!(object.len(), 1, "{condition}");
        return parts
            .as_array()
            .unwrap_or_else(|| panic!("an all that is not a list: {condition}"))
            .iter()
            .all(|part| state_holds(part, values));
    }
    assert_eq!(
        object.len(),
        2,
        "a form of condition not read here: {condition}"
    );
    let key = condition["key"]
        .as_str()
        .unwrap_or_else(|| panic!("a condition with no key: {condition}"));
    let value = values
        .get(key)
        .unwrap_or_else(|| panic!("{key}: no value given for {condition}"));
    match (object.get("eq"), object.get("ne"), object.get("in")) {
        (Some(eq), None, None) => same(value, eq),
        (None, Some(ne), None) => !same(value, ne),
        (None, None, Some(list)) => list
            .as_array()
            .unwrap_or_else(|| panic!("an in that is not a list: {condition}"))
            .iter()
            .any(|word| same(value, word)),
        _ => panic!("a form of condition not read here: {condition}"),
    }
}

/// The settings a user file `text` resolves to over the shipped file.
fn settings_of(text: &str) -> CameraSettings {
    let shipped = config::read_file(Source::Shipped, Path::new(SHIPPED_CONFIG));
    let user = config::read_layer(Source::User, Path::new("config.toml"), text.as_bytes());
    config::merge(&[shipped, user]).settings
}

/// The `$key`s a condition names, at any depth.
fn condition_keys(condition: &Json) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    page_keys(condition, &mut keys);
    keys
}

/// The `info` line whose fixed text is the `$key` `value`.
fn notice<'a>(page: &'a Json, value: &str) -> &'a Json {
    let found: Vec<&Json> = infos(page)
        .into_iter()
        .filter(|info| info["value"] == value)
        .collect();
    assert_eq!(found.len(), 1, "{value}: {} notices", found.len());
    found[0]
}

fn catalogs() -> [(&'static str, Json); 2] {
    [
        ("en", serde_json::from_str(LOCALE_EN).unwrap()),
        ("fr", serde_json::from_str(LOCALE_FR).unwrap()),
    ]
}

/// A control whose key has no effect somewhere is greyed there
/// (`enabledWhen`, never `condition`: the control stays, with its value) and
/// says why (`disabledReason`), by the rules of [`Key::no_effect`] where the
/// camera has one: `flicker` and `slow-in-dark` with a manual exposure,
/// `site-pattern` on a sensor with no pattern field; `digital-gain` on a
/// sensor with no digital gain has no such rule. A state that is not known
/// (`unknown`) leaves the control active. Nothing else is greyed: no section,
/// no control on `state-reason` (the provider's state is the last read, a
/// grey that outlives its cause would be a trap), not `highlights` nor
/// `even-light`.
#[test]
fn a_control_is_inactive_where_its_key_has_no_effect_and_says_why() {
    let page = page();
    let enabled = |name: &str, values: &BTreeMap<&'static str, Json>| {
        let when = &control(&page, name)["enabledWhen"];
        assert!(when.is_object(), "{name} has no enabledWhen");
        state_holds(when, values)
    };
    // Exposure: manual has no flicker and no slow-in-dark.
    for (word, file) in [
        ("auto", "exposure = \"auto\"\n"),
        ("lock", "exposure = \"lock\"\n"),
        (
            "manual",
            "exposure = \"manual\"\nexposure-us = 10000\ngain = 1\n",
        ),
    ] {
        let settings = settings_of(file);
        assert_eq!(
            matches!(settings.exposure, ExposureMode::Manual { .. }),
            word == "manual",
            "{word}"
        );
        for (name, key) in [("flicker", Key::Flicker), ("slow-in-dark", Key::SlowInDark)] {
            let reason = key.no_effect(&settings, true);
            assert_eq!(
                enabled(name, &given(&[("exposure", json!(word))])),
                reason.is_none(),
                "{name} under exposure {word}"
            );
            if word == "manual" {
                assert_eq!(reason, Some(NoEffect::ExposureManual));
            }
        }
    }
    // The pattern field: a sensor that has none (`no`) greys `site-pattern`.
    let balanced = settings_of("treatment = \"balanced\"\n");
    for (word, field) in [("yes", true), ("no", false), ("unknown", true)] {
        let reason = Key::SitePattern.no_effect(&balanced, field);
        assert_eq!(
            enabled("site-pattern", &given(&[("state-quad", json!(word))])),
            reason.is_none(),
            "site-pattern with quad {word}"
        );
        if word == "no" {
            assert_eq!(reason, Some(NoEffect::NoPattern));
        }
    }
    // The digital gain: a sensor with none (`no`) greys the choice.
    for (word, active) in [("yes", true), ("no", false), ("unknown", true)] {
        assert_eq!(
            enabled("digital-gain", &given(&[("state-digital", json!(word))])),
            active,
            "digital-gain with digital {word}"
        );
    }
    // Each is said in the words the owner validated, in both languages.
    let reasons = [
        (
            "flicker",
            "$camera.flicker.disabledReason",
            "Sans effet en exposition manuelle.",
            "No effect with manual exposure.",
        ),
        (
            "slow-in-dark",
            "$camera.slowInDark.disabledReason",
            "Sans effet en exposition manuelle.",
            "No effect with manual exposure.",
        ),
        (
            "site-pattern",
            "$camera.sitePattern.disabledReason",
            "Ce capteur n’a pas de motif à corriger.",
            "This sensor has no pattern to correct.",
        ),
        (
            "digital-gain",
            "$camera.digitalGain.disabledReason",
            "Ce capteur n’a pas de gain numérique.",
            "This sensor has no digital gain.",
        ),
    ];
    for (name, key, fr, en) in reasons {
        assert_eq!(control(&page, name)["disabledReason"], key, "{name}");
        for (language, catalog) in catalogs() {
            let want = if language == "fr" { fr } else { en };
            assert_eq!(text(&catalog, key), Some(want), "{language} {key}");
        }
    }
    // Nothing else is greyed, and nothing greys on a state of the provider
    // but the two facts of the sensor.
    let greyed: BTreeSet<&str> = controls(&page)
        .into_iter()
        .filter(|control| control.get("enabledWhen").is_some())
        .map(|control| control["key"].as_str().expect("a greyed control's key"))
        .collect();
    assert_eq!(
        greyed,
        BTreeSet::from(["flicker", "slow-in-dark", "site-pattern", "digital-gain"])
    );
    for section in page["sections"].as_array().unwrap() {
        assert!(section.get("enabledWhen").is_none(), "{}", section["id"]);
    }
    for control in controls(&page) {
        let Some(when) = control.get("enabledWhen") else {
            continue;
        };
        let keys = condition_keys(when);
        assert!(!keys.contains("state-reason"), "{keys:?}");
        assert!(
            keys.iter()
                .all(|key| matches!(key.as_str(), "exposure" | "state-quad" | "state-digital")),
            "{keys:?}"
        );
    }
    // A state key is never in a `condition` of a control that writes: the
    // control would disappear where the daemon does not answer.
    for control in keyed_controls(&page) {
        let keys = condition_keys(&control["condition"]);
        assert!(
            keys.iter().all(|key| !key.starts_with("state-")),
            "{}: {keys:?}",
            control["key"]
        );
    }
}

/// A `disabledReason` goes with an `enabledWhen` and the other way round: a
/// reason with no condition is never seen, a condition with no reason greys a
/// control without saying why.
#[test]
fn a_disabled_reason_is_never_on_a_control_without_enabled_when() {
    let page = page();
    let mut checked = 0;
    for control in controls(&page) {
        let label = control["key"].as_str().unwrap_or("an info line");
        assert_eq!(
            control.get("disabledReason").is_some(),
            control.get("enabledWhen").is_some(),
            "{label}: enabledWhen and disabledReason go together"
        );
        checked += usize::from(control.get("enabledWhen").is_some());
    }
    assert_eq!(checked, 4);
}

/// Every state key the page reads is one the provider answers, and every
/// state key the provider answers is read by the page (a key nobody reads is
/// a batch of reads for nothing): `get` answers a word of the key's set for
/// each, whatever the daemon says.
#[test]
fn every_state_key_the_page_reads_is_one_the_provider_answers() {
    let mut named = BTreeSet::new();
    page_keys(&page(), &mut named);
    let state: BTreeSet<&str> = named
        .iter()
        .map(String::as_str)
        .filter(|name| name.starts_with("state-"))
        .collect();
    let answered: BTreeSet<&str> = provider::STATE_KEYS.into_iter().collect();
    assert_eq!(state, answered, "the page's state keys, the provider's");
    let line = json!({
        "hyprnuxProvider": 1,
        "id": 1,
        "op": "get",
        "params": {
            "format": provider::FORMAT,
            "options": {},
            "bytes": null,
            "keys": state,
        },
    })
    .to_string();
    let mut provider = Provider::with_folders(
        None,
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        )),
    );
    let values = provider.answer(&line)["result"]["values"].clone();
    for (key, words) in provider::STATE_VALUES {
        let word = values[key]
            .as_str()
            .unwrap_or_else(|| panic!("{key}: {values}"));
        assert!(words.contains(&word), "{key} answered {word}");
    }
}

/// Every value a condition or an `info` option names for a state key is a
/// word the provider answers: a typo would hide a notice for good.
#[test]
fn every_state_value_a_condition_names_is_one_the_provider_gives() {
    fn walk(value: &Json, found: &mut Vec<(String, String)>) {
        match value {
            Json::Array(items) => items.iter().for_each(|item| walk(item, found)),
            Json::Object(fields) => {
                if let Some(key) = fields.get("key").and_then(Json::as_str) {
                    if key.starts_with("state-") {
                        for form in ["eq", "ne", "in"] {
                            let words: Vec<&Json> = match fields.get(form) {
                                Some(Json::Array(list)) => list.iter().collect(),
                                Some(word) => vec![word],
                                None => vec![],
                            };
                            for word in words {
                                let word = word.as_str().expect("a state word is text");
                                found.push((key.to_owned(), word.to_owned()));
                            }
                        }
                        // The words an info line gives a label to.
                        let options = fields.get("options").and_then(Json::as_array);
                        for option in options.into_iter().flatten() {
                            let word = option["value"].as_str().expect("an option's value");
                            found.push((key.to_owned(), word.to_owned()));
                        }
                    }
                }
                fields.values().for_each(|field| walk(field, found));
            }
            _ => {}
        }
    }
    let mut found = Vec::new();
    walk(&page(), &mut found);
    assert!(found.len() >= 20, "{} state words named", found.len());
    for (key, word) in found {
        let (_, words) = provider::STATE_VALUES
            .iter()
            .find(|(name, _)| *name == key)
            .unwrap_or_else(|| panic!("{key}: not a state key"));
        assert!(words.contains(&word.as_str()), "{key} = {word}");
    }
}

/// Each reason the daemon writes (and the two the provider adds) has its
/// notice, or none on purpose: `ok` and `unknown` show nothing; the five a
/// camera is not handled for (the four of the graph and the driver guard's)
/// each say what is wrong, and four of them add one line of advice (a model
/// not handled yet has none); no daemon and a busy graph show one line each.
/// A word with no label would show raw, so each line has an option for each
/// word it shows.
#[test]
fn every_reason_of_the_daemon_has_its_notice_or_none() {
    let page = page();
    let status: Vec<&Json> = infos(&page)
        .into_iter()
        .filter(|info| {
            condition_keys(&info["condition"]) == BTreeSet::from(["state-reason".to_owned()])
        })
        .collect();
    assert_eq!(status.len(), 2, "the status line and the advice line");
    let (line, advice) = (status[0], status[1]);
    assert_eq!(line["key"], "state-reason");
    assert_eq!(advice["key"], "state-reason");
    let mut words: Vec<&str> = Reason::ALL.iter().map(|reason| reason.word()).collect();
    words.extend(["no-daemon", "unknown"]);
    let set = provider::STATE_VALUES[0].1;
    assert_eq!(
        words.iter().copied().collect::<BTreeSet<_>>(),
        set.iter().copied().collect::<BTreeSet<_>>(),
        "the words of state-reason are the daemon's and two more"
    );
    // The label a line gives a word, if it gives one.
    let label_in = |info: &Json, word: &str| -> Option<String> {
        info["options"]
            .as_array()
            .unwrap()
            .iter()
            .find(|option| option["value"] == word)
            .map(|option| option["label"].as_str().unwrap().to_owned())
    };
    for word in words {
        let values = given(&[("state-reason", json!(word))]);
        let silent = matches!(word, "ok" | "unknown");
        assert_eq!(
            state_holds(&line["condition"], &values),
            !silent,
            "{word}: the status line"
        );
        // The line that words the reason has a label for it.
        assert_eq!(
            label_in(line, word).is_some(),
            !silent,
            "{word}: a label, or none to show"
        );
        // The advice: for the four a restart or an update may mend.
        let advised = matches!(word, "no-camera" | "unread" | "link-off" | "stock-driver");
        assert_eq!(
            state_holds(&advice["condition"], &values),
            advised,
            "{word}: the advice line"
        );
        assert_eq!(label_in(advice, word).is_some(), advised, "{word}");
    }
    // The labels: one for each reason of a camera not handled, and the
    // advice that goes with it.
    for (word, said, advised) in [
        ("no-camera", "noCamera", Some("adviceUpdate")),
        ("unread", "unread", Some("adviceRestart")),
        ("link-off", "linkOff", Some("adviceRestart")),
        ("unknown-part", "unknownPart", None),
        ("stock-driver", "stockDriver", Some("adviceUpdate")),
    ] {
        assert_eq!(
            label_in(line, word),
            Some(format!("$camera.status.{said}")),
            "{word}"
        );
        assert_eq!(
            label_in(advice, word),
            advised.map(|name| format!("$camera.status.{name}")),
            "{word}"
        );
    }
    assert_eq!(
        label_in(line, "no-daemon").as_deref(),
        Some("$camera.status.noDaemon")
    );
    assert_eq!(
        label_in(line, "busy").as_deref(),
        Some("$camera.status.busy")
    );
    // The texts of the state of the camera are in both catalogs, short and
    // without a no-break space.
    for (language, catalog) in catalogs() {
        for name in [
            "noCamera",
            "linkOff",
            "unread",
            "unknownPart",
            "stockDriver",
            "adviceUpdate",
            "adviceRestart",
        ] {
            let key = format!("$camera.status.{name}");
            let shown = text(&catalog, &key).unwrap_or_else(|| panic!("{language}: no {key}"));
            assert!(
                shown.split_whitespace().count() <= SHORT_WORDS,
                "{language} {key}"
            );
            assert!(shown.chars().count() <= SHORT_CHARS, "{language} {key}");
            assert!(!shown.contains(['\u{a0}', '\u{202f}']), "{language} {key}");
        }
    }
}

/// The other notices show where they apply and nowhere else: the sensor's own
/// starting values (`state-defaults` is `sensor`), colours not calibrated
/// (`state-colour` is `free`), the note of the free colours (always), a gain
/// the sensor cannot reach (manual exposure and `state-clamp` yes), a digital
/// level too high (`2x` and `4x`), each at the place the owner asked for.
#[test]
fn the_notices_show_only_where_they_apply() {
    let page = page();
    let section_of = |value: &str| -> String {
        page["sections"]
            .as_array()
            .unwrap()
            .iter()
            .find(|section| {
                section["controls"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|control| control["value"] == value)
            })
            .unwrap_or_else(|| panic!("{value}: in no section"))["id"]
            .as_str()
            .unwrap()
            .to_owned()
    };
    // The sensor's own defaults, at the head of « Image ».
    let defaults = notice(&page, "$camera.status.sensorDefaults");
    assert_eq!(section_of("$camera.status.sensorDefaults"), "image");
    for (word, shows) in [("sensor", true), ("common", false)] {
        let values = given(&[("state-defaults", json!(word))]);
        assert_eq!(
            state_holds(&defaults["condition"], &values),
            shows,
            "{word}"
        );
    }
    // Colours not calibrated, at the head of « Color tuning ».
    let colour = notice(&page, "$camera.status.colourFree");
    assert_eq!(section_of("$camera.status.colourFree"), "colour");
    for (word, shows) in [("free", true), ("file", false), ("unknown", false)] {
        let values = given(&[("state-colour", json!(word))]);
        assert_eq!(state_holds(&colour["condition"], &values), shows, "{word}");
    }
    // The free colours' note: always, at the head of its section.
    let free = notice(&page, "$camera.freeColour.note");
    assert!(free.get("condition").is_none());
    assert_eq!(section_of("$camera.freeColour.note"), "freeColour");
    // A gain the sensor cannot reach: manual exposure and a clamp.
    let clamp = notice(&page, "$camera.gain.clampNote");
    for (exposure, state, shows) in [
        ("manual", "yes", true),
        ("manual", "no", false),
        ("manual", "unknown", false),
        ("auto", "yes", false),
        ("lock", "yes", false),
    ] {
        let values = given(&[("exposure", json!(exposure)), ("state-clamp", json!(state))]);
        assert_eq!(
            state_holds(&clamp["condition"], &values),
            shows,
            "{exposure}, clamp {state}"
        );
    }
    // Under the gain, in « Exposure ».
    let exposure: Vec<&Json> = page["sections"]
        .as_array()
        .unwrap()
        .iter()
        .find(|section| section["id"] == "exposure")
        .unwrap()["controls"]
        .as_array()
        .unwrap()
        .iter()
        .collect();
    let gain_at = exposure.iter().position(|c| c["key"] == "gain").unwrap();
    let note_at = exposure
        .iter()
        .position(|c| c["value"] == "$camera.gain.clampNote")
        .unwrap();
    assert_eq!(note_at, gain_at + 1);
    // A digital level too high: the two levels above 1x, under the choice.
    let level = notice(&page, "$camera.digitalGain.clampNote");
    for (word, shows) in [
        ("sensor", false),
        ("unity", false),
        ("2x", true),
        ("4x", true),
    ] {
        let values = given(&[("digital-gain", json!(word))]);
        assert_eq!(state_holds(&level["condition"], &values), shows, "{word}");
    }
    let noise: Vec<&Json> = page["sections"]
        .as_array()
        .unwrap()
        .iter()
        .find(|section| section["id"] == "noise")
        .unwrap()["controls"]
        .as_array()
        .unwrap()
        .iter()
        .collect();
    let last = noise.len() - 1;
    assert_eq!(noise[last]["value"], "$camera.digitalGain.clampNote");
    assert_eq!(noise[last - 1]["key"], "digital-gain");
    // The notices of the state of the camera head « Preview », above its
    // action.
    let preview = &page["sections"][0];
    assert_eq!(preview["id"], "preview");
    let controls = preview["controls"].as_array().unwrap();
    assert_eq!(controls[0]["key"], "state-reason");
    assert_eq!(controls[1]["key"], "state-reason");
    assert_eq!(
        controls[1]["options"][0]["label"],
        "$camera.status.adviceUpdate"
    );
    assert_eq!(controls[2]["type"], "action");
}

/// « Free colors »: a section of its own right after « Color tuning », with
/// its note first and the eight keys that had no control, each a slider at
/// the neutral value, in the order of the reader's keys; no label under a
/// slider's ends (the text of each is its own).
#[test]
fn the_free_colour_section_follows_the_colour_one_with_its_eight_keys() {
    let page = page();
    let ids: Vec<&str> = page["sections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|section| section["id"].as_str().unwrap())
        .collect();
    let at = ids.iter().position(|id| *id == "freeColour").unwrap();
    assert_eq!(ids[at - 1], "colour");
    let section = &page["sections"][at];
    assert_eq!(section["title"], "$camera.sections.freeColour");
    assert_eq!(section["advanced"], true);
    assert_eq!(section["reset"], true);
    let controls = section["controls"].as_array().unwrap();
    assert_eq!(controls[0]["type"], "info");
    let eight: Vec<&str> = controls[1..]
        .iter()
        .map(|control| control["key"].as_str().unwrap())
        .collect();
    let from_all: Vec<&str> = Key::ALL
        .iter()
        .map(|key| key.name())
        .filter(|name| matches!(*name, "red-gain" | "blue-gain") || name.starts_with("mix-"))
        .collect();
    assert_eq!(eight, from_all);
    assert_eq!(eight.len(), 8);
    for control in &controls[1..] {
        assert_eq!(control["type"], "slider");
        assert!(control.get("labels").is_none() && control.get("minLabel").is_none());
        assert!(control.get("condition").is_none());
        assert!(control.get("defaultWhen").is_none());
        let neutral = if control["key"].as_str().unwrap().ends_with("-gain") {
            1
        } else {
            0
        };
        assert!(same(&control["default"], &json!(neutral)), "{control}");
    }
}

/// The preview's results: every code the launcher returns has its message,
/// in both languages, the text the owner validated (the codes 2 and 7 are the
/// launcher's usage error and a Hyprland that does not answer; 5 reads « no
/// camera available right now »).
#[test]
fn the_launcher_results_are_all_in_both_catalogs() {
    let page = page();
    let results = page["actions"]["preview.open"]["results"]
        .as_object()
        .expect("the preview's results");
    let codes: BTreeSet<&str> = results.keys().map(String::as_str).collect();
    assert_eq!(codes, BTreeSet::from(["0", "1", "2", "3", "5", "6", "7"]));
    let want = [
        (
            "2",
            "$camera.preview.results.usage",
            "L’aperçu a rencontré un problème.",
            "Preview ran into a problem.",
        ),
        (
            "5",
            "$camera.preview.results.noCamera",
            "Aucune caméra disponible pour l’instant.",
            "No camera available right now.",
        ),
        (
            "7",
            "$camera.preview.results.hyprRefused",
            "Hyprland ne répond pas à l’aperçu.",
            "Hyprland did not answer the preview.",
        ),
    ];
    for (code, key, fr, en) in want {
        assert_eq!(results[code], key, "code {code}");
        for (language, catalog) in catalogs() {
            let want = if language == "fr" { fr } else { en };
            assert_eq!(text(&catalog, key), Some(want), "{language} {key}");
        }
    }
    for (code, key) in results {
        for (language, catalog) in catalogs() {
            let shown = text(&catalog, key.as_str().unwrap());
            assert!(shown.is_some(), "{language}: code {code} has no text");
        }
    }
}

// ---------------------------------------------------------------------------
// The sensor calibration page.

fn sensor_page() -> Json {
    serde_json::from_str(SENSOR_PAGE).unwrap()
}

/// The values the sensor page edits, in order: its text controls' keys.
fn sensor_keys(page: &Json) -> Vec<&str> {
    controls(page)
        .into_iter()
        .filter(|control| control["type"] == "text")
        .map(|control| control["key"].as_str().expect("a text control's key"))
        .collect()
}

/// A provider over the package's own files, with no computer file, no user
/// folder and no daemon.
fn sensor_provider() -> Provider {
    Provider::with_folders(
        Some(PathBuf::from(SHIPPED_DATA)),
        PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/no-computer-folder"
        )),
    )
}

/// One request of the sensor format on a file (`None`: no file yet), with
/// the one more parameter the op takes (`keys` or `edits`).
fn sensor_request(op: &str, file: Option<&str>, more: (&str, Json)) -> String {
    let mut params = json!({
        "format": provider::SENSOR_FORMAT,
        "options": {},
        "bytes": file.map(|text| provider::base64_encode(text.as_bytes())),
    });
    params[more.0] = more.1;
    json!({ "hyprnuxProvider": 1, "id": 1, "op": op, "params": params }).to_string()
}

/// The file an `apply` of the sensor format gives back.
fn sensor_saved(file: Option<&str>, edits: Json) -> String {
    let answer = sensor_provider().answer(&sensor_request("apply", file, ("edits", edits)));
    let bytes = answer["result"]["bytes"]
        .as_str()
        .unwrap_or_else(|| panic!("{answer}"));
    String::from_utf8(provider::base64_decode(bytes).unwrap()).unwrap()
}

/// The sensor page is a page of its own (the camera's stays as it is): it
/// asks for what it uses and nothing more, reads its file through the same
/// program as the camera page under its own format, shows only while a
/// camera with this sensor is served, and is an advanced-only page.
#[test]
fn the_sensor_page_is_a_page_of_its_own_over_the_same_provider() {
    let camera = page();
    let sensor = sensor_page();
    assert_eq!(sensor["schemaVersion"], json!(1));
    // A provider, no action and no choice taken from one.
    assert_eq!(sensor["requires"], json!(["providers@1"]));
    assert!(sensor.get("actions").is_none());
    assert_eq!(sensor["app"], camera["app"]);
    assert_eq!(sensor["id"], json!("camera-sensor"));
    assert_ne!(sensor["id"], camera["id"]);
    assert_eq!(sensor["category"], camera["category"]);
    assert!(sensor["order"].as_u64() > camera["order"].as_u64());
    // Its file is the user's file of the sensor, in the camera's folder.
    assert_eq!(
        sensor["configFile"],
        json!(format!(
            "~/.config/hyprnux/camera/{}/{}",
            tuning::DIR,
            tuning::file_name("ov08x40")
        ))
    );
    assert_eq!(sensor["configFormat"], json!(provider::SENSOR_FORMAT));
    // The one program, with its hash (the package checks it against the
    // wrapper it installs): only the format's name differs.
    let declared = sensor["providers"].as_object().expect("providers");
    let names: Vec<&str> = declared.keys().map(String::as_str).collect();
    assert_eq!(names, [provider::SENSOR_FORMAT]);
    assert_eq!(
        declared[provider::SENSOR_FORMAT],
        camera["providers"][provider::FORMAT]
    );
    // Only while the camera served has this sensor.
    assert_eq!(
        sensor["condition"],
        json!({ "key": provider::SENSOR_STATE_KEY, "eq": "ov08x40" })
    );
    // Advanced only, each section with its way back to the supplied values.
    let sections = sensor["sections"].as_array().expect("sections");
    assert_eq!(sections.len(), 5);
    for section in sections {
        assert_eq!(section["advanced"], json!(true), "{}", section["id"]);
        assert_eq!(section["reset"], json!(true), "{}", section["id"]);
    }
}

/// Every value the page edits is a key of the sensor files, once, labelled
/// with its temperature where it has one; every matrix the package ships has
/// its row; a section's reset (each of its keys taken out in one save) is
/// accepted by the provider and leaves the other sections' lines alone.
#[test]
fn every_value_the_sensor_page_edits_is_a_key_of_the_sensor_files() {
    let page = sensor_page();
    let keys = sensor_keys(&page);
    assert_eq!(keys.len(), 21, "{keys:?}");
    let once: BTreeSet<&str> = keys.iter().copied().collect();
    assert_eq!(once.len(), keys.len(), "a key twice: {keys:?}");
    for key in &keys {
        assert!(tuning::knows(key), "{key} is no key of the sensor files");
        // Another file than the camera's: its reader has no such key.
        assert!(Key::from_name(key).is_none(), "{key}");
    }
    for control in keyed_controls(&page) {
        let key = control["key"].as_str().unwrap();
        let kelvin = key
            .strip_prefix("ccm-")
            .or_else(|| key.strip_prefix("locus-"))
            .filter(|rest| rest.bytes().all(|b| b.is_ascii_digit()));
        if let Some(kelvin) = kelvin {
            assert_eq!(control["label"], json!(format!("{kelvin} K")), "{key}");
        }
    }
    // A matrix added to the package's file with no row here is one nobody
    // could see or change.
    for line in SENSOR_TOML.lines() {
        let Some((key, _)) = line.split_once(" = ") else {
            continue;
        };
        let at = key.strip_prefix("ccm-").unwrap_or("");
        if !at.is_empty() && at.bytes().all(|b| b.is_ascii_digit()) {
            assert!(keys.contains(&key), "{key} has no row on the page");
        }
    }
    // The reset of a section: every key of it out, in one save.
    let file = "noise-k = 3.5\nblack-level = [60, 61, 62, 63]\nshading-strength = 0.5\n";
    for section in page["sections"].as_array().unwrap() {
        let own: Vec<&str> = section["controls"]
            .as_array()
            .expect("controls")
            .iter()
            .filter(|control| control["type"] == "text")
            .map(|control| control["key"].as_str().expect("a text control's key"))
            .collect();
        assert!(!own.is_empty(), "{}", section["id"]);
        let edits: Vec<Json> = own
            .iter()
            .map(|key| json!({ "key": key, "delete": true }))
            .collect();
        let kept: String = file
            .lines()
            .filter(|line| !own.contains(&line.split(" = ").next().unwrap()))
            .map(|line| format!("{line}\n"))
            .collect();
        assert_eq!(
            sensor_saved(Some(file), json!(edits)),
            kept,
            "{}",
            section["id"]
        );
    }
}

/// Each value is followed by a line naming where it comes from, shown only
/// for the words the provider answers a level with (`none`: nothing to say),
/// each in its own text.
#[test]
fn each_value_of_the_sensor_page_names_its_source_in_the_providers_words() {
    let page = sensor_page();
    let all = controls(&page);
    let shown: Vec<&str> = provider::SOURCE_WORDS
        .into_iter()
        .filter(|word| *word != "none")
        .collect();
    assert_eq!(shown, ["package", "computer", "user"]);
    let mut lines = 0;
    for (at, control) in all.iter().enumerate() {
        if control["type"] != "text" {
            continue;
        }
        let key = control["key"].as_str().unwrap();
        let source = format!("{}{key}", provider::SOURCE_PREFIX);
        let next = all.get(at + 1).unwrap_or_else(|| panic!("{key}: no line"));
        assert_eq!(next["type"], json!("info"), "{key}");
        assert_eq!(next["key"], json!(source), "{key}");
        assert_eq!(
            next["condition"],
            json!({ "key": source, "in": shown }),
            "{key}"
        );
        let options = next["options"].as_array().expect("options");
        assert_eq!(options.len(), shown.len(), "{key}");
        for (option, word) in options.iter().zip(&shown) {
            assert_eq!(option["value"], json!(word), "{key}");
            assert_eq!(
                option["label"],
                json!(format!("$camera.sensor.source.{word}")),
                "{key}"
            );
        }
        lines += 1;
    }
    assert_eq!(lines, 21);
}

/// Through its provider and with the package's files alone, the page reads
/// what the camera uses: nothing of the user's in a field, a value in force
/// for every value some level gives (and only those), each of them a source
/// the page words, and no sensor served.
#[test]
fn the_sensor_page_reads_the_package_values_through_its_provider() {
    let page = sensor_page();
    let keys = sensor_keys(&page);
    let mut asked: Vec<String> = keys.iter().map(|key| (*key).to_owned()).collect();
    asked.extend(
        keys.iter()
            .map(|key| format!("{}{key}", provider::SOURCE_PREFIX)),
    );
    asked.push(provider::SENSOR_STATE_KEY.to_owned());
    let answer = sensor_provider().answer(&sensor_request("get", None, ("keys", json!(asked))));
    let result = &answer["result"];
    let (values, defaults) = (&result["values"], &result["defaults"]);
    assert_eq!(values[provider::SENSOR_STATE_KEY], json!("none"));
    let mut shown = 0;
    for key in &keys {
        assert_eq!(values[*key], Json::Null, "{key}");
        let source = values[format!("{}{key}", provider::SOURCE_PREFIX)]
            .as_str()
            .unwrap_or_else(|| panic!("{key}: {answer}"));
        assert!(provider::SOURCE_WORDS.contains(&source), "{key}: {source}");
        // Nobody set a value here: the package's, or none at all.
        assert!(source == "package" || source == "none", "{key}: {source}");
        let default = defaults.get(*key).and_then(Json::as_str);
        assert_eq!(default.is_some(), source == "package", "{key}");
        let Some(default) = default else { continue };
        shown += 1;
        let numbers: Vec<&str> = default.split(", ").collect();
        assert!(
            numbers.iter().all(|number| number.parse::<f64>().is_ok()),
            "{key}: {default}"
        );
        let count = if key.starts_with("ccm-") {
            9
        } else if *key == "black-level" {
            4
        } else {
            1
        };
        assert_eq!(numbers.len(), count, "{key}: {default}");
    }
    // The ten matrices and the three measured values of the sensor file.
    assert!(shown >= 13, "{shown} values in force");
}

/// Every text of the page is in both catalogs, short and free of file, key
/// and protocol names; the ones the owner validated are exact.
#[test]
fn every_text_of_the_sensor_page_is_in_both_catalogs_and_the_validated_ones_are_exact() {
    let page = sensor_page();
    let mut names = BTreeSet::new();
    page_texts(&page, &mut names);
    assert_eq!(names.len(), 17, "{names:?}");
    for (language, catalog) in catalogs() {
        for name in &names {
            let shown = text(&catalog, name).unwrap_or_else(|| panic!("{language} has no {name}"));
            assert!(
                shown.split_whitespace().count() <= SHORT_WORDS,
                "{language} {name}: {} words",
                shown.split_whitespace().count()
            );
            assert!(
                shown.chars().count() <= SHORT_CHARS,
                "{language} {name}: {} characters",
                shown.chars().count()
            );
            let lower = shown.to_lowercase();
            for word in [
                "toml", "yaml", "json", "ccm", "locus", "ov08x40", "provider",
            ] {
                assert!(!lower.contains(word), "{language} {name} says {word}");
            }
        }
    }
    let validated = [
        (
            "$camera.sensor.name",
            "Étalonnage du capteur",
            "Sensor calibration",
        ),
        (
            "$camera.sensor.intro",
            "Valeurs utilisées par votre caméra",
            "Values your camera uses",
        ),
        (
            "$camera.sensor.source.package",
            "Fournie par le paquet",
            "Supplied by the package",
        ),
        (
            "$camera.sensor.source.computer",
            "Réglée pour cet ordinateur",
            "Set for this computer",
        ),
        (
            "$camera.sensor.source.user",
            "Réglée par vous",
            "Set by you",
        ),
        (
            "$camera.sensor.sections.colour",
            "Correction des couleurs à cette température",
            "Colour correction at this temperature",
        ),
        (
            "$camera.sensor.sections.white",
            "Balance des blancs à cette température",
            "White balance at this temperature",
        ),
        (
            "$camera.sensor.sections.shading",
            "Assombrissement des coins",
            "Corner darkening",
        ),
        (
            "$camera.sensor.sections.black",
            "Niveau de noir",
            "Black level",
        ),
        (
            "$camera.sensor.sections.noise",
            "Bruit du capteur",
            "Sensor noise",
        ),
    ];
    for (key, fr, en) in validated {
        assert!(names.contains(key), "{key} is not on the page");
        for (language, catalog) in catalogs() {
            let want = if language == "fr" { fr } else { en };
            assert_eq!(text(&catalog, key), Some(want), "{language} {key}");
        }
    }
    // The black level is one value: its row carries its section's title.
    let black = &page["sections"][3];
    assert_eq!(black["title"], black["controls"][0]["label"]);
}

/// Settings reads the page's keys in one batch only if `list` announces them
/// all: every value the sensor page edits is listed for a missing file, and
/// the two kinds of key only `get` answers (the sources and the sensor
/// served) are not, as with the camera page's state keys.
#[test]
fn the_sensor_provider_lists_every_value_the_sensor_page_edits() {
    let page = sensor_page();
    let answer = sensor_provider().answer(&sensor_request("list", None, ("options", json!({}))));
    let listed: BTreeSet<String> = answer["result"]["keys"]
        .as_array()
        .expect("a list result")
        .iter()
        .map(|key| key.as_str().expect("a key name").to_owned())
        .collect();
    for key in sensor_keys(&page) {
        assert!(listed.contains(key), "{key} is edited, not listed");
    }
    for key in &listed {
        assert!(
            !key.starts_with(provider::SOURCE_PREFIX) && key != provider::SENSOR_STATE_KEY,
            "list names {key}"
        );
    }
}
