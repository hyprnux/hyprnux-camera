//! The `settings` command, run as the real binary on test folders: golden
//! outputs (each source named, each note printed) and each exit status.
//!
//! The binary runs with an empty environment and a Vulkan loader pointed at
//! nothing: a run that touched a GPU would fail. No camera node, no socket
//! and no daemon is involved; the command reads the files it is given.
//!
//! Set `HYPRNUX_UPDATE_GOLDEN=1` to rewrite the golden files from the
//! outputs (then read the diff).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;

const BIN: &str = env!("CARGO_BIN_EXE_hyprnux-camera-stack-tool");
/// The shipped file, as the package installs it.
const SHIPPED: &str = include_str!("../../../data/config.toml");
/// The package's presets folder.
const PRESETS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/presets");
/// The shipped per-sensor file.
const SENSOR: &str = include_str!("../../../data/sensors/ov08x40.toml");
/// The two pages, which show real outputs of the command.
const PAGE_EN: &str = include_str!("../../../docs/config.md");
const PAGE_FR: &str = include_str!("../../../docs/config.fr.md");

/// The three levels of the page's example: a computer a little brighter at
/// 60 Hz, one user on the economy treatment with a typo and a key of the
/// other stack.
const MACHINE: &str = "# Half a stop over the shipped 0.75, and 60 Hz mains, for every user.\n\
                       brightness = 1.25\nflicker = \"60\"\n";
const USER: &str =
    "# My own camera.\ntreatment = \"light\"\nsaturation = 1.2\ncontrst = 1.1\nlook = \"p1\"\n";

/// A test world: the three folders under one fresh base, laid out like an
/// installation (`usr/share`, `etc`, `home/.config`).
struct World {
    base: PathBuf,
}

impl World {
    fn new(name: &str) -> World {
        let root = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let count = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let base = root.join(format!(
            "settings-{name}-{}-{stamp}-{count}",
            std::process::id()
        ));
        let world = World { base };
        for dir in [world.shipped(), world.machine(), world.user()] {
            std::fs::create_dir_all(dir).expect("create the test folder");
        }
        world
    }

    fn home(&self) -> PathBuf {
        self.base.join("home")
    }

    fn shipped(&self) -> PathBuf {
        self.base.join("usr/share/hyprnux/camera")
    }

    fn machine(&self) -> PathBuf {
        self.base.join("etc/hyprnux/camera")
    }

    fn user(&self) -> PathBuf {
        self.home().join(".config/hyprnux/camera")
    }

    fn write(&self, dir: PathBuf, name: &str, text: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, text).expect("write the test file");
        path
    }

    /// Runs the tool: the exit status and stdout, with the base folder
    /// turned into the install paths so that the text reads as on a
    /// computer.
    fn run(&self, args: &[&str]) -> (i32, String, String) {
        let output = Command::new(BIN)
            .arg("settings")
            .args(args)
            .env_clear()
            .env("HOME", self.home())
            .env("VK_ICD_FILENAMES", "/nonexistent/icd.json")
            .output()
            .expect("run the tool");
        let base = self.base.display().to_string();
        let normal = |bytes: &[u8]| {
            String::from_utf8_lossy(bytes)
                .replace(&format!("{base}/usr/share"), "/usr/share")
                .replace(&format!("{base}/etc"), "/etc")
        };
        (
            output.status.code().expect("exit status"),
            normal(&output.stdout),
            normal(&output.stderr),
        )
    }

    /// The command `settings` with this world's folders as the flags.
    fn show(&self, extra: &[&str]) -> (i32, String, String) {
        let (data, config) = (self.shipped(), self.machine());
        let mut args = vec![
            "--data-dir".to_owned(),
            data.display().to_string(),
            "--config-dir".to_owned(),
            config.display().to_string(),
        ];
        args.extend(extra.iter().map(|a| (*a).to_owned()));
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        self.run(&args)
    }

    fn check(&self, file: &Path) -> (i32, String, String) {
        self.run(&["--check", &file.display().to_string()])
    }
}

/// Compares `actual` with the golden file `name`.
fn golden(name: &str, actual: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(name);
    if std::env::var_os("HYPRNUX_UPDATE_GOLDEN").is_some() {
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("create tests/golden");
        std::fs::write(&path, actual).expect("write the golden file");
    }
    let expected = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} (HYPRNUX_UPDATE_GOLDEN=1 writes it)",
            path.display()
        )
    });
    assert_eq!(actual, expected, "golden {name}");
}

/// The page's example block: the command line and its output.
fn command_block(command: &str, output: &str) -> String {
    format!("$ {command}\n{output}")
}

/// A world with the shipped file, the page's machine file and user file.
fn installed() -> World {
    let world = World::new("installed");
    world.write(world.shipped(), "config.toml", SHIPPED);
    world.write(world.machine(), "config.toml", MACHINE);
    world.write(world.user(), "config.toml", USER);
    world
}

#[test]
fn every_value_is_printed_with_the_file_it_comes_from() {
    let world = installed();
    let (status, text, errors) = world.show(&[]);
    assert_eq!((status, errors.as_str()), (0, ""));
    golden("show.txt", &text);
    // The sources: the user's file under ~, the machine's, the shipped one.
    // The key column fits the longest name, temporal-strength.
    assert!(
        text.contains("treatment          \"light\"     ~/.config/hyprnux/camera/config.toml\n")
    );
    assert!(text.contains("flicker            \"60\"        /etc/hyprnux/camera/config.toml\n"));
    assert!(text.contains("gamma              2.2         /usr/share/hyprnux/camera/config.toml\n"));
    assert!(text.contains("temporal-strength  1           /usr/share/hyprnux/camera/config.toml\n"));
}

#[test]
fn the_json_output_has_the_same_values_and_sources() {
    let world = installed();
    let (status, text, _) = world.show(&["--json"]);
    assert_eq!(status, 0);
    golden("show.json", &text);
    let json: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    assert_eq!(json["treatment"]["value"], "light");
    assert_eq!(json["brightness"]["value"], 1.25);
    assert_eq!(
        json["brightness"]["from"],
        "/etc/hyprnux/camera/config.toml"
    );
    assert_eq!(json["temporal"]["value"], true);
    assert_eq!(json["ignored"].as_array().map(Vec::len), Some(1));
    assert_eq!(json["other-stack"].as_array().map(Vec::len), Some(1));
}

#[test]
fn with_no_file_every_value_is_built_in() {
    let world = World::new("empty");
    let (status, text, _) = world.show(&[]);
    assert_eq!(status, 0);
    golden("show-empty.txt", &text);
    assert!(!text.contains("config.toml"));
}

#[test]
fn the_shipped_file_alone_gives_the_shipped_look() {
    let world = World::new("shipped");
    world.write(world.shipped(), "config.toml", SHIPPED);
    let (status, text, errors) = world.show(&[]);
    assert_eq!((status, errors.as_str()), (0, ""));
    golden("show-shipped.txt", &text);
    assert!(text.contains("brightness         0.75        /usr/share/hyprnux/camera/config.toml\n"));
    let (status, text, _) = world.show(&["--json"]);
    assert_eq!(status, 0);
    let json: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    assert_eq!(json["brightness"]["value"], 0.75);
}

#[test]
fn a_manual_exposure_makes_its_values_read() {
    let world = World::new("manual");
    world.write(
        world.machine(),
        "config.toml",
        "exposure = \"manual\"\nexposure-us = 20000\n",
    );
    world.write(world.user(), "config.toml", "white-balance = \"manual\"\n");
    let (status, text, _) = world.show(&[]);
    assert_eq!(status, 0);
    golden("show-manual.txt", &text);
    // Gain and the exposure time are read now; the kelvin too.
    assert!(!text.contains("read with manual only"));
}

#[test]
fn a_file_that_is_not_toml_is_named_in_the_print_and_the_levels_below_hold() {
    let world = installed();
    world.write(world.user(), "config.toml", "treatment = light\n");
    let (status, text, _) = world.show(&[]);
    assert_eq!(status, 0);
    golden("show-broken.txt", &text);
    assert!(
        text.contains("treatment          \"balanced\"  /usr/share/hyprnux/camera/config.toml\n")
    );
}

#[test]
fn the_check_names_each_key_and_each_note() {
    let world = World::new("check-notes");
    let file = world.write(
        world.user(),
        "config.toml",
        concat!(
            "# A file with one of each mistake.\n",
            "treatment = \"light\"\n",
            "brightness = 3\n",
            "contrst = 1\n",
            "flicker = 50\n",
            "temporal = \"yes\"\n",
            "kelvin = 5000.5\n",
            "look = \"p1\"\n",
            "style.name = \"p1\"\n",
            "\n",
            "[camera]\n",
            "gain = 2\n",
        ),
    );
    let (status, text, _) = world.check(&file);
    assert_eq!(status, 1);
    golden("check-notes.txt", &text);
}

#[test]
fn the_check_of_the_page_example() {
    let world = World::new("check-page");
    let file = world.write(
        world.user(),
        "config.toml",
        "# My camera.\ntreatment = \"light\"\nbrightness = 3\ncontrst = 1\nflicker = 60\n",
    );
    let (status, text, _) = world.check(&file);
    assert_eq!(status, 1);
    golden("check-page.txt", &text);
}

#[test]
fn a_good_file_checks_with_status_0() {
    let world = World::new("check-good");
    let file = world.write(
        world.user(),
        "config.toml",
        "# Lighter, and 60 Hz.\nbrightness = 0.5\nflicker = \"60\"\n# a comment\n",
    );
    let (status, text, _) = world.check(&file);
    assert_eq!(status, 0);
    golden("check-good.txt", &text);
    // The key-by-key reading is the reader's: the shipped file reads clean.
    let shipped = world.write(world.shipped(), "config.toml", SHIPPED);
    assert_eq!(world.check(&shipped).0, 0);
}

#[test]
fn a_file_that_is_not_toml_gives_status_65_and_no_key() {
    let world = World::new("check-syntax");
    let file = world.write(
        world.user(),
        "config.toml",
        "# Quotes are missing.\ntreatment = light\nbrightness = 0.5\n",
    );
    let (status, text, _) = world.check(&file);
    assert_eq!(status, 65);
    golden("check-syntax.txt", &text);
    let bytes = world.user().join("bytes.toml");
    std::fs::write(&bytes, b"treatment = \"l\xFFight\"\n").expect("write the bytes");
    let (status, text, _) = world.check(&bytes);
    assert_eq!(status, 65);
    assert!(text.contains("not UTF-8 text"), "{text}");
}

#[test]
fn a_file_that_cannot_be_read_gives_status_66() {
    let world = World::new("check-unreadable");
    let missing = world.user().join("missing.toml");
    let (status, text, _) = world.check(&missing);
    assert_eq!(status, 66);
    golden("check-missing.txt", &text);
    let big = world.write(world.user(), "big.toml", &"# filler\n".repeat(8192));
    let (status, text, _) = world.check(&big);
    assert_eq!(status, 66);
    golden("check-big.txt", &text);
}

#[test]
fn a_file_with_no_setting_is_not_called_good_silently() {
    let world = World::new("check-empty");
    let file = world.write(world.user(), "config.toml", "# nothing here\n");
    let (status, text, _) = world.check(&file);
    assert_eq!(status, 0);
    golden("check-empty.txt", &text);
}

#[test]
fn a_per_sensor_file_is_read_by_its_own_reader() {
    let world = World::new("check-sensor");
    let shipped = world.shipped().join("sensors");
    std::fs::create_dir_all(&shipped).expect("create the sensors folder");
    let file = world.write(shipped, "ov08x40.toml", SENSOR);
    let (status, text, _) = world.check(&file);
    assert_eq!(status, 0, "{text}");
    assert_eq!(
        text,
        "/usr/share/hyprnux/camera/sensors/ov08x40.toml: every key is good (a per-sensor file)\n"
    );
    // A bad key is named by its line; a settings key is unknown there.
    let user = world.user().join("sensors");
    std::fs::create_dir_all(&user).expect("create the sensors folder");
    let file = world.write(
        user.clone(),
        "ov08x40.toml",
        "# Mine.\nccm-fallback-kelvin = 5000\nbrightness = 1\n",
    );
    let (status, text, _) = world.check(&file);
    assert_eq!(status, 1, "{text}");
    assert!(
        text.starts_with("3  ") && text.contains("brightness"),
        "{text}"
    );
    let file = world.write(user.clone(), "ov08x40.toml", "ccm-2700 = [1, 0\n");
    assert_eq!(world.check(&file).0, 65);
    let file = world.write(user, "ov08x40.toml", "# nothing here\n");
    let (status, text, _) = world.check(&file);
    assert_eq!(status, 0);
    assert!(text.ends_with(": no setting in this file\n"), "{text}");
}

/// Writes the package's presets into the shipped presets folder; their
/// names.
fn ship_presets(world: &World) -> Vec<String> {
    let dir = world.shipped().join("presets");
    std::fs::create_dir_all(&dir).expect("create the presets folder");
    let mut names = Vec::new();
    for entry in std::fs::read_dir(PRESETS).expect("data/presets") {
        let path = entry.expect("an entry").path();
        let name = path.file_name().expect("a name").to_owned();
        std::fs::copy(&path, dir.join(&name)).expect("copy a preset");
        names.push(name.to_string_lossy().into_owned());
    }
    names.sort();
    names
}

#[test]
fn every_shipped_preset_checks_clean_as_a_preset() {
    let world = World::new("check-presets");
    let names = ship_presets(&world);
    assert_eq!(
        names,
        [
            "contrast-1.15.toml",
            "contrasted.toml",
            "faithful.toml",
            "natural.toml",
            "relief.toml",
            "vivid.toml"
        ]
    );
    for name in &names {
        let file = world.shipped().join("presets").join(name);
        let (status, text, errors) = world.check(&file);
        assert_eq!((status, errors.as_str()), (0, ""), "{name}: {text}");
        for key in ["label", "label-fr"] {
            assert!(
                text.lines()
                    .any(|line| line.split_whitespace().collect::<Vec<_>>()[1..] == [key, "ok"]),
                "{name}: {text}"
            );
        }
        // Read back: what the check reads is what the file sets, line for
        // line, and nothing is ignored.
        let source = std::fs::read_to_string(&file).expect("read the preset");
        let set = source
            .lines()
            .filter(|line| !line.starts_with('#') && line.contains(" = "))
            .count();
        assert_eq!(text.lines().count(), set, "{name}: {text}");
        assert!(!text.contains("ignored"), "{name}: {text}");
    }
    let (_, text, _) = world.check(&world.shipped().join("presets/contrast-1.15.toml"));
    golden("check-preset.txt", &text);
}

#[test]
fn a_preset_file_is_told_from_a_settings_file_by_its_folder() {
    let world = World::new("check-preset-notes");
    let dir = world.user().join("presets");
    std::fs::create_dir_all(&dir).expect("create the presets folder");
    let text = concat!(
        "# My office look.\n",
        "label = \"Bureau\"\n",
        "label-fr = 3\n",
        "preset = \"contrast-1.15\"\n",
        "contrast = 1.1\n",
        "sensor = \"OV 8\"\n",
    );
    let file = world.write(dir.clone(), "bureau.toml", text);
    let (status, shown, _) = world.check(&file);
    assert_eq!(status, 1);
    golden("check-preset-notes.txt", &shown);
    // The same lines in a settings file: the preset keys are unknown, and
    // `preset` is a good key.
    let plain = world.write(world.user(), "config.toml", text);
    let (status, shown, _) = world.check(&plain);
    assert_eq!(status, 1);
    assert!(
        shown.contains("label          ignored: unknown key"),
        "{shown}"
    );
    assert!(shown.contains("preset         ok"), "{shown}");
    // A file whose name is no preset's: said first.
    let odd = world.write(dir, "My look.toml", "label = \"x\"\ncontrast = 1\n");
    let (status, shown, _) = world.check(&odd);
    assert_eq!(status, 1);
    assert!(
        shown
            .lines()
            .next()
            .is_some_and(|line| line.contains("not a preset's file name")),
        "{shown}"
    );
}

/// The row of `key` in the print, as its words: key, value, origin.
fn row_of<'t>(text: &'t str, key: &str) -> Vec<&'t str> {
    text.lines()
        .map(|line| line.split_whitespace().collect::<Vec<_>>())
        .find(|words| words.first() == Some(&key))
        .unwrap_or_default()
}

#[test]
fn the_print_applies_the_preset_a_file_picks() {
    let world = World::new("show-preset");
    world.write(world.shipped(), "config.toml", SHIPPED);
    ship_presets(&world);
    world.write(
        world.user(),
        "config.toml",
        "preset = \"contrast-1.15\"\nsaturation = 1.1\n",
    );
    let (status, text, errors) = world.show(&[]);
    assert_eq!((status, errors.as_str()), (0, ""));
    golden("show-preset.txt", &text);
    assert_eq!(
        row_of(&text, "contrast"),
        [
            "contrast",
            "1.15",
            "/usr/share/hyprnux/camera/presets/contrast-1.15.toml"
        ]
    );
    assert_eq!(
        row_of(&text, "preset"),
        [
            "preset",
            "\"contrast-1.15\"",
            "~/.config/hyprnux/camera/config.toml"
        ]
    );
    // A user preset of the same name replaces the shipped one whole.
    let mine = world.user().join("presets");
    std::fs::create_dir_all(&mine).expect("create the presets folder");
    world.write(mine, "contrast-1.15.toml", "gamma = 2.4\n");
    let (_, text, _) = world.show(&[]);
    assert_eq!(
        row_of(&text, "contrast"),
        ["contrast", "1", "/usr/share/hyprnux/camera/config.toml"]
    );
    assert_eq!(
        row_of(&text, "gamma"),
        [
            "gamma",
            "2.4",
            "~/.config/hyprnux/camera/presets/contrast-1.15.toml"
        ]
    );
    // A preset no folder holds: noted, and not applied.
    world.write(world.user(), "config.toml", "preset = \"gone\"\n");
    let (status, text, _) = world.show(&[]);
    assert_eq!(status, 0);
    assert!(text.contains("(not applied)"), "{text}");
    assert!(text.contains("preset \"gone\" has no good file"), "{text}");
    // "none" picks none, even when the computer's file names one.
    world.write(
        world.machine(),
        "config.toml",
        "preset = \"contrast-1.15\"\n",
    );
    world.write(world.user(), "config.toml", "preset = \"none\"\n");
    let (_, text, _) = world.show(&[]);
    assert_eq!(
        row_of(&text, "contrast"),
        ["contrast", "1", "/usr/share/hyprnux/camera/config.toml"]
    );
    assert!(!text.contains("not applied"), "{text}");
}

#[test]
fn a_command_line_mistake_gives_status_2() {
    let world = World::new("usage");
    let (status, text, errors) = world.run(&["--bogus"]);
    assert_eq!((status, text.as_str()), (2, ""));
    assert!(errors.contains("usage: hyprnux-camera-stack-tool settings"));
    assert_eq!(world.run(&["--check"]).0, 2);
}

#[test]
fn both_pages_show_the_real_outputs() {
    let world = installed();
    let (_, shown, _) = world.show(&[]);
    let user_file = "~/.config/hyprnux/camera/config.toml";
    let page_world = World::new("pages");
    let good = page_world.write(
        page_world.user(),
        "config.toml",
        "# My camera.\ntreatment = \"light\"\nbrightness = 3\ncontrst = 1\nflicker = 60\n",
    );
    let (_, checked, _) = page_world.check(&good);
    let broken = page_world.write(
        page_world.user(),
        "config.toml",
        "# Quotes are missing.\ntreatment = light\nbrightness = 0.5\n",
    );
    let (_, syntax, _) = page_world.check(&broken);
    let blocks = [
        command_block("hyprnux-camera-stack-tool settings", &shown),
        command_block(
            &format!("hyprnux-camera-stack-tool settings --check {user_file}"),
            &checked,
        ),
        command_block(
            &format!("hyprnux-camera-stack-tool settings --check {user_file}"),
            &syntax,
        ),
    ];
    for (name, page) in [("config.md", PAGE_EN), ("config.fr.md", PAGE_FR)] {
        for block in &blocks {
            assert!(
                page.contains(block),
                "{name} lacks this real output:\n{block}"
            );
        }
    }
}

/// The package's file of the OV02E10's defaults, as the package installs it.
const OV02E10_DEFAULTS: &str = include_str!("../../../data/sensor-defaults/ov02e10.toml");

/// `installed()` with the OV02E10's defaults file in the shipped folder.
fn with_sensor_defaults() -> World {
    let world = installed();
    let folder = world.shipped().join("sensor-defaults");
    std::fs::create_dir_all(&folder).expect("create sensor-defaults");
    world.write(folder, "ov02e10.toml", OV02E10_DEFAULTS);
    world
}

/// The row of `key` in a printed table.
fn line_of<'a>(text: &'a str, key: &str) -> &'a str {
    text.lines()
        .find(|line| line.split_whitespace().next() == Some(key))
        .unwrap_or_else(|| panic!("no row for {key}:\n{text}"))
}

#[test]
fn a_sensor_named_adds_its_defaults_between_the_shipped_and_the_machine_levels() {
    let world = with_sensor_defaults();
    let file = "/usr/share/hyprnux/camera/sensor-defaults/ov02e10.toml";
    let (status, text, errors) = world.show(&["--sensor", "ov02e10"]);
    assert_eq!((status, errors.as_str()), (0, ""));
    // The sensor's value, from its own file, over the shipped file's.
    let gamma = line_of(&text, "gamma");
    assert!(gamma.contains("2.7") && gamma.ends_with(file), "{gamma}");
    assert!(line_of(&text, "contrast").ends_with(file));
    assert!(line_of(&text, "temporal-strength").contains("1.7"));
    // The machine's lines win over it, the user's over both.
    let brightness = line_of(&text, "brightness");
    assert!(
        brightness.contains("1.25") && brightness.ends_with("/etc/hyprnux/camera/config.toml"),
        "{brightness}"
    );
    assert!(line_of(&text, "treatment").ends_with("~/.config/hyprnux/camera/config.toml"));
    // A key the file does not set stays the shipped file's.
    assert!(line_of(&text, "denoise").ends_with("/usr/share/hyprnux/camera/config.toml"));
    // The JSON says the same.
    let (status, text, _) = world.show(&["--json", "--sensor", "ov02e10"]);
    assert_eq!(status, 0);
    let json: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
    assert_eq!(json["gamma"]["value"], 2.7);
    assert_eq!(json["gamma"]["from"], file);
    assert_eq!(
        json["brightness"]["from"],
        "/etc/hyprnux/camera/config.toml"
    );
    assert_eq!(json["ignored"].as_array().map(Vec::len), Some(1));
}

#[test]
fn no_sensor_named_or_a_sensor_with_no_file_leaves_the_common_levels_alone() {
    let world = with_sensor_defaults();
    let (_, plain, _) = world.show(&[]);
    // With the folders named, the daemon's served file is never read: the
    // table is the one of the common levels, the golden output of `show.txt`.
    golden("show.txt", &plain);
    for sensor in ["ov08x40", "hi556", "xx2000"] {
        let (status, text, errors) = world.show(&["--sensor", sensor]);
        assert_eq!((status, errors.as_str()), (0, ""), "{sensor}");
        assert_eq!(text, plain, "{sensor}");
    }
    assert_ne!(world.show(&["--sensor", "ov02e10"]).1, plain);
}

#[test]
fn the_served_file_of_the_session_is_not_read_beside_named_folders() {
    // A daemon that serves the OV02E10 (this test's own process is the pid
    // the file names, so that the daemon "runs"), in the runtime folder the
    // tool would look in.
    let world = with_sensor_defaults();
    let runtime = world.base.join("run");
    let served = runtime.join("hyprnux-camera-stack");
    std::fs::create_dir_all(&served).expect("create the runtime folder");
    world.write(
        served,
        "served",
        &format!(
            "serves=yes\nreason=ok\nsensor=ov02e10\ndefaults=sensor\npid={}\n",
            std::process::id()
        ),
    );
    let (data, config) = (world.shipped(), world.machine());
    let output = Command::new(BIN)
        .arg("settings")
        .args(["--data-dir"])
        .arg(&data)
        .arg("--config-dir")
        .arg(&config)
        .env_clear()
        .env("HOME", world.home())
        .env("XDG_RUNTIME_DIR", &runtime)
        .env("VK_ICD_FILENAMES", "/nonexistent/icd.json")
        .output()
        .expect("run the tool");
    assert_eq!(output.status.code(), Some(0));
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        !text.contains("sensor-defaults"),
        "the served file was read beside --data-dir:\n{text}"
    );
    assert!(line_of(&text, "gamma").contains("2.2"));
}

#[test]
fn a_sensor_that_is_no_name_or_beside_check_is_a_usage_mistake() {
    let world = World::new("sensor-usage");
    for bad in ["", "../ov02e10", "OV02E10", "a/b", "-x"] {
        let (status, text, errors) = world.show(&["--sensor", bad]);
        assert_eq!(status, 2, "{bad:?}");
        assert_eq!(text, "", "{bad:?}");
        assert!(errors.contains("not a sensor name"), "{bad:?}: {errors}");
        assert!(errors.contains("--sensor NAME"), "{errors}");
    }
    assert_eq!(world.run(&["--sensor"]).0, 2);
    assert_eq!(world.run(&["--check", "/f", "--sensor", "ov02e10"]).0, 2);
}

#[test]
fn check_reads_a_file_of_sensor_defaults_as_the_sensor_level_does() {
    let world = World::new("sensor-check");
    let folder = world.shipped().join("sensor-defaults");
    std::fs::create_dir_all(&folder).expect("create sensor-defaults");
    // The package's own file is clean.
    let good = world.write(folder.clone(), "ov02e10.toml", OV02E10_DEFAULTS);
    let (status, text, _) = world.check(&good);
    assert_eq!(status, 0, "{text}");
    assert!(!text.contains("ignored"), "{text}");
    assert_eq!(text.lines().filter(|line| line.ends_with("ok")).count(), 14);
    // A manual pose, a named preset and the relay's key are told as refused
    // there; the same lines in any other folder are good.
    let text = "gamma = 2.5\nexposure = \"manual\"\nexposure-us = 5000\n\
                preset = \"natural\"\nmin-size = \"off\"\n";
    let refused = world.write(folder, "hi556.toml", text);
    let (status, shown, _) = world.check(&refused);
    assert_eq!(status, 1, "{shown}");
    assert!(shown.contains("ignored: a manual pose is not a default"));
    assert!(shown.contains("ignored: only \"none\" is read here"));
    assert!(shown.contains("ignored: only the relay reads it"));
    assert_eq!(shown.lines().filter(|line| line.ends_with("ok")).count(), 1);
    let elsewhere = world.write(world.user(), "config.toml", text);
    let (status, shown, _) = world.check(&elsewhere);
    assert_eq!(status, 0, "{shown}");
}
