use super::*;

/// The shipped file, as the package installs it.
const SHIPPED: &str = include_str!("../../../../data/config.toml");

/// The keys the shipped file gives as a comment only, `# key = value`:
/// `preset` names none, and `matrix` stays built in (0).
const COMMENTED: [Key; 2] = [Key::Preset, Key::Matrix];

/// The keys the shipped file sets, in the order of [`Key::ALL`].
fn shipped_keys() -> Vec<Key> {
    Key::ALL
        .into_iter()
        .filter(|key| !COMMENTED.contains(key))
        .collect()
}

fn read(source: Source, text: &str) -> Layer {
    read_layer(source, Path::new("config.toml"), text.as_bytes())
}

fn ok<T, E: fmt::Display>(result: Result<T, E>) -> T {
    result.unwrap_or_else(|e| panic!("{e}"))
}

/// A fresh test folder (never /tmp when the run names its own).
fn folder(name: &str) -> PathBuf {
    let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
        .map_or_else(std::env::temp_dir, PathBuf::from);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = base.join(format!("config-{name}-{}-{stamp}", std::process::id()));
    ok(std::fs::create_dir_all(&dir));
    dir
}

#[test]
fn the_shipped_file_equals_the_code_defaults() {
    let shipped = read(Source::Shipped, SHIPPED);
    assert_eq!(shipped.notes, Vec::new());
    for key in shipped_keys() {
        assert_eq!(
            shipped.get(key),
            Some(key.default_value()),
            "{}",
            key.name()
        );
    }
    assert_eq!(
        merge(std::slice::from_ref(&shipped)).settings,
        CameraSettings::default()
    );
    assert_eq!(merge(&[]).settings, CameraSettings::default());
    for key in COMMENTED {
        assert_eq!(shipped.get(key), None, "{}", key.name());
    }
    // Each key's line has its comment just above it, and comes in the
    // order of Key::ALL; a commented key is a line `# key = value` that
    // reads as a good value once uncommented.
    let lines: Vec<&str> = SHIPPED.lines().collect();
    let mut keys = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if let Some((name, _)) = line.split_once(" = ") {
            if let Some(name) = name.strip_prefix("# ") {
                let key = Key::from_name(name);
                assert!(key.is_some_and(|key| COMMENTED.contains(&key)), "{line}");
                let layer = read(Source::Shipped, &line[2..]);
                assert!(layer.notes.is_empty() && !layer.is_empty(), "{line}");
                keys.push(name);
                continue;
            }
            assert!(
                i > 0 && lines[i - 1].starts_with("# "),
                "{name}: no comment"
            );
            keys.push(name);
        }
    }
    assert_eq!(keys, Key::ALL.map(Key::name));
}

/// Three good values of each key, none of them the same as the next.
fn three(key: Key) -> [&'static str; 3] {
    match key {
        Key::Preset => ["\"bureau\"", "\"none\"", "\"contrast-1.15\""],
        Key::Matrix => ["0.5", "2", "1"],
        Key::Treatment => ["\"light\"", "\"balanced\"", "\"light\""],
        Key::Detail => ["\"smooth\"", "\"natural\"", "\"sharp\""],
        Key::Temporal | Key::SlowInDark | Key::AwbClip | Key::SitePattern => {
            ["false", "true", "false"]
        }
        Key::TemporalStrength => ["0.25", "1.5", "2"],
        Key::Denoise => ["0", "2", "0.5"],
        Key::Sharpness => ["1", "4", "0.5"],
        Key::Reduction => ["\"block4\"", "\"footprint\"", "\"demosaic-cubic\""],
        Key::Brightness => ["-1.5", "0.5", "2"],
        Key::Contrast => ["0.5", "1.25", "2"],
        Key::Gamma => ["1.8", "2.6", "3"],
        Key::Saturation => ["0", "1.2", "4"],
        Key::Vibrance => ["-1", "0.5", "2"],
        Key::Hue => ["-180", "30", "180"],
        Key::Highlights => ["\"off\"", "1", "10"],
        Key::EvenLight => ["\"off\"", "\"strong\"", "\"mild\""],
        Key::Exposure | Key::WhiteBalance => ["\"lock\"", "\"manual\"", "\"auto\""],
        Key::ExposureUs => ["20000", "33000", "500"],
        Key::Gain => ["2", "4.5", "8"],
        Key::DigitalGain => ["\"unity\"", "\"sensor\"", "\"4x\""],
        Key::Kelvin => ["2800", "4000", "6500"],
        Key::Temperature | Key::Tint => ["-1", "0.5", "1"],
        Key::RedGain | Key::BlueGain => ["0.5", "1.25", "2"],
        Key::MixRg | Key::MixRb | Key::MixGr | Key::MixGb | Key::MixBr | Key::MixBg => {
            ["-0.5", "0.25", "0.5"]
        }
        Key::Flicker => ["\"50\"", "\"60\"", "\"off\""],
        Key::MinSize => ["\"1280x720\"", "\"off\"", "\"1920x1080\""],
    }
}

/// The keys of PARITY.md A read now (decisions 4 to 12): each one's good
/// values as the files write them back, and values it refuses.
const NEW_KEYS: [(Key, &str, &[&str], &[&str]); 22] = [
    (
        Key::Vibrance,
        "0",
        &["-1", "0.5", "2"],
        &["-1.1", "2.5", "\"1\"", "true"],
    ),
    (
        Key::Sharpness,
        "0",
        &["0", "1", "2.5", "4"],
        &["-0.5", "4.5", "\"1\""],
    ),
    (
        Key::Denoise,
        "1",
        &["0", "1", "2", "0.25"],
        &["-1", "2.5", "\"on\""],
    ),
    (
        Key::TemporalStrength,
        "1",
        &["0.25", "1", "2"],
        &["0", "0.2", "2.5", "true"],
    ),
    (
        Key::Temperature,
        "0",
        &["-1", "0", "1"],
        &["-1.5", "2", "\"warm\""],
    ),
    (Key::Tint, "0", &["-1", "0.5", "1"], &["1.01", "\"green\""]),
    (
        Key::RedGain,
        "1",
        &["0.5", "1", "1.25", "2"],
        &["0.49", "2.01", "0", "\"warm\"", "true"],
    ),
    (
        Key::BlueGain,
        "1",
        &["0.5", "1", "0.8", "2"],
        &["0.49", "2.01", "-1", "\"cool\"", "false"],
    ),
    (
        Key::MixRg,
        "0",
        &["-0.5", "0", "0.25", "0.5"],
        &["-0.51", "0.51", "1", "\"red\""],
    ),
    (
        Key::MixRb,
        "0",
        &["-0.5", "0", "-0.05", "0.5"],
        &["-0.51", "0.51", "-1", "true"],
    ),
    (
        Key::MixGr,
        "0",
        &["-0.5", "0", "0.1", "0.5"],
        &["-0.51", "0.51", "2", "\"green\""],
    ),
    (
        Key::MixGb,
        "0",
        &["-0.5", "0", "0.02", "0.5"],
        &["-0.51", "0.51", "0.6", "false"],
    ),
    (
        Key::MixBr,
        "0",
        &["-0.5", "0", "-0.1", "0.5"],
        &["-0.51", "0.51", "-0.6", "\"blue\""],
    ),
    (
        Key::MixBg,
        "0",
        &["-0.5", "0", "0.3", "0.5"],
        &["-0.51", "0.51", "5", "true"],
    ),
    (
        Key::Hue,
        "0",
        &["-180", "0", "45.5", "180"],
        &["181", "-200", "\"red\""],
    ),
    (Key::AwbClip, "true", &["true", "false"], &["1", "\"on\""]),
    (
        Key::Highlights,
        "0.5",
        &["\"off\"", "0.1", "1", "10"],
        &["0", "0.05", "11", "\"on\"", "\"1\"", "false"],
    ),
    (
        Key::EvenLight,
        "\"mild\"",
        &["\"off\"", "\"mild\"", "\"strong\""],
        &["\"medium\"", "true", "1"],
    ),
    (
        Key::SitePattern,
        "true",
        &["true", "false"],
        &["0", "\"off\""],
    ),
    (
        Key::DigitalGain,
        "\"sensor\"",
        &["\"sensor\"", "\"unity\"", "\"2x\"", "\"4x\""],
        &["\"1\"", "1", "\"auto\"", "\"3x\"", "\"8x\"", "\"2X\"", "2"],
    ),
    (
        Key::Reduction,
        "\"auto\"",
        &[
            "\"auto\"",
            "\"block4\"",
            "\"footprint\"",
            "\"demosaic-area\"",
            "\"demosaic-cubic\"",
        ],
        &[
            "\"demosaic\"",
            "\"even-ceil\"",
            "\"even-floor\"",
            "\"Block4\"",
            "4",
        ],
    ),
    (
        Key::MinSize,
        "\"1280x720\"",
        &["\"off\"", "\"1280x720\"", "\"1920x1080\"", "\"320x240\""],
        &[
            "\"3840x2160\"",
            "\"160x120\"",
            "\"720p\"",
            "1280",
            "\"1280*720\"",
            "false",
        ],
    ),
];

#[test]
fn each_new_key_reads_its_range_and_its_default() {
    for (key, default, good, bad) in NEW_KEYS {
        assert_eq!(key.default_value().to_string(), default, "{}", key.name());
        for value in good {
            let layer = read(Source::User, &format!("{} = {value}\n", key.name()));
            assert_eq!(layer.notes, Vec::new(), "{} = {value}", key.name());
            assert_eq!(
                layer.get(key).map(|v| v.to_string()).as_deref(),
                Some(*value),
                "{}",
                key.name()
            );
        }
        for value in bad {
            let layer = read(Source::User, &format!("{} = {value}\n", key.name()));
            assert_eq!(layer.get(key), None, "{} = {value}", key.name());
            assert_eq!(
                layer.notes,
                vec![Note::Value {
                    path: PathBuf::from("config.toml"),
                    line: 1,
                    key,
                    found: (*value).into()
                }],
                "{} = {value}",
                key.name()
            );
        }
    }
    // Every key of the plan is now this stack's: none is the other
    // stack's any more, and only `look` and the shading keys stay there.
    for (key, ..) in NEW_KEYS {
        assert!(!OTHER_STACK.contains(&key.name()), "{}", key.name());
    }
    assert!(!OTHER_STACK.contains(&"exposure-bias"));
    assert_eq!(OTHER_STACK.len(), 8);
}

#[test]
fn denoise_reads_the_old_switch_as_a_strength_without_a_note() {
    for (text, want) in [("denoise = true\n", "1"), ("denoise = false\n", "0")] {
        let layer = read(Source::User, text);
        assert_eq!(layer.notes, Vec::new(), "{text}");
        assert_eq!(
            layer.get(Key::Denoise).map(|v| v.to_string()).as_deref(),
            Some(want)
        );
    }
    let s = merge(&[read(Source::User, "denoise = false\n")]).settings;
    assert_eq!(s.denoise.get(), 0.0);
}

#[test]
fn sharpness_reads_the_old_switch_as_a_number_with_a_note() {
    for (found, want) in [("true", "1"), ("false", "0")] {
        let layer = read(Source::User, &format!("# Old.\nsharpness = {found}\n"));
        assert_eq!(
            layer.get(Key::Sharpness).map(|v| v.to_string()).as_deref(),
            Some(want)
        );
        assert_eq!(layer.line_of(Key::Sharpness), Some(2));
        let [note] = layer.notes.as_slice() else {
            panic!("{:?}", layer.notes)
        };
        assert_eq!(
            note,
            &Note::Migrated {
                path: PathBuf::from("config.toml"),
                line: 2,
                key: Key::Sharpness,
                found: found.into(),
                read_as: want.into(),
            }
        );
        assert!(note.is_warning());
        assert_eq!(
            note.to_string(),
            format!(
                "config.toml:2: sharpness = {found} is the old on/off form, read as {want}; write a number from 0 to 4"
            )
        );
    }
    // The value wins over the levels below, as any good value does.
    let machine = read(Source::Machine, "sharpness = 3\n");
    let user = read(Source::User, "sharpness = true\n");
    let effective = merge(&[machine, user]);
    assert_eq!(effective.settings.sharpness.get(), 1.0);
    assert_eq!(effective.source(Key::Sharpness), Source::User);
}

#[test]
fn exposure_bias_is_brightness_unless_the_file_sets_brightness() {
    let path = PathBuf::from("config.toml");
    // Alone: read as brightness, on its own line, with no note.
    let alone = read(Source::User, "# Mine.\nexposure-bias = -0.5\n");
    assert_eq!(alone.notes, Vec::new());
    assert_eq!(
        alone.get(Key::Brightness).map(|v| v.to_string()).as_deref(),
        Some("-0.5")
    );
    assert_eq!(alone.line_of(Key::Brightness), Some(2));
    let machine = read(Source::Machine, "brightness = 1\n");
    let effective = merge(&[machine.clone(), alone]);
    assert_eq!(effective.settings.ev_comp.get(), -0.5);
    assert_eq!(effective.source(Key::Brightness), Source::User);
    // With brightness in the same file, before or after: brightness wins,
    // and the other name is noted.
    for text in [
        "exposure-bias = -0.5\nbrightness = 1.5\n",
        "brightness = 1.5\nexposure-bias = -0.5\n",
    ] {
        let both = read(Source::User, text);
        assert_eq!(
            both.get(Key::Brightness).map(|v| v.to_string()).as_deref(),
            Some("1.5")
        );
        let line = if text.starts_with("exposure") { 1 } else { 2 };
        assert_eq!(
            both.notes,
            vec![Note::Alias {
                path: path.clone(),
                line,
                alias: "exposure-bias",
                key: Key::Brightness,
                found: None,
            }],
            "{text}"
        );
        assert!(both.notes[0].is_warning());
        assert!(
            both.notes[0]
                .to_string()
                .contains("this file sets brightness, which wins"),
            "{}",
            both.notes[0]
        );
    }
    // A bad brightness line holds no value: the other name is read.
    let bad = read(Source::User, "brightness = 3\nexposure-bias = 0.25\n");
    assert_eq!(
        bad.get(Key::Brightness).map(|v| v.to_string()).as_deref(),
        Some("0.25")
    );
    assert_eq!(bad.notes.len(), 1);
    // A bad value under the other name: noted, the level below holds.
    let wrong = read(Source::User, "exposure-bias = 2.5\n");
    assert_eq!(
        wrong.notes,
        vec![Note::Alias {
            path: path.clone(),
            line: 1,
            alias: "exposure-bias",
            key: Key::Brightness,
            found: Some("2.5".into()),
        }]
    );
    assert_eq!(
        wrong.notes[0].to_string(),
        "config.toml:1: exposure-bias = 2.5 is not a number from -2 to 2, ignored \
         (exposure-bias is another name of brightness)"
    );
    let effective = merge(&[machine, wrong]);
    assert_eq!(effective.source(Key::Brightness), Source::Machine);
    // The other name in a preset: the same rule.
    let p = preset::read(
        Source::Shipped,
        Path::new("dim.toml"),
        b"exposure-bias = -1\ncontrast = 1.1\n",
    );
    assert_eq!(p.layer.notes, Vec::new());
    assert_eq!(
        p.layer
            .get(Key::Brightness)
            .map(|v| v.to_string())
            .as_deref(),
        Some("-1")
    );
    // What the relay sends names brightness: the daemon reads it back.
    assert_eq!(
        read(Source::User, "exposure-bias = -0.5\n").to_toml(),
        "brightness = -0.5\n"
    );
}

#[test]
fn each_key_has_its_class_and_min_size_stays_with_the_relay() {
    let class = |name: &str| Key::from_name(name).and_then(Key::class);
    assert_eq!(class("preset"), None);
    for name in ["treatment", "detail", "temporal", "reduction"] {
        assert_eq!(class(name), Some(Class::Rebuild), "{name}");
    }
    for name in ["contrast", "gamma", "even-light"] {
        assert_eq!(class(name), Some(Class::Table), "{name}");
    }
    assert_eq!(class("matrix"), Some(Class::Calibration));
    assert_eq!(class("min-size"), Some(Class::Node));
    for name in [
        "brightness",
        "saturation",
        "vibrance",
        "sharpness",
        "denoise",
        "temporal-strength",
        "temperature",
        "tint",
        "red-gain",
        "blue-gain",
        "mix-rg",
        "mix-rb",
        "mix-gr",
        "mix-gb",
        "mix-br",
        "mix-bg",
        "hue",
        "awb-clip",
        "highlights",
        "site-pattern",
        "digital-gain",
        "exposure",
        "exposure-us",
        "gain",
        "white-balance",
        "kelvin",
        "flicker",
        "slow-in-dark",
    ] {
        assert_eq!(class(name), Some(Class::PerFrame), "{name}");
    }
    assert!(Key::ALL
        .into_iter()
        .all(|key| key.class().is_some() || key == Key::Preset));
    // The relay keeps min-size: it is not sent, and the merge gives it.
    let user = read(Source::User, "min-size = \"1280x720\"\ncontrast = 1.2\n");
    assert_eq!(user.to_toml(), "contrast = 1.2\n");
    let machine = read(Source::Machine, "min-size = \"1920x1080\"\n");
    assert_eq!(
        merge(std::slice::from_ref(&machine)).min_size(),
        MinSize::At {
            width: 1920,
            height: 1080
        }
    );
    assert_eq!(
        merge(&[machine, user]).min_size(),
        MinSize::At {
            width: 1280,
            height: 720
        }
    );
    assert_eq!(merge(&[]).min_size(), MinSize::DEFAULT);
    assert_eq!(merge(&[]).matrix(), Matrix::NONE);
}

#[test]
fn the_settings_hold_each_key_the_merge_gives() {
    let text = "treatment = \"light\"\ndetail = \"sharp\"\ntemporal = false\n\
                temporal-strength = 0.5\ndenoise = 0\nsharpness = 2.5\nreduction = \"footprint\"\n\
                brightness = -0.25\ncontrast = 1.25\ngamma = 2.6\nsaturation = 1.2\nvibrance = 0.3\n\
                hue = -20\nhighlights = \"off\"\neven-light = \"strong\"\nsite-pattern = false\n\
                exposure = \"manual\"\nexposure-us = 20000\ngain = 2.5\ndigital-gain = \"unity\"\n\
                white-balance = \"manual\"\nkelvin = 4000\ntemperature = 0.25\ntint = -0.5\n\
                awb-clip = false\nflicker = \"off\"\nslow-in-dark = false\n";
    let layer = read(Source::User, text);
    assert_eq!(layer.notes, Vec::new());
    for effective in [merge(&[layer]), merge(&[])] {
        let mut held = 0;
        for key in Key::ALL {
            if let Some(value) = key.in_settings(&effective.settings) {
                assert_eq!(value, effective.value(key), "{}", key.name());
                held += 1;
            }
        }
        // All but preset, matrix and min-size; exposure-us, gain and kelvin
        // under manual only.
        let manual = effective.settings.exposure != ExposureMode::Auto;
        assert_eq!(held, if manual { KEYS - 3 } else { KEYS - 6 });
    }
}

#[test]
fn each_key_at_each_level_wins_over_the_levels_below_and_loses_to_those_above() {
    let levels = [Source::Shipped, Source::Machine, Source::User];
    let mut cases = 0;
    for key in Key::ALL {
        let values = three(key);
        // Every set of levels that name the key, given in both orders.
        for mask in 0u8..8 {
            let mut layers: Vec<Layer> = levels
                .iter()
                .enumerate()
                .map(|(i, &source)| {
                    let text = if mask & (1 << i) != 0 {
                        format!("{} = {}\n", key.name(), values[i])
                    } else {
                        String::new()
                    };
                    read(source, &text)
                })
                .collect();
            let top = (0..3).rev().find(|i| mask & (1 << i) != 0);
            let want = match top {
                Some(i) => (
                    read(levels[i], &format!("{} = {}\n", key.name(), values[i])).get(key),
                    levels[i],
                ),
                None => (Some(key.default_value()), Source::BuiltIn),
            };
            for _ in 0..2 {
                let effective = merge(&layers);
                assert_eq!(
                    (Some(effective.value(key)), effective.source(key)),
                    want,
                    "{} with levels {mask:03b}",
                    key.name()
                );
                // Every other key stays built in.
                for other in Key::ALL.into_iter().filter(|other| *other != key) {
                    assert_eq!(effective.source(other), Source::BuiltIn);
                }
                layers.reverse();
                cases += 1;
            }
        }
    }
    assert_eq!(cases, KEYS * 8 * 2);
}

#[test]
fn a_whole_file_sets_every_key() {
    let text = "# Mine.\ntreatment = \"light\"\ndetail = \"sharp\"\ntemporal = false\n\
                brightness = 0.5\ncontrast = 1.25\ngamma = 2.6\nsaturation = 1.2\n\
                exposure = \"manual\"\nexposure-us = 20000\ngain = 2\n\
                white-balance = \"manual\"\nkelvin = 4000\nflicker = \"60\"\n\
                slow-in-dark = false\n";
    let layer = read(Source::User, text);
    assert_eq!(layer.notes, Vec::new());
    let s = merge(&[layer]).settings;
    assert_eq!(s.treatment, Treatment::Light);
    assert_eq!(s.detail, Detail::Sharp);
    assert!(!s.temporal && !s.slow_in_dark);
    assert_eq!(s.ev_comp.get(), 0.5);
    assert_eq!(
        (s.contrast.get(), s.gamma.get(), s.saturation.get()),
        (1.25, 2.6, 1.2)
    );
    assert_eq!(
        s.exposure,
        ExposureMode::Manual {
            exposure_us: ok(ExposureUs::new(20_000)),
            gain: ok(GainX::new(2.0)),
        }
    );
    assert_eq!(
        s.white_balance,
        WhiteBalance::Manual {
            kelvin: ok(Kelvin::new(4000))
        }
    );
    assert_eq!(s.flicker, FlickerMode::Hz60);
    let p = s.processing();
    assert_eq!(
        (p.treatment, p.detail, p.temporal),
        (Treatment::Light, Detail::Sharp, false)
    );
}

#[test]
fn manual_takes_its_values_from_any_level() {
    let machine = read(Source::Machine, "exposure-us = 20000\nkelvin = 3000\n");
    let user = read(
        Source::User,
        "exposure = \"manual\"\nwhite-balance = \"manual\"\n",
    );
    let s = merge(&[machine, user]).settings;
    assert_eq!(
        s.exposure,
        ExposureMode::Manual {
            exposure_us: ok(ExposureUs::new(20_000)),
            gain: GainX::DEFAULT,
        }
    );
    assert_eq!(
        s.white_balance,
        WhiteBalance::Manual {
            kelvin: ok(Kelvin::new(3000))
        }
    );
}

#[test]
fn a_mistake_in_a_key_ignores_that_key_only() {
    let text = "# A person's file, with mistakes.\n\
                contrst = 1.2\n\
                look = \"p1\"\n\
                brightness = 3\n\
                temporal = \"yes\"\n\
                gain = \"2\"\n\
                kelvin = 5000.0\n\
                exposure-us = -1\n\
                flicker = 50\n\
                treatment = \"full\"\n\
                saturation = { amount = 1 }\n\
                contrast = 1\n\
                gamma = 3\n\
                style.name = \"p1\"\n\
                \n\
                [camera]\n\
                detail = \"sharp\"\n";
    let user = read(Source::User, text);
    let path = PathBuf::from("config.toml");
    let value = |line, key, found: &str| Note::Value {
        path: path.clone(),
        line,
        key,
        found: found.into(),
    };
    assert_eq!(
        user.notes,
        vec![
            Note::Unknown {
                path: path.clone(),
                line: 2,
                key: "contrst".into()
            },
            Note::OtherStack {
                path: path.clone(),
                line: 3,
                key: "look".into()
            },
            value(4, Key::Brightness, "3"),
            value(5, Key::Temporal, "\"yes\""),
            value(6, Key::Gain, "\"2\""),
            value(7, Key::Kelvin, "5000.0"),
            value(8, Key::ExposureUs, "-1"),
            value(9, Key::Flicker, "50"),
            value(10, Key::Treatment, "\"full\""),
            value(11, Key::Saturation, "{ amount = 1 }"),
            Note::Dotted {
                path: path.clone(),
                line: 14,
                key: "style.name".into()
            },
            Note::Table {
                path: path.clone(),
                line: 16,
                header: "[camera]".into()
            },
        ]
    );
    assert_eq!(user.warnings().count(), user.notes.len() - 1);
    assert!(!user.ignored_whole());
    // The good keys hold; an integer is good where a number is expected.
    assert_eq!(
        user.get(Key::Contrast),
        Some(Value::Contrast(ok(Contrast::new(1.0))))
    );
    assert_eq!(
        user.get(Key::Gamma),
        Some(Value::Gamma(ok(Gamma::new(3.0))))
    );
    // Under a table header: not read.
    assert_eq!(user.get(Key::Detail), None);
    // The level below holds each ignored key.
    let machine = read(
        Source::Machine,
        "brightness = 0.5\ntemporal = false\nflicker = \"60\"\n",
    );
    let effective = merge(&[machine, user.clone()]);
    assert_eq!(effective.source(Key::Brightness), Source::Machine);
    assert_eq!(effective.settings.ev_comp.get(), 0.5);
    assert!(!effective.settings.temporal);
    assert_eq!(effective.settings.flicker, FlickerMode::Hz60);
    assert_eq!(effective.source(Key::Treatment), Source::BuiltIn);
    assert_eq!(effective.source(Key::Contrast), Source::User);
    // The notes read as a person would want them.
    assert_eq!(
        user.notes[3].to_string(),
        "config.toml:5: temporal = \"yes\" is not true or false, ignored"
    );
    assert_eq!(
        user.notes[0].to_string(),
        "config.toml:2: unknown key \"contrst\", ignored"
    );
}

#[test]
fn headers_and_dotted_keys_get_one_note_each() {
    let text = "brightness = 1\n[a]\nx = 1\n[a.b]\ny = 2\n[[r]]\nz = 1\n[[r]]\nz = 2\n\
                [t] # a comment\n";
    let layer = read(Source::Machine, text);
    let tables: Vec<(usize, &str)> = layer
        .notes
        .iter()
        .filter_map(|note| match note {
            Note::Table { line, header, .. } => Some((*line, header.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(
        tables,
        vec![
            (2, "[a]"),
            (4, "[a.b]"),
            (6, "[[r]]"),
            (8, "[[r]]"),
            (10, "[t]")
        ]
    );
    assert_eq!(layer.notes.len(), 5);
    assert_eq!(
        layer.get(Key::Brightness).map(|v| v.to_string()),
        Some("1".into())
    );
    let dotted = read(Source::Machine, "a.b.c = 1\n\"q\".r = 2\ns . t = 3\n");
    let keys: Vec<String> = dotted
        .notes
        .iter()
        .filter_map(|note| match note {
            Note::Dotted { key, .. } => Some(key.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(keys, vec!["a.b.c", "q.r", "s.t"]);
}

#[test]
fn a_file_that_is_not_toml_is_ignored_whole_with_the_parsers_message() {
    let cases: [(&str, &str, usize, usize, &str); 5] = [
        (
            "text without quotes",
            "brightness = 0.5\ntreatment = balanced\n",
            2,
            13,
            "string values must be quoted",
        ),
        (
            "a missing quote",
            "flicker = \"60\ncontrast = 1\n",
            1,
            14,
            "",
        ),
        (
            "a key given twice",
            "contrast = 1\ncontrast = 2\n",
            2,
            1,
            "duplicate key",
        ),
        ("a half-saved file", "brightness = 0.\n", 1, 16, ""),
        ("a missing equals sign", "gamma 2.2\n", 1, 7, ""),
    ];
    for (what, text, line, column, words) in cases {
        let layer = read(Source::Machine, text);
        assert!(layer.is_empty(), "{what}");
        assert!(layer.ignored_whole(), "{what}");
        let [Note::Syntax {
            line: l,
            column: c,
            message,
            ..
        }] = layer.notes.as_slice()
        else {
            panic!("{what}: {:?}", layer.notes)
        };
        assert_eq!((*l, *c), (line, column), "{what}: {message}");
        assert!(message.contains(words), "{what}: {message}");
        eprintln!("{what}: {}", layer.notes[0]);
    }
    let bytes = b"brightness = 1\nsaturation = \"\xff\"\n";
    let layer = read_layer(Source::User, Path::new("config.toml"), bytes);
    assert!(layer.is_empty());
    assert!(matches!(
        layer.notes.as_slice(),
        [Note::Syntax {
            line: 2,
            column: 15,
            ..
        }]
    ));
}

#[test]
fn a_failed_read_keeps_the_last_good_content() {
    let good = read(Source::Machine, "brightness = 0.5\n");
    let broken = read(Source::Machine, "brightness = 0.5\ntreatment = light\n");
    // The first read of a broken file: as if empty.
    let first = broken.clone().or_last_good(None);
    assert!(first.is_empty() && first.ignored_whole());
    let kept = broken.or_last_good(Some(&good));
    assert_eq!(kept.get(Key::Brightness), good.get(Key::Brightness));
    assert!(kept.ignored_whole());
    // A good read replaces the last one; so does a missing file.
    let other = read(Source::Machine, "contrast = 2\n").or_last_good(Some(&good));
    assert_eq!(other.get(Key::Brightness), None);
    let gone = read_file(Source::Machine, &folder("gone").join(FILE_NAME));
    assert!(gone.notes.is_empty());
    assert!(gone.or_last_good(Some(&good)).is_empty());
}

#[test]
fn files_too_large_unreadable_or_missing() {
    let dir = folder("files");
    let path = dir.join(FILE_NAME);
    assert_eq!(
        read_file(Source::Machine, &path),
        Layer::empty(Source::Machine, &path)
    );
    let big = format!("brightness = 1\n{}", "#\n".repeat(32 * 1024));
    ok(std::fs::write(&path, big));
    let layer = read_file(Source::Machine, &path);
    assert!(layer.is_empty());
    assert!(matches!(layer.notes.as_slice(), [Note::Unreadable { .. }]));
    assert!(layer.notes[0].to_string().contains("over 64 KiB"));
    let mut fine = format!("brightness = 1\n{}", "#\n".repeat(30 * 1024));
    fine.truncate(64 * 1024);
    ok(std::fs::write(&path, &fine));
    assert_eq!(read_file(Source::Machine, &path).notes, Vec::new());
    // A folder where the file should be cannot be read.
    let odd = dir.join("odd");
    ok(std::fs::create_dir_all(odd.join(FILE_NAME)));
    let layer = read_file(Source::Machine, &odd.join(FILE_NAME));
    assert!(layer.is_empty() && layer.ignored_whole());
    // The three levels from their folders.
    let user = dir.join("user");
    ok(std::fs::create_dir_all(&user));
    ok(std::fs::write(user.join(FILE_NAME), "gamma = 3\n"));
    ok(std::fs::write(&path, "gamma = 2.6\ncontrast = 1.5\n"));
    let folders = Folders {
        shipped: None,
        machine: dir.clone(),
        user: Some(user),
    };
    let effective = merge(&folders.read());
    assert_eq!(effective.settings.gamma.get(), 3.0);
    assert_eq!(effective.source(Key::Gamma), Source::User);
    assert_eq!(effective.source(Key::Contrast), Source::Machine);
}

#[test]
fn a_manual_exposure_outside_the_sensor_gives_the_next_level_down() {
    let sensor = crate::shipped_ov08x40();
    let mode = &sensor.modes()[0];
    // 66 600 µs is one line over the 15 fps frame's maximum.
    let user = read(Source::User, "exposure = \"manual\"\nexposure-us = 66600\n");
    let effective = settle(std::slice::from_ref(&user), &sensor, mode);
    assert_eq!(effective.settings.exposure, ExposureMode::Auto);
    assert_eq!(effective.source(Key::Exposure), Source::BuiltIn);
    let [Note::Sensor { instead, .. }] = effective.notes.as_slice() else {
        panic!("{:?}", effective.notes)
    };
    assert_eq!(instead, "auto");
    assert!(
        effective.notes[0].to_string().contains("4757"),
        "{}",
        effective.notes[0]
    );
    // A machine level that fits holds instead.
    let machine = read(
        Source::Machine,
        "exposure = \"manual\"\nexposure-us = 20000\ngain = 2\n",
    );
    let effective = settle(&[machine, user.clone()], &sensor, mode);
    assert_eq!(
        effective.settings.exposure,
        ExposureMode::Manual {
            exposure_us: ok(ExposureUs::new(20_000)),
            gain: ok(GainX::new(2.0)),
        }
    );
    assert_eq!(effective.source(Key::ExposureUs), Source::Machine);
    // The other keys are not touched; a fitting exposure gives no note.
    let fine = read(Source::User, "exposure = \"manual\"\nbrightness = 1\n");
    let effective = settle(&[fine], &sensor, mode);
    assert!(effective.notes.is_empty());
    assert_eq!(effective.source(Key::Brightness), Source::User);
}

#[test]
fn the_relays_text_reads_back_the_same() {
    let text = "preset = \"contrast-1.15\"\ntreatment = \"light\"\ndetail = \"sharp\"\n\
                temporal = false\ntemporal-strength = 0.5\ndenoise = 0\nsharpness = 2.5\n\
                reduction = \"footprint\"\nbrightness = -0.25\ncontrast = 1.25\ngamma = 2.6\n\
                saturation = 1.2\nvibrance = 0.3\nmatrix = 1.5\nhue = -20\nhighlights = \"off\"\n\
                even-light = \"strong\"\nsite-pattern = false\nexposure = \"manual\"\n\
                exposure-us = 20000\ngain = 2.5\ndigital-gain = \"unity\"\n\
                white-balance = \"lock\"\nkelvin = 4000\ntemperature = 0.25\ntint = -0.5\n\
                red-gain = 1.25\nblue-gain = 0.8\nmix-rg = 0.1\nmix-rb = -0.05\n\
                mix-gr = 0.02\nmix-gb = 0.03\nmix-br = -0.1\nmix-bg = 0.25\n\
                awb-clip = false\nflicker = \"off\"\nslow-in-dark = false\n";
    // min-size is the relay's: never sent.
    let layer = read(Source::User, &format!("{text}min-size = \"1280x720\"\n"));
    let sent = layer.to_toml();
    assert_eq!(sent, text);
    assert!(sent.len() <= 2048);
    let back = read(Source::User, &sent);
    assert_eq!(back.notes, Vec::new());
    for key in Key::ALL.into_iter().filter(|key| *key != Key::MinSize) {
        assert_eq!(back.get(key), layer.get(key));
    }
    assert_eq!(back.get(Key::MinSize), None);
    assert_eq!(
        read(Source::Shipped, SHIPPED).to_toml().lines().count(),
        KEYS - COMMENTED.len() - 1
    );
    assert_eq!(Layer::empty(Source::User, "x").to_toml(), "");
}

#[test]
fn a_value_of_another_kind_is_never_set() {
    let mut layer = Layer::empty(Source::User, "x");
    assert!(!layer.set(Key::Gamma, Value::Flag(true)));
    assert!(layer.set(Key::Gamma, Value::Gamma(Gamma::NEUTRAL)));
    assert!(layer.set(Key::SlowInDark, Value::Flag(false)));
    assert_eq!(layer.get(Key::Gamma), Some(Value::Gamma(Gamma::NEUTRAL)));
}

/// The user pages, in English and in French.
const PAGES: [(&str, &str); 2] = [
    ("config.md", include_str!("../../../../docs/config.md")),
    (
        "config.fr.md",
        include_str!("../../../../docs/config.fr.md"),
    ),
];

/// The rows of a page's setting tables: the key and its default, each
/// without the backticks. A row is one whose first cell is a name in
/// backticks (the table of files, whose first cell is a path, has none).
fn page_rows(page: &str) -> Vec<(String, String)> {
    let mut rows = Vec::new();
    for line in page.lines().filter(|line| line.starts_with("| `")) {
        let cells: Vec<&str> = line.split('|').map(str::trim).collect();
        let name = cells[1].trim_matches('`');
        let is_name = !name.is_empty() && name.chars().all(|c| c.is_ascii_lowercase() || c == '-');
        if is_name && cells.len() > 3 {
            rows.push((name.to_owned(), cells[3].trim_matches('`').to_owned()));
        }
    }
    rows
}

#[test]
fn the_model_the_shipped_file_and_both_pages_name_the_same_keys_and_defaults() {
    let shipped = read(Source::Shipped, SHIPPED);
    let model: Vec<(String, String)> = Key::ALL
        .into_iter()
        .map(|key| (key.name().to_owned(), key.default_value().to_string()))
        .collect();
    // The shipped file: every key once, at its default, but the commented
    // ones.
    let in_file: Vec<(String, String)> = shipped_keys()
        .into_iter()
        .map(|key| {
            let value = shipped.get(key).map(|value| value.to_string());
            (key.name().to_owned(), value.unwrap_or_default())
        })
        .collect();
    let shipped_model: Vec<(String, String)> = model
        .iter()
        .filter(|(name, _)| shipped_keys().iter().any(|key| key.name() == name))
        .cloned()
        .collect();
    assert_eq!(in_file, shipped_model);
    // Every key the file sets but min-size, which stays with the relay.
    assert_eq!(
        shipped.to_toml().lines().count(),
        KEYS - COMMENTED.len() - 1
    );
    // Each page: the same set of keys, each once, with the same default,
    // in the words the files use.
    for (name, page) in PAGES {
        let mut rows = page_rows(page);
        rows.sort();
        let mut expected = model.clone();
        expected.sort();
        assert_eq!(rows, expected, "{name}");
    }
}

#[test]
fn every_example_of_both_pages_reads_with_no_note() {
    for (name, page) in PAGES {
        let mut blocks = 0;
        let mut inside: Option<String> = None;
        for line in page.lines() {
            match (&mut inside, line) {
                (None, "```toml") => inside = Some(String::new()),
                (Some(block), "```") => {
                    // A preset's example has a label; it is read as a
                    // preset file.
                    let layer = if block.contains("\nlabel = ") {
                        preset::read(Source::User, Path::new("bureau.toml"), block.as_bytes()).layer
                    } else {
                        read(Source::User, block)
                    };
                    assert_eq!(layer.notes, Vec::new(), "{name}: {block}");
                    assert!(!layer.is_empty(), "{name}: an example with no setting");
                    blocks += 1;
                    inside = None;
                }
                (Some(block), text) => {
                    block.push_str(text);
                    block.push('\n');
                }
                (None, _) => {}
            }
        }
        // The first example, the two of "Presets" and the three of
        // "Examples".
        assert_eq!(blocks, 6, "{name}");
    }
}

/// The package's data folder, as the tests of the daemon and the tool
/// name it.
fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

/// The keys the sensor level never takes, whatever the value.
const SENSOR_REFUSED: [Key; 6] = [
    Key::MinSize,
    Key::Exposure,
    Key::ExposureUs,
    Key::Gain,
    Key::WhiteBalance,
    Key::Kelvin,
];

#[test]
fn the_sensor_level_sits_between_the_shipped_and_the_machine_levels() {
    assert_eq!(
        Source::ALL,
        [
            Source::BuiltIn,
            Source::Shipped,
            Source::Sensor,
            Source::Machine,
            Source::User
        ]
    );
    assert!(Source::Shipped < Source::Sensor && Source::Sensor < Source::Machine);
    assert_eq!(Source::Sensor.name(), "sensor");
    let names: Vec<_> = Source::ALL.iter().map(|source| source.name()).collect();
    assert_eq!(names, ["built in", "shipped", "sensor", "machine", "user"]);
}

#[test]
fn a_sensor_default_beats_the_shipped_file_and_loses_to_the_machine_and_the_user() {
    let mut cases = 0;
    for key in Key::ALL {
        // `preset` is judged by its value at this level (named ones are
        // refused, below), the others of the list are refused by name.
        if key == Key::Preset || SENSOR_REFUSED.contains(&key) {
            continue;
        }
        let values = three(key);
        let layer =
            |source: Source, i: usize| read(source, &format!("{} = {}\n", key.name(), values[i]));
        for reversed in [false, true] {
            let order = |mut layers: Vec<Layer>| {
                if reversed {
                    layers.reverse();
                }
                merge(&layers)
            };
            let over_shipped = order(vec![layer(Source::Shipped, 0), layer(Source::Sensor, 1)]);
            assert_eq!(over_shipped.source(key), Source::Sensor, "{}", key.name());
            assert_eq!(
                Some(over_shipped.value(key)),
                layer(Source::Sensor, 1).get(key)
            );
            let under_machine = order(vec![layer(Source::Sensor, 1), layer(Source::Machine, 2)]);
            assert_eq!(under_machine.source(key), Source::Machine, "{}", key.name());
            let under_user = order(vec![layer(Source::Sensor, 1), layer(Source::User, 2)]);
            assert_eq!(under_user.source(key), Source::User, "{}", key.name());
            let all = order(vec![
                layer(Source::Shipped, 0),
                layer(Source::Sensor, 1),
                layer(Source::Machine, 2),
            ]);
            assert_eq!(all.source(key), Source::Machine, "{}", key.name());
            cases += 4;
        }
    }
    assert_eq!(cases, (KEYS - 1 - SENSOR_REFUSED.len()) * 8);
    // A key the sensor level is silent on keeps the shipped file's value.
    let shipped = read(Source::Shipped, "contrast = 1.5\nbrightness = 0.2\n");
    let sensor = read(Source::Sensor, "brightness = 0.7\n");
    let effective = merge(&[shipped, sensor]);
    assert_eq!(effective.source(Key::Contrast), Source::Shipped);
    assert_eq!(effective.source(Key::Brightness), Source::Sensor);
}

#[test]
fn the_sensor_level_refuses_the_relays_key_the_manual_poses_and_a_named_preset() {
    let text = "min-size = \"off\"\nexposure = \"manual\"\nexposure-us = 5000\ngain = 2\n\
                white-balance = \"manual\"\nkelvin = 4000\npreset = \"natural\"\n\
                gamma = 2.4\ntemporal = false\n";
    let layer = read(Source::Sensor, text);
    // One note per refused key, in the file's order, no whole-file refusal.
    let why: Vec<(Key, SensorRefusal)> = layer
        .notes
        .iter()
        .map(|note| match note {
            Note::SensorLevel { key, why, .. } => (*key, *why),
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(
        why,
        [
            (Key::MinSize, SensorRefusal::OnlyTheRelay),
            (Key::Exposure, SensorRefusal::ManualPose),
            (Key::ExposureUs, SensorRefusal::ManualPose),
            (Key::Gain, SensorRefusal::ManualPose),
            (Key::WhiteBalance, SensorRefusal::ManualPose),
            (Key::Kelvin, SensorRefusal::ManualPose),
            (Key::Preset, SensorRefusal::NamedPreset),
        ]
    );
    assert!(!layer.ignored_whole());
    // No effect: the refused keys set nothing, the others stand.
    for (key, _) in &why {
        assert_eq!(layer.get(*key), None, "{}", key.name());
    }
    assert_eq!(
        layer.get(Key::Gamma),
        read(Source::User, "gamma = 2.4\n").get(Key::Gamma)
    );
    assert_eq!(
        layer.get(Key::Temporal),
        read(Source::User, "temporal = false\n").get(Key::Temporal)
    );
    assert!(layer.warnings().count() == 7);
    // The text of a note names the file, the line, the key and the reason.
    let first = layer.notes[0].to_string();
    assert_eq!(
        first,
        "config.toml:1: min-size ignored: only the relay reads it; set it in config.toml"
    );
    assert_eq!(layer.notes[1].line(), 2);
    assert!(layer.notes[6]
        .to_string()
        .ends_with("preset ignored: only \"none\" is read here; set it in config.toml"));
    // The same lines at any other level are read as always.
    for source in [Source::Shipped, Source::Machine, Source::User] {
        let other = read(
            source,
            "exposure = \"manual\"\nexposure-us = 5000\nkelvin = 4000\n",
        );
        assert_eq!(other.notes, Vec::new(), "{source:?}");
        assert!(!other.is_empty(), "{source:?}");
    }
    // "none" is a preset no one names: read.
    let none = read(Source::Sensor, "preset = \"none\"\n");
    assert_eq!(none.notes, Vec::new());
    assert_eq!(none.get(Key::Preset), Some(Value::Preset(None)));
}

#[test]
fn a_sensor_level_that_is_not_toml_is_ignored_whole_like_any_file() {
    let layer = read(Source::Sensor, "gamma = [\n");
    assert!(layer.is_empty() && layer.ignored_whole());
    let kept = layer.or_last_good(Some(&read(Source::Sensor, "gamma = 2.5\n")));
    assert!(kept.ignored_whole());
    assert_eq!(
        kept.get(Key::Gamma),
        read(Source::Sensor, "gamma = 2.5\n").get(Key::Gamma)
    );
}

#[test]
fn the_sensor_defaults_file_is_found_by_a_checked_name_and_read_bounded() {
    let data = folder("sensor-level");
    let dir = data.join(SENSOR_DEFAULTS_DIR);
    ok(std::fs::create_dir_all(&dir));
    // The place of the file: only a valid sensor name makes one.
    assert_eq!(
        sensor_defaults_path(&data, "ov02e10"),
        Some(dir.join("ov02e10.toml"))
    );
    let too_long = "a".repeat(33);
    for bad in [
        "",
        "../ov02e10",
        "a/b",
        "OV02E10",
        "-x",
        "a.b",
        "a b",
        too_long.as_str(),
    ] {
        assert_eq!(sensor_defaults_path(&data, bad), None, "{bad:?}");
        assert!(read_sensor_defaults(&data, bad).is_none(), "{bad:?}");
    }
    // A missing file is no level and no note.
    assert!(read_sensor_defaults(&data, "ov02e10").is_none());
    // An empty file, or comments only, is no level either.
    ok(std::fs::write(dir.join("ov02e10.toml"), "# nothing yet\n"));
    assert!(read_sensor_defaults(&data, "ov02e10").is_none());
    // A file with a key is the sensor level.
    ok(std::fs::write(dir.join("ov02e10.toml"), "gamma = 2.5\n"));
    let layer = read_sensor_defaults(&data, "ov02e10").unwrap_or_else(|| panic!("no level"));
    assert_eq!(layer.source, Source::Sensor);
    assert_eq!(layer.path, dir.join("ov02e10.toml"));
    assert!(!layer.is_empty() && layer.notes.is_empty());
    // A file with refused keys only is a level with notes and no key.
    ok(std::fs::write(
        dir.join("hi556.toml"),
        "exposure = \"lock\"\n",
    ));
    let refused = read_sensor_defaults(&data, "hi556").unwrap_or_else(|| panic!("no level"));
    assert!(refused.is_empty() && refused.notes.len() == 1);
    // Over 64 KiB it is not read, as any file of the levels.
    let big = format!("gamma = 2.5\n{}", "#\n".repeat(32 * 1024));
    ok(std::fs::write(dir.join("xx2000.toml"), big));
    let big = read_sensor_defaults(&data, "xx2000").unwrap_or_else(|| panic!("no level"));
    assert!(big.is_empty());
    assert!(matches!(big.notes.as_slice(), [Note::Unreadable { .. }]));
}

#[test]
fn the_folders_give_the_sensor_level_for_the_sensor_only() {
    let (data, machine) = (
        folder("sensor-folders-data"),
        folder("sensor-folders-machine"),
    );
    ok(std::fs::create_dir_all(data.join(SENSOR_DEFAULTS_DIR)));
    ok(std::fs::write(
        data.join(FILE_NAME),
        "brightness = 0.1\ncontrast = 1.1\n",
    ));
    ok(std::fs::write(
        data.join(SENSOR_DEFAULTS_DIR).join("ov02e10.toml"),
        "brightness = 0.5\n",
    ));
    ok(std::fs::write(
        machine.join(FILE_NAME),
        "saturation = 1.5\n",
    ));
    let folders = Folders {
        shipped: Some(data),
        machine,
        user: None,
    };
    // No sensor named: the levels as they were.
    assert_eq!(folders.read_for(None), folders.read());
    assert_eq!(folders.read().len(), 2);
    let with = folders.read_for(Some("ov02e10"));
    let sources: Vec<Source> = with.iter().map(|layer| layer.source).collect();
    assert_eq!(sources, [Source::Shipped, Source::Sensor, Source::Machine]);
    let effective = merge(&with);
    assert_eq!(effective.source(Key::Brightness), Source::Sensor);
    assert_eq!(effective.source(Key::Contrast), Source::Shipped);
    assert_eq!(effective.source(Key::Saturation), Source::Machine);
    // A sensor with no file, and a name that is none: the same levels.
    assert_eq!(folders.read_for(Some("ov08x40")), folders.read());
    assert_eq!(folders.read_for(Some("../ov02e10")), folders.read());
    // Without a shipped folder there is no sensor level.
    let machine_only = Folders {
        shipped: None,
        ..folders
    };
    assert_eq!(machine_only.read_for(Some("ov02e10")), machine_only.read());
}

/// The 14 keys the OV02E10 file sets, each as the file writes it.
const OV02E10: [(Key, &str); 14] = [
    (Key::Temporal, "temporal = true"),
    (Key::DigitalGain, "digital-gain = \"sensor\""),
    (Key::Treatment, "treatment = \"balanced\""),
    (Key::SitePattern, "site-pattern = true"),
    (Key::Preset, "preset = \"none\""),
    (Key::AwbClip, "awb-clip = true"),
    (Key::TemporalStrength, "temporal-strength = 1.7"),
    (Key::Gamma, "gamma = 2.7"),
    (Key::Contrast, "contrast = 1.2"),
    (Key::Brightness, "brightness = 0.65"),
    (Key::Saturation, "saturation = 1.4"),
    (Key::Vibrance, "vibrance = 0.55"),
    (Key::Temperature, "temperature = -0.2"),
    (Key::Tint, "tint = 0.05"),
];

#[test]
fn the_ov02e10_file_sets_exactly_its_fourteen_keys_with_no_note() {
    let text = include_str!("../../../../data/sensor-defaults/ov02e10.toml");
    let layer = read(Source::Sensor, text);
    assert_eq!(layer.notes, Vec::new());
    let set: Vec<Key> = Key::ALL
        .into_iter()
        .filter(|key| layer.get(*key).is_some())
        .collect();
    let mut want: Vec<Key> = OV02E10.iter().map(|(key, _)| *key).collect();
    want.sort_by_key(|key| key.index());
    assert_eq!(set, want);
    assert_eq!(set.len(), 14);
    for (key, line) in OV02E10 {
        let one = read(Source::Sensor, &format!("{line}\n"));
        assert_eq!(one.notes, Vec::new(), "{line}");
        assert_eq!(layer.get(key), one.get(key), "{line}");
        assert!(layer.line_of(key).is_some(), "{line}");
    }
    // The file starts with a comment, in English, and the file the package
    // installs is the one read by name.
    assert!(text.starts_with("# "), "{text}");
    let by_name = read_sensor_defaults(&data_dir(), "ov02e10").unwrap_or_else(|| panic!("no file"));
    assert_eq!(by_name.notes, Vec::new());
    assert_eq!(
        Key::ALL.map(|key| by_name.get(key)),
        Key::ALL.map(|key| layer.get(key))
    );
}

#[test]
fn the_other_sensors_have_no_file_and_read_the_common_defaults_or_the_unmeasured_ones() {
    let data = data_dir();
    let machine = folder("sensor-none-machine");
    let folders = Folders {
        shipped: Some(data.clone()),
        machine,
        user: None,
    };
    // The OV08X40 is measured: the common levels alone.
    assert!(read_sensor_defaults(&data, "ov08x40").is_none());
    assert_eq!(folders.read_for(Some("ov08x40")), folders.read());
    // The others have no file and are not measured: the generic file is
    // their sensor level, and nothing but the matrix moves.
    let common = merge(&folders.read());
    for name in ["xx2000", "hi556", "ov01a10", "ov02c10", "ov2740"] {
        assert!(read_sensor_defaults(&data, name).is_none(), "{name}");
        let layers = folders.read_for(Some(name));
        let sources: Vec<Source> = layers.iter().map(|layer| layer.source).collect();
        assert_eq!(
            sources,
            [Source::Shipped, Source::Sensor, Source::Machine],
            "{name}"
        );
        let with = merge(&layers);
        assert_eq!(with.source(Key::Matrix), Source::Sensor, "{name}");
        assert_eq!(with.matrix().get(), 1.0, "{name}");
        for key in Key::ALL.into_iter().filter(|key| *key != Key::Matrix) {
            assert_eq!(with.value(key), common.value(key), "{name}: {key:?}");
        }
    }
    // The file of its own changes the sensor it is for, and not the matrix.
    let with = merge(&folders.read_for(Some("ov02e10")));
    assert_ne!(with.settings, common.settings);
    assert_eq!(with.source(Key::Gamma), Source::Sensor);
    assert_eq!(with.source(Key::Brightness), Source::Sensor);
    assert_eq!(with.source(Key::Matrix), Source::BuiltIn);
    // The package's data folder holds the OV02E10's file and the generic one.
    let mut files: Vec<String> = ok(std::fs::read_dir(data.join(SENSOR_DEFAULTS_DIR)))
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .collect();
    files.sort();
    assert_eq!(files, ["ov02e10.toml", "unmeasured.toml"]);
}

#[test]
fn the_unmeasured_defaults_apply_only_when_no_sensor_file_exists() {
    let data = folder("unmeasured-data");
    let dir = data.join(SENSOR_DEFAULTS_DIR);
    ok(std::fs::create_dir_all(&dir));
    let generic = dir.join("unmeasured.toml");
    assert_eq!(unmeasured_defaults_path(&data), generic);
    // No generic file: no level for a sensor that is not measured.
    assert!(is_unmeasured(Some(&data), "ov02e10"));
    assert_eq!(sensor_level_path(&data, "ov02e10"), Some(generic.clone()));
    assert!(sensor_level(&data, "ov02e10").is_none());
    ok(std::fs::write(&generic, "matrix = 1\n"));
    // A sensor with no file, not measured: the generic file, as the sensor
    // level, with no note.
    let layer = sensor_level(&data, "ov02e10").unwrap_or_else(|| panic!("no level"));
    assert_eq!(layer.source, Source::Sensor);
    assert_eq!(layer.path, generic);
    assert!(layer.notes.is_empty() && !layer.is_empty());
    let one = read(Source::Sensor, "matrix = 1").get(Key::Matrix);
    assert_eq!(layer.get(Key::Matrix), one);
    assert!(is_unmeasured_level(&layer));
    // `read_sensor_defaults` keeps its sense: the sensor's own file only.
    assert!(read_sensor_defaults(&data, "ov02e10").is_none());
    // A file of its own, even one with no key: the generic file does not
    // apply.
    ok(std::fs::write(dir.join("ov02e10.toml"), "# nothing yet\n"));
    assert_eq!(
        sensor_level_path(&data, "ov02e10"),
        Some(dir.join("ov02e10.toml"))
    );
    assert!(sensor_level(&data, "ov02e10").is_none());
    ok(std::fs::write(dir.join("ov02e10.toml"), "gamma = 2.5\n"));
    let own = sensor_level(&data, "ov02e10").unwrap_or_else(|| panic!("no level"));
    assert_eq!(own.get(Key::Matrix), None);
    assert!(own.get(Key::Gamma).is_some() && !is_unmeasured_level(&own));
    // A measured sensor never reads it: the list's own name, here the
    // compiled-in list's.
    assert!(!is_unmeasured(Some(&data), "ov08x40"));
    assert!(!is_unmeasured(None, "ov08x40"));
    assert_eq!(
        sensor_level_path(&data, "ov08x40"),
        Some(dir.join("ov08x40.toml"))
    );
    assert!(sensor_level(&data, "ov08x40").is_none());
    // The list of the folder, when it holds one, replaces the built-in copy.
    ok(std::fs::write(
        data.join("measured-sensors.toml"),
        "[xx2000]\nlibcamera-product = \"xx2000\"\ndate = \"2026-01-01\"\n\
         evidence = \"a test\"\n",
    ));
    assert!(sensor_level(&data, "xx2000").is_none());
    assert!(sensor_level(&data, "ov08x40").is_some());
    // A list with a fault, or over its bound, takes no sensor for one the
    // generic file is for.
    ok(std::fs::write(
        data.join("measured-sensors.toml"),
        "[xx2000\n",
    ));
    assert!(!is_unmeasured(Some(&data), "ov08x40"));
    assert!(sensor_level(&data, "ov08x40").is_none());
    let big = format!("# {}\n", "x".repeat(70 * 1024));
    ok(std::fs::write(data.join("measured-sensors.toml"), big));
    assert!(!is_unmeasured(Some(&data), "ov08x40"));
    // A name that is no sensor name gets no file at all.
    assert_eq!(sensor_level_path(&data, "../ov02e10"), None);
    assert!(sensor_level(&data, "a/b").is_none());
    // No folder: the compiled-in copy, for a sensor that is not measured.
    let built_in = built_in_sensor_level("ov02e10").unwrap_or_else(|| panic!("no copy"));
    assert_eq!(built_in.source, Source::Sensor);
    assert_eq!(built_in.get(Key::Matrix), layer.get(Key::Matrix));
    assert!(built_in.notes.is_empty() && is_unmeasured_level(&built_in));
    assert!(built_in_sensor_level("ov08x40").is_none());
    assert!(built_in_sensor_level("../ov02e10").is_none());
    // The package's copy of the file is the one the compiled-in copy holds,
    // and it reads clean.
    let shipped_file = unmeasured_defaults_path(&data_dir());
    let shipped = ok(std::fs::read_to_string(shipped_file));
    assert!(shipped.starts_with("# "), "{shipped}");
    let shipped = read(Source::Sensor, &shipped);
    assert_eq!(shipped.notes, Vec::new());
    assert_eq!(
        Key::ALL.map(|key| shipped.get(key)),
        Key::ALL.map(|key| built_in.get(key))
    );
    assert_eq!(shipped.get(Key::Matrix), one);
}

#[test]
fn a_manual_pose_a_level_above_the_sensor_falls_back_through_it() {
    let sensor = crate::shipped_ov08x40();
    let mode = &sensor.modes()[0];
    // The shipped file holds a pose that fits, the sensor level a default,
    // the user a pose one line over the frame's maximum.
    let shipped = read(
        Source::Shipped,
        "exposure = \"manual\"\nexposure-us = 20000\ngain = 2\n",
    );
    let level = read(Source::Sensor, "brightness = 0.5\n");
    let user = read(Source::User, "exposure = \"manual\"\nexposure-us = 66600\n");
    let effective = settle(&[shipped, level.clone(), user.clone()], &sensor, mode);
    // The pose is the next level down's that fits; the sensor's default
    // stays, as a key the pose group does not hold.
    assert_eq!(effective.source(Key::ExposureUs), Source::Shipped);
    assert_eq!(effective.source(Key::Brightness), Source::Sensor);
    assert!(matches!(effective.notes.as_slice(), [Note::Sensor { .. }]));
    // No level below holds a pose: the built-in `auto`, the sensor's
    // default kept.
    let effective = settle(&[level.clone(), user], &sensor, mode);
    assert_eq!(effective.settings.exposure, ExposureMode::Auto);
    assert_eq!(effective.source(Key::Exposure), Source::BuiltIn);
    assert_eq!(effective.source(Key::Brightness), Source::Sensor);
    // A pose set at the sensor level by code (the reader refuses it) is
    // still a level the fall back goes through, below the machine's.
    let mut pose = Layer::empty(Source::Sensor, "sensor");
    assert!(pose.set(Key::Exposure, Value::Who(Who::Manual)));
    assert!(pose.set(
        Key::ExposureUs,
        Value::ExposureUs(ok(ExposureUs::new(20_000)))
    ));
    assert!(pose.set(Key::Gain, Value::Gain(ok(GainX::new(2.0)))));
    let machine = read(
        Source::Machine,
        "exposure = \"manual\"\nexposure-us = 66600\n",
    );
    let effective = settle(&[pose, machine], &sensor, mode);
    assert_eq!(effective.source(Key::ExposureUs), Source::Sensor);
    assert!(matches!(effective.notes.as_slice(), [Note::Sensor { .. }]));
}

#[test]
fn a_manual_gain_beyond_the_sensor_is_told_as_a_gain_and_an_exposure_fault_is_not() {
    // The OV08X40's analogue gain stops at 15.5x (code 1984 over 128).
    let sensor = crate::shipped_ov08x40();
    let mode = &sensor.modes()[0];
    let pose = |gain: &str, exposure_us: &str| {
        read(
            Source::User,
            &format!("exposure = \"manual\"\nexposure-us = {exposure_us}\ngain = {gain}\n"),
        )
    };
    // In bounds: no note, nothing to tell.
    let effective = settle(&[pose("2", "20000")], &sensor, mode);
    assert!(effective.notes.is_empty());
    assert!(!effective.gain_beyond_sensor());
    // The gain is beyond the sensor's bound: the note says gain.
    let effective = settle(&[pose("30", "20000")], &sensor, mode);
    assert!(effective.gain_beyond_sensor());
    assert!(matches!(
        effective.notes.as_slice(),
        [Note::Sensor { gain: true, .. }]
    ));
    // Exactly the bound fits (15.5 is code 1984).
    let effective = settle(&[pose("15.5", "20000")], &sensor, mode);
    assert!(!effective.gain_beyond_sensor(), "{:?}", effective.notes);
    // The exposure is the fault, the gain is fine: a note, but not a gain's.
    let effective = settle(&[pose("2", "66600")], &sensor, mode);
    assert!(!effective.gain_beyond_sensor());
    assert!(matches!(
        effective.notes.as_slice(),
        [Note::Sensor { gain: false, .. }]
    ));
    // Automatic exposure has no bound to pass.
    assert!(!merge(&[]).gain_beyond_sensor());
    assert!(!settle(&[], &sensor, mode).gain_beyond_sensor());
}

#[test]
fn the_eight_free_colour_keys_reach_the_settings_at_their_level_and_default_to_neutral() {
    let neutral = merge(&[]);
    let settings = neutral.settings;
    assert_eq!(settings.red_gain, RedGain::NEUTRAL);
    assert_eq!(settings.blue_gain, BlueGain::NEUTRAL);
    for mix in [
        settings.mix_rg.get(),
        settings.mix_rb.get(),
        settings.mix_gr.get(),
        settings.mix_gb.get(),
        settings.mix_br.get(),
        settings.mix_bg.get(),
    ] {
        assert_eq!(mix, 0.0);
    }
    let user = read(
        Source::User,
        "red-gain = 1.5\nblue-gain = 0.6\nmix-rg = 0.1\nmix-rb = -0.2\nmix-gr = 0.3\n\
         mix-gb = -0.4\nmix-br = 0.5\nmix-bg = -0.5\n",
    );
    assert_eq!(user.notes, Vec::new());
    let effective = merge(&[user]);
    let got = effective.settings;
    assert_eq!((got.red_gain.get(), got.blue_gain.get()), (1.5, 0.6));
    assert_eq!(
        [
            got.mix_rg.get(),
            got.mix_rb.get(),
            got.mix_gr.get(),
            got.mix_gb.get(),
            got.mix_br.get(),
            got.mix_bg.get()
        ],
        [0.1, -0.2, 0.3, -0.4, 0.5, -0.5]
    );
    for key in [
        Key::RedGain,
        Key::BlueGain,
        Key::MixRg,
        Key::MixRb,
        Key::MixGr,
        Key::MixGb,
        Key::MixBr,
        Key::MixBg,
    ] {
        assert_eq!(effective.source(key), Source::User, "{}", key.name());
        assert_eq!(key.class(), Some(Class::PerFrame), "{}", key.name());
    }
    // The eight keys come right after `tint`, in this order.
    let at = Key::Tint.index();
    let names: Vec<&str> = Key::ALL[at + 1..at + 9].iter().map(|k| k.name()).collect();
    assert_eq!(
        names,
        [
            "red-gain",
            "blue-gain",
            "mix-rg",
            "mix-rb",
            "mix-gr",
            "mix-gb",
            "mix-br",
            "mix-bg"
        ]
    );
    // The relay's text carries them back, to the same values.
    let again = read(Source::User, &effective_text(&effective));
    assert_eq!(again.notes, Vec::new());
    assert_eq!(merge(&[again]).settings, got);
}

/// The text a user level of `effective`'s eight free colour keys writes.
fn effective_text(effective: &Effective) -> String {
    let mut text = String::new();
    for key in [
        Key::RedGain,
        Key::BlueGain,
        Key::MixRg,
        Key::MixRb,
        Key::MixGr,
        Key::MixGb,
        Key::MixBr,
        Key::MixBg,
    ] {
        text.push_str(&format!("{} = {}\n", key.name(), effective.value(key)));
    }
    text
}

/// The default settings, edited by `edit`.
fn edited(edit: impl FnOnce(&mut CameraSettings)) -> CameraSettings {
    let mut settings = CameraSettings::default();
    edit(&mut settings);
    settings
}

fn manual_exposure() -> ExposureMode {
    ExposureMode::Manual {
        exposure_us: ok(ExposureUs::new(20_000)),
        gain: ok(GainX::new(2.0)),
    }
}

#[test]
fn no_effect_has_a_reason_for_each_rule_and_none_where_the_key_acts() {
    let light = edited(|s| s.treatment = Treatment::Light);
    let balanced = CameraSettings::default();
    let locked = edited(|s| s.exposure = ExposureMode::Lock);
    let manual = edited(|s| s.exposure = manual_exposure());
    let no_guard = edited(|s| s.even_light = EvenLight::Off);
    let no_highlights = edited(|s| s.highlights = Highlights::Off);
    let still = edited(|s| s.temporal = false);
    let strong = edited(|s| s.even_light = EvenLight::Strong);
    let strong_manual = edited(|s| {
        s.even_light = EvenLight::Strong;
        s.exposure = manual_exposure();
    });
    let strong_no_highlights = edited(|s| {
        s.even_light = EvenLight::Strong;
        s.highlights = Highlights::Off;
    });
    let cases: [(&str, Key, &CameraSettings, bool, Option<NoEffect>); 37] = [
        // 1. detail under balanced.
        (
            "detail balanced",
            Key::Detail,
            &balanced,
            true,
            Some(NoEffect::DetailFullPipeline),
        ),
        ("detail light", Key::Detail, &light, true, None),
        // 2. reduction under light.
        (
            "reduction light",
            Key::Reduction,
            &light,
            true,
            Some(NoEffect::ReductionLight),
        ),
        ("reduction balanced", Key::Reduction, &balanced, true, None),
        // 3. the full treatment's keys under light.
        (
            "temporal-strength light",
            Key::TemporalStrength,
            &light,
            true,
            Some(NoEffect::LightIgnores),
        ),
        (
            "denoise light",
            Key::Denoise,
            &light,
            true,
            Some(NoEffect::LightIgnores),
        ),
        (
            "sharpness light",
            Key::Sharpness,
            &light,
            true,
            Some(NoEffect::LightIgnores),
        ),
        (
            "vibrance light",
            Key::Vibrance,
            &light,
            true,
            Some(NoEffect::LightIgnores),
        ),
        ("denoise balanced", Key::Denoise, &balanced, true, None),
        ("sharpness balanced", Key::Sharpness, &balanced, true, None),
        ("vibrance balanced", Key::Vibrance, &balanced, true, None),
        // 4. site-pattern: no field first, then light.
        (
            "site-pattern without a field",
            Key::SitePattern,
            &balanced,
            false,
            Some(NoEffect::NoPattern),
        ),
        (
            "site-pattern without a field, light",
            Key::SitePattern,
            &light,
            false,
            Some(NoEffect::NoPattern),
        ),
        (
            "site-pattern light",
            Key::SitePattern,
            &light,
            true,
            Some(NoEffect::LightIgnores),
        ),
        (
            "site-pattern balanced",
            Key::SitePattern,
            &balanced,
            true,
            None,
        ),
        // 5. highlights.
        (
            "highlights lock",
            Key::Highlights,
            &locked,
            true,
            Some(NoEffect::ExposureNotAuto),
        ),
        (
            "highlights manual",
            Key::Highlights,
            &manual,
            true,
            Some(NoEffect::ExposureNotAuto),
        ),
        (
            "highlights even-light off",
            Key::Highlights,
            &no_guard,
            true,
            Some(NoEffect::EvenLightOff),
        ),
        ("highlights auto", Key::Highlights, &balanced, true, None),
        ("highlights light", Key::Highlights, &light, true, None),
        // 6. even-light, `mild` only.
        (
            "even-light mild lock",
            Key::EvenLight,
            &locked,
            true,
            Some(NoEffect::ExposureNotAuto),
        ),
        (
            "even-light mild manual",
            Key::EvenLight,
            &manual,
            true,
            Some(NoEffect::ExposureNotAuto),
        ),
        (
            "even-light mild highlights off",
            Key::EvenLight,
            &no_highlights,
            true,
            Some(NoEffect::HighlightsOff),
        ),
        (
            "even-light mild auto",
            Key::EvenLight,
            &balanced,
            true,
            None,
        ),
        ("even-light off", Key::EvenLight, &no_guard, true, None),
        ("even-light strong", Key::EvenLight, &strong, true, None),
        (
            "even-light strong manual",
            Key::EvenLight,
            &strong_manual,
            true,
            None,
        ),
        (
            "even-light strong highlights off",
            Key::EvenLight,
            &strong_no_highlights,
            true,
            None,
        ),
        // 7. flicker and slow-in-dark under a manual exposure.
        (
            "flicker manual",
            Key::Flicker,
            &manual,
            true,
            Some(NoEffect::ExposureManual),
        ),
        (
            "slow-in-dark manual",
            Key::SlowInDark,
            &manual,
            true,
            Some(NoEffect::ExposureManual),
        ),
        ("flicker auto", Key::Flicker, &balanced, true, None),
        ("flicker lock", Key::Flicker, &locked, true, None),
        ("slow-in-dark lock", Key::SlowInDark, &locked, true, None),
        // 8. temporal-strength with temporal off.
        (
            "temporal-strength temporal off",
            Key::TemporalStrength,
            &still,
            true,
            Some(NoEffect::TemporalOff),
        ),
        (
            "temporal-strength temporal on",
            Key::TemporalStrength,
            &balanced,
            true,
            None,
        ),
        // Keys no rule speaks of.
        ("contrast light", Key::Contrast, &light, true, None),
        ("temporal light", Key::Temporal, &light, true, None),
    ];
    for (what, key, settings, quad_field, want) in cases {
        assert_eq!(key.no_effect(settings, quad_field), want, "{what}");
    }
}

#[test]
fn no_effect_words_are_the_journal_s_and_each_is_its_own() {
    assert_eq!(
        NoEffect::DetailFullPipeline.words(),
        "the light path's; treatment balanced runs the full pipeline"
    );
    assert_eq!(
        NoEffect::ReductionLight.words(),
        "ignored under treatment light: the light path and the economy profile run the \
         automatic one; the full treatment (above 1080p, or a stream that is not NV12) \
         applies it"
    );
    assert_eq!(
        NoEffect::LightIgnores.words(),
        "ignored under treatment light; the full treatment (above 1080p, or a stream that is \
         not NV12) applies it"
    );
    assert_eq!(
        NoEffect::NoPattern.words(),
        "this sensor has no pattern to correct"
    );
    let all = [
        NoEffect::DetailFullPipeline,
        NoEffect::ReductionLight,
        NoEffect::LightIgnores,
        NoEffect::NoPattern,
        NoEffect::ExposureNotAuto,
        NoEffect::EvenLightOff,
        NoEffect::HighlightsOff,
        NoEffect::ExposureManual,
        NoEffect::TemporalOff,
    ];
    let mut words: Vec<&str> = all.iter().map(|reason| reason.words()).collect();
    words.sort_unstable();
    words.dedup();
    assert_eq!(words.len(), all.len());
}

#[test]
fn the_default_settings_leave_only_detail_and_the_missing_field_to_name() {
    let settings = CameraSettings::default();
    let named = |quad_field: bool| -> Vec<Key> {
        Key::ALL
            .into_iter()
            .filter(|key| key.no_effect(&settings, quad_field).is_some())
            .collect()
    };
    // `detail` is "auto" there, the preset's own: the journal names a key
    // only when its value is not the default.
    assert_eq!(named(true), [Key::Detail]);
    assert_eq!(named(false), [Key::Detail, Key::SitePattern]);
}
