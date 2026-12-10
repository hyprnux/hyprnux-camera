//! A sensor without a file: its description built from what its
//! V4L2 driver answers, with a named assumption wherever the driver says
//! nothing. The camera then still shows an image, neutral and perhaps not
//! perfect, rather than none.
//!
//! The capture crate reads the driver ([`DriverFacts`]: the enumerated
//! codes and sizes, the selection rectangle, `PIXEL_RATE`, `HBLANK`,
//! `VBLANK`, `EXPOSURE`, `ANALOGUE_GAIN`, `DIGITAL_GAIN`); [`describe`]
//! writes a `hyprnux-camera-sensor/1` file from them, each value commented
//! with its source, and reads it back through
//! [`SensorDescription::from_yaml`], so a probed sensor passes the same
//! checks as a shipped file and a tester's `<sensor>.toml` applies over it
//! ([`crate::tuning`]).
//!
//! The assumptions, each named in [`Probed::assumptions`] and in the text:
//! - black level 64 at 10 bits, scaled to the depth (16 at 8, 256 at 12);
//! - the analogue gain linear in its code, 1x at the smallest code;
//! - two frames of delay for the exposure and the analogue gain (the frame
//!   length's two as well: it must not land after the exposure);
//! - neutral colour: no matrix, grey-world white balance, no lens shading,
//!   no defect map (no file gives any, so none applies);
//! - the noise of a generic small sensor at the sensor's own gains (the
//!   OV08X40's model brought to gain 1 and carried to the gain range the
//!   driver gives), the latch at half a period, no group hold.
//!
//! The frame-length floor is the driver's default frame (`VBLANK`'s
//! default): the rate the driver runs by default, never faster.

use std::fmt::Write as _;
use std::path::Path;

use crate::description::{BusCode, Cfa, SensorDescription};

/// The longest frame a description holds, in lines ([`crate::units::Lines`]).
const MAX_LINES: i64 = 65_535;
/// The largest gain code a description holds ([`crate::units::GainCode`]).
const MAX_CODE: i64 = 16_383;
/// Line times a description holds, in ns ([`crate::units::LineTime`]).
const LINE_NS: (i64, i64) = (1_000, 100_000);
/// The modes kept per sensor at most.
pub const MAX_MODES: usize = 8;

/// A V4L2 integer control's range, as `VIDIOC_QUERY_EXT_CTRL` gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Range {
    pub min: i64,
    pub max: i64,
    pub step: i64,
    pub default: i64,
}

/// One enumerated mode, and the controls read with its size set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverMode {
    pub code: BusCode,
    pub width: u32,
    pub height: u32,
    /// The crop default (else the native size): left, top, width, height.
    pub active: Option<(i32, i32, u32, u32)>,
    pub pixel_rate: Option<i64>,
    pub hblank: Option<Range>,
    pub vblank: Option<Range>,
    pub exposure: Option<Range>,
}

/// What a sensor's driver answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DriverFacts {
    /// The sensor's name: the driver's in the entity name (`ov02e10`).
    pub name: String,
    pub modes: Vec<DriverMode>,
    pub analogue: Option<Range>,
    pub digital: Option<Range>,
    /// The flips set for an upright image (a 180° mounting): the Bayer
    /// order of `modes` was read after them.
    pub flipped: bool,
}

/// A description built from the driver.
#[derive(Debug, Clone, PartialEq)]
pub struct Probed {
    pub description: SensorDescription,
    /// The sensor file the description was read from, each value
    /// commented with its source: what the daemon keeps in its state
    /// folder (`probed/<sensor>.yaml`), which `sensor-file` starts from.
    pub text: String,
    /// The assumptions, one line each.
    pub assumptions: Vec<String>,
    /// The modes left out, one line each.
    pub skipped: Vec<String>,
}

/// A sensor name a description takes: the entity's driver part, lower
/// case, `[a-z0-9_-]`, at most 32 characters; `None` when nothing is left.
pub fn sensor_name(driver: &str) -> Option<String> {
    let name: String = driver
        .chars()
        .map(|c| c.to_ascii_lowercase())
        .map(|c| {
            if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-' {
                c
            } else {
                '-'
            }
        })
        .take(32)
        .collect();
    let first = name.chars().next()?;
    (first.is_ascii_lowercase() || first.is_ascii_digit()).then_some(name)
}

fn even_down(v: i64) -> i64 {
    v - v.rem_euclid(2)
}

fn even_up(v: i64) -> i64 {
    v + v.rem_euclid(2)
}

/// `min..=max` on `step` within `bounds`, the top lowered onto the grid; a
/// single value grows by one step.
fn grid(range: Range, bounds: (i64, i64)) -> (i64, i64, i64) {
    let step = range.step.max(1);
    let min = range.min.clamp(bounds.0, bounds.1 - 1);
    let top = range.max.clamp(min, bounds.1);
    let max = min + (top - min) / step * step;
    if max > min {
        (min, max, step)
    } else {
        (min, (min + step).min(bounds.1), step.min(bounds.1 - min))
    }
}

/// One mode's lines in the file, or why it is left out.
fn mode_text(
    id: &str,
    mode: &DriverMode,
    assumed: &mut Vec<String>,
    out: &mut String,
) -> Result<(), String> {
    let (w, h) = (i64::from(mode.width), i64::from(mode.height));
    if w < 16 || h < 16 || w % 2 != 0 || h % 2 != 0 || w > 16_384 || h > 16_384 {
        return Err(format!("{w}x{h} is not an even size the ISP reads"));
    }
    // The active area: the selection when it lies inside the frame (it is
    // then in the mode's pixels), even, else the whole frame.
    let (area, area_source) = match mode.active {
        Some((left, top, aw, ah)) => {
            let (x, y) = (even_up(i64::from(left)), even_up(i64::from(top)));
            let (aw, ah) = (
                even_down(i64::from(aw) - (x - i64::from(left))),
                even_down(i64::from(ah) - (y - i64::from(top))),
            );
            if x >= 0 && y >= 0 && aw >= 8 && ah >= 8 && x + aw <= w && y + ah <= h {
                ((x, y, aw, ah), "the driver's selection rectangle")
            } else {
                (
                    (0, 0, w, h),
                    "the whole frame: the driver's selection is not in the mode's pixels",
                )
            }
        }
        None => (
            (0, 0, w, h),
            "the whole frame: the driver gives no selection",
        ),
    };
    // The frame length: the height plus VBLANK, from its default (the
    // driver's own rate) to its maximum.
    let (fl_min, fl_max, fl_step, fl_source) = match mode.vblank {
        Some(v) => {
            let floor = Range {
                min: h + v.default.max(v.min),
                max: h + v.max,
                step: v.step,
                default: 0,
            };
            let (min, max, step) = grid(floor, (h, MAX_LINES));
            (
                min,
                max,
                step,
                "the height plus VBLANK, from its default to its maximum [driver]",
            )
        }
        None => {
            assumed.push(format!(
                "{id}: no VBLANK control: a fixed frame of the height plus a tenth"
            ));
            let min = (h + even_up(h / 10)).min(MAX_LINES - 2);
            (
                min,
                min + 2,
                1,
                "the height plus a tenth [assumption: no VBLANK control]",
            )
        }
    };
    // The line time: (width + HBLANK) / PIXEL_RATE.
    let line_ns = match (mode.pixel_rate, mode.hblank) {
        (Some(rate), Some(hblank)) if rate > 0 => {
            let pixels = i128::from(w + hblank.default.max(0));
            let ns = (pixels * 1_000_000_000 + i128::from(rate) / 2) / i128::from(rate);
            let ns = i64::try_from(ns).unwrap_or(LINE_NS.1);
            if (LINE_NS.0..=LINE_NS.1).contains(&ns) {
                Some(ns)
            } else {
                assumed.push(format!(
                    "{id}: the driver's line time {ns} ns is outside {}..{} ns; a frame of \
                     1/30 s assumed",
                    LINE_NS.0, LINE_NS.1
                ));
                None
            }
        }
        _ => {
            assumed.push(format!(
                "{id}: no PIXEL_RATE or HBLANK: the frame at the floor assumed to last 1/30 s"
            ));
            None
        }
    };
    let (line_ns, line_source) = match line_ns {
        Some(ns) => (ns, "(width + HBLANK default) / PIXEL_RATE [driver]"),
        None => (
            (33_333_333 / fl_min).clamp(LINE_NS.0, LINE_NS.1),
            "1/30 s over the frame-length floor [assumption]",
        ),
    };
    // The exposure: its minimum and step, and the margin its maximum leaves
    // in the default frame.
    let (exp_min, exp_step, margin, exp_source) = match mode.exposure {
        Some(e) => {
            let min = e.min.clamp(1, MAX_LINES);
            let step = e.step.clamp(1, MAX_LINES);
            let default_frame = mode.vblank.map_or(fl_min, |v| h + v.default);
            let margin = (default_frame - e.max).clamp(0, (fl_min - min).max(0));
            (
                min,
                step,
                margin,
                "EXPOSURE's minimum and step; the margin is the default frame minus its \
                 maximum [driver]",
            )
        }
        None => {
            assumed.push(format!(
                "{id}: no EXPOSURE control: exposure from 1 line, margin 8 lines"
            ));
            (1, 1, 8.min(fl_min - 1), "[assumption: no EXPOSURE control]")
        }
    };
    let _ = writeln!(out, "  # {}x{} {} [driver].", w, h, mode.code.file_name());
    let _ = writeln!(out, "  - id: {id}");
    let _ = writeln!(out, "    bus_code: {}", mode.code.file_name());
    let _ = writeln!(out, "    size: {{w: {w}, h: {h}}}");
    let _ = writeln!(out, "    # Active area: {area_source}.");
    let _ = writeln!(
        out,
        "    active_area: {{x: {}, y: {}, w: {}, h: {}}}",
        area.0, area.1, area.2, area.3
    );
    let _ = writeln!(out, "    # Line time: {line_source}.");
    let _ = writeln!(out, "    line_time_ns: {line_ns}");
    let _ = writeln!(out, "    # Frame length: {fl_source}.");
    let _ = writeln!(
        out,
        "    frame_length: {{min_lines: {fl_min}, max_lines: {fl_max}, step_lines: {fl_step}}}"
    );
    let _ = writeln!(out, "    # Exposure: {exp_source}.");
    let _ = writeln!(
        out,
        "    exposure: {{min_lines: {exp_min}, step_lines: {exp_step}, margin_lines: {margin}}}"
    );
    Ok(())
}

/// The modes kept: Bayer codes only, at one depth (10 bits first, then 12,
/// then 8), the largest first, at most [`MAX_MODES`].
fn kept(facts: &DriverFacts, skipped: &mut Vec<String>) -> Vec<DriverMode> {
    let bayer: Vec<&DriverMode> = facts
        .modes
        .iter()
        .filter(|m| m.code.cfa() != Cfa::Mono)
        .collect();
    let depth = [10, 12, 8]
        .into_iter()
        .find(|&d| bayer.iter().any(|m| m.code.bits() == d));
    let mut modes: Vec<DriverMode> = Vec::new();
    for mode in &facts.modes {
        let same = modes
            .iter()
            .any(|m| (m.width, m.height) == (mode.width, mode.height));
        if mode.code.cfa() == Cfa::Mono {
            skipped.push(format!(
                "{}x{} {}: monochrome",
                mode.width,
                mode.height,
                mode.code.file_name()
            ));
        } else if Some(mode.code.bits()) != depth || same {
            skipped.push(format!(
                "{}x{} {}: another depth or a size already kept",
                mode.width,
                mode.height,
                mode.code.file_name()
            ));
        } else {
            modes.push(mode.clone());
        }
    }
    modes.sort_by_key(|m| std::cmp::Reverse(u64::from(m.width) * u64::from(m.height)));
    for extra in modes.iter().skip(MAX_MODES) {
        skipped.push(format!(
            "{}x{}: beyond the first {MAX_MODES} sizes",
            extra.width, extra.height
        ));
    }
    modes.truncate(MAX_MODES);
    modes
}

/// The OV08X40's noise model as the noise stage starts from it: K in DN per
/// electron and the read noise in DN² at the total gain `MODEL_GAIN`
/// (analogue 15.5 times the digital 2.5 it holds), the part of the read
/// noise after the gain, which the gain does not scale (all in DN at 10
/// bits, the unit the ISP works in: samples of another depth are brought
/// to it before the noise is read).
const MODEL_K: f64 = 2.9302;
const MODEL_READ: f64 = 13.81;
const MODEL_GAIN: f64 = 38.75;
const MODEL_AFTER_GAIN: f64 = 1.0;
/// The digital gain the noise stage holds a frame's gain at.
const HELD_DIGITAL: f64 = 2.5;
/// The shipped OV08X40 file's noise point: K, read noise, and the product of
/// its analogue and digital codes (1984 and 2560). The stage scales its
/// model by a file's point over this one.
const POINT_K: f64 = 2.93;
const POINT_READ: f64 = 13.81;
const POINT_CODES: f64 = 1984.0 * 2560.0;

/// The bounds of the `k_dn_per_e` and `read_dn2` the guess writes, which
/// `generic_noise` clamps to. Over the codes the probe accepts (the analogue
/// maximum `a` in 2..=[`MAX_CODE`], the digital default `d` in 1..=
/// [`MAX_CODE`] over its minimum `d0`, at least 1) the unclamped K is
/// `2.93 * (d / d0) * a * d / (1984 * 2560 * 2.5)`: from 4.6e-7 (`a` 2, `d`
/// = `d0` = 1) to 1.0e6 (`a` = `d` = [`MAX_CODE`], `d0` 1), so the floor
/// only catches the smallest corner; the unclamped read noise is
/// `1 + 0.0085 * (held gain)²` with the held gain up to 1.3e7 times the
/// point's, past 1e9 at the largest corner, where the ceiling catches it.
/// The tuning file's `noise-k` and `noise-read` take a decade more at each
/// end ([`crate::tuning`]), so a starting file the stack writes for any
/// such sensor is read back whole.
pub const NOISE_K_MIN: f64 = 1e-6;
pub const NOISE_K_MAX: f64 = 1e9;
pub const NOISE_READ_MIN: f64 = MODEL_AFTER_GAIN;
pub const NOISE_READ_MAX: f64 = 1e9;

/// The `k_dn_per_e` and `read_dn2` to write for a sensor of this gain
/// range, `a_max` being the analogue code of its noise point and
/// `d_default` the digital code held (`d_min` is the digital unity).
///
/// The guess: the OV08X40 brought to gain 1 (`a₁ = 2.9302 / 38.75` DN per
/// electron; the read noise before the gain `(13.81 − 1) / 38.75²`, plus 1
/// after it) and carried to the sensor's total gain: its analogue ratio `x`
/// (1.0 at the unity code) times its held digital gain `d_default / d_min`.
/// In DN at 10 bits, the unit of the ISP's model: the stage works there
/// whatever the bus depth (12-bit samples are shifted down by 2 before it).
///
/// The noise stage does not know the sensor's unity codes: it reads the
/// point as the OV08X40's, scaling its gain by the product of the point's
/// two codes over the shipped file's, K by the ratio of the K and the read
/// noise by the ratio of the read noise, and asks the model at `x` times
/// its own 2.5. Writing the point so that this comes out as the guess for
/// every `x` gives a K and a read noise that are not the sensor's own at
/// the point, which is why they differ from the figures of a measured
/// sensor: they are what makes the stage's variance right.
fn generic_noise(a_max: i64, d_min: i64, d_default: i64) -> (f64, f64) {
    let held = d_default as f64 / d_min.max(1) as f64;
    // The stage's entry gain over the 2.5 it multiplies `x` by.
    let carry = MODEL_GAIN * (a_max as f64 * d_default as f64 / POINT_CODES) / HELD_DIGITAL;
    let k_gain1 = MODEL_K / MODEL_GAIN;
    let read_gain1 = (MODEL_READ - MODEL_AFTER_GAIN) / (MODEL_GAIN * MODEL_GAIN);
    // a = entry.a * r and b = (entry.b - after) * r² + after, r = x / carry:
    // equal to k_gain1 * held * x and read_gain1 * (held * x)² + after.
    let entry_a = k_gain1 * held * carry;
    let entry_b = MODEL_AFTER_GAIN + read_gain1 * held * held * carry * carry;
    let k = (entry_a * POINT_K / MODEL_K).clamp(NOISE_K_MIN, NOISE_K_MAX);
    let read = (entry_b * POINT_READ / MODEL_READ).clamp(NOISE_READ_MIN, NOISE_READ_MAX);
    (k, read)
}

/// The description of a colour sensor from its driver's answers, or why
/// none can be made (no Bayer mode at all, no name). The first mode is the
/// largest.
pub fn describe(facts: &DriverFacts) -> Result<Probed, String> {
    let name =
        sensor_name(&facts.name).ok_or_else(|| format!("{:?} is not a sensor name", facts.name))?;
    let mut assumptions = Vec::new();
    let mut skipped = Vec::new();
    let modes = kept(facts, &mut skipped);
    let Some(depth) = modes.first().map(|m| m.code.bits()) else {
        return Err(format!(
            "{name}: no Bayer mode (a monochrome or infrared sensor)"
        ));
    };
    let mut text = String::new();
    let _ = writeln!(
        text,
        "# {name}: no shipped file names this sensor, so the camera stack read this\n\
         # description from its V4L2 driver. Each value says where it comes\n\
         # from: [driver] is what the driver answered, [assumption] a neutral value\n\
         # nobody has measured. A tester refines it in sensors/{name}.toml (see\n\
         # the README, \"Refining a sensor\")."
    );
    let _ = writeln!(text, "schema: hyprnux-camera-sensor/1");
    // Quoted: a name of digits alone would otherwise read as a number.
    let _ = writeln!(text, "sensor: {{name: \"{name}\", kind: color}}");
    if facts.flipped {
        let _ = writeln!(
            text,
            "# The driver reports a 180-degree mounting: HFLIP and VFLIP are set at\n\
             # each start, and the Bayer order below was read after them [driver]."
        );
    }
    let _ = writeln!(text, "modes:");
    let mut written = 0;
    for mode in &modes {
        let id = format!("m{}x{}", mode.width, mode.height);
        let mut lines = String::new();
        match mode_text(&id, mode, &mut assumptions, &mut lines) {
            Ok(()) => {
                text.push_str(&lines);
                written += 1;
            }
            Err(why) => skipped.push(format!("{id}: {why}")),
        }
    }
    if written == 0 {
        return Err(format!(
            "{name}: no mode can be described ({})",
            skipped.join("; ")
        ));
    }
    // The black level, scaled from 64 at 10 bits.
    let black = 64u32 << depth.saturating_sub(10) >> 10u8.saturating_sub(depth);
    assumptions.push(format!(
        "black level {black} at {depth} bits (64 at 10 bits, scaled)"
    ));
    let _ = writeln!(
        text,
        "# [assumption] 64 at 10 bits, scaled to {depth} bits."
    );
    let _ = writeln!(
        text,
        "black_level: {{bits: {depth}, r: {black}, gr: {black}, gb: {black}, b: {black}}}"
    );
    // The analogue gain: linear in its code, 1x at the smallest.
    let (a_min, a_max, a_step, a_source) = match facts.analogue {
        Some(a) => {
            let (min, max, step) = grid(a, (1, MAX_CODE));
            (min, max, step, "ANALOGUE_GAIN's range and step [driver]")
        }
        None => {
            assumptions.push("no ANALOGUE_GAIN control: codes 16..256 assumed".into());
            (16, 256, 1, "[assumption: no ANALOGUE_GAIN control]")
        }
    };
    assumptions.push(format!(
        "analogue gain linear in its code, 1x at the smallest code {a_min}"
    ));
    let _ = writeln!(
        text,
        "# Codes: {a_source}. unity_code [assumption]: the smallest code is 1x,\n\
         # the gain linear in the code."
    );
    let _ = writeln!(
        text,
        "analogue_gain: {{min_code: {a_min}, max_code: {a_max}, unity_code: {a_min}, \
         step_code: {a_step}}}"
    );
    // The digital gain: held at the driver's default.
    let (d_min, d_max, d_default, d_source) = match facts.digital {
        Some(d) => {
            let (min, max, _) = grid(d, (1, MAX_CODE));
            let default = d.default.clamp(min, max);
            (
                min,
                max,
                default,
                "DIGITAL_GAIN's range [driver]; the stack writes its default at each start",
            )
        }
        None => (
            1024,
            4095,
            1024,
            "no DIGITAL_GAIN control: never written; a neutral range [assumption]",
        ),
    };
    let _ = writeln!(text, "# {d_source}.");
    let _ = writeln!(
        text,
        "digital_gain: {{min_code: {d_min}, max_code: {d_max}, driver_default: {d_default}}}"
    );
    assumptions.push("two frames of delay for the exposure and the analogue gain".into());
    let _ = writeln!(
        text,
        "# [assumption] two frames for the exposure and the analogue gain; the\n\
         # frame length's must not land after the exposure, two as well."
    );
    let _ = writeln!(
        text,
        "delays: {{exposure: 2, analogue_gain: 2, vertical_blanking: 2}}"
    );
    let _ = writeln!(text, "# [assumption] half a period.");
    let _ = writeln!(text, "latch: {{deadline_fraction: 0.5}}");
    let _ = writeln!(text, "# [assumption] no group hold.");
    let _ = writeln!(text, "group_hold: false");
    assumptions.push(
        "neutral colour: no matrix, grey-world white balance, no lens shading, no defect map"
            .into(),
    );
    assumptions
        .push("noise: guessed from a generic small sensor at this gain range, not measured".into());
    let (noise_k, noise_read) = generic_noise(a_max, d_min, d_default);
    let _ = writeln!(
        text,
        "# [assumption] noise guessed from a generic small sensor at this gain range, not\n\
         # measured: the OV08X40's model brought to gain 1 and carried to this sensor's\n\
         # gains (the largest analogue code {a_max}, the held digital code {d_default}),\n\
         # in DN at 10 bits. Colour is neutral: no matrix, grey-world white balance, no\n\
         # lens shading, no defect map, until a tester's file gives them."
    );
    let _ = writeln!(
        text,
        "noise: {{k_dn_per_e: {noise_k:.9}, read_dn2: {noise_read:.9}, at: {{analogue: \
         {a_max}, digital: {d_default}}}}}"
    );
    let file = format!("{name}.yaml");
    let description = SensorDescription::from_yaml(Path::new(&file), text.as_bytes())
        .map_err(|e| format!("{name}: the driver's values do not make a description: {e}"))?;
    Ok(Probed {
        description,
        text,
        assumptions,
        skipped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn range(min: i64, max: i64, step: i64, default: i64) -> Range {
        Range {
            min,
            max,
            step,
            default,
        }
    }

    fn facts() -> DriverFacts {
        DriverFacts {
            name: "xx9999".into(),
            modes: vec![
                DriverMode {
                    code: BusCode::Srggb10,
                    width: 1928,
                    height: 1092,
                    active: Some((0, 0, 1928, 1092)),
                    pixel_rate: Some(180_000_000),
                    hblank: Some(range(272, 272, 1, 272)),
                    vblank: Some(range(8, 63_000, 1, 1160)),
                    exposure: Some(range(4, 2244, 1, 1000)),
                },
                DriverMode {
                    code: BusCode::Y10,
                    width: 640,
                    height: 480,
                    active: None,
                    pixel_rate: None,
                    hblank: None,
                    vblank: None,
                    exposure: None,
                },
            ],
            analogue: Some(range(16, 248, 1, 16)),
            digital: Some(range(256, 4095, 1, 1024)),
            flipped: false,
        }
    }

    #[test]
    fn a_driver_gives_a_valid_description_with_named_sources() {
        let probed = describe(&facts()).unwrap();
        let d = &probed.description;
        assert_eq!(d.name().as_str(), "xx9999");
        assert_eq!(d.modes().len(), 1);
        let m = &d.modes()[0];
        assert_eq!(m.cfa(), Cfa::Rggb);
        // (1928 + 272) / 180 MHz = 12222.2 ns.
        assert_eq!(m.line_time().ps(), 12_222_000);
        assert_eq!(m.frame_length().min().get(), 1092 + 1160);
        // 1092 + the VBLANK maximum 63000, under the 65535 cap.
        assert_eq!(m.frame_length().max().get(), 64_092);
        // The default frame 2252 minus the exposure maximum 2244.
        assert_eq!(m.exposure().margin().get(), 8);
        assert_eq!(d.black_level().levels(), [64; 4]);
        assert_eq!(d.analogue_gain().unity().get(), 16);
        assert_eq!(d.digital_gain().driver_default().get(), 1024);
        assert!(probed.skipped.iter().any(|s| s.contains("monochrome")));
        assert!(probed.text.contains("[driver]"));
        assert!(probed.text.contains("[assumption]"));
        assert!(probed
            .assumptions
            .iter()
            .any(|a| a.contains("black level 64")));
    }

    #[test]
    fn the_black_level_follows_the_depth() {
        for (code, black) in [
            (BusCode::Sgrbg8, 16),
            (BusCode::Sgrbg10, 64),
            (BusCode::Sgrbg12, 256),
        ] {
            let mut f = facts();
            f.modes[0].code = code;
            let probed = describe(&f).unwrap();
            assert_eq!(probed.description.black_level().levels(), [black; 4]);
            assert_eq!(
                probed.description.black_level().bits(),
                u32::from(code.bits())
            );
        }
    }

    #[test]
    fn a_silent_driver_still_gives_a_description() {
        let f = DriverFacts {
            name: "Quiet Cam".into(),
            modes: vec![DriverMode {
                code: BusCode::Sbggr10,
                width: 1280,
                height: 720,
                active: Some((0, 0, 4000, 3000)),
                pixel_rate: None,
                hblank: None,
                vblank: None,
                exposure: None,
            }],
            analogue: None,
            digital: None,
            flipped: true,
        };
        let probed = describe(&f).unwrap();
        assert_eq!(probed.description.name().as_str(), "quiet-cam");
        let m = &probed.description.modes()[0];
        assert_eq!(m.active_area().w(), 1280);
        assert!(probed.assumptions.len() >= 5, "{:?}", probed.assumptions);
        assert!(probed.text.contains("180-degree"));
    }

    /// What the noise stage makes of a sensor file's noise point at a frame
    /// of analogue ratio `x`: the OV08X40's entry scaled by the point's
    /// codes, K and read noise over the shipped file's, then taken at
    /// `x` times the 2.5 digital gain it holds: (a, b).
    fn stage_at(point: &crate::description::Noise, x: f64) -> (f64, f64) {
        let codes = f64::from(point.analogue_code().get()) * f64::from(point.digital_code().get());
        let entry_gain = 38.75 * codes / (1984.0 * 2560.0);
        let a = 2.9302 * point.k_dn_per_e() / 2.93;
        let b = 13.81 * point.read_dn2() / 13.81;
        let r = 2.5 * x / entry_gain;
        (a * r, (b - 1.0) * r * r + 1.0)
    }

    #[test]
    fn a_probed_noise_point_follows_the_drivers_gain_range() {
        let generic = |digital: f64, x: f64| {
            // The OV08X40 at gain 1, at the sensor's total gain.
            let total = x * digital;
            (
                2.9302 / 38.75 * total,
                (13.81 - 1.0) / (38.75 * 38.75) * total * total + 1.0,
            )
        };
        // Analogue codes 16..248 (1x at 16), digital held at 1024 over a
        // smallest code of 256: 4x.
        let probed = describe(&facts()).unwrap();
        let point = probed.description.noise();
        assert_eq!(point.analogue_code().get(), 248);
        assert_eq!(point.digital_code().get(), 1024);
        for x in [1.0, 4.0, 15.5] {
            let (a, b) = stage_at(point, x);
            let (want_a, want_b) = generic(4.0, x);
            assert!((a / want_a - 1.0).abs() < 1e-4, "a at {x}: {a} {want_a}");
            assert!((b / want_b - 1.0).abs() < 1e-4, "b at {x}: {b} {want_b}");
        }
        assert!(probed
            .assumptions
            .iter()
            .any(|a| a.contains("guessed from a generic small sensor")));
        assert!(probed.text.contains("guessed from a generic small sensor"));
        // A 12-bit sensor with a wider range and no DIGITAL_GAIN control
        // (held 1x): the variance follows its own total gain, in the same
        // unit (DN at 10 bits) whatever the bus depth.
        let mut wide = facts();
        wide.modes[0].code = BusCode::Sgrbg12;
        wide.analogue = Some(range(1, 1023, 1, 1));
        wide.digital = None;
        let wide = describe(&wide).unwrap();
        let point = wide.description.noise();
        assert_eq!(point.analogue_code().get(), 1023);
        for x in [1.0, 64.0, 1023.0] {
            let (a, b) = stage_at(point, x);
            let (want_a, want_b) = generic(1.0, x);
            assert!((a / want_a - 1.0).abs() < 1e-4, "a at {x}: {a} {want_a}");
            assert!((b / want_b - 1.0).abs() < 1e-4, "b at {x}: {b} {want_b}");
        }
    }

    #[test]
    fn a_mono_only_sensor_has_no_description() {
        let mut f = facts();
        f.modes.remove(0);
        assert!(describe(&f).unwrap_err().contains("no Bayer mode"));
    }
}
