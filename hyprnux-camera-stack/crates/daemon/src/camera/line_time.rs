//! The one line the daemon prints when the frame clock replaces the sensor
//! file's line time with the one it measured: once per change of
//! the line time in use, never per frame.

use hyprnux_camera_stack_sensor::settings::ExposureClamp;
use hyprnux_camera_stack_sensor::units::LineTime;

/// The line to print when `in_use` is not the line time last said (`noted`,
/// the file's at the start of the stream); `noted` then becomes `in_use`.
/// `None` on every frame where nothing changed.
pub fn recalibrated_note(noted: &mut LineTime, in_use: LineTime, file: LineTime) -> Option<String> {
    if in_use == *noted {
        return None;
    }
    *noted = in_use;
    let (used, file_ps) = (in_use.ps() as f64, file.ps() as f64);
    Some(format!(
        "line time recalibrated by the frame clock: {:.3} us in use, the sensor file's {:.3} us ({:+.2} %)",
        used / 1e6,
        file_ps / 1e6,
        (used / file_ps - 1.0) * 100.0
    ))
}

/// The one line to print when the measured line time `in_use` no longer
/// lets a manual exposure fit the 15 fps frame and it was cut:
/// the one in force when the clock measured it, or a reload's afterwards.
pub fn exposure_cut_note(cut: ExposureClamp, in_use: LineTime) -> String {
    format!(
        "manual exposure {} us no longer fits the 15 fps frame at the measured line time {:.3} us: {} us used (the settings file is unchanged)",
        cut.from.get(),
        in_use.ps() as f64 / 1e6,
        cut.to.get()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_sensor::settings::ExposureUs;

    fn line(ps: u64) -> LineTime {
        LineTime::from_ps(ps).unwrap()
    }

    #[test]
    fn the_cut_is_one_line_with_both_values_and_the_line() {
        let cut = ExposureClamp {
            from: ExposureUs::new(66_584).unwrap(),
            to: ExposureUs::new(66_557).unwrap(),
        };
        assert_eq!(
            exposure_cut_note(cut, line(15_800_000)),
            "manual exposure 66584 us no longer fits the 15 fps frame at the measured line time 15.800 us: 66557 us used (the settings file is unchanged)"
        );
    }

    /// The clock calibrates after 8 frames, to 13.3 µs under a 14.0 µs file:
    /// 200 frames give one line.
    #[test]
    fn the_recalibration_is_noted_once_not_per_frame() {
        let (file, measured) = (line(14_000_000), line(13_300_000));
        let mut noted = file;
        let mut lines = Vec::new();
        for frame in 0..200 {
            let in_use = if frame < 8 { file } else { measured };
            lines.extend(recalibrated_note(&mut noted, in_use, file));
        }
        println!("{lines:?}");
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert_eq!(
            lines[0],
            "line time recalibrated by the frame clock: 13.300 us in use, the sensor file's 14.000 us (-5.00 %)"
        );
        assert_eq!(noted, measured);
    }

    #[test]
    fn a_stream_that_never_recalibrates_says_nothing() {
        let file = line(14_000_000);
        let mut noted = file;
        for _ in 0..200 {
            assert_eq!(recalibrated_note(&mut noted, file, file), None);
        }
        assert_eq!(noted, file);
    }

    /// A recalibration later in the stream is one more line, with its own
    /// value; the same value again is not.
    #[test]
    fn a_later_change_is_noted_once_more() {
        let (file, first, second) = (line(14_000_000), line(13_300_000), line(13_500_000));
        let mut noted = file;
        let mut lines = Vec::new();
        for in_use in [file, first, first, second, second, second] {
            lines.extend(recalibrated_note(&mut noted, in_use, file));
        }
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].contains("13.300 us") && lines[1].contains("13.500 us"));
        assert_eq!(noted, second);
    }
}
