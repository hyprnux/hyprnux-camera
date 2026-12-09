//! The Y10 statistics of the IR loop: the sampling pattern, the face mean,
//! the percentile and clipped share, and frames refused whole.

#![allow(clippy::unwrap_used)]

mod common;

use hyprnux_camera_stack_aaa::{MonoAe, MonoError, MonoStats};
use hyprnux_camera_stack_sensor::units::Rect;

#[test]
fn every_4th_pixel_of_every_2nd_line() {
    let sensor = common::ir_sensor();
    let mode = sensor.modes()[0].clone();
    let mut stats = MonoStats::new(&sensor, &mode).unwrap();
    // A stride wider than the line; the pixels between samples at 1023
    // must not count.
    let stride = 656;
    let mut frame = vec![1023u16; stride * 368];
    for y in (0..368).step_by(2) {
        for x in (0..648).step_by(4) {
            // Face (x 100..200, y 50..150) at 300 DN above black, the rest
            // at 100; 1 % of the samples (the first 298) clipped.
            let v = if (100..200).contains(&x) && (50..150).contains(&y) {
                364
            } else {
                164
            };
            frame[y * stride + x] = v;
        }
    }
    let mut clipped = 0;
    'fill: for y in (0..368).step_by(2) {
        for x in (0..648).step_by(4) {
            if clipped == 298 {
                break 'fill;
            }
            if !((100..200).contains(&x) && (50..150).contains(&y)) {
                frame[y * stride + x] = 1023;
                clipped += 1;
            }
        }
    }
    let face = Rect::new(100, 50, 100, 100).unwrap();
    stats.compute(&frame, stride, Some(face)).unwrap();
    assert_eq!(stats.samples(), 162 * 184);
    assert_eq!(stats.samples(), 29_808);
    assert_eq!(stats.face_samples(), 25 * 50);
    assert_eq!(stats.face_mean(), Some(300.0));
    assert_eq!(stats.white(), 959.0);
    assert!((stats.clipped_share() - 298.0 / 29_808.0).abs() < 1e-12);
    // 1 % clipped: p99.5 is clipped, p98 is the background.
    assert_eq!(stats.percentile(0.995), 959.0);
    assert_eq!(stats.percentile(0.98), 300.0);
    assert_eq!(stats.percentile(0.5), 100.0);
}

#[test]
fn bad_frames_are_refused_and_the_last_statistics_stay() {
    let sensor = common::ir_sensor();
    let mode = sensor.modes()[0].clone();
    let mut stats = MonoStats::new(&sensor, &mode).unwrap();
    let frame = vec![164u16; 648 * 368];
    stats.compute(&frame, 648, None).unwrap();
    let kept = stats.clone();
    assert_eq!(
        stats.compute(&frame[1..], 648, None),
        Err(MonoError::Short {
            len: 648 * 368 - 1,
            need: 648 * 368
        })
    );
    assert!(matches!(
        stats.compute(&frame, 600, None),
        Err(MonoError::Stride { .. })
    ));
    let outside = Rect::new(600, 300, 100, 100).unwrap();
    assert!(matches!(
        stats.compute(&frame, 648, Some(outside)),
        Err(MonoError::Face(..))
    ));
    assert_eq!(stats, kept);
    // The colour sensor's mode is not monochrome.
    let colour = common::sensor();
    assert!(matches!(
        MonoAe::new(&colour, &colour.modes()[0]),
        Err(MonoError::NotMono(_))
    ));
}
