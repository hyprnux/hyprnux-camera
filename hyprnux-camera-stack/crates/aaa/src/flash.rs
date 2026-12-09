//! The flash-frame counter (design §4, "Without jerks, measured"): a flash
//! is a frame whose log2 L departs from the mean of its neighbours' by
//! more than 0.04 EV while they agree within 0.015 EV, L the output
//! luminance in the linear domain. A light step is no flash (its
//! neighbours disagree); a split write that brightens one frame is.
//!
//! The daemon feeds it each delivered frame's output level (the metered
//! mid-tones times the digital gain); the simulator feeds it the truth.
//! Neighbours are consecutive frames: a lost frame starts over.

use hyprnux_camera_stack_sensor::units::FrameIndex;

/// The departure that makes a flash, EV.
pub const FLASH_EV: f64 = 0.04;
/// How close the neighbours must be, EV.
pub const AGREE_EV: f64 = 0.015;

/// Counts flash frames over a stream.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FlashCounter {
    /// The two frames before, oldest first: (index, log2 L).
    window: [Option<(FrameIndex, f64)>; 2],
    count: u64,
}

impl FlashCounter {
    pub const fn new() -> FlashCounter {
        FlashCounter {
            window: [None, None],
            count: 0,
        }
    }

    /// Frame `frame` had output level `level` (> 0, linear); returns the
    /// frame before it when that one is a flash.
    pub fn push(&mut self, frame: FrameIndex, level: f64) -> Option<FrameIndex> {
        let l = level.max(f64::MIN_POSITIVE).log2();
        let follows =
            |w: Option<(FrameIndex, f64)>, k: FrameIndex| w.is_some_and(|(i, _)| i.plus(1) == k);
        if !follows(self.window[1], frame) {
            self.window = [None, Some((frame, l))];
            return None;
        }
        let flash = match self.window {
            [Some((_, a)), Some((k, b))] => {
                let agree = (a - l).abs() <= AGREE_EV;
                (agree && (b - (a + l) / 2.0).abs() > FLASH_EV).then_some(k)
            }
            _ => None,
        };
        self.count += u64::from(flash.is_some());
        self.window = [self.window[1], Some((frame, l))];
        flash
    }

    pub const fn count(&self) -> u64 {
        self.count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(levels: &[f64]) -> Vec<u64> {
        let mut c = FlashCounter::new();
        levels
            .iter()
            .enumerate()
            .filter_map(|(k, &ev)| c.push(FrameIndex::new(k as u64), ev.exp2()))
            .map(FrameIndex::get)
            .collect()
    }

    #[test]
    fn a_lone_frame_off_its_agreeing_neighbours_is_a_flash() {
        assert_eq!(feed(&[0.0, 0.0, 0.05, 0.0, 0.0]), [2]);
        assert_eq!(feed(&[0.0, 0.0, -1.0, 0.01, 0.01]), [2]);
        // Within 0.04 EV: no flash.
        assert!(feed(&[0.0, 0.039, 0.0]).is_empty());
        // Neighbours apart by more than 0.015 EV: a step, no flash.
        assert!(feed(&[0.0, 0.0, 2.0, 2.0, 1.0, 0.5, 0.25]).is_empty());
        assert!(feed(&[0.0, 0.5, 0.02]).is_empty());
    }

    #[test]
    fn a_lost_frame_breaks_the_neighbourhood() {
        let mut c = FlashCounter::new();
        assert_eq!(c.push(FrameIndex::new(0), 1.0), None);
        assert_eq!(c.push(FrameIndex::new(1), 2.0), None);
        // Frame 2 lost: 1, 3, 4 are not neighbours.
        assert_eq!(c.push(FrameIndex::new(3), 1.0), None);
        assert_eq!(c.push(FrameIndex::new(4), 1.0), None);
        assert_eq!(c.push(FrameIndex::new(5), 2.0), None);
        assert_eq!(c.push(FrameIndex::new(6), 1.0), Some(FrameIndex::new(5)));
        assert_eq!(c.count(), 1);
    }
}
