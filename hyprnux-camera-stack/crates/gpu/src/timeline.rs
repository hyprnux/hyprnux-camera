//! Placing a frame's GPU timestamps on CLOCK_MONOTONIC, the clock of V4L2
//! buffer times and sync_file signal times.
//!
//! The Intel counter keeps 36 valid bits at 52.0833 ns a tick, so it wraps
//! every 3579 s; a raw timestamp alone cannot be ordered against one from an
//! hour earlier. A [`GpuTimeline`] keeps an extended (unwrapped) tick count:
//! - each calibration point becomes an [`Anchor`]. A point is
//!   [`CALIBRATION_SAMPLES`] calls of vkGetCalibratedTimestampsKHR (the
//!   counter and CLOCK_MONOTONIC sampled together, with the driver's bound on
//!   how far apart, maxDeviation) taken back to back; the sample with the
//!   smallest maxDeviation is kept, and the anchor records every sample's
//!   maxDeviation and how far apart the samples place the counter
//!   ([`CalibrationSet`]);
//! - a raw timestamp is unwrapped against the latest anchor and a CPU time
//!   known to be near it (the submission): the CPU time predicts the extended
//!   count, and the raw value's signed distance to the prediction, modulo the
//!   wrap, corrects it. Exact while the prediction is within half a wrap
//!   (30 minutes), which the CPU time guarantees;
//! - an extended count maps to CLOCK_MONOTONIC through the latest anchor and
//!   the nominal tick period.
//!
//! The stream calibrates at its start and every
//! [`CALIBRATION_INTERVAL_FRAMES`] frames, counted in frames, never on a
//! timer, between two frames: the previous one has completed and the next is
//! not submitted ([`QueueState::Idle`]). Each anchor after the first records
//! how far the previous one's prediction was off when it was taken: the
//! counter's drift against CLOCK_MONOTONIC (which NTP may slew), in
//! nanoseconds and parts per million.
//!
//! On ANV, maxDeviation does not bound a calibration's error: S6's first run
//! [measured] saw consecutive single calibrations disagree by a median of
//! 55 µs (up to 1.12 ms) while their maxDeviation had a median of 16 µs.

use serde::Serialize;

use crate::{tick_difference, Calibration, GpuError};

/// Frames between two calibrations of a stream.
pub const CALIBRATION_INTERVAL_FRAMES: u64 = 256;

/// Calibrations taken back to back at each calibration point.
///
/// Five, because:
/// - one call takes about its maxDeviation, 13 to 17 µs on ANV in S6's
///   first run [measured], so five take about 80 µs: less than half the
///   shortest frame's GPU time there (about 190 µs at 640x480), so a set
///   taken just after a submission is taken while the frame is in flight;
///   0.2 % of the sensor's 35 ms period;
/// - 5 of 132 back-to-back calibrations had a maxDeviation above 80 µs
///   [measured]; if inflated samples come independently at that rate, all
///   five are inflated with odds of 0.04^5, about 1e-7, against 6e-5 for
///   three [deduced].
pub const CALIBRATION_SAMPLES: usize = 5;

/// The stream's queue when a calibration set was taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum QueueState {
    /// Between frames: the previous frame has completed and the next is not
    /// submitted.
    Idle,
    /// Just after a frame's submission returned, before its completion was
    /// waited for.
    InFlight,
}

/// One call of vkGetCalibratedTimestampsKHR within a [`CalibrationSet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CalibrationSample {
    /// The counter, masked to its valid bits.
    pub device_ticks: u64,
    pub monotonic_ns: u64,
    pub max_deviation_ns: u64,
    /// Where this sample places the counter on CLOCK_MONOTONIC, minus where
    /// the kept sample does, in ns (see [`GpuTimeline::offset_ns`]):
    /// positive when this sample would map GPU times later. 0 for the kept
    /// one.
    pub offset_ns: i64,
}

/// The calibrations of one calibration point, taken back to back, and the
/// one kept.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CalibrationSet {
    pub queue: QueueState,
    /// In the order taken.
    pub samples: Vec<CalibrationSample>,
    /// Index of the kept sample: the smallest maxDeviation, the first one on
    /// a tie.
    pub kept: usize,
    /// The largest maxDeviation of the samples minus the smallest, in ns.
    pub max_deviation_spread_ns: u64,
    /// The largest [`CalibrationSample::offset_ns`] minus the smallest: how
    /// far apart the samples place the counter, in ns.
    pub offset_spread_ns: i64,
}

impl CalibrationSet {
    /// The kept sample, as a calibration.
    pub fn kept(&self) -> Calibration {
        let sample = self.samples[self.kept];
        Calibration {
            device_ticks: sample.device_ticks,
            monotonic_ns: sample.monotonic_ns,
            max_deviation_ns: sample.max_deviation_ns,
        }
    }
}

/// One calibration point, placed on the extended tick count.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Anchor {
    /// Frames the stream had completed when the calibration was taken.
    pub frame: u64,
    /// The kept sample's counter, masked to its valid bits.
    pub device_ticks: u64,
    /// The same, unwrapped.
    pub extended_ticks: u64,
    pub monotonic_ns: u64,
    /// The kept sample's maxDeviation: the driver's bound on the time
    /// between its two samples.
    pub max_deviation_ns: u64,
    /// Where the previous anchor placed this anchor's ticks on
    /// CLOCK_MONOTONIC, minus where the calibration found them; `None` for
    /// the first anchor.
    pub drift_ns: Option<i64>,
    /// `drift_ns` over the time since the previous anchor, in parts per
    /// million.
    pub drift_ppm: Option<f64>,
    /// Every sample of the point.
    pub sampling: CalibrationSet,
}

/// The extended tick count of one stream and its anchors.
#[derive(Debug, Clone)]
pub struct GpuTimeline {
    valid_bits: u32,
    mask: u64,
    period_ns: f64,
    anchors: Vec<Anchor>,
}

impl GpuTimeline {
    /// A timeline for a counter of `valid_bits` bits (1..=64) ticking every
    /// `period_ns` (finite and above 0), with no anchor yet.
    pub fn new(valid_bits: u32, period_ns: f64) -> Result<Self, GpuError> {
        if valid_bits == 0 || valid_bits > 64 {
            return Err(GpuError::Timeline("the counter needs 1 to 64 valid bits"));
        }
        if !period_ns.is_finite() || period_ns <= 0.0 {
            return Err(GpuError::Timeline(
                "the tick period must be a finite number of ns above 0",
            ));
        }
        let mask = if valid_bits == 64 {
            u64::MAX
        } else {
            (1u64 << valid_bits) - 1
        };
        Ok(Self {
            valid_bits,
            mask,
            period_ns,
            anchors: Vec::new(),
        })
    }

    pub fn valid_bits(&self) -> u32 {
        self.valid_bits
    }

    pub fn period_ns(&self) -> f64 {
        self.period_ns
    }

    pub fn anchors(&self) -> &[Anchor] {
        &self.anchors
    }

    /// A calibration is due before frame `frames_done` (counted from 0):
    /// before the first frame, then every [`CALIBRATION_INTERVAL_FRAMES`],
    /// unless one was already taken at that count.
    pub fn calibration_due(&self, frames_done: u64) -> bool {
        match self.anchors.last() {
            None => true,
            Some(last) => {
                frames_done.is_multiple_of(CALIBRATION_INTERVAL_FRAMES) && last.frame != frames_done
            }
        }
    }

    /// `calibrations`, taken back to back with the queue in `queue`, as a
    /// set: the one with the smallest maxDeviation kept, every sample placed
    /// against it. Refused when empty.
    pub fn calibration_set(
        &self,
        queue: QueueState,
        calibrations: &[Calibration],
    ) -> Result<CalibrationSet, GpuError> {
        let (kept, reference) = calibrations
            .iter()
            .enumerate()
            .min_by_key(|(_, calibration)| calibration.max_deviation_ns)
            .ok_or(GpuError::Timeline("a calibration set needs a sample"))?;
        let samples: Vec<CalibrationSample> = calibrations
            .iter()
            .map(|calibration| CalibrationSample {
                device_ticks: calibration.device_ticks & self.mask,
                monotonic_ns: calibration.monotonic_ns,
                max_deviation_ns: calibration.max_deviation_ns,
                offset_ns: self.offset_ns(calibration, reference),
            })
            .collect();
        let spread = |values: &mut dyn Iterator<Item = i128>| {
            let (min, max) = values.fold((i128::MAX, i128::MIN), |(min, max), value| {
                (min.min(value), max.max(value))
            });
            max - min
        };
        let max_deviation_spread_ns = spread(
            &mut samples
                .iter()
                .map(|sample| i128::from(sample.max_deviation_ns)),
        );
        let offset_spread_ns =
            spread(&mut samples.iter().map(|sample| i128::from(sample.offset_ns)));
        Ok(CalibrationSet {
            queue,
            kept,
            max_deviation_spread_ns: u64::try_from(max_deviation_spread_ns).unwrap_or(u64::MAX),
            offset_spread_ns: i64::try_from(offset_spread_ns).unwrap_or(i64::MAX),
            samples,
        })
    }

    /// Where `calibration` places the counter on CLOCK_MONOTONIC minus where
    /// `reference` does, in ns, at the nominal period: positive when
    /// `calibration` maps GPU times later. Exact while the two are less than
    /// half a wrap apart.
    pub fn offset_ns(&self, calibration: &Calibration, reference: &Calibration) -> i64 {
        let ticks = tick_difference(
            calibration.device_ticks & self.mask,
            reference.device_ticks & self.mask,
            self.valid_bits,
        );
        let elapsed = i128::from(calibration.monotonic_ns) - i128::from(reference.monotonic_ns);
        let offset = elapsed - (ticks as f64 * self.period_ns).round() as i128;
        i64::try_from(offset).unwrap_or(if offset < 0 { i64::MIN } else { i64::MAX })
    }

    /// The CLOCK_MONOTONIC time, in ns, of `raw` (masked to the valid bits)
    /// through `calibration` alone: for comparing calibrations on one frame.
    /// Exact while the two are less than half a wrap apart.
    pub fn monotonic_through(&self, calibration: &Calibration, raw: u64) -> i64 {
        let ticks = tick_difference(
            raw & self.mask,
            calibration.device_ticks & self.mask,
            self.valid_bits,
        );
        let at =
            i128::from(calibration.monotonic_ns) + (ticks as f64 * self.period_ns).round() as i128;
        i64::try_from(at).unwrap_or(if at < 0 { i64::MIN } else { i64::MAX })
    }

    /// Adds `calibration`, taken alone after `frames_done` frames, as the
    /// latest anchor (a set of one idle sample), and returns it.
    pub fn add_calibration(
        &mut self,
        frames_done: u64,
        calibration: Calibration,
    ) -> Result<Anchor, GpuError> {
        let set = self.calibration_set(QueueState::Idle, &[calibration])?;
        self.add_calibration_set(frames_done, set)
    }

    /// Adds `set`, taken after `frames_done` frames, as the latest anchor
    /// through its kept sample, and returns it. Refused when it would go back
    /// in time.
    pub fn add_calibration_set(
        &mut self,
        frames_done: u64,
        set: CalibrationSet,
    ) -> Result<Anchor, GpuError> {
        let calibration = set.kept();
        let device_ticks = calibration.device_ticks & self.mask;
        let anchor = match self.anchors.last() {
            None => Anchor {
                frame: frames_done,
                device_ticks,
                extended_ticks: device_ticks,
                monotonic_ns: calibration.monotonic_ns,
                max_deviation_ns: calibration.max_deviation_ns,
                drift_ns: None,
                drift_ppm: None,
                sampling: set,
            },
            Some(previous) => {
                if calibration.monotonic_ns < previous.monotonic_ns || frames_done < previous.frame
                {
                    return Err(GpuError::Timeline(
                        "a calibration is older than the anchor before it",
                    ));
                }
                let extended_ticks =
                    self.unwrap_from(previous, device_ticks, calibration.monotonic_ns)?;
                let predicted = self.map_from(previous, extended_ticks);
                let drift_ns = predicted - i128::from(calibration.monotonic_ns);
                let span = calibration.monotonic_ns - previous.monotonic_ns;
                let drift_ns = i64::try_from(drift_ns)
                    .map_err(|_| GpuError::Timeline("the drift does not fit 64 bits"))?;
                Anchor {
                    frame: frames_done,
                    device_ticks,
                    extended_ticks,
                    monotonic_ns: calibration.monotonic_ns,
                    max_deviation_ns: calibration.max_deviation_ns,
                    drift_ns: Some(drift_ns),
                    drift_ppm: (span > 0).then(|| drift_ns as f64 * 1e6 / span as f64),
                    sampling: set,
                }
            }
        };
        self.anchors.push(anchor.clone());
        Ok(anchor)
    }

    /// `raw`, a timestamp masked to the valid bits, as an extended count,
    /// given `near_monotonic_ns`, a CPU time close to when it was written
    /// (within half a wrap). Refused before the first calibration.
    pub fn unwrap(&self, raw: u64, near_monotonic_ns: u64) -> Result<u64, GpuError> {
        let anchor = self.latest()?;
        self.unwrap_from(anchor, raw & self.mask, near_monotonic_ns)
    }

    /// The CLOCK_MONOTONIC time of extended count `extended`, in ns,
    /// through the latest anchor. Refused before the first calibration.
    pub fn to_monotonic_ns(&self, extended: u64) -> Result<i64, GpuError> {
        let anchor = self.latest()?;
        i64::try_from(self.map_from(anchor, extended))
            .map_err(|_| GpuError::Timeline("a mapped time does not fit 64 bits"))
    }

    /// The duration of `ticks` ticks, in ns.
    pub fn ticks_to_ns(&self, ticks: i64) -> f64 {
        ticks as f64 * self.period_ns
    }

    fn latest(&self) -> Result<&Anchor, GpuError> {
        self.anchors
            .last()
            .ok_or(GpuError::Timeline("no calibration has been taken yet"))
    }

    fn unwrap_from(&self, anchor: &Anchor, raw: u64, near_ns: u64) -> Result<u64, GpuError> {
        let elapsed_ns = i128::from(near_ns) - i128::from(anchor.monotonic_ns);
        let elapsed_ticks = (elapsed_ns as f64 / self.period_ns).round() as i128;
        let expected = i128::from(anchor.extended_ticks) + elapsed_ticks;
        // The predicted count's low bits, as the counter would show them.
        let expected_raw = (expected.rem_euclid(1i128 << 64) as u64) & self.mask;
        let extended = expected + i128::from(tick_difference(raw, expected_raw, self.valid_bits));
        u64::try_from(extended)
            .map_err(|_| GpuError::Timeline("a timestamp unwraps before the counter's origin"))
    }

    fn map_from(&self, anchor: &Anchor, extended: u64) -> i128 {
        let ticks = i128::from(extended) - i128::from(anchor.extended_ticks);
        i128::from(anchor.monotonic_ns) + (ticks as f64 * self.period_ns).round() as i128
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BITS: u32 = 36;
    const PERIOD: f64 = 52.083_332;
    const WRAP: u64 = 1 << BITS;

    /// A simulated counter: `ticks(t)` for a CPU time `t`, starting at
    /// `origin_ticks` (extended) at `origin_ns`, running `ppm` fast.
    struct Counter {
        origin_ns: u64,
        origin_ticks: u64,
        ppm: f64,
    }

    impl Counter {
        fn extended(&self, at_ns: u64) -> u64 {
            let elapsed = (at_ns - self.origin_ns) as f64 * (1.0 + self.ppm * 1e-6);
            self.origin_ticks + (elapsed / PERIOD).round() as u64
        }

        fn calibration(&self, at_ns: u64) -> Calibration {
            Calibration {
                device_ticks: self.extended(at_ns) & (WRAP - 1),
                monotonic_ns: at_ns,
                max_deviation_ns: 100,
            }
        }
    }

    #[test]
    fn timestamps_unwrap_across_the_wrap() {
        // 10 ms before the wrap.
        let counter = Counter {
            origin_ns: 1_000_000_000,
            origin_ticks: WRAP - (10_000_000.0 / PERIOD) as u64,
            ppm: 0.0,
        };
        let mut timeline = GpuTimeline::new(BITS, PERIOD).unwrap();
        timeline
            .add_calibration(0, counter.calibration(1_000_000_000))
            .unwrap();
        let mut previous = 0;
        for frame in 0..100u64 {
            let at = 1_000_000_000 + frame * 1_000_000;
            let raw = counter.extended(at) & (WRAP - 1);
            let extended = timeline.unwrap(raw, at + 20_000).unwrap();
            assert_eq!(extended, counter.extended(at));
            assert!(extended > previous);
            previous = extended;
            let mapped = timeline.to_monotonic_ns(extended).unwrap();
            // The simulated counter rounds to whole ticks.
            assert!(
                (mapped - at as i64).abs() as f64 <= PERIOD,
                "frame {frame}: {mapped} vs {at}"
            );
        }
        assert!(previous > WRAP, "the run crossed the wrap");
    }

    #[test]
    fn a_calibration_after_a_long_gap_and_a_wrap_unwraps() {
        let counter = Counter {
            origin_ns: 5_000_000_000,
            origin_ticks: 123,
            ppm: 20.0,
        };
        let mut timeline = GpuTimeline::new(BITS, PERIOD).unwrap();
        timeline
            .add_calibration(0, counter.calibration(5_000_000_000))
            .unwrap();
        // 5000 s later: more than one wrap (3579 s).
        let later = 5_000_000_000 + 5_000 * 1_000_000_000;
        let anchor = timeline
            .add_calibration(256, counter.calibration(later))
            .unwrap();
        assert_eq!(anchor.extended_ticks, counter.extended(later));
        assert!(anchor.extended_ticks > WRAP);
        // 20 ppm fast over 5000 s is 100 ms early on the nominal period.
        let drift = anchor.drift_ns.unwrap();
        assert!((drift - 100_000_000).abs() < 10_000, "{drift}");
        assert!((anchor.drift_ppm.unwrap() - 20.0).abs() < 0.01);
    }

    #[test]
    fn calibrations_are_counted_in_frames() {
        let counter = Counter {
            origin_ns: 0,
            origin_ticks: 0,
            ppm: 0.0,
        };
        let mut timeline = GpuTimeline::new(BITS, PERIOD).unwrap();
        assert!(timeline.calibration_due(0));
        timeline
            .add_calibration(0, counter.calibration(10))
            .unwrap();
        assert!(!timeline.calibration_due(0));
        assert!(!timeline.calibration_due(255));
        assert!(timeline.calibration_due(256));
        timeline
            .add_calibration(256, counter.calibration(20))
            .unwrap();
        assert!(!timeline.calibration_due(256));
        assert!(timeline.calibration_due(512));
        assert!(timeline
            .add_calibration(300, counter.calibration(15))
            .is_err());
    }

    #[test]
    fn a_set_keeps_the_smallest_max_deviation_and_records_the_spread() {
        // Wraps 2 µs after the first sample: offsets survive the wrap.
        let counter = Counter {
            origin_ns: 1_000_000,
            origin_ticks: WRAP - 40,
            ppm: 0.0,
        };
        let mut timeline = GpuTimeline::new(BITS, PERIOD).unwrap();
        let at = |index: u64| 1_000_000 + index * 15_000;
        // Sample 1 read its counter 40 µs stale (its CPU time is 40 µs late
        // for its ticks), sample 3 has the smallest maxDeviation and is
        // right; sample 4 ties it later.
        let mut calibrations: Vec<Calibration> =
            (0..5).map(|i| counter.calibration(at(i))).collect();
        calibrations[1].monotonic_ns += 40_000;
        for (calibration, deviation) in calibrations
            .iter_mut()
            .zip([16_000, 14_000, 15_000, 13_000, 13_000])
        {
            calibration.max_deviation_ns = deviation;
        }
        let set = timeline
            .calibration_set(QueueState::Idle, &calibrations)
            .unwrap();
        assert_eq!(set.kept, 3, "the smallest maxDeviation, first on a tie");
        assert_eq!(set.kept(), calibrations[3]);
        assert_eq!(set.samples.len(), 5);
        assert_eq!(set.samples[3].offset_ns, 0);
        // Whole ticks: the others agree with the kept one within a tick.
        for index in [0, 2, 4] {
            assert!(
                (set.samples[index].offset_ns.abs() as f64) <= PERIOD,
                "{index}: {}",
                set.samples[index].offset_ns
            );
        }
        let stale = set.samples[1].offset_ns;
        assert!((stale - 40_000).abs() as f64 <= PERIOD, "{stale}");
        assert_eq!(set.max_deviation_spread_ns, 3_000);
        assert!((set.offset_spread_ns - 40_000).abs() as f64 <= 2.0 * PERIOD);
        let anchor = timeline.add_calibration_set(0, set.clone()).unwrap();
        assert_eq!(anchor.max_deviation_ns, 13_000);
        assert_eq!(anchor.monotonic_ns, at(3));
        assert_eq!(anchor.sampling, set);
        assert!(timeline.calibration_set(QueueState::InFlight, &[]).is_err());
    }

    #[test]
    fn a_calibration_maps_a_tick_alone() {
        let counter = Counter {
            origin_ns: 2_000_000,
            origin_ticks: WRAP - 10,
            ppm: 0.0,
        };
        let timeline = GpuTimeline::new(BITS, PERIOD).unwrap();
        let calibration = counter.calibration(2_000_000);
        // 1 ms later, after the wrap.
        let raw = counter.extended(3_000_000) & (WRAP - 1);
        let mapped = timeline.monotonic_through(&calibration, raw);
        assert!((mapped - 3_000_000).abs() as f64 <= PERIOD, "{mapped}");
        let late = Calibration {
            monotonic_ns: calibration.monotonic_ns + 7_000,
            ..calibration
        };
        assert_eq!(timeline.offset_ns(&late, &calibration), 7_000);
        assert_eq!(timeline.offset_ns(&calibration, &late), -7_000);
    }

    #[test]
    fn nothing_maps_before_a_calibration() {
        let timeline = GpuTimeline::new(BITS, PERIOD).unwrap();
        assert!(timeline.unwrap(5, 5).is_err());
        assert!(timeline.to_monotonic_ns(5).is_err());
        assert!(GpuTimeline::new(0, PERIOD).is_err());
        assert!(GpuTimeline::new(65, PERIOD).is_err());
        assert!(GpuTimeline::new(BITS, 0.0).is_err());
        assert!(GpuTimeline::new(BITS, f64::NAN).is_err());
    }
}
