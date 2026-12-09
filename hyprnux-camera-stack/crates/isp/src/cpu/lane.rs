//! The L2 lane: the whole ISP on the CPU when no GPU lane passes, writing
//! straight into the output buffer's mapping (a [`MappedMemfd`]'s bytes at
//! runtime, a plain slice in the tests).
//!
//! A frame runs S1-S4 ([`run_sensor_domain`]), then S5 ([`run_s5`]), S6
//! ([`TemporalState::run`]) and S7 + S8 ([`run_s7_s8`]), each stage in row
//! bands or tiles pulled by `std::thread::scope` workers over the available
//! cores. The buffers between stages are allocated once per stream.
//!
//! Publish rule: the lane keeps the times of its last 64 published frames;
//! while their p95 is above 0.8 of the capture period it publishes every
//! second frame ([`publish_interval`]), and the others run S1-S4 only, so
//! the 3A still gets every frame's statistics. The temporal gap rule then
//! uses the period times the interval, so skipped frames do not halve ages.
//!
//! [`MappedMemfd`]: hyprnux_camera_stack_uapi::MappedMemfd

use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::time::Instant;

use super::colour::{run_s7_s8, OutputInput};
use super::jobs::StageError;
use super::opponent::OpponentPlanes;
use super::plane::SensorPlane;
use super::resample::{run_s5, S5Input};
use super::sensor::{run_sensor_domain, SensorError, SensorFrame, SensorInput};
use super::temporal::{TemporalOutcome, TemporalOutput, TemporalState};
use crate::layout::RawLayout;
use crate::output::OutputLayout;
use crate::params::{FrameParams, ParamError, SensorConfig, StageParams};
use crate::plan::Plan;
use crate::stats::Counter;
use crate::stream::{OutputNoise, StreamConfig, StreamError, StreamTables};
use crate::tables::{DefectMap, DefectThresholds, GainGrid, HistogramBins, NoiseAtGain};
use crate::tone::ToneCurve;

/// Published frames whose times the publish rule looks at.
pub const PUBLISH_WINDOW: usize = 64;

/// 1 (every frame) while `p95` is at most 0.8 of the period, else 2.
pub fn publish_interval(p95_ns: u64, period_ns: u64) -> u32 {
    if u128::from(p95_ns) * 10 > u128::from(period_ns) * 8 {
        2
    } else {
        1
    }
}

/// A frame the lane cannot process.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LaneError {
    #[error(transparent)]
    Sensor(#[from] SensorError),
    #[error(transparent)]
    Stage(#[from] StageError),
    #[error(transparent)]
    Params(#[from] ParamError),
    #[error(transparent)]
    Stream(#[from] StreamError),
}

/// One frame's inputs besides the stream's.
#[derive(Debug, Clone, Copy)]
pub struct LaneInput<'a> {
    /// The raw frame.
    pub frame: &'a [u8],
    pub grid: &'a GainGrid,
    pub thresholds: &'a DefectThresholds,
    pub bins: &'a HistogramBins,
    pub static_map: Option<&'a DefectMap>,
    pub config: &'a SensorConfig,
    pub frame_params: &'a FrameParams,
    /// The sensor's noise at the frame's gain.
    pub noise: &'a NoiseAtGain,
}

/// Wall times of one frame's stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StageTimes {
    pub sensor_ns: u64,
    pub s5_ns: u64,
    pub s6_ns: u64,
    pub s7_s8_ns: u64,
    pub total_ns: u64,
}

/// What S5-S8 did with a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputFrame {
    pub stages: StageParams,
    pub outcome: TemporalOutcome,
    /// Output pixels the CCM took above white.
    pub clipped_outputs: u32,
    pub times: StageTimes,
}

/// One frame through the lane.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneFrame {
    /// S1-S4's result; its `ClippedOutputs` counter (and the slot's) holds
    /// S8's count on a published frame.
    pub sensor: SensorFrame,
    /// `None` when the frame was not published (S1-S4 only).
    pub output: Option<OutputFrame>,
    pub times: StageTimes,
    /// The publish interval after this frame.
    pub interval: u32,
}

/// The CPU ISP of one stream.
#[derive(Debug, Clone)]
pub struct L2Lane {
    layout: RawLayout,
    plan: Plan,
    tables: StreamTables,
    threads: NonZeroUsize,
    linear: OpponentPlanes,
    clip: Vec<f32>,
    filtered: TemporalOutput,
    temporal: TemporalState,
    published_ns: VecDeque<u64>,
    interval: u32,
    frames: u64,
}

fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

impl L2Lane {
    /// Builds the stream's tables and buffers.
    pub fn new(
        layout: RawLayout,
        plan: Plan,
        config: StreamConfig,
        threads: NonZeroUsize,
    ) -> Result<L2Lane, LaneError> {
        let tables = StreamTables::new(&layout, &plan, config)?;
        let (w, h) = plan.output;
        let n = w as usize * h as usize;
        Ok(L2Lane {
            layout,
            plan,
            tables,
            threads,
            linear: OpponentPlanes::new(w, h),
            clip: vec![0.0; n],
            filtered: TemporalOutput::new(w, h),
            temporal: TemporalState::new(w, h),
            published_ns: VecDeque::with_capacity(PUBLISH_WINDOW),
            interval: 1,
            frames: 0,
        })
    }

    pub fn tables(&self) -> &StreamTables {
        &self.tables
    }

    /// Puts `curve` in force from the next frame on, as
    /// `IspPass::set_tone` does on the GPU: its table and its lookup
    /// squeeze. `false` when it is the curve in force.
    pub fn set_tone(&mut self, curve: &ToneCurve) -> Result<bool, LaneError> {
        let lut = curve.lut();
        if lut.len() != self.tables.lut.len() {
            return Err(LaneError::Stream(StreamError::Tone(lut.len())));
        }
        if lut == self.tables.lut.as_slice() && curve.squeeze() == self.tables.tone_squeeze {
            return Ok(false);
        }
        self.tables.lut.copy_from_slice(lut);
        self.tables.tone_squeeze = curve.squeeze();
        Ok(true)
    }

    pub fn output_layout(&self) -> &OutputLayout {
        &self.tables.output
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// 1 or 2: frames per published frame.
    pub fn interval(&self) -> u32 {
        self.interval
    }

    pub fn temporal(&self) -> &TemporalState {
        &self.temporal
    }

    /// S5's last output (the linear opponent planes) and S6's.
    pub fn linear(&self) -> &OpponentPlanes {
        &self.linear
    }

    pub fn filtered(&self) -> &TemporalOutput {
        &self.filtered
    }

    /// The p95 of the published frames' times in the window.
    pub fn p95_ns(&self) -> Option<u64> {
        let mut v: Vec<u64> = self.published_ns.iter().copied().collect();
        if v.is_empty() {
            return None;
        }
        v.sort_unstable();
        Some(v[(v.len() * 95).div_ceil(100) - 1])
    }

    /// Runs one frame: S1-S4 always, S5-S8 into `out` when the publish
    /// rule takes it.
    pub fn process(
        &mut self,
        input: &LaneInput<'_>,
        out: &mut [u8],
    ) -> Result<LaneFrame, LaneError> {
        let start = Instant::now();
        let publish = self.frames.is_multiple_of(u64::from(self.interval));
        self.frames += 1;
        let sensor_input = SensorInput {
            layout: &self.layout,
            frame: input.frame,
            plan: &self.plan,
            grid: input.grid,
            thresholds: input.thresholds,
            bins: input.bins,
            static_map: input.static_map,
            config: input.config,
            frame_params: input.frame_params,
            slot_bands: 1,
        };
        let mut sensor = run_sensor_domain(&sensor_input, self.threads)?;
        let sensor_ns = elapsed_ns(start);
        if !publish {
            let times = StageTimes {
                sensor_ns,
                total_ns: sensor_ns,
                ..StageTimes::default()
            };
            return Ok(LaneFrame {
                sensor,
                output: None,
                times,
                interval: self.interval,
            });
        }
        let mut output = self.process_plane(
            &sensor.plane,
            sensor.corrupt,
            input.frame_params,
            input.noise,
            input.grid.mean_gain(),
            out,
        )?;
        let clipped = output.clipped_outputs;
        sensor.counters[Counter::ClippedOutputs.index()] = clipped;
        if let Some(slot) = sensor.stats.as_mut() {
            slot.counters_mut()[Counter::ClippedOutputs.index()] = clipped;
        }
        let total = elapsed_ns(start);
        output.times.sensor_ns = sensor_ns;
        output.times.total_ns = total;
        if self.published_ns.len() == PUBLISH_WINDOW {
            self.published_ns.pop_front();
        }
        self.published_ns.push_back(total);
        if let Some(p95) = self.p95_ns() {
            self.interval = publish_interval(p95, self.tables.config.period_ns);
        }
        let times = output.times;
        Ok(LaneFrame {
            sensor,
            output: Some(output),
            times,
            interval: self.interval,
        })
    }

    /// S5-S8 on a sensor plane already through S1-S4: `corrupt` is the
    /// sensor domain's flag, `mean_gain` the gain grid's mean.
    pub fn process_plane(
        &mut self,
        plane: &SensorPlane,
        corrupt: bool,
        frame: &FrameParams,
        noise: &NoiseAtGain,
        mean_gain: f32,
        out: &mut [u8],
    ) -> Result<OutputFrame, LaneError> {
        let c = &self.tables.config;
        let period = c.period_ns.saturating_mul(u64::from(self.interval));
        let tf = self
            .temporal
            .plan_frame(frame, c.temporal, c.temporal_variant, corrupt, period);
        let noise = OutputNoise::new(noise, mean_gain, &self.tables.factors);
        let stages = StageParams::new(&self.tables, frame, noise, tf)?;
        let t5 = Instant::now();
        run_s5(
            &S5Input {
                plane,
                layout: &self.layout,
                tables: &self.tables,
                stage: &stages,
            },
            self.threads,
            &mut self.linear,
            &mut self.clip,
        )?;
        let t6 = Instant::now();
        let outcome = self.temporal.run(
            &self.linear,
            &tf,
            &noise,
            frame,
            self.threads,
            &mut self.filtered,
        )?;
        let t7 = Instant::now();
        let clipped_outputs = run_s7_s8(
            &OutputInput {
                planes: &self.filtered.planes,
                ages: &self.filtered.ages,
                clip: &self.clip,
                tables: &self.tables,
                stage: &stages,
            },
            self.threads,
            out,
        )?;
        let s7_s8_ns = elapsed_ns(t7);
        let times = StageTimes {
            sensor_ns: 0,
            s5_ns: u64::try_from((t6 - t5).as_nanos()).unwrap_or(u64::MAX),
            s6_ns: u64::try_from((t7 - t6).as_nanos()).unwrap_or(u64::MAX),
            s7_s8_ns,
            total_ns: elapsed_ns(t5),
        };
        Ok(OutputFrame {
            stages,
            outcome,
            clipped_outputs,
            times,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_publish_rule_halves_above_eight_tenths() {
        let period = 35_000_000;
        assert_eq!(publish_interval(28_000_000, period), 1);
        assert_eq!(publish_interval(28_000_001, period), 2);
        assert_eq!(publish_interval(0, period), 1);
        assert_eq!(publish_interval(u64::MAX, period), 2);
    }
}
