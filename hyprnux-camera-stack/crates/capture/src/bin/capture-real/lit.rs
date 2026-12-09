//! The lit takes of `capture-real stream`:
//!
//! - `--program FILE`: a list of control steps, each written in one
//!   S_EXT_CTRLS at a chosen position after the frame_sync of its frame
//!   (delays, latch positions, linearity sweeps);
//! - `--sched FILE`: requests driven through the sensor crate's control
//!   scheduler ([`SensorControl`]), the path the daemon uses, with the
//!   frame the scheduler predicts for each landing recorded per frame.
//!
//! Every value is checked against the range the driver reports before it is
//! written. Only records leave: the analysis reads the TSV files.

use std::fmt::Write as _;
use std::path::Path;

use hyprnux_camera_stack_capture::controls::{self, CID_ANALOGUE_GAIN, CID_EXPOSURE, CID_VBLANK};
use hyprnux_camera_stack_sensor::ledger::{Applied, CallSpan, ControlBatch, ControlWrite};
use hyprnux_camera_stack_sensor::units::Timestamp as SensorTs;
use hyprnux_camera_stack_sensor::{Request, SensorControl, SensorDescription};
use hyprnux_camera_stack_uapi::subdev::{ExtControl, SubdevDevice, CID_DIGITAL_GAIN};
use hyprnux_camera_stack_uapi::{monotonic_ns, UapiError};

use super::Failure;

/// The image height: VBLANK = frame length - height.
const HEIGHT: u32 = 2176;

/// The controls a program step may write.
const PROGRAM_CONTROLS: [(&str, u32); 4] = [
    ("exposure", CID_EXPOSURE),
    ("analogue_gain", CID_ANALOGUE_GAIN),
    ("digital_gain", CID_DIGITAL_GAIN),
    ("vertical_blanking", CID_VBLANK),
];

/// One program step: from the frame_sync of its first frame plus `pos_ns`,
/// its controls in one call; then `hold` frames until the next step.
#[derive(Debug, Clone)]
pub struct Step {
    pub label: String,
    pub hold: u64,
    pub pos_ns: u64,
    pub controls: Vec<(u32, i64)>,
}

/// `label hold pos_ms name=value[,name=value...]` per line; `#` comments.
/// A step that writes vertical_blanking writes nothing else, so that an
/// exposure is always checked against the maximum the frame length allows.
pub fn parse_program(path: &Path) -> Result<Vec<Step>, Failure> {
    let text = std::fs::read_to_string(path)?;
    let mut steps = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        let [label, hold, pos, list] = parts[..] else {
            return Err(format!("program line {}: label hold pos_ms controls", n + 1).into());
        };
        let pos_ms: f64 = pos.parse()?;
        if !(0.0..=60.0).contains(&pos_ms) {
            return Err(format!("program line {}: pos {pos_ms} ms out of 0..60", n + 1).into());
        }
        let mut controls = Vec::new();
        for item in list.split(',') {
            let (name, value) = item
                .split_once('=')
                .ok_or_else(|| format!("program line {}: {item}: name=value", n + 1))?;
            let id = PROGRAM_CONTROLS
                .iter()
                .find(|(c, _)| *c == name)
                .map(|(_, id)| *id)
                .ok_or_else(|| format!("program line {}: {name} is not writable here", n + 1))?;
            controls.push((id, value.parse::<i64>()?));
        }
        if controls.len() > 1 && controls.iter().any(|(id, _)| *id == CID_VBLANK) {
            return Err(format!("program line {}: vertical_blanking goes alone", n + 1).into());
        }
        steps.push(Step {
            label: label.to_owned(),
            hold: hold.parse::<u64>()?.max(1),
            pos_ns: (pos_ms * 1e6) as u64,
            controls,
        });
    }
    if steps.is_empty() {
        return Err("empty program".into());
    }
    Ok(steps)
}

/// One program write as it happened.
#[derive(Debug, Clone)]
pub struct ProgramRec {
    pub step: usize,
    pub frame: u32,
    pub target_ns: u64,
    pub start_after_sof: u64,
    pub end_after_sof: u64,
    pub duration: u64,
    pub outcome: String,
    pub held: String,
}

/// Checks every value against the driver's range (and step), then writes
/// them in one call. Never writes a value outside the range.
pub fn write_step(
    sensor: &SubdevDevice,
    step: &Step,
    index: usize,
    frame: u32,
    sof_ns: u64,
) -> ProgramRec {
    let mut rec = ProgramRec {
        step: index,
        frame,
        target_ns: step.pos_ns,
        start_after_sof: 0,
        end_after_sof: 0,
        duration: 0,
        outcome: String::new(),
        held: String::new(),
    };
    let mut c: Vec<ExtControl> = Vec::with_capacity(step.controls.len());
    for &(id, value) in &step.controls {
        let info = match sensor.query_control(id) {
            Ok(i) => i,
            Err(e) => {
                rec.outcome = format!("not written: query {id:#x}: {e}");
                return rec;
            }
        };
        let st = i64::try_from(info.step).unwrap_or(1).max(1);
        if value < info.minimum || value > info.maximum || (value - info.minimum) % st != 0 {
            rec.outcome = format!(
                "not written: {id:#x}={value} outside {}..{} step {st}",
                info.minimum, info.maximum
            );
            return rec;
        }
        let Ok(v) = i32::try_from(value) else {
            rec.outcome = "not written: value too large".to_owned();
            return rec;
        };
        c.push(ExtControl::new(id, v));
    }
    let t0 = monotonic_ns();
    let r = sensor.set_controls(&mut c);
    let t1 = monotonic_ns();
    rec.start_after_sof = t0.saturating_sub(sof_ns);
    rec.end_after_sof = t1.saturating_sub(sof_ns);
    rec.duration = t1 - t0;
    rec.outcome = match r {
        Ok(()) => "ok".to_owned(),
        Err(e) => format!("refused: {e}"),
    };
    rec.held = c
        .iter()
        .map(|x| format!("{:#x}={}", x.id(), x.value()))
        .collect::<Vec<_>>()
        .join(",");
    rec
}

pub fn write_program_tsv(
    out: &Path,
    tag: &str,
    steps: &[Step],
    recs: &[ProgramRec],
) -> Result<(), Failure> {
    let mut tsv = String::from(
        "step\tlabel\tframe\thold\ttarget_ns\tstart_ns\tend_ns\tduration_ns\tcontrols\theld\toutcome\n",
    );
    for r in recs {
        let s = &steps[r.step];
        let list: Vec<String> = s
            .controls
            .iter()
            .map(|(id, v)| format!("{id:#x}={v}"))
            .collect();
        let _ = writeln!(
            tsv,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.step,
            s.label,
            r.frame,
            s.hold,
            r.target_ns,
            r.start_after_sof,
            r.end_after_sof,
            r.duration,
            list.join(","),
            r.held,
            r.outcome
        );
    }
    std::fs::write(out.join(format!("{tag}-program.tsv")), tsv)?;
    let ends: Vec<u64> = recs.iter().map(|r| r.end_after_sof).collect();
    let starts: Vec<u64> = recs
        .iter()
        .map(|r| r.start_after_sof.saturating_sub(r.target_ns))
        .collect();
    let failed = recs.iter().filter(|r| r.outcome != "ok").count();
    println!(
        "program: steps={} written={} not_ok={failed}",
        steps.len(),
        recs.len()
    );
    println!(
        "{}",
        super::summary("program write start - target", &starts, true)
    );
    println!(
        "{}",
        super::summary("program write end after frame_sync", &ends, true)
    );
    Ok(())
}

// ------------------------------------------------------------ scheduler

/// One landed frame as the scheduler saw it.
#[derive(Debug, Clone, Copy)]
pub struct SchedFrame {
    pub sequence: u32,
    pub index: u64,
    pub residual_ns: i64,
    pub lost: u64,
    pub reanchored: bool,
    pub usable: bool,
    pub exposure: u32,
    pub gain: u32,
    pub frame_length: u32,
    pub confident: bool,
    pub wanted_exposure: u32,
    pub wanted_gain: u32,
}

/// One call the scheduler submitted.
#[derive(Debug, Clone)]
pub struct SchedCall {
    /// The frame_sync sequence of the window it ran in (kernel numbering).
    pub sof_frame: u32,
    /// The ledger's issue frame (scheduler numbering).
    pub issue: u64,
    pub batch: String,
    pub start_after_sof: u64,
    pub end_after_sof: u64,
    pub ok: bool,
    pub slip: u8,
}

pub struct Sched {
    control: SensorControl,
    /// The frame length every request asks for (height + vertical_blanking).
    frame_length: u32,
    states: Vec<(u32, u32)>,
    every: u64,
    changes: u64,
    made: u64,
    since: u64,
    current: usize,
    rng: u64,
    last_sof: Option<(u32, u64)>,
    pub frames: Vec<SchedFrame>,
    pub calls: Vec<SchedCall>,
    pub refused: u64,
}

/// `exposure gain` per line: the states the requests move between.
pub fn parse_states(path: &Path) -> Result<Vec<(u32, u32)>, Failure> {
    let text = std::fs::read_to_string(path)?;
    let mut states = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (e, g) = line
            .split_once(char::is_whitespace)
            .ok_or("states: exposure gain per line")?;
        states.push((e.trim().parse()?, g.trim().parse()?));
    }
    if states.len() < 2 {
        return Err("states: at least two".into());
    }
    Ok(states)
}

impl Sched {
    /// The scheduler for the sensor's first mode, starting in `states[0]`
    /// (written before STREAMON by the caller) at `frame_length` lines
    /// (height + the vertical_blanking the caller wrote).
    pub fn new(
        sensor: &SensorDescription,
        frame_length: u32,
        states: Vec<(u32, u32)>,
        every: u64,
        changes: u64,
        seed: u64,
    ) -> Result<Self, Failure> {
        let mode = sensor.modes().first().ok_or("sensor file without a mode")?;
        let (e, g) = states[0];
        let control = SensorControl::new(
            sensor,
            mode,
            Request {
                frame_length,
                exposure: e,
                analogue_gain: g,
            },
        );
        Ok(Self {
            control,
            frame_length,
            states,
            every: every.max(1),
            changes,
            made: 0,
            since: 0,
            current: 0,
            rng: seed | 1,
            last_sof: None,
            frames: Vec::new(),
            calls: Vec::new(),
            refused: 0,
        })
    }

    pub fn initial(&self) -> (u32, u32) {
        self.states[0]
    }

    fn submit(&mut self, sensor: &SubdevDevice, mut batch: Option<ControlBatch>) {
        while let Some(b) = batch.take() {
            let mut encoded = controls::encode(&b, HEIGHT);
            let (sof_frame, sof_ns) = self.last_sof.unwrap_or((0, 0));
            let t0 = monotonic_ns();
            let r = sensor.set_controls(encoded.as_mut_slice());
            let t1 = monotonic_ns();
            let span = CallSpan {
                start: SensorTs::from_ns(t0),
                end: SensorTs::from_ns(t1),
            };
            let text: Vec<String> = b
                .iter()
                .map(|w| match w {
                    ControlWrite::FrameLength(l) => format!("frame_length={}", l.get()),
                    ControlWrite::Exposure(l) => format!("exposure={}", l.get()),
                    ControlWrite::AnalogueGain(c) => format!("gain={}", c.get()),
                    ControlWrite::DigitalGain(c) => format!("digital={}", c.get()),
                })
                .collect();
            let ok = r.is_ok();
            if ok {
                batch = self
                    .control
                    .on_call_done(span, SensorTs::from_ns(monotonic_ns()));
            } else {
                self.refused += 1;
                println!("sched call refused at frame {sof_frame}: {r:?}");
                let applied = match r {
                    Err(UapiError::Controls {
                        error_idx, count, ..
                    }) => Applied::from_error_idx(error_idx, count),
                    _ => Applied::Unknown,
                };
                self.control.on_call_failed(span, applied);
            }
            let newest = self.control.ledger().records().next().copied();
            self.calls.push(SchedCall {
                sof_frame,
                issue: newest.map_or(0, |r| r.issue.get()),
                batch: text.join(","),
                start_after_sof: t0.saturating_sub(sof_ns),
                end_after_sof: t1.saturating_sub(sof_ns),
                ok,
                slip: newest.map_or(0, |r| r.slip),
            });
        }
    }

    /// A frame_sync: the scheduler's window opens; its call, if any, goes
    /// out at once (inline, as decision D3 of the capture).
    pub fn on_sof(&mut self, sensor: &SubdevDevice, frame: u32, ts_ns: u64) {
        self.last_sof = Some((frame, ts_ns));
        let batch = self
            .control
            .on_start_of_frame(SensorTs::from_ns(ts_ns), SensorTs::from_ns(monotonic_ns()));
        self.submit(sensor, batch);
    }

    /// A captured frame with its start-of-frame stamp: landed on the clock,
    /// recorded with the controls the ledger says are in effect, then the
    /// next request when it is due.
    pub fn on_frame(&mut self, sensor: &SubdevDevice, sequence: u32, sof_ns: u64) {
        let Some(view) = self.control.on_frame(SensorTs::from_ns(sof_ns)) else {
            println!("sched: the clock refused frame {sequence}");
            return;
        };
        let wanted = self.control.wanted();
        self.frames.push(SchedFrame {
            sequence,
            index: view.landing.frame.get(),
            residual_ns: view.landing.residual_ns,
            lost: view.landing.lost,
            reanchored: view.landing.reanchored,
            usable: view.usable,
            exposure: view.controls.state.exposure.get(),
            gain: view.controls.state.analogue_gain.get(),
            frame_length: view.controls.state.frame_length.get(),
            confident: view.controls.confident,
            wanted_exposure: wanted.exposure.get(),
            wanted_gain: wanted.analogue_gain.get(),
        });
        self.since += 1;
        if self.since >= self.every && self.made < self.changes {
            self.since = 0;
            self.made += 1;
            // The next state: pseudo-random, never the current one.
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            let others = self.states.len() as u64 - 1;
            let pick = (self.rng % others) as usize;
            let next = if pick >= self.current { pick + 1 } else { pick };
            self.current = next;
            let (e, g) = self.states[next];
            self.control.request(Request {
                frame_length: self.frame_length,
                exposure: e,
                analogue_gain: g,
            });
        }
        let batch = self
            .control
            .on_request_ready(SensorTs::from_ns(monotonic_ns()));
        self.submit(sensor, batch);
    }

    pub fn report(&self, out: &Path, tag: &str) -> Result<(), Failure> {
        let mut tsv = String::from(
            "sequence\tindex\tresidual_ns\tlost\treanchored\tusable\texposure\tgain\tframe_length\tconfident\twanted_exposure\twanted_gain\n",
        );
        for f in &self.frames {
            let _ = writeln!(
                tsv,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                f.sequence,
                f.index,
                f.residual_ns,
                f.lost,
                u8::from(f.reanchored),
                u8::from(f.usable),
                f.exposure,
                f.gain,
                f.frame_length,
                u8::from(f.confident),
                f.wanted_exposure,
                f.wanted_gain
            );
        }
        std::fs::write(out.join(format!("{tag}-sched-frames.tsv")), tsv)?;
        let mut tsv = String::from("sof_frame\tissue\tbatch\tstart_ns\tend_ns\tok\tslip\n");
        for c in &self.calls {
            let _ = writeln!(
                tsv,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                c.sof_frame,
                c.issue,
                c.batch,
                c.start_after_sof,
                c.end_after_sof,
                u8::from(c.ok),
                c.slip
            );
        }
        std::fs::write(out.join(format!("{tag}-sched-calls.tsv")), tsv)?;
        let k = self.control.counters();
        let clock = self.control.clock().counters();
        println!(
            "sched: requests={} calls={} deferred={} busy={} uncertain={} failed={} refused_seen={} controls_failed={} frames_landed={} clock lost={} reanchored={} skipped={} refused={} recalibrated={}",
            self.made,
            k.calls,
            k.deferred,
            k.busy,
            k.uncertain,
            k.failed,
            self.refused,
            self.control.controls_failed(),
            self.frames.len(),
            clock.lost,
            clock.reanchored,
            clock.skipped,
            clock.refused,
            self.control.clock().recalibrated()
        );
        let ends: Vec<u64> = self.calls.iter().map(|c| c.end_after_sof).collect();
        println!(
            "{}",
            super::summary("sched call end after frame_sync", &ends, true)
        );
        Ok(())
    }
}
