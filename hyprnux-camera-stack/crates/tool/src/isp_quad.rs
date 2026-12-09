//! `isp-render --pattern on|off|neutral`: the quad gain
//! correction of the OV08X40's 4-cell on both render paths, as the daemon
//! applies it on the full pipeline.
//!
//! The 16 positions of the sensor's 4x4 cell differ in gain, slowly over
//! the frame: a line pattern of period 4 (full size, 720p) or 2 (1080p).
//! Each path measures the field from each frame's per-phase zone sums,
//! before any gain, and applies it to the next frame (the field starts
//! neutral, so the first frame is not corrected):
//!
//! - the full pipeline: S4's phase sums (its plan asks for them,
//!   [`hyprnux_camera_stack_isp::stream_plan`]), the field written into
//!   S2's gain grid
//!   ([`QuadField::apply`], [`hyprnux_camera_stack_isp::IspPass::write_grid`]);
//!   the sense front (4x4 block reduction) has no phase sums and needs none:
//!   its block takes both positions of each colour on each axis once;
//! - the light path: the same sums on the CPU from the packed frame
//!   ([`quad_gain::phase_sums`]), the field sampled per 32x32 tile into the
//!   floor's quad gain table ([`QuadTable::of_field`]).
//!
//! The tuning (minimum level, warm-up, weight, step cap, bound) is the
//! sensor file's `quad_field`. `off` runs no correction (the tool before
//! this stage existed); `neutral` runs the stage with every gain 1, which must give
//! the same bytes as `off`.

use std::path::Path;

use anyhow::{bail, Context as _, Result};
use hyprnux_camera_stack_floor::cpu::Raw;
use hyprnux_camera_stack_floor::quad_gain::{self, QuadTable, UNITS_PER_DN};
use hyprnux_camera_stack_floor::setup::RAW_STRIDE;
use hyprnux_camera_stack_isp::stats::PhaseZone;
use hyprnux_camera_stack_isp::tables::GAIN_ONE;
use hyprnux_camera_stack_isp::{
    ov08x40, GainGrid, Packing, Plan, QuadField, QuadTuning, RawLayout, StatsSlot,
};
use hyprnux_camera_stack_sensor::SensorDescription;
use serde::Serialize;

const SENSOR_FILE: &[u8] = include_bytes!("../../../data/sensors/ov08x40.yaml");

/// What `--pattern` asks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum PatternMode {
    On,
    Off,
    Neutral,
}

impl PatternMode {
    pub fn parse(text: &str) -> Result<PatternMode> {
        Ok(match text {
            "on" => PatternMode::On,
            "off" => PatternMode::Off,
            "neutral" => PatternMode::Neutral,
            other => bail!("--pattern {other}: on, off or neutral"),
        })
    }
}

/// The shipped sensor file's quad field tuning.
pub fn tuning() -> Result<QuadTuning> {
    let sensor = SensorDescription::from_yaml(Path::new("ov08x40.yaml"), SENSOR_FILE)
        .map_err(|e| anyhow::anyhow!("the shipped sensor file: {e}"))?;
    let q = sensor
        .quad_field()
        .context("the shipped sensor file has no quad_field")?;
    Ok(QuadTuning::new(
        q.min_level_dn(),
        q.warm_up(),
        q.ema(),
        q.cap(),
        q.bound(),
    )?)
}

/// What `render.json` says of the correction.
#[derive(Debug, Clone, Serialize)]
pub struct PatternFacts {
    pub mode: PatternMode,
    /// Where the field comes from, or why there is none.
    pub source: String,
    /// The tuning: min_level_dn, warm_up, ema, cap, bound.
    pub tuning: Option<[f64; 5]>,
    /// Zones across and down.
    pub zones: Option<(u32, u32)>,
    /// Field updates before the last frame (the frames before it).
    pub updates: u32,
    /// The last frame's gains (Q4.12 / 4096), smallest and largest.
    pub gain_range: Option<(f64, f64)>,
}

fn tuning_facts(t: &QuadTuning) -> [f64; 5] {
    [
        f64::from(t.min_level_dn()),
        f64::from(t.warm_up()),
        f64::from(t.ema()),
        f64::from(t.cap()),
        f64::from(t.bound()),
    ]
}

fn range(gains: impl Iterator<Item = u16>) -> Option<(f64, f64)> {
    gains
        .fold(None, |r: Option<(u16, u16)>, g| match r {
            None => Some((g, g)),
            Some((lo, hi)) => Some((lo.min(g), hi.max(g))),
        })
        .map(|(lo, hi)| {
            let one = f64::from(GAIN_ONE);
            (f64::from(lo) / one, f64::from(hi) / one)
        })
}

/// The light path's field and table.
pub struct LightField {
    mode: PatternMode,
    field: Option<QuadField>,
    sums: Vec<PhaseZone>,
    table: Option<QuadTable>,
}

impl LightField {
    pub fn new(mode: PatternMode) -> Result<LightField> {
        let field = match mode {
            PatternMode::On => {
                let layout = ov08x40(Packing::Csi2Raw10, RAW_STRIDE)?;
                Some(QuadField::new(
                    &layout,
                    quad_gain::zone_grid(),
                    tuning()?,
                    UNITS_PER_DN as f32,
                )?)
            }
            PatternMode::Off | PatternMode::Neutral => None,
        };
        let table = (mode != PatternMode::Off).then(QuadTable::neutral);
        Ok(LightField {
            mode,
            field,
            sums: Vec::new(),
            table,
        })
    }

    /// The table of the next frame (`None`: the stage off).
    pub fn table(&self) -> Option<&QuadTable> {
        self.table.as_ref()
    }

    /// After a frame: its sums (`raw`, read with the frame's defect
    /// correction) move the field; the next frame's table follows.
    pub fn update(&mut self, raw: &Raw) -> Result<()> {
        if let Some(field) = self.field.as_mut() {
            quad_gain::phase_sums(raw, &mut self.sums);
            field.update_from_zones(&self.sums)?;
            self.table = Some(QuadTable::of_field(field));
        }
        Ok(())
    }

    /// The facts of the current table (the next frame's).
    pub fn facts(&self) -> PatternFacts {
        let gains = self.table.as_ref().map(|t| {
            t.words()
                .iter()
                .flat_map(|w| [(w & 0xffff) as u16, (w >> 16) as u16])
        });
        PatternFacts {
            mode: self.mode,
            source: match self.mode {
                PatternMode::On => "the CPU's per-phase zone sums of each frame (S4's rule, \
                                    after the static defect correction), per 32x32 tile"
                    .into(),
                PatternMode::Neutral => "every gain 1".into(),
                PatternMode::Off => "none: the stage off".into(),
            },
            tuning: self.field.as_ref().map(|f| tuning_facts(f.tuning())),
            zones: self.field.as_ref().map(|f| f.zones().zones()),
            updates: self.field.as_ref().map_or(0, QuadField::updates),
            gain_range: gains.and_then(range),
        }
    }
}

/// The full pipeline's field and the gain grid each frame is prepared
/// with.
pub struct FullField {
    mode: PatternMode,
    field: Option<QuadField>,
    grid: GainGrid,
    work: Vec<u16>,
    next_id: u32,
    source: String,
}

impl FullField {
    /// The field of a stream planned as `plan` (by
    /// [`hyprnux_camera_stack_isp::stream_plan`]) over `base`, the grid
    /// without the field; `passes`: the pass runs the passes front (the
    /// sense front takes no field).
    pub fn new(
        mode: PatternMode,
        layout: &RawLayout,
        plan: &Plan,
        base: &GainGrid,
        passes: bool,
    ) -> Result<FullField> {
        let mut grid = base.clone();
        let mut next_id = base.id().wrapping_add(1);
        let (field, source) = match mode {
            PatternMode::Off => (None, "none: the grid without a field".to_owned()),
            _ if !passes => (
                None,
                "none: the sense front (its 4x4 block cancels the field)".to_owned(),
            ),
            PatternMode::Neutral => {
                let plane = (grid.nodes_x() * grid.nodes_y()) as usize;
                grid.set_field(next_id, &vec![GAIN_ONE; 16 * plane])?;
                next_id = next_id.wrapping_add(1);
                (None, "every gain 1 in the grid".to_owned())
            }
            PatternMode::On if plan.window.phase_sums => (
                Some(QuadField::of_plan(layout, plan, tuning()?)?),
                "S4's per-phase zone sums of each frame, into S2's gain grid".to_owned(),
            ),
            PatternMode::On => (
                None,
                "none: no phase sums on this plan (the sense front's 4x4 block cancels the field)"
                    .to_owned(),
            ),
        };
        Ok(FullField {
            mode,
            field,
            grid,
            work: Vec::new(),
            next_id,
            source,
        })
    }

    /// The grid the next frame is prepared with.
    pub fn grid(&self) -> &GainGrid {
        &self.grid
    }

    /// After a frame: its statistics move the field, written into the grid
    /// under a new id.
    pub fn update(&mut self, stats: Option<&StatsSlot>) -> Result<()> {
        if let (Some(field), Some(stats)) = (self.field.as_mut(), stats) {
            if field.update_from_slot(stats)? {
                field.apply(&mut self.grid, self.next_id, &mut self.work)?;
                self.next_id = self.next_id.wrapping_add(1);
            }
        }
        Ok(())
    }

    /// The facts of the current grid (the next frame's).
    pub fn facts(&self) -> PatternFacts {
        PatternFacts {
            mode: self.mode,
            source: self.source.clone(),
            tuning: self.field.as_ref().map(|f| tuning_facts(f.tuning())),
            zones: self.field.as_ref().map(|f| f.zones().zones()),
            updates: self.field.as_ref().map_or(0, QuadField::updates),
            gain_range: match self.mode {
                PatternMode::Off => None,
                PatternMode::Neutral => Some((1.0, 1.0)),
                PatternMode::On => range(self.work.iter().copied()),
            },
        }
    }
}
