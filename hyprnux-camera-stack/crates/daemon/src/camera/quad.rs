//! The quad gain field on a stream: the OV08X40's 16 cell
//! positions differ in gain, slowly over the frame, and show as a line
//! pattern. On the passes front the plan asks S4 for per-phase zone sums
//! ([`hyprnux_camera_stack_isp::stream_plan`]); after each frame those sums
//! move the field ([`QuadField`]), and the next frame runs with the field
//! written into S2's gain grid ([`IspPass::write_grid`]). The field starts
//! neutral: the stream's first frame runs with the plain grid. The sense
//! front needs no field: its 4x4 block takes both positions of each colour
//! on each axis once.
//!
//! The tuning is the sensor file's `quad_field`; a sensor file without one
//! runs no correction. `site-pattern = false` ([`QuadPath::set_pattern`])
//! runs the frames with the plain grid and holds the field where it is; set
//! again, the frames get the field back as it was.

use hyprnux_camera_stack_isp::{
    Front, GainGrid, IspPass, Plan, QuadField, QuadTuning, RawLayout, StatsSlot,
};
use hyprnux_camera_stack_sensor::SensorDescription;

/// The field of one stream and the grid its next frame runs with.
pub struct QuadPath {
    field: QuadField,
    grid: GainGrid,
    /// The stream's plain grid, the frames' while the pattern is off.
    base: GainGrid,
    /// `site-pattern`: the field corrects the frames.
    on: bool,
    /// The field's planes on the grid's nodes (kept between frames).
    work: Vec<u16>,
    next_id: u32,
    /// The first refused update: the grid stays as it was, the field stops.
    failed: Option<String>,
}

impl QuadPath {
    /// The field of a stream planned as `plan` on `front`, over `base` (the
    /// stream's grid). `None` when the stream needs or allows no field: the
    /// sense front, no per-phase sums in the plan, no `quad_field` in the
    /// sensor file.
    pub fn new(
        raw: &RawLayout,
        plan: &Plan,
        front: Front,
        sensor: &SensorDescription,
        base: &GainGrid,
    ) -> Result<Option<QuadPath>, String> {
        let Some(q) = sensor.quad_field() else {
            return Ok(None);
        };
        if front != Front::Passes || !plan.window.phase_sums {
            return Ok(None);
        }
        let tuning = QuadTuning::new(q.min_level_dn(), q.warm_up(), q.ema(), q.cap(), q.bound())
            .map_err(|e| format!("the sensor file's quad_field: {e}"))?;
        let field =
            QuadField::of_plan(raw, plan, tuning).map_err(|e| format!("the quad field: {e}"))?;
        Ok(Some(QuadPath {
            field,
            grid: base.clone(),
            base: base.clone(),
            on: true,
            work: Vec::new(),
            next_id: base.id().wrapping_add(1),
            failed: None,
        }))
    }

    /// `site-pattern` of the next frame: off, it runs with the plain grid
    /// and the field holds.
    pub fn set_pattern(&mut self, on: bool) {
        self.on = on;
    }

    /// The grid the next frame runs with.
    pub fn grid(&self) -> &GainGrid {
        if self.on {
            &self.grid
        } else {
            &self.base
        }
    }

    /// Writes the grid into `slot`'s tables before its frame (nothing when
    /// the slot holds it already).
    pub fn write(&self, pass: &mut IspPass<'_, '_>, slot: usize) -> Result<(), String> {
        pass.write_grid(slot, self.grid())
            .map_err(|e| format!("the quad field's grid: {e}"))
    }

    /// After a frame: its statistics move the field, written into the grid
    /// under a new id. A refused update keeps the grid as it was and stops
    /// the field for the stream ([`QuadPath::line`] says why). The pattern
    /// off, the field holds (the frame ran without it).
    pub fn update(&mut self, stats: &StatsSlot) {
        if self.failed.is_some() || !self.on {
            return;
        }
        let moved = match self.field.update_from_slot(stats) {
            Ok(true) => self
                .field
                .apply(&mut self.grid, self.next_id, &mut self.work),
            Ok(false) => return,
            Err(e) => Err(e),
        };
        match moved {
            Ok(()) => self.next_id = self.next_id.wrapping_add(1),
            Err(e) => self.failed = Some(e.to_string()),
        }
    }

    /// One line for the stream's report: the updates, the last gains'
    /// range, a stop.
    pub fn line(&self) -> String {
        let (lo, hi) = self
            .work
            .iter()
            .fold((u16::MAX, 0u16), |(lo, hi), &g| (lo.min(g), hi.max(g)));
        let range = if self.work.is_empty() {
            "no gain yet".to_owned()
        } else {
            let one = f64::from(hyprnux_camera_stack_isp::tables::GAIN_ONE);
            format!(
                "gains {:.4}..{:.4}",
                f64::from(lo) / one,
                f64::from(hi) / one
            )
        };
        let (zx, zy) = self.field.zones().zones();
        match &self.failed {
            None => format!(
                "quad field on {zx}x{zy} zones: {} updates, {range}",
                self.field.updates()
            ),
            Some(why) => format!(
                "quad field on {zx}x{zy} zones stopped after {} updates ({why}), {range}",
                self.field.updates()
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_isp::stats::{SlotHeader, SlotShape};
    use hyprnux_camera_stack_isp::{front_of, ov08x40, stream_plan, Packing, PlanRequest};
    use hyprnux_camera_stack_isp::{SensorConfig, StatsSlot};

    fn sensor() -> SensorDescription {
        let bytes = include_bytes!("../../../../data/sensors/ov08x40.yaml");
        SensorDescription::from_yaml(std::path::Path::new("ov08x40.yaml"), bytes).unwrap()
    }

    /// The field runs on the passes front only; there, one frame whose
    /// position 0 reads 5 % high and position 2 5 % low (both red) moves
    /// the next frame's grid to the inverse gains, under a new id.
    #[test]
    fn the_field_follows_the_front_and_its_first_frame() {
        let raw = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let config = SensorConfig::default();
        let sensor = sensor();
        let mut passes = 0;
        for (w, h) in [(1280, 720), (1920, 1080), (3852, 2176)] {
            let plan = stream_plan(&raw, &PlanRequest::new(w, h), &config, true).unwrap();
            let (front, _) = front_of(&raw, &plan, &config, true);
            let base = GainGrid::identity(1, raw.width(), raw.height()).unwrap();
            let quad = QuadPath::new(&raw, &plan, front, &sensor, &base).unwrap();
            assert_eq!(quad.is_some(), front == Front::Passes, "{w}x{h}");
            let Some(mut quad) = quad else { continue };
            passes += 1;
            assert_eq!(quad.grid().id(), 1);
            let header = SlotHeader {
                frame_index: 0,
                timestamp_ns: 0,
                window: plan.window.rect,
                gain_grid_id: 1,
            };
            let shape = SlotShape::from_window(&plan.window);
            let mut slot = StatsSlot::new(shape, &header);
            let (n, units) = (300u32, 1u32 << raw.sample_shift());
            for z in 0..shape.zones() {
                let words = slot.phase_mut(z);
                for (p, word) in words[..16].iter_mut().enumerate() {
                    let k = match p {
                        0 => 1.05,
                        2 => 0.95,
                        _ => 1.0,
                    };
                    *word = (200.0 * k * f64::from(units * n)).round() as u32;
                }
                words[16..20].fill(n);
            }
            quad.update(&slot);
            assert_eq!(quad.grid().id(), 2, "{w}x{h}");
            assert!(quad.grid().has_field());
            assert_eq!(
                quad.line(),
                format!(
                    "quad field on {}x{} zones: 1 updates, gains 0.9524..1.0527",
                    plan.window.zones_x, plan.window.zones_y
                )
            );
            // `site-pattern = false`: the next frames run with the plain
            // grid and their statistics move nothing; set again, the
            // field is back as it was.
            quad.set_pattern(false);
            assert_eq!(quad.grid().id(), 1);
            assert!(!quad.grid().has_field());
            quad.update(&slot);
            assert_eq!(quad.field.updates(), 1);
            quad.set_pattern(true);
            assert_eq!(quad.grid().id(), 2);
            assert!(quad.grid().has_field());
        }
        assert!(passes > 0, "no size runs the passes front");
    }

    /// No `quad_field` in the sensor file: no correction.
    #[test]
    fn a_sensor_file_without_the_field_runs_none() {
        let text =
            String::from_utf8(include_bytes!("../../../../data/sensors/ov08x40.yaml").to_vec())
                .unwrap();
        let cut = text.find("quad_field:").unwrap();
        let end = text[cut..].find("\n\n").map_or(text.len(), |e| cut + e + 1);
        let without = format!("{}{}", &text[..cut], &text[end..]);
        let sensor =
            SensorDescription::from_yaml(std::path::Path::new("ov08x40.yaml"), without.as_bytes())
                .unwrap();
        assert!(sensor.quad_field().is_none());
        let raw = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let config = SensorConfig::default();
        let plan = stream_plan(&raw, &PlanRequest::new(3852, 2176), &config, true).unwrap();
        let base = GainGrid::identity(1, raw.width(), raw.height()).unwrap();
        let quad = QuadPath::new(&raw, &plan, Front::Passes, &sensor, &base).unwrap();
        assert!(quad.is_none());
    }
}
