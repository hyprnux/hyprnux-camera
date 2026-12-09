//! The light path's plan (TREATMENT.md 1.2 to 1.5, 3 and step 7): with
//! `treatment = "light"`, the floor's one pass from the packed RAW10 frame
//! straight into the relay's NV12 buffer, in place of the full pipeline,
//! for the streams it can serve: 1280x720 (each colour the mean of its
//! sites in a 3x3 block) and 1920x1080 (on a sensor with a site pattern,
//! the 4x4 block round the 2x2 cell, each colour's sites at equal weights,
//! which cancels a pattern of period 4 by construction; else the 2x2 cell
//! with R and B centred), NV12, from packed lines of 4820 bytes on the
//! capture's line pitch
//! (bytesperline: 4864 on the IPU6, the padding never read), any pitch of
//! at least the line on a 4-byte step. Any other stream runs the full
//! pipeline, with one note ([`LightPlan::new`]); never a failure. Under
//! `treatment = "light"` an NV12 stream that pipeline runs as the economy
//! profile ([`crate::economy_controls`]): the light path's stages (the
//! temporal blend, one detail, no vibrance, the automatic reduction) by the
//! full pipeline's kernels, up to 1080p. A stream that is not NV12 (the
//! light path and its economy profile are NV12's: a BGRA stream, say) and
//! one above 1080p (the sensor's full image, 3852x2176, and its reduction
//! to 3840x2160) run the full treatment with all the settings
//! ([`above_ceiling`]).
//!
//! This module decides and renders nothing: [`LightPlan`] is the plan
//! (which kernels, on which pitch), the daemon's `LightPass` runs it on the
//! GPU.
//!
//! Its stages per frame (TREATMENT.md 3.1, the economy level): the static
//! defect correction (D) on every frame, the 3A statistics (S) on every
//! second frame, and with `temporal = true` (T) the motion-adaptive blend
//! with the previous output, from the stream's second frame on (the first
//! one seeds the history). `detail` picks the one spatial stage: `natural`
//! none, `smooth` the full pipeline's S7 spatial denoise at the frame's
//! noise (N), `sharp` the 3x3 luma unsharp mask (H); `auto` is natural. The
//! plan is made for the detail in force: the person's, raised by the gain
//! ([`crate::Floor`]: natural from a gain of 4, smooth from 8), so a rise of
//! the gain is a live change of `detail` and builds the pass again.
//!
//! Each frame's variant is picked here ([`LightPlan::index`]), counted from
//! the pass's own first frame: a pass built while the stream runs
//! (TREATMENT.md step 12) starts as a stream's, its first frame seeding its
//! history and gathering the statistics.
//!
//! What acts on the light path, as on the full pipeline: the exposure loop
//! and `brightness` (the 3A's lift in the tone table and the digital gain),
//! with `highlights`, `even-light`'s guard, `digital-gain` and `flicker`;
//! `contrast`, `gamma` and the tone table (the look's curve, the full
//! pipeline's `ToneCurve`), `saturation`, the colour matrices, `matrix`
//! and `hue` (the frame's CCM), the white balance with `temperature`,
//! `tint` and `awb-clip`, and the frame's digital gain (the colour words of
//! each frame), the noise fit at the frame's gain (for N), and `temporal`
//! (T here, S6 on the full pipeline). What does not: `denoise`,
//! `sharpness`, `reduction`, `vibrance`, `temporal-strength` (the blend's
//! weights are constants: no strength parameter), `site-pattern` (the quad
//! field: at 1920x1080 the reduction cancels the pattern, with no field
//! and no state, whatever the setting says), and the defect learning
//! (paused: the static map is corrected, no new pixel is learnt). The N14 check runs on the
//! full pipeline only. The kernels take black at 64 DN: a sensor file's
//! other black level leaves the stream to the full pipeline, with its note.

use hyprnux_camera_stack_floor::abi::{ladder_shape, stage, BLACK, TILE_SHAPE};
use hyprnux_camera_stack_floor::setup::{RAW_HEIGHT, RAW_STRIDE, RAW_WIDTH};
use hyprnux_camera_stack_floor::{Geometry, Reduce, Variant};
use hyprnux_camera_stack_isp::{Packing, RawLayout};
use hyprnux_camera_stack_proto::{Layout, PixelFormat};
use hyprnux_camera_stack_sensor::settings::{Detail, Processing, Treatment};

/// Whether a stream of `w` x `h` is above 1080p (the sensor's full image,
/// 3852x2176, and its reduction to 3840x2160): the full treatment runs it
/// whatever the setting says, and the Camera page
/// says so under the choice. Neither the light path nor the economy
/// profile serves it.
pub fn above_ceiling(w: u16, h: u16) -> bool {
    w > 1920 || h > 1080
}

/// What the light path runs for one stream.
#[derive(Debug, Clone)]
pub struct LightPlan {
    /// The processing the plan was made for.
    pub processing: Processing,
    /// The floor's reduction at the stream's size: `Mean3` at 1280x720; at
    /// 1920x1080 `Block4` on a sensor with a site pattern, `Bin2Centred`
    /// else.
    pub reduce: Reduce,
    /// With the statistics, without; then, with the temporal blend, the
    /// same two with T ([`LightPlan::index`]).
    variants: Vec<Variant>,
    /// The capture's line pitch (bytesperline), the packed line's 4820
    /// bytes or more.
    raw_stride: u32,
}

impl LightPlan {
    /// The light path for `processing` on `raw` into `layout` (the
    /// relay's), or why the full pipeline runs the stream. `patterned`:
    /// the sensor file declares a site pattern (a quad field); the
    /// 1920x1080 reduction is then the 4x4 block, which gives every output
    /// pixel the same mix of the pattern's phases.
    pub fn new(
        processing: Processing,
        raw: &RawLayout,
        layout: Layout,
        patterned: bool,
    ) -> Result<Self, String> {
        let size = layout.size();
        let (w, h) = (size.width(), size.height());
        // Above 1080p the full treatment runs whatever the setting says
        // ([`above_ceiling`]).
        if above_ceiling(w, h) {
            return Err(format!("above 1080p the full treatment runs ({w}x{h})"));
        }
        if layout.format() != PixelFormat::Nv12 {
            return Err(format!(
                "the light path writes NV12 only, not {:?}",
                layout.format()
            ));
        }
        let reduce = match (w, h) {
            (1280, 720) => Reduce::Mean3,
            (1920, 1080) if patterned => Reduce::Block4,
            (1920, 1080) => Reduce::Bin2Centred,
            _ => {
                return Err(format!(
                    "the light path serves 1280x720 and 1920x1080 only, not {w}x{h}"
                ))
            }
        };
        let packed = raw.packing() == Packing::Csi2Raw10
            && (raw.width(), raw.height()) == (RAW_WIDTH, RAW_HEIGHT);
        if !packed {
            return Err(format!(
                "the light path reads packed lines of {RAW_STRIDE} bytes only, not {} lines \
                 of {} bytes",
                if raw.packing() == Packing::Csi2Raw10 {
                    "packed"
                } else {
                    "16-bit"
                },
                raw.stride()
            ));
        }
        let black = raw.black();
        if black.iter().any(|&level| u32::from(level) != BLACK) {
            return Err(format!(
                "the light path reads black {BLACK} DN only, not the sensor file's {black:?}"
            ));
        }
        // The capture's pitch: the packed line, or more with its padding
        // (never read); one the kernels cannot address stays refused.
        let geometry = Geometry::new(reduce)
            .and_then(|g| g.with_raw_stride(raw.stride()))
            .map_err(|e| format!("the light path's raw lines: {e}"))?;
        let ours = geometry.output.planes();
        let wire = layout.planes();
        let same = ours.len() == wire.len()
            && ours
                .iter()
                .zip(wire)
                .all(|(a, b)| a.offset == u64::from(b.offset) && a.stride == b.stride)
            && geometry.output_bytes() as u64 <= u64::from(layout.buffer_size());
        if !same {
            return Err(format!(
                "the light path's planes {:?} are not the layout's {wire:?}",
                ours.iter()
                    .map(|p| (p.offset, p.stride))
                    .collect::<Vec<_>>()
            ));
        }
        let detail = match processing.detail {
            Detail::Smooth => stage::DENOISE,
            Detail::Sharp => stage::SHARPEN,
            Detail::Natural | Detail::Auto => stage::NONE,
        };
        let wg = if detail & stage::TILED != 0 {
            TILE_SHAPE
        } else {
            ladder_shape(reduce)
        };
        let base = stage::DPC | detail;
        let mut sets = vec![stage::STATS | base, base];
        if processing.temporal {
            sets.extend([
                stage::STATS | base | stage::TEMPORAL,
                base | stage::TEMPORAL,
            ]);
        }
        let variants = sets
            .into_iter()
            .map(|stages| Variant::floor(reduce, wg).with(stages))
            .collect();
        Ok(Self {
            processing,
            reduce,
            variants,
            raw_stride: raw.stride(),
        })
    }

    /// The variant of the pass's frame `frame` (0: its first): the
    /// statistics on even frames, the temporal blend from the second frame
    /// on.
    pub fn index(&self, frame: u32) -> usize {
        let temporal = self.processing.temporal && frame > 0;
        usize::from(frame % 2 == 1) + if temporal { 2 } else { 0 }
    }

    /// The kernels the pass runs, by name: two plans with the same run the
    /// same (`detail = "auto"` is `natural`'s).
    pub fn kernels(&self) -> Vec<String> {
        self.variants.iter().map(Variant::name).collect()
    }

    /// The floor's variants the pass runs, in the order of
    /// [`LightPlan::index`]: what the GPU pass is built from.
    pub fn variants(&self) -> &[Variant] {
        &self.variants
    }

    /// The capture's line pitch (bytesperline) the kernels read the raw
    /// lines at.
    pub fn raw_stride(&self) -> u32 {
        self.raw_stride
    }

    /// The plan in the journal's words.
    pub fn line(&self) -> String {
        format!(
            "{} reduction, kernels {}",
            self.reduce.label(),
            self.kernels().join(", ")
        )
    }
}

/// The journal line of a stream's processing: what runs it and why.
/// `economy`: the full pipeline runs it as the economy profile (the light
/// path refused an NV12 stream, `why` says why; [`crate::route`]). Any
/// other stream the light path refuses runs the full pipeline with all the
/// settings. `processing` carries the detail in force; `imposed` is the
/// detail the person asked for when the gain raised it
/// ([`crate::effective_detail`]), which the line says.
pub fn processing_line(
    processing: Processing,
    light: Option<&LightPlan>,
    why: Option<&str>,
    economy: bool,
    imposed: Option<Detail>,
) -> String {
    let path = match (processing.treatment, light, why) {
        (Treatment::Light, Some(plan), _) => format!("the light path ({})", plan.line()),
        (Treatment::Light, None, Some(why)) if economy => {
            format!("the full pipeline as the economy profile: {why}")
        }
        (Treatment::Light, None, Some(why)) => {
            format!("the full pipeline with all the settings (detail is the light path's): {why}")
        }
        (Treatment::Light, None, None) => "the full pipeline".to_owned(),
        (Treatment::Balanced, _, _) => "the full pipeline (detail is the light path's)".to_owned(),
    };
    let gain = imposed.map_or_else(String::new, |asked| {
        format!(
            "; detail {} because of the gain (asked: {})",
            processing.detail.word(),
            asked.word()
        )
    });
    format!(
        "processing: {processing}: {path}{gain}; a change of the structure rebuilds the pass \
         while the stream runs"
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    //! The plan's values, on the CPU alone.

    use hyprnux_camera_stack_isp::ov08x40;
    use hyprnux_camera_stack_proto::{Size, StrideAlign};

    use super::*;

    fn layout(size: (u16, u16)) -> Layout {
        let size = Size::new(size.0, size.1).unwrap();
        Layout::linear(PixelFormat::Nv12, size, StrideAlign::DEFAULT).unwrap()
    }

    #[test]
    fn the_plan_serves_two_sizes_from_packed_lines() {
        let processing = Processing {
            treatment: Treatment::Light,
            detail: Detail::Natural,
            temporal: true,
        };
        let packed = ov08x40(Packing::Csi2Raw10, RAW_STRIDE).unwrap();
        let mean3 = LightPlan::new(processing, &packed, layout((1280, 720)), true).unwrap();
        assert_eq!(mean3.reduce, Reduce::Mean3);
        // 1920x1080: the 4x4 block on a sensor with a site pattern (the
        // OV08X40's), the centred cell on one without.
        let block = LightPlan::new(processing, &packed, layout((1920, 1080)), true).unwrap();
        assert_eq!(block.reduce, Reduce::Block4);
        assert_eq!(block.kernels()[0], "floor_block4_w8x8_sd");
        let bin2 = LightPlan::new(processing, &packed, layout((1920, 1080)), false).unwrap();
        assert_eq!(bin2.reduce, Reduce::Bin2Centred);
        assert_eq!(bin2.kernels()[0], "floor_bin2c_w8x8_sd");
        // 1280x720 is the same either way.
        let plain = LightPlan::new(processing, &packed, layout((1280, 720)), false).unwrap();
        assert_eq!(plain.reduce, Reduce::Mean3);
        assert_eq!(plain.kernels(), mean3.kernels());
        // The capture's padded pitch (the IPU6's 4864) and another: the
        // light path all the same, its kernels the unpadded lines'.
        for stride in [4864, 4832] {
            let wide = ov08x40(Packing::Csi2Raw10, stride).unwrap();
            for size in [(1280, 720), (1920, 1080)] {
                let plan = LightPlan::new(processing, &wide, layout(size), true).unwrap();
                let base = LightPlan::new(processing, &packed, layout(size), true).unwrap();
                assert_eq!((plan.raw_stride, plan.reduce), (stride, base.reduce));
                assert_eq!(plan.kernels(), base.kernels());
            }
        }
        // A pitch under the packed line or off a word never reaches the
        // plan: the raw layout (the full pipeline's) refuses it first, and
        // the plan's own check (`Geometry::with_raw_stride`, the floor's
        // test) would leave it to the full pipeline with its note.
        for stride in [4822, 4818, 4816] {
            assert!(ov08x40(Packing::Csi2Raw10, stride).is_err(), "{stride}");
        }
        // The statistics every second frame, the blend from the second.
        let indices: Vec<usize> = (0..5).map(|frame| mean3.index(frame)).collect();
        assert_eq!(indices, [0, 3, 2, 3, 2]);
        let still = LightPlan {
            processing: Processing {
                temporal: false,
                ..processing
            },
            ..mean3.clone()
        };
        assert_eq!(
            (0..4).map(|f| still.index(f)).collect::<Vec<_>>(),
            [0, 1, 0, 1]
        );
        for variant in &mean3.variants {
            assert!(variant.has(stage::DPC), "{}", variant.name());
        }
        assert!(LightPlan::new(processing, &packed, layout((640, 480)), true).is_err());
        // Above 1080p: the full treatment, whatever the format.
        for size in [(3852, 2176), (3840, 2160), (1928, 1088)] {
            let why = LightPlan::new(processing, &packed, layout(size), true).unwrap_err();
            assert_eq!(
                why,
                format!(
                    "above 1080p the full treatment runs ({}x{})",
                    size.0, size.1
                )
            );
            assert_eq!(
                processing_line(processing, None, Some(&why), false, None),
                format!(
                    "processing: {processing}: the full pipeline with all the settings (detail \
                     is the light path's): {why}; a change of the structure rebuilds the pass \
                     while the stream runs"
                )
            );
        }
        let unpacked = ov08x40(Packing::Unpacked16, 3856 * 2).unwrap();
        assert!(LightPlan::new(processing, &unpacked, layout((1280, 720)), true).is_err());
    }

    #[test]
    fn processing_line_names_the_economy() {
        let processing = Processing {
            treatment: Treatment::Light,
            detail: Detail::Natural,
            temporal: true,
        };
        let packed = ov08x40(Packing::Csi2Raw10, RAW_STRIDE).unwrap();
        // A stream the light path refuses, under the ceiling: the economy
        // profile, with the plan's own reason.
        let why = LightPlan::new(processing, &packed, layout((640, 480)), true).unwrap_err();
        assert_eq!(
            processing_line(processing, None, Some(&why), true, None),
            format!(
                "processing: {processing}: the full pipeline as the economy profile: {why}; a \
                 change of the structure rebuilds the pass while the stream runs"
            )
        );
        assert!(why.contains("640x480"), "{why}");
        // The light path serves the stream: it is named, not the economy.
        let plan = LightPlan::new(processing, &packed, layout((1280, 720)), true).unwrap();
        let served = processing_line(processing, Some(&plan), None, false, None);
        assert!(served.contains("the light path"), "{served}");
        assert!(!served.contains("economy"), "{served}");
        assert!(!served.contains("the gain"), "{served}");
        // Balanced is the full pipeline with every setting.
        let balanced = Processing {
            treatment: Treatment::Balanced,
            ..processing
        };
        assert!(!processing_line(balanced, None, None, false, None).contains("economy"));
        // A detail the gain raised is said, with the one asked, on the light
        // path and on the economy profile.
        let smooth = Processing {
            detail: Detail::Smooth,
            ..processing
        };
        let plan = LightPlan::new(smooth, &packed, layout((1280, 720)), true).unwrap();
        for line in [
            processing_line(smooth, Some(&plan), None, false, Some(Detail::Natural)),
            processing_line(smooth, None, Some(&why), true, Some(Detail::Natural)),
        ] {
            assert!(
                line.starts_with("processing: treatment light, detail smooth"),
                "{line}"
            );
            assert!(
                line.contains("detail smooth because of the gain (asked: natural)"),
                "{line}"
            );
        }
        // The ceiling's rule: above 1080p in either direction.
        assert!(!above_ceiling(1920, 1080));
        assert!(!above_ceiling(640, 480));
        assert!(above_ceiling(1928, 1088));
        assert!(above_ceiling(3840, 2160));
        assert!(above_ceiling(3852, 2176));
    }
}
