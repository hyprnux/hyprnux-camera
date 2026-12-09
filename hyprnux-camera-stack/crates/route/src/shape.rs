//! The full pipeline's shape for a stream (its plan, its tables and its
//! front) and the reduction `reduction` asks for: the CPU's part of the
//! full pipeline, with no GPU work.

use hyprnux_camera_stack_isp::{
    front_of, prefer, stream_plan, OutputFormat, PlanRequest, Preference, RawLayout, ReductionMode,
    SensorConfig, StreamTables,
};
use hyprnux_camera_stack_proto::{Layout, PixelFormat};
use hyprnux_camera_stack_sensor::settings::Reduction;

/// The ISP side of a stream: the plan, the tables and the front.
pub struct IspShape {
    /// The planner's plan: the step, the mode, the read window.
    pub plan: hyprnux_camera_stack_isp::Plan,
    /// The stream's tables, with the output layout.
    pub tables: StreamTables,
    /// The stream's configuration (format, period, temporal).
    pub config: hyprnux_camera_stack_isp::StreamConfig,
    front: hyprnux_camera_stack_isp::Front,
    why: Option<String>,
}

impl IspShape {
    /// The plan and tables for `layout` (the relay's) on `raw`, the
    /// planner's mode or `reduction`'s where it runs at the size (with its
    /// note: [`prefer`]), S6 on with `temporal` (today's) or off (its
    /// state still recording each frame); refused unless the ISP's output
    /// planes are exactly the layout's. On the passes front the plan takes
    /// the per-phase sums the quad field needs.
    pub fn new(
        raw: &RawLayout,
        layout: Layout,
        period_ns: u64,
        (reduction, temporal): (Reduction, bool),
    ) -> Result<(Self, Option<String>), String> {
        let size = layout.size();
        let (w, h) = (u32::from(size.width()), u32::from(size.height()));
        let request = PlanRequest::new(w, h);
        let shape =
            |request: &PlanRequest| Self::of_request(raw, layout, (period_ns, temporal), request);
        let Some(mode) = reduction_mode(reduction) else {
            return Ok((shape(&request)?, None));
        };
        let asked = reduction.word();
        let preference = prefer(raw, &request, mode).map_err(|e| format!("no plan: {e}"))?;
        let rule = |why: String| -> Result<(Self, Option<String>), String> {
            Ok((shape(&request)?, Some(why)))
        };
        match preference {
            Preference::Rule => rule(format!(
                "reduction {asked} at {w}x{h}: the planner's own mode"
            )),
            Preference::OutOfRange { rule: own } => rule(format!(
                "reduction {asked} does not run at {w}x{h}; the planner's {} runs",
                mode_word(own)
            )),
            Preference::Forced(forced) => {
                let own = mode_word(
                    hyprnux_camera_stack_isp::plan(raw, &request)
                        .map_err(|e| format!("no plan: {e}"))?
                        .mode,
                );
                match shape(&forced) {
                    Ok(shape) if shape.plan.mode == mode => Ok((
                        shape,
                        Some(format!(
                            "reduction {asked} at {w}x{h} in place of the planner's {own}"
                        )),
                    )),
                    Ok(_) => rule(format!(
                        "reduction {asked} at {w}x{h}: the stream's plan does not take it; the \
                         planner's {own} runs"
                    )),
                    Err(why) => rule(format!(
                        "reduction {asked} at {w}x{h}: {why}; the planner's {own} runs"
                    )),
                }
            }
        }
    }

    /// The plan and tables of `request`, S6 on with `temporal`.
    fn of_request(
        raw: &RawLayout,
        layout: Layout,
        (period_ns, temporal): (u64, bool),
        request: &PlanRequest,
    ) -> Result<Self, String> {
        let plan = stream_plan(raw, request, &SensorConfig::default(), true)
            .map_err(|e| format!("no plan: {e}"))?;
        let config = hyprnux_camera_stack_isp::StreamConfig {
            format: output_format(layout.format()),
            period_ns,
            temporal,
            ..hyprnux_camera_stack_isp::StreamConfig::default()
        };
        let tables =
            StreamTables::new(raw, &plan, config.clone()).map_err(|e| format!("no tables: {e}"))?;
        let isp = tables.output.planes();
        let wire = layout.planes();
        let same = isp.len() == wire.len()
            && isp
                .iter()
                .zip(wire)
                .all(|(a, b)| a.offset == u64::from(b.offset) && a.stride == b.stride)
            && tables.output.size() <= u64::from(layout.buffer_size());
        if !same {
            return Err(format!(
                "the ISP's output planes {:?} are not the layout's {:?}",
                isp.iter().map(|p| (p.offset, p.stride)).collect::<Vec<_>>(),
                wire
            ));
        }
        let (front, why) = front_of(raw, &plan, &SensorConfig::default(), true);
        Ok(Self {
            plan,
            tables,
            config,
            front,
            why,
        })
    }

    /// The front the stream runs: the sense front when it admits the
    /// stream, else the passes.
    pub fn front(&self) -> hyprnux_camera_stack_isp::Front {
        self.front
    }

    /// The front's name in the journal's words (`Sense`, `Passes`).
    pub fn front_name(&self) -> String {
        format!("{:?}", self.front)
    }

    /// The journal's words for why the sense front refuses the stream
    /// (empty when it does not).
    pub fn front_why(&self) -> String {
        match &self.why {
            Some(why) => format!(" (the sense front refuses it: {why})"),
            None => String::new(),
        }
    }
}

/// The planner's mode `reduction` asks for (`None`: `auto`, the planner's
/// own choice).
pub fn reduction_mode(reduction: Reduction) -> Option<ReductionMode> {
    match reduction {
        Reduction::Auto => None,
        Reduction::Block4 => Some(ReductionMode::Block4),
        Reduction::Footprint => Some(ReductionMode::Footprint),
        Reduction::DemosaicArea => Some(ReductionMode::DemosaicArea),
        Reduction::DemosaicCubic => Some(ReductionMode::DemosaicCubic),
    }
}

/// A planner's mode in the key's words (`demosaic`: the full size's, no
/// key word).
pub fn mode_word(mode: ReductionMode) -> &'static str {
    match mode {
        ReductionMode::Block4 => "block4",
        ReductionMode::Footprint => "footprint",
        ReductionMode::DemosaicArea => "demosaic-area",
        ReductionMode::DemosaicCubic => "demosaic-cubic",
        ReductionMode::Demosaic => "demosaic",
    }
}

/// The ISP's output format of a relay pixel format.
fn output_format(format: PixelFormat) -> OutputFormat {
    match format {
        PixelFormat::Nv12 => OutputFormat::Nv12,
        PixelFormat::I420 => OutputFormat::I420,
        PixelFormat::Yuy2 => OutputFormat::Yuy2,
        PixelFormat::Bgra => OutputFormat::Bgra,
        PixelFormat::P010 => OutputFormat::P010,
    }
}
