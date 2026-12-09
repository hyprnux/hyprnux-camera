//! Reduce at load's CPU reference (`cpu::fold`) end to end, from a packed
//! raw frame through the CPU sensor domain: with the identity grid and no
//! defect it equals today's S5 (`run_s5` on the plane) bit for bit at Block4
//! (1080p and 720p steps); at 640x480 its border outputs (trimmed
//! footprints, rows 0-2 and the last rows replaced from reflected
//! neighbours) and a static defect inside a Block4 block stay within the
//! arithmetic of the plane path, through `p_sub`.

// The helpers sit in a test module so that the workspace rule "a test
// unwraps freely" (clippy.toml) covers them as it covers the tests.
#[cfg(test)]
mod reduce_at_load {
    use std::num::NonZeroUsize;

    use hyprnux_camera_stack_isp::cpu::{
        flag, pack_line, pre_of_replacement, run_fold, run_s5, run_sensor_domain, FoldInput,
        OpponentPlanes, S5Input, SensorFrame, SensorInput,
    };
    use hyprnux_camera_stack_isp::layout::cfa_position;
    use hyprnux_camera_stack_isp::{
        ov08x40, plan, DefectMap, DefectThresholds, FoldTables, FrameParams, GainGrid,
        HistogramBins, NoiseModel, OutputNoise, Packing, Plan, PlanRequest, RawLayout, Rect,
        ReductionMode, SensorConfig, StageParams, StreamConfig, StreamTables, TemporalFrame,
        TemporalVariant,
    };

    const MODE: (u32, u32) = (3856, 2176);

    fn layout() -> RawLayout {
        ov08x40(Packing::Csi2Raw10, 4864).unwrap()
    }

    /// A smooth scene the defect test leaves alone, with a saturated patch.
    fn frame(layout: &RawLayout, patch: Rect) -> Vec<u8> {
        let (w, h) = (layout.width(), layout.height());
        let stride = layout.stride() as usize;
        let mut bytes = vec![0u8; layout.frame_bytes() as usize];
        let mut row = vec![0u16; w as usize];
        for (y, line) in (0..h).zip(bytes.chunks_exact_mut(stride)) {
            for (x, v) in (0..w).zip(row.iter_mut()) {
                let inside =
                    x >= patch.x && x < patch.right() && y >= patch.y && y < patch.bottom();
                let level = 300.0
                    + 180.0 * (f64::from(x) / 37.0).sin()
                    + 120.0 * (f64::from(y) / 53.0).cos();
                *v = if inside { 1023 } else { level.round() as u16 };
            }
            pack_line(layout.packing(), &row, line).unwrap();
        }
        bytes
    }

    /// A grid whose shading is uniform (gain 3) and whose motif varies by
    /// ±3 % per phase: the fold's gain and the plane's are then the same
    /// integer at every tap, and only the roundings and `p_sub` separate
    /// the two paths.
    fn motif_grid() -> GainGrid {
        let plane = vec![12_288u16; 33 * 19];
        let motif: [u16; 16] = std::array::from_fn(|p| 3973 + ((p as u16 * 89) % 247));
        GainGrid::combine(9, MODE, &motif, (0, 0), [&plane; 4], (33, 19)).unwrap()
    }

    struct Run {
        layout: RawLayout,
        plan: Plan,
        grid: GainGrid,
        bytes: Vec<u8>,
        sensor: SensorFrame,
        fold: FoldTables,
    }

    impl Run {
        fn new(request: PlanRequest, grid: GainGrid, map: Option<DefectMap>, patch: Rect) -> Run {
            let layout = layout();
            let plan = plan(&layout, &request).unwrap();
            let bytes = frame(&layout, patch);
            let noise = NoiseModel::ov08x40();
            let thresholds = DefectThresholds::new(noise.at(38.75), 4.0, 2.0).unwrap();
            let frame_params = FrameParams {
                frame_index: 3,
                ..FrameParams::default()
            };
            let input = SensorInput {
                layout: &layout,
                frame: &bytes,
                plan: &plan,
                grid: &grid,
                thresholds: &thresholds,
                bins: &HistogramBins::default(),
                static_map: map.as_ref(),
                config: &SensorConfig::default(),
                frame_params: &frame_params,
                slot_bands: 1,
            };
            let sensor = run_sensor_domain(&input, NonZeroUsize::new(4).unwrap()).unwrap();
            let fold = FoldTables::new(plan.tables.as_ref().unwrap(), &grid).unwrap();
            Run {
                layout,
                plan,
                grid,
                bytes,
                sensor,
                fold,
            }
        }

        fn fold(&self) -> (OpponentPlanes, Vec<f32>) {
            let (w, h) = self.plan.output;
            let mut out = OpponentPlanes::new(w, h);
            let mut clip = vec![0.0f32; (w * h) as usize];
            let input = FoldInput {
                layout: &self.layout,
                frame: &self.bytes,
                plane: &self.sensor.plane,
                grid: &self.grid,
                tables: &self.fold,
            };
            run_fold(&input, &mut out, &mut clip).unwrap();
            (out, clip)
        }

        fn s5(&self) -> (OpponentPlanes, Vec<f32>) {
            let tables =
                StreamTables::new(&self.layout, &self.plan, StreamConfig::default()).unwrap();
            let noise = OutputNoise::new(NoiseModel::ov08x40().at(38.75), 1.0, &tables.factors);
            let tf = TemporalFrame {
                on: true,
                state_valid: false,
                halve_age: false,
                update: true,
                exposure_ratio: 1.0,
                period_ns: 35_000_000,
                variant: TemporalVariant::Doc,
                age_cap: hyprnux_camera_stack_isp::abi::age::AGE_CAP,
                age_stretch: 0,
            };
            let stage = StageParams::new(&tables, &FrameParams::default(), noise, tf).unwrap();
            let (w, h) = self.plan.output;
            let mut out = OpponentPlanes::new(w, h);
            let mut clip = vec![0.0f32; (w * h) as usize];
            let input = S5Input {
                plane: &self.sensor.plane,
                layout: &self.layout,
                tables: &tables,
                stage: &stage,
            };
            run_s5(&input, NonZeroUsize::new(2).unwrap(), &mut out, &mut clip).unwrap();
            (out, clip)
        }

        /// One parity through the plane path (the plane's 12.4 values, the
        /// raw weights' exact mean), DN; and the fold's, DN.
        fn parity(&self, (ox, oy): (u32, u32), (px, py): (u32, u32)) -> (f64, f64) {
            let (tx, ty) = self.plan.tables.as_ref().unwrap();
            let (ex, ey) = (tx.entry(ox, px).unwrap(), ty.entry(oy, py).unwrap());
            let mut acc = 0.0;
            for (j, &wy) in ey.weights.iter().enumerate() {
                for (i, &wx) in ex.weights.iter().enumerate() {
                    let (x, y) = (ex.first + 2 * i as u32, ey.first + 2 * j as u32);
                    let v = self.sensor.plane.at(x, y).unwrap().0;
                    acc += f64::from(wx * wy) * (f64::from(v) - 1024.0) / 16.0;
                }
            }
            let plane = acc / f64::from(ex.total * ey.total);
            let f = hyprnux_camera_stack_isp::cpu::fold_output(
                &self.fold,
                &self.grid,
                (ox, oy),
                |x, y| self.pre(x, y),
            )
            .unwrap();
            (plane, f64::from(f.vq[(px + 2 * py) as usize]) / 64.0)
        }

        /// The sample before the gain the fold reads: from the raw frame, or
        /// `p_sub` where S3 replaced it.
        fn pre(&self, x: u32, y: u32) -> (i32, bool) {
            let l = &self.layout;
            let (v, f) = self.sensor.plane.at(x, y).unwrap();
            let black = i32::from(l.black()[cfa_position(x, y)]);
            let p = if f & (flag::FORCED | flag::HOT | flag::COLD) == 0 {
                let line = &self.bytes[(y * l.stride()) as usize..];
                let mut m = [0u16; 1];
                hyprnux_camera_stack_isp::cpu::unpack_range(l.packing(), line, x, &mut m).unwrap();
                (i32::from(m[0] & l.valid_mask()) - black) << l.sample_shift()
            } else {
                let g = self.grid.gain(x, y);
                pre_of_replacement(u32::from(v), g, black, l.sample_shift(), l.valid_mask())
            };
            (p, f & flag::CLIPPED != 0)
        }

        fn replaced(&self) -> usize {
            let f = self.sensor.plane.flags();
            f.iter()
                .filter(|&&f| f & (flag::FORCED | flag::HOT | flag::COLD) != 0)
                .count()
        }
    }

    const CROP: Rect = Rect {
        x: 1200,
        y: 800,
        width: 480,
        height: 480,
    };

    const PATCH: Rect = Rect {
        x: 1400,
        y: 1000,
        width: 9,
        height: 7,
    };

    fn crop(out: u32) -> PlanRequest {
        PlanRequest {
            crop: Some(CROP),
            mode_override: Some(ReductionMode::Block4),
            ..PlanRequest::new(out, out)
        }
    }

    /// D1: identity grid, no defect: the fold equals `run_s5` on the plane
    /// bit for bit, Y, C1, C2 and the clipped fraction, at steps 2 and 3.
    #[test]
    fn identity_block4_equals_the_plane_path() {
        for out in [240, 160] {
            let grid = GainGrid::identity(1, MODE.0, MODE.1).unwrap();
            let run = Run::new(crop(out), grid, None, PATCH);
            assert_eq!(run.plan.mode, ReductionMode::Block4);
            assert_eq!(run.replaced(), 0, "the scene has no defect");
            let (fold, fold_clip) = run.fold();
            let (s5, s5_clip) = run.s5();
            assert!(fold_clip.iter().any(|&k| k > 0.0), "the patch is clipped");
            assert_eq!(fold.y(), s5.y(), "{out}: Y");
            assert_eq!(fold.c1(), s5.c1(), "{out}: C1");
            assert_eq!(fold.c2(), s5.c2(), "{out}: C2");
            assert_eq!(fold_clip, s5_clip, "{out}: clipped fraction");
        }
    }

    /// D5: 640x480 reads the full height: the first and last 6 outputs of
    /// each axis (trimmed footprints, static defects on rows 0-2 and the
    /// last two rows replaced from reflected neighbours) fold within the
    /// plane path's arithmetic. D6: a static defect inside a Block4 block:
    /// `|S2(p_sub) − v_sub| ≤ ⌈g/8192⌉` and its output within the same
    /// arithmetic plus that error.
    #[test]
    fn borders_and_defects_fold_through_p_sub() {
        let grid = motif_grid();
        // 3 / 64 DN of the fold's roundings and 2 / 64 of S2's, plus the
        // replacement's round trip: ⌈g/8192⌉ plane LSB (1/16 DN).
        let bound = |g: u32| 3.5 / 64.0 + f64::from(g.div_ceil(8192)) / 16.0;
        let points = [
            (480, 0),
            (483, 1),
            (3370, 2),
            (478, 2174),
            (3373, 2175),
            (1700, 1),
        ];
        let map = DefectMap::from_points(MODE.0, MODE.1, &points).unwrap();
        let run = Run::new(PlanRequest::new(640, 480), grid.clone(), Some(map), PATCH);
        assert!(run.replaced() >= points.len());
        let (tx, ty) = run.plan.tables.as_ref().unwrap();
        let border = |n: u32| (0..6).chain(n - 6..n);
        let mut trimmed = 0;
        let mut worst: f64 = 0.0;
        for ox in border(640) {
            for oy in border(480).chain((0..480).step_by(53)) {
                for o in [(ox, oy), (oy.min(639), ox.min(479))] {
                    for (px, py) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (plane, fold) = run.parity(o, (px, py));
                        let g = grid.gain(
                            tx.entry(o.0, px).unwrap().first,
                            ty.entry(o.1, py).unwrap().first,
                        );
                        let d = (plane - fold).abs();
                        worst = worst.max(d);
                        assert!(d <= bound(g), "{o:?} ({px}, {py}): {plane} vs {fold}");
                    }
                    let e = ty.entry(o.1, 0).unwrap();
                    trimmed += usize::from(e.total < ty.entry(240, 0).unwrap().total);
                }
            }
        }
        assert!(trimmed > 0, "the border footprints are trimmed");
        for &(x, y) in &points[..3] {
            let (v, f) = run.sensor.plane.at(x, y).unwrap();
            assert!(f & flag::STATIC != 0, "({x}, {y}) is replaced");
            let (p, _) = run.pre(x, y);
            let g = grid.gain(x, y);
            let s2 = ((i64::from(p) * i64::from(g) + 2048) >> 12) + 1024;
            assert!(
                (s2 - i64::from(v)).abs() <= i64::from(g.div_ceil(8192)),
                "({x}, {y})"
            );
        }
        // D6 at Block4: a static defect inside output (100, 100)'s block.
        let request = crop(240);
        let probe = Run::new(request, grid.clone(), None, PATCH);
        let (tx, ty) = probe.plan.tables.as_ref().unwrap();
        let at = (
            tx.entry(100, 0).unwrap().first + 2,
            ty.entry(100, 0).unwrap().first,
        );
        let map = DefectMap::from_points(MODE.0, MODE.1, &[at]).unwrap();
        let run = Run::new(request, grid.clone(), Some(map), PATCH);
        assert!(run.sensor.plane.at(at.0, at.1).unwrap().1 & flag::STATIC != 0);
        let (plane, fold) = run.parity((100, 100), (0, 0));
        let g = grid.gain(at.0, at.1);
        assert!((plane - fold).abs() <= bound(g), "{plane} vs {fold}");
        worst = worst.max((plane - fold).abs());
        eprintln!("D5/D6 fold vs plane path through p_sub: worst {worst:.4} DN");
    }
}
