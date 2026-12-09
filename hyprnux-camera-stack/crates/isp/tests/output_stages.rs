//! End-to-end checks of the CPU output stages (S5-S8) and the L2 lane
//! through the public API, each on a small crop with a known answer: a flat
//! field keeps its level in every S5 mode and stays flat to the codes, an
//! edge stays where it is, known colours give their standard codes in every
//! format, clipped samples fade to grey, the temporal state follows a step,
//! a dark flat keeps its mean through S5-S7 at the largest gain, the
//! demosaic does not depend on its tiles, and the lane's output does not
//! depend on its thread count nor on the frame's packing.

// The helpers sit in a test module so that the workspace rule "a test
// unwraps freely" (clippy.toml) covers them as it covers the tests.
#[cfg(test)]
mod output_stages {
    use std::num::NonZeroUsize;

    use hyprnux_camera_stack_isp::abi::age::AGE_ONE;
    use hyprnux_camera_stack_isp::cpu::{
        demosaic, flag, pack_line, run_s5, run_s7, run_s7_s8, DemosaicParams, L2Lane, LaneInput,
        OpponentPlanes, OutputInput, RegionRgb, S5Input, SensorPlane, SpatialInput,
        TemporalOutcome, TemporalOutput, TemporalState,
    };
    use hyprnux_camera_stack_isp::layout::cfa_position;
    use hyprnux_camera_stack_isp::{
        ov08x40, plan, Channel, Counter, DefectThresholds, FrameParams, GainGrid, HistogramBins,
        ModeFactors, NoiseAtGain, NoiseFit, NoiseModel, OutputFormat, OutputNoise, Packing, Plan,
        PlanRequest, RawLayout, Rect, ReductionMode, SensorConfig, SpatialConfig, StageParams,
        StreamConfig, StreamTables, TemporalFrame, TemporalVariant,
    };

    const PERIOD_NS: u64 = 35_000_000;
    /// One frame of S6 age.
    const ONE: u8 = AGE_ONE as u8;
    /// The bench sensor's largest gain, the only entry of its noise model.
    const MAX_GAIN: f32 = 38.75;

    fn threads(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    fn noise_model() -> NoiseModel {
        NoiseModel::ov08x40()
    }

    /// xorshift64* with a Box-Muller normal: seeded, reproducible noise.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        /// Uniform in (0, 1).
        fn unit(&mut self) -> f64 {
            ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }

        fn normal(&mut self) -> f64 {
            let (u, v) = (self.unit(), self.unit());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }
    }

    /// A frame with nothing to repeat or filter against.
    fn fresh() -> TemporalFrame {
        TemporalFrame {
            on: true,
            state_valid: false,
            halve_age: false,
            update: true,
            exposure_ratio: 1.0,
            period_ns: PERIOD_NS,
            variant: TemporalVariant::Doc,
            age_cap: hyprnux_camera_stack_isp::abi::age::AGE_CAP,
            age_stretch: 0,
        }
    }

    /// One output stream over a crop of the bench sensor.
    struct Stream {
        layout: RawLayout,
        plan: Plan,
        tables: StreamTables,
        noise: OutputNoise,
    }

    impl Stream {
        fn new(crop: Rect, out: (u32, u32), mode: ReductionMode, config: StreamConfig) -> Stream {
            let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
            let request = PlanRequest {
                crop: Some(crop),
                mode_override: Some(mode),
                ..PlanRequest::new(out.0, out.1)
            };
            let plan = plan(&layout, &request).unwrap();
            assert_eq!(plan.mode, mode);
            let tables = StreamTables::new(&layout, &plan, config).unwrap();
            let noise = OutputNoise::new(noise_model().at(MAX_GAIN), 1.0, &tables.factors);
            Stream {
                layout,
                plan,
                tables,
                noise,
            }
        }

        /// A plane over the plan's sensor region, `value(x, y)` in signal
        /// DN at each absolute position, quantised to 12.4 like S2.
        fn plane(&self, mut value: impl FnMut(u32, u32) -> f64) -> SensorPlane {
            let rect = self.plan.sensor_rect;
            let mut plane = SensorPlane::new(rect);
            let (values, _) = plane.parts_mut();
            for (i, v) in values.iter_mut().enumerate() {
                let (x, y) = (
                    rect.x + i as u32 % rect.width,
                    rect.y + i as u32 / rect.width,
                );
                *v = (1024.0 + (16.0 * value(x, y)).round()).clamp(0.0, 65_535.0) as u16;
            }
            plane
        }

        /// A flat colour: each sample takes its channel's value.
        fn colour_plane(&self, [r, g, b]: [f64; 3]) -> SensorPlane {
            let cfa = self.layout.cfa();
            self.plane(|x, y| match cfa.channel(cfa_position(x, y)) {
                Some(Channel::R) => r,
                Some(Channel::B) => b,
                _ => g,
            })
        }

        fn stage(&self, frame: &FrameParams, tf: TemporalFrame) -> StageParams {
            StageParams::new(&self.tables, frame, self.noise, tf).unwrap()
        }

        fn s5(
            &self,
            plane: &SensorPlane,
            stage: &StageParams,
            n: usize,
        ) -> (OpponentPlanes, Vec<f32>) {
            let (w, h) = self.plan.output;
            let mut out = OpponentPlanes::new(w, h);
            let mut clip = vec![0.0f32; w as usize * h as usize];
            let input = S5Input {
                plane,
                layout: &self.layout,
                tables: &self.tables,
                stage,
            };
            run_s5(&input, threads(n), &mut out, &mut clip).unwrap();
            (out, clip)
        }

        fn lane(&self, n: usize) -> L2Lane {
            L2Lane::new(
                self.layout,
                self.plan.clone(),
                self.tables.config.clone(),
                threads(n),
            )
            .unwrap()
        }
    }

    /// Every S5 mode at a step its rule allows, over one 480x480 crop whose
    /// middle falls on an output pixel boundary in each.
    fn modes() -> [(ReductionMode, u32); 5] {
        [
            (ReductionMode::Block4, 120),
            (ReductionMode::Footprint, 160),
            (ReductionMode::DemosaicArea, 320),
            (ReductionMode::DemosaicCubic, 400),
            (ReductionMode::Demosaic, 480),
        ]
    }

    const CROP: Rect = Rect {
        x: 1200,
        y: 800,
        width: 480,
        height: 480,
    };

    fn crop_stream(mode: ReductionMode, out: u32, config: StreamConfig) -> Stream {
        Stream::new(CROP, (out, out), mode, config)
    }

    fn assert_flat(what: &str, values: &[f32], want: f64, tolerance: f64) {
        assert!(!values.is_empty(), "{what}: empty");
        for (i, &v) in values.iter().enumerate() {
            assert!(
                (f64::from(v) - want).abs() <= tolerance,
                "{what}: {v} at {i}, want {want}"
            );
        }
    }

    #[test]
    fn a_flat_field_stays_flat_at_its_level_in_every_mode() {
        // Above the quad blend, and inside it (level 77.5 DN).
        for rgb in [[300.0, 400.0, 200.0], [60.0, 90.0, 70.0]] {
            let [r, g, b] = rgb;
            let (y, c1, c2) = (
                (r + 2.0 * g + b) / 4.0,
                (r - b) / 2.0,
                (2.0 * g - r - b) / 4.0,
            );
            for (mode, out) in modes() {
                let s = crop_stream(mode, out, StreamConfig::default());
                let plane = s.colour_plane(rgb);
                let stage = s.stage(&FrameParams::default(), fresh());
                let (planes, clip) = s.s5(&plane, &stage, 3);
                let what = format!("{mode:?} {rgb:?}");
                assert_flat(&format!("{what} Y"), planes.y(), y, 1e-3);
                assert_flat(&format!("{what} C1"), planes.c1(), c1, 1e-3);
                assert_flat(&format!("{what} C2"), planes.c2(), c2, 1e-3);
                assert_flat(&format!("{what} clip"), &clip, 0.0, 0.0);
                // Through S6-S8: every code of each plane is the same.
                let mut lane = s.lane(2);
                let layout = lane.output_layout().clone();
                let mut buf = vec![0u8; layout.size() as usize];
                let model = noise_model();
                let frame = lane
                    .process_plane(
                        &plane,
                        false,
                        &FrameParams::default(),
                        model.at(MAX_GAIN),
                        1.0,
                        &mut buf,
                    )
                    .unwrap();
                assert_eq!(frame.outcome, TemporalOutcome::Updated);
                assert_eq!(frame.clipped_outputs, 0);
                let planes = layout.planes();
                let luma: Vec<u8> = (0..planes[0].rows as usize)
                    .flat_map(|j| {
                        let at = planes[0].offset as usize + j * planes[0].stride as usize;
                        buf[at..at + planes[0].row_bytes as usize].to_vec()
                    })
                    .collect();
                assert!(luma.iter().all(|&v| v == luma[0]), "{what}: luma codes");
                let uv: Vec<[u8; 2]> = (0..planes[1].rows as usize)
                    .flat_map(|j| {
                        let at = planes[1].offset as usize + j * planes[1].stride as usize;
                        buf[at..at + planes[1].row_bytes as usize]
                            .as_chunks::<2>()
                            .0
                            .to_vec()
                    })
                    .collect();
                assert!(uv.iter().all(|&v| v == uv[0]), "{what}: chroma codes");
            }
        }
    }

    /// The luma profile across a grey step at the crop's middle, and where
    /// its derivative's centroid puts the edge against where it is, in
    /// output pixels.
    fn edge_offset(mode: ReductionMode, out: u32, vertical: bool) -> f64 {
        let s = crop_stream(mode, out, StreamConfig::default());
        let at = if vertical {
            CROP.x + CROP.width / 2
        } else {
            CROP.y + CROP.height / 2
        };
        let plane = s.plane(|x, y| {
            let p = if vertical { x } else { y };
            if p < at {
                100.0
            } else {
                300.0
            }
        });
        let stage = s.stage(&FrameParams::default(), fresh());
        let (planes, _) = s.s5(&plane, &stage, 2);
        let (w, h) = (planes.width() as usize, planes.height() as usize);
        let y = planes.y();
        let profile: Vec<f64> = if vertical {
            (0..w)
                .map(|i| (0..h).map(|j| f64::from(y[j * w + i])).sum::<f64>() / h as f64)
                .collect()
        } else {
            (0..h)
                .map(|j| {
                    y[j * w..(j + 1) * w]
                        .iter()
                        .map(|&v| f64::from(v))
                        .sum::<f64>()
                        / w as f64
                })
                .collect()
        };
        let (mut moment, mut total) = (0.0, 0.0);
        for (i, pair) in profile.windows(2).enumerate() {
            let d = pair[1] - pair[0];
            moment += (i + 1) as f64 * d;
            total += d;
        }
        let (origin, step) = if vertical {
            (s.plan.sampling_origin.0, s.plan.step)
        } else {
            (s.plan.sampling_origin.1, s.plan.step)
        };
        let want = (f64::from(at) - origin.to_f64()) / step.to_f64();
        moment / total - want
    }

    #[test]
    fn an_edge_is_not_shifted() {
        for (mode, out) in modes() {
            for vertical in [true, false] {
                let off = edge_offset(mode, out, vertical);
                eprintln!("edge {mode:?} vertical {vertical}: {off:+.5} output px");
                assert!(off.abs() < 0.05, "{mode:?} vertical {vertical}: {off} px");
            }
        }
    }

    /// Codes of a flat linear colour (fractions of white) in `format`, S7
    /// off; returns the first pixel's codes per plane.
    fn colour_codes(format: OutputFormat, rgb: [f32; 3]) -> (Vec<u8>, u32) {
        let config = StreamConfig {
            format,
            spatial: SpatialConfig {
                luma: false,
                chroma: false,
                ..SpatialConfig::default()
            },
            ..StreamConfig::default()
        };
        let crop = Rect {
            x: 1200,
            y: 800,
            width: 96,
            height: 48,
        };
        let s = Stream::new(crop, (64, 32), ReductionMode::DemosaicArea, config);
        let white = 1.0 / s.tables.inv_white;
        let [r, g, b] = rgb.map(|c| c * white);
        let (w, h) = s.plan.output;
        let mut planes = OpponentPlanes::new(w, h);
        let (py, pc1, pc2) = planes.parts_mut();
        py.fill((r + 2.0 * g + b) * 0.25);
        pc1.fill((r - b) * 0.5);
        pc2.fill((2.0 * g - r - b) * 0.25);
        let n = w as usize * h as usize;
        let (ages, clip) = (vec![0u8; n / 4], vec![0.0f32; n]);
        let stage = s.stage(&FrameParams::default(), fresh());
        let layout = &s.tables.output;
        let mut buf = vec![0u8; layout.size() as usize];
        let clipped = run_s7_s8(
            &OutputInput {
                planes: &planes,
                ages: &ages,
                clip: &clip,
                tables: &s.tables,
                stage: &stage,
            },
            threads(2),
            &mut buf,
        )
        .unwrap();
        // Every pixel group of every plane is the same; return the first.
        let unit = match format {
            OutputFormat::Bgra | OutputFormat::Yuy2 => 4,
            OutputFormat::P010 => 2,
            OutputFormat::Nv12 | OutputFormat::I420 => 1,
        };
        let mut first = Vec::new();
        for p in layout.planes() {
            let row = |j: usize| {
                let at = p.offset as usize + j * p.stride as usize;
                &buf[at..at + p.row_bytes as usize]
            };
            let group = if format == OutputFormat::P010 && p.offset > 0 {
                4
            } else if format == OutputFormat::Nv12 && p.offset > 0 {
                2
            } else {
                unit
            };
            let head = row(0)[..group].to_vec();
            for j in 0..p.rows as usize {
                assert!(
                    row(j).chunks_exact(group).all(|c| c == head.as_slice()),
                    "{format:?} row {j}"
                );
            }
            first.extend(head);
        }
        (first, clipped)
    }

    fn p010(codes: &[u16]) -> Vec<u8> {
        codes.iter().flat_map(|&c| (c << 6).to_le_bytes()).collect()
    }

    #[test]
    fn known_colours_give_their_standard_codes() {
        // BT.709 limited range, sRGB transfer: the standard 8-bit codes.
        for (rgb, want) in [
            ([1.0, 0.0, 0.0], [63, 102, 240]),
            ([0.0, 1.0, 0.0], [173, 42, 26]),
            ([0.0, 0.0, 1.0], [32, 240, 118]),
            ([1.0, 1.0, 1.0], [235, 128, 128]),
            ([0.0, 0.0, 0.0], [16, 128, 128]),
        ] {
            let (codes, _) = colour_codes(OutputFormat::Nv12, rgb);
            assert_eq!(codes, want, "NV12 {rgb:?}");
        }
        let red = [1.0, 0.0, 0.0];
        assert_eq!(colour_codes(OutputFormat::I420, red).0, [63, 102, 240]);
        assert_eq!(colour_codes(OutputFormat::Yuy2, red).0, [63, 102, 63, 240]);
        assert_eq!(colour_codes(OutputFormat::Bgra, red).0, [0, 0, 255, 255]);
        assert_eq!(
            colour_codes(OutputFormat::P010, red).0,
            p010(&[250, 409, 960])
        );
        // sRGB 0.5 linear is 0.735 encoded: 188 full range.
        assert_eq!(
            colour_codes(OutputFormat::Bgra, [0.5; 3]).0,
            [188, 188, 188, 255]
        );
        // Above white the CCM's output counts as clipped, every pixel.
        let (codes, clipped) = colour_codes(OutputFormat::Nv12, [1.5, 1.2, 1.1]);
        assert_eq!((codes, clipped), (vec![235, 128, 128], 64 * 32));
    }

    /// The BGRA the relay offers is opaque: the alpha byte of every pixel of
    /// the whole output is 255, whatever the picture holds (values below
    /// black and above white, clipped samples, the spatial stage on or off).
    /// The Settings live-picture helper relies on it: it converts
    /// BGRA to RGBA in one pass and trusts this byte.
    #[test]
    fn bgra_alpha_is_255_for_every_pixel() {
        for spatial_on in [false, true] {
            let config = StreamConfig {
                format: OutputFormat::Bgra,
                spatial: SpatialConfig {
                    luma: spatial_on,
                    chroma: spatial_on,
                    ..SpatialConfig::default()
                },
                ..StreamConfig::default()
            };
            let crop = Rect {
                x: 1200,
                y: 800,
                width: 96,
                height: 48,
            };
            let s = Stream::new(crop, (64, 32), ReductionMode::DemosaicArea, config);
            let (w, h) = s.plan.output;
            let mut planes = OpponentPlanes::new(w, h);
            let n = w as usize * h as usize;
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
            let (py, pc1, pc2) = planes.parts_mut();
            for v in py.iter_mut() {
                *v = (rng.unit() * 3.0 - 0.5) as f32;
            }
            for v in pc1.iter_mut().chain(pc2.iter_mut()) {
                *v = (rng.unit() * 3.0 - 1.5) as f32;
            }
            // A third of the samples fully clipped, a third half.
            let clip: Vec<f32> = (0..n)
                .map(|i| match i % 3 {
                    0 => 1.0,
                    1 => 0.5,
                    _ => 0.0,
                })
                .collect();
            let ages = vec![0u8; n / 4];
            let stage = s.stage(&FrameParams::default(), fresh());
            let layout = &s.tables.output;
            let mut buf = vec![0u8; layout.size() as usize];
            run_s7_s8(
                &OutputInput {
                    planes: &planes,
                    ages: &ages,
                    clip: &clip,
                    tables: &s.tables,
                    stage: &stage,
                },
                threads(2),
                &mut buf,
            )
            .unwrap();
            let plane = &layout.planes()[0];
            assert_eq!(layout.planes().len(), 1, "BGRA is one packed plane");
            let mut checked = 0usize;
            for j in 0..plane.rows as usize {
                let at = plane.offset as usize + j * plane.stride as usize;
                for (i, px) in buf[at..at + plane.row_bytes as usize]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .enumerate()
                {
                    assert_eq!(px[3], 255, "spatial {spatial_on}: row {j}, pixel {i}");
                    checked += 1;
                }
            }
            assert_eq!(checked, n, "every pixel was checked");
        }
    }

    #[test]
    fn clipped_samples_fade_to_their_luminance() {
        let config = StreamConfig {
            format: OutputFormat::Bgra,
            ..StreamConfig::default()
        };
        let s = crop_stream(ReductionMode::Block4, 120, config);
        let mut plane = s.colour_plane([800.0, 500.0, 300.0]);
        plane.parts_mut().1.fill(flag::CLIPPED);
        let stage = s.stage(&FrameParams::default(), fresh());
        let (planes, clip) = s.s5(&plane, &stage, 2);
        assert_flat("clip", &clip, 1.0, 0.0);
        let ages = vec![0u8; clip.len() / 4];
        let mut buf = vec![0u8; s.tables.output.size() as usize];
        run_s7_s8(
            &OutputInput {
                planes: &planes,
                ages: &ages,
                clip: &clip,
                tables: &s.tables,
                stage: &stage,
            },
            threads(2),
            &mut buf,
        )
        .unwrap();
        // B = G = R: the luminance (800 + 1000 + 300)/4 DN, no hue left.
        assert_eq!(buf[0], buf[1]);
        assert_eq!(buf[1], buf[2]);
        assert!(buf[0] > 100);
    }

    /// S6 over a 16x16 frame of constant luma and chroma.
    struct Temporal {
        state: TemporalState,
        x: OpponentPlanes,
        out: TemporalOutput,
        noise: OutputNoise,
        timestamp_ns: u64,
        variant: TemporalVariant,
    }

    impl Temporal {
        fn new() -> Temporal {
            Temporal::with_variant(TemporalVariant::Doc)
        }

        fn with_variant(variant: TemporalVariant) -> Temporal {
            let factors = ModeFactors {
                r: 0.25,
                g: 0.25,
                b: 0.25,
                luma_mean3: 1.0 / 9.0,
                chroma_mean3: 1.0 / 9.0,
                samples: 1.0,
                fit: NoiseFit::NONE,
            };
            Temporal {
                state: TemporalState::new(16, 16),
                x: OpponentPlanes::new(16, 16),
                out: TemporalOutput::new(16, 16),
                noise: OutputNoise::new(noise_model().at(MAX_GAIN), 1.0, &factors),
                timestamp_ns: 1_000_000_000,
                variant,
            }
        }

        /// One frame `periods` capture periods after the last.
        fn frame(
            &mut self,
            y: f32,
            c: f32,
            exposure: f32,
            periods: u64,
            corrupt: bool,
            on: bool,
        ) -> TemporalOutcome {
            self.timestamp_ns += periods * PERIOD_NS;
            let (py, pc1, pc2) = self.x.parts_mut();
            py.fill(y);
            pc1.fill(c);
            pc2.fill(-c);
            let frame = FrameParams {
                timestamp_ns: self.timestamp_ns,
                exposure,
                ..FrameParams::default()
            };
            let tf = self
                .state
                .plan_frame(&frame, on, self.variant, corrupt, PERIOD_NS);
            self.state
                .run(&self.x, &tf, &self.noise, &frame, threads(3), &mut self.out)
                .unwrap()
        }

        fn good(&mut self, y: f32, c: f32) -> TemporalOutcome {
            self.frame(y, c, 1.0, 1, false, true)
        }

        /// `age` in 1/32 frame.
        fn check(&self, what: &str, y: f64, c: f64, age: u8) {
            assert_flat(&format!("{what} Y"), self.out.planes.y(), y, 0.0);
            assert_flat(&format!("{what} C1"), self.out.planes.c1(), c, 0.0);
            assert_flat(&format!("{what} C2"), self.out.planes.c2(), -c, 0.0);
            assert!(
                self.out.ages.iter().all(|&a| a == age),
                "{what}: ages {:?}",
                &self.out.ages[..4]
            );
        }
    }

    #[test]
    fn the_temporal_state_follows_a_step() {
        let mut t = Temporal::new();
        assert_eq!(t.good(200.0, 10.0), TemporalOutcome::Updated);
        t.check("first", 200.0, 10.0, 0);
        for age in 1..=9u8 {
            t.good(200.0, 10.0);
            t.check("still", 200.0, 10.0, age.min(7) * ONE);
        }
        // 4 DN is noise at 200 DN (z 1.5): a recursive mean of weight 1/8.
        t.good(204.0, 10.0);
        t.check("noise", 200.5, 10.0, 7 * ONE);
        // A step resets the age and passes the frame.
        t.good(400.0, 10.0);
        t.check("step", 400.0, 10.0, 0);
        t.good(400.0, 10.0);
        t.check("after step", 400.0, 10.0, ONE);
        // Twice the exposure and twice the signal: not motion.
        t.frame(800.0, 20.0, 2.0, 1, false, true);
        t.check("AE step", 800.0, 20.0, 2 * ONE);
        // A gap of 3 periods halves the age (2 → 1) before it grows.
        t.frame(800.0, 20.0, 2.0, 3, false, true);
        t.check("gap", 800.0, 20.0, 2 * ONE);
        // A corrupt frame repeats the state and leaves it as it was.
        let before = t.state.luma().to_vec();
        assert_eq!(
            t.frame(0.0, 0.0, 2.0, 1, true, true),
            TemporalOutcome::Repeated
        );
        t.check("corrupt", 800.0, 20.0, 2 * ONE);
        assert_eq!(t.state.luma(), before.as_slice());
        // The next good frame is two periods after the state's: a gap, so
        // the age halves (2 → 1) before it grows.
        t.frame(800.0, 20.0, 2.0, 1, false, true);
        t.check("after corrupt", 800.0, 20.0, 2 * ONE);
        // Off: the frame passes at age 0, and the state still records it.
        assert_eq!(
            t.frame(500.0, 5.0, 2.0, 1, false, false),
            TemporalOutcome::Updated
        );
        t.check("off", 500.0, 5.0, 0);
        assert_eq!(
            t.frame(0.0, 0.0, 2.0, 1, true, false),
            TemporalOutcome::Repeated
        );
        t.check("off then corrupt", 500.0, 5.0, 0);
        // A corrupt first frame has nothing to repeat.
        let mut first = Temporal::new();
        assert_eq!(
            first.frame(300.0, 7.0, 1.0, 1, true, true),
            TemporalOutcome::PassedCorrupt
        );
        first.check("corrupt first", 300.0, 7.0, 0);
        assert!(!first.state.is_valid());
    }

    #[test]
    fn local3x3_keeps_a_still_scene_and_halves_on_an_exposure_step() {
        let mut t = Temporal::with_variant(TemporalVariant::Local3x3);
        t.good(200.0, 10.0);
        t.check("first", 200.0, 10.0, 0);
        for age in 1..=9u8 {
            t.good(200.0, 10.0);
            t.check("still", 200.0, 10.0, age.min(7) * ONE);
        }
        // 4 DN is noise here too (the correlation factor only lowers z).
        t.good(204.0, 10.0);
        t.check("noise", 200.5, 10.0, 7 * ONE);
        t.good(400.0, 10.0);
        t.check("step", 400.0, 10.0, 0);
        t.good(400.0, 10.0);
        t.check("after step", 400.0, 10.0, ONE);
        // Twice the exposure and the signal: not motion, but a step of the
        // exposure halves the age exactly (1 → ½ frame) before it grows.
        t.frame(800.0, 20.0, 2.0, 1, false, true);
        t.check("AE step", 800.0, 20.0, ONE / 2 + ONE);
        t.frame(800.0, 20.0, 2.0, 1, false, true);
        t.check("after AE step", 800.0, 20.0, ONE / 2 + 2 * ONE);
        // A ratio of 0.75 is a step down (2½ → 1¼, then 2¼).
        t.frame(600.0, 15.0, 1.5, 1, false, true);
        t.check("AE step down", 600.0, 15.0, ONE / 4 + 2 * ONE);
        // A ratio of 1.125 is not (2¼ → 3¼).
        t.frame(675.0, 16.875, 1.6875, 1, false, true);
        t.check("small AE change", 675.0, 16.875, ONE / 4 + 3 * ONE);
    }

    #[test]
    fn a_dark_flat_keeps_its_mean_through_s5_to_s7_at_the_largest_gain() {
        let model = noise_model();
        let sigma = f64::from(model.at(MAX_GAIN).b).sqrt();
        const FRAMES: u64 = 4;
        for (mode, out) in modes() {
            let s = crop_stream(mode, out, StreamConfig::default());
            let cfa = s.layout.cfa();
            let (w, h) = s.plan.output;
            let mut state = TemporalState::new(w, h);
            let mut filtered = TemporalOutput::new(w, h);
            let mut spatial = OpponentPlanes::new(w, h);
            // Sum and count of the crop's R, G, B samples over the frames.
            let mut sums = [(0.0f64, 0u64); 3];
            for k in 0..FRAMES {
                let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ ((k + 1) * 0x1234_5678));
                let plane = s.plane(|_, _| sigma * rng.normal());
                let r = plane.rect();
                for (i, &v) in plane.values().iter().enumerate() {
                    let (x, y) = (r.x + i as u32 % r.width, r.y + i as u32 / r.width);
                    if x >= CROP.x && x < CROP.right() && y >= CROP.y && y < CROP.bottom() {
                        let c = match cfa.channel(cfa_position(x, y)) {
                            Some(Channel::R) => 0,
                            Some(Channel::B) => 2,
                            _ => 1,
                        };
                        sums[c].0 += (f64::from(v) - 1024.0) / 16.0;
                        sums[c].1 += 1;
                    }
                }
                let frame = FrameParams {
                    timestamp_ns: 1_000_000_000 + k * PERIOD_NS,
                    ..FrameParams::default()
                };
                let tf = state.plan_frame(&frame, true, TemporalVariant::Doc, false, PERIOD_NS);
                let stage = s.stage(&frame, tf);
                let (linear, _) = s.s5(&plane, &stage, 3);
                state
                    .run(&linear, &tf, &s.noise, &frame, threads(3), &mut filtered)
                    .unwrap();
                run_s7(
                    &SpatialInput {
                        planes: &filtered.planes,
                        ages: &filtered.ages,
                        stage: &stage,
                        luma_weights: &s.tables.luma_weights,
                        chroma_weights: &s.tables.chroma_weights,
                    },
                    threads(3),
                    &mut spatial,
                )
                .unwrap();
            }
            let [r, g, b] = sums.map(|(sum, n)| sum / n as f64);
            let want = (
                (r + 2.0 * g + b) / 4.0,
                (r - b) / 2.0,
                (2.0 * g - r - b) / 4.0,
            );
            let mean = |v: &[f32]| v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
            let got = (mean(spatial.y()), mean(spatial.c1()), mean(spatial.c2()));
            let full_age = filtered
                .ages
                .iter()
                .filter(|&&a| u64::from(a) == (FRAMES - 1) * u64::from(ONE))
                .count();
            eprintln!(
                "dark flat {mode:?}: input Y C1 C2 {:+.4} {:+.4} {:+.4} DN, after S7 {:+.4} {:+.4} {:+.4} DN, cells at age {}: {:.1} %",
                want.0,
                want.1,
                want.2,
                got.0,
                got.1,
                got.2,
                FRAMES - 1,
                100.0 * full_age as f64 / filtered.ages.len() as f64
            );
            for (what, g, w) in [
                ("Y", got.0, want.0),
                ("C1", got.1, want.1),
                ("C2", got.2, want.2),
            ] {
                assert!((g - w).abs() <= 0.05, "{mode:?} {what}: {g} against {w}");
            }
        }
    }

    #[test]
    fn the_demosaic_does_not_depend_on_its_tiles() {
        let s = crop_stream(ReductionMode::Demosaic, 480, StreamConfig::default());
        let mut rng = Rng(77);
        let plane =
            s.plane(|x, y| 150.0 + 40.0 * f64::from((x / 7 + y / 5) % 3) + 8.0 * rng.normal());
        let p = DemosaicParams {
            cfa: s.layout.cfa(),
            direction_eps: 1.0,
            balance_k: 3.0,
            guided_eps: 1.0,
            quad_blend: Some((55.0, 120.0)),
            noise: s.noise.sample,
        };
        let whole = Rect {
            x: CROP.x,
            y: CROP.y,
            width: 64,
            height: 48,
        };
        let mut all = RegionRgb::new();
        demosaic(&plane, &p, whole, &mut all);
        for (dx, dy, cw, ch) in [
            (0, 0, 40, 30),
            (40, 0, 24, 30),
            (0, 30, 40, 18),
            (40, 30, 24, 18),
        ] {
            let part = Rect {
                x: whole.x + dx,
                y: whole.y + dy,
                width: cw,
                height: ch,
            };
            let mut piece = RegionRgb::new();
            demosaic(&plane, &p, part, &mut piece);
            for j in 0..ch as usize {
                for i in 0..cw as usize {
                    let a = (dy as usize + j) * 64 + dx as usize + i;
                    let b = j * cw as usize + i;
                    assert_eq!(
                        (all.r[a], all.g[a], all.b[a], all.clip[a]),
                        (piece.r[b], piece.g[b], piece.b[b], piece.clip[b]),
                        "at ({i}, {j}) of tile ({dx}, {dy})"
                    );
                }
            }
        }
    }

    /// A full-size RAW10 frame: a horizontal ramp from `lo` to `hi` DN
    /// above black with noise over the plan's sensor region, black elsewhere.
    fn raw_frame(layout: &RawLayout, region: Rect, (lo, hi): (f64, f64), seed: u64) -> Vec<u8> {
        let mut rng = Rng(seed);
        let (w, h) = (layout.width(), layout.height());
        let black = f64::from(layout.black()[0]);
        let stride = layout.stride() as usize;
        let mut bytes = vec![0u8; layout.frame_bytes() as usize];
        let mut row = vec![0u16; w as usize];
        for (y, line) in (0..h).zip(bytes.chunks_exact_mut(stride)) {
            for (x, v) in (0..w).zip(row.iter_mut()) {
                let inside =
                    x >= region.x && x < region.right() && y >= region.y && y < region.bottom();
                let level = if inside {
                    let t = f64::from(x - region.x) / f64::from(region.width);
                    let level = lo + (hi - lo) * t;
                    level + (2.93 * level + 13.81).sqrt() * rng.normal()
                } else {
                    0.0
                };
                *v = (black + level).round().clamp(0.0, 1023.0) as u16;
            }
            pack_line(layout.packing(), &row, line).unwrap();
        }
        bytes
    }

    #[test]
    fn the_lane_output_does_not_depend_on_its_thread_count() {
        let config = StreamConfig {
            // A one-second period: the publish rule keeps every frame.
            period_ns: 1_000_000_000,
            ..StreamConfig::default()
        };
        let s = Stream::new(
            Rect {
                x: 1200,
                y: 800,
                width: 384,
                height: 192,
            },
            (320, 160),
            ReductionMode::DemosaicCubic,
            config,
        );
        let model = noise_model();
        let noise: &NoiseAtGain = model.at(MAX_GAIN);
        let grid = GainGrid::identity(9, 3856, 2176).unwrap();
        let thresholds = DefectThresholds::new(noise, 4.0, 2.0).unwrap();
        let bins = HistogramBins::default();
        let sensor_config = SensorConfig::default();
        let mut lanes = [s.lane(1), s.lane(3)];
        let size = s.tables.output.size() as usize;
        for k in 0..4u64 {
            let raw = raw_frame(&s.layout, s.plan.sensor_rect, (40.0, 600.0), 1000 + k);
            let frame = FrameParams {
                frame_index: k as u32,
                timestamp_ns: 1_000_000_000 + k * PERIOD_NS,
                white_balance: [2.0, 1.0, 1.0, 1.6],
                ..FrameParams::default()
            };
            let input = LaneInput {
                frame: &raw,
                grid: &grid,
                thresholds: &thresholds,
                bins: &bins,
                static_map: None,
                config: &sensor_config,
                frame_params: &frame,
                noise,
            };
            let mut outs = [vec![0u8; size], vec![0u8; size]];
            let mut results = Vec::new();
            for (lane, out) in lanes.iter_mut().zip(outs.iter_mut()) {
                let f = lane.process(&input, out).unwrap();
                let o = f.output.unwrap();
                assert_eq!(
                    f.sensor.counters[Counter::ClippedOutputs.index()],
                    o.clipped_outputs
                );
                results.push((o.outcome, o.clipped_outputs, f.interval));
            }
            assert_eq!(outs[0], outs[1], "frame {k}");
            assert_eq!(results[0], results[1], "frame {k}");
            let (outcome, clipped, interval) = results[0];
            assert_eq!((outcome, interval), (TemporalOutcome::Updated, 1));
            // The bright end, with R's gain of 2, is above white.
            assert!(clipped > 0 && clipped < 320 * 160, "frame {k}: {clipped}");
        }
    }

    /// The same samples packed as CSI-2 RAW10 and in 16-bit containers give
    /// the same output bytes at every size P1 names, 854x480 included, over
    /// two frames so the temporal state is in play.
    #[test]
    fn packed_and_unpacked_frames_give_the_same_output() {
        let packed = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let unpacked = ov08x40(Packing::Unpacked16, 7744).unwrap();
        let model = noise_model();
        let noise: &NoiseAtGain = model.at(MAX_GAIN);
        let grid = GainGrid::identity(9, 3856, 2176).unwrap();
        let thresholds = DefectThresholds::new(noise, 4.0, 2.0).unwrap();
        let bins = HistogramBins::default();
        let sensor_config = SensorConfig::default();
        let config = StreamConfig {
            period_ns: 1_000_000_000,
            ..StreamConfig::default()
        };
        for (w, h) in [
            (640, 480),
            (854, 480),
            (1280, 720),
            (1920, 1080),
            (3852, 2176),
        ] {
            let p = plan(&packed, &PlanRequest::new(w, h)).unwrap();
            assert_eq!(p, plan(&unpacked, &PlanRequest::new(w, h)).unwrap());
            let mut lanes = [&packed, &unpacked]
                .map(|layout| L2Lane::new(*layout, p.clone(), config.clone(), threads(8)).unwrap());
            let size = lanes[0].output_layout().size() as usize;
            for k in 0..2u64 {
                let frame = FrameParams {
                    frame_index: k as u32,
                    timestamp_ns: 1_000_000_000 + k * PERIOD_NS,
                    white_balance: [2.0, 1.0, 1.0, 1.6],
                    ..FrameParams::default()
                };
                let mut outs = [vec![0u8; size], vec![0u8; size]];
                for ((lane, layout), out) in lanes
                    .iter_mut()
                    .zip([&packed, &unpacked])
                    .zip(outs.iter_mut())
                {
                    let raw = raw_frame(layout, p.sensor_rect, (40.0, 600.0), 2000 + k);
                    let input = LaneInput {
                        frame: &raw,
                        grid: &grid,
                        thresholds: &thresholds,
                        bins: &bins,
                        static_map: None,
                        config: &sensor_config,
                        frame_params: &frame,
                        noise,
                    };
                    assert!(lane.process(&input, out).unwrap().output.is_some());
                }
                let c = lanes[0]
                    .output_layout()
                    .compare(&outs[0], &outs[1])
                    .unwrap();
                assert_eq!((c.max_diff, c.far), (0, 0), "{w}x{h} frame {k}");
                assert!(c.passes());
                assert_eq!(outs[0], outs[1], "{w}x{h} frame {k}");
            }
        }
    }
}
