//! End-to-end checks of the CPU sensor domain through the public API: a
//! small crop with known defects, a clipped patch and corrupt samples,
//! statistics against an independent naive count, packed against unpacked
//! input, one band against many, the generic inputs (RGGB RAW12, mono), and
//! the defect schedule: the dynamic test's rotating band of rows, the static
//! map from the first frame, detections promoted into the learned map.

// The helpers sit in a test module so that the workspace rule "a test
// unwraps freely" (clippy.toml) covers them as it covers the tests.
#[cfg(test)]
mod end_to_end {
    use std::num::NonZeroUsize;

    use hyprnux_camera_stack_isp::cpu::{
        flag, pack_line, pre_of_replacement, run_sensor_domain, DefectList, SensorFrame,
        SensorInput, KIND_COLD, KIND_HOT,
    };
    use hyprnux_camera_stack_isp::layout::cfa_position;
    use hyprnux_camera_stack_isp::params::{dpc_rows, DPC_BANDS};
    use hyprnux_camera_stack_isp::tables::phase16;
    use hyprnux_camera_stack_isp::{
        ov08x40, plan, Cfa, Counter, DefectMap, DefectThresholds, FrameParams, GainGrid,
        HistogramBins, LayoutSpec, NoiseModel, Packing, Plan, PlanRequest, RawLayout, Rect,
        SensorConfig,
    };

    /// xorshift64*: a seeded, reproducible noise source.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        /// Uniform in `-amp..=amp`.
        fn noise(&mut self, amp: i32) -> i32 {
            (self.next() % (2 * amp as u64 + 1)) as i32 - amp
        }
    }

    /// A flat field at `level` DN with ±3 DN of noise over the whole frame.
    fn flat(layout: &RawLayout, level: i32, seed: u64) -> Vec<u16> {
        let mut rng = Rng(seed);
        let max = i32::from(layout.valid_mask());
        (0..layout.width() * layout.height())
            .map(|_| (level + rng.noise(3)).clamp(0, max) as u16)
            .collect()
    }

    /// Packs `samples` (row-major, full frame) into a buffer of `layout`.
    fn pack(layout: &RawLayout, samples: &[u16]) -> Vec<u8> {
        let stride = layout.stride() as usize;
        let mut bytes = vec![0u8; layout.frame_bytes() as usize];
        let rows = samples.chunks_exact(layout.width() as usize);
        for (line, row) in bytes.chunks_exact_mut(stride).zip(rows) {
            pack_line(layout.packing(), row, line).unwrap();
        }
        bytes
    }

    /// A gentle, non-uniform gain grid: nodes differ per phase and place.
    fn ramp_grid(layout: &RawLayout) -> GainGrid {
        // A motif and four shading planes that vary per phase and place.
        let (nx, ny) = (33u32, 19u32);
        let motif: [u16; 16] = std::array::from_fn(|p| 4000 + ((p as u16 * 53) % 211));
        let planes: Vec<Vec<u16>> = (0..4u32)
            .map(|c| {
                (0..nx * ny)
                    .map(|k| 4096 + (((k + 157 * c) * 37) % 401) as u16)
                    .collect()
            })
            .collect();
        let shading = [&*planes[0], &*planes[1], &*planes[2], &*planes[3]];
        let size = (layout.width(), layout.height());
        GainGrid::combine(5, size, &motif, (2, 0), shading, (nx, ny)).unwrap()
    }

    struct Setup {
        layout: RawLayout,
        plan: Plan,
        grid: GainGrid,
        thresholds: DefectThresholds,
        bins: HistogramBins,
        map: Option<DefectMap>,
        config: SensorConfig,
        frame: FrameParams,
    }

    impl Setup {
        fn new(layout: RawLayout, request: PlanRequest, grid: GainGrid) -> Setup {
            let noise = NoiseModel::ov08x40();
            Setup {
                plan: plan(&layout, &request).unwrap(),
                layout,
                grid,
                thresholds: DefectThresholds::new(noise.at(38.75), 4.0, 2.0).unwrap(),
                bins: HistogramBins::default(),
                map: None,
                config: SensorConfig::default(),
                frame: FrameParams {
                    frame_index: 11,
                    timestamp_ns: 123_456_789_000,
                    ..FrameParams::default()
                },
            }
        }

        fn run(&self, bytes: &[u8], threads: usize) -> SensorFrame {
            let input = SensorInput {
                layout: &self.layout,
                frame: bytes,
                plan: &self.plan,
                grid: &self.grid,
                thresholds: &self.thresholds,
                bins: &self.bins,
                static_map: self.map.as_ref(),
                config: &self.config,
                frame_params: &self.frame,
                slot_bands: 2,
            };
            run_sensor_domain(&input, NonZeroUsize::new(threads).unwrap()).unwrap()
        }

        /// Moves the frame index to the first one whose dynamic test covers
        /// row `y`.
        fn test_row(&mut self, y: u32) {
            let rect = self.plan.sensor_rect;
            let f = (0..DPC_BANDS)
                .find(|&f| dpc_rows(rect, f).contains(&y))
                .unwrap();
            self.frame.frame_index = f;
        }

        /// The S2 value and flags of an undisturbed sample, written from the
        /// formula alone: `((m − black)·2^shift · g + 2048) >> 12`, plus the
        /// pedestal, clamped.
        fn s2(&self, raw: u16, x: u32, y: u32) -> (u16, u8) {
            let m = raw & self.layout.valid_mask();
            let v = ((self.pre(raw, x, y) * i64::from(self.grid.gain(x, y)) + 2048) >> 12) + 1024;
            let f = if m >= self.layout.clip_threshold() {
                flag::CLIPPED
            } else {
                0
            };
            (v.clamp(0, 65_535) as u16, f)
        }

        /// The level above black before the gain: `(m − black)·2^shift`.
        fn pre(&self, raw: u16, x: u32, y: u32) -> i64 {
            let l = &self.layout;
            let m = raw & l.valid_mask();
            let black = i64::from(l.black()[cfa_position(x, y)]);
            (i64::from(m) - black) << l.sample_shift()
        }

        /// What S4 sums at `(x, y)`: the raw sample's pre-gain level, or for
        /// a sample S3 replaced (flagged corrupt, static, hot or cold) its
        /// plane value brought back before the gain.
        fn stat_level(&self, raw: &[u16], plane: (u16, u8), x: u32, y: u32) -> i64 {
            let (v, f) = plane;
            if f & (flag::FORCED | flag::HOT | flag::COLD) == 0 {
                return self.pre(raw[(y * self.layout.width() + x) as usize], x, y);
            }
            let l = &self.layout;
            let black = i32::from(l.black()[cfa_position(x, y)]);
            let g = self.grid.gain(x, y);
            let p = pre_of_replacement(u32::from(v), g, black, l.sample_shift(), l.valid_mask());
            i64::from(p)
        }
    }

    /// The statistics recomputed from the raw frame and the plane's flags (the
    /// plane's value only where S3 replaced a sample) by plain loops, all
    /// before the gain: counters and
    /// row profile over every quad, zones, histogram and phase sums over the
    /// quads of sensor rows 0-3 of each 8 counted on the 4-cell motif.
    struct Naive {
        counters: [u64; 16],
        zones: Vec<([i64; 4], u64, u64, u32)>,
        histogram: Vec<u64>,
        rows: Vec<i64>,
        phase: Vec<([i64; 16], [u64; 4])>,
    }

    fn naive_stats(s: &Setup, raw: &[u16], out: &SensorFrame) -> Naive {
        let w = s.plan.window;
        let wr = w.rect;
        let cfa = s.layout.cfa();
        let mono = cfa == Cfa::Mono;
        let cell = s.layout.quad().map_or((0, 0), |q| q.cell_phase);
        let mut counters = [0u64; 16];
        let mut zones = vec![([0i64; 4], 0u64, 0u64, 0u32); w.zones() as usize];
        let mut histogram = vec![0u64; 256];
        let mut rows = vec![0i64; w.row_pairs() as usize];
        let mut phase = vec![([0i64; 16], [0u64; 4]); w.zones() as usize];
        let sample = |x: u32, y: u32| {
            let at = out.plane.at(x, y).unwrap();
            (s.stat_level(raw, at, x, y), at.1)
        };
        let count = |counters: &mut [u64; 16], c: Counter| counters[c.index()] += 1;
        for qj in 0..w.quads_y {
            for qi in 0..w.quads_x {
                let (x0, y0) = (wr.x + 2 * qi, wr.y + 2 * qj);
                let pts = [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)];
                count(&mut counters, Counter::Quads);
                let mut corrupt = false;
                for &(x, y) in &pts {
                    let (level, f) = sample(x, y);
                    corrupt |= f & flag::CORRUPT != 0;
                    if level < -1024 {
                        count(&mut counters, Counter::Underflows);
                    }
                    for (bit, c) in [
                        (flag::CORRUPT, Counter::Corrupt),
                        (flag::STATIC, Counter::Static),
                        (flag::HOT, Counter::Hot),
                        (flag::COLD, Counter::Cold),
                    ] {
                        if f & bit != 0 {
                            count(&mut counters, c);
                        }
                    }
                }
                if corrupt {
                    continue;
                }
                count(&mut counters, Counter::ValidQuads);
                let mut clipped = false;
                for &(x, y) in &pts {
                    let (sig, f) = sample(x, y);
                    let ch = cfa.stats_index(cfa_position(x, y));
                    if f & flag::CLIPPED != 0 {
                        clipped = true;
                        count(&mut counters, Counter::clipped(ch));
                    }
                    if mono || ch == 1 || ch == 2 {
                        rows[qj as usize] += sig;
                    }
                }
                if (y0 + 8 - cell.1) % 8 >= 4 {
                    continue;
                }
                // Zone of the quad: its share of the window, rounded down.
                let zx = qi * w.zones_x / w.quads_x;
                let zy = qj * w.zones_y / w.quads_y;
                let z = &mut zones[(zy * w.zones_x + zx) as usize];
                let mut pre = [0i64; 4];
                for &(x, y) in &pts {
                    let (sig, _) = sample(x, y);
                    let ch = cfa.stats_index(cfa_position(x, y));
                    z.0[ch] += sig;
                    z.3 = z.3.max(sig.max(0) as u32);
                    pre[ch] = sig.max(0);
                }
                z.1 += 1;
                z.2 += u64::from(clipped);
                let level = if mono {
                    pre.into_iter().max().unwrap()
                } else {
                    pre[0].max((pre[1] + pre[2]) / 2).max(pre[3])
                };
                histogram[s.bins.bin((level / 16) as u32) as usize] += 1;
                if !clipped {
                    let p = &mut phase[(zy * w.zones_x + zx) as usize];
                    for &(x, y) in &pts {
                        p.0[phase16(x + 4 - cell.0, y + 4 - cell.1)] += sample(x, y).0;
                    }
                    // The quad's place in the 4x4 cell: 0..4, row-major.
                    let first = phase16(x0 + 4 - cell.0, y0 + 4 - cell.1);
                    p.1[(first % 4) / 2 + 2 * ((first / 4) / 2)] += 1;
                }
            }
        }
        Naive {
            counters,
            zones,
            histogram,
            rows,
            phase,
        }
    }

    /// Every statistics word against the naive count; refuses a vacuous window.
    fn assert_stats_match_naive(s: &Setup, raw: &[u16], out: &SensorFrame) {
        let naive = naive_stats(s, raw, out);
        let slot = out.stats.as_ref().unwrap().decode();
        assert!(
            naive.counters[Counter::ValidQuads.index()] > 0,
            "an empty window proves nothing"
        );
        for c in Counter::ALL {
            if !matches!(c, Counter::Listed | Counter::ListDropped) {
                let want = naive.counters[c.index()];
                assert_eq!(u64::from(out.counter(c)), want, "counter {c:?}");
            }
        }
        let decoded: Vec<u32> = slot.counters.iter().map(|&(_, v)| v).collect();
        assert_eq!(decoded, out.counters.to_vec());
        assert_eq!(slot.zones.len(), naive.zones.len());
        for (z, (got, want)) in slot.zones.iter().zip(&naive.zones).enumerate() {
            assert_eq!(got.sums.map(i64::from), want.0, "zone {z} sums");
            let counts = (u64::from(got.valid), u64::from(got.clipped), got.max);
            assert_eq!(counts, (want.1, want.2, want.3), "zone {z}");
        }
        let histogram: Vec<u64> = slot.histogram.iter().map(|&h| u64::from(h)).collect();
        assert_eq!(histogram, naive.histogram);
        let sampled: u64 = naive.zones.iter().map(|z| z.1).sum();
        assert_eq!(histogram.iter().sum::<u64>(), sampled);
        // Half the valid quads, give or take a partial group of rows.
        let valid = naive.counters[Counter::ValidQuads.index()];
        assert!(sampled * 2 + 2 * u64::from(s.plan.window.quads_x) >= valid);
        assert!(sampled * 2 <= valid + 2 * u64::from(s.plan.window.quads_x));
        let rows: Vec<i64> = slot.rows.iter().map(|&r| i64::from(r)).collect();
        assert_eq!(rows, naive.rows);
        match &slot.phase {
            Some(phase) => {
                assert!(s.plan.window.phase_sums);
                assert_eq!(phase.len(), naive.phase.len());
                for (got, want) in phase.iter().zip(&naive.phase) {
                    assert_eq!(got.sums.map(i64::from), want.0);
                    assert_eq!(got.quad_counts.map(u64::from), want.1);
                }
            }
            None => assert!(!s.plan.window.phase_sums),
        }
    }

    /// The 8 neighbours at distance `d` of `(x, y)`, all inside the frame.
    fn ring(x: u32, y: u32, d: u32) -> [(u32, u32); 8] {
        [
            (x - d, y),
            (x + d, y),
            (x, y - d),
            (x, y + d),
            (x - d, y - d),
            (x + d, y + d),
            (x + d, y - d),
            (x - d, y + d),
        ]
    }

    #[test]
    fn small_crop_end_to_end_with_known_defects() {
        let layout = ov08x40(Packing::Unpacked16, 7744).unwrap();
        let crop = Rect {
            x: 1000,
            y: 600,
            width: 64,
            height: 48,
        };
        let mut request = PlanRequest::new(32, 24);
        request.crop = Some(crop);
        request.phase_sums = true;
        let mut s = Setup::new(layout, request, ramp_grid(&layout));
        assert_eq!(s.plan.window.rect, crop);
        // Frame 11 tests rows 616..618: the dynamic defects sit there, the
        // static and corrupt ones (replaced on every row) elsewhere.
        assert_eq!(dpc_rows(s.plan.sensor_rect, 11), 616..618);
        let hot = (1016, 616);
        let cold = (1030, 617);
        let stuck = (1050, 630);
        let corrupt = [(1020, 640), (1041, 605)];
        let clipped_hot = (1060, 616);
        // A saturated highlight across the band: clipped, never a defect.
        let patch = Rect {
            x: 1004,
            y: 614,
            width: 8,
            height: 8,
        };
        s.map = Some(DefectMap::from_points(3856, 2176, &[stuck]).unwrap());
        let width = s.layout.width();
        let at = |(x, y): (u32, u32)| (y * width + x) as usize;
        let mut samples = flat(&s.layout, 300, 7);
        samples[at(hot)] = 700;
        samples[at(cold)] = 0;
        samples[at(stuck)] = 900;
        samples[at(corrupt[0])] |= 1 << 12;
        samples[at(corrupt[1])] |= 1 << 15;
        samples[at(clipped_hot)] = 1023;
        for y in patch.y..patch.bottom() {
            for x in patch.x..patch.right() {
                samples[at((x, y))] = 1023;
            }
        }
        let bytes = pack(&s.layout, &samples);
        let out = s.run(&bytes, 3);
        assert_eq!(out.bands, 3);

        // Flags where the defects are. The replaced clipped sample takes its
        // clipped state from the pair that replaced it: not clipped.
        let flags_at = |p: (u32, u32)| out.plane.at(p.0, p.1).unwrap().1;
        assert_eq!(flags_at(hot), flag::HOT);
        let cold_s2 = s.s2(0, cold.0, cold.1).1;
        assert_eq!(flags_at(cold), flag::COLD | cold_s2);
        assert_eq!(flags_at(stuck), flag::STATIC);
        assert_eq!(flags_at(corrupt[0]), flag::CORRUPT);
        assert_eq!(flags_at(corrupt[1]), flag::CORRUPT);
        assert_eq!(flags_at(clipped_hot), flag::HOT);
        // Every replaced value lies between its neighbours' values; every other
        // sample is exactly its S2 value.
        let replaced = [hot, cold, stuck, corrupt[0], corrupt[1], clipped_hot];
        let rect = out.plane.rect();
        assert!(rect.contains_rect(&crop));
        let (mut exact, mut clipped) = (0u64, 0u64);
        for y in rect.y..rect.bottom() {
            for x in rect.x..rect.right() {
                let (v, f) = out.plane.at(x, y).unwrap();
                if replaced.contains(&(x, y)) {
                    let ring_values = ring(x, y, 2).map(|p| s.s2(samples[at(p)], p.0, p.1).0);
                    let lo = ring_values.iter().min().unwrap();
                    let hi = ring_values.iter().max().unwrap();
                    assert!(
                        (lo..=hi).contains(&&v),
                        "({x}, {y}): {v} not in {lo}..={hi}"
                    );
                    continue;
                }
                assert_eq!((v, f), s.s2(samples[at((x, y))], x, y), "({x}, {y})");
                exact += 1;
                clipped += u64::from(f == flag::CLIPPED);
            }
        }
        assert_eq!(exact, rect.area() - replaced.len() as u64);
        assert_eq!(clipped, patch.area());

        // The list holds the dynamic detections of the window, nothing else.
        let mut want = vec![
            DefectList::encode(hot.0, hot.1, KIND_HOT),
            DefectList::encode(cold.0, cold.1, KIND_COLD),
            DefectList::encode(clipped_hot.0, clipped_hot.1, KIND_HOT),
        ];
        want.sort_unstable();
        assert_eq!(out.defects.sorted(), want);
        assert_eq!(out.defects.dropped(), 0);
        assert_eq!(out.counter(Counter::Hot), 2);
        assert_eq!(out.counter(Counter::Cold), 1);
        assert_eq!(out.counter(Counter::Static), 1);
        assert_eq!(out.counter(Counter::Corrupt), 2);
        assert_eq!(out.counter(Counter::Listed), 3);
        assert_eq!(out.counter(Counter::Quads), 32 * 24);
        assert_eq!(out.counter(Counter::ValidQuads), 32 * 24 - 2);
        let clipped_counters: u32 = (0..4).map(|c| out.counter(Counter::clipped(c))).sum();
        assert_eq!(u64::from(clipped_counters), patch.area());
        // 2 corrupt samples in 3072 are 651 ppm: under the default 1000.
        assert!(!out.corrupt);
        let slot = out.stats.as_ref().unwrap().decode();
        assert!(!slot.corrupt && !slot.empty && slot.shape.phase_sums);
        let header = (
            slot.frame_index,
            slot.timestamp_ns,
            slot.bands,
            slot.gain_grid_id,
            slot.window,
        );
        assert_eq!(header, (11, 123_456_789_000, 2, 5, crop));
        assert_stats_match_naive(&s, &samples, &out);

        // A stricter corrupt fraction flags the frame, and a list of 1 keeps the
        // first detection and counts the rest; the plane does not change.
        s.config.corrupt_ppm = 500;
        s.config.list_capacity = 1;
        let strict = s.run(&bytes, 1);
        assert!(strict.corrupt && strict.stats.as_ref().unwrap().decode().corrupt);
        let listed = (
            strict.counter(Counter::Listed),
            strict.counter(Counter::ListDropped),
        );
        assert_eq!(listed, (1, 2));
        assert_eq!(strict.defects.entries(), &[want[0]]);
        assert!(strict.plane.compare(&out.plane).passes());

        // Correction off: the hot and stuck samples stay, the corrupt ones are
        // still replaced, never masked into a plausible value.
        s.config.dpc_dynamic = false;
        s.config.dpc_static = false;
        let raw = s.run(&bytes, 2);
        assert_eq!(raw.plane.at(hot.0, hot.1), Some(s.s2(700, hot.0, hot.1)));
        assert_eq!(
            raw.plane.at(stuck.0, stuck.1),
            Some(s.s2(900, stuck.0, stuck.1))
        );
        assert_eq!(raw.counter(Counter::Hot) + raw.counter(Counter::Static), 0);
        assert!(raw.defects.entries().is_empty());
        for c in corrupt {
            assert_eq!(raw.plane.at(c.0, c.1), out.plane.at(c.0, c.1));
        }
    }

    #[test]
    fn packed_and_unpacked_inputs_agree_and_bands_change_nothing() {
        let unpacked = ov08x40(Packing::Unpacked16, 7744).unwrap();
        let packed = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        // A footprint crop (s = 32/7) and a block crop (s = 2).
        let cases = [
            (
                Rect {
                    x: 400,
                    y: 300,
                    width: 512,
                    height: 384,
                },
                (112, 84),
            ),
            (
                Rect {
                    x: 200,
                    y: 100,
                    width: 1024,
                    height: 768,
                },
                (512, 384),
            ),
        ];
        for (crop, (ow, oh)) in cases {
            let mut request = PlanRequest::new(ow, oh);
            request.crop = Some(crop);
            let a = Setup::new(unpacked, request, ramp_grid(&unpacked));
            let b = Setup::new(packed, request, ramp_grid(&packed));
            let mut samples = flat(&unpacked, 120, 3);
            let mut rng = Rng(99);
            for _ in 0..200 {
                let x = crop.x + (rng.next() % u64::from(crop.width)) as u32;
                let y = crop.y + (rng.next() % u64::from(crop.height)) as u32;
                samples[(y * 3856 + x) as usize] = if rng.next().is_multiple_of(2) {
                    1023
                } else {
                    0
                };
            }
            let unpacked_bytes = pack(&unpacked, &samples);
            let one = a.run(&unpacked_bytes, 1);
            let many = a.run(&unpacked_bytes, 7);
            let from_packed = b.run(&pack(&packed, &samples), 4);
            assert_eq!((one.bands, many.bands), (1, 7));
            assert!(one.plane.compare(&many.plane).passes());
            assert!(one.plane.compare(&from_packed.plane).passes());
            let slot = one.stats.as_ref().unwrap();
            assert!(slot.compare(many.stats.as_ref().unwrap()).passes());
            assert!(slot.compare(from_packed.stats.as_ref().unwrap()).passes());
            assert_eq!(one.defects.sorted(), many.defects.sorted());
            assert!(one.counter(Counter::Hot) > 0 && one.counter(Counter::Cold) > 0);
            assert_eq!(one.counters, from_packed.counters);
            assert_stats_match_naive(&a, &samples, &one);
        }
    }

    #[test]
    fn rggb_raw12_and_mono_inputs_run_through_the_same_code() {
        let spec = |packing: Packing, stride: u32, cfa: Cfa| LayoutSpec {
            width: 200,
            height: 120,
            stride,
            packing,
            bit_depth: 12,
            cfa,
            quad: None,
            black: [256, 260, 260, 256],
            white: 4095,
            clip_margin: 16,
            active: Rect {
                x: 0,
                y: 0,
                width: 200,
                height: 120,
            },
        };
        let raw12 = RawLayout::new(spec(Packing::Csi2Raw12, 300, Cfa::Rggb)).unwrap();
        let container = RawLayout::new(spec(Packing::Unpacked16, 400, Cfa::Rggb)).unwrap();
        let mono = RawLayout::new(spec(Packing::Unpacked16, 400, Cfa::Mono)).unwrap();
        let request = PlanRequest::new(80, 48);
        let mut samples = flat(&raw12, 1500, 21);
        samples[60 * 200 + 100] = 4000;
        samples[30 * 200 + 51] = 4095;
        let grid = |l: &RawLayout| GainGrid::identity(1, l.width(), l.height()).unwrap();
        let mut a = Setup::new(raw12, request, grid(&raw12));
        let mut b = Setup::new(container, request, grid(&container));
        let mut m = Setup::new(mono, request, grid(&mono));
        for s in [&mut a, &mut b, &mut m] {
            s.test_row(60);
        }
        assert_eq!(a.plan.tiles.dpc_halo, 2);
        assert_eq!(m.plan.tiles.dpc_halo, 1);
        let out_a = a.run(&pack(&raw12, &samples), 2);
        let out_b = b.run(&pack(&container, &samples), 3);
        assert!(out_a.plane.compare(&out_b.plane).passes());
        let slot_a = out_a.stats.as_ref().unwrap();
        assert!(slot_a.compare(out_b.stats.as_ref().unwrap()).passes());
        assert_eq!(out_a.plane.at(100, 60).unwrap().1, flag::HOT);
        // A 12-bit sample lands on the 1/16-DN-of-10-bit scale: shift 2.
        let (v, f) = out_a.plane.at(10, 10).unwrap();
        assert_eq!(f, 0);
        let want = ((i32::from(samples[10 * 200 + 10]) - 256) << 2) + 1024;
        assert_eq!(i32::from(v), want);
        assert_stats_match_naive(&a, &samples, &out_a);
        let out_m = m.run(&pack(&mono, &samples), 2);
        assert_eq!(out_m.plane.at(100, 60).unwrap().1, flag::HOT);
        assert_stats_match_naive(&m, &samples, &out_m);
    }

    /// A crop with a stuck pixel in the static map and a new hot pixel the
    /// map does not hold, the map's learned part starting empty.
    fn schedule_setup() -> (Setup, Vec<u8>, (u32, u32), (u32, u32)) {
        let layout = ov08x40(Packing::Unpacked16, 7744).unwrap();
        let mut request = PlanRequest::new(32, 24);
        request.crop = Some(Rect {
            x: 1000,
            y: 600,
            width: 64,
            height: 48,
        });
        let mut s = Setup::new(layout, request, ramp_grid(&layout));
        let stuck = (1050, 607);
        let new = (1020, 641);
        s.map = Some(DefectMap::from_points(3856, 2176, &[stuck]).unwrap());
        let width = s.layout.width();
        let mut samples = flat(&s.layout, 300, 9);
        samples[(stuck.1 * width + stuck.0) as usize] = 900;
        samples[(new.1 * width + new.0) as usize] = 800;
        let bytes = pack(&s.layout, &samples);
        (s, bytes, stuck, new)
    }

    #[test]
    fn a_static_map_defect_is_corrected_from_the_first_frame() {
        let (mut s, bytes, stuck, _) = schedule_setup();
        for f in 0..DPC_BANDS {
            s.frame.frame_index = f;
            let out = s.run(&bytes, 2);
            assert_eq!(
                out.plane.at(stuck.0, stuck.1).unwrap().1,
                flag::STATIC,
                "frame {f}"
            );
            assert_eq!(out.counter(Counter::Static), 1);
        }
    }

    /// The new defect is found and corrected the frame the dynamic test's
    /// band reaches its row, within one sweep (`DPC_BANDS` frames) of any
    /// start; promoted into the learned map, it is corrected on every later
    /// frame whatever the band.
    #[test]
    fn a_new_defect_is_corrected_within_a_sweep_then_every_frame() {
        let (mut s, bytes, _, new) = schedule_setup();
        let rect = s.plan.sensor_rect;
        let static_map = s.map.clone().unwrap();
        for start in [0, 3, 6] {
            let mut map = static_map.clone();
            let mut found = None;
            for f in start..start + 2 * DPC_BANDS {
                s.frame.frame_index = f;
                s.map = Some(map.clone());
                let out = s.run(&bytes, 2);
                let flags = out.plane.at(new.0, new.1).unwrap().1;
                match found {
                    None if dpc_rows(rect, f).contains(&new.1) => {
                        assert_eq!(flags, flag::HOT, "frame {f}");
                        assert_eq!(
                            out.defects.entries(),
                            &[DefectList::encode(new.0, new.1, KIND_HOT)]
                        );
                        found = Some(f);
                    }
                    None => assert_eq!(flags, 0, "frame {f}: not tested, not in the map"),
                    Some(_) => {
                        assert_eq!(flags, flag::STATIC, "frame {f}: learned");
                        assert!(out.defects.entries().is_empty());
                    }
                }
                map.promote(&out.defects).unwrap();
            }
            let first = found.unwrap();
            assert!(first < start + DPC_BANDS, "found at {first} from {start}");
            assert_eq!(map.count(), 2);
        }
    }
}
