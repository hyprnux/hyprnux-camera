//! Injected high bits: samples whose 16-bit container has bits set above the
//! sensor's depth, which the ISP must count, flag and treat as defects.
//!
//! The bench plan: 1390 scattered samples in every frame, one fully corrupted
//! line in one frame and one frame with 5 % of its samples corrupted. A
//! corrupted sample keeps its low bits and gains a non-zero pattern drawn in
//! the bits above the depth. Only the unpacked container can carry such
//! bits; packed layouts drop them (see [`crate::packing`]).

use std::collections::HashSet;

use serde::Serialize;

use crate::error::{invalid, SynthError};
use crate::par::for_each_band;
use crate::rng::{Purpose, Rng, StreamKey};
use crate::sensor::SensorDesc;

/// One frame with a whole line corrupted.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct LineCorruption {
    pub frame: u64,
    /// The mode row.
    pub row: u32,
}

/// One frame with a fraction of its samples corrupted.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct HeavyCorruption {
    pub frame: u64,
    pub fraction: f64,
}

/// What a run corrupts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct CorruptPlan {
    /// Samples corrupted in every frame, at distinct random places in the
    /// active area.
    pub scattered: u32,
    pub line: Option<LineCorruption>,
    pub heavy: Option<HeavyCorruption>,
}

impl CorruptPlan {
    /// 1390 per frame, line 1000 of frame 1, 5 % of frame 2.
    pub fn bench() -> Self {
        Self {
            scattered: 1390,
            line: Some(LineCorruption {
                frame: 1,
                row: 1000,
            }),
            heavy: Some(HeavyCorruption {
                frame: 2,
                fraction: 0.05,
            }),
        }
    }

    pub fn validate(&self) -> Result<(), SynthError> {
        if let Some(heavy) = self.heavy {
            if !(heavy.fraction > 0.0 && heavy.fraction <= 1.0) {
                return Err(invalid(
                    "corruption plan",
                    format!("fraction {} is not in (0, 1]", heavy.fraction),
                ));
            }
        }
        if self.scattered == 0 && self.line.is_none() && self.heavy.is_none() {
            return Err(invalid("corruption plan", "it corrupts nothing"));
        }
        Ok(())
    }
}

/// What one frame's corruption did.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CorruptTruth {
    /// The scattered samples, (x, y), in drawing order.
    pub scattered: Vec<(u32, u32)>,
    /// The fully corrupted row, if this frame has it.
    pub line: Option<u32>,
    /// The heavy fraction, if this frame is the heavy one; its samples are
    /// listed by the bitmap file the sidecar names.
    pub heavy_fraction: Option<f64>,
    /// Every sample of the frame with a bit above the depth.
    pub total: u64,
}

/// Corrupts `samples` (one frame) by `plan`; refused for a 16-bit sensor,
/// whose container has no spare bits.
pub fn apply(
    plan: &CorruptPlan,
    sensor: &SensorDesc,
    seed: u64,
    frame: u64,
    samples: &mut [u16],
) -> Result<CorruptTruth, SynthError> {
    let bits = u32::from(sensor.bits());
    if bits >= 16 {
        return Err(invalid("corruption", "a 16-bit sample has no high bits"));
    }
    let patterns = (1u64 << (16 - bits)) - 1;
    let high = move |rng: &mut Rng| ((1 + rng.below(patterns)) << bits) as u16;
    let width = sensor.width() as usize;
    let active = sensor.active();

    let mut rng = Rng::stream(StreamKey::frame(seed, frame, Purpose::Corrupt, 0));
    let mut seen = HashSet::new();
    let mut scattered = Vec::with_capacity(plan.scattered as usize);
    let wanted = (plan.scattered as usize).min(active.w as usize * active.h as usize);
    while scattered.len() < wanted {
        let x = active.x + rng.below(u64::from(active.w)) as u32;
        let y = active.y + rng.below(u64::from(active.h)) as u32;
        if seen.insert((x, y)) {
            scattered.push((x, y));
            samples[y as usize * width + x as usize] |= high(&mut rng);
        }
    }

    let line = plan.line.filter(|l| l.frame == frame).map(|l| l.row);
    if let Some(row) = line {
        if row >= sensor.height() {
            return Err(invalid("corruption", format!("row {row} is outside")));
        }
        let start = row as usize * width;
        for sample in &mut samples[start..start + width] {
            *sample |= high(&mut rng);
        }
    }

    let heavy = plan.heavy.filter(|h| h.frame == frame);
    if let Some(h) = heavy {
        // One stream per row, so the result does not depend on threads.
        for_each_band(samples, width, |first, band| {
            for (r, row) in band.chunks_mut(width).enumerate() {
                let index = 1 + (first + r) as u64;
                let mut rng = Rng::stream(StreamKey::frame(seed, frame, Purpose::Corrupt, index));
                for sample in row {
                    if rng.uniform() < h.fraction {
                        *sample |= high(&mut rng);
                    }
                }
            }
        });
    }

    let mask = !((1u32 << bits) - 1) as u16;
    let total = samples.iter().filter(|&&s| s & mask != 0).count() as u64;
    Ok(CorruptTruth {
        scattered,
        line,
        heavy_fraction: heavy.map(|h| h.fraction),
        total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensor::{Cfa, Rect};

    #[test]
    fn corruption_follows_the_plan() {
        let sensor = SensorDesc::new(
            "crop",
            256,
            128,
            Cfa::Grbg,
            10,
            64,
            1023,
            Rect::new(2, 0, 252, 128),
            None,
        )
        .unwrap();
        let plan = CorruptPlan {
            scattered: 50,
            line: Some(LineCorruption { frame: 1, row: 7 }),
            heavy: Some(HeavyCorruption {
                frame: 2,
                fraction: 0.05,
            }),
        };
        let clean = vec![300u16; 256 * 128];
        let run = |frame| {
            let mut s = clean.clone();
            let truth = apply(&plan, &sensor, 3, frame, &mut s).unwrap();
            (s, truth)
        };
        let (s0, t0) = run(0);
        assert_eq!(t0.total, 50);
        assert!(t0.line.is_none() && t0.heavy_fraction.is_none());
        assert!(s0.iter().all(|&v| v & 0x3FF == 300));
        let (_, t1) = run(1);
        assert_eq!(t1.line, Some(7));
        assert!(t1.total >= 256 && t1.total <= 256 + 50);
        let (_, t2) = run(2);
        let expected = 0.05 * (256.0 * 128.0);
        assert!(
            (t2.total as f64 - expected - 50.0).abs() < 5.0 * expected.sqrt(),
            "{}",
            t2.total
        );
        assert_eq!(run(2).1, t2);
        let sixteen = SensorDesc::new(
            "s",
            8,
            8,
            Cfa::Mono,
            16,
            0,
            1000,
            Rect::new(0, 0, 8, 8),
            None,
        )
        .unwrap();
        let mut s = vec![0u16; 64];
        assert!(apply(&plan, &sixteen, 1, 0, &mut s).is_err());
    }
}
