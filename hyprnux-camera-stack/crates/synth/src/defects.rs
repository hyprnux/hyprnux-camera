//! Defective pixels: a device's fixed map and how each kind spoils a sample.
//!
//! The published count is about 1255 isolated defects [said]; the bench adds
//! 40 couplets and 10 2x2 clusters, the cases a same-colour detector finds
//! hardest. Isolated defects are 60 % hot, 20 % dead and 20 % stuck. A
//! couplet is two hot pixels of the same channel one same-colour step apart
//! (offset (2, 0) or (0, 2)); a cluster is four hot pixels of the same channel
//! on a 2x2 same-colour block. Every group keeps 8 pixels from the active
//! area's edges and more than 8 pixels (Chebyshev) from any other group, so an
//! isolated defect has no other defect in its 9x9 neighbourhood.
//!
//! - hot: the clean sample plus an offset drawn in [60, 700] 10-bit DN;
//! - dead: no response, black plus read noise (drawn every frame);
//! - stuck: a fixed code drawn in [black, white].
//!
//! The map belongs to the device: it depends on the run seed only, never on
//! the frame.

use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::error::{invalid, SynthError};
use crate::rng::{Purpose, Rng, StreamKey};
use crate::sensor::SensorDesc;

/// Distance kept from the active edges.
const EDGE_MARGIN: u32 = 8;
/// Groups are more than this far apart (Chebyshev).
const SEPARATION: u32 = 8;
/// Hot offsets, 10-bit DN.
const HOT_OFFSET: (f64, f64) = (60.0, 700.0);

/// How many defects of each group a device has.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct DefectPlan {
    pub isolated: u32,
    pub couplets: u32,
    pub clusters: u32,
    /// Shares of the isolated defects that are hot and dead (the rest stuck).
    pub hot_share: f64,
    pub dead_share: f64,
}

impl DefectPlan {
    /// 1255 isolated (60/20/20), 40 couplets, 10 clusters.
    pub fn bench() -> Self {
        Self {
            isolated: 1255,
            couplets: 40,
            clusters: 10,
            hot_share: 0.6,
            dead_share: 0.2,
        }
    }

    pub fn validate(&self) -> Result<(), SynthError> {
        let shares_ok = self.hot_share >= 0.0
            && self.dead_share >= 0.0
            && self.hot_share + self.dead_share <= 1.0;
        if !shares_ok {
            return Err(invalid(
                "defect plan",
                format!("shares {} + {} exceed 1", self.hot_share, self.dead_share),
            ));
        }
        if self.isolated + self.couplets + self.clusters == 0 {
            return Err(invalid("defect plan", "no defect at all"));
        }
        Ok(())
    }

    /// Isolated hot, dead and stuck counts (shares rounded, stuck the rest).
    pub fn isolated_split(&self) -> (u32, u32, u32) {
        let n = f64::from(self.isolated);
        let hot = (n * self.hot_share).round() as u32;
        let dead = ((n * self.dead_share).round() as u32).min(self.isolated - hot);
        (hot, dead, self.isolated - hot - dead)
    }
}

/// What is wrong with a pixel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum DefectKind {
    /// Adds `offset` DN to the clean sample.
    Hot { offset: f64 },
    /// Black plus read noise.
    Dead,
    /// Always `code`.
    Stuck { code: u16 },
}

/// The group a defect belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DefectGroup {
    Isolated,
    Couplet,
    Cluster,
}

/// One defective pixel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Defect {
    pub x: u32,
    pub y: u32,
    pub kind: DefectKind,
    pub group: DefectGroup,
    /// The group's number (isolated defects each have their own).
    pub group_id: u32,
}

/// A device's defects.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DefectMap {
    defects: Vec<Defect>,
}

/// Coarse buckets of placed pixels, for the separation test.
struct Occupancy {
    cells: HashMap<(u32, u32), Vec<(u32, u32)>>,
}

impl Occupancy {
    const CELL: u32 = 16;

    fn free(&self, pixels: &[(u32, u32)]) -> bool {
        pixels.iter().all(|&(x, y)| {
            let (cx, cy) = (x / Self::CELL, y / Self::CELL);
            (cx.saturating_sub(1)..=cx + 1).all(|bx| {
                (cy.saturating_sub(1)..=cy + 1).all(|by| {
                    self.cells.get(&(bx, by)).is_none_or(|placed| {
                        placed
                            .iter()
                            .all(|&(px, py)| px.abs_diff(x).max(py.abs_diff(y)) > SEPARATION)
                    })
                })
            })
        })
    }

    fn insert(&mut self, pixels: &[(u32, u32)]) {
        for &(x, y) in pixels {
            self.cells
                .entry((x / Self::CELL, y / Self::CELL))
                .or_default()
                .push((x, y));
        }
    }
}

impl DefectMap {
    /// Places `plan` on `sensor`'s active area for the device `seed`, or
    /// refuses it when the area cannot hold it.
    pub fn generate(sensor: &SensorDesc, plan: &DefectPlan, seed: u64) -> Result<Self, SynthError> {
        plan.validate()?;
        let active = sensor.active();
        if active.w <= 2 * EDGE_MARGIN + 2 || active.h <= 2 * EDGE_MARGIN + 2 {
            return Err(invalid("defect plan", "the active area is too small"));
        }
        let mut rng = Rng::stream(StreamKey::fixed(seed, Purpose::DefectMap, 0));
        let scale = sensor.dn_scale();
        let mut occupancy = Occupancy {
            cells: HashMap::new(),
        };
        let mut defects = Vec::new();
        let (x_span, y_span) = (
            u64::from(active.w - 2 * EDGE_MARGIN - 2),
            u64::from(active.h - 2 * EDGE_MARGIN - 2),
        );
        let groups = [
            (DefectGroup::Cluster, plan.clusters),
            (DefectGroup::Couplet, plan.couplets),
            (DefectGroup::Isolated, plan.isolated),
        ];
        let total = u64::from(plan.isolated + plan.couplets + plan.clusters);
        let mut attempts = 0u64;
        let mut group_id = 0u32;
        let mut isolated_pixels = Vec::new();
        for (group, count) in groups {
            for _ in 0..count {
                loop {
                    attempts += 1;
                    if attempts > 200 * total + 10_000 {
                        return Err(invalid(
                            "defect plan",
                            format!("{total} groups do not fit {}x{}", active.w, active.h),
                        ));
                    }
                    let x = active.x + EDGE_MARGIN + rng.below(x_span) as u32;
                    let y = active.y + EDGE_MARGIN + rng.below(y_span) as u32;
                    let pixels: Vec<(u32, u32)> = match group {
                        DefectGroup::Isolated => vec![(x, y)],
                        DefectGroup::Couplet => {
                            if rng.below(2) == 0 {
                                vec![(x, y), (x + 2, y)]
                            } else {
                                vec![(x, y), (x, y + 2)]
                            }
                        }
                        DefectGroup::Cluster => {
                            vec![(x, y), (x + 2, y), (x, y + 2), (x + 2, y + 2)]
                        }
                    };
                    if !occupancy.free(&pixels) {
                        continue;
                    }
                    occupancy.insert(&pixels);
                    if group == DefectGroup::Isolated {
                        isolated_pixels.push((x, y));
                    } else {
                        for &(px, py) in &pixels {
                            let offset =
                                HOT_OFFSET.0 + (HOT_OFFSET.1 - HOT_OFFSET.0) * rng.uniform();
                            defects.push(Defect {
                                x: px,
                                y: py,
                                kind: DefectKind::Hot {
                                    offset: offset * scale,
                                },
                                group,
                                group_id,
                            });
                        }
                    }
                    group_id += 1;
                    break;
                }
            }
        }
        // Kinds of the isolated defects: the exact split, shuffled
        // (Fisher-Yates) over the placed positions.
        let (hot, dead, _) = plan.isolated_split();
        let mut kinds: Vec<u8> = (0..plan.isolated)
            .map(|i| {
                if i < hot {
                    0
                } else if i < hot + dead {
                    1
                } else {
                    2
                }
            })
            .collect();
        for i in (1..kinds.len()).rev() {
            let j = rng.below(i as u64 + 1) as usize;
            kinds.swap(i, j);
        }
        let first_isolated_id = plan.clusters + plan.couplets;
        let (black, white) = (f64::from(sensor.black()), f64::from(sensor.white()));
        for (n, (&(x, y), kind)) in isolated_pixels.iter().zip(kinds).enumerate() {
            let kind = match kind {
                0 => DefectKind::Hot {
                    offset: (HOT_OFFSET.0 + (HOT_OFFSET.1 - HOT_OFFSET.0) * rng.uniform()) * scale,
                },
                1 => DefectKind::Dead,
                _ => DefectKind::Stuck {
                    code: (black + (white - black) * rng.uniform()).round() as u16,
                },
            };
            defects.push(Defect {
                x,
                y,
                kind,
                group: DefectGroup::Isolated,
                group_id: first_isolated_id + n as u32,
            });
        }
        defects.sort_by_key(|d| (d.y, d.x));
        Ok(Self { defects })
    }

    pub fn defects(&self) -> &[Defect] {
        &self.defects
    }

    /// The positions, for lookups.
    pub fn positions(&self) -> HashSet<(u32, u32)> {
        self.defects.iter().map(|d| (d.x, d.y)).collect()
    }

    /// Spoils the clean samples of one frame. `read_sigma` is the read noise
    /// in DN; dead pixels draw it from the frame's own stream.
    pub fn apply(
        &self,
        sensor: &SensorDesc,
        samples: &mut [u16],
        read_sigma: f64,
        seed: u64,
        frame: u64,
    ) {
        let mut rng = Rng::stream(StreamKey::frame(seed, frame, Purpose::DefectFrame, 0));
        let width = sensor.width() as usize;
        let (black, white) = (f64::from(sensor.black()), f64::from(sensor.white()));
        for defect in &self.defects {
            let i = defect.y as usize * width + defect.x as usize;
            let value = match defect.kind {
                DefectKind::Hot { offset } => f64::from(samples[i]) + offset,
                DefectKind::Dead => black + read_sigma * rng.normal(),
                DefectKind::Stuck { code } => f64::from(code),
            };
            samples[i] = value.round().clamp(0.0, white) as u16;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensor::{Cfa, Rect};

    fn crop() -> SensorDesc {
        SensorDesc::new(
            "crop",
            512,
            512,
            Cfa::Grbg,
            10,
            64,
            1023,
            Rect::new(2, 0, 508, 512),
            Some([0, 0]),
        )
        .unwrap()
    }

    #[test]
    fn maps_hold_the_plan_and_keep_their_distances() {
        let sensor = crop();
        let plan = DefectPlan {
            isolated: 300,
            couplets: 8,
            clusters: 3,
            hot_share: 0.6,
            dead_share: 0.2,
        };
        let map = DefectMap::generate(&sensor, &plan, 9).unwrap();
        let d = map.defects();
        assert_eq!(d.len(), 300 + 16 + 12);
        let count = |f: &dyn Fn(&Defect) -> bool| d.iter().filter(|x| f(x)).count();
        assert_eq!(
            count(&|x| x.group == DefectGroup::Isolated && matches!(x.kind, DefectKind::Hot { .. })),
            180
        );
        assert_eq!(count(&|x| matches!(x.kind, DefectKind::Dead)), 60);
        assert_eq!(count(&|x| matches!(x.kind, DefectKind::Stuck { .. })), 60);
        // Members of a group share a channel; groups stay apart.
        for a in d {
            assert!(sensor.active().contains(a.x, a.y));
            for b in d {
                if a.group_id == b.group_id {
                    assert_eq!(sensor.channel_at(a.x, a.y), sensor.channel_at(b.x, b.y));
                } else {
                    assert!(a.x.abs_diff(b.x).max(a.y.abs_diff(b.y)) > SEPARATION);
                }
            }
        }
        assert_eq!(map, DefectMap::generate(&sensor, &plan, 9).unwrap());
        assert_ne!(map, DefectMap::generate(&sensor, &plan, 10).unwrap());
    }

    #[test]
    fn plans_that_do_not_fit_are_refused() {
        let plan = DefectPlan {
            isolated: 100_000,
            couplets: 0,
            clusters: 0,
            hot_share: 0.6,
            dead_share: 0.2,
        };
        assert!(DefectMap::generate(&crop(), &plan, 1).is_err());
        let bad = DefectPlan {
            hot_share: 0.9,
            ..DefectPlan::bench()
        };
        assert!(bad.validate().is_err());
        assert_eq!(DefectPlan::bench().isolated_split(), (753, 251, 251));
    }
}
