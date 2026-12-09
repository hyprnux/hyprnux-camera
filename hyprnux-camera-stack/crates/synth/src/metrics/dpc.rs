//! The defect-correction truth table.
//!
//! A defect counts as corrected when the corrected sample lies within
//! 3 σ_local of its truth, where the truth is the clean expected raw value
//! (black + motif × signal) and σ_local the clean sample's noise there
//! (see [`crate::generate::Generator::expected_raw`] and `sample_variance`).
//! Rows are kept per group (isolated, couplet, cluster) and kind (hot, dead,
//! stuck). A false positive is a sample that is not a defect but that the
//! correction changed (its low bits differ before and after), counted over
//! a region and reported as a share of its samples.

use std::collections::{BTreeMap, HashSet};

use serde::Serialize;

use crate::defects::{Defect, DefectGroup, DefectKind};
use crate::error::{metric_error, SynthError};
use crate::sensor::{Rect, SensorDesc};

/// One row of the table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DpcRow {
    pub group: DefectGroup,
    pub kind: &'static str,
    pub total: u64,
    pub corrected: u64,
}

/// The whole table.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DpcTable {
    pub rows: Vec<DpcRow>,
    pub isolated_rate: f64,
    pub all_rate: f64,
    pub false_positives: u64,
    pub checked_samples: u64,
    pub false_positive_rate: f64,
}

fn kind_name(kind: &DefectKind) -> &'static str {
    match kind {
        DefectKind::Hot { .. } => "hot",
        DefectKind::Dead => "dead",
        DefectKind::Stuck { .. } => "stuck",
    }
}

/// Scores a correction. `truth(x, y)` gives (expected raw, σ_local) of the
/// clean sample; `before` and `after` are whole frames; false positives are
/// counted inside `region`. Refused with no defect, or with frames of the
/// wrong size.
pub fn dpc_truth_table(
    sensor: &SensorDesc,
    defects: &[Defect],
    before: &[u16],
    after: &[u16],
    truth: impl Fn(u32, u32) -> (f64, f64),
    region: Rect,
) -> Result<DpcTable, SynthError> {
    if defects.is_empty() {
        return Err(metric_error("DPC", "no defect to score"));
    }
    if before.len() != sensor.samples() || after.len() != sensor.samples() {
        return Err(metric_error("DPC", "frames of the wrong size"));
    }
    let width = sensor.width() as usize;
    let mask = sensor.max_code();
    let mut rows: BTreeMap<(u8, &'static str), DpcRow> = BTreeMap::new();
    for defect in defects {
        let (expected, sigma) = truth(defect.x, defect.y);
        let value = f64::from(after[defect.y as usize * width + defect.x as usize] & mask);
        let group_key = match defect.group {
            DefectGroup::Isolated => 0,
            DefectGroup::Couplet => 1,
            DefectGroup::Cluster => 2,
        };
        let name = kind_name(&defect.kind);
        let row = rows.entry((group_key, name)).or_insert(DpcRow {
            group: defect.group,
            kind: name,
            total: 0,
            corrected: 0,
        });
        row.total += 1;
        if (value - expected).abs() <= 3.0 * sigma {
            row.corrected += 1;
        }
    }
    let rows: Vec<DpcRow> = rows.into_values().collect();
    let rate = |filter: &dyn Fn(&DpcRow) -> bool| {
        let (c, t) = rows
            .iter()
            .filter(|r| filter(r))
            .fold((0, 0), |(c, t), r| (c + r.corrected, t + r.total));
        if t == 0 {
            f64::NAN
        } else {
            c as f64 / t as f64
        }
    };
    let isolated_rate = rate(&|r| r.group == DefectGroup::Isolated);
    let all_rate = rate(&|_| true);

    let positions: HashSet<(u32, u32)> = defects.iter().map(|d| (d.x, d.y)).collect();
    let (mut false_positives, mut checked) = (0u64, 0u64);
    for y in region.y..(region.y + region.h).min(sensor.height()) {
        for x in region.x..(region.x + region.w).min(sensor.width()) {
            if positions.contains(&(x, y)) {
                continue;
            }
            let i = y as usize * width + x as usize;
            checked += 1;
            if before[i] & mask != after[i] & mask {
                false_positives += 1;
            }
        }
    }
    if checked == 0 {
        return Err(metric_error(
            "DPC",
            format!("no sample to check in {region:?}"),
        ));
    }
    Ok(DpcTable {
        rows,
        isolated_rate,
        all_rate,
        false_positives,
        checked_samples: checked,
        false_positive_rate: false_positives as f64 / checked as f64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensor::Cfa;

    #[test]
    fn the_table_scores_what_it_is_given() {
        let sensor = SensorDesc::new(
            "t",
            16,
            16,
            Cfa::Grbg,
            10,
            64,
            1023,
            Rect::new(0, 0, 16, 16),
            None,
        )
        .unwrap();
        let defects = [
            Defect {
                x: 4,
                y: 4,
                kind: DefectKind::Hot { offset: 300.0 },
                group: DefectGroup::Isolated,
                group_id: 0,
            },
            Defect {
                x: 10,
                y: 10,
                kind: DefectKind::Dead,
                group: DefectGroup::Isolated,
                group_id: 1,
            },
        ];
        let mut before = vec![164u16; 256];
        before[4 * 16 + 4] = 464;
        before[10 * 16 + 10] = 64;
        let mut after = before.clone();
        after[4 * 16 + 4] = 166; // corrected (σ 2: within 6)
        after[3] = 170; // a false positive
        let table = dpc_truth_table(
            &sensor,
            &defects,
            &before,
            &after,
            |_, _| (164.0, 2.0),
            Rect::new(0, 0, 16, 16),
        )
        .unwrap();
        assert_eq!(table.isolated_rate, 0.5);
        assert_eq!(table.false_positives, 1);
        assert_eq!(table.checked_samples, 254);
        assert!(dpc_truth_table(
            &sensor,
            &[],
            &before,
            &after,
            |_, _| (0.0, 1.0),
            Rect::new(0, 0, 16, 16)
        )
        .is_err());
    }
}
