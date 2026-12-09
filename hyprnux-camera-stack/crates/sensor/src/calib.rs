//! A camera module's calibration (design §4, "AWB", "Shading and CCM" and
//! "Data from validated YAML"): `<sensor>.<module>.calib.yaml`, one per
//! machine model, selected by the daemon.
//!
//! - `locus`: the camera's white, R/G and B/G of a grey, at each calibration
//!   illuminant, in mired; between and beyond the points the white moves
//!   linearly in mired on log ratios;
//! - `ccm`: one matrix per illuminant, WB-balanced camera RGB to linear
//!   BT.709, rows summing to 1;
//! - `lsc`: one gain grid per illuminant and Bayer channel, 33 × 19 nodes
//!   (32 × 18 cells) over the mode frame, gains in [1, 4].
//!
//! The file is validated whole while it is read, so a refusal carries the
//! field's path and line; [`Calibration`] has no other constructor than
//! [`Calibration::from_yaml`]. Without a file the loops run uncalibrated
//! (the `-aaa` crate's neutral values).

use std::path::Path;

use serde::{Deserialize, Deserializer};

use crate::de::{checked_seq, ViaF64, ViaStr};
use crate::description::DataError;
use crate::units::{Name, RangeError};

/// Lens-shading grid nodes on each axis: 32 × 18 cells.
pub const LSC_NODES_X: usize = 33;
pub const LSC_NODES_Y: usize = 19;
pub const LSC_NODES: usize = LSC_NODES_X * LSC_NODES_Y;

fn check(what: &'static str, value: f64, min: f64, max: f64) -> Result<f64, RangeError> {
    // NaN fails both comparisons.
    if value >= min && value <= max {
        Ok(value)
    } else {
        Err(RangeError {
            what,
            value,
            min,
            max,
        })
    }
}

/// A colour temperature in mired (10⁶ / K): 100..=700, 10 000 K to
/// 1 429 K.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Mired(f64);

impl Mired {
    pub fn new(mired: f64) -> Result<Mired, RangeError> {
        check("mired", mired, 100.0, 700.0).map(Mired)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

impl<'de> Deserialize<'de> for Mired {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Mired, D::Error> {
        d.deserialize_f64(ViaF64(Mired::new))
    }
}

/// R/G or B/G of a grey in camera RGB: 0.05..=20.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct ChromaRatio(f64);

impl ChromaRatio {
    pub fn new(ratio: f64) -> Result<ChromaRatio, RangeError> {
        check("chroma ratio", ratio, 0.05, 20.0).map(ChromaRatio)
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

impl<'de> Deserialize<'de> for ChromaRatio {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<ChromaRatio, D::Error> {
        d.deserialize_f64(ViaF64(ChromaRatio::new))
    }
}

/// A colour-matrix coefficient: −8..=8.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
struct Coefficient(f64);

impl<'de> Deserialize<'de> for Coefficient {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Coefficient, D::Error> {
        d.deserialize_f64(ViaF64(|v| {
            check("matrix coefficient", v, -8.0, 8.0).map(Coefficient)
        }))
    }
}

/// A lens-shading gain: 1..=4 (the 3A decision's [1, 8] narrowed so the
/// combined S2 gain stays ≤ 4.20).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
struct LscGain(f64);

impl<'de> Deserialize<'de> for LscGain {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<LscGain, D::Error> {
        d.deserialize_f64(ViaF64(|v| check("shading gain", v, 1.0, 4.0).map(LscGain)))
    }
}

/// How far a CCM row's sum may be from 1.
pub const ROW_SUM_TOLERANCE: f64 = 1e-3;

/// A colour matrix, row-major, each row summing to 1 (a grey stays grey).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ccm([[f64; 3]; 3]);

impl Ccm {
    pub const IDENTITY: Ccm = Ccm([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

    pub const fn rows(&self) -> [[f64; 3]; 3] {
        self.0
    }
}

impl TryFrom<Vec<[Coefficient; 3]>> for Ccm {
    type Error = String;
    fn try_from(rows: Vec<[Coefficient; 3]>) -> Result<Ccm, String> {
        let rows: [[Coefficient; 3]; 3] = rows
            .try_into()
            .map_err(|r: Vec<_>| format!("a matrix has 3 rows, not {}", r.len()))?;
        let m = rows.map(|row| row.map(|c| c.0));
        for (i, row) in m.iter().enumerate() {
            let sum: f64 = row.iter().sum();
            if (sum - 1.0).abs() > ROW_SUM_TOLERANCE {
                return Err(format!("row {i} sums to {sum}, not 1"));
            }
        }
        Ok(Ccm(m))
    }
}

impl<'de> Deserialize<'de> for Ccm {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Ccm, D::Error> {
        checked_seq::<D, [Coefficient; 3], Ccm>(d)
    }
}

/// One channel's shading gains, row-major over the 33 × 19 nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct LscPlane(Vec<f64>);

impl LscPlane {
    pub fn gains(&self) -> &[f64] {
        &self.0
    }
}

impl TryFrom<Vec<LscGain>> for LscPlane {
    type Error = String;
    fn try_from(gains: Vec<LscGain>) -> Result<LscPlane, String> {
        if gains.len() != LSC_NODES {
            return Err(format!(
                "a grid has {LSC_NODES} nodes ({LSC_NODES_X} x {LSC_NODES_Y}), not {}",
                gains.len()
            ));
        }
        Ok(LscPlane(gains.into_iter().map(|g| g.0).collect()))
    }
}

impl<'de> Deserialize<'de> for LscPlane {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<LscPlane, D::Error> {
        checked_seq::<D, LscGain, LscPlane>(d)
    }
}

/// An entry of a table indexed by illuminant.
pub trait AtMired {
    fn mired(&self) -> Mired;
}

/// A table by illuminant: at least `MIN` entries, mireds strictly
/// ascending.
#[derive(Debug, Clone, PartialEq)]
pub struct ByMired<T, const MIN: usize>(Vec<T>);

impl<T, const MIN: usize> ByMired<T, MIN> {
    pub fn entries(&self) -> &[T] {
        &self.0
    }
}

impl<T: AtMired, const MIN: usize> TryFrom<Vec<T>> for ByMired<T, MIN> {
    type Error = String;
    fn try_from(entries: Vec<T>) -> Result<Self, String> {
        if entries.len() < MIN {
            return Err(format!("at least {MIN} illuminants, not {}", entries.len()));
        }
        if let Some(w) = entries
            .windows(2)
            .find(|w| w[0].mired().get() >= w[1].mired().get())
        {
            return Err(format!(
                "mireds must ascend: {} then {}",
                w[0].mired().get(),
                w[1].mired().get()
            ));
        }
        Ok(ByMired(entries))
    }
}

impl<'de, T: Deserialize<'de> + AtMired, const MIN: usize> Deserialize<'de> for ByMired<T, MIN> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        checked_seq::<D, T, ByMired<T, MIN>>(d)
    }
}

/// The camera's white under one illuminant.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocusPoint {
    pub mired: Mired,
    /// R/G of a grey.
    pub r: ChromaRatio,
    /// B/G of a grey.
    pub b: ChromaRatio,
}

impl AtMired for LocusPoint {
    fn mired(&self) -> Mired {
        self.mired
    }
}

/// The camera's white locus: at least 2 points.
#[derive(Debug, Clone, PartialEq)]
pub struct Locus(ByMired<LocusPoint, 2>);

impl<'de> Deserialize<'de> for Locus {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Locus, D::Error> {
        ByMired::deserialize(d).map(Locus)
    }
}

impl TryFrom<Vec<LocusPoint>> for Locus {
    type Error = String;
    fn try_from(points: Vec<LocusPoint>) -> Result<Locus, String> {
        ByMired::try_from(points).map(Locus)
    }
}

impl Locus {
    pub fn points(&self) -> &[LocusPoint] {
        self.0.entries()
    }

    /// The segment that holds `mired` (the end ones extend beyond), as
    /// its two points and the position on it (outside [0, 1] beyond).
    fn segment(&self, mired: f64) -> (LocusPoint, LocusPoint, f64) {
        let p = self.points();
        let i = p
            .iter()
            .skip(1)
            .position(|q| mired <= q.mired.get())
            .unwrap_or(p.len() - 2);
        let (a, b) = (p[i], p[i + 1]);
        (
            a,
            b,
            (mired - a.mired.get()) / (b.mired.get() - a.mired.get()),
        )
    }

    /// The camera's white at `mired` and `tint` (log-chroma units across
    /// the locus, positive to its left going up in mired), as
    /// (ln R/G, ln B/G).
    pub fn log_white(&self, mired: f64, tint: f64) -> [f64; 2] {
        let (a, b, t) = self.segment(mired);
        let la = [a.r.get().ln(), a.b.get().ln()];
        let lb = [b.r.get().ln(), b.b.get().ln()];
        let d = [lb[0] - la[0], lb[1] - la[1]];
        let n = d[0].hypot(d[1]).max(f64::MIN_POSITIVE);
        [
            la[0] + t * d[0] - tint * d[1] / n,
            la[1] + t * d[1] + tint * d[0] / n,
        ]
    }
}

/// One illuminant's colour matrix.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CcmEntry {
    pub mired: Mired,
    pub m: Ccm,
}

impl AtMired for CcmEntry {
    fn mired(&self) -> Mired {
        self.mired
    }
}

/// One illuminant's shading grids, per Bayer channel.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LscEntry {
    pub mired: Mired,
    pub r: LscPlane,
    pub gr: LscPlane,
    pub gb: LscPlane,
    pub b: LscPlane,
}

impl LscEntry {
    /// The planes in statistics order (R, Gr, Gb, B).
    pub fn planes(&self) -> [&LscPlane; 4] {
        [&self.r, &self.gr, &self.gb, &self.b]
    }
}

impl AtMired for LscEntry {
    fn mired(&self) -> Mired {
        self.mired
    }
}

/// Where a calibration comes from: 1 to 1024 characters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provenance(String);

impl Provenance {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for Provenance {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Provenance, D::Error> {
        d.deserialize_str(ViaStr(|s: &str| {
            if (1..=1024).contains(&s.chars().count()) {
                Ok(Provenance(s.to_owned()))
            } else {
                Err("provenance is 1 to 1024 characters")
            }
        }))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
enum CalibSchema {
    #[serde(rename = "hyprnux-camera-calib/1")]
    V1,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    sensor: Name,
    module: Name,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCalibration {
    // Checked by its type, then dropped.
    #[serde(rename = "schema")]
    _schema: CalibSchema,
    calibration: Header,
    provenance: Provenance,
    locus: Locus,
    ccm: ByMired<CcmEntry, 1>,
    lsc: ByMired<LscEntry, 1>,
}

/// A module's calibration, as its validated file gives it.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    sensor: Name,
    module: Name,
    provenance: Provenance,
    locus: Locus,
    ccm: ByMired<CcmEntry, 1>,
    lsc: ByMired<LscEntry, 1>,
}

impl Calibration {
    /// Reads and validates a calibration file whole. `file` names it in
    /// errors and must be `<sensor>.<module>.calib.yaml`.
    pub fn from_yaml(file: &Path, bytes: &[u8]) -> Result<Calibration, DataError> {
        let raw: RawCalibration =
            serde_yaml::from_slice(bytes).map_err(|source| DataError::Yaml {
                file: file.to_owned(),
                source,
            })?;
        let want = format!(
            "{}.{}.calib.yaml",
            raw.calibration.sensor, raw.calibration.module
        );
        if file.file_name().and_then(|n| n.to_str()) != Some(want.as_str()) {
            return Err(DataError::check(
                file,
                bytes,
                "calibration",
                format!("the file must be named {want}"),
            ));
        }
        Ok(Calibration {
            sensor: raw.calibration.sensor,
            module: raw.calibration.module,
            provenance: raw.provenance,
            locus: raw.locus,
            ccm: raw.ccm,
            lsc: raw.lsc,
        })
    }

    pub fn sensor(&self) -> &Name {
        &self.sensor
    }

    pub fn module(&self) -> &Name {
        &self.module
    }

    pub fn provenance(&self) -> &Provenance {
        &self.provenance
    }

    pub fn locus(&self) -> &Locus {
        &self.locus
    }

    pub fn ccm(&self) -> &[CcmEntry] {
        self.ccm.entries()
    }

    pub fn lsc(&self) -> &[LscEntry] {
        self.lsc.entries()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn locus() -> Locus {
        let p = |m: f64, r: f64, b: f64| LocusPoint {
            mired: Mired::new(m).unwrap_or_else(|e| panic!("{e}")),
            r: ChromaRatio::new(r).unwrap_or_else(|e| panic!("{e}")),
            b: ChromaRatio::new(b).unwrap_or_else(|e| panic!("{e}")),
        };
        Locus::try_from(vec![p(154.0, 0.48, 0.72), p(351.0, 0.78, 0.38)])
            .unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn the_locus_interpolates_on_log_ratios_and_extends() {
        let l = locus();
        let w = l.log_white(154.0, 0.0);
        assert!((w[0] - 0.48f64.ln()).abs() < 1e-12 && (w[1] - 0.72f64.ln()).abs() < 1e-12);
        let mid = l.log_white(252.5, 0.0);
        assert!((mid[0] - 0.5 * (0.48f64.ln() + 0.78f64.ln())).abs() < 1e-12);
        // Beyond the last point the segment extends.
        let far = l.log_white(450.0, 0.0);
        assert!(far[0] > 0.78f64.ln() && far[1] < 0.38f64.ln());
        // A tint moves across the locus by its length, whatever the mired.
        let t = l.log_white(252.5, 0.04);
        let d = (t[0] - mid[0]).hypot(t[1] - mid[1]);
        assert!((d - 0.04).abs() < 1e-12);
    }

    #[test]
    fn a_matrix_keeps_grey() {
        let c = |v: f64| Coefficient(v);
        let ok = vec![
            [c(1.5), c(-0.3), c(-0.2)],
            [c(-0.2), c(1.4), c(-0.2)],
            [c(0.0), c(-0.5), c(1.5)],
        ];
        assert!(Ccm::try_from(ok).is_ok());
        let bad = vec![
            [c(1.5), c(-0.3), c(-0.1)],
            [c(-0.2), c(1.4), c(-0.2)],
            [c(0.0), c(-0.5), c(1.5)],
        ];
        assert!(Ccm::try_from(bad).is_err());
        assert!(Ccm::try_from(vec![[c(1.0), c(0.0), c(0.0)]]).is_err());
    }
}
