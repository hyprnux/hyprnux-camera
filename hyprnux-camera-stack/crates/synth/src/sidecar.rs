//! Frame files and their JSON ground truth.
//!
//! [`write_frame`] writes, next to each other, the packed raw frame, the truth
//! planes (raw little-endian files), a corruption bitmap for the heavily
//! corrupted frame, and the sidecar: the scene, the seed, the gain, K, the
//! motif and phase tables, the correlation fit, the defect list with kinds,
//! the corrupted samples, the AE metadata and the names and formats of the
//! files. Every file is created new; an existing file is refused, never
//! overwritten.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::corrupt::CorruptTruth;
use crate::defects::Defect;
use crate::error::{invalid, SynthError};
use crate::generate::{Frame, Generator, GeneratorFacts};
use crate::packing::{Padding, RawLayout};
use crate::scene::{ExposureMeta, Scene};
use crate::sensor::SensorDesc;

/// The sidecar format's version.
pub const SIDECAR_VERSION: u32 = 1;

/// A raw frame file.
#[derive(Debug, Clone, Serialize)]
pub struct RawEntry {
    pub file: String,
    pub layout: RawLayout,
    /// "zero" or "seeded garbage".
    pub padding: &'static str,
}

/// A truth plane file.
#[derive(Debug, Clone, Serialize)]
pub struct PlaneEntry {
    pub name: &'static str,
    /// "f32le": IEEE 754 binary32, little-endian, row by row, no padding.
    pub format: &'static str,
    pub width: usize,
    pub height: usize,
    pub stride_bytes: usize,
    pub file: String,
    pub meaning: &'static str,
}

/// A bitmap file: one bit per sample, row by row, bit i of byte j is sample
/// 8j + i.
#[derive(Debug, Clone, Serialize)]
pub struct BitmapEntry {
    pub file: String,
    pub bits: usize,
    pub set: u64,
    pub meaning: &'static str,
}

/// The ground truth of one frame.
#[derive(Debug, Clone, Serialize)]
pub struct Sidecar<'a> {
    pub version: u32,
    pub sensor: &'a SensorDesc,
    pub scene: &'a Scene,
    pub seed: u64,
    pub frame: u64,
    pub generator: GeneratorFacts<'a>,
    pub exposure: ExposureMeta,
    pub defects: &'a [Defect],
    pub corrupt: Option<&'a CorruptTruth>,
    pub raw: Option<RawEntry>,
    pub truth_planes: Vec<PlaneEntry>,
    pub corrupt_bitmap: Option<BitmapEntry>,
}

/// What to write besides the sidecar.
#[derive(Debug, Clone, Copy)]
pub struct WriteOptions {
    pub raw: Option<(RawLayout, Padding)>,
    pub truth: bool,
}

/// One frame's files, in memory: (file name, bytes), the sidecar last.
pub fn frame_files(
    stem: &str,
    generator: &Generator,
    frame: &Frame,
    options: WriteOptions,
) -> Result<Vec<(String, Vec<u8>)>, SynthError> {
    if stem.is_empty() || stem.contains('/') {
        return Err(invalid("file stem", format!("{stem:?}")));
    }
    let sensor = generator.sensor();
    let mut files = Vec::new();

    let raw = match options.raw {
        Some((layout, padding)) => {
            let file = format!("{stem}.raw");
            files.push((file.clone(), layout.pack(&frame.samples, padding)?));
            Some(RawEntry {
                file,
                layout,
                padding: match padding {
                    Padding::Zero => "zero",
                    Padding::Seeded { .. } => "seeded garbage",
                },
            })
        }
        None => None,
    };

    let mut truth_planes = Vec::new();
    if options.truth {
        let file = format!("{stem}.signal.f32");
        let bytes: Vec<u8> = frame.signal.iter().flat_map(|v| v.to_le_bytes()).collect();
        files.push((file.clone(), bytes));
        truth_planes.push(PlaneEntry {
            name: "signal",
            format: "f32le",
            width: sensor.width() as usize,
            height: sensor.height() as usize,
            stride_bytes: sensor.width() as usize * 4,
            file,
            meaning: "each sample's light in DN above black, before the motif, noise, \
                      defects and clipping; the expected raw value is black + motif(phase) × signal",
        });
    }

    let corrupt_bitmap = match &frame.corrupt {
        Some(truth) if truth.heavy_fraction.is_some() => {
            let file = format!("{stem}.corrupt.bits");
            let mask = !((1u32 << sensor.bits()) - 1) as u16;
            let mut bytes = vec![0u8; frame.samples.len().div_ceil(8)];
            for (i, &sample) in frame.samples.iter().enumerate() {
                if sample & mask != 0 {
                    bytes[i / 8] |= 1 << (i % 8);
                }
            }
            files.push((file.clone(), bytes));
            Some(BitmapEntry {
                file,
                bits: frame.samples.len(),
                set: truth.total,
                meaning: "every sample of this frame with a bit above the sensor's depth",
            })
        }
        _ => None,
    };

    let sidecar = Sidecar {
        version: SIDECAR_VERSION,
        sensor,
        scene: generator.scene(),
        seed: generator.seed(),
        frame: frame.index,
        generator: generator.facts(),
        exposure: frame.exposure,
        defects: generator.defects().map_or(&[], |map| map.defects()),
        corrupt: frame.corrupt.as_ref(),
        raw,
        truth_planes,
        corrupt_bitmap,
    };
    let mut json = serde_json::to_vec_pretty(&sidecar)?;
    json.push(b'\n');
    files.push((format!("{stem}.json"), json));
    Ok(files)
}

/// Writes `frame`'s files into `dir` under `stem` and returns their paths,
/// the sidecar last. Nothing is written if any of them exists already, and
/// each file is created new, so none is ever overwritten.
pub fn write_frame(
    dir: &Path,
    stem: &str,
    generator: &Generator,
    frame: &Frame,
    options: WriteOptions,
) -> Result<Vec<PathBuf>, SynthError> {
    let files = frame_files(stem, generator, frame, options)?;
    for (name, _) in &files {
        let path = dir.join(name);
        if path.exists() {
            return Err(invalid(
                "output",
                format!("{} exists already", path.display()),
            ));
        }
    }
    let mut written = Vec::with_capacity(files.len());
    for (name, bytes) in files {
        let path = dir.join(name);
        let result = File::create_new(&path).and_then(|file| {
            let mut out = BufWriter::new(file);
            out.write_all(&bytes)?;
            out.flush()
        });
        result.map_err(|source| SynthError::Write {
            path: path.clone(),
            source,
        })?;
        written.push(path);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corrupt::{CorruptPlan, HeavyCorruption};
    use crate::defects::DefectPlan;
    use crate::packing::Packing;
    use crate::scene::Content;
    use crate::sensor::{Cfa, Rect};

    #[test]
    fn sidecars_hold_the_truth() {
        let sensor = SensorDesc::new(
            "crop",
            128,
            64,
            Cfa::Grbg,
            10,
            64,
            1023,
            Rect::new(2, 0, 124, 64),
            Some([0, 0]),
        )
        .unwrap();
        let mut scene = Scene::new("flat", Content::Flat { level: 55.0 }).unwrap();
        scene.effects.defects = Some(DefectPlan {
            isolated: 10,
            couplets: 1,
            clusters: 1,
            hot_share: 0.6,
            dead_share: 0.2,
        });
        scene.effects.corrupt = Some(CorruptPlan {
            scattered: 5,
            line: None,
            heavy: Some(HeavyCorruption {
                frame: 0,
                fraction: 0.05,
            }),
        });
        let generator = Generator::new(sensor.clone(), scene, 3).unwrap();
        let frame = generator.frame(0).unwrap();
        let layout = RawLayout::new(&sensor, Packing::Unpacked16, 256).unwrap();
        let options = WriteOptions {
            raw: Some((layout, Padding::Seeded { seed: 3, frame: 0 })),
            truth: true,
        };
        let files = frame_files("f0", &generator, &frame, options).unwrap();
        let names: Vec<&str> = files.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            ["f0.raw", "f0.signal.f32", "f0.corrupt.bits", "f0.json"]
        );
        let json: serde_json::Value = serde_json::from_slice(&files[3].1).unwrap();
        assert_eq!(json["frame"], 0);
        assert_eq!(json["defects"].as_array().unwrap().len(), 10 + 2 + 4);
        assert_eq!(json["corrupt"]["scattered"].as_array().unwrap().len(), 5);
        assert_eq!(json["truth_planes"][0]["format"], "f32le");
        assert_eq!(json["generator"]["noise"]["k"][1], 2.93);
        assert_eq!(layout.unpack(&files[0].1).unwrap(), frame.samples);
        let bits: u32 = files[2].1.iter().map(|b| b.count_ones()).sum();
        assert_eq!(u64::from(bits), frame.corrupt.as_ref().unwrap().total);
        assert!(frame_files("a/b", &generator, &frame, options).is_err());
    }
}
