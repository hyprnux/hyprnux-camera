//! `--save-raw DIR --save-raw-after N [--save-raw-count K]` (development
//! runs only, design 7.2): the capture bytes of the stream's frames
//! N..N+K (the path's frame index, so the 3A has settled; K at most 8) are
//! copied at W1 beside the frame's parameters, the exposure and gain landed
//! at its W2 are added, and once the stream is down each frame is written
//! as `DIR/<sequence>.raw` (the capture buffer's bytes, `frame_bytes` of
//! them) and `DIR/<sequence>.raw.txt` (`key = value` lines: the layout, the
//! frame's `FrameParams`, the landed controls, the frame's noise fit), the
//! files `isp-render --raw` reads. Files are created new (an existing one is
//! refused, nothing overwritten), mode 0600, in a directory created 0700.
//! Without the flag nothing is kept and nothing changes on the path.

use std::fmt::Write as _;
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{self, Write as _};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use hyprnux_camera_stack_capture::kernel::Done;
use hyprnux_camera_stack_isp::{FrameParams, NoiseAtGain, RawLayout};

/// The most frames one stream keeps (16.85 MB each at 16 bits).
pub const MAX_COUNT: u32 = 8;
/// The default first frame: the 3A has settled by then.
pub const DEFAULT_AFTER: u32 = 60;

/// What the command line asked (validated).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawSaveOptions {
    dir: PathBuf,
    after: u32,
    count: u32,
}

impl RawSaveOptions {
    pub fn new(dir: PathBuf, after: u32, count: u32) -> Result<Self, String> {
        if dir.as_os_str().is_empty() {
            return Err("--save-raw needs a directory".into());
        }
        if !(1..=MAX_COUNT).contains(&count) {
            return Err(format!("--save-raw-count {count}: 1 to {MAX_COUNT}"));
        }
        Ok(Self { dir, after, count })
    }
}

/// The three flags as `main` reads them, in any order.
#[derive(Debug, Default)]
pub struct RawSaveFlags {
    dir: Option<PathBuf>,
    after: Option<u32>,
    count: Option<u32>,
}

impl RawSaveFlags {
    /// Takes `arg value` when it is one of the flags: `Ok(false)` when not.
    pub fn take(&mut self, arg: &str, value: &str) -> Result<bool, String> {
        let number = |v: &str| {
            v.parse::<u32>()
                .map_err(|_| format!("{arg} {v:?}: a frame count"))
        };
        match arg {
            "--save-raw" => self.dir = Some(PathBuf::from(value)),
            "--save-raw-after" => self.after = Some(number(value)?),
            "--save-raw-count" => self.count = Some(number(value)?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub fn finish(self) -> Result<Option<RawSaveOptions>, String> {
        match self.dir {
            Some(dir) => RawSaveOptions::new(
                dir,
                self.after.unwrap_or(DEFAULT_AFTER),
                self.count.unwrap_or(1),
            )
            .map(Some),
            None if self.after.is_some() || self.count.is_some() => {
                Err("--save-raw-after and --save-raw-count need --save-raw DIR".into())
            }
            None => Ok(None),
        }
    }
}

/// One kept frame.
struct Kept {
    bytes: Vec<u8>,
    frame_index: u32,
    sequence: u32,
    timestamp_ns: u64,
    params: Option<FrameParams>,
    /// The noise fit the GPU ran it with.
    noise: Option<NoiseAtGain>,
    /// The controls landed at its W2: exposure (ns) and total gain (×1000).
    landed: Option<(u64, u32)>,
}

/// The frames one stream keeps.
pub struct RawSaver {
    options: RawSaveOptions,
    kept: Vec<Kept>,
}

impl RawSaver {
    pub fn new(options: RawSaveOptions) -> Self {
        Self {
            kept: Vec::with_capacity(options.count as usize),
            options,
        }
    }

    /// Whether the frame of path index `frame_index` is to be kept.
    pub fn wants(&self, frame_index: u32) -> bool {
        frame_index >= self.options.after && self.kept.len() < self.options.count as usize
    }

    /// Copies `len` capture bytes, 8 at a time from `load` (the capture
    /// buffer's mapping), for frame `frame_index`.
    pub fn keep(
        &mut self,
        len: usize,
        load: impl Fn(usize) -> Option<u64>,
        done: &Done,
        frame_index: u32,
    ) {
        let mut bytes = Vec::with_capacity(len.div_ceil(8) * 8);
        for at in (0..len).step_by(8) {
            bytes.extend_from_slice(&load(at).unwrap_or(0).to_le_bytes());
        }
        bytes.truncate(len);
        self.kept.push(Kept {
            bytes,
            frame_index,
            sequence: done.sequence,
            timestamp_ns: done.timestamp_ns,
            params: None,
            noise: None,
            landed: None,
        });
    }

    /// The parameters and the noise fit the last kept frame is processed
    /// with.
    pub fn set_params(&mut self, params: &FrameParams, noise: &NoiseAtGain) {
        if let Some(last) = self.kept.last_mut() {
            last.params = Some(*params);
            last.noise = Some(*noise);
        }
    }

    /// The exposure and gain landed for capture sequence `sequence` (W2).
    pub fn landed(&mut self, sequence: u32, exposure_ns: u64, gain_milli: u32) {
        if let Some(kept) = self.kept.iter_mut().find(|k| k.sequence == sequence) {
            kept.landed = Some((exposure_ns, gain_milli));
        }
    }

    /// Writes every kept frame (stream down); one line each on the journal.
    pub fn write(self, raw: &RawLayout) {
        let dir = &self.options.dir;
        if let Err(error) = DirBuilder::new().recursive(true).mode(0o700).create(dir) {
            note!("raw frames: cannot create {}: {error}", dir.display());
            return;
        }
        for kept in &self.kept {
            let path = dir.join(format!("{}.raw", kept.sequence));
            let mut text_path = path.clone().into_os_string();
            text_path.push(".txt");
            let text_path = PathBuf::from(text_path);
            let result = write_new(&path, &kept.bytes)
                .and_then(|()| write_new(&text_path, sidecar(kept, raw).as_bytes()));
            match result {
                Ok(()) => note!(
                    "raw frame {} saved to {}: {} bytes, fnv1a64={:016x}",
                    kept.sequence,
                    path.display(),
                    kept.bytes.len(),
                    fnv1a(&kept.bytes)
                ),
                Err(error) => note!(
                    "raw frame {} not saved to {}: {error}",
                    kept.sequence,
                    path.display()
                ),
            }
        }
    }
}

fn write_new(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file: File = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn list<T: std::fmt::Display>(values: impl IntoIterator<Item = T>) -> String {
    values
        .into_iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// The `key = value` lines beside a frame.
fn sidecar(kept: &Kept, raw: &RawLayout) -> String {
    let mut text = String::new();
    let mut line = |key: &str, value: String| {
        let _ = writeln!(text, "{key} = {value}");
    };
    line("format", "hyprnux-camera-raw/1".into());
    line("sensor", "ov08x40".into());
    line("width", raw.width().to_string());
    line("height", raw.height().to_string());
    line("stride", raw.stride().to_string());
    line("packing", format!("{:?}", raw.packing()).to_lowercase());
    line("bit_depth", raw.bit_depth().to_string());
    line("sample_shift", raw.sample_shift().to_string());
    line("cfa", format!("{:?}", raw.cfa()).to_lowercase());
    line("black", list(raw.black()));
    line("white", raw.white().to_string());
    line("frame_bytes", kept.bytes.len().to_string());
    line("sequence", kept.sequence.to_string());
    line("timestamp_ns", kept.timestamp_ns.to_string());
    line("frame_index", kept.frame_index.to_string());
    if let Some(p) = &kept.params {
        line("white_balance", list(p.white_balance));
        line("digital_gain", p.digital_gain.to_string());
        line("exposure", p.exposure.to_string());
        line("residual_gain", p.residual_gain.to_string());
        line("ccm", list(p.ccm.iter().flatten()));
    }
    match kept.landed {
        Some((exposure_ns, gain_milli)) => {
            line("exposure_ns", exposure_ns.to_string());
            line("gain_milli", gain_milli.to_string());
        }
        None => line("landed", "none (the stream ended before its W2)".into()),
    }
    // The noise model's total gain: the analogue gain times the sensor's
    // held digital gain (2.5 on the OV08X40), not `gain_milli`'s ISP gain.
    if let Some(noise) = &kept.noise {
        line("noise_gain", noise.gain.to_string());
        line("noise_a", noise.a.to_string());
        line("noise_b", noise.b.to_string());
    }
    text
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_isp::{ov08x40, NoiseModel, Packing, OV08X40_DIGITAL_GAIN};

    /// `HYPRNUX_CAMERA_TEST_RUN_DIR`, else the target directory's `tmp`.
    fn run_dir() -> PathBuf {
        std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                std::env::var_os("CARGO_TARGET_DIR")
                    .map_or_else(
                        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target"),
                        PathBuf::from,
                    )
                    .join("tmp")
            })
    }

    fn done(sequence: u32) -> Done {
        Done {
            index: 0,
            flags: 0,
            bytesused: 0,
            sequence,
            timestamp_ns: 1_000 + u64::from(sequence),
        }
    }

    #[test]
    fn the_flags_are_checked() {
        let mut flags = RawSaveFlags::default();
        assert!(!flags.take("--check-exact", "x").unwrap());
        assert!(flags.take("--save-raw-after", "3").unwrap());
        assert!(flags.take("--save-raw-after", "x").is_err());
        let orphan = RawSaveFlags {
            after: Some(3),
            ..RawSaveFlags::default()
        };
        assert!(orphan.finish().is_err());
        assert_eq!(RawSaveFlags::default().finish().unwrap(), None);
        flags.take("--save-raw", "d").unwrap();
        let options = flags.finish().unwrap().unwrap();
        assert_eq!((options.after, options.count), (3, 1));
        assert!(RawSaveOptions::new("d".into(), 0, 0).is_err());
        assert!(RawSaveOptions::new("d".into(), 0, MAX_COUNT + 1).is_err());
        assert!(RawSaveOptions::new(PathBuf::new(), 0, 1).is_err());
    }

    /// The bytes kept are the bytes loaded (an odd length too), only frames
    /// after..after+count are kept, the files are written new with mode
    /// 0600 in a 0700 directory, and a second write is refused.
    #[test]
    fn kept_bytes_are_written_once_with_their_sidecar() {
        use std::os::unix::fs::PermissionsExt;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = run_dir().join(format!("raw-save-{}-{stamp}", std::process::id()));
        let source: Vec<u8> = (0..1001u32).map(|i| (i * 7 + i / 3) as u8).collect();
        let load = |at: usize| {
            let mut word = [0u8; 8];
            let end = (at + 8).min(source.len());
            word[..end - at].copy_from_slice(&source[at..end]);
            Some(u64::from_le_bytes(word))
        };
        let mut saver = RawSaver::new(RawSaveOptions::new(dir.clone(), 2, 2).unwrap());
        let mut kept = Vec::new();
        // Analogue 15.5 / 1.5 on the first kept frame, 1 on the second.
        let model = NoiseModel::ov08x40();
        let noises = [
            model.for_gain(15.5 / 1.5 * OV08X40_DIGITAL_GAIN),
            model.for_gain(OV08X40_DIGITAL_GAIN),
        ];
        for index in 0..6u32 {
            if saver.wants(index) {
                saver.keep(source.len(), load, &done(100 + index), index);
                saver.set_params(
                    &FrameParams {
                        digital_gain: 1.5,
                        ..FrameParams::default()
                    },
                    &noises[kept.len()],
                );
                kept.push(index);
            }
        }
        assert_eq!(kept, [2, 3]);
        saver.landed(102, 33_000_000, 15_500);
        let raw = ov08x40(Packing::Csi2Raw10, 4820).unwrap();
        saver.write(&raw);
        let file = dir.join("102.raw");
        assert_eq!(std::fs::read(&file).unwrap(), source);
        assert_eq!(std::fs::read(dir.join("103.raw")).unwrap(), source);
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&file), 0o600);
        assert_eq!(mode(&dir), 0o700);
        let text = std::fs::read_to_string(dir.join("102.raw.txt")).unwrap();
        for want in [
            "stride = 4820",
            "packing = csi2raw10",
            "sequence = 102",
            "frame_index = 2",
            "digital_gain = 1.5",
            "white_balance = 1, 1, 1, 1",
            "ccm = 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0",
            "exposure_ns = 33000000",
            "gain_milli = 15500",
        ] {
            assert!(text.lines().any(|l| l == want), "{want} in {text}");
        }
        let gain = format!("noise_gain = {}", noises[0].gain);
        assert!(text.lines().any(|l| l == gain), "{gain} in {text}");
        let other = std::fs::read_to_string(dir.join("103.raw.txt")).unwrap();
        assert!(other.contains("landed = none"), "{other}");
        assert!(other.lines().any(|l| l == "noise_gain = 2.5"), "{other}");
        // Written again: refused, the first file unchanged.
        let mut again = RawSaver::new(RawSaveOptions::new(dir.clone(), 0, 1).unwrap());
        again.keep(3, |_| Some(0), &done(102), 0);
        again.write(&raw);
        assert_eq!(std::fs::read(&file).unwrap(), source);
    }
}
