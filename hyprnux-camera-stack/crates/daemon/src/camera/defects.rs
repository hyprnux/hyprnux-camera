//! The defect map's life (service specification 2.7).
//!
//! - **Load at start**: `defects/ov08x40-3856x2176.txt` under the state
//!   directory. The first line is `hyprnux-camera-defects/1 ov08x40
//!   3856x2176`, then one `x y kind` per line, x < 3856, y < 2176, kind
//!   0..=3, no duplicates, at most 65536 lines. The file is checked whole: a
//!   wrong file is refused and logged, and the map starts empty. An empty map
//!   still counts as a map.
//! - **Learn**: each frame's dynamic defect list feeds a candidate table of
//!   [`CANDIDATES`] entries (allocated at start). The dynamic test covers one
//!   of [`DPC_BANDS`] row bands per frame, so a frame's band turn is its
//!   index / 32. A candidate seen on [`TURNS`] consecutive turns of its band
//!   is promoted (so at least 256 frames). When the table is full, the
//!   weakest candidate (fewest turns, then the oldest) leaves, counted.
//! - **Write**: a promotion marks the map dirty; the daemon writes it to the
//!   GPU at W2, when no frame is pending, after the frame's FrameReady and
//!   its control write.
//! - **Save** at stream stop, mode 0600, through a temporary file renamed
//!   over the old one. There is no demotion at step 4.

use std::fmt::Write as _;
use std::io::Write as _;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use hyprnux_camera_stack_isp::cpu::DefectList;
use hyprnux_camera_stack_isp::params::DPC_BANDS;
use hyprnux_camera_stack_isp::{DefectMap, GpuDefects};

/// Candidates kept at most.
pub const CANDIDATES: usize = 4096;
/// Consecutive band turns that promote a candidate.
pub const TURNS: u8 = 8;
/// Lines of a defects file at most.
pub const MAX_LINES: usize = 65536;
/// The file's first line.
const HEADER: &str = "hyprnux-camera-defects/1";

#[derive(Debug, Clone, Copy)]
struct Candidate {
    x: u32,
    y: u32,
    kind: u32,
    /// The band turn it was seen on last, and in how many in a row.
    turn: u32,
    seen: u8,
    /// The frame it entered the table (the oldest leaves first).
    since: u32,
}

/// What the map counted over a stream.
#[derive(Debug, Clone, Copy, Default)]
pub struct DefectCounters {
    pub detections: u64,
    pub promoted: u64,
    /// Candidates the full table pushed out.
    pub evicted: u64,
    /// GPU writes of the map.
    pub writes: u64,
    /// Those writes made after the frame's FrameReady send and, when a
    /// control batch was due, after its control write.
    pub writes_after_controls: u64,
    /// The frame of the last promotion.
    pub last_promotion: Option<u32>,
}

/// The defect map of one sensor mode.
pub struct Defects {
    sensor: String,
    width: u32,
    height: u32,
    map: DefectMap,
    /// The map's pixels with their kind, in promotion order.
    list: Vec<(u32, u32, u32)>,
    candidates: Vec<Candidate>,
    dirty: bool,
    path: Option<PathBuf>,
    counters: DefectCounters,
    /// This stream's promotions: the pixel and its frame.
    promotions: Vec<(u32, u32, u32)>,
}

impl Defects {
    /// The map of `sensor`'s `width`x`height` mode, loaded from
    /// `state_dir` when a file is there; a wrong file is refused (logged)
    /// and the map starts empty.
    pub fn load(state_dir: Option<&Path>, sensor: &str, width: u32, height: u32) -> Self {
        let path = state_dir.map(|dir| {
            dir.join("defects")
                .join(format!("{sensor}-{width}x{height}.txt"))
        });
        let mut defects = Self {
            sensor: sensor.to_owned(),
            width,
            height,
            map: DefectMap::new(width, height),
            list: Vec::new(),
            candidates: Vec::with_capacity(CANDIDATES),
            dirty: false,
            path,
            counters: DefectCounters::default(),
            promotions: Vec::new(),
        };
        let Some(path) = defects.path.clone() else {
            note!("defect map: no state directory; the map starts empty and is not saved");
            return defects;
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => match parse(&text, sensor, width, height) {
                Ok(list) => {
                    for &(x, y, _) in &list {
                        // In range: parse checked every pixel.
                        let _ = defects.map.set(x, y);
                    }
                    defects.list = list;
                    note!(
                        "defect map loaded from {}: {} pixels, fnv1a64={:016x}",
                        path.display(),
                        defects.list.len(),
                        defects.checksum()
                    );
                }
                Err(why) => note!(
                    "defect map {} refused ({why}); the map starts empty: 0 pixels, fnv1a64={:016x}",
                    path.display(),
                    defects.checksum()
                ),
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => note!(
                "defect map {} not found; the map starts empty",
                path.display()
            ),
            Err(error) => note!(
                "defect map {} not read ({error}); the map starts empty",
                path.display()
            ),
        }
        defects
    }

    /// The map as loaded or learnt so far.
    pub const fn map(&self) -> &DefectMap {
        &self.map
    }

    pub const fn counters(&self) -> DefectCounters {
        self.counters
    }

    /// The frame pixel (`x`, `y`) was promoted on in this stream.
    pub fn promoted_at(&self, x: u32, y: u32) -> Option<u32> {
        self.promotions
            .iter()
            .find(|p| p.0 == x && p.1 == y)
            .map(|p| p.2)
    }

    pub fn len(&self) -> usize {
        self.list.len()
    }

    /// FNV-1a over the saved form's lines (sorted), the header excluded.
    pub fn checksum(&self) -> u64 {
        let mut sorted = self.list.clone();
        sorted.sort_unstable();
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for (x, y, kind) in sorted {
            for word in [x, y, kind] {
                for byte in word.to_le_bytes() {
                    hash ^= u64::from(byte);
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
        hash
    }

    /// One frame's dynamic list (frame `frame_index`, its band turn
    /// `frame_index / DPC_BANDS`).
    pub fn learn(&mut self, frame_index: u32, found: &GpuDefects) {
        let turn = frame_index / DPC_BANDS;
        for &entry in &found.entries {
            let (x, y, kind) = DefectList::decode(entry);
            if x >= self.width || y >= self.height || self.map.get(x, y) {
                continue;
            }
            self.counters.detections += 1;
            match self.candidates.iter().position(|c| c.x == x && c.y == y) {
                Some(at) => {
                    let candidate = &mut self.candidates[at];
                    if candidate.turn == turn {
                        continue;
                    }
                    candidate.seen = if candidate.turn + 1 == turn {
                        candidate.seen.saturating_add(1)
                    } else {
                        1
                    };
                    candidate.turn = turn;
                    candidate.kind = kind;
                    if candidate.seen >= TURNS {
                        self.candidates.swap_remove(at);
                        if self.map.set(x, y).is_ok() && self.list.len() < MAX_LINES {
                            self.list.push((x, y, kind));
                            self.dirty = true;
                            self.counters.promoted += 1;
                            self.counters.last_promotion = Some(frame_index);
                            self.promotions.push((x, y, frame_index));
                        }
                    }
                }
                None => {
                    if self.candidates.len() == CANDIDATES {
                        let weakest = self
                            .candidates
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, c)| (c.seen, c.since))
                            .map(|(at, _)| at);
                        if let Some(at) = weakest {
                            self.candidates.swap_remove(at);
                            self.counters.evicted += 1;
                        }
                    }
                    self.candidates.push(Candidate {
                        x,
                        y,
                        kind,
                        turn,
                        seen: 1,
                        since: frame_index,
                    });
                }
            }
        }
    }

    /// The map to write to the GPU when a promotion changed it.
    pub fn take_dirty(&mut self) -> Option<&DefectMap> {
        if !self.dirty {
            return None;
        }
        self.dirty = false;
        self.counters.writes += 1;
        Some(&self.map)
    }

    /// The write `take_dirty` just handed out ran after the frame's
    /// FrameReady send and its control write; publish() says so itself.
    pub fn wrote_after_controls(&mut self) {
        self.counters.writes_after_controls += 1;
    }

    /// Saves the map (mode 0600, the directory 0700): a temporary file
    /// renamed over the old one. `Ok(None)` without a state directory.
    pub fn save(&self) -> Result<Option<PathBuf>, String> {
        let Some(path) = &self.path else {
            return Ok(None);
        };
        let dir = path.parent().ok_or("no parent directory")?;
        std::fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut sorted = self.list.clone();
        sorted.sort_unstable();
        let mut text = format!("{HEADER} {} {}x{}\n", self.sensor, self.width, self.height);
        for (x, y, kind) in sorted {
            let _ = writeln!(text, "{x} {y} {kind}");
        }
        let temporary = path.with_extension("txt.new");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&temporary)
            .map_err(|e| format!("{}: {e}", temporary.display()))?;
        file.write_all(text.as_bytes())
            .and_then(|()| file.sync_all())
            .map_err(|e| format!("{}: {e}", temporary.display()))?;
        std::fs::rename(&temporary, path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Some(path.clone()))
    }
}

/// A defects file checked whole.
fn parse(
    text: &str,
    sensor: &str,
    width: u32,
    height: u32,
) -> Result<Vec<(u32, u32, u32)>, String> {
    let mut lines = text.lines();
    let header = format!("{HEADER} {sensor} {width}x{height}");
    match lines.next() {
        Some(first) if first == header => {}
        Some(first) => return Err(format!("first line {first:?}, not {header:?}")),
        None => return Err("empty file".into()),
    }
    let mut list = Vec::new();
    let mut seen = DefectMap::new(width, height);
    for (number, line) in lines.enumerate() {
        let number = number + 2;
        if list.len() == MAX_LINES {
            return Err(format!("more than {MAX_LINES} pixels"));
        }
        let fields: Vec<&str> = line.split(' ').collect();
        let [x, y, kind] = fields.as_slice() else {
            return Err(format!("line {number}: not \"x y kind\""));
        };
        let value = |field: &str| {
            field
                .parse::<u32>()
                .map_err(|_| format!("line {number}: {field:?} is not a number"))
        };
        let (x, y, kind) = (value(x)?, value(y)?, value(kind)?);
        if x >= width || y >= height {
            return Err(format!(
                "line {number}: pixel {x},{y} outside {width}x{height}"
            ));
        }
        if kind > 3 {
            return Err(format!("line {number}: kind {kind} outside 0..=3"));
        }
        if seen.get(x, y) {
            return Err(format!("line {number}: pixel {x},{y} given twice"));
        }
        let _ = seen.set(x, y);
        list.push((x, y, kind));
    }
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(entries: &[(u32, u32)]) -> GpuDefects {
        GpuDefects {
            detections: entries.len() as u32,
            entries: entries
                .iter()
                .map(|&(x, y)| DefectList::encode(x, y, 1))
                .collect(),
        }
    }

    #[test]
    fn a_pixel_seen_on_eight_turns_in_a_row_is_promoted_and_saved_back_equal() {
        // A fresh directory per run under the test runs' directory.
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("defects-unit-{}-{stamp}", std::process::id()));
        let mut d = Defects::load(Some(&dir), "ov08x40", 3856, 2176);
        assert_eq!(d.len(), 0);
        for turn in 0..7 {
            d.learn(turn * DPC_BANDS + 3, &found(&[(10, 20)]));
        }
        assert!(d.take_dirty().is_none());
        // A missed turn starts the count again.
        d.learn(9 * DPC_BANDS + 3, &found(&[(10, 20)]));
        for turn in 10..17 {
            d.learn(turn * DPC_BANDS + 3, &found(&[(10, 20)]));
        }
        assert!(d.take_dirty().is_some());
        assert!(d.map().get(10, 20));
        let saved = d.save().unwrap().unwrap();
        let back = Defects::load(Some(&dir), "ov08x40", 3856, 2176);
        assert_eq!(back.checksum(), d.checksum());
        assert_eq!(back.len(), 1);
        std::fs::write(
            &saved,
            "hyprnux-camera-defects/1 ov08x40 3856x2176\n10 20 1\n10 20 1\n",
        )
        .unwrap();
        assert_eq!(Defects::load(Some(&dir), "ov08x40", 3856, 2176).len(), 0);
    }

    /// The map's own list of pixels, which the GPU write builds its cell
    /// list from, holds the loaded pixels then the promoted ones,
    /// each once, and names the pixels the daemon's list names: a promotion
    /// over a loaded pixel and a pixel twice in a frame add nothing.
    #[test]
    fn the_maps_list_of_pixels_is_the_daemons_list() {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("defects-list-{}-{stamp}", std::process::id()));
        let file = dir.join("defects").join("ov08x40-3856x2176.txt");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(
            &file,
            "hyprnux-camera-defects/1 ov08x40 3856x2176\n3000 2000 1\n10 20 0\n640 300 2\n",
        )
        .unwrap();
        let mut d = Defects::load(Some(&dir), "ov08x40", 3856, 2176);
        assert_eq!(d.len(), 3);
        assert_eq!(d.map().points(), [(3000, 2000), (10, 20), (640, 300)]);
        for turn in 0..8 {
            d.learn(
                turn * DPC_BANDS + 3,
                &found(&[
                    (3000, 2000),
                    (3500, 1900),
                    (11, 20),
                    (3500, 1900),
                    (640, 300),
                ]),
            );
        }
        assert!(d.take_dirty().is_some());
        assert_eq!(
            d.map().points(),
            [(3000, 2000), (10, 20), (640, 300), (3500, 1900), (11, 20)]
        );
        let mut named: Vec<(u32, u32)> = d.list.iter().map(|&(x, y, _)| (x, y)).collect();
        let mut listed = d.map().points().to_vec();
        named.sort_unstable();
        listed.sort_unstable();
        assert_eq!(named, listed);
        assert_eq!(d.len(), d.map().points().len());
    }

    #[test]
    fn wrong_files_are_refused_whole() {
        let ok = "hyprnux-camera-defects/1 ov08x40 3856x2176\n1 2 0\n";
        assert!(parse(ok, "ov08x40", 3856, 2176).is_ok());
        for bad in [
            "",
            "hyprnux-camera-defects/2 ov08x40 3856x2176\n",
            "hyprnux-camera-defects/1 ov08x40 3856x2176\n3856 0 0\n",
            "hyprnux-camera-defects/1 ov08x40 3856x2176\n1 2 4\n",
            "hyprnux-camera-defects/1 ov08x40 3856x2176\n1 2\n",
            "hyprnux-camera-defects/1 ov08x40 3856x2176\n1 2 x\n",
        ] {
            assert!(parse(bad, "ov08x40", 3856, 2176).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn a_full_table_pushes_the_weakest_out() {
        let mut d = Defects::load(None, "ov08x40", 3856, 2176);
        for i in 0..CANDIDATES as u32 + 1 {
            d.learn(0, &found(&[(i % 3856, i / 3856)]));
        }
        assert_eq!(d.counters().evicted, 1);
        assert_eq!(d.candidates.len(), CANDIDATES);
    }
}
