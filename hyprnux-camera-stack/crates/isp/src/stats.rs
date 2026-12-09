//! The statistics slot S4 writes, as the design's table lays it out (§3,
//! Statistics): std430 32-bit words, versioned, in host-visible memory.
//!
//! | Word | Content |
//! |---|---|
//! | 0 | magic `HISP` |
//! | 1 | version |
//! | 2 | frame index |
//! | 3, 4 | sensor timestamp lo, hi (ns) |
//! | 5..=8 | window x, y, w, h (absolute mode pixels) |
//! | 9..=12 | zones_x, zones_y, bins, row_pairs |
//! | 13 | flags (corrupt, skipped, temporal reset, empty, phase sums; band count in bits 8..15) |
//! | 14 | id of the gain grid applied |
//! | 15 | reserved |
//! | 16..32 | 16 counters ([`Counter`]) |
//! | 32 | zones × 8 words: ΣR, ΣGr, ΣGb, ΣB (signed), valid quads, clipped quads, max, reserved |
//! | 32 + 8Z | histogram[256] |
//! | then | rows[row_pairs] (signed ΣG per line pair) |
//! | then | optional, per zone: 16 per-phase sums (signed) and 4 per-quad-phase counts |
//!
//! Every statistic is taken before the gain grid, on the sample's level above
//! black `p = (m − black)·2^(14 − depth)` in 1/16 of a 10-bit DN (a sample S3
//! replaced: its replacement brought back before the gain), so the slot is
//! sensor-referred and its grid id tells the 3A which gain the image gets
//! ([`row_gains`] for the row profile). Sums are exact integers stored as
//! the two's complement of an i32. The host writes the header before the
//! frame (the slot clear) and sets the flags after it ([`StatsSlot::finalize`]),
//! from the slot's own counters, so a GPU slot and the CPU reference's
//! compare word for word.

use std::fmt;

use serde::Serialize;

use crate::layout::{cfa_position, Cfa, Rect};
use crate::plan::StatsWindow;
use crate::tables::{GainGrid, GAIN_ONE, HISTOGRAM_BINS};

/// The row profile's gain per row pair: `n / Σ (4096 / g)` over the `n`
/// samples the pair's profile sums (the greens; mono: every sample) across
/// the window, `g` the grid's gain at each. The profile is summed before the
/// gain, so on a flat scene of level `L` after the gain, row pair `r` sums
/// `L·n / k_r`: `rows[r]·k_r / n` is its level after the gain, whatever the
/// lens shading and the motif do along the rows. The 3A computes it once
/// per grid change, the bench's banding check the same way.
pub fn row_gains(grid: &GainGrid, window: &StatsWindow, cfa: Cfa) -> Vec<f64> {
    let w = window.rect;
    (0..window.row_pairs())
        .map(|r| {
            let (mut n, mut inverse) = (0u32, 0f64);
            for y in [w.y + 2 * r, w.y + 2 * r + 1] {
                for x in w.x..w.right() {
                    let ch = cfa.stats_index(cfa_position(x, y));
                    if cfa.is_mono() || ch == 1 || ch == 2 {
                        n += 1;
                        inverse += f64::from(GAIN_ONE) / f64::from(grid.gain(x, y));
                    }
                }
            }
            f64::from(n) / inverse
        })
        .collect()
}

/// `HISP` read as a little-endian word.
pub const SLOT_MAGIC: u32 = u32::from_le_bytes(*b"HISP");
/// 2: sums, maxima, histogram and rows before the gain grid.
pub const SLOT_VERSION: u32 = 2;
/// The slot's shape and header words (defined in [`crate::abi`], with the
/// WGSL's).
pub use crate::abi::slot::{
    COUNTER_WORDS, HEADER_WORDS, HISTOGRAM_WORDS, PHASE_ZONE_WORDS, ZONE_WORDS,
};
pub use crate::abi::slot_word as word;

const _: () = assert!(HISTOGRAM_WORDS == HISTOGRAM_BINS as usize);

/// The slot flags (word 13).
pub mod slot_flag {
    /// Corrupt samples above the configured fraction: the 3A skips the frame.
    pub const CORRUPT: u32 = 1;
    /// The frame ran without statistics (no free slot).
    pub const SKIPPED: u32 = 1 << 1;
    /// The temporal state was reset on this frame.
    pub const TEMPORAL_RESET: u32 = 1 << 2;
    /// The window held no valid quad: the 3A holds.
    pub const EMPTY: u32 = 1 << 3;
    /// The per-zone, per-phase sums follow the rows.
    pub const PHASE_SUMS: u32 = 1 << 4;
    /// The band count's first bit.
    pub const BAND_SHIFT: u32 = 8;
    pub const BAND_MASK: u32 = 0xFF << BAND_SHIFT;
}

/// The 16 counters, in slot order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Counter {
    /// Quads in the window.
    Quads,
    /// Quads with no corrupt sample: the ones zones, histogram and rows sum.
    ValidQuads,
    /// Clipped samples of each channel (valid quads; mono: per position).
    ClippedR,
    ClippedGr,
    ClippedGb,
    ClippedB,
    /// Samples with high bits set.
    Corrupt,
    /// Samples in the static defect map.
    Static,
    /// Samples the dynamic test found hot.
    Hot,
    /// Samples the dynamic test found cold.
    Cold,
    /// Output pixels clipped by S8 (0 until S8 lands).
    ClippedOutputs,
    /// Window samples more than the pedestal (64 DN) below black, before
    /// the gain.
    Underflows,
    /// Detections written to the defect list.
    Listed,
    /// Detections the full list dropped.
    ListDropped,
    /// Always 0: the layout's lowest black level
    /// ([`crate::layout::min_black`]) keeps every sample inside the plane.
    Overflows,
    Reserved,
}

impl Counter {
    pub const ALL: [Counter; COUNTER_WORDS] = [
        Counter::Quads,
        Counter::ValidQuads,
        Counter::ClippedR,
        Counter::ClippedGr,
        Counter::ClippedGb,
        Counter::ClippedB,
        Counter::Corrupt,
        Counter::Static,
        Counter::Hot,
        Counter::Cold,
        Counter::ClippedOutputs,
        Counter::Underflows,
        Counter::Listed,
        Counter::ListDropped,
        Counter::Overflows,
        Counter::Reserved,
    ];

    /// The counter's position among the 16 ([`crate::abi::counter`]).
    pub fn index(self) -> usize {
        use crate::abi::counter as c;
        match self {
            Counter::Quads => c::QUADS,
            Counter::ValidQuads => c::VALID_QUADS,
            Counter::ClippedR => c::CLIPPED_R,
            Counter::ClippedGr => c::CLIPPED_GR,
            Counter::ClippedGb => c::CLIPPED_GB,
            Counter::ClippedB => c::CLIPPED_B,
            Counter::Corrupt => c::CORRUPT,
            Counter::Static => c::STATIC,
            Counter::Hot => c::HOT,
            Counter::Cold => c::COLD,
            Counter::ClippedOutputs => c::CLIPPED_OUTPUTS,
            Counter::Underflows => c::UNDERFLOWS,
            Counter::Listed => c::LISTED,
            Counter::ListDropped => c::LIST_DROPPED,
            Counter::Overflows => c::OVERFLOWS,
            Counter::Reserved => c::RESERVED,
        }
    }

    /// The clipped-sample counter of a statistics channel index (0..4).
    pub fn clipped(channel: usize) -> Counter {
        Counter::ALL
            .get(2 + channel.min(3))
            .copied()
            .unwrap_or(Counter::Reserved)
    }
}

/// The variable part of a slot, from the plan's window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SlotShape {
    pub zones_x: u32,
    pub zones_y: u32,
    pub row_pairs: u32,
    pub phase_sums: bool,
}

impl SlotShape {
    pub fn from_window(window: &StatsWindow) -> SlotShape {
        SlotShape {
            zones_x: window.zones_x,
            zones_y: window.zones_y,
            row_pairs: window.row_pairs(),
            phase_sums: window.phase_sums,
        }
    }

    pub fn zones(&self) -> usize {
        (self.zones_x * self.zones_y) as usize
    }

    pub fn zone_offset(&self, zone: usize) -> usize {
        word::ZONES + ZONE_WORDS * zone
    }

    pub fn histogram_offset(&self) -> usize {
        word::ZONES + ZONE_WORDS * self.zones()
    }

    pub fn rows_offset(&self) -> usize {
        self.histogram_offset() + HISTOGRAM_WORDS
    }

    pub fn phase_offset(&self) -> usize {
        self.rows_offset() + self.row_pairs as usize
    }

    /// The slot's length in words.
    pub fn words(&self) -> usize {
        let phase = if self.phase_sums {
            PHASE_ZONE_WORDS * self.zones()
        } else {
            0
        };
        self.phase_offset() + phase
    }

    pub fn bytes(&self) -> usize {
        4 * self.words()
    }
}

/// What the host writes before the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SlotHeader {
    pub frame_index: u32,
    pub timestamp_ns: u64,
    pub window: Rect,
    pub gain_grid_id: u32,
}

/// A slot that does not decode.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SlotError {
    #[error("a slot of {0} words is shorter than its header")]
    Short(usize),
    #[error("magic {0:#010x} is not HISP")]
    Magic(u32),
    #[error("version {0} is not {SLOT_VERSION}")]
    Version(u32),
    #[error("the header gives {zones_x}x{zones_y} zones, {bins} bins and {row_pairs} row pairs, which needs {needed} words, not {got}")]
    Shape {
        zones_x: u32,
        zones_y: u32,
        bins: u32,
        row_pairs: u32,
        needed: usize,
        got: usize,
    },
}

/// One statistics slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatsSlot {
    shape: SlotShape,
    words: Vec<u32>,
}

/// The meaning of one slot word, for equality reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum WordMeaning {
    Header(&'static str),
    Counter(Counter),
    Zone { zone: usize, field: &'static str },
    Histogram(usize),
    Row(usize),
    PhaseSum { zone: usize, phase: usize },
    QuadPhaseCount { zone: usize, phase: usize },
}

impl fmt::Display for WordMeaning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Header(name) => write!(f, "header {name}"),
            Self::Counter(c) => write!(f, "counter {c:?}"),
            Self::Zone { zone, field } => write!(f, "zone {zone} {field}"),
            Self::Histogram(bin) => write!(f, "histogram bin {bin}"),
            Self::Row(pair) => write!(f, "row pair {pair}"),
            Self::PhaseSum { zone, phase } => write!(f, "zone {zone} phase-{phase} sum"),
            Self::QuadPhaseCount { zone, phase } => {
                write!(f, "zone {zone} quad-phase-{phase} count")
            }
        }
    }
}

/// One zone, decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ZoneStats {
    /// ΣR, ΣGr, ΣGb, ΣB (mono: the four positions of each quad).
    pub sums: [i32; 4],
    pub valid: u32,
    pub clipped: u32,
    pub max: u32,
}

/// One zone's per-phase sums, decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PhaseZone {
    pub sums: [i32; 16],
    pub quad_counts: [u32; 4],
}

/// A slot in plain fields, for reports and the 3A.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DecodedSlot {
    pub frame_index: u32,
    pub timestamp_ns: u64,
    pub window: Rect,
    pub shape: SlotShape,
    pub flags: u32,
    pub corrupt: bool,
    pub skipped: bool,
    pub temporal_reset: bool,
    pub empty: bool,
    pub bands: u32,
    pub gain_grid_id: u32,
    pub counters: Vec<(Counter, u32)>,
    pub zones: Vec<ZoneStats>,
    pub histogram: Vec<u32>,
    pub rows: Vec<i32>,
    pub phase: Option<Vec<PhaseZone>>,
}

/// The verdict of comparing two slots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case", tag = "verdict")]
pub enum SlotComparison {
    /// Every word equal.
    Equal { words: usize, quads: u32 },
    /// The first differing word, what it means, both values, and how many
    /// words differ in all.
    Differs {
        index: usize,
        meaning: WordMeaning,
        left: u32,
        right: u32,
        differing: usize,
    },
    /// The slots have different shapes.
    Shape { left: SlotShape, right: SlotShape },
}

impl SlotComparison {
    /// Equal and not vacuous: the window held at least one quad.
    pub fn passes(&self) -> bool {
        matches!(self, Self::Equal { quads, .. } if *quads > 0)
    }
}

/// Reinterprets a signed sum as its slot word.
pub fn signed_word(v: i32) -> u32 {
    u32::from_ne_bytes(v.to_ne_bytes())
}

/// Reads a slot word as the signed sum it holds.
pub fn word_signed(w: u32) -> i32 {
    i32::from_ne_bytes(w.to_ne_bytes())
}

impl StatsSlot {
    /// A cleared slot with its header written.
    pub fn new(shape: SlotShape, header: &SlotHeader) -> StatsSlot {
        let mut words = vec![0; shape.words()];
        let w = header.window;
        let head: [(usize, u32); 14] = [
            (word::MAGIC, SLOT_MAGIC),
            (word::VERSION, SLOT_VERSION),
            (word::FRAME_INDEX, header.frame_index),
            (word::TIMESTAMP_LO, header.timestamp_ns as u32),
            (word::TIMESTAMP_HI, (header.timestamp_ns >> 32) as u32),
            (word::WINDOW, w.x),
            (word::WINDOW + 1, w.y),
            (word::WINDOW + 2, w.width),
            (word::WINDOW + 3, w.height),
            (word::ZONES_X, shape.zones_x),
            (word::ZONES_Y, shape.zones_y),
            (word::BINS, HISTOGRAM_BINS),
            (word::ROW_PAIRS, shape.row_pairs),
            (word::GAIN_GRID, header.gain_grid_id),
        ];
        for (at, value) in head {
            if let Some(slot) = words.get_mut(at) {
                *slot = value;
            }
        }
        StatsSlot { shape, words }
    }

    /// A slot read back from memory, validated against its own header.
    pub fn from_words(words: Vec<u32>) -> Result<StatsSlot, SlotError> {
        let shape = Self::check_words(&words)?;
        Ok(StatsSlot { shape, words })
    }

    /// Reads a slot back in place, with no allocation: `fill` overwrites
    /// every word of this slot, then the words are validated as
    /// [`Self::from_words`] validates them and must keep this slot's shape.
    /// After a refusal the slot holds the words read, unchecked.
    pub fn refill<E: From<SlotError>>(
        &mut self,
        fill: impl FnOnce(&mut [u32]) -> Result<(), E>,
    ) -> Result<(), E> {
        fill(&mut self.words)?;
        let shape = Self::check_words(&self.words)?;
        if shape != self.shape {
            return Err(SlotError::Shape {
                zones_x: shape.zones_x,
                zones_y: shape.zones_y,
                bins: HISTOGRAM_BINS,
                row_pairs: shape.row_pairs,
                needed: self.shape.words(),
                got: shape.words(),
            }
            .into());
        }
        Ok(())
    }

    /// The shape `words` hold in their header, when the header is a slot's
    /// and the words are exactly that shape's.
    fn check_words(words: &[u32]) -> Result<SlotShape, SlotError> {
        if words.len() < HEADER_WORDS {
            return Err(SlotError::Short(words.len()));
        }
        let (magic, version) = (words[word::MAGIC], words[word::VERSION]);
        if magic != SLOT_MAGIC {
            return Err(SlotError::Magic(magic));
        }
        if version != SLOT_VERSION {
            return Err(SlotError::Version(version));
        }
        let at = |i: usize| words.get(i).copied().unwrap_or(0);
        let flags = at(word::FLAGS);
        let shape = SlotShape {
            zones_x: at(word::ZONES_X),
            zones_y: at(word::ZONES_Y),
            row_pairs: at(word::ROW_PAIRS),
            phase_sums: flags & slot_flag::PHASE_SUMS != 0,
        };
        let bins = at(word::BINS);
        let sane = bins == HISTOGRAM_BINS
            && shape.zones_x <= 32
            && shape.zones_y <= 24
            && shape.row_pairs <= 1088;
        let needed = if sane { shape.words() } else { 0 };
        if !sane || needed != words.len() {
            return Err(SlotError::Shape {
                zones_x: shape.zones_x,
                zones_y: shape.zones_y,
                bins,
                row_pairs: shape.row_pairs,
                needed,
                got: words.len(),
            });
        }
        Ok(shape)
    }

    pub fn shape(&self) -> SlotShape {
        self.shape
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    fn get(&self, at: usize) -> u32 {
        self.words.get(at).copied().unwrap_or(0)
    }

    pub fn counter(&self, c: Counter) -> u32 {
        self.get(word::COUNTERS + c.index())
    }

    pub fn counters_mut(&mut self) -> &mut [u32] {
        let end = word::COUNTERS + COUNTER_WORDS;
        &mut self.words[word::COUNTERS..end]
    }

    /// Zone `z`'s 8 words.
    pub fn zone_mut(&mut self, z: usize) -> &mut [u32] {
        let at = self.shape.zone_offset(z);
        &mut self.words[at..at + ZONE_WORDS]
    }

    pub fn histogram_mut(&mut self) -> &mut [u32] {
        let at = self.shape.histogram_offset();
        &mut self.words[at..at + HISTOGRAM_WORDS]
    }

    pub fn rows_mut(&mut self) -> &mut [u32] {
        let at = self.shape.rows_offset();
        &mut self.words[at..at + self.shape.row_pairs as usize]
    }

    /// Zone `z`'s 20 phase words; empty when the slot has none.
    pub fn phase_mut(&mut self, z: usize) -> &mut [u32] {
        if !self.shape.phase_sums {
            return &mut [];
        }
        let at = self.shape.phase_offset() + PHASE_ZONE_WORDS * z;
        &mut self.words[at..at + PHASE_ZONE_WORDS]
    }

    /// Sets the flags from the slot's counters: corrupt when corrupt samples
    /// exceed `corrupt_ppm` of the window's samples, empty with no valid
    /// quad, phase sums by shape; the band count (1..=255) in bits 8..15.
    pub fn finalize(&mut self, corrupt_ppm: u32, bands: u32, temporal_reset: bool, skipped: bool) {
        let samples = 4 * u64::from(self.counter(Counter::Quads));
        let corrupt = u64::from(self.counter(Counter::Corrupt)) * 1_000_000;
        let mut flags = 0;
        if corrupt > u64::from(corrupt_ppm) * samples {
            flags |= slot_flag::CORRUPT;
        }
        if skipped {
            flags |= slot_flag::SKIPPED;
        }
        if temporal_reset {
            flags |= slot_flag::TEMPORAL_RESET;
        }
        if self.counter(Counter::ValidQuads) == 0 {
            flags |= slot_flag::EMPTY;
        }
        if self.shape.phase_sums {
            flags |= slot_flag::PHASE_SUMS;
        }
        flags |= bands.clamp(1, 255) << slot_flag::BAND_SHIFT;
        if let Some(w) = self.words.get_mut(word::FLAGS) {
            *w = flags;
        }
    }

    /// What word `index` holds.
    pub fn meaning(&self, index: usize) -> WordMeaning {
        const HEADER: [&str; 16] = [
            "magic",
            "version",
            "frame index",
            "timestamp lo",
            "timestamp hi",
            "window x",
            "window y",
            "window w",
            "window h",
            "zones_x",
            "zones_y",
            "bins",
            "row_pairs",
            "flags",
            "gain grid id",
            "reserved",
        ];
        const ZONE: [&str; 8] = [
            "ΣR",
            "ΣGr",
            "ΣGb",
            "ΣB",
            "valid quads",
            "clipped quads",
            "max",
            "reserved",
        ];
        let s = self.shape;
        if let Some(name) = HEADER.get(index) {
            WordMeaning::Header(name)
        } else if index < word::ZONES {
            WordMeaning::Counter(Counter::ALL[index - word::COUNTERS])
        } else if index < s.histogram_offset() {
            let rel = index - word::ZONES;
            WordMeaning::Zone {
                zone: rel / ZONE_WORDS,
                field: ZONE[rel % ZONE_WORDS],
            }
        } else if index < s.rows_offset() {
            WordMeaning::Histogram(index - s.histogram_offset())
        } else if index < s.phase_offset() {
            WordMeaning::Row(index - s.rows_offset())
        } else {
            let rel = index - s.phase_offset();
            let (zone, at) = (rel / PHASE_ZONE_WORDS, rel % PHASE_ZONE_WORDS);
            if at < 16 {
                WordMeaning::PhaseSum { zone, phase: at }
            } else {
                WordMeaning::QuadPhaseCount {
                    zone,
                    phase: at - 16,
                }
            }
        }
    }

    /// Word-for-word equality, with the first difference explained.
    pub fn compare(&self, other: &StatsSlot) -> SlotComparison {
        if self.shape != other.shape {
            return SlotComparison::Shape {
                left: self.shape,
                right: other.shape,
            };
        }
        let mut diffs = self
            .words
            .iter()
            .zip(&other.words)
            .enumerate()
            .filter(|(_, (a, b))| a != b);
        match diffs.next() {
            None => SlotComparison::Equal {
                words: self.words.len(),
                quads: self.counter(Counter::Quads),
            },
            Some((index, (&left, &right))) => SlotComparison::Differs {
                index,
                meaning: self.meaning(index),
                left,
                right,
                differing: 1 + diffs.count(),
            },
        }
    }

    /// Every field in plain form.
    pub fn decode(&self) -> DecodedSlot {
        let s = self.shape;
        let flags = self.get(word::FLAGS);
        let w = |i: usize| self.get(word::WINDOW + i);
        let zones = (0..s.zones())
            .map(|z| {
                let at = s.zone_offset(z);
                ZoneStats {
                    sums: [0, 1, 2, 3].map(|i| word_signed(self.get(at + i))),
                    valid: self.get(at + 4),
                    clipped: self.get(at + 5),
                    max: self.get(at + 6),
                }
            })
            .collect();
        let phase = s.phase_sums.then(|| {
            (0..s.zones())
                .map(|z| {
                    let at = s.phase_offset() + PHASE_ZONE_WORDS * z;
                    PhaseZone {
                        sums: std::array::from_fn(|i| word_signed(self.get(at + i))),
                        quad_counts: std::array::from_fn(|i| self.get(at + 16 + i)),
                    }
                })
                .collect()
        });
        DecodedSlot {
            frame_index: self.get(word::FRAME_INDEX),
            timestamp_ns: u64::from(self.get(word::TIMESTAMP_LO))
                | (u64::from(self.get(word::TIMESTAMP_HI)) << 32),
            window: Rect {
                x: w(0),
                y: w(1),
                width: w(2),
                height: w(3),
            },
            shape: s,
            flags,
            corrupt: flags & slot_flag::CORRUPT != 0,
            skipped: flags & slot_flag::SKIPPED != 0,
            temporal_reset: flags & slot_flag::TEMPORAL_RESET != 0,
            empty: flags & slot_flag::EMPTY != 0,
            bands: (flags & slot_flag::BAND_MASK) >> slot_flag::BAND_SHIFT,
            gain_grid_id: self.get(word::GAIN_GRID),
            counters: Counter::ALL.iter().map(|&c| (c, self.counter(c))).collect(),
            zones,
            histogram: (0..HISTOGRAM_WORDS)
                .map(|b| self.get(s.histogram_offset() + b))
                .collect(),
            rows: (0..s.row_pairs as usize)
                .map(|r| word_signed(self.get(s.rows_offset() + r)))
                .collect(),
            phase,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> SlotHeader {
        SlotHeader {
            frame_index: 42,
            timestamp_ns: 0x1_0000_0005,
            window: Rect {
                x: 8,
                y: 8,
                width: 3840,
                height: 2160,
            },
            gain_grid_id: 3,
        }
    }

    #[test]
    fn the_slot_has_the_design_size() {
        let shape = SlotShape {
            zones_x: 16,
            zones_y: 12,
            row_pairs: 1088,
            phase_sums: false,
        };
        assert_eq!(shape.words(), 2912);
        assert_eq!(shape.bytes(), 11_648);
        assert_eq!(shape.histogram_offset(), 32 + 8 * 192);
        let with_phase = SlotShape {
            phase_sums: true,
            ..shape
        };
        assert_eq!(with_phase.words(), 2912 + 20 * 192);
        assert_eq!(SLOT_MAGIC.to_le_bytes(), *b"HISP");
    }

    #[test]
    fn header_flags_and_decode_round_trip() {
        let shape = SlotShape {
            zones_x: 2,
            zones_y: 2,
            row_pairs: 3,
            phase_sums: true,
        };
        let mut slot = StatsSlot::new(shape, &header());
        slot.counters_mut()[Counter::Quads.index()] = 100;
        slot.counters_mut()[Counter::ValidQuads.index()] = 99;
        slot.counters_mut()[Counter::Corrupt.index()] = 1;
        slot.zone_mut(1)[0] = signed_word(-5);
        slot.histogram_mut()[255] = 7;
        slot.rows_mut()[2] = signed_word(-1);
        slot.phase_mut(3)[17] = 9;
        slot.finalize(1000, 3, true, false);
        let d = slot.decode();
        assert_eq!(d.frame_index, 42);
        assert_eq!(d.timestamp_ns, 0x1_0000_0005);
        assert_eq!(d.window.width, 3840);
        // 1 corrupt in 400 samples is 2500 ppm, above 1000.
        assert!(d.corrupt && d.temporal_reset && !d.empty && !d.skipped);
        assert_eq!(d.bands, 3);
        assert_eq!(d.zones[1].sums[0], -5);
        assert_eq!(d.histogram[255], 7);
        assert_eq!(d.rows[2], -1);
        assert_eq!(d.phase.as_ref().unwrap()[3].quad_counts[1], 9);
        let back = StatsSlot::from_words(slot.words().to_vec()).unwrap();
        assert_eq!(back, slot);
    }

    #[test]
    fn bad_slots_are_refused() {
        let shape = SlotShape {
            zones_x: 2,
            zones_y: 2,
            row_pairs: 3,
            phase_sums: false,
        };
        let slot = StatsSlot::new(shape, &header());
        let mut words = slot.words().to_vec();
        assert!(matches!(
            StatsSlot::from_words(words[..10].to_vec()),
            Err(SlotError::Short(10))
        ));
        words.pop();
        assert!(matches!(
            StatsSlot::from_words(words.clone()),
            Err(SlotError::Shape { .. })
        ));
        words.push(0);
        words[0] = 0;
        assert!(matches!(
            StatsSlot::from_words(words),
            Err(SlotError::Magic(0))
        ));
    }

    #[test]
    fn comparison_names_the_first_difference() {
        let shape = SlotShape {
            zones_x: 16,
            zones_y: 12,
            row_pairs: 1080,
            phase_sums: false,
        };
        let mut a = StatsSlot::new(shape, &header());
        a.counters_mut()[0] = 5;
        let mut b = a.clone();
        assert!(a.compare(&b).passes());
        b.zone_mut(5)[1] = 1;
        b.rows_mut()[0] = 1;
        match a.compare(&b) {
            SlotComparison::Differs {
                index,
                meaning,
                differing,
                ..
            } => {
                assert_eq!(index, 32 + 8 * 5 + 1);
                assert_eq!(meaning.to_string(), "zone 5 ΣGr");
                assert_eq!(differing, 2);
            }
            other => panic!("expected a difference, got {other:?}"),
        }
        assert_eq!(a.meaning(16).to_string(), "counter Quads");
        assert_eq!(a.meaning(32 + 8 * 192 + 3).to_string(), "histogram bin 3");
        assert_eq!(a.meaning(32 + 8 * 192 + 256 + 7).to_string(), "row pair 7");
        // Two empty windows compare equal but do not pass.
        let empty = StatsSlot::new(shape, &header());
        assert!(!empty.compare(&empty.clone()).passes());
    }
}
