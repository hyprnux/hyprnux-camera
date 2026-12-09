//! The trace of mutating kernel calls: one record per call, in a fixed ring
//! the daemon drains into the journal, and counters per operation. Nothing
//! here allocates.

use crate::kernel::{Errno, KernelError, Op};

/// One mutating call: what, on which entity and pad, and its outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Record {
    pub op: Op,
    /// The media entity id the call targets (ids are per start, D10).
    pub entity: u32,
    /// The pad index, or the control count for `S_EXT_CTRLS`, else 0.
    pub detail: u32,
    /// `None` when the call succeeded.
    pub errno: Option<Errno>,
}

const RING: usize = 64;

/// Records kept until drained: the newest [`RING`] ones.
#[derive(Debug, Clone)]
pub struct Trace {
    ring: [Option<Record>; RING],
    /// Records written since the trace was made.
    written: u64,
    /// Records drained since the trace was made.
    drained: u64,
    per_op: [u64; Op::COUNT],
}

impl Default for Trace {
    fn default() -> Self {
        Self {
            ring: [None; RING],
            written: 0,
            drained: 0,
            per_op: [0; Op::COUNT],
        }
    }
}

impl Trace {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records one call; `result` is its outcome.
    pub fn record<T>(&mut self, op: Op, entity: u32, detail: u32, result: &Result<T, KernelError>) {
        let errno = result.as_ref().err().map(|e| e.errno);
        // The ring index stays below RING: the cast of a value < 64 is exact.
        let slot = (self.written % RING as u64) as usize;
        self.ring[slot] = Some(Record {
            op,
            entity,
            detail,
            errno,
        });
        self.written += 1;
        self.drained = self.drained.max(self.written.saturating_sub(RING as u64));
        self.per_op[op.index()] += 1;
    }

    /// Calls of `op` recorded so far.
    pub fn count(&self, op: Op) -> u64 {
        self.per_op[op.index()]
    }

    /// All records written so far.
    pub fn written(&self) -> u64 {
        self.written
    }

    /// The records not drained yet, oldest first; at most [`RING`] (older
    /// ones were overwritten and are counted by [`Trace::written`]).
    pub fn drain(&mut self) -> impl Iterator<Item = Record> + '_ {
        let from = self.drained;
        let to = self.written;
        self.drained = to;
        let ring = &self.ring;
        (from..to).filter_map(move |n| ring[(n % RING as u64) as usize])
    }
}
