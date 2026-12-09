//! The LCG chain: the long, checkable compute load of the S4 synchronisation
//! bench (`kernels/lcg_chain.wgsl`), and its CPU reference.
//!
//! Word i of the state starts from `seed ^ (i * INDEX_MIX)`. Each of the
//! chain's dispatches XORs in source word `i % source_words`, then steps the
//! LCG x <- 1664525 x + 1013904223 (mod 2^32) `rounds` times. The GPU time
//! grows with rounds x dispatches, so a bench lengthens a dispatch by raising
//! `rounds`; and the result depends on every round and on the source as each
//! dispatch read it, so a reader that saw a changed source is caught.
//!
//! The CPU reference does not loop over the rounds: `rounds` steps of an
//! affine map are one affine map, computed by squaring in log2(rounds) steps
//! ([`lcg_power`]), so checking a 10 ms GPU load costs one multiply-add per
//! word per dispatch.

use serde::Serialize;

use crate::GpuError;

/// The LCG's multiplier (Numerical Recipes).
pub const LCG_MULTIPLIER: u32 = 1_664_525;
/// The LCG's increment.
pub const LCG_INCREMENT: u32 = 1_013_904_223;
/// Spreads the word index over the seed.
pub const INDEX_MIX: u32 = 0x9E37_79B9;
/// Invocations per workgroup of the kernel.
pub const CHAIN_WORKGROUP: u32 = 64;
/// The most dispatches one chain records.
pub const MAX_CHAIN_DISPATCHES: u32 = 4096;
/// The most rounds one dispatch runs. In the S4 bench (Arrow Lake iGPU) one
/// round over 64 Ki words took about 1 µs (164 rounds x 64 dispatches in
/// 10 ms), so a dispatch of this many rounds runs for some 60 ms: far beyond
/// what a bench needs, and far from a second.
pub const MAX_CHAIN_ROUNDS: u32 = 1 << 16;

/// The size of a chain: `count` state words, `rounds` LCG steps per word per
/// dispatch, `dispatches` dispatches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ChainShape {
    count: u32,
    rounds: u32,
    dispatches: u32,
}

impl ChainShape {
    /// A shape with at least one word, one round and one dispatch, and at
    /// most [`MAX_CHAIN_ROUNDS`] and [`MAX_CHAIN_DISPATCHES`].
    pub fn new(count: u32, rounds: u32, dispatches: u32) -> Result<Self, GpuError> {
        let refuse = |reason| GpuError::ChainShape {
            count,
            rounds,
            dispatches,
            reason,
        };
        if count == 0 {
            return Err(refuse("no state word"));
        }
        if rounds == 0 || rounds > MAX_CHAIN_ROUNDS {
            return Err(refuse("rounds must be 1..=MAX_CHAIN_ROUNDS"));
        }
        if dispatches == 0 || dispatches > MAX_CHAIN_DISPATCHES {
            return Err(refuse("dispatches must be 1..=MAX_CHAIN_DISPATCHES"));
        }
        Ok(Self {
            count,
            rounds,
            dispatches,
        })
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    pub fn rounds(&self) -> u32 {
        self.rounds
    }

    pub fn dispatches(&self) -> u32 {
        self.dispatches
    }

    /// The workgroups of one dispatch.
    pub fn workgroups(&self) -> u32 {
        self.count.div_ceil(CHAIN_WORKGROUP)
    }
}

/// `steps` LCG steps as one affine map x -> a x + c (mod 2^32), as `(a, c)`.
pub fn lcg_power(steps: u32) -> (u32, u32) {
    // Powers of one map commute, so the order of composition is free.
    let (mut a, mut c) = (1u32, 0u32);
    let (mut base_a, mut base_c) = (LCG_MULTIPLIER, LCG_INCREMENT);
    let mut left = steps;
    while left > 0 {
        if left & 1 == 1 {
            c = base_a.wrapping_mul(c).wrapping_add(base_c);
            a = base_a.wrapping_mul(a);
        }
        base_c = base_a.wrapping_mul(base_c).wrapping_add(base_c);
        base_a = base_a.wrapping_mul(base_a);
        left >>= 1;
    }
    (a, c)
}

/// The state a chain of `shape` with `seed` leaves over `source`, which no
/// one changes while the chain runs.
pub fn chain_reference(source: &[u32], seed: u32, shape: ChainShape) -> Result<Vec<u32>, GpuError> {
    if source.is_empty() {
        return Err(GpuError::ChainShape {
            count: shape.count,
            rounds: shape.rounds,
            dispatches: shape.dispatches,
            reason: "no source word",
        });
    }
    let (a, c) = lcg_power(shape.rounds);
    Ok((0..shape.count)
        .zip(source.iter().cycle())
        .map(|(i, &word)| {
            let mut x = seed ^ i.wrapping_mul(INDEX_MIX);
            for _ in 0..shape.dispatches {
                x = a.wrapping_mul(x ^ word).wrapping_add(c);
            }
            x
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel's loop, step by step.
    fn naive(source: &[u32], seed: u32, shape: ChainShape) -> Vec<u32> {
        (0..shape.count)
            .map(|i| {
                let mut x = seed ^ i.wrapping_mul(INDEX_MIX);
                for _ in 0..shape.dispatches {
                    x ^= source[i as usize % source.len()];
                    for _ in 0..shape.rounds {
                        x = x.wrapping_mul(LCG_MULTIPLIER).wrapping_add(LCG_INCREMENT);
                    }
                }
                x
            })
            .collect()
    }

    #[test]
    fn the_jump_matches_the_steps() {
        assert_eq!(lcg_power(0), (1, 0));
        assert_eq!(lcg_power(1), (LCG_MULTIPLIER, LCG_INCREMENT));
        let source = [3, 0xDEAD_BEEF, 7];
        for (count, rounds, dispatches) in [(5, 1, 1), (9, 37, 4), (64, 1000, 3), (2, 255, 9)] {
            let shape = ChainShape::new(count, rounds, dispatches).unwrap();
            assert_eq!(
                chain_reference(&source, 0x1234_5678, shape).unwrap(),
                naive(&source, 0x1234_5678, shape),
                "{shape:?}"
            );
        }
    }

    #[test]
    fn a_changed_source_word_changes_its_result_only() {
        let shape = ChainShape::new(4, 10, 2).unwrap();
        let before = chain_reference(&[1, 2, 3, 4], 9, shape).unwrap();
        let after = chain_reference(&[1, 2, 99, 4], 9, shape).unwrap();
        assert_eq!(before[0], after[0]);
        assert_ne!(before[2], after[2]);
    }

    #[test]
    fn empty_and_oversized_shapes_are_refused() {
        assert!(ChainShape::new(0, 1, 1).is_err());
        assert!(ChainShape::new(1, 0, 1).is_err());
        assert!(ChainShape::new(1, 1, 0).is_err());
        assert!(ChainShape::new(1, MAX_CHAIN_ROUNDS + 1, 1).is_err());
        assert!(ChainShape::new(1, 1, MAX_CHAIN_DISPATCHES + 1).is_err());
        let shape = ChainShape::new(65, 1, 1).unwrap();
        assert_eq!(shape.workgroups(), 2);
        assert!(chain_reference(&[], 0, shape).is_err());
    }
}
