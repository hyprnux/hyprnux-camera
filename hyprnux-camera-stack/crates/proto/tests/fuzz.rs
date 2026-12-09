//! The decoder's fuzz target: one million seeded random and mutated
//! datagrams, each with a random number of descriptors. `decode` never
//! panics, never holds more heap than one datagram's size, closes every
//! descriptor it receives (accepted or refused), and every datagram it
//! accepts re-encodes byte-equal.
//!
//! Deterministic (a fixed seed, a generator of a few lines), so it runs
//! offline in `cargo test` with no fuzzing engine; the crate is optimised in
//! the dev profile so the million rounds take seconds there.

use std::alloc::{GlobalAlloc, Layout, System};
use std::os::fd::{AsFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::time::Instant;

use hyprnux_camera_stack_proto::testing::{samples, sealed_memfd};
use hyprnux_camera_stack_proto::{
    decode, encode, Side, HEADER_BYTES, MAGIC, MAX_DATAGRAM_BYTES, MAX_FDS,
};

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

const ROUNDS: u64 = 1_000_000;
const SEED: u64 = 0x4858_4353_0001_0000;

/// The system allocator, counting the bytes alive while `COUNTING` is set.
struct Counting;

static COUNTING: AtomicBool = AtomicBool::new(false);
static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);

fn bytes(layout: Layout) -> isize {
    isize::try_from(layout.size()).unwrap_or(isize::MAX)
}

// SAFETY: every call is forwarded unchanged to the system allocator; the
// counters are atomics and never touch the memory handed out.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller meets `alloc`'s contract, which `System` shares.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && COUNTING.load(Ordering::Relaxed) {
            let live = LIVE.fetch_add(bytes(layout), Ordering::Relaxed) + bytes(layout);
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if COUNTING.load(Ordering::Relaxed) {
            LIVE.fetch_sub(bytes(layout), Ordering::Relaxed);
        }
        // SAFETY: `ptr` came from `alloc` above, that is from `System`, with
        // this layout, as the caller guarantees.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number in `0..n` (`n` > 0).
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn byte(&mut self) -> u8 {
        self.next() as u8
    }
}

fn open_fds() -> Result<usize> {
    Ok(std::fs::read_dir("/proc/self/fd")?.count())
}

/// A copy of `base` with a few bytes changed, sometimes cut or lengthened;
/// three times in four the header's body length is set right again so the
/// body is reached.
fn mutate(rng: &mut Rng, base: &[u8], out: &mut Vec<u8>) {
    out.clear();
    out.extend_from_slice(base);
    match rng.below(8) {
        0 => out.truncate(rng.below(base.len() + 1)),
        1 => out.extend((0..=rng.below(32)).map(|_| rng.byte())),
        _ => {}
    }
    for _ in 0..=rng.below(4) {
        if out.is_empty() {
            break;
        }
        let at = if out.len() > HEADER_BYTES && rng.below(4) != 0 {
            HEADER_BYTES + rng.below(out.len() - HEADER_BYTES)
        } else {
            rng.below(out.len())
        };
        out[at] = match rng.below(4) {
            0 => rng.byte(),
            1 => out[at] ^ (1 << rng.below(8)),
            2 => 0,
            _ => 0xFF,
        };
    }
    if out.len() >= HEADER_BYTES && rng.below(4) != 0 {
        let body = (out.len() - HEADER_BYTES) as u32;
        out[8..12].copy_from_slice(&body.to_le_bytes());
    }
}

/// Random bytes, mostly short; half the time behind a well-formed header of
/// a known type so the body decoders see noise.
fn random(rng: &mut Rng, codes: &[u16], out: &mut Vec<u8>) {
    let len = if rng.below(16) == 0 {
        rng.below(MAX_DATAGRAM_BYTES + 2)
    } else {
        rng.below(64)
    };
    out.clear();
    out.extend((0..len).map(|_| rng.byte()));
    if len >= HEADER_BYTES && rng.below(2) == 0 {
        let code = codes[rng.below(codes.len())];
        let body = (len - HEADER_BYTES) as u32;
        let id = [0, 1, rng.next() as u32][rng.below(3)];
        out[0..4].copy_from_slice(&MAGIC.to_le_bytes());
        out[4..6].copy_from_slice(&code.to_le_bytes());
        out[6..8].copy_from_slice(&0u16.to_le_bytes());
        out[8..12].copy_from_slice(&body.to_le_bytes());
        out[12..16].copy_from_slice(&id.to_le_bytes());
    }
}

#[test]
fn a_million_random_and_mutated_datagrams() -> Result {
    let samples = samples()?;
    let seeds: Vec<(Vec<u8>, usize, Side)> = samples
        .iter()
        .map(|envelope| {
            let mut out = [0u8; MAX_DATAGRAM_BYTES];
            let len = encode(envelope, &mut out);
            let kind = envelope.message().kind();
            (
                out[..len].to_vec(),
                envelope.message().fds().len(),
                kind.sender(),
            )
        })
        .collect();
    let codes: Vec<u16> = samples
        .iter()
        .map(|envelope| envelope.message().kind().code())
        .collect();
    drop(samples);
    let pool = sealed_memfd(4096)?;
    let fds_before = open_fds()?;

    let mut rng = Rng(SEED);
    let mut datagram = Vec::with_capacity(MAX_DATAGRAM_BYTES + 1);
    let mut again = [0u8; MAX_DATAGRAM_BYTES];
    let (mut accepted, mut peak) = (0u64, 0isize);
    let started = Instant::now();
    for _ in 0..ROUNDS {
        let (expected_fds, side) = if rng.below(4) == 0 {
            random(&mut rng, &codes, &mut datagram);
            let side = [Side::Client, Side::Daemon][rng.below(2)];
            (0, side)
        } else {
            let (base, fds, side) = &seeds[rng.below(seeds.len())];
            mutate(&mut rng, base, &mut datagram);
            (*fds, *side)
        };
        let count = if rng.below(8) == 0 {
            rng.below(MAX_FDS + 2)
        } else {
            expected_fds
        };
        let fds = (0..count)
            .map(|_| pool.as_fd().try_clone_to_owned())
            .collect::<std::io::Result<Vec<OwnedFd>>>()?;

        LIVE.store(0, Ordering::Relaxed);
        PEAK.store(0, Ordering::Relaxed);
        COUNTING.store(true, Ordering::Relaxed);
        let decoded = decode(&datagram, fds, side);
        COUNTING.store(false, Ordering::Relaxed);
        let held = PEAK.load(Ordering::Relaxed);
        peak = peak.max(held);
        assert!(
            held <= MAX_DATAGRAM_BYTES as isize,
            "decode held {held} bytes for {datagram:02x?}"
        );
        if let Ok(envelope) = decoded {
            accepted += 1;
            let len = encode(&envelope, &mut again);
            assert_eq!(again[..len], datagram[..], "re-encoded differently");
            assert_eq!(envelope.message().fds().len(), count);
        }
    }
    let elapsed = started.elapsed();
    drop(pool);
    assert_eq!(open_fds()?, fds_before - 1, "a descriptor leaked");
    println!(
        "fuzz: {ROUNDS} datagrams in {:.2} s, {accepted} accepted and re-encoded byte-equal, \
         peak heap held by decode {peak} bytes (bound {MAX_DATAGRAM_BYTES})",
        elapsed.as_secs_f64()
    );
    assert!(accepted > ROUNDS / 100, "too few valid datagrams reached");
    Ok(())
}
