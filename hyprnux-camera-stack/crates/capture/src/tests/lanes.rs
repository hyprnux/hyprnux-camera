//! P38: lanes L0b (DMABUF queued by fd) and L1/L0c (MMAP mapped read-only)
//! over the fake, 300 frames each, the GPU stand-in at 2.2 ms.

use std::os::fd::{AsFd, AsRawFd, OwnedFd};

use hyprnux_camera_stack_uapi::{page_size, SealedMemfd};

use super::stream::{drive_with, fake, finish, sim, start_on};
use crate::fake::{frame_tag, frame_word, Script, GPU_NS};
use crate::kernel::{BufferBytes, Op};
use crate::stream::{Lane, StartError, MAX_SLOTS};

/// Lines of the full mode's image.
const HEIGHT: usize = 2176;
/// Frames whose every word is read and compared: the first of each slot.
const WHOLE_FRAMES: usize = 4;

#[test]
fn p38_l0b_a_buffer_queued_by_fd_keeps_its_fd() {
    // Four memfds stand for the GPU's exported memory: the stream only
    // passes the fd numbers on.
    let memfds: Vec<SealedMemfd> = (0..4)
        .map(|_| SealedMemfd::create(c"p38-l0b", page_size()).unwrap())
        .collect();
    let lane = || {
        let mut fds: [Option<OwnedFd>; MAX_SLOTS] = Default::default();
        for (slot, memfd) in fds.iter_mut().zip(&memfds) {
            *slot = Some(memfd.as_fd().try_clone_to_owned().unwrap());
        }
        fds
    };

    let (mut kernel, media) = fake(Script::default());
    let fds = lane();
    let given: Vec<i32> = fds.iter().flatten().map(AsRawFd::as_raw_fd).collect();
    let mut stream = start_on(&mut kernel, &media, sim(1, 301, vec![]), Lane::Import(fds)).unwrap();
    let run = drive_with(
        &mut kernel,
        &mut stream,
        |_| GPU_NS,
        |s, slot, _| {
            assert!(s.export(slot).is_none());
            assert!(s.mapping(slot).is_none());
        },
    );
    let c = kernel.counters();
    let kept: Vec<Option<i32>> = (0..4).map(|i| kernel.queued_fd(i)).collect();
    eprintln!(
        "P38 L0b: captured {}, lost {}, QBUF by fd {}, fd changes {}, wrong memory {}, EXPBUF {}, fds given {given:?}, fds held {kept:?}",
        run.captured.len(),
        run.lost,
        c.dmabuf_queues,
        c.fd_changes,
        c.wrong_memory,
        kernel.calls(Op::ExportBuffer)
    );
    assert_eq!(run.stopped, None);
    assert_eq!(run.captured.len(), 300);
    assert_eq!(run.lost, 0);
    assert_eq!(c.dmabuf_queues, 4 + 300);
    assert_eq!(c.fd_changes, 0);
    assert_eq!(c.wrong_memory, 0);
    assert_eq!(kernel.calls(Op::ExportBuffer), 0);
    assert_eq!(kept, given.iter().copied().map(Some).collect::<Vec<_>>());
    finish(&mut kernel, stream);
    assert_eq!(kernel.live(), 1);

    // A missing fd refuses the start before any kernel call on the queue.
    let (mut kernel, media) = fake(Script::default());
    let mut fds = lane();
    fds[2] = None;
    let refused = start_on(&mut kernel, &media, sim(1, 10, vec![]), Lane::Import(fds));
    eprintln!("P38 L0b: three fds of four: {:?}", refused.as_ref().err());
    assert_eq!(refused.err(), Some(StartError::MissingImport { slot: 2 }));
    assert_eq!(kernel.calls(Op::RequestBuffers), 0);
    assert_eq!(kernel.live(), 1);
}

#[test]
fn p38_l1_the_mapping_reads_what_the_fake_wrote() {
    let (mut kernel, media) = fake(Script::default());
    let mut stream = start_on(&mut kernel, &media, sim(1, 301, vec![]), Lane::Map).unwrap();
    let mut whole = 0;
    let mut words = 0u64;
    let mut mismatches = 0u64;
    let mut closed_slots = 0u64;
    let mut len = 0;
    let run = drive_with(
        &mut kernel,
        &mut stream,
        |_| GPU_NS,
        |s, slot, done| {
            let mapping = s.mapping(slot).unwrap();
            len = mapping.len();
            let tag = frame_tag(done.sequence);
            let line = len / HEIGHT;
            let mut check = |offset: usize| {
                words += 1;
                if mapping.load_u64(offset) != Some(frame_word(tag, offset)) {
                    mismatches += 1;
                }
            };
            if whole < WHOLE_FRAMES {
                whole += 1;
                (0..len).step_by(8).for_each(&mut check);
            } else {
                // The first and last word of every line.
                for l in 0..HEIGHT {
                    check(l * line);
                    check((l + 1) * line - 8);
                }
            }
            // Another slot's mapping is not readable while the kernel has it.
            closed_slots += (0..4)
                .filter(|&i| i != slot && s.mapping(i).is_none())
                .count() as u64;
        },
    );
    let c = kernel.counters();
    eprintln!(
        "P38 L1: captured {}, lost {}, mapping {len} B, words compared {words} ({WHOLE_FRAMES} frames whole), mismatches {mismatches}, maps {}, mappings alive {}, EXPBUF {}",
        run.captured.len(),
        run.lost,
        c.maps,
        c.mappings,
        kernel.calls(Op::ExportBuffer)
    );
    assert_eq!(run.stopped, None);
    assert_eq!(run.captured.len(), 300);
    assert_eq!(run.lost, 0);
    assert_eq!(mismatches, 0);
    assert!(closed_slots > 0);
    assert_eq!(len % HEIGHT, 0);
    assert_eq!(c.maps, 4);
    assert_eq!(kernel.calls(Op::MapBuffer), 4);
    assert_eq!(kernel.calls(Op::ExportBuffer), 0);
    finish(&mut kernel, stream);
    // The mappings were dropped before REQBUFS(0), which succeeded.
    let c = kernel.counters();
    assert_eq!((c.mappings, c.ebusy), (0, 0));
    assert_eq!(kernel.live(), 1);
}
