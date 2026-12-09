//! Stage-2 test frame checks, from a consumer's side (pass items 2, 3, 5, 7,
//! 9, 12 and 13). They connect to a PipeWire remote, so each returns at once
//! unless HYPRNUX_CAMERA_TEST_FRAME=1: they run only inside pm's test
//! frame, against its daemon (`--pipeline virtual`) and relay, one at a
//! time (`--test-threads=1`). FRAME-CHECKLIST.md in the lane's results has
//! the commands and the relay-side lines they go with.
//!
//! The virtual stamp read back: a solid block at x0,y0, 64 px wide, full
//! height, luma k*256/8+16 with k = seq mod 8 and neutral chroma; frame n
//! has its pts n periods after the first.

// A test unwraps freely (clippy.toml allows it in #[test] functions; these
// helpers are test code too).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io::Cursor;
use std::rc::Rc;
use std::time::{Duration, Instant};

use pipewire as pw;
use pw::context::ContextRc;
use pw::core::{CoreRc, PW_ID_CORE};
use pw::main_loop::MainLoopRc;
use pw::node::{Node, NodeListener};
use pw::properties::PropertiesBox;
use pw::spa;
use pw::stream::{StreamFlags, StreamListener, StreamRc, StreamState};
use pw::types::ObjectType;
use spa::buffer::meta::MetaHeader;
use spa::buffer::DataType;
use spa::param::format::{FormatProperties, MediaSubtype, MediaType};
use spa::param::video::VideoFormat;
use spa::param::ParamType;
use spa::pod::serialize::PodSerializer;
use spa::pod::{Object, Pod, Property, PropertyFlags, Value};
use spa::utils::{Direction, Fraction, Id, Rectangle, SpaTypes};

/// 200/7 fps, the virtual camera's top rate at 1280x720.
const PERIOD_NS: i64 = 35_000_000;
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const STAMP: usize = 64;
const FRAMES: usize = 300;

fn frame() -> bool {
    std::env::var_os("HYPRNUX_CAMERA_TEST_FRAME").is_some_and(|v| v == "1")
}

struct Remote {
    main_loop: MainLoopRc,
    _context: ContextRc,
    core: CoreRc,
}

impl Remote {
    /// The remote of the standard environment, as the relay finds it.
    fn new() -> Self {
        pw::init();
        let main_loop = MainLoopRc::new(None).unwrap();
        let context = ContextRc::new(&main_loop, None).unwrap();
        let core = context.connect_rc(None).unwrap();
        Self {
            main_loop,
            _context: context,
            core,
        }
    }

    /// Runs the loop until something quits it; false when `limit` passed
    /// first (a deadline, so a broken frame fails instead of hanging).
    fn run(&self, limit: Duration) -> bool {
        let late = Rc::new(Cell::new(false));
        let (flag, main_loop) = (late.clone(), self.main_loop.clone());
        let deadline = self.main_loop.loop_().add_timer(move |_| {
            flag.set(true);
            main_loop.quit();
        });
        deadline
            .update_timer(Some(limit), None)
            .into_result()
            .unwrap();
        self.main_loop.run();
        !late.get()
    }

    /// Waits until the remote has answered everything sent before.
    fn roundtrip(&self) {
        let pending = self.core.sync(0).unwrap();
        let main_loop = self.main_loop.clone();
        let _listener = self
            .core
            .add_listener_local()
            .done(move |id, seq| {
                if id == PW_ID_CORE && seq == pending {
                    main_loop.quit();
                }
            })
            .register();
        assert!(
            self.run(Duration::from_secs(5)),
            "the remote did not answer"
        );
    }

    /// The full properties of every Video/Source node, as pw-dump shows
    /// them (bound, not the registry's subset).
    fn video_sources(&self) -> Vec<BTreeMap<String, String>> {
        let registry = self.core.get_registry_rc().unwrap();
        let weak = registry.downgrade();
        let found = Rc::new(RefCell::new(Vec::new()));
        let bound: Rc<RefCell<Vec<(Node, NodeListener)>>> = Rc::default();
        let (sink, keep) = (found.clone(), bound.clone());
        let _listener = registry
            .add_listener_local()
            .global(move |global| {
                let source = global.type_ == ObjectType::Node
                    && global
                        .props
                        .is_some_and(|props| props.get("media.class") == Some("Video/Source"));
                let Some(registry) = weak.upgrade().filter(|_| source) else {
                    return;
                };
                let node: Node = registry.bind(global).unwrap();
                let sink = sink.clone();
                let listener = node
                    .add_listener_local()
                    .info(move |info| {
                        if let Some(props) = info.props() {
                            let props = props.iter().map(|(k, v)| (k.into(), v.into()));
                            sink.borrow_mut().push(props.collect());
                        }
                    })
                    .register();
                keep.borrow_mut().push((node, listener));
            })
            .register();
        // The globals, then the bound nodes' info.
        self.roundtrip();
        self.roundtrip();
        found.take()
    }

    /// The one Hyprnux camera node's name.
    fn camera(&self) -> String {
        let cameras: Vec<_> = self
            .video_sources()
            .into_iter()
            .filter(|props| {
                props
                    .get("node.name")
                    .is_some_and(|name| name.starts_with("hyprnux-camera"))
            })
            .collect();
        assert_eq!(cameras.len(), 1, "{cameras:?}");
        cameras[0]["node.name"].clone()
    }
}

/// What one consumer saw.
#[derive(Default, Debug)]
struct Seen {
    data: Option<DataType>,
    /// (header seq, pts, stamp luma) per frame read.
    frames: Vec<(u64, i64, u8)>,
    /// Indices in `frames` of the frames whose header carries DISCONT: each
    /// starts a run with its own sequence-to-pts relation (a new daemon
    /// stream, test frame r8).
    runs: Vec<usize>,
    /// Indices in `frames` of the first frame read after this consumer's
    /// own stream came back to Streaming (its link was rebuilt, test frame
    /// r9): each starts a run too, flagged or not.
    restarts: Vec<usize>,
    /// The stream came back to Streaming after frames were read.
    restart_pending: bool,
    torn: usize,
    started: Option<Instant>,
    elapsed: Duration,
}

impl Seen {
    /// Buffers read, whole or torn: what ends each loop, so a torn stream
    /// fails in seconds with its torn count instead of reaching a deadline.
    fn read(&self) -> usize {
        self.frames.len() + self.torn
    }

    /// Frames per second over the frames read, on the consumer's clock.
    fn fps(&self) -> f64 {
        self.frames.len().saturating_sub(1) as f64 / self.elapsed.as_secs_f64()
    }

    /// Frames whose stamp does not match their pts, and pts gaps over 1.5
    /// periods. The pts is judged against the first frame of its run: a
    /// frame marked DISCONT starts a new run, since a new daemon stream has
    /// its own sequence-to-pts relation, and so does the first frame after
    /// the consumer's own stream came back to Streaming (r9).
    fn mismatches(&self) -> (usize, usize) {
        let mut base = None;
        let stale = self
            .frames
            .iter()
            .enumerate()
            .filter(|&(index, &(seq, pts, luma))| {
                if base.is_none() || self.runs.contains(&index) || self.restarts.contains(&index) {
                    base = Some((seq, pts));
                }
                let (seq0, pts0) = base.unwrap();
                let n = i128::from(seq) - i128::from(seq0);
                i128::from(pts - pts0) != n * i128::from(PERIOD_NS) || luma != gray(seq)
            })
            .count();
        let gaps = self
            .frames
            .windows(2)
            .filter(|pair| (pair[1].1 - pair[0].1) * 2 > PERIOD_NS * 3)
            .count();
        (stale, gaps)
    }
}

fn gray(seq: u64) -> u8 {
    u8::try_from((seq % 8) * 256 / 8 + 16).unwrap()
}

/// The stamp's luma if the block is solid on every row of the luma plane
/// and neutral on every row of the chroma plane (NV12), None if torn. The
/// chroma plane is the second block, or follows the luma rows in the only
/// block (MemFd with a packed layout, finding F2).
fn stamp(buffer: &mut pw::buffer::Buffer<'_>) -> Option<u8> {
    let datas = buffer.datas_mut();
    let rows = HEIGHT as usize;
    let (chroma, skip) = if datas.len() == 1 { (0, rows) } else { (1, 0) };
    let mut solid = |index: usize, skip: usize, rows: usize, want: Option<u8>| {
        let data = datas.get_mut(index)?;
        let (offset, stride) = (data.chunk().offset(), data.chunk().stride());
        let stride = usize::try_from(stride).ok()?;
        let offset = offset as usize + skip * stride;
        let bytes = data.data()?;
        let first = *bytes.get(offset)?;
        let value = want.unwrap_or(first);
        (0..rows)
            .all(|row| {
                let start = offset + row * stride;
                bytes
                    .get(start..start + STAMP)
                    .is_some_and(|line| line.iter().all(|&b| b == value))
            })
            .then_some(value)
    };
    let luma = solid(0, 0, rows, None)?;
    solid(chroma, skip, rows / 2, Some(128))?;
    Some(luma)
}

fn serialize(value: &Value) -> Vec<u8> {
    PodSerializer::serialize(Cursor::new(Vec::new()), value)
        .unwrap()
        .0
        .into_inner()
}

/// NV12 1280x720 at 200/7; with `dmabuf`, also the LINEAR modifier.
fn format(dmabuf: bool) -> Vec<u8> {
    let id = |key: FormatProperties, id: u32| Property::new(key.as_raw(), Value::Id(Id(id)));
    let mut properties = vec![
        id(FormatProperties::MediaType, MediaType::Video.as_raw()),
        id(FormatProperties::MediaSubtype, MediaSubtype::Raw.as_raw()),
        id(FormatProperties::VideoFormat, VideoFormat::NV12.as_raw()),
        Property::new(
            FormatProperties::VideoSize.as_raw(),
            Value::Rectangle(Rectangle {
                width: WIDTH,
                height: HEIGHT,
            }),
        ),
        Property::new(
            FormatProperties::VideoFramerate.as_raw(),
            Value::Fraction(Fraction { num: 200, denom: 7 }),
        ),
    ];
    if dmabuf {
        properties.push(Property {
            key: FormatProperties::VideoModifier.as_raw(),
            flags: PropertyFlags::MANDATORY,
            value: Value::Long(0),
        });
    }
    serialize(&Value::Object(Object {
        type_: SpaTypes::ObjectParamFormat.as_raw(),
        id: ParamType::EnumFormat.as_raw(),
        properties,
    }))
}

/// Buffers accepting MemFd data only.
fn memfd_buffers() -> Vec<u8> {
    serialize(&Value::Object(Object {
        type_: SpaTypes::ObjectParamBuffers.as_raw(),
        id: ParamType::Buffers.as_raw(),
        properties: vec![Property::new(
            spa::sys::SPA_PARAM_BUFFERS_dataType,
            Value::Int(1 << spa::sys::SPA_DATA_MemFd),
        )],
    }))
}

/// A spa_meta_header on every buffer, asked once the format is set, as
/// pipewiresrc asks it. A link's buffers carry only the metas both ports
/// ask, so without it no frame has a header and each one counts as torn.
fn meta_header() -> Vec<u8> {
    let size = std::mem::size_of::<spa::sys::spa_meta_header>();
    serialize(&Value::Object(Object {
        type_: SpaTypes::ObjectParamMeta.as_raw(),
        id: ParamType::Meta.as_raw(),
        properties: vec![
            Property::new(
                spa::sys::SPA_PARAM_META_type,
                Value::Id(Id(spa::sys::SPA_META_Header)),
            ),
            Property::new(
                spa::sys::SPA_PARAM_META_size,
                Value::Int(i32::try_from(size).unwrap()),
            ),
        ],
    }))
}

/// How a consumer asks.
#[derive(Clone, Copy, Debug)]
enum Ask {
    /// DmaBuf LINEAR first, MemFd after: what Firefox does.
    DmaBufFirst,
    /// The format without a modifier: MemFd.
    MemFd,
    /// DmaBuf LINEAR first in the format, but buffers of MemFd only.
    MemFdBuffers,
}

struct Consumer {
    stream: StreamRc,
    _listener: StreamListener<()>,
    seen: Rc<RefCell<Seen>>,
}

/// A consumer of `node` that reads up to `frames` frames, calling `read`
/// with the count after each.
fn consume(
    remote: &Remote,
    node: &str,
    ask: Ask,
    frames: usize,
    read: Rc<dyn Fn(usize)>,
) -> Consumer {
    consume_with(remote, node, ask, frames, read, None)
}

/// The buffers a holding consumer keeps, oldest first, with when each came.
#[derive(Default)]
struct Holding {
    buffers: VecDeque<(Instant, pw::buffer::Buffer<'static>)>,
    /// The most buffers held at once.
    most: usize,
    /// Held buffers PipeWire took back (remove_buffer): forgotten, never
    /// queued back.
    lost: usize,
}

impl Holding {
    /// Gives back (drop queues to the stream) every buffer held `hold` or
    /// longer; how long until the next one is due, if one is held.
    fn give_back(&mut self, hold: Duration) -> Option<Duration> {
        while self
            .buffers
            .front()
            .is_some_and(|(at, _)| at.elapsed() >= hold)
        {
            self.buffers.pop_front();
        }
        let next = self.buffers.front()?.0.elapsed();
        Some(hold.saturating_sub(next).max(Duration::from_micros(1)))
    }
}

/// Gives every held buffer back when dropped; declared after the consumer,
/// it runs before the consumer's stream goes, on unwinding too.
struct GiveBack(Rc<RefCell<Holding>>);

impl Drop for GiveBack {
    fn drop(&mut self) {
        if let Ok(mut holding) = self.0.try_borrow_mut() {
            holding.buffers.clear();
        }
    }
}

/// `consume`, and with `keep` each frame read stays out of the stream in
/// `keep` instead of going back at once.
fn consume_with(
    remote: &Remote,
    node: &str,
    ask: Ask,
    frames: usize,
    read: Rc<dyn Fn(usize)>,
    keep: Option<Rc<RefCell<Holding>>>,
) -> Consumer {
    let mut props = PropertiesBox::new();
    for (key, value) in [
        ("media.type", "Video"),
        ("media.category", "Capture"),
        ("media.role", "Camera"),
        ("target.object", node),
    ] {
        props.insert(key, value);
    }
    let stream = StreamRc::new(remote.core.clone(), "hyprnux-frame-consumer", props).unwrap();
    let seen = Rc::new(RefCell::new(Seen::default()));
    let record = seen.clone();
    let taken = keep.clone();
    let restarted = seen.clone();
    let listener = stream
        .add_local_listener::<()>()
        .state_changed(move |_, _, old, new| {
            eprintln!("consumer: {old:?} -> {new:?}");
            if matches!(new, StreamState::Streaming) {
                if let Ok(mut seen) = restarted.try_borrow_mut() {
                    seen.restart_pending = !seen.frames.is_empty();
                }
            }
        })
        .param_changed(move |stream, _, id, pod| {
            if id == ParamType::Format.as_raw() && pod.is_some() {
                let mut asked = vec![meta_header()];
                if let Ask::MemFdBuffers = ask {
                    asked.push(memfd_buffers());
                }
                let mut pods: Vec<&Pod> = asked
                    .iter()
                    .map(|bytes| Pod::from_bytes(bytes).unwrap())
                    .collect();
                stream.update_params(&mut pods).unwrap();
            }
        })
        .process(move |stream, _| {
            let Some(mut buffer) = stream.dequeue_buffer() else {
                return;
            };
            let mut seen = record.borrow_mut();
            if seen.read() == frames {
                return;
            }
            let started = *seen.started.get_or_insert_with(Instant::now);
            seen.elapsed = started.elapsed();
            seen.data = buffer.datas_mut().first().map(|data| data.type_());
            let header = buffer.find_meta::<MetaHeader>().map(|h| {
                let discont = h.as_raw().flags & spa::sys::SPA_META_HEADER_FLAG_DISCONT != 0;
                (h.seq(), h.pts(), discont)
            });
            match (header, stamp(&mut buffer)) {
                (Some((seq, pts, discont)), Some(luma)) => {
                    let index = seen.frames.len();
                    if discont {
                        seen.runs.push(index);
                    }
                    if std::mem::take(&mut seen.restart_pending) {
                        seen.restarts.push(index);
                    }
                    seen.frames.push((seq, pts, luma));
                }
                _ => seen.torn += 1,
            }
            let count = seen.read();
            drop(seen);
            if let Some(keep) = &keep {
                // SAFETY: the buffer borrows the stream only to queue itself
                // back when dropped. The stream (the consumer's StreamRc)
                // outlives every held buffer: the test gives them all back
                // before it disconnects the stream, `GiveBack` does the same
                // on unwinding, and the buffers PipeWire takes back
                // (remove_buffer, below) are forgotten, never queued.
                let buffer = unsafe {
                    std::mem::transmute::<pw::buffer::Buffer<'_>, pw::buffer::Buffer<'static>>(
                        buffer,
                    )
                };
                let mut keep = keep.borrow_mut();
                keep.buffers.push_back((Instant::now(), buffer));
                keep.most = keep.most.max(keep.buffers.len());
            }
            read(count);
        })
        .remove_buffer(move |_, _, _| {
            if let Some(taken) = &taken {
                let mut taken = taken.borrow_mut();
                let lost = taken.buffers.len();
                taken.buffers.drain(..).for_each(std::mem::forget);
                taken.lost += lost;
            }
        })
        .register()
        .unwrap();
    let pods: Vec<Vec<u8>> = match ask {
        Ask::DmaBufFirst | Ask::MemFdBuffers => vec![format(true), format(false)],
        Ask::MemFd => vec![format(false)],
    };
    let mut params: Vec<&Pod> = pods
        .iter()
        .map(|pod| Pod::from_bytes(pod).unwrap())
        .collect();
    stream
        .connect(
            Direction::Input,
            None,
            StreamFlags::AUTOCONNECT | StreamFlags::MAP_BUFFERS,
            &mut params,
        )
        .unwrap();
    Consumer {
        stream,
        _listener: listener,
        seen,
    }
}

/// Quits the loop once the consumer has read `frames`.
fn quit_at(remote: &Remote, frames: usize) -> Rc<dyn Fn(usize)> {
    let main_loop = remote.main_loop.clone();
    Rc::new(move |count| {
        if count == frames {
            main_loop.quit();
        }
    })
}

fn report(name: &str, seen: &Seen) {
    let (stale, gaps) = seen.mismatches();
    println!(
        "{name}: data={:?} frames={} fps={:.2} torn={} stale={stale} gaps={gaps}",
        seen.data,
        seen.frames.len(),
        seen.fps(),
        seen.torn
    );
}

fn fds() -> usize {
    std::fs::read_dir("/proc/self/fd").unwrap().count()
}

/// Item 2: the node's properties; its node.name is printed so the frame
/// compares it across 3 relay restarts.
#[test]
fn the_node_shows_its_properties() {
    if !frame() {
        return;
    }
    let remote = Remote::new();
    let name = remote.camera();
    let sources = remote.video_sources();
    let props = sources
        .iter()
        .find(|p| p.get("node.name") == Some(&name))
        .unwrap();
    assert_eq!(props["media.class"], "Video/Source");
    assert_eq!(props["media.role"], "Camera");
    assert_eq!(props["node.description"], "Hyprnux Camera");
    println!("node.name={name}");
}

/// Items 3, 5 and 13: one consumer per data type reads 300 stamped frames
/// at 1280x720, at ≥ 25 fps, each stamp matching its pts.
#[test]
fn each_data_type_reads_stamped_frames() {
    if !frame() {
        return;
    }
    let remote = Remote::new();
    let node = remote.camera();
    for (ask, data) in [
        (Ask::DmaBufFirst, DataType::DmaBuf),
        (Ask::MemFd, DataType::MemFd),
    ] {
        let consumer = consume(&remote, &node, ask, FRAMES, quit_at(&remote, FRAMES));
        let in_time = remote.run(Duration::from_secs(30));
        consumer.stream.disconnect().unwrap();
        let seen = consumer.seen.borrow();
        report(&format!("{ask:?}"), &seen);
        assert!(in_time, "{ask:?}: too slow");
        assert_eq!(seen.data, Some(data), "{ask:?}");
        assert_eq!((seen.torn, seen.mismatches()), (0, (0, 0)), "{ask:?}");
        assert!(seen.fps() >= 25.0, "{ask:?}: {:.2} fps", seen.fps());
    }
}

/// Item 12: Firefox's way first, then a follower with MemFd buffers only;
/// both read 300 frames of the one capture, stamps equal frame by frame.
#[test]
fn two_followers_share_one_capture() {
    if !frame() {
        return;
    }
    let remote = Remote::new();
    let node = remote.camera();
    // The loop quits at the first's first frame, then when both are full.
    let (main_loop, full) = (remote.main_loop.clone(), Rc::new(Cell::new(0)));
    let hook = |frames: usize, wake: usize| -> Rc<dyn Fn(usize)> {
        let (main_loop, full) = (main_loop.clone(), full.clone());
        Rc::new(move |count| {
            full.set(full.get() + usize::from(count == frames));
            if count == wake || full.get() == 2 {
                main_loop.quit();
            }
        })
    };
    let first = consume(
        &remote,
        &node,
        Ask::DmaBufFirst,
        FRAMES * 2,
        hook(FRAMES * 2, 1),
    );
    assert!(
        remote.run(Duration::from_secs(10)),
        "no first frame (torn={})",
        first.seen.borrow().torn
    );
    let second = consume(&remote, &node, Ask::MemFdBuffers, FRAMES, hook(FRAMES, 0));
    let in_time = remote.run(Duration::from_secs(60));
    let (a, b) = (first.seen.borrow(), second.seen.borrow());
    report("first", &a);
    report("second", &b);
    assert!(in_time, "the followers stalled");
    let by_seq: HashMap<u64, u8> = a.frames.iter().map(|&(seq, _, luma)| (seq, luma)).collect();
    let shared = b
        .frames
        .iter()
        .filter(|(seq, _, _)| by_seq.contains_key(seq));
    assert!(shared.clone().count() >= FRAMES - 1);
    assert!(shared
        .into_iter()
        .all(|(seq, _, luma)| by_seq[seq] == *luma));
    assert_eq!((a.torn, a.mismatches()), (0, (0, 0)));
    assert_eq!((b.torn, b.mismatches()), (0, (0, 0)));
}

/// Item 7, consumer side: 100 link/unlink cycles, each up to its first
/// frame, leave this process's descriptor count where it was. The relay's
/// own `TEST-FRAME item=7` line has the stream-on and fd sides.
#[test]
fn hundred_link_cycles_end_where_they_started() {
    if !frame() {
        return;
    }
    let remote = Remote::new();
    let node = remote.camera();
    remote.roundtrip();
    let before = fds();
    for cycle in 0..100 {
        let consumer = consume(&remote, &node, Ask::DmaBufFirst, 1, quit_at(&remote, 1));
        assert!(
            remote.run(Duration::from_secs(5)),
            "cycle {cycle}: no frame"
        );
        consumer.stream.disconnect().unwrap();
    }
    remote.roundtrip();
    assert_eq!(fds(), before);
}

/// Item 9, consumer side: a consumer keeps each buffer 3 frame periods
/// before giving it back, over 300 frames. What it saw is printed (frames,
/// the largest gap between presentation stamps in periods, torn and stale
/// stamps); frames it misses are the relay's and the daemon's to count
/// (their `TEST-FRAME item=9` lines: no capture gap, skips counted). It
/// asserts that the stream never stalls and that every frame it read is
/// whole and in time.
#[test]
fn a_holding_consumer_starves_nothing() {
    if !frame() {
        return;
    }
    let remote = Remote::new();
    let node = remote.camera();
    let hold = Duration::from_nanos(u64::try_from(3 * PERIOD_NS).unwrap());
    let holding = Rc::new(RefCell::new(Holding::default()));
    let main_loop = remote.main_loop.clone();
    let wake: Rc<dyn Fn(usize)> = Rc::new(move |_| main_loop.quit());
    let consumer = consume_with(
        &remote,
        &node,
        Ask::DmaBufFirst,
        FRAMES,
        wake,
        Some(holding.clone()),
    );
    let _give_back_on_unwind = GiveBack(holding.clone());
    // The loop wakes at each frame and when the oldest held buffer is due.
    let due = {
        let (holding, main_loop) = (holding.clone(), remote.main_loop.clone());
        remote.main_loop.loop_().add_timer(move |_| {
            holding.borrow_mut().give_back(hold);
            main_loop.quit();
        })
    };
    while consumer.seen.borrow().read() < FRAMES {
        let next = holding.borrow_mut().give_back(hold);
        due.update_timer(next, None).into_result().unwrap();
        let (read, torn) = {
            let seen = consumer.seen.borrow();
            (seen.read(), seen.torn)
        };
        assert!(
            remote.run(Duration::from_secs(5)),
            "the stream stalled after {read} buffers (torn={torn})"
        );
    }
    due.update_timer(None, None).into_result().unwrap();
    holding.borrow_mut().buffers.clear();
    consumer.stream.disconnect().unwrap();

    let seen = consumer.seen.borrow();
    let holding = holding.borrow();
    report("holding", &seen);
    let largest = seen
        .frames
        .windows(2)
        .map(|pair| pair[1].1 - pair[0].1)
        .max()
        .unwrap_or(0);
    println!(
        "holding: largest_gap={:.2} periods held_most={} held_lost={}",
        largest as f64 / PERIOD_NS as f64,
        holding.most,
        holding.lost
    );
    let (stale, _) = seen.mismatches();
    assert_eq!((seen.torn, stale, holding.lost), (0, 0, 0));
}

/// Item 12f (test frame r6): while a first follower streams, a second one
/// links and never gives a buffer back (as a client whose format change
/// failed). The relay cuts the second link once no buffer came back for 28
/// frames, so the first follower's largest gap stays under 60 periods
/// instead of the silent client's whole life. It prints `silent: first
/// frames=.. largest_gap=<x.xx> periods second_held=<n> second_lost=<n>
/// discont=<n> discont_at=[..] restart_at=[..]`: the indices of the frames
/// flagged DISCONT and of the first frame after the first follower's own
/// stream came back to Streaming. Stale is judged per run of frames, a run
/// starting at either.
#[test]
fn a_silent_follower_freezes_no_one() {
    if !frame() {
        return;
    }
    const FIRST: usize = 150;
    let remote = Remote::new();
    let node = remote.camera();
    let main_loop = remote.main_loop.clone();
    let wake: Rc<dyn Fn(usize)> = Rc::new(move |count| {
        if count == 1 || count == FIRST {
            main_loop.quit();
        }
    });
    let first = consume(&remote, &node, Ask::DmaBufFirst, FIRST, wake);
    assert!(
        remote.run(Duration::from_secs(10)),
        "no first frame (torn={})",
        first.seen.borrow().torn
    );
    let silent = Rc::new(RefCell::new(Holding::default()));
    let second = consume_with(
        &remote,
        &node,
        Ask::DmaBufFirst,
        FRAMES,
        Rc::new(|_: usize| {}),
        Some(silent.clone()),
    );
    let _give_back_on_unwind = GiveBack(silent.clone());
    let in_time = remote.run(Duration::from_secs(30));
    silent.borrow_mut().buffers.clear();
    second.stream.disconnect().unwrap();
    first.stream.disconnect().unwrap();

    let seen = first.seen.borrow();
    let silent = silent.borrow();
    report("first", &seen);
    let largest = seen
        .frames
        .windows(2)
        .map(|pair| pair[1].1 - pair[0].1)
        .max()
        .unwrap_or(0);
    println!(
        "silent: first frames={} largest_gap={:.2} periods second_held={} second_lost={} discont={} \
         discont_at={:?} restart_at={:?}",
        seen.frames.len(),
        largest as f64 / PERIOD_NS as f64,
        silent.most,
        silent.lost,
        seen.runs.len(),
        seen.runs,
        seen.restarts
    );
    assert!(in_time, "the first follower stalled");
    assert!(silent.most >= 1, "the second follower never got a buffer");
    let (stale, _) = seen.mismatches();
    assert_eq!((seen.torn, stale), (0, 0));
    assert!(largest < 60 * PERIOD_NS, "largest gap {largest} ns");
}
