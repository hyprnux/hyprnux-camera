//! The PipeWire side (design §5): one main loop serves the node (a DRIVER
//! output stream whose buffers the relay allocates), the daemon's socket,
//! the socket directory's inotify watch, the user's settings folders' watch,
//! the seat channel and the signals. Nothing wakes up while idle: every
//! source is an fd.
//!
//! Re-entrancy: libpipewire may emit stream events from inside a stream
//! call (connect, queue, trigger). So the state is borrowed only around
//! plain logic; stream calls run after the borrow ends ([`flush`]), and
//! objects are created or destroyed only in [`reconcile`], an event source
//! of its own, never inside their own callbacks.

use std::cell::{OnceCell, RefCell};
use std::os::fd::OwnedFd;
use std::rc::Rc;

use anyhow::{Context, Result};
use hyprnux_camera_stack_proto::{CameraInfo, Connection, Layout, SocketPath};
use hyprnux_camera_stack_uapi::{monotonic_ns, FolderWatch, UDMABUF_DEVICE};
use inotify::{Inotify, WatchMask};
use pipewire::context::ContextRc;
use pipewire::core::{CoreRc, Listener as CoreListener};
use pipewire::loop_::{EventSource, IoSource, Signal};
use pipewire::main_loop::MainLoopRc;
use pipewire::properties::PropertiesBox;
use pipewire::registry::{GlobalObject, Listener as RegistryListener, RegistryRc};
use pipewire::spa::param::ParamType;
use pipewire::spa::pod::Pod;
use pipewire::spa::support::system::IoFlags;
use pipewire::spa::utils::dict::DictRef;
use pipewire::spa::utils::Direction;
use pipewire::stream::{Stream, StreamFlags, StreamListener, StreamRc, StreamState};
use pipewire::types::ObjectType;

use crate::ffi::{self, PwBuffer};
use crate::flow::{Delivery, Disconnect, Flow, LinkEvent, Links, Output};
use crate::options::{self, UserSettings};
use crate::params::{meta_header, Fixed, MinSizeState, Offer};
use crate::peers::{Peers, Step};
use crate::ring::Allocator;
use crate::seat;
use hyprnux_camera_stack_sensor::config::{self, Folders};
use hyprnux_camera_stack_sensor::settings::MinSize;

/// The exit status when the daemon refuses our protocol version
/// (EX_PROTOCOL): systemd restarts the relay on the upgraded binary (§5).
pub const EXIT_VERSION: u8 = 76;

const LOG: &str = "hyprnux-camera-stack-relay";

/// Above the v4l2 and loopback nodes, which WirePlumber ranks lower [to be
/// read in the test frame's pw-dump].
const PRIORITY_SESSION: &str = "2000";

/// The published node.
struct Node {
    camera: CameraInfo,
    /// Dropped before the stream: no callback runs during its destruction.
    _listener: StreamListener<()>,
    stream: StreamRc,
}

/// Stream calls the flow asked for, run once the state is released.
#[derive(Default)]
struct Pending {
    queue: Vec<PwBuffer>,
    trigger: bool,
}

/// The flow's [`Output`]: stamps the buffer (plain memory) and defers the
/// stream calls.
struct Graph<'a> {
    buffers: &'a [PwBuffer],
    pending: &'a mut Pending,
    /// The fixed format's layout, the one consumers read
    /// ([`Fixed::layout`]).
    publish: Option<Layout>,
}

impl Output for Graph<'_> {
    fn queue(&mut self, delivery: &Delivery<'_>) -> bool {
        let Some(buffer) = self.buffers.get(delivery.index).copied() else {
            return false;
        };
        // A MemFd ring whose packed layout is not the linear one the daemon
        // wrote: the frame moves in place to the packed layout.
        let layout = match delivery.publish(self.publish) {
            Ok(layout) => layout,
            Err(error) => {
                eprintln!("{LOG}: frame not repacked: {error}");
                return false;
            }
        };
        buffer.stamp(&Delivery {
            layout: &layout,
            ..*delivery
        });
        self.pending.queue.push(buffer);
        true
    }

    fn trigger(&mut self) {
        self.pending.trigger = true;
    }
}

struct State {
    socket: SocketPath,
    allocator: Allocator,
    flow: Flow,
    links: Links,
    /// Every link of the graph, from the registry, and the peers cut.
    peers: Peers,
    /// logind: our uid owns the seat's active session.
    seat_active: bool,
    /// The daemon refused Hello: wait for the seat or the socket to change.
    refused: bool,
    daemon_io: Option<IoSource<'static, OwnedFd>>,
    /// The user's settings folders' watch (PARITY C.1), and whether its
    /// read failed: [`reconcile`] then drops it, outside its callback.
    settings_io: Option<IoSource<'static, FolderWatch>>,
    settings_failed: bool,
    node: Option<Node>,
    /// Destroy the node and publish it again under the same name: the last
    /// step to get back buffers a cut peer kept (test frame r7, T12s).
    rebuild: bool,
    /// Buffer sets announced again: each re-announce sends a Buffers pod
    /// that differs from the one in force (test frame r8, T12s).
    announces: u32,
    offer: Option<Offer>,
    fixed: Option<Fixed>,
    /// The three levels' folders, read for `min-size` (PARITY A.21).
    folders: Folders,
    /// `min-size` as the files say and as the node offers it.
    min_size: MinSizeState,
    /// A `min-size` change asks for the node again: [`Shared::notices`]
    /// wakes [`reconcile`] once.
    republish: bool,
    /// The node's buffers, by ring index.
    buffers: Vec<PwBuffer>,
    pending: Pending,
    test_frame: bool,
    exit: u8,
}

impl State {
    fn graph(&mut self) -> (&mut Flow, Graph<'_>) {
        let graph = Graph {
            buffers: &self.buffers,
            pending: &mut self.pending,
            publish: self.fixed.map(|fixed| fixed.layout),
        };
        (&mut self.flow, graph)
    }

    /// Takes back every buffer consumers released (no stream event).
    fn reclaim(&mut self) {
        let Some(node) = &self.node else {
            return;
        };
        reclaim(&self.buffers, &mut self.flow, || ffi::dequeue(&node.stream));
    }

    fn settle(&mut self) {
        self.reclaim();
        let (flow, mut graph) = self.graph();
        flow.settle(&mut graph);
    }

    /// The stream's process event: for the driving node, a graph cycle
    /// ended. One more cycle with no frame follows when the flow asks for
    /// it ([`Flow::drain`]); it runs once this one is over, never on top.
    fn cycle_ended(&mut self) {
        self.settle();
        let (flow, mut graph) = self.graph();
        flow.drain(&mut graph);
    }

    fn link(&mut self, event: LinkEvent) {
        self.reclaim();
        let Some(camera) = self.node.as_ref().map(|node| node.camera.id.clone()) else {
            return;
        };
        let want = self.links.apply(event, &camera);
        let (flow, mut graph) = self.graph();
        flow.set_want(want, &mut graph);
    }

    /// The Format param: checked against the offer; the Buffers and Meta
    /// params to set, if it is ours.
    fn format(&mut self, pod: Option<&Pod>) -> Option<Vec<Vec<u8>>> {
        let fixed = match (pod, &self.offer) {
            (Some(pod), Some(offer)) => match offer.fixed(pod) {
                Ok(fixed) => Some(fixed),
                Err(error) => {
                    eprintln!("{LOG}: format refused: {error}");
                    None
                }
            },
            _ => None,
        };
        self.fixed = fixed;
        self.link(LinkEvent::Fixed(fixed.map(|f| (f.ring_layout(), f.rate))));
        // The last consumer left: a `min-size` change that waited goes now.
        if fixed.is_none() && self.node.is_some() && self.min_size.idle() {
            self.republish("the stream closed");
        }
        self.buffer_params()
    }

    /// The files read again after a change of the user's folder: a new
    /// `min-size` publishes the node again now, or once no consumer holds
    /// a format (never during a stream).
    fn read_min_size(&mut self) {
        let wanted = config::merge(&self.folders.read()).min_size();
        let busy = self.fixed.is_some();
        if self.min_size.read(wanted, busy) {
            if self.node.is_some() {
                self.republish("min-size changed");
            }
        } else if busy && self.min_size.waiting() {
            eprintln!(
                "{LOG}: min-size {} applies when the stream closes",
                wanted.word()
            );
        }
    }

    /// Publishes the node again, with the sizes of the files' `min-size`.
    fn republish(&mut self, why: &str) {
        eprintln!("{LOG}: {why}: node published again for min-size");
        self.rebuild = true;
        self.republish = true;
    }

    /// The Buffers and Meta params of the fixed format, as last announced.
    fn buffer_params(&self) -> Option<Vec<Vec<u8>>> {
        let fixed = self.fixed?;
        match (fixed.buffers_for(self.announces), meta_header()) {
            (Ok(buffers), Ok(meta)) => Some(vec![buffers, meta]),
            (Err(error), _) | (_, Err(error)) => {
                eprintln!("{LOG}: {error}");
                None
            }
        }
    }

    /// What a re-announce sends: the EnumFormat pods of the current announce
    /// ([`Offer::enum_formats_for`], led by the format in force on an odd
    /// one), then the Buffers and Meta params. A Buffers change alone
    /// renegotiated nothing (test frame r9, T12s); a changed EnumFormat list
    /// makes PipeWire negotiate the links again, so the followers get a
    /// Format and a new buffer set on the same node and links.
    fn renegotiation_params(&self) -> Option<Vec<Vec<u8>>> {
        let formats = self
            .offer
            .as_ref()?
            .enum_formats_for(self.fixed.as_ref(), self.announces);
        match formats {
            Ok(mut pods) => {
                pods.extend(self.buffer_params()?);
                Some(pods)
            }
            Err(error) => {
                eprintln!("{LOG}: {error}");
                None
            }
        }
    }

    /// add_buffer: a sealed memfd (and its udmabuf) of the ring layout the
    /// daemon writes, described to PipeWire in the fixed layout, kept in the
    /// flow's ring.
    fn add_buffer(&mut self, raw: *mut pipewire::sys::pw_buffer) {
        let (Some(buffer), Some(fixed)) = (PwBuffer::new(raw), self.fixed) else {
            return;
        };
        let ring = fixed.ring_layout();
        let memory = match self.allocator.allocate(&ring) {
            Ok(memory) => memory,
            Err(error) => {
                eprintln!("{LOG}: buffer not allocated: {error}");
                return;
            }
        };
        let fd = match fixed.data {
            crate::params::DataKind::DmaBuf => memory.udmabuf(),
            crate::params::DataKind::MemFd => Some(memory.memfd()),
        };
        let described = fd
            .ok_or("no udmabuf")
            .and_then(|fd| buffer.describe(fd, &fixed));
        if let Err(error) = described {
            eprintln!("{LOG}: buffer not described: {error}");
            return;
        }
        match self.flow.add_buffer(ring, memory) {
            Some(index) => {
                self.buffers.truncate(index);
                self.buffers.push(buffer);
            }
            None => eprintln!("{LOG}: more buffers than daemon slots"),
        }
    }

    fn remove_buffers(&mut self) {
        self.buffers.clear();
        self.flow.clear_ring();
        self.settle();
    }
}

/// Gives the flow back every buffer `dequeue` returns. With no buffer in
/// the ring there is nothing to take back, and the stream may not even be
/// connected: pw_stream_connect emits its CONNECTING state change before it
/// returns, and a dequeue then crashes (test frame r2, F2). So `dequeue` is
/// called only once add_buffer gave the ring a buffer.
fn reclaim(buffers: &[PwBuffer], flow: &mut Flow, mut dequeue: impl FnMut() -> Option<PwBuffer>) {
    if buffers.is_empty() {
        return;
    }
    while let Some(buffer) = dequeue() {
        if let Some(index) = buffers.iter().position(|b| *b == buffer) {
            flow.returned(index);
        }
    }
}

struct Shared {
    state: RefCell<State>,
    main_loop: &'static MainLoopRc,
    core: CoreRc,
    /// The graph's globals: the node's links, to cut one that holds the
    /// ring (test frame r6, 12f).
    registry: RegistryRc,
    wake: OnceCell<EventSource<'static>>,
}

impl Shared {
    /// Runs `f` on the state, then the deferred stream calls and notices.
    fn with<R>(self: &Rc<Self>, f: impl FnOnce(&mut State) -> R) -> R {
        let result = f(&mut self.state.borrow_mut());
        self.flush();
        self.notices();
        result
    }

    fn wake(&self) {
        if let Some(wake) = self.wake.get() {
            wake.signal();
        }
    }

    /// The stream calls the flow asked for, outside any borrow.
    fn flush(&self) {
        let (stream, pending) = {
            let mut state = self.state.borrow_mut();
            let stream = state.node.as_ref().map(|node| node.stream.clone());
            (stream, std::mem::take(&mut state.pending))
        };
        let Some(stream) = stream else {
            return;
        };
        for buffer in pending.queue {
            ffi::queue(&stream, buffer);
        }
        if pending.trigger {
            if let Err(error) = stream.trigger_process() {
                eprintln!("{LOG}: graph cycle not triggered: {error}");
            }
        }
    }

    fn notices(&self) {
        let mut state = self.state.borrow_mut();
        let notices = state.flow.take_notices();
        if notices.stream_closed && state.test_frame {
            print_report(&state.flow);
        }
        if state.flow.version_refused() {
            eprintln!("{LOG}: the daemon refused our protocol version; exiting for a restart");
            state.exit = EXIT_VERSION;
            self.main_loop.quit();
            return;
        }
        // reconcile follows the camera list and the connection: either
        // change must wake it, or the node never follows.
        // A new buffer set must wake the flow too: reconcile settles it
        // once the set is in (the wake runs after this PipeWire dispatch).
        let republish = std::mem::take(&mut state.republish);
        let mut wake = notices.cameras_changed || notices.ring_changed || republish;
        if let Some(why) = notices.disconnected {
            eprintln!("{LOG}: daemon connection ended: {why:?}");
            match why {
                Disconnect::SeatInactive => state.seat_active = false,
                Disconnect::Refused(_) => state.refused = true,
                _ => {}
            }
            wake = true;
        }
        let mut cut = None;
        let mut renegotiate = None;
        if let Some((node, since)) = notices
            .starved
            .and_then(|since| Some((state.node.as_ref()?.stream.node_id(), since)))
        {
            let links = state.peers.count(node);
            match state.peers.starved(node, since) {
                Step::Wait => {}
                Step::Cut { link, peer } => {
                    eprintln!(
                        "{LOG}: no buffer came back for {} frames with {links} links: \
                         link {link} to node {peer} cut, that node refused",
                        crate::flow::STARVED_FRAMES
                    );
                    cut = Some(link);
                }
                Step::Renegotiate => {
                    // An identical pod renegotiates nothing (test frame r8),
                    // nor does a Buffers change alone (r9): the formats are
                    // announced again too, led on odd announces by the
                    // format in force, and the default count alternates.
                    state.announces = state.announces.wrapping_add(1);
                    eprintln!(
                        "{LOG}: the cut gave no buffer back: formats and buffer set announced \
                         again ({} buffers by default, format in force first: {})",
                        crate::params::default_buffers(state.announces),
                        state.announces % 2 == 1
                    );
                    renegotiate = state.renegotiation_params();
                }
                Step::Reconnect => {
                    eprintln!("{LOG}: the new announce gave no buffer back: node published again");
                    state.rebuild = true;
                    wake = true;
                }
            }
        }
        let stream = state.node.as_ref().map(|node| node.stream.clone());
        drop(state);
        if let Some(link) = cut {
            self.destroy_link(link);
        }
        if let (Some(params), Some(stream)) = (renegotiate, stream) {
            // PipeWire negotiates the links again: the Format is set anew
            // and remove_buffer comes for the whole old set
            // (State::remove_buffers drops the ring, the daemon stream on it
            // closes), then add_buffer for the new one.
            let mut pods: Vec<&Pod> = params.iter().filter_map(|b| Pod::from_bytes(b)).collect();
            if let Err(error) = stream.update_params(&mut pods) {
                eprintln!("{LOG}: buffer params not announced again: {error}");
            }
        }
        if wake {
            self.wake();
        }
    }

    /// Asks PipeWire to destroy link global `id` (the node's own port
    /// links: the relay's client may destroy them).
    fn destroy_link(&self, id: u32) {
        if let Err(error) = self.registry.destroy_global(id).into_result() {
            eprintln!("{LOG}: link {id} not cut: {error}");
        }
    }

    /// A registry global: links are booked; a new link from our node to a
    /// refused peer is cut at once.
    fn global(&self, id: u32, props: Option<(u32, u32)>) {
        let Some((output, input)) = props else {
            return;
        };
        let cut = {
            let mut state = self.state.borrow_mut();
            // No node: SPA_ID_INVALID, never a link's output.
            let node = state
                .node
                .as_ref()
                .map_or(u32::MAX, |node| node.stream.node_id());
            state.peers.added(id, output, input, monotonic_ns(), node)
        };
        if let Some(link) = cut {
            eprintln!("{LOG}: link {link} to refused node {input} cut");
            self.destroy_link(link);
        }
    }
}

/// A link global's output and input nodes.
fn link_nodes(global: &GlobalObject<&DictRef>) -> Option<(u32, u32)> {
    if global.type_ != ObjectType::Link {
        return None;
    }
    let props = global.props?;
    let node = |key: &str| props.get(key)?.parse::<u32>().ok();
    Some((node("link.output.node")?, node("link.input.node")?))
}

fn print_report(flow: &Flow) {
    for line in flow.report().lines() {
        eprintln!("{line}");
    }
}

/// Runs the relay until a signal, the loss of PipeWire or of logind, or a
/// version refusal; the exit status.
pub fn run(socket: SocketPath, test_frame: bool) -> Result<u8> {
    pipewire::init();
    eprintln!("{LOG}: libpipewire {}", ffi::library_version());
    let (allocator, missing) = Allocator::open(std::path::Path::new(UDMABUF_DEVICE));
    if let Some(error) = missing {
        eprintln!("{LOG}: {UDMABUF_DEVICE}: {error}; MemFd only");
    }
    let settings = UserSettings::installed();
    let watched = settings.watched();
    let flow = Flow::new(allocator.memory())?.with_settings(settings);
    // The loop lives as long as the process: its sources borrow it 'static.
    let main_loop: &'static MainLoopRc = Box::leak(Box::new(MainLoopRc::new(None)?));
    let mut props = PropertiesBox::new();
    props.insert("application.name", "Hyprnux camera");
    let context = ContextRc::new(main_loop, Some(props))?;
    let core = context
        .connect_rc(None)
        .context("PipeWire remote (XDG_RUNTIME_DIR, PIPEWIRE_RUNTIME_DIR, PIPEWIRE_REMOTE)")?;
    let registry = core.get_registry_rc().context("PipeWire registry")?;
    let socket_dir = socket.as_path().parent().map(ToOwned::to_owned);
    let socket_name = socket.as_path().file_name().map(ToOwned::to_owned);
    let shared = Rc::new(Shared {
        state: RefCell::new(State {
            socket,
            allocator,
            flow,
            links: Links::default(),
            peers: Peers::default(),
            seat_active: false,
            refused: false,
            daemon_io: None,
            settings_io: None,
            settings_failed: false,
            node: None,
            rebuild: false,
            announces: 0,
            offer: None,
            fixed: None,
            folders: Folders::installed(),
            min_size: MinSizeState::default(),
            republish: false,
            buffers: Vec::new(),
            pending: Pending::default(),
            test_frame,
            exit: 0,
        }),
        main_loop,
        core,
        registry,
        wake: OnceCell::new(),
    });
    let loop_ = main_loop.loop_();

    let _registry_listener: RegistryListener = shared
        .registry
        .add_listener_local()
        .global({
            let shared = Rc::clone(&shared);
            move |global| shared.global(global.id, link_nodes(global))
        })
        .global_remove({
            let shared = Rc::clone(&shared);
            move |id| shared.state.borrow_mut().peers.removed(id, monotonic_ns())
        })
        .register();

    let wake = loop_.add_event({
        let shared = Rc::clone(&shared);
        move || reconcile(&shared)
    });
    let _ = shared.wake.set(wake);

    let _core_listener: CoreListener = shared
        .core
        .add_listener_local()
        .error({
            let shared = Rc::clone(&shared);
            move |id, _seq, res, message| {
                eprintln!("{LOG}: PipeWire error on object {id}: {res} {message}");
                if id == pipewire::core::PW_ID_CORE {
                    shared.state.borrow_mut().exit = 1;
                    shared.main_loop.quit();
                }
            }
        })
        .register();

    let quit = |signal| loop_.add_signal_local(signal, move || main_loop.quit());
    let _term = quit(Signal::TERM);
    let _int = quit(Signal::INT);

    // The socket directory: a new daemon socket (socket activation, a
    // restart) is a reason to connect again.
    let _socket_watch = match (socket_dir, socket_name) {
        (Some(dir), Some(name)) => {
            let inotify = Inotify::init().context("inotify")?;
            match inotify.watches().add(
                &dir,
                WatchMask::CREATE | WatchMask::MOVED_TO | WatchMask::ATTRIB,
            ) {
                Ok(_) => Some(loop_.add_io(inotify, IoFlags::IN, {
                    let shared = Rc::clone(&shared);
                    move |inotify: &mut Inotify| {
                        let mut buffer = [0u8; 1024];
                        let mut ours = false;
                        while let Ok(events) = inotify.read_events(&mut buffer) {
                            let mut any = false;
                            for event in events {
                                any = true;
                                ours |= event.name == Some(name.as_os_str());
                            }
                            if !any {
                                break;
                            }
                        }
                        if ours {
                            shared.state.borrow_mut().refused = false;
                            shared.wake();
                        }
                    }
                })),
                Err(error) => {
                    eprintln!("{LOG}: {} not watched: {error}", dir.display());
                    None
                }
            }
        }
        _ => None,
    };

    watch_settings(&shared, watched);

    let (seat_tx, seat_rx) = pipewire::channel::channel::<seat::Seat>();
    let _seat = seat_rx.attach(loop_, {
        let shared = Rc::clone(&shared);
        move |message| match message {
            seat::Seat::Active(active) => {
                shared.with(|state| {
                    if state.seat_active != active {
                        state.seat_active = active;
                        state.refused = false;
                    }
                });
                shared.wake();
            }
            // logind lost (the seat thread logged why): exit 1, so that
            // Restart=on-failure starts a relay connected to the bus anew.
            seat::Seat::Lost => {
                let mut state = shared.state.borrow_mut();
                state.seat_active = false;
                if state.exit == 0 {
                    state.exit = 1;
                }
                shared.main_loop.quit();
            }
        }
    });
    seat::watch(rustix::process::getuid().as_raw(), seat_tx).context("seat thread")?;

    main_loop.run();

    let state = shared.state.borrow();
    if state.test_frame {
        print_report(&state.flow);
    }
    Ok(state.exit)
}

/// The user's settings folder, its `presets/` and its `sensors/` (PARITY
/// C.1), watched by inotify with no timer: a change goes to the open stream
/// in SetOptions, or to the next OpenStream. With no watch, the files are
/// read at each stream start.
fn watch_settings(shared: &Rc<Shared>, watched: Vec<std::path::PathBuf>) {
    if watched.is_empty() {
        return;
    }
    let watch = match FolderWatch::new(watched, options::WATCHED_KINDS) {
        Ok(watch) => watch,
        Err(error) => {
            eprintln!(
                "{LOG}: settings: the user's folder cannot be watched ({error}); read at each \
                 stream start only"
            );
            return;
        }
    };
    let io = shared.main_loop.loop_().add_io(watch, IoFlags::IN, {
        let shared = Rc::clone(shared);
        move |watch: &mut FolderWatch| match watch.read() {
            Ok(touched) if touched.is_empty() => {}
            Ok(_) => shared.with(|state| {
                state.reclaim();
                let (flow, mut graph) = state.graph();
                flow.settings_changed(&mut graph);
                state.read_min_size();
            }),
            Err(error) => {
                eprintln!(
                    "{LOG}: settings: the user's folder's watch failed ({error}); read at each \
                     stream start only"
                );
                shared.state.borrow_mut().settings_failed = true;
                shared.wake();
            }
        }
    });
    shared.state.borrow_mut().settings_io = Some(io);
}

/// Structural changes: the daemon connection and the node follow the seat,
/// the socket and the daemon's cameras.
fn reconcile(shared: &Rc<Shared>) {
    let connect = shared.with(|state| {
        if std::mem::take(&mut state.settings_failed) {
            state.settings_io = None;
        }
        if !state.seat_active && state.flow.connected() {
            state.flow.hang_up(Disconnect::SeatInactive);
        }
        if !state.flow.connected() {
            state.daemon_io = None;
        }
        state.seat_active
            && !state.flow.connected()
            && !state.refused
            && !state.flow.version_refused()
    });
    if connect {
        connect_daemon(shared);
    }

    let (camera, keep) = {
        let state = shared.state.borrow();
        let camera = state.flow.camera().filter(|_| state.seat_active).cloned();
        let keep = match (&state.node, &camera) {
            (Some(node), Some(camera)) => node.camera == *camera && !state.rebuild,
            (None, None) => true,
            _ => false,
        };
        (camera, keep)
    };
    if keep {
        // The node stays: a new buffer set (or any other wake) may let the
        // flow open its stream now.
        shared.with(State::settle);
        return;
    }
    let old = shared.with(|state| {
        state.rebuild = false;
        state.buffers.clear();
        state.flow.clear_ring();
        state.links = Links::default();
        state.offer = None;
        state.fixed = None;
        let (flow, mut graph) = state.graph();
        flow.set_want(None, &mut graph);
        state.node.take()
    });
    if old.is_some() {
        eprintln!("{LOG}: node removed");
    }
    drop(old);
    if let Some(camera) = camera {
        if let Err(error) = create_node(shared, camera) {
            eprintln!("{LOG}: node not created: {error:#}");
        }
    }
}

fn connect_daemon(shared: &Rc<Shared>) {
    let socket = shared.state.borrow().socket.clone();
    let connection = match Connection::connect(&socket) {
        Ok(connection) => connection,
        Err(error) => {
            eprintln!(
                "{LOG}: daemon not reachable at {}: {error}",
                socket.as_path().display()
            );
            return;
        }
    };
    // Hello goes out now; the loop watches a duplicate of the socket, both
    // dropped together when the connection ends (reconcile).
    let fd = shared.with(|state| {
        state.flow.connect(connection);
        state.flow.fd().map(|fd| fd.try_clone_to_owned())
    });
    let fd = match fd {
        Some(Ok(fd)) => fd,
        Some(Err(error)) => {
            let why = Disconnect::Failed(error.to_string());
            shared.with(|state| state.flow.hang_up(why));
            return;
        }
        None => return,
    };
    let io = shared.main_loop.loop_().add_io(fd, IoFlags::IN, {
        let shared = Rc::clone(shared);
        move |_: &mut OwnedFd| {
            shared.with(|state| {
                state.reclaim();
                let (flow, mut graph) = state.graph();
                flow.readable(&mut graph);
            });
        }
    });
    shared.state.borrow_mut().daemon_io = Some(io);
}

/// The node property that tells the preview the daemon applies a settings
/// change to the running stream: it then never starts its stream again for
/// one (packaging/preview/). Set when the node is made.
const LIVE_OPTIONS: &str = "hyprnux.camera.live-options";

/// node.name is stable across restarts: from the camera's id (§5).
fn node_properties(camera: &CameraInfo, live_options: bool) -> PropertiesBox {
    let mut props = PropertiesBox::new();
    for (key, value) in [
        ("media.class", "Video/Source"),
        ("media.role", "Camera"),
        ("node.description", "Hyprnux Camera"),
        ("node.driver", "true"),
        ("device.icon-name", "camera-web"),
        ("priority.session", PRIORITY_SESSION),
    ] {
        props.insert(key, value);
    }
    props.insert(
        "node.name",
        format!("hyprnux-camera.{}", camera.id.as_str()),
    );
    props.insert(LIVE_OPTIONS, if live_options { "true" } else { "false" });
    props
}

fn create_node(shared: &Rc<Shared>, camera: CameraInfo) -> Result<()> {
    let dmabuf = shared.state.borrow().allocator.memory()
        == hyprnux_camera_stack_proto::MemoryKind::MemfdUdmabuf;
    // `min-size` as the files say now: in force on this node, whatever
    // the watch saw before.
    let min = shared.with(|state| {
        let now = config::merge(&state.folders.read()).min_size();
        state.min_size.publish(now)
    });
    let offer = Offer::with_min_size(&camera, dmabuf, min)
        .context("no format or size of the camera fits")?;
    if offer.min_size() != min {
        eprintln!(
            "{LOG}: min-size {} leaves no size of this camera: every size offered",
            min.word()
        );
    } else if min != MinSize::Off {
        eprintln!("{LOG}: min-size {}: smaller sizes not offered", min.word());
    }
    let pods = offer.enum_formats()?;
    let live_options = shared.state.borrow().flow.live_options();
    let stream = StreamRc::new(
        shared.core.clone(),
        "hyprnux-camera",
        node_properties(&camera, live_options),
    )?;
    let listener = stream
        .add_local_listener_with_user_data(())
        .state_changed({
            let shared = Rc::clone(shared);
            move |_: &Stream, _: &mut (), _old, new| {
                if let StreamState::Error(message) = &new {
                    eprintln!("{LOG}: stream error: {message}");
                }
                let streaming = matches!(new, StreamState::Streaming);
                shared.with(|state| state.link(LinkEvent::Streaming(streaming)));
            }
        })
        .param_changed({
            let shared = Rc::clone(shared);
            move |stream: &Stream, _: &mut (), id, pod| {
                if id != ParamType::Format.as_raw() {
                    return;
                }
                let Some(params) = shared.with(|state| state.format(pod)) else {
                    return;
                };
                let mut pods: Vec<&Pod> =
                    params.iter().filter_map(|b| Pod::from_bytes(b)).collect();
                if let Err(error) = stream.update_params(&mut pods) {
                    eprintln!("{LOG}: buffer params not set: {error}");
                }
            }
        })
        .add_buffer({
            let shared = Rc::clone(shared);
            move |_: &Stream, _: &mut (), raw| shared.with(|state| state.add_buffer(raw))
        })
        .remove_buffer({
            let shared = Rc::clone(shared);
            move |_: &Stream, _: &mut (), _raw| shared.with(State::remove_buffers)
        })
        .process({
            let shared = Rc::clone(shared);
            move |_: &Stream, _: &mut ()| shared.with(State::cycle_ended)
        })
        .register()?;
    shared.with(|state| state.offer = Some(offer));
    // The node is stored only once connect returned: the events connect
    // emits from inside (CONNECTING) then find no node, so no stream call
    // (dequeue, queue, trigger) reaches a stream still being connected.
    let mut params: Vec<&Pod> = pods.iter().filter_map(|b| Pod::from_bytes(b)).collect();
    stream.connect(
        Direction::Output,
        None,
        StreamFlags::DRIVER | StreamFlags::ALLOC_BUFFERS,
        &mut params,
    )?;
    shared.with(|state| {
        state.node = Some(Node {
            camera,
            _listener: listener,
            stream: stream.clone(),
        });
    });
    eprintln!("{LOG}: node published");
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::ptr::NonNull;

    use hyprnux_camera_stack_proto::MemoryKind;

    use super::*;

    /// F2 (test frame r2): with no buffer in the ring (a node just
    /// published, no consumer linked, connect still running), reclaim never
    /// calls into the stream.
    #[test]
    fn reclaim_leaves_a_bufferless_stream_alone() {
        let mut flow = Flow::new(MemoryKind::Memfd).unwrap();
        reclaim(&[], &mut flow, || {
            panic!("dequeue on a stream with no buffer")
        });
    }

    /// Once the ring holds buffers, reclaim dequeues until the stream has
    /// none left.
    #[test]
    fn reclaim_dequeues_once_buffers_exist() {
        let mut flow = Flow::new(MemoryKind::Memfd).unwrap();
        // Never dereferenced: reclaim only compares buffers.
        let buffer = PwBuffer::new(NonNull::dangling().as_ptr()).unwrap();
        let calls = Cell::new(0);
        reclaim(&[buffer], &mut flow, || {
            calls.set(calls.get() + 1);
            None
        });
        assert_eq!(calls.get(), 1);
    }

    /// Link globals give their two nodes; other globals and links without
    /// both node keys give nothing.
    #[test]
    fn link_globals_give_their_nodes() {
        let global = |type_: ObjectType, pairs: &[(&str, &str)]| {
            let mut props = PropertiesBox::new();
            for (key, value) in pairs {
                props.insert(*key, *value);
            }
            link_nodes(&GlobalObject {
                id: 49,
                permissions: pipewire::permissions::PermissionFlags::all(),
                type_,
                version: 3,
                props: Some(props.dict()),
            })
        };
        let both = [("link.output.node", "44"), ("link.input.node", "48")];
        assert_eq!(global(ObjectType::Link, &both), Some((44, 48)));
        assert_eq!(global(ObjectType::Node, &both), None);
        assert_eq!(global(ObjectType::Link, &both[..1]), None);
        assert_eq!(
            global(ObjectType::Link, &[("link.output.node", "x"), both[1]]),
            None
        );
    }
}
