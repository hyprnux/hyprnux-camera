//! The daemon side of the relay (design §5 and "Frame lifecycle"): one
//! connection, one request in flight, and the output ring shared with
//! PipeWire. The flow reconciles what the node wants (a fixed format while a
//! consumer is linked) with the daemon's phase: OpenStream, AddBuffers and
//! Start on the first link, Close at once when the last one leaves. It is
//! plain logic over a [`Connection`]; the PipeWire side reaches it through
//! [`Output`], so the tests drive it against the proto crate's FakeDaemon
//! with no PipeWire at all.
//!
//! Liveness without timers: every FrameReady runs one graph cycle, which is
//! how PipeWire hands back the buffers consumers released; and a frame that
//! would leave the daemon without a free slot is given back at once, so the
//! daemon always has a slot to fill and the next FrameReady always comes.
//!
//! The user's settings (PARITY C.4): read at each OpenStream; changed while
//! the stream runs ([`Flow::settings_changed`]), they go in SetOptions to a
//! daemon of protocol 1.1. A 1.0 daemon, or one that refuses SetOptions,
//! gets them at the next stream start, said in one journal line.

use std::num::NonZeroU32;
use std::os::fd::{AsFd, BorrowedFd};

use hyprnux_camera_stack_proto::{
    AddBuffers, BufferCount, CameraChange, CameraId, CameraInfo, CameraKind, ClientName,
    Connection, Envelope, Fraction, FrameFlags, FrameRateRange, FrameReady, Hello, InvalidValue,
    Layout, LayoutKind, MemoryKind, Message, MessageKind, OpenStream, Phase, RecvError,
    RefuseReason, Role, SetOptions, SlotId, SlotSet, StopReason, StreamOpened, StreamOptions,
    Version, VERSION,
};
use hyprnux_camera_stack_uapi::monotonic_ns;

use crate::options::UserSettings;
use crate::report::Report;
use crate::ring::SlotMemory;

/// The name the relay gives in Hello.
const CLIENT_NAME: &str = "hyprnux-camera-stack-relay";

/// What the relay's journal lines start with.
const LOG: &str = "hyprnux-camera-stack-relay";

/// Frames given back in a row because consumers hold every other ring
/// buffer before the flow raises [`Notices::starved`]: 1 s at 28/1. A
/// consumer that reads, even slowly, gives a buffer back well within it
/// (item 9's 3- and 10-period holders).
pub const STARVED_FRAMES: u32 = 28;

/// While the stall lasts past [`STARVED_FRAMES`], the notice comes again
/// every this many frames: the glue's next step (the cut first, then the
/// buffer set rebuilt) follows within about 0.14 s at 28/1, not another
/// second (test frame r7, T12s).
pub const RETRY_FRAMES: u32 = 4;

/// Output slots the daemon needs while its GPU runs late, as it does at
/// 3852x2176: the one the GPU writes and one for the frame
/// waiting behind it. A frame queued that leaves the daemon fewer asks
/// for a drain cycle ([`Flow::drain`]).
const DAEMON_SLOTS_LATE: usize = 2;

/// What the node wants from the daemon while a consumer is linked: the
/// camera, the fixed format's layout, the fixed rate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Want {
    /// The published camera.
    pub camera: CameraId,
    /// Format and size (the ring's layout).
    pub layout: Layout,
    /// The fixed frame rate.
    pub rate: Fraction,
}

/// What PipeWire says about the node's links: whether the stream is
/// streaming (a consumer linked, the graph running) and what the first
/// consumer fixed. The want follows from both, nothing else.
#[derive(Debug, Default)]
pub struct Links {
    streaming: bool,
    fixed: Option<(Layout, Fraction)>,
}

/// One change PipeWire reported.
#[derive(Clone, Copy, Debug)]
pub enum LinkEvent {
    /// The stream state changed: streaming or not.
    Streaming(bool),
    /// The Format param was set (layout and rate) or cleared.
    Fixed(Option<(Layout, Fraction)>),
}

impl Links {
    /// Applies `event`; the want for `camera` after it.
    pub fn apply(&mut self, event: LinkEvent, camera: &CameraId) -> Option<Want> {
        match event {
            LinkEvent::Streaming(streaming) => self.streaming = streaming,
            LinkEvent::Fixed(fixed) => self.fixed = fixed,
        }
        let (layout, rate) = self.fixed.filter(|_| self.streaming)?;
        Some(Want {
            camera: camera.clone(),
            layout,
            rate,
        })
    }
}

/// One frame handed to the graph.
#[derive(Debug)]
pub struct Delivery<'a> {
    /// The ring buffer holding it.
    pub index: usize,
    /// The daemon's description (pts, sequence, flags).
    pub frame: &'a FrameReady,
    /// Where the planes are.
    pub layout: &'a Layout,
    /// The ring buffer's memory (a MemFd ring repacks the frame in it).
    pub memory: &'a SlotMemory,
    /// Frames are missing before this one.
    pub discontinuity: bool,
}

impl Delivery<'_> {
    /// The layout consumers read the frame in. Where `publish` (the fixed
    /// format's layout) is not the ring's, the frame is first moved in place
    /// to it ([`SlotMemory::repack`]: a MemFd ring the daemon wrote in the
    /// linear layout); otherwise the ring's layout, untouched.
    pub fn publish(&self, publish: Option<Layout>) -> std::io::Result<Layout> {
        match publish.filter(|publish| publish != self.layout) {
            Some(publish) => {
                self.memory.repack(self.layout, &publish)?;
                Ok(publish)
            }
            None => Ok(*self.layout),
        }
    }
}

/// The PipeWire side, as the flow sees it.
pub trait Output {
    /// Queues ring buffer `delivery.index` to the graph; false when PipeWire
    /// did not take it.
    fn queue(&mut self, delivery: &Delivery<'_>) -> bool;
    /// Runs one graph cycle, after which PipeWire hands back the buffers its
    /// consumers released ([`Flow::returned`]).
    fn trigger(&mut self);
}

/// Why the connection ended.
#[derive(Debug, PartialEq, Eq)]
pub enum Disconnect {
    /// The daemon closed it (or died).
    PeerClosed,
    /// The daemon refused Hello.
    Refused(RefuseReason),
    /// The daemon stopped the stream because the seat changed hands.
    SeatInactive,
    /// The daemon broke the protocol (what it did).
    Violation(&'static str),
    /// The socket failed or a message could not be built (why).
    Failed(String),
}

/// What the glue must act on after a call, taken once.
#[derive(Debug, Default)]
pub struct Notices {
    /// The connection ended (the glue logs why; seat-inactive removes the
    /// node).
    pub disconnected: Option<Disconnect>,
    /// A stream ended (the glue prints the report lines).
    pub stream_closed: bool,
    /// The daemon's camera list arrived or changed (the glue reconciles
    /// the node).
    pub cameras_changed: bool,
    /// Consumers have held every ring buffer the daemon could spare for
    /// [`STARVED_FRAMES`] frames (then again every [`RETRY_FRAMES`]) since
    /// this monotonic time (ns): the glue cuts the link that holds them
    /// (test frame r6, 12f), then rebuilds the buffer set if the cut gave
    /// nothing back (r7, T12s).
    pub starved: Option<u64>,
    /// PipeWire gave the ring a buffer: the glue settles the flow once the
    /// whole set is in. A renegotiation of the buffers alone changes no
    /// stream state, so nothing else would open the stream on the new ring
    /// when the old stream's Close ack came before the new buffers (test
    /// frame r8, same class as T12s).
    pub ring_changed: bool,
}

/// Who holds a ring buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Holder {
    /// PipeWire (queued, or not yet dequeued once).
    Graph,
    /// The relay, free.
    Relay,
    /// The daemon (a slot it may fill).
    Daemon,
}

#[derive(Debug)]
struct Entry {
    memory: SlotMemory,
    holder: Holder,
}

/// The ring of one PipeWire buffer negotiation.
#[derive(Debug)]
struct Ring {
    layout: Layout,
    generation: u64,
    entries: Vec<Entry>,
}

impl Ring {
    fn count(&self, holder: Holder) -> usize {
        self.entries.iter().filter(|e| e.holder == holder).count()
    }
}

/// The daemon stream being opened or open.
#[derive(Debug)]
struct Open {
    want: Want,
    generation: u64,
    buffers: BufferCount,
    /// From StreamOpened: the layout and each slot's ring buffer.
    layout: Option<Layout>,
    slots: Vec<(SlotId, usize)>,
    /// The user's level the stream last got (OpenStream, then SetOptions).
    options: StreamOptions,
}

/// The daemon side of the relay.
#[derive(Debug)]
pub struct Flow {
    name: ClientName,
    memory: MemoryKind,
    connection: Option<Connection>,
    phase: Phase,
    pending: Option<(NonZeroU32, MessageKind)>,
    last_id: u32,
    listed: bool,
    cameras: Vec<CameraInfo>,
    want: Option<Want>,
    /// The last refusal or stop: no new OpenStream until the want, the
    /// cameras or the connection change.
    stalled: Option<&'static str>,
    /// An empty cycle was run to get buffers back for OpenStream.
    primed: bool,
    /// Frames are missing since the last one queued, or a new daemon stream
    /// opened since then: the next frame queued is a discontinuity.
    gap: bool,
    /// Frames given back in a row because no buffer came back, and since
    /// when; reset by any buffer coming back and by the stream's end.
    starved: u32,
    starved_since: Option<u64>,
    /// The last frame queued left the daemon fewer than
    /// [`DAEMON_SLOTS_LATE`] slots: a cycle with no frame follows the
    /// frame's own ([`Flow::drain`]).
    drain: bool,
    generation: u64,
    ring: Option<Ring>,
    open: Option<Open>,
    notices: Notices,
    fatal: bool,
    report: Report,
    /// The user's settings level, read at each OpenStream and SetOptions.
    settings: UserSettings,
    /// The version Welcome settled ([`VERSION`] until then).
    version: Version,
    /// The user's files changed since the open stream read them: they go
    /// in SetOptions once it streams.
    options_changed: bool,
    /// The daemon takes no SetOptions on this connection (1.0, or it
    /// refused one), said once: the files apply at the next start.
    no_live_options: bool,
}

impl Flow {
    /// A flow with no connection; `memory` is what every ring buffer has.
    pub fn new(memory: MemoryKind) -> Result<Self, InvalidValue> {
        Ok(Self {
            name: ClientName::new(CLIENT_NAME)?,
            memory,
            connection: None,
            phase: Phase::Greeting,
            pending: None,
            last_id: 0,
            listed: false,
            cameras: Vec::new(),
            want: None,
            stalled: None,
            primed: false,
            gap: false,
            starved: 0,
            starved_since: None,
            drain: false,
            generation: 0,
            ring: None,
            open: None,
            notices: Notices::default(),
            fatal: false,
            report: Report::default(),
            settings: UserSettings::default(),
            version: VERSION,
            options_changed: false,
            no_live_options: false,
        })
    }

    /// The flow with the user's settings level (none by default).
    pub fn with_settings(mut self, settings: UserSettings) -> Self {
        self.settings = settings;
        self
    }

    /// Takes `connection` (any previous one is dropped) and sends Hello.
    pub fn connect(&mut self, connection: Connection) {
        self.disconnect(Disconnect::Failed("replaced".into()));
        self.notices.disconnected = None;
        self.connection = Some(connection);
        self.phase = Phase::Greeting;
        self.listed = false;
        self.stalled = None;
        self.version = VERSION;
        self.options_changed = false;
        self.no_live_options = false;
        let hello = Hello {
            version: VERSION,
            role: Role::Relay,
            name: self.name.clone(),
        };
        self.request(Message::Hello(hello));
    }

    /// The socket to wait on, while connected.
    pub fn fd(&self) -> Option<BorrowedFd<'_>> {
        self.connection.as_ref().map(AsFd::as_fd)
    }

    /// Whether a connection is up.
    pub fn connected(&self) -> bool {
        self.connection.is_some()
    }

    /// The daemon refused our protocol version: the relay exits with its
    /// dedicated status so systemd restarts the upgraded binary.
    pub fn version_refused(&self) -> bool {
        self.fatal
    }

    /// The daemon applies the user's settings to a running stream on this
    /// connection: it speaks 1.1 and has refused no SetOptions. The node
    /// says so to the preview (`hyprnux.camera.live-options`).
    pub fn live_options(&self) -> bool {
        self.connection.is_some() && self.version.minor >= 1 && !self.no_live_options
    }

    /// The camera the node publishes: the daemon's first color camera.
    pub fn camera(&self) -> Option<&CameraInfo> {
        self.cameras.iter().find(|c| c.kind == CameraKind::Color)
    }

    /// Ends the connection on our side.
    pub fn hang_up(&mut self, why: Disconnect) {
        self.disconnect(why);
    }

    /// The counters of the test frame.
    pub fn report(&self) -> &Report {
        &self.report
    }

    /// What happened since the last call.
    pub fn take_notices(&mut self) -> Notices {
        std::mem::take(&mut self.notices)
    }

    /// Reads every pending message, then moves on.
    pub fn readable(&mut self, out: &mut dyn Output) {
        while let Some(connection) = &self.connection {
            match connection.recv() {
                Ok(envelope) => {
                    if let Err(what) = self.handle(envelope, out) {
                        self.disconnect(Disconnect::Violation(what));
                    }
                }
                Err(RecvError::WouldBlock) => break,
                Err(RecvError::Closed) => self.disconnect(Disconnect::PeerClosed),
                Err(error) => self.disconnect(Disconnect::Failed(error.to_string())),
            }
        }
        self.settle(out);
    }

    /// The node's want changed: a fixed format while linked, `None` when the
    /// last link left.
    pub fn set_want(&mut self, want: Option<Want>, out: &mut dyn Output) {
        if want == self.want {
            return;
        }
        let streaming = self.phase == Phase::Streaming
            || self
                .pending
                .is_some_and(|(_, kind)| kind == MessageKind::Start);
        if let (None, Some(open)) = (&want, &self.open) {
            if streaming && self.connection.is_some() {
                self.report.unlinked(monotonic_ns(), open.want.rate);
            }
        }
        self.want = want;
        self.stalled = None;
        self.primed = false;
        self.settle(out);
    }

    /// The user's settings files changed (the relay's watch, PARITY C.2):
    /// an open stream gets them in SetOptions once it streams; with no
    /// stream, the next OpenStream reads them.
    pub fn settings_changed(&mut self, out: &mut dyn Output) {
        if self.open.is_some() {
            self.options_changed = true;
        }
        self.settle(out);
    }

    /// A ring buffer PipeWire allocated for `layout`; its index. A new
    /// layout starts a new ring.
    pub fn add_buffer(&mut self, layout: Layout, memory: SlotMemory) -> Option<usize> {
        if self.ring.as_ref().is_none_or(|ring| ring.layout != layout) {
            self.generation += 1;
            self.ring = Some(Ring {
                layout,
                generation: self.generation,
                entries: Vec::new(),
            });
        }
        let ring = self.ring.as_mut()?;
        if ring.entries.len() >= usize::from(SlotId::COUNT) {
            return None;
        }
        ring.entries.push(Entry {
            memory,
            holder: Holder::Graph,
        });
        self.notices.ring_changed = true;
        Some(ring.entries.len() - 1)
    }

    /// PipeWire dropped its buffers (a new negotiation or the node going
    /// away): the ring goes, and a daemon stream on it closes.
    pub fn clear_ring(&mut self) {
        self.ring = None;
    }

    /// PipeWire handed back ring buffer `index` (dequeued): it returns to
    /// the daemon if its slot is still live, else it is free.
    pub fn returned(&mut self, index: usize) {
        let current = self.current();
        let Some(ring) = self.ring.as_mut() else {
            return;
        };
        let Some(entry) = ring.entries.get_mut(index) else {
            return;
        };
        if entry.holder != Holder::Graph {
            return;
        }
        let slot = self
            .open
            .as_ref()
            .filter(|open| current && open.generation == ring.generation)
            .and_then(|open| open.slots.iter().find(|(_, i)| *i == index))
            .map(|(slot, _)| *slot);
        self.primed = false;
        self.starved = 0;
        self.starved_since = None;
        match slot {
            Some(slot) => {
                entry.holder = Holder::Daemon;
                self.release(slot);
            }
            None => entry.holder = Holder::Relay,
        }
    }

    /// Sends the next request the state calls for, if none is in flight.
    pub fn settle(&mut self, out: &mut dyn Output) {
        if self.pending.is_some() || self.connection.is_none() {
            return;
        }
        let current = self.current();
        let next = match self.phase {
            Phase::Greeting => None,
            Phase::Ready if !self.listed => Some(Message::ListCameras),
            Phase::Ready => self.open_stream(out),
            Phase::Opened if current => Some(self.add_buffers()),
            Phase::Loaded if current => Some(Message::Start),
            Phase::Streaming if current => self.set_options(),
            Phase::Opened | Phase::Loaded | Phase::Streaming => Some(Message::Close),
        };
        if let Some(message) = next {
            self.request(message);
        }
    }

    /// A graph cycle ended (the stream's process event). PipeWire takes
    /// back one buffer a consumer released per cycle, in the cycle after
    /// the one it was released in, and the relay runs one cycle per frame:
    /// a consumer late once leaves a buffer in the graph for as long as
    /// every cycle carries a frame. At 3852x2176, with the GPU late and the
    /// daemon writing one frame while the next waits, it then ran out of
    /// slots. When the last frame queued left the daemon short,
    /// one cycle with no frame brings the next released buffer back now.
    pub fn drain(&mut self, out: &mut dyn Output) {
        if std::mem::take(&mut self.drain) && self.current() {
            self.report.drained();
            out.trigger();
        }
    }

    /// The open stream matches the want and the ring, and nothing stalled.
    fn current(&self) -> bool {
        match (&self.open, &self.want, &self.ring) {
            (Some(open), Some(want), Some(ring)) => {
                open.want == *want && open.generation == ring.generation && self.stalled.is_none()
            }
            _ => false,
        }
    }

    fn open_stream(&mut self, out: &mut dyn Output) -> Option<Message> {
        let want = self.want.clone().filter(|_| self.stalled.is_none())?;
        let (free, generation) = self
            .ring
            .as_ref()
            .filter(|ring| ring.layout == want.layout)
            .map(|ring| (ring.count(Holder::Relay), ring.generation))?;
        if !self.cameras.iter().any(|camera| camera.id == want.camera) {
            return None;
        }
        if free < usize::from(BufferCount::MIN) {
            // The buffers are with PipeWire: one empty cycle hands back the
            // ones consumers released; Flow::returned brings us back here.
            if !self.primed {
                self.primed = true;
                out.trigger();
            }
            return None;
        }
        let buffers = BufferCount::new(u8::try_from(free).unwrap_or(BufferCount::MAX)).ok()?;
        let rates = FrameRateRange::new(want.rate, want.rate).ok()?;
        let Some(layout) = layout_kind(&want.layout) else {
            self.stalled = Some("the ring's layout is no stack layout");
            return None;
        };
        let options = self.stream_options(&want.camera);
        let open = OpenStream {
            camera: want.camera.clone(),
            size: want.layout.size(),
            format: want.layout.format(),
            memory: self.memory,
            layout,
            rates,
            buffers,
            options: options.clone(),
        };
        self.open = Some(Open {
            want,
            generation,
            buffers,
            layout: None,
            slots: Vec::new(),
            options,
        });
        Some(Message::OpenStream(open))
    }

    /// The user's level for `camera`, read now; a 1.0 daemon gets the keys
    /// alone (its decoder refuses the 1.1 texts).
    fn stream_options(&mut self, camera: &CameraId) -> StreamOptions {
        self.options_changed = false;
        let sensor = self
            .cameras
            .iter()
            .find(|info| info.id == *camera)
            .and_then(|info| info.sensor.clone());
        let options = self.settings.options(sensor.as_ref());
        if self.version.minor == 0 {
            options.with_preset(None).with_sensor(None)
        } else {
            options
        }
    }

    /// SetOptions with the user's level read now, when the files changed
    /// since the stream read them, what they say changed (a file the level
    /// does not use, or a comment, sends nothing) and the daemon takes it
    /// (protocol 1.1).
    fn set_options(&mut self) -> Option<Message> {
        if !std::mem::take(&mut self.options_changed) || self.no_live_options {
            return None;
        }
        if self.version.minor == 0 {
            self.no_live_options = true;
            eprintln!(
                "{LOG}: settings: the daemon speaks protocol {}.{}, without SetOptions; the \
                 user's settings apply at the next stream start",
                self.version.major, self.version.minor
            );
            return None;
        }
        let camera = self.open.as_ref()?.want.camera.clone();
        let options = self.stream_options(&camera);
        let open = self.open.as_mut()?;
        if open.options == options {
            return None;
        }
        open.options = options.clone();
        Some(Message::SetOptions(SetOptions { camera, options }))
    }

    /// The daemon refused SetOptions: the files apply at the next start.
    /// Refused because the stream ended meanwhile, the next change goes
    /// again; for any other reason, no more SetOptions on this connection.
    fn set_options_refused(&mut self, reason: RefuseReason) {
        if reason == RefuseReason::State {
            eprintln!(
                "{LOG}: settings: SetOptions refused, the stream ended; the user's settings \
                 apply at the next stream start"
            );
            return;
        }
        self.no_live_options = true;
        eprintln!(
            "{LOG}: settings: the daemon refused SetOptions ({reason:?}); the user's settings \
             apply at the next stream start"
        );
    }

    fn add_buffers(&mut self) -> Message {
        let buffers = match (&self.open, &self.ring) {
            (Some(open), Some(ring)) => open
                .slots
                .iter()
                .map(|(slot, index)| ring.entries[*index].memory.slot_buffer(*slot))
                .collect::<Result<Vec<_>, _>>(),
            _ => return Message::Close,
        };
        match buffers.map(|buffers| AddBuffers::new(self.memory, buffers)) {
            Ok(Ok(add)) => Message::AddBuffers(add),
            _ => {
                self.stalled = Some("buffers could not be passed");
                Message::Close
            }
        }
    }

    fn request(&mut self, message: Message) {
        let kind = message.kind();
        self.last_id = self.last_id.checked_add(1).unwrap_or(1);
        let Some(id) = NonZeroU32::new(self.last_id) else {
            return;
        };
        if self.send(Envelope::new(Some(id), message)) {
            self.pending = Some((id, kind));
        }
    }

    fn release(&mut self, slot: SlotId) {
        self.send(Envelope::event(Message::ReleaseBuffer(slot)));
    }

    /// Sends whole or disconnects: a full socket means the daemon stopped
    /// reading, and the protocol has no retry.
    fn send(&mut self, envelope: Result<Envelope, InvalidValue>) -> bool {
        let Some(connection) = &self.connection else {
            return false;
        };
        let sent = envelope
            .map_err(|error| error.to_string())
            .and_then(|envelope| connection.send(&envelope).map_err(|e| e.to_string()));
        match sent {
            Ok(()) => true,
            Err(error) => {
                self.disconnect(Disconnect::Failed(error));
                false
            }
        }
    }

    fn handle(&mut self, envelope: Envelope, out: &mut dyn Output) -> Result<(), &'static str> {
        let Some(id) = envelope.id() else {
            return self.event(envelope.into_message(), out);
        };
        let (pending, kind) = self.pending.take().ok_or("reply to no request")?;
        if pending != id {
            return Err("reply to another request");
        }
        let message = envelope.into_message();
        match (kind, message) {
            (MessageKind::Hello, Message::Welcome(welcome)) => self.version = welcome.version,
            (MessageKind::Hello, Message::Refused(reason)) => {
                self.fatal = reason == RefuseReason::Version;
                self.disconnect(Disconnect::Refused(reason));
                return Ok(());
            }
            (MessageKind::ListCameras, Message::Cameras(list)) => {
                self.cameras = list.as_slice().to_vec();
                self.listed = true;
                self.notices.cameras_changed = true;
            }
            (MessageKind::OpenStream, Message::StreamOpened(opened)) => self.opened(opened)?,
            (MessageKind::Start, Message::Ack) => self.report.started(self.want.is_some()),
            (MessageKind::AddBuffers | MessageKind::SetOptions, Message::Ack) => {}
            (MessageKind::SetOptions, Message::Refused(reason)) => {
                self.set_options_refused(reason);
                return Ok(());
            }
            (MessageKind::Close, Message::Ack | Message::Refused(_)) => {
                // Refused(State): the daemon stopped the stream first.
                self.phase = Phase::Ready;
                self.stream_gone();
                return Ok(());
            }
            (MessageKind::OpenStream, Message::Refused(_)) => {
                self.stalled = Some("OpenStream refused");
                self.open = None;
                return Ok(());
            }
            (MessageKind::AddBuffers | MessageKind::Start, Message::Refused(_)) => {
                self.stalled = Some("stream refused");
                return Ok(());
            }
            _ => return Err("unexpected reply"),
        }
        self.phase = self.phase.after(kind);
        Ok(())
    }

    /// StreamOpened must echo OpenStream (the layout asked, which PipeWire
    /// was told in the Buffers param, and the slots) and fit the ring; the
    /// slots then map onto free ring buffers, lowest first.
    fn opened(&mut self, opened: StreamOpened) -> Result<(), &'static str> {
        let open = self
            .open
            .as_mut()
            .ok_or("StreamOpened with no OpenStream")?;
        let layout = opened.layout;
        if layout != open.want.layout || opened.slots != SlotSet::first(open.buffers) {
            return Err("StreamOpened does not echo OpenStream");
        }
        open.layout = Some(layout);
        let Some(ring) = self
            .ring
            .as_mut()
            .filter(|r| r.generation == open.generation)
        else {
            return Ok(());
        };
        let fits = ring
            .entries
            .iter()
            .all(|entry| entry.memory.size() >= u64::from(layout.buffer_size()));
        let free = ring
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.holder == Holder::Relay)
            .map(|(index, _)| index);
        let slots: Vec<_> = opened.slots.iter().zip(free).collect();
        if !fits || slots.len() != opened.slots.count() {
            self.stalled = Some("the daemon's layout does not fit the ring");
            return Ok(());
        }
        for (_, index) in &slots {
            ring.entries[*index].holder = Holder::Daemon;
        }
        open.slots = slots;
        // A new daemon stream has its own sequence-to-pts relation: its
        // first frame queued is a discontinuity. Set here, on every open,
        // and not when the old stream ends, so no path that ends a stream
        // with no open (a refused OpenStream, a lost connection) can skip
        // it (test frame r9, T12s).
        self.gap = true;
        Ok(())
    }

    fn event(&mut self, message: Message, out: &mut dyn Output) -> Result<(), &'static str> {
        match message {
            Message::FrameReady(frame) => self.frame(&frame, out),
            Message::CameraChanged(changed) => {
                let id = changed.camera.id.clone();
                self.cameras.retain(|camera| camera.id != id);
                if changed.change != CameraChange::Removed {
                    self.cameras.push(changed.camera);
                }
                self.stalled = None;
                self.notices.cameras_changed = true;
                Ok(())
            }
            Message::StreamStopped(reason) => {
                self.phase = self.phase.after(MessageKind::StreamStopped);
                self.stream_gone();
                if reason == StopReason::SeatInactive {
                    self.disconnect(Disconnect::SeatInactive);
                } else {
                    self.stalled = Some("the daemon stopped the stream");
                }
                Ok(())
            }
            _ => Err("unexpected event"),
        }
    }

    fn frame(&mut self, frame: &FrameReady, out: &mut dyn Output) -> Result<(), &'static str> {
        let current = self.current();
        let open = self.open.as_ref().ok_or("FrameReady with no stream")?;
        let &(_, index) = open
            .slots
            .iter()
            .find(|(slot, _)| *slot == frame.slot)
            .ok_or("FrameReady in a slot the daemon does not hold")?;
        self.report.frame(frame);
        let ring = match self.ring.as_mut() {
            Some(ring) if ring.generation == open.generation => ring,
            // The ring is gone: Close is on its way, the daemon drops it.
            _ => {
                self.report.dropped();
                return Ok(());
            }
        };
        if ring.entries[index].holder != Holder::Daemon {
            return Err("FrameReady in a slot the relay holds");
        }
        if !current {
            ring.entries[index].holder = Holder::Relay;
            self.report.dropped();
            return Ok(());
        }
        let daemon_free = open
            .slots
            .iter()
            .filter(|(_, i)| *i != index && ring.entries[*i].holder == Holder::Daemon)
            .count();
        let layout = open.layout.unwrap_or(ring.layout);
        let delivery = Delivery {
            index,
            frame,
            layout: &layout,
            memory: &ring.entries[index].memory,
            discontinuity: self.gap
                || frame.outputs_skipped > 0
                || frame.flags.contains(FrameFlags::DISCONTINUITY),
        };
        if daemon_free > 0 && out.queue(&delivery) {
            ring.entries[index].holder = Holder::Graph;
            self.gap = false;
            self.drain = daemon_free < DAEMON_SLOTS_LATE;
            self.report.queued(frame);
        } else {
            if daemon_free == 0 {
                self.starve();
            }
            self.gap = true;
            self.report.dropped();
            self.release(frame.slot);
        }
        out.trigger();
        Ok(())
    }

    /// One more frame given back because consumers hold the rest of the
    /// ring; the [`STARVED_FRAMES`]th raises the notice, and every
    /// [`RETRY_FRAMES`]th after it.
    fn starve(&mut self) {
        let since = *self.starved_since.get_or_insert_with(monotonic_ns);
        self.starved = self.starved.saturating_add(1);
        if self
            .starved
            .checked_sub(STARVED_FRAMES)
            .is_some_and(|past| past.is_multiple_of(RETRY_FRAMES))
        {
            self.notices.starved = Some(since);
        }
    }

    /// The daemon stream is gone (closed, stopped, or the connection lost):
    /// its slots return to the relay.
    fn stream_gone(&mut self) {
        let Some(open) = self.open.take() else {
            return;
        };
        let mut daemon_slots = 0;
        let mut ring_len = 0;
        if let Some(ring) = self.ring.as_mut() {
            ring_len = ring.entries.len();
            for entry in &mut ring.entries {
                if entry.holder == Holder::Daemon {
                    entry.holder = Holder::Relay;
                }
            }
            daemon_slots = ring.count(Holder::Daemon);
        }
        if open.layout.is_some() {
            self.report.closed(monotonic_ns(), daemon_slots, ring_len);
            self.notices.stream_closed = true;
        }
        self.starved = 0;
        self.starved_since = None;
        self.drain = false;
    }

    fn disconnect(&mut self, why: Disconnect) {
        if self.connection.take().is_none() {
            return;
        }
        self.pending = None;
        self.phase = Phase::Greeting;
        self.stream_gone();
        self.notices.disconnected = Some(why);
    }
}

/// The layout kind OpenStream asks for a ring: the one whose layout is the
/// ring's. Linear first: where both kinds give the same layout (NV12 at
/// 1280x720, YUY2 at every size) the ring is asked as Linear, the only kind
/// the real camera's ISP writes (a Packed ask was refused, 0 frames).
fn layout_kind(layout: &Layout) -> Option<LayoutKind> {
    [LayoutKind::Linear, LayoutKind::Packed]
        .into_iter()
        .find(|kind| Layout::of_kind(layout.format(), layout.size(), *kind).ok() == Some(*layout))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::Allocator;
    use hyprnux_camera_stack_proto::testing::{read_stamp, virtual_camera, FakeDaemon, Served};
    use hyprnux_camera_stack_proto::{PixelFormat, SensorName, Size, StrideAlign};
    use hyprnux_camera_stack_sensor::config::Folders;
    use hyprnux_camera_stack_uapi::UDMABUF_DEVICE;
    use rustix::event::{poll, PollFd, PollFlags, Timespec};
    use std::collections::VecDeque;
    use std::os::fd::OwnedFd;
    use std::path::{Path, PathBuf};

    /// The daemon end: the fake, and a duplicate of its socket to see,
    /// without blocking, whether the relay sent something.
    struct Daemon {
        fake: FakeDaemon,
        probe: OwnedFd,
        /// The fake closed its end (or found it closed).
        done: bool,
    }

    fn readable(fd: BorrowedFd<'_>) -> bool {
        let mut fds = [PollFd::new(&fd, PollFlags::IN)];
        poll(&mut fds, Some(&Timespec::default())).unwrap() > 0
    }

    /// How a bench's next daemon differs from the default fake.
    type Setup = fn(FakeDaemon) -> FakeDaemon;

    impl Daemon {
        /// The fake serving `camera`, made by `setup`; it refuses a packed
        /// OpenStream, as the real camera's daemon does, unless `packed`
        /// (the virtual pipeline's rule).
        fn new(
            connection: Connection,
            camera: CameraInfo,
            active_uid: Option<u32>,
            packed: bool,
            setup: Setup,
        ) -> Self {
            let probe = connection.as_fd().try_clone_to_owned().unwrap();
            let fake = setup(FakeDaemon::new(connection, camera, active_uid));
            Self {
                fake: if packed {
                    fake.accepting_packed()
                } else {
                    fake
                },
                probe,
                done: false,
            }
        }

        /// Serves what the relay sent; true if anything was.
        fn serve(&mut self) -> bool {
            let mut any = false;
            while !self.done && readable(self.probe.as_fd()) {
                any = true;
                self.done = match self.fake.serve() {
                    Ok(Served::PeerClosed | Served::Disconnected(..)) | Err(_) => true,
                    Ok(Served::Refused(MessageKind::Hello, _)) => true,
                    Ok(_) => false,
                };
            }
            any
        }
    }

    /// PipeWire as the flow sees it: each queued buffer stays with the
    /// consumers for `hold` cycles, then comes back.
    #[derive(Default)]
    struct Graph {
        hold: u64,
        /// As PipeWire does: one buffer back per cycle at most.
        one_per_cycle: bool,
        /// Cycles to come that give nothing back (a consumer late).
        late: u64,
        held: VecDeque<(usize, u64)>,
        back: Vec<usize>,
        frames: Vec<(usize, u64, bool)>,
        triggers: u64,
        /// The fixed format's layout, as the node's graph has it.
        publish: Option<Layout>,
        /// The layout each queued frame was published in.
        layouts: Vec<Layout>,
    }

    impl Output for Graph {
        fn queue(&mut self, delivery: &Delivery<'_>) -> bool {
            self.layouts.push(delivery.publish(self.publish).unwrap());
            self.held.push_back((delivery.index, self.triggers));
            self.frames.push((
                delivery.index,
                delivery.frame.sequence,
                delivery.discontinuity,
            ));
            true
        }

        fn trigger(&mut self) {
            self.triggers += 1;
            if self.late > 0 {
                self.late -= 1;
                return;
            }
            while let Some(&(index, queued)) = self.held.front() {
                if self.triggers - queued <= self.hold {
                    break;
                }
                self.held.pop_front();
                self.back.push(index);
                if self.one_per_cycle {
                    break;
                }
            }
        }
    }

    /// The relay with its ring (4 buffers of NV12 720p, as PipeWire would
    /// negotiate by default), the fake daemon and the graph.
    struct Bench {
        flow: Flow,
        daemon: Option<Daemon>,
        graph: Graph,
        layout: Layout,
        /// The ring's memfds, duplicated: the test reads the stamps the
        /// daemon wrote through them.
        memfds: Vec<OwnedFd>,
        /// The next daemon also accepts the packed layout.
        packed_daemon: bool,
        /// The next daemon's camera (the virtual one by default) and how it
        /// differs from the default fake.
        camera: CameraInfo,
        setup: Setup,
    }

    fn uid() -> u32 {
        rustix::process::getuid().as_raw()
    }

    impl Bench {
        fn new() -> Self {
            Self::with_ring(4)
        }

        /// The bench with a ring of `buffers`.
        fn with_ring(buffers: usize) -> Self {
            let size = Size::new(1280, 720).unwrap();
            let layout = Layout::linear(PixelFormat::Nv12, size, StrideAlign::DEFAULT).unwrap();
            Self::with_layout(layout, buffers)
        }

        /// The bench with a ring of `buffers` in `layout`.
        fn with_layout(layout: Layout, buffers: usize) -> Self {
            let (allocator, _) = Allocator::open(Path::new(UDMABUF_DEVICE));
            let mut flow = Flow::new(allocator.memory()).unwrap();
            let mut memfds = Vec::new();
            for expected in 0..buffers {
                let memory = allocator.allocate(&layout).unwrap();
                memfds.push(memory.memfd().try_clone_to_owned().unwrap());
                assert_eq!(flow.add_buffer(layout, memory), Some(expected));
            }
            let mut bench = Self {
                flow,
                daemon: None,
                graph: Graph::default(),
                layout,
                memfds,
                packed_daemon: false,
                camera: virtual_camera().unwrap(),
                setup: |fake| fake,
            };
            // PipeWire hands fresh buffers out without a cycle.
            for index in 0..buffers {
                bench.flow.returned(index);
            }
            bench
        }

        fn connect(&mut self, active_uid: Option<u32>) {
            let (daemon, relay) = Connection::pair().unwrap();
            self.daemon = Some(Daemon::new(
                daemon,
                self.camera.clone(),
                active_uid,
                self.packed_daemon,
                self.setup,
            ));
            self.flow.connect(relay);
            self.run();
        }

        fn want(&self) -> Want {
            Want {
                camera: CameraId::new("virtual-0").unwrap(),
                layout: self.layout,
                rate: Fraction::new(200, 7).unwrap(),
            }
        }

        fn link(&mut self, linked: bool) {
            let want = linked.then(|| self.want());
            self.flow.set_want(want, &mut self.graph);
            self.run();
        }

        /// Exchanges messages until both sides are quiet.
        fn run(&mut self) {
            loop {
                let mut progressed = self.daemon.as_mut().is_some_and(Daemon::serve);
                if self.flow.fd().is_some_and(readable) {
                    self.flow.readable(&mut self.graph);
                    progressed = true;
                }
                let back = std::mem::take(&mut self.graph.back);
                for index in &back {
                    self.flow.returned(*index);
                }
                if !back.is_empty() {
                    self.flow.settle(&mut self.graph);
                    progressed = true;
                }
                if !progressed {
                    return;
                }
            }
        }

        fn phase(&self) -> Phase {
            self.daemon.as_ref().unwrap().fake.phase()
        }

        /// The daemon publishes `count` frames, each exchanged at once;
        /// returns how many it could place in a slot.
        fn frames(&mut self, count: usize) -> usize {
            let mut placed = 0;
            for _ in 0..count {
                if self
                    .daemon
                    .as_mut()
                    .unwrap()
                    .fake
                    .publish_frame()
                    .unwrap()
                    .is_some()
                {
                    placed += 1;
                }
                self.run();
            }
            placed
        }

        fn daemon_slots(&self) -> usize {
            self.flow
                .ring
                .as_ref()
                .map_or(0, |r| r.count(Holder::Daemon))
        }
    }

    fn open_fds() -> usize {
        std::fs::read_dir("/proc/self/fd").unwrap().count()
    }

    /// No link: Hello and ListCameras only, the daemon stays Ready. The
    /// first link opens, loads and starts; frames reach the graph once each
    /// from the slots the daemon stamped (same pages, no copy); the last
    /// unlink closes at once and every slot comes back.
    #[test]
    fn opens_on_first_link_and_closes_on_last_unlink() {
        let _serial = crate::serial();
        let mut bench = Bench::new();
        bench.connect(Some(uid()));
        assert_eq!(bench.phase(), Phase::Ready);
        assert_eq!(bench.flow.camera().unwrap().id.as_str(), "virtual-0");
        assert_eq!(bench.graph.triggers, 0);

        bench.link(true);
        assert_eq!(bench.phase(), Phase::Streaming);
        assert_eq!(bench.daemon_slots(), 4);
        for n in 0..30 {
            assert_eq!(bench.frames(1), 1);
            let &(index, sequence, discontinuity) = bench.graph.frames.last().unwrap();
            assert_eq!(sequence, n);
            // A new stream's first frame is a discontinuity (r9).
            assert_eq!(discontinuity, n == 0);
            // The pages the daemon stamped are the ones queued: no copy.
            assert_eq!(read_stamp(bench.memfds[index].as_fd()).unwrap(), sequence);
        }
        assert_eq!(bench.graph.frames.len(), 30);
        assert_eq!(bench.graph.triggers, 30);

        bench.link(false);
        assert_eq!(bench.phase(), Phase::Ready);
        assert_eq!(bench.daemon_slots(), 0);
        let notices = bench.flow.take_notices();
        assert!(notices.stream_closed);
        assert_eq!(notices.disconnected, None);
        let lines = bench.flow.report().lines();
        assert!(
            lines.iter().all(|line| line.contains(" PASS ")),
            "{lines:?}"
        );
    }

    /// The discontinuity flags of the frames queued since `before`.
    fn flags_since(bench: &Bench, before: usize) -> Vec<bool> {
        bench.graph.frames[before..]
            .iter()
            .map(|&(_, _, discontinuity)| discontinuity)
            .collect()
    }

    /// Every daemon stream has its own sequence-to-pts relation: its first
    /// frame queued carries the discontinuity, the frames after it do not
    /// (test frame r8, T12s; since r9 the first stream's too).
    #[test]
    fn a_new_daemon_stream_starts_with_a_discontinuity() {
        let _serial = crate::serial();
        let mut bench = Bench::new();
        bench.connect(Some(uid()));
        for round in 0..3 {
            bench.link(true);
            assert_eq!(bench.phase(), Phase::Streaming);
            let before = bench.graph.frames.len();
            assert_eq!(bench.frames(5), 5);
            assert_eq!(
                flags_since(&bench, before),
                [true, false, false, false, false],
                "round {round}"
            );
            bench.link(false);
            assert_eq!(bench.phase(), Phase::Ready);
        }
    }

    /// Test frame r9, T12s: the flag is set when the new stream opens, so
    /// it holds on every path. A rebuild of the buffer set while streaming
    /// (step 2 of the recovery: PipeWire drops the ring and hands a new set
    /// of 7) closes the stream and opens a new one whose first frame carries
    /// the flag; so does the first stream after a refused OpenStream.
    #[test]
    fn a_rebuilt_ring_and_a_refused_open_start_with_a_discontinuity() {
        let _serial = crate::serial();
        let mut bench = Bench::new();
        bench.connect(Some(uid()));
        bench.link(true);
        assert_eq!(bench.frames(3), 3);

        let (allocator, _) = Allocator::open(Path::new(UDMABUF_DEVICE));
        bench.flow.clear_ring();
        bench.flow.settle(&mut bench.graph);
        bench.run();
        assert_eq!(bench.phase(), Phase::Ready);
        for index in 0..7 {
            let memory = allocator.allocate(&bench.layout).unwrap();
            assert_eq!(bench.flow.add_buffer(bench.layout, memory), Some(index));
            bench.flow.returned(index);
        }
        bench.flow.settle(&mut bench.graph);
        bench.run();
        assert_eq!(bench.phase(), Phase::Streaming);
        assert_eq!(bench.daemon_slots(), 7);
        let before = bench.graph.frames.len();
        assert_eq!(bench.frames(4), 4);
        assert_eq!(flags_since(&bench, before), [true, false, false, false]);
        // The new stream's sequence starts again: the follower needs the flag.
        assert_eq!(bench.graph.frames[before].1, 0);

        // A rate the camera does not offer: OpenStream is refused, the flow
        // stalls with no open stream; the next want opens one.
        bench.link(false);
        let mut want = bench.want();
        want.rate = Fraction::new(300, 1).unwrap();
        bench.flow.set_want(Some(want), &mut bench.graph);
        bench.run();
        assert_eq!(bench.phase(), Phase::Ready);
        assert!(bench.flow.open.is_none());
        bench.link(true);
        assert_eq!(bench.phase(), Phase::Streaming);
        let before = bench.graph.frames.len();
        assert_eq!(bench.frames(3), 3);
        assert_eq!(flags_since(&bench, before), [true, false, false]);
    }

    /// The glue creates the node only when woken: the Cameras reply and
    /// every CameraChanged raise the notice that wakes it; a link does not.
    #[test]
    fn the_camera_list_raises_its_notice() {
        use hyprnux_camera_stack_proto::CameraChanged;
        let _serial = crate::serial();
        let mut bench = Bench::new();
        bench.connect(Some(uid()));
        assert!(bench.flow.camera().is_some());
        assert!(bench.flow.take_notices().cameras_changed);

        bench.link(true);
        assert!(!bench.flow.take_notices().cameras_changed);

        let camera = bench.flow.camera().unwrap().clone();
        for (change, listed) in [
            (CameraChange::Removed, false),
            (CameraChange::Added, true),
            (CameraChange::Changed, true),
        ] {
            let changed = Message::CameraChanged(CameraChanged {
                change,
                camera: camera.clone(),
            });
            bench.flow.event(changed, &mut bench.graph).unwrap();
            assert!(bench.flow.take_notices().cameras_changed);
            assert_eq!(bench.flow.camera().is_some(), listed);
        }
    }

    /// 100 link/unlink cycles with frames in each: the daemon streams only
    /// while linked, and the process's descriptor count is the same after.
    #[test]
    fn hundred_link_cycles_keep_the_descriptor_count() {
        let _serial = crate::serial();
        let mut bench = Bench::new();
        bench.connect(Some(uid()));
        let before = open_fds();
        for _ in 0..100 {
            bench.link(true);
            assert_eq!(bench.phase(), Phase::Streaming);
            assert_eq!(bench.frames(3), 3);
            bench.link(false);
            assert_eq!(bench.phase(), Phase::Ready);
        }
        assert_eq!(open_fds(), before);
        assert_eq!(bench.graph.frames.len(), 300);
        let lines = bench.flow.report().lines();
        assert!(lines[0].contains("unlinks=100"), "{}", lines[0]);
        assert!(
            lines.iter().all(|line| line.contains(" PASS ")),
            "{lines:?}"
        );
    }

    /// The daemon dies while streaming: the relay keeps its camera (the
    /// node stays), takes back every slot, and once the daemon is back it
    /// opens again on its own and frames resume.
    #[test]
    fn the_daemon_vanishes_and_comes_back() {
        let _serial = crate::serial();
        let mut bench = Bench::new();
        bench.connect(Some(uid()));
        bench.link(true);
        assert_eq!(bench.frames(5), 5);
        bench.daemon = None;
        bench.run();
        assert!(!bench.flow.connected());
        assert_eq!(
            bench.flow.take_notices().disconnected,
            Some(Disconnect::PeerClosed)
        );
        assert!(bench.flow.camera().is_some());
        assert_eq!(bench.daemon_slots(), 0);

        bench.connect(Some(uid()));
        assert_eq!(bench.phase(), Phase::Streaming);
        assert_eq!(bench.frames(5), 5);
        assert_eq!(bench.graph.frames.len(), 10);
    }

    /// Consumers holding each buffer for 2, then 3 graph cycles, with the
    /// default ring of 4. The daemon always keeps a free slot, so frames
    /// never stop. Holding 2 costs nothing; holding 3 leaves no free slot
    /// for every fourth frame, which goes back at once, is counted, and
    /// marks the next frame queued as a discontinuity (a ring of 5 would
    /// carry it: 3 held, 1 being written, 1 free).
    #[test]
    fn consumers_holding_buffers_never_starve_the_daemon() {
        let _serial = crate::serial();
        for (hold, queued) in [(2, 60), (3, 45)] {
            let mut bench = Bench::new();
            bench.graph.hold = hold;
            bench.connect(Some(uid()));
            bench.link(true);
            assert_eq!(bench.frames(60), 60, "hold {hold}");
            assert_eq!(bench.graph.frames.len(), queued, "hold {hold}");
            assert!(bench.daemon_slots() >= 1);
            let lines = bench.flow.report().lines();
            assert!(
                lines[3].starts_with("TEST-FRAME item=12 PASS"),
                "{}",
                lines[3]
            );
            // Exactly the stream's first frame and the frames queued right
            // after a dropped one are flagged as discontinuities.
            let mut last = None;
            for &(_, sequence, gap) in &bench.graph.frames {
                assert_eq!(gap, last.is_none_or(|l| sequence > l + 1), "hold {hold}");
                last = Some(sequence);
            }
        }
    }

    /// R3-F3 (test frame r3): with the ring PipeWire allocates by default,
    /// consumers holding each buffer 3 or 4 graph cycles (a 3-period hold,
    /// with jitter) get every frame: none goes back unqueued.
    #[test]
    fn the_default_ring_carries_a_three_period_holder() {
        let _serial = crate::serial();
        let ring = usize::try_from(crate::params::BUFFERS_DEFAULT).unwrap();
        for hold in [3, 4] {
            let mut bench = Bench::with_ring(ring);
            bench.graph.hold = hold;
            bench.connect(Some(uid()));
            bench.link(true);
            assert_eq!(bench.frames(60), 60, "hold {hold}");
            assert_eq!(bench.graph.frames.len(), 60, "hold {hold}");
            // Only the stream's first frame is a discontinuity.
            assert!(
                bench.graph.frames[1..].iter().all(|&(_, _, gap)| !gap),
                "hold {hold}"
            );
        }
    }

    /// PipeWire takes one released buffer back per cycle, and
    /// with a cycle per frame each cycle a consumer is late leaves one more
    /// buffer in the graph for good. Four late cycles in 60 frames, the
    /// default ring: without the drain cycles the daemon is left with one
    /// slot and frames go back unqueued; with them (run at each cycle's end,
    /// as the node does) it keeps two at every frame and none goes back.
    #[test]
    fn drain_cycles_take_back_what_late_consumers_left() {
        let _serial = crate::serial();
        let ring = usize::try_from(crate::params::BUFFERS_DEFAULT).unwrap();
        for drain in [false, true] {
            let mut bench = Bench::with_ring(ring);
            bench.graph.hold = 1;
            bench.graph.one_per_cycle = true;
            bench.connect(Some(uid()));
            bench.link(true);
            let mut fewest = ring;
            for frame in 0..60 {
                if frame % 10 == 5 && frame < 45 {
                    bench.graph.late = 1;
                }
                assert_eq!(bench.frames(1), 1, "drain {drain}");
                if drain {
                    bench.flow.drain(&mut bench.graph);
                    bench.run();
                }
                if frame >= 2 {
                    fewest = fewest.min(bench.daemon_slots());
                }
            }
            let queued = bench.graph.frames.len();
            if drain {
                assert_eq!(queued, 60);
                assert!(fewest >= DAEMON_SLOTS_LATE, "{fewest}");
                assert!(bench.flow.report().lines()[3].contains("drain-cycles="));
            } else {
                assert!(queued < 60, "{queued}");
                assert!(fewest < DAEMON_SLOTS_LATE, "{fewest}");
            }
        }
    }

    /// Test frame r6, 12f: consumers that never give a buffer back. With a
    /// ring of 4 the first 3 frames are queued, then every frame goes back
    /// unqueued; the 28th of those raises the starved notice with the time
    /// of the first, and so does every 4th after it (r7, T12s: the glue's
    /// next step must not wait another second). Once a buffer comes back
    /// the count starts again; a stream's end clears it too.
    #[test]
    fn a_held_ring_raises_the_starved_notice() {
        let _serial = crate::serial();
        let frames = usize::try_from(STARVED_FRAMES).unwrap();
        let retry = usize::try_from(RETRY_FRAMES).unwrap();
        let mut bench = Bench::new();
        bench.graph.hold = u64::MAX;
        bench.connect(Some(uid()));
        bench.link(true);
        let before = monotonic_ns();
        assert_eq!(bench.frames(3 + frames - 1), 3 + frames - 1);
        assert_eq!(bench.graph.frames.len(), 3);
        assert_eq!(bench.flow.take_notices().starved, None);
        assert_eq!(bench.frames(1), 1);
        let since = bench.flow.take_notices().starved.unwrap();
        assert!(since >= before && since <= monotonic_ns());
        for _ in 0..3 {
            assert_eq!(bench.frames(retry - 1), retry - 1);
            assert_eq!(bench.flow.take_notices().starved, None);
            assert_eq!(bench.frames(1), 1);
            assert_eq!(bench.flow.take_notices().starved, Some(since));
        }

        // The consumers read again: buffers come back, no notice.
        bench.graph.hold = 0;
        assert_eq!(bench.frames(frames * 2), frames * 2);
        assert_eq!(bench.flow.take_notices().starved, None);
        assert_eq!(bench.flow.starved, 0);

        // Held again, then the last unlink: the count does not survive.
        bench.graph.hold = u64::MAX;
        assert_eq!(bench.frames(10), 10);
        assert!(bench.flow.starved > 0);
        bench.link(false);
        assert_eq!((bench.flow.starved, bench.flow.starved_since), (0, None));
    }

    /// A refused Hello (the uid does not own the seat) ends the connection
    /// with the reason; a seat-inactive stop ends it too, for the node to
    /// go; neither is a version refusal.
    #[test]
    fn refusals_and_seat_changes_end_the_connection() {
        let _serial = crate::serial();
        let mut bench = Bench::new();
        bench.connect(None);
        assert_eq!(
            bench.flow.take_notices().disconnected,
            Some(Disconnect::Refused(RefuseReason::Role))
        );
        assert!(!bench.flow.version_refused());

        bench.connect(Some(uid()));
        bench.link(true);
        let daemon = bench.daemon.as_mut().unwrap();
        daemon.fake.stop_stream(StopReason::SeatInactive).unwrap();
        bench.run();
        let notices = bench.flow.take_notices();
        assert_eq!(notices.disconnected, Some(Disconnect::SeatInactive));
        assert!(notices.stream_closed);
        assert_eq!(bench.daemon_slots(), 0);

        // Any other stop stalls until the want changes.
        bench.connect(Some(uid()));
        assert_eq!(bench.phase(), Phase::Streaming);
        let daemon = bench.daemon.as_mut().unwrap();
        daemon.fake.stop_stream(StopReason::Error).unwrap();
        bench.run();
        assert_eq!(bench.phase(), Phase::Ready);
        bench.link(false);
        bench.link(true);
        assert_eq!(bench.phase(), Phase::Streaming);
    }

    /// Garbage from the daemon ends the connection; the relay never acts on
    /// a malformed datagram.
    #[test]
    fn malformed_datagrams_end_the_connection() {
        let _serial = crate::serial();
        let mut bench = Bench::new();
        bench.connect(Some(uid()));
        bench
            .daemon
            .as_ref()
            .unwrap()
            .fake
            .send_raw(&[0u8; 7], &[])
            .unwrap();
        bench.run();
        assert!(matches!(
            bench.flow.take_notices().disconnected,
            Some(Disconnect::Failed(_))
        ));
    }

    /// A new PipeWire negotiation while streaming (another format): the old
    /// stream closes, the new ring opens a new one.
    #[test]
    fn a_new_ring_reopens_the_stream() {
        let _serial = crate::serial();
        let mut bench = Bench::new();
        bench.connect(Some(uid()));
        bench.link(true);
        assert_eq!(bench.frames(2), 2);
        let (allocator, _) = Allocator::open(Path::new(UDMABUF_DEVICE));
        let size = Size::new(640, 480).unwrap();
        let layout = Layout::linear(PixelFormat::Yuy2, size, StrideAlign::DEFAULT).unwrap();
        bench.flow.clear_ring();
        let _ = bench.flow.take_notices();
        for index in 0..3 {
            let memory = allocator.allocate(&layout).unwrap();
            assert_eq!(bench.flow.add_buffer(layout, memory), Some(index));
            // Each new buffer raises the notice that makes the glue settle
            // the flow (r8: a buffers-only renegotiation changes no stream
            // state); taking it clears it.
            assert!(bench.flow.take_notices().ring_changed);
            assert!(!bench.flow.take_notices().ring_changed);
            bench.flow.returned(index);
        }
        bench.layout = layout;
        bench.link(true);
        assert_eq!(bench.phase(), Phase::Streaming);
        assert_eq!(bench.daemon_slots(), 3);
        assert_eq!(bench.frames(3), 3);
    }

    /// r5 finding 1: OpenStream asks the layout kind of the ring, so a
    /// packed I420 ring (a MemFd consumer's) and a linear one (a DmaBuf
    /// consumer's) each stream in their own layout from a daemon that
    /// writes both (the virtual pipeline); a ring in no stack layout asks
    /// nothing. Where both kinds give the same layout, the ask is Linear.
    #[test]
    fn rings_ask_their_own_layout_kind() {
        let _serial = crate::serial();
        let size = Size::new(1280, 720).unwrap();
        let packed = Layout::packed(PixelFormat::I420, size).unwrap();
        let linear = Layout::linear(PixelFormat::I420, size, StrideAlign::DEFAULT).unwrap();
        assert_ne!(packed, linear);
        assert_eq!(layout_kind(&packed), Some(LayoutKind::Packed));
        assert_eq!(layout_kind(&linear), Some(LayoutKind::Linear));
        for format in [PixelFormat::Nv12, PixelFormat::Yuy2] {
            let both = Layout::packed(format, size).unwrap();
            assert_eq!(
                both,
                Layout::linear(format, size, StrideAlign::DEFAULT).unwrap()
            );
            assert_eq!(layout_kind(&both), Some(LayoutKind::Linear), "{format:?}");
        }
        let wide = Size::new(854, 480).unwrap();
        let a256 = StrideAlign::new(256).unwrap();
        let foreign = Layout::linear(PixelFormat::Nv12, wide, a256).unwrap();
        assert_eq!(layout_kind(&foreign), None);
        let mut bench = Bench::new();
        bench.packed_daemon = true;
        bench.connect(Some(uid()));
        bench.link(true);
        assert_eq!(bench.frames(2), 2);
        let (allocator, _) = Allocator::open(Path::new(UDMABUF_DEVICE));
        for layout in [packed, linear] {
            bench.flow.clear_ring();
            for index in 0..3 {
                let memory = allocator.allocate(&layout).unwrap();
                assert_eq!(bench.flow.add_buffer(layout, memory), Some(index));
                bench.flow.returned(index);
            }
            bench.layout = layout;
            bench.link(true);
            assert_eq!(bench.phase(), Phase::Streaming, "{layout:?}");
            assert_eq!(bench.frames(3), 3, "{layout:?}");
        }
    }

    /// Found on the real camera: its daemon opens the linear layout
    /// only. The rings PipeWire negotiates whose layout is the linear one
    /// stream from it: a MemFd ring of YUY2 or NV12 at 1280x720 (the packed
    /// layout equals the linear one there; v4l2-relayd takes YUY2 MemFd at
    /// 1280x720) and a DmaBuf ring of NV12 at 1280x720 and 1920x1080. A
    /// MemFd ring whose packed layout is not the linear one (NV12 at
    /// 1920x1080) asks Packed and is refused: the daemon opens nothing.
    #[test]
    fn rings_stream_from_a_daemon_that_writes_the_linear_layout_only() {
        use crate::params::DataKind;
        let _serial = crate::serial();
        let s720 = Size::new(1280, 720).unwrap();
        let s1080 = Size::new(1920, 1080).unwrap();
        let rings = [
            (DataKind::MemFd, PixelFormat::Yuy2, s720),
            (DataKind::MemFd, PixelFormat::Nv12, s720),
            (DataKind::DmaBuf, PixelFormat::Nv12, s720),
            (DataKind::DmaBuf, PixelFormat::Nv12, s1080),
        ];
        for (data, format, size) in rings {
            let layout = Layout::of_kind(format, size, data.layout_kind()).unwrap();
            let what = format!("{data:?} {format:?} {size:?}");
            assert_eq!(layout_kind(&layout), Some(LayoutKind::Linear), "{what}");
            let mut bench = Bench::with_layout(layout, 4);
            bench.connect(Some(uid()));
            bench.link(true);
            assert_eq!(bench.phase(), Phase::Streaming, "{what}");
            assert_eq!(bench.frames(5), 5, "{what}");
            assert_eq!(bench.graph.frames.len(), 5, "{what}");
            bench.link(false);
            assert_eq!(bench.phase(), Phase::Ready, "{what}");
        }

        let layout = Layout::of_kind(PixelFormat::Nv12, s1080, DataKind::MemFd.layout_kind());
        let layout = layout.unwrap();
        assert_eq!(layout_kind(&layout), Some(LayoutKind::Packed));
        let mut bench = Bench::with_layout(layout, 4);
        bench.connect(Some(uid()));
        bench.link(true);
        assert_eq!(bench.phase(), Phase::Ready);
        assert!(bench.flow.open.is_none());
        assert!(bench.graph.frames.is_empty());
    }

    /// MemFd consumers (libwebrtc, pipewiresrc) at the sizes where
    /// the packed layout is not the linear one: the ring is the fixed
    /// format's ring layout (linear), the linear-only daemon streams into
    /// it, and each frame is published in the packed layout the consumer
    /// fixed, moved there in place (the stamp at offset 0 stays). DmaBuf
    /// rings publish the ring's own layout, untouched.
    #[test]
    fn memfd_rings_stream_linear_and_publish_packed() {
        use crate::params::{DataKind, Fixed};
        let _serial = crate::serial();
        let rings = [
            (DataKind::MemFd, PixelFormat::Nv12, (1920, 1080)),
            (DataKind::MemFd, PixelFormat::I420, (1280, 720)),
            (DataKind::MemFd, PixelFormat::I420, (854, 480)),
            (DataKind::MemFd, PixelFormat::Yuy2, (1280, 720)),
            (DataKind::DmaBuf, PixelFormat::I420, (1920, 1080)),
        ];
        for (data, format, (w, h)) in rings {
            let size = Size::new(w, h).unwrap();
            let fixed = Fixed {
                layout: Layout::of_kind(format, size, data.layout_kind()).unwrap(),
                rate: Fraction::new(200, 7).unwrap(),
                data,
            };
            let ring = fixed.ring_layout();
            let what = format!("{data:?} {format:?} {w}x{h}");
            assert_eq!(layout_kind(&ring), Some(LayoutKind::Linear), "{what}");
            let mut bench = Bench::with_layout(ring, 4);
            bench.graph.publish = Some(fixed.layout);
            bench.connect(Some(uid()));
            bench.link(true);
            assert_eq!(bench.phase(), Phase::Streaming, "{what}");
            for n in 0..5 {
                assert_eq!(bench.frames(1), 1, "{what}");
                let &(index, sequence, _) = bench.graph.frames.last().unwrap();
                assert_eq!(sequence, n, "{what}");
                let stamp = read_stamp(bench.memfds[index].as_fd()).unwrap();
                assert_eq!(stamp, sequence, "{what}");
            }
            assert_eq!(bench.graph.layouts, [fixed.layout; 5], "{what}");
        }
    }

    /// Synthetic PipeWire events, in the order a session manager produces
    /// them: the daemon streams exactly while the stream is Streaming with a
    /// fixed format, and closes on every other state.
    #[test]
    fn link_events_drive_open_and_close() {
        let _serial = crate::serial();
        let mut bench = Bench::new();
        bench.connect(Some(uid()));
        let camera = CameraId::new("virtual-0").unwrap();
        let fixed = Some((bench.layout, Fraction::new(15, 1).unwrap()));
        let mut links = Links::default();
        let script = [
            (LinkEvent::Streaming(false), Phase::Ready), // connecting
            (LinkEvent::Fixed(fixed), Phase::Ready),     // paused, format fixed
            (LinkEvent::Streaming(true), Phase::Streaming),
            (LinkEvent::Streaming(true), Phase::Streaming), // a second follower
            (LinkEvent::Streaming(false), Phase::Ready),    // last link gone
            (LinkEvent::Streaming(true), Phase::Streaming),
            (LinkEvent::Fixed(None), Phase::Ready), // format cleared
            (LinkEvent::Fixed(fixed), Phase::Streaming),
            (LinkEvent::Streaming(false), Phase::Ready), // error or unconnected
        ];
        for (step, (event, phase)) in script.into_iter().enumerate() {
            let want = links.apply(event, &camera);
            bench.flow.set_want(want, &mut bench.graph);
            bench.run();
            assert_eq!(bench.phase(), phase, "step {step}: {event:?}");
            if phase == Phase::Streaming {
                assert_eq!(bench.frames(2), 2);
            }
        }
        let lines = bench.flow.report().lines();
        assert!(
            lines[0].contains("stream-on-with-0-links=0"),
            "{}",
            lines[0]
        );
    }

    /// The user's settings under a fresh folder of the test run: the user's
    /// folder (with `presets/` and `sensors/`) and the settings reading it;
    /// no shipped level, an empty machine one.
    fn user_settings(name: &str) -> (PathBuf, UserSettings) {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root = base.join(format!("{name}-{}-{stamp}", std::process::id()));
        let user = root.join("user");
        std::fs::create_dir_all(user.join("presets")).unwrap();
        std::fs::create_dir_all(user.join("sensors")).unwrap();
        let folders = Folders {
            shipped: None,
            machine: root.join("machine"),
            user: Some(user.clone()),
        };
        (user, UserSettings::at(Some(folders)))
    }

    /// The options the daemon took, oldest first.
    fn sent(bench: &Bench) -> Vec<(MessageKind, StreamOptions)> {
        bench.daemon.as_ref().unwrap().fake.options().to_vec()
    }

    /// PARITY C.4 and C.6: a change of the user's files while the stream
    /// runs goes in SetOptions on the same stream (no new OpenStream, no
    /// discontinuity), with the camera's sensor file as text; a change that
    /// says nothing new (a comment) sends nothing; with no stream, the next
    /// OpenStream reads the files.
    #[test]
    fn the_users_files_reach_the_running_stream() {
        let _serial = crate::serial();
        let (dir, settings) = user_settings("flow-live");
        let config = dir.join("config.toml");
        std::fs::write(&config, "brightness = 0.25\n").unwrap();
        let mut bench = Bench::new();
        bench.flow.settings = settings;
        bench.camera.sensor = Some(SensorName::new("ov08x40").unwrap());
        bench.connect(Some(uid()));
        bench.link(true);
        assert_eq!(bench.phase(), Phase::Streaming);
        let opened = sent(&bench);
        assert_eq!(opened.len(), 1);
        assert_eq!(opened[0].0, MessageKind::OpenStream);
        assert_eq!(opened[0].1.as_str(), "brightness = 0.25\n");
        assert!(opened[0].1.sensor().is_none());
        let before = bench.graph.frames.len();
        assert_eq!(bench.frames(3), 3);

        let kelvin = "ccm-fallback-kelvin = 4500\n";
        std::fs::write(&config, "brightness = 0.5\n").unwrap();
        std::fs::write(dir.join("sensors/ov08x40.toml"), kelvin).unwrap();
        bench.flow.settings_changed(&mut bench.graph);
        bench.run();
        let set = sent(&bench);
        assert_eq!(set.len(), 2);
        assert_eq!(set[1].0, MessageKind::SetOptions);
        assert_eq!(set[1].1.as_str(), "brightness = 0.5\n");
        assert_eq!(set[1].1.sensor().unwrap().as_str(), kelvin);
        assert_eq!(bench.phase(), Phase::Streaming);
        assert_eq!(bench.frames(3), 3);
        assert_eq!(
            flags_since(&bench, before),
            [true, false, false, false, false, false]
        );

        // A comment: the same level, nothing sent.
        std::fs::write(&config, "# Mine.\nbrightness = 0.5\n").unwrap();
        let last_id = bench.flow.last_id;
        bench.flow.settings_changed(&mut bench.graph);
        bench.run();
        assert_eq!(bench.flow.last_id, last_id);

        // No stream: nothing sent; the next OpenStream reads the files.
        bench.link(false);
        std::fs::write(&config, "brightness = 0.75\n").unwrap();
        bench.flow.settings_changed(&mut bench.graph);
        bench.run();
        assert_eq!(sent(&bench).len(), 2);
        bench.link(true);
        let reopened = sent(&bench);
        assert_eq!(reopened.len(), 3);
        assert_eq!(reopened[2].0, MessageKind::OpenStream);
        assert_eq!(reopened[2].1.as_str(), "brightness = 0.75\n");
        assert_eq!(reopened[2].1.sensor().unwrap().as_str(), kelvin);
    }

    /// PARITY C.4 and C.6: a 1.0 daemon gets the keys alone in OpenStream
    /// (its decoder refuses the 1.1 texts) and no SetOptions: the stream
    /// runs on, the relay says it once and the change goes at the next
    /// start.
    #[test]
    fn an_older_daemon_gets_the_change_at_the_next_start() {
        let _serial = crate::serial();
        let (dir, settings) = user_settings("flow-older");
        let config = dir.join("config.toml");
        std::fs::write(&config, "preset = \"mine\"\nbrightness = 0.25\n").unwrap();
        std::fs::write(dir.join("presets/mine.toml"), "contrast = 1.2\n").unwrap();
        std::fs::write(
            dir.join("sensors/ov08x40.toml"),
            "ccm-fallback-kelvin = 4500\n",
        )
        .unwrap();
        let older = Version { major: 1, minor: 0 };
        let mut bench = Bench::new();
        bench.flow.settings = settings;
        bench.camera.sensor = Some(SensorName::new("ov08x40").unwrap());
        bench.setup = |fake| fake.speaking(Version { major: 1, minor: 0 });
        bench.connect(Some(uid()));
        assert_eq!(bench.flow.version, older);
        assert!(!bench.flow.live_options());
        bench.link(true);
        assert_eq!(bench.phase(), Phase::Streaming);
        let opened = sent(&bench);
        assert_eq!(opened.len(), 1);
        assert!(opened[0].1.as_str().contains("brightness = 0.25\n"));
        assert!(opened[0].1.preset().is_none());
        assert!(opened[0].1.sensor().is_none());

        let last_id = bench.flow.last_id;
        for brightness in ["0.5", "0.6"] {
            std::fs::write(
                &config,
                format!("preset = \"mine\"\nbrightness = {brightness}\n"),
            )
            .unwrap();
            bench.flow.settings_changed(&mut bench.graph);
            bench.run();
            assert_eq!(bench.flow.last_id, last_id);
            assert!(!bench.daemon.as_ref().unwrap().done);
            assert_eq!(bench.phase(), Phase::Streaming);
            assert_eq!(bench.frames(3), 3);
        }

        bench.link(false);
        bench.link(true);
        assert_eq!(bench.phase(), Phase::Streaming);
        let reopened = sent(&bench);
        assert_eq!(reopened.len(), 2);
        assert_eq!(reopened[1].0, MessageKind::OpenStream);
        assert!(reopened[1].1.as_str().contains("brightness = 0.6\n"));
        assert!(reopened[1].1.preset().is_none());
    }

    /// PARITY C.4 and C.6: a daemon that refuses SetOptions keeps its
    /// stream; the relay says it once, sends no more SetOptions on that
    /// connection, and the change goes at the next start.
    #[test]
    fn a_refused_set_options_falls_back_to_the_next_start() {
        let _serial = crate::serial();
        let (dir, settings) = user_settings("flow-refused");
        let config = dir.join("config.toml");
        std::fs::write(&config, "brightness = 0.25\n").unwrap();
        let mut bench = Bench::new();
        bench.flow.settings = settings;
        bench.setup = |fake| fake.refusing_set_options(RefuseReason::Unsupported);
        bench.connect(Some(uid()));
        bench.link(true);
        assert!(bench.flow.live_options());
        let last_id = bench.flow.last_id;

        std::fs::write(&config, "brightness = 0.5\n").unwrap();
        bench.flow.settings_changed(&mut bench.graph);
        bench.run();
        // Sent once and refused: the stream runs on with its start values.
        assert_eq!(bench.flow.last_id, last_id + 1);
        assert!(bench.flow.no_live_options);
        assert!(!bench.flow.live_options());
        assert_eq!(sent(&bench).len(), 1);
        assert_eq!(bench.phase(), Phase::Streaming);
        assert_eq!(bench.frames(3), 3);

        std::fs::write(&config, "brightness = 0.75\n").unwrap();
        bench.flow.settings_changed(&mut bench.graph);
        bench.run();
        assert_eq!(bench.flow.last_id, last_id + 1);

        bench.link(false);
        bench.link(true);
        assert_eq!(bench.phase(), Phase::Streaming);
        let reopened = sent(&bench);
        assert_eq!(reopened.len(), 2);
        assert_eq!(reopened[1].0, MessageKind::OpenStream);
        assert_eq!(reopened[1].1.as_str(), "brightness = 0.75\n");
    }
}
