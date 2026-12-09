//! The camera pipelines (service specification 2.4 to 2.6): `ipu6` on the
//! kernel and `fake:<scenario>` on the paced fake run this same code, the
//! real loop over the capture kernel's one event set and the real GPU.
//!
//! - **Idle**: the listener and the client sockets are the only watched
//!   fds; the loop waits with no timeout. No capture buffer, no DRM fd, no
//!   GPU device exist.
//! - **First Start**: the graph lock, the graph walk (packed lines, else
//!   16-bit containers), the Vulkan device on the Intel GPU, the capture
//!   lane ladder (L0a, then L1), the relay's buffers imported, the ISP pass
//!   bound to them, STREAMON. Then Ack. A start that fails is refused and
//!   undoes everything it did.
//! - **Streaming** ([`frame`]): W1 is a captured frame (the stream's
//!   start-of-frame wake), W2 the GPU completion. The relay's socket is
//!   watched for nothing but errors and hang-ups while streaming and read
//!   at W1, and at W2 when a frame waits for the GPU (the output slot it
//!   needs may have come back since the last W1). No frame in 4 periods
//!   after the last start of frame stops the stream with
//!   `StreamStopped(Error)`: the sensor stopped, since a GPU that falls
//!   behind queues frames in order ([`frame::WAIT_DEPTH`]), then drops
//!   them, and leaves the capture buffers queued
//!   ([`frame::KEEP_QUEUED`]). A settings change is read at W1; a change of
//!   the stream's structure rebuilds its pass live ([`rebuild`]): its
//!   pipelines compiled on a thread of the stream's scope, then the pass
//!   built at a W1. A stop waits for that thread.
//! - **Stop, Close, the relay gone**: in the same wake, STREAMOFF, the GPU
//!   work finished, the imports dropped, REQBUFS(0), the device destroyed,
//!   the graph lock released; then the reply.
//!
//! Each start is a call of [`CameraDaemon::stream_session`], whose locals
//! (the Vulkan instance and device, the imports, the ISP pass, the capture
//! stream) live exactly as long as the stream: they borrow one another, and
//! returning from the call drops them in order.

mod defects;
mod describe;
pub(crate) mod files;
mod frame;
pub mod lanes;
mod light;
mod line_time;
mod look;
mod loops;
mod noise;
mod quad;
pub mod raw_save;
mod rebuild;
mod sensor_files;
mod served;
#[cfg(feature = "fake-camera")]
pub mod slow;
mod state;
mod state_file;
mod stats;

use std::num::{NonZeroU32, NonZeroU64, NonZeroUsize};
use std::os::fd::{AsFd, BorrowedFd};
use std::path::PathBuf;
use std::thread::Scope;

use anyhow::Result;
use hyprnux_camera_stack_aaa::colour::ColourTuning;
use hyprnux_camera_stack_capture::controls::{DriverLimits, CID_DIGITAL_GAIN};
use hyprnux_camera_stack_capture::graph::{self, Want};
use hyprnux_camera_stack_capture::kernel::{Interest, Kernel, Locked, Ready, Topology};
use hyprnux_camera_stack_capture::stream::{Lane, Outcome, Outcomes, Stream, StreamConfig};
use hyprnux_camera_stack_capture::Trace;
use hyprnux_camera_stack_gpu::{
    ComputeDevice, ImportKind, ImportMemoryType, ImportedBuffer, LedgerSnapshot, OwnedBytes,
    RenderMinor, VulkanInstance, VENDOR_INTEL,
};
use hyprnux_camera_stack_isp::{GainGrid, HistogramBins, Packing, SensorConfig};
use hyprnux_camera_stack_proto::{
    check, grant, negotiate_minor, CameraChanged, CameraInfo, CameraList, Connection, Envelope,
    Features, Grant, Hello, Layout, LayoutKind, Listener, Message, MessageKind, OpenStream,
    PeerCredentials, Phase, PixelFormat, RecvError, RefuseReason, RequestId, SendError, SetOptions,
    Size, SlotSet, Status, StopReason, StreamOpened, StreamState, Verdict, Welcome, VERSION,
};
use hyprnux_camera_stack_route::{stream_layout, IspShape};
use hyprnux_camera_stack_sensor::config::Source;
use hyprnux_camera_stack_sensor::description::{Mode, SensorDescription};
use hyprnux_camera_stack_sensor::ledger::{Applied, CallSpan, ControlBatch, ControlState};
use hyprnux_camera_stack_sensor::probe::Probed;
use hyprnux_camera_stack_sensor::served_state::{Defaults, Reason};
use hyprnux_camera_stack_sensor::settings::Reduction;
use hyprnux_camera_stack_sensor::units::{Size as SensorSize, Timestamp};
use hyprnux_camera_stack_uapi::{monotonic_ns, DmaBuf, FolderWatch, MappedMemfd};

use crate::client::{Client, Leave, Watch};
use crate::pipeline::{CameraKernel, DataFiles};
use crate::stream::{frame_period, refuse, Refusal};

use self::defects::Defects;
use self::frame::{FramePath, Shared, Submitted};
use self::lanes::{CaptureLane, LanePolicy, OutputRing};
use self::loops::{CameraLoops, Missing, Proof};
use self::served::Served;
use self::state::Why;
use self::state_file::StateFile;
use self::stats::{Counters, Window};

/// Connections at once, all uids together, and from one uid.
const MAX_CLIENTS: usize = 32;
const MAX_CLIENTS_PER_UID: usize = 8;
/// Datagrams read from one client per loop turn.
const DATAGRAMS_PER_TURN: usize = 16;
/// Connections accepted per loop turn.
const ACCEPTS_PER_TURN: usize = 16;

/// The capture stream's tokens (its event source and its capture node).
const EVENTS: u64 = 1;
const CAPTURE: u64 = 2;
const LISTENER: u64 = 3;
/// The GPU completion of the frame in flight (its sync_file).
const GPU: u64 = 4;
/// The settings folders' inotify watch (PARITY C.1).
const WATCH: u64 = 5;
/// Client tokens: `generation << 16 | (FIRST_CLIENT + index)`.
const FIRST_CLIENT: u64 = 8;

/// No frame for this many periods after the last start of frame: a stall.
const STALL_PERIODS: u64 = 4;

/// What the command line gives a camera pipeline.
#[derive(Clone, Debug)]
pub struct CameraOptions {
    pub data: DataFiles,
    pub lanes: LanePolicy,
    /// Two thread-CPU reads per wake, for the p99 (N6).
    pub measure_cpu: bool,
    /// The first frame of each stream is checked against the CPU reference
    /// (N14): the ISP state is host-visible, the stream's end waits for it.
    pub check_exact: bool,
    /// Where the defect map is kept (`None`: not kept).
    pub state_dir: Option<PathBuf>,
    /// The override directory (settings and calibration).
    pub config_dir: PathBuf,
    /// `--save-raw`: frames whose capture bytes are written once the
    /// stream is down ([`raw_save`]).
    pub save_raw: Option<raw_save::RawSaveOptions>,
    /// `--slow-gpu` ([`slow`]): fake pipelines in `fake-camera` builds only.
    #[cfg(feature = "fake-camera")]
    pub slow_gpu: Option<slow::SlowGpu>,
    /// The root the bound drivers are looked up under, `/sys`.
    /// `None`: no tree, so no driver is bound (a fake pipeline given
    /// no `--sys-root`: it never reads the machine's own `/sys`).
    pub sys_root: Option<PathBuf>,
    /// Where the `served` file is kept (`None`: not kept).
    pub served_file: Option<PathBuf>,
}

/// Captured frames whose simulator truth is kept until their W2: enough for
/// the frames a slow GPU drops while one pass runs (a pass of 2 s spans 57
/// frames).
const TRUTHS: usize = 64;

/// The loops, the defect map and the proof of one stream.
struct Live {
    loops: CameraLoops,
    defects: Defects,
    proof: Option<Proof>,
    /// (buffer sequence, the simulator's frame and controls), by capture.
    truths: [Option<(u32, (u64, ControlState))>; TRUTHS],
    next_truth: usize,
    /// The stream's number, for the reload lines.
    number: u64,
    /// The catalog's sensor file and the mode, which a reload reads the
    /// settings and the sensor files against.
    base: SensorDescription,
    mode: Mode,
    /// What the files gave the stream: what a reload compares with.
    in_force: files::InForce,
    /// The last "settings read but not applied yet" line said for this
    /// stream: a reload says it again only when it differs.
    not_applied: String,
    /// The live rebuilds' cost ([`rebuild`]).
    switches: rebuild::Switches,
}

impl Live {
    fn note_truth(&mut self, sequence: u32, truth: Option<(u64, ControlState)>) {
        if let Some(truth) = truth {
            self.truths[self.next_truth] = Some((sequence, truth));
            self.next_truth = (self.next_truth + 1) % TRUTHS;
        }
    }

    fn truth(&self, sequence: u32) -> Option<(u64, ControlState)> {
        self.truths
            .iter()
            .flatten()
            .find(|(at, _)| *at == sequence)
            .map(|(_, truth)| *truth)
    }
}

/// The stream a relay opened.
struct OpenedStream {
    owner: usize,
    number: u64,
    size: Size,
    format: PixelFormat,
    memory: hyprnux_camera_stack_proto::MemoryKind,
    layout: Layout,
    slots: SlotSet,
    period_ns: u64,
    ring: Option<OutputRing>,
    streaming: bool,
    frames_ready: u64,
    outputs_skipped: u64,
    /// The user's settings keys, preset and sensor text, as the relay sent
    /// them with the stream or since in SetOptions.
    settings: files::Relayed,
}

/// Why a started stream ends.
#[derive(Debug)]
enum End {
    /// Stop from its relay: Ack once the stream is down.
    Stop { id: RequestId },
    /// Close from its relay: Ack once the stream is down, the stream gone.
    Close { id: RequestId },
    /// The relay left.
    Gone,
    /// The daemon stops it: StreamStopped(reason) to the relay.
    Daemon(StopReason, String),
}

/// A start that did not reach Ack.
struct StartRefused {
    reason: RefuseReason,
    why: String,
    /// Refused on L0a: the session starts again on L1.
    retry_l1: bool,
}

fn start_refused(reason: RefuseReason, why: impl ToString) -> StartRefused {
    StartRefused {
        reason,
        why: why.to_string(),
        retry_l1: false,
    }
}

/// The kernel's event set as the clients' [`Watch`].
struct KernelWatch<'a, K: Kernel>(&'a mut K);

impl<K: Kernel> Watch for KernelWatch<'_, K> {
    fn watch(
        &mut self,
        fd: BorrowedFd<'_>,
        token: u64,
        read: bool,
        write: bool,
    ) -> Result<(), String> {
        let interest = Interest {
            read,
            write,
            ..Interest::default()
        };
        self.0
            .register(fd, token, interest)
            .map_err(|error| error.to_string())
    }
}

/// Why a graph survey gave no camera to serve ([`CameraDaemon::discover`]).
enum Unserved {
    /// The graph was not read: no media device, its topology refused, or
    /// the data files that walk it missing. Whether the OV08X40's driver is
    /// bound is then read in `/sys`.
    Unread(Why),
    /// The graph was read; `ov08x40`: the OV08X40 is in it, which proves
    /// its driver is bound.
    Read { why: Why, ov08x40: bool },
}

/// The camera daemon over kernel `K`.
pub struct CameraDaemon<K: CameraKernel> {
    kernel: K,
    listener: Option<Listener>,
    seat_owner: Option<u32>,
    /// The camera served: none until the graph is read ([`Self::discover`],
    /// at the first ListCameras or OpenStream), then its sensor's. When the
    /// graph cannot be read, the phantom OV08X40 if that sensor is measured
    /// and its driver bound ([`state::keep_phantom`]), else none.
    served: Option<Served>,
    discovered: bool,
    /// How the last read of the graph ended, for the `served` file.
    reason: Reason,
    /// The camera the clients were last told of (CameraChanged); nothing
    /// is said at birth, so `None` until the first change.
    announced: Option<CameraInfo>,
    /// The `served` file, removed with the daemon.
    state: StateFile,
    clients: Vec<Option<Client>>,
    generation: u64,
    stream: Option<OpenedStream>,
    /// What the `served` file says of the digital gain and of the manual
    /// gain's bound: the first from the stream's open, the
    /// second only while a stream is open.
    known: state::Known,
    /// A Start waiting for the loop turn to end.
    start: Option<RequestId>,
    /// Why the running stream ends, once something said so.
    end: Option<End>,
    options: CameraOptions,
    streams: u64,
    /// Loop wakes since the daemon started (idle and streaming).
    wakes: u64,
    /// What the running stream session found (first-start.txt, last.txt).
    description: describe::Description,
    /// The settings files, each with its last good read.
    settings: files::Settings,
    /// The per-sensor files, each with its last good read.
    sensor_files: sensor_files::SensorFiles,
    /// The settings folders' watch (`None`: it could not be set up, no
    /// live reload), and what each of its folders holds.
    watch: Option<FolderWatch>,
    holds: Vec<files::Holds>,
    /// The folders changed or the relay's texts replaced since the stream
    /// read them: the running stream reads them again at its next W1.
    reload: Option<files::Reread>,
}

impl<K> CameraDaemon<K>
where
    K: CameraKernel<Export = DmaBuf>,
{
    pub fn new(
        mut kernel: K,
        listener: Listener,
        seat_owner: Option<u32>,
        options: CameraOptions,
    ) -> Result<Self> {
        kernel
            .register(listener.as_fd(), LISTENER, read_only())
            .map_err(|error| anyhow::anyhow!("watching the listener: {error}"))?;
        let (folders, holds): (Vec<_>, Vec<_>) =
            files::watched_folders(options.data.dir.as_deref(), &options.config_dir)
                .into_iter()
                .unzip();
        let watch = FolderWatch::new(folders, files::WATCHED_KINDS)
            .map_err(|error| error.to_string())
            .and_then(|watch| {
                kernel
                    .register(watch.as_fd(), WATCH, read_only())
                    .map(|()| watch)
                    .map_err(|error| error.to_string())
            });
        let watch = match watch {
            Ok(watch) => Some(watch),
            Err(why) => {
                note!("settings: the folders cannot be watched ({why}); read at each start only");
                None
            }
        };
        let state = StateFile::new(options.served_file.clone());
        let mut daemon = Self {
            kernel,
            listener: Some(listener),
            seat_owner,
            served: None,
            discovered: false,
            reason: Reason::Unread,
            announced: None,
            state,
            clients: Vec::new(),
            generation: 0,
            stream: None,
            known: state::Known::default(),
            start: None,
            end: None,
            options,
            streams: 0,
            wakes: 0,
            description: describe::Description::default(),
            settings: files::Settings::default(),
            sensor_files: sensor_files::SensorFiles::default(),
            watch,
            holds,
            reload: None,
        };
        // The daemon listens (the caller bound the socket): the file says
        // that nothing is served yet, and replaces an earlier daemon's.
        daemon.publish_state();
        Ok(daemon)
    }

    /// Serves forever (or until the listener and every client are gone).
    pub fn run(mut self) -> Result<()> {
        let mut ready = [Ready::default(); 16];
        while self.listener.is_some() || self.clients.iter().any(Option::is_some) {
            let count = self
                .kernel
                .wait_timeout(&mut ready, None)
                .map_err(|error| anyhow::anyhow!("the event set: {error}"))?;
            self.wakes += 1;
            for &event in &ready[..count] {
                self.dispatch(event);
            }
            if let Some(id) = self.start.take() {
                self.stream_session(id);
            }
        }
        Ok(())
    }

    /// One ready source outside the stream's own.
    fn dispatch(&mut self, event: Ready) {
        match event.token {
            LISTENER => self.accept(),
            WATCH => self.on_watch(),
            EVENTS | CAPTURE | GPU => {}
            token => self.on_client(token),
        }
    }

    /// The settings folders changed (PARITY C.2): the levels touched are
    /// read again at the running stream's next W1; idle, at the next start.
    fn on_watch(&mut self) {
        let Some(watch) = self.watch.as_mut() else {
            return;
        };
        let touched = match watch.read() {
            Ok(touched) => touched,
            Err(error) => {
                note!("settings: the folder watch failed ({error}); read at each start only");
                self.watch = None;
                return;
            }
        };
        if touched.is_empty() {
            return;
        }
        let reread = self.reload.get_or_insert_with(files::Reread::default);
        for index in touched {
            match self.holds.get(index) {
                Some(files::Holds::Config(Source::Shipped)) => reread.shipped = true,
                Some(files::Holds::Config(_)) => reread.machine = true,
                _ => {}
            }
        }
    }

    fn accept(&mut self) {
        let Some(listener) = &self.listener else {
            return;
        };
        let mut accepted = Vec::new();
        for _ in 0..ACCEPTS_PER_TURN {
            match listener.accept() {
                Ok(Some(connection)) => accepted.push(connection),
                Ok(None) => break,
                Err(error) => {
                    note!("accept failed: {error}");
                    break;
                }
            }
        }
        for connection in accepted {
            self.adopt(connection.connection, connection.peer);
        }
    }

    fn adopt(&mut self, connection: Connection, peer: PeerCredentials) {
        let live = self.clients.iter().flatten();
        let (total, same_uid) = live.fold((0, 0), |(total, same), client| {
            (total + 1, same + usize::from(client.peer.uid == peer.uid))
        });
        if total >= MAX_CLIENTS || same_uid >= MAX_CLIENTS_PER_UID {
            note!(
                "connection from pid {} uid {} refused: too many connections",
                peer.pid,
                peer.uid
            );
            return;
        }
        let index = match self.clients.iter().position(Option::is_none) {
            Some(index) => index,
            None => {
                self.clients.push(None);
                self.clients.len() - 1
            }
        };
        self.generation += 1;
        let token = self.generation << 16 | (FIRST_CLIENT + index as u64);
        if let Err(error) = self.kernel.register(connection.as_fd(), token, read_only()) {
            note!(
                "connection from pid {} uid {} refused: {error}",
                peer.pid,
                peer.uid
            );
            return;
        }
        self.clients[index] = Some(Client::new(connection, peer, token));
    }

    fn client_index(&self, token: u64) -> Option<usize> {
        let index = (token & 0xFFFF).wrapping_sub(FIRST_CLIENT) as usize;
        let current = self.clients.get(index).and_then(Option::as_ref)?;
        (current.token == token).then_some(index)
    }

    fn on_client(&mut self, token: u64) {
        let Some(index) = self.client_index(token) else {
            return;
        };
        if let Err(leave) = self.serve(index) {
            self.remove(index, leave);
        }
    }

    /// Flushes the client's queue, then reads up to [`DATAGRAMS_PER_TURN`].
    fn serve(&mut self, index: usize) -> Result<(), Leave> {
        let Self {
            clients, kernel, ..
        } = self;
        client_in(clients, index)?.flush(&mut KernelWatch(kernel))?;
        for _ in 0..DATAGRAMS_PER_TURN {
            match client_in(&mut self.clients, index)?.connection.recv() {
                Ok(envelope) => self.handle(index, envelope)?,
                Err(RecvError::WouldBlock) => return Ok(()),
                Err(RecvError::Closed) => return Err(Leave::Gone),
                Err(RecvError::Malformed(error)) => return Err(Leave::Malformed(error)),
                Err(RecvError::Io(error)) => return Err(Leave::Io(error.to_string())),
            }
        }
        Ok(())
    }

    fn handle(&mut self, index: usize, envelope: Envelope) -> Result<(), Leave> {
        let id = envelope.id();
        let kind = envelope.message().kind();
        let client = client_in(&mut self.clients, index)?;
        match check(client.phase, client.grant, kind) {
            Verdict::Proceed => {}
            Verdict::Ignore => return Ok(()),
            Verdict::Refuse(reason) => return self.reply(index, id, Message::Refused(reason)),
            Verdict::Disconnect => return Err(Leave::Protocol(kind)),
        }
        let answer = match envelope.into_message() {
            Message::Hello(hello) => return self.hello(index, id, hello),
            Message::ReleaseBuffer(slot) => {
                if let Some(ring) = self
                    .stream
                    .as_mut()
                    .filter(|stream| stream.owner == index)
                    .and_then(|stream| stream.ring.as_mut())
                {
                    ring.release(slot);
                }
                return Ok(());
            }
            Message::ListCameras => {
                let version = client.version;
                self.discover();
                let cameras = self
                    .served
                    .iter()
                    .map(|served| served.info.for_version(version))
                    .collect();
                CameraList::new(cameras)
                    .map(Message::Cameras)
                    .map_err(|error| refuse(RefuseReason::Internal, error))
            }
            Message::GetStatus => Ok(Message::Status(self.status(index))),
            Message::OpenStream(open) => self.open(index, &open),
            Message::SetOptions(set) => self.set_options(index, &set),
            Message::AddBuffers(add) => match self.own_stream(index) {
                Ok(stream) if stream.streaming => {
                    Err(refuse(RefuseReason::State, "the stream is started"))
                }
                Ok(stream) => OutputRing::load(add, &stream.layout, stream.memory, stream.slots)
                    .map(|ring| {
                        stream.ring = Some(ring);
                        Message::Ack
                    }),
                Err(refusal) => Err(refusal),
            },
            Message::Start => match self.own_stream(index) {
                Ok(stream) if stream.streaming => Ok(Message::Ack),
                Ok(stream) if stream.ring.is_none() => {
                    Err(refuse(RefuseReason::State, "no buffers"))
                }
                // Started at the end of this loop turn; Ack or Refused then.
                Ok(_) => {
                    self.start = Some(id);
                    return Ok(());
                }
                Err(refusal) => Err(refusal),
            },
            Message::Stop => match self.own_stream(index).map(|stream| stream.streaming) {
                Ok(true) => {
                    self.end = Some(End::Stop { id });
                    return Ok(());
                }
                Ok(false) => {
                    // Stopped before a deferred start ran: no start.
                    if let Some(start) = self.start.take() {
                        self.reply(index, start, Message::Refused(RefuseReason::State))?;
                    }
                    Ok(Message::Ack)
                }
                Err(refusal) => Err(refusal),
            },
            Message::Close => match self.own_stream(index) {
                Ok(stream) if stream.streaming => {
                    self.end = Some(End::Close { id });
                    return Ok(());
                }
                Ok(_) => {
                    self.start = None;
                    self.drop_stream("closed by the relay");
                    Ok(Message::Ack)
                }
                Err(refusal) => Err(refusal),
            },
            other => return Err(Leave::Protocol(other.kind())),
        };
        let answered = self.answer(index, id, kind, answer);
        // What this request changed in the camera served (a read of the
        // graph at ListCameras or OpenStream) is told after its reply.
        self.announce();
        answered
    }

    /// Replies `answer` to request `id` of kind `kind`: on success the
    /// client's phase moves on first.
    fn answer(
        &mut self,
        index: usize,
        id: RequestId,
        kind: MessageKind,
        answer: Result<Message, Refusal>,
    ) -> Result<(), Leave> {
        match answer {
            Ok(message) => {
                let client = client_in(&mut self.clients, index)?;
                client.phase = client.phase.after(kind);
                self.reply(index, id, message)
            }
            Err(refusal) => {
                let who = client_in(&mut self.clients, index)?.describe();
                note!(
                    "{who}: {kind:?} refused ({:?}): {}",
                    refusal.reason,
                    refusal.why
                );
                self.reply(index, id, Message::Refused(refusal.reason))
            }
        }
    }

    fn reply(&mut self, index: usize, id: RequestId, message: Message) -> Result<(), Leave> {
        let envelope = Envelope::new(id, message).map_err(|error| Leave::Io(error.to_string()))?;
        let Self {
            clients, kernel, ..
        } = self;
        client_in(clients, index)?.send(&mut KernelWatch(kernel), envelope)
    }

    fn hello(&mut self, index: usize, id: RequestId, hello: Hello) -> Result<(), Leave> {
        let Some(version) = negotiate_minor(VERSION, hello.version) else {
            self.reply(index, id, Message::Refused(RefuseReason::Version))?;
            return Err(Leave::Refused(RefuseReason::Version));
        };
        let peer = client_in(&mut self.clients, index)?.peer;
        let granted = match grant(hello.role, peer.uid, self.seat_owner) {
            Ok(granted) => granted,
            Err(reason) => {
                self.reply(index, id, Message::Refused(reason))?;
                return Err(Leave::Refused(reason));
            }
        };
        let relay_running = self
            .clients
            .iter()
            .flatten()
            .any(|client| client.grant == Some(Grant::Relay) && client.peer.uid == peer.uid);
        if granted == Grant::Relay && relay_running {
            return self.reply(index, id, Message::Refused(RefuseReason::Busy));
        }
        let client = client_in(&mut self.clients, index)?;
        client.grant = Some(granted);
        client.phase = Phase::Ready;
        client.version = version;
        note!(
            "{} \"{}\" welcomed, protocol {}.{}",
            client.describe(),
            hello.name.as_str(),
            version.major,
            version.minor
        );
        let welcome = Welcome {
            version,
            features: Features::default(),
        };
        self.reply(index, id, Message::Welcome(welcome))
    }

    fn status(&self, index: usize) -> Status {
        match &self.stream {
            Some(stream) if stream.owner == index => Status {
                stream: if stream.streaming {
                    StreamState::Streaming
                } else {
                    StreamState::Opened
                },
                frames_ready: stream.frames_ready,
                outputs_skipped: stream.outputs_skipped,
            },
            _ => Status {
                stream: StreamState::Idle,
                frames_ready: 0,
                outputs_skipped: 0,
            },
        }
    }

    fn own_stream(&mut self, index: usize) -> Result<&mut OpenedStream, Refusal> {
        match &mut self.stream {
            Some(stream) if stream.owner == index => Ok(stream),
            _ => Err(refuse(RefuseReason::State, "no stream of this relay")),
        }
    }

    /// SetOptions (C.4): the relay's new texts replace the ones its stream
    /// opened with; a running stream reads its settings again at its next
    /// W1 (the folders' levels as last read).
    fn set_options(&mut self, index: usize, set: &SetOptions) -> Result<Message, Refusal> {
        if self.served.as_ref().map(|served| &served.info.id) != Some(&set.camera) {
            return Err(refuse(RefuseReason::UnknownCamera, set.camera.as_str()));
        }
        let stream = self.own_stream(index)?;
        stream.settings = files::from_relay(&set.options);
        self.reload.get_or_insert_with(files::Reread::default);
        Ok(Message::Ack)
    }

    /// OpenStream (specification 2.6): an offered size and format, a rate
    /// up to the camera's (a lower one is served at the camera's rate),
    /// the linear layout the ISP writes; the stream's front is
    /// chosen and logged.
    fn open(&mut self, index: usize, open: &OpenStream) -> Result<Message, Refusal> {
        if self.stream.is_some() {
            return Err(refuse(
                RefuseReason::Busy,
                "the camera streams for another relay",
            ));
        }
        self.discover();
        let served = match &self.served {
            Some(served) if served.info.id == open.camera => served.clone(),
            _ => return Err(refuse(RefuseReason::UnknownCamera, open.camera.as_str())),
        };
        let camera = &served.info;
        let (w, h) = (open.size.width(), open.size.height());
        if !camera.formats.contains(open.format) || !camera.sizes.as_slice().contains(&open.size) {
            return Err(refuse(
                RefuseReason::Unsupported,
                format!("{:?} {w}x{h}", open.format),
            ));
        }
        if open.layout != LayoutKind::Linear {
            return Err(refuse(
                RefuseReason::Unsupported,
                "the ISP writes the linear layout only",
            ));
        }
        let settings = files::from_relay(&open.options);
        let period_ns = frame_period(open.rates, camera.rates)
            .ok_or_else(|| refuse(RefuseReason::Unsupported, "no frame rate in both ranges"))?;
        // A rate below the sensor's (a client's whole-number 28/1 or 30/1,
        // or any slower one) is served at the sensor's rate: the
        // capture runs its fastest frame whatever was asked, and every
        // FrameReady gives that real duration. A rate above it meets no
        // rate of the camera's range and is refused above.
        let camera_period = served.period_ns;
        let (num, den) = served.rate;
        if period_ns.get() < camera_period {
            return Err(refuse(
                RefuseReason::Unsupported,
                format!(
                    "the capture runs at {num}/{den} frames a second ({camera_period} ns), slower than asked ({} ns)",
                    period_ns.get()
                ),
            ));
        }
        let layout = Layout::of_kind(open.format, open.size, open.layout)
            .map_err(|error| refuse(RefuseReason::Unsupported, error.to_string()))?;
        let raw = served.packed;
        // The planner's own shape: the open checks the layout; the stream's
        // start plans its reduction.
        let (isp, _) = IspShape::new(&raw, layout, camera_period, (Reduction::Auto, true))
            .map_err(|why| refuse(RefuseReason::Unsupported, why))?;
        self.streams += 1;
        note!(
            "camera stream {} opened: {:?} {w}x{h}, {} slots, {:?}, period {} ns, {} front{}",
            self.streams,
            open.format,
            open.buffers.get(),
            open.memory,
            camera_period,
            isp.front_name(),
            isp.front_why()
        );
        if period_ns.get() != camera_period {
            let asked = open.rates.max();
            note!(
                "camera stream {}: asked {}/{} frames a second ({} ns), served at the sensor's {num}/{den} ({camera_period} ns)",
                self.streams,
                asked.num(),
                asked.den(),
                period_ns.get()
            );
        }
        let slots = SlotSet::first(open.buffers);
        self.stream = Some(OpenedStream {
            owner: index,
            number: self.streams,
            size: open.size,
            format: open.format,
            memory: open.memory,
            layout,
            slots,
            period_ns: camera_period,
            ring: None,
            streaming: false,
            frames_ready: 0,
            outputs_skipped: 0,
            settings,
        });
        Ok(Message::StreamOpened(StreamOpened { layout, slots }))
    }

    /// The camera the graph holds, read while no stream runs (at the first
    /// ListCameras or OpenStream, and again at each ask while the graph
    /// cannot be read; nothing else reads it): its sensor's name, sizes and
    /// rate. Nothing is served before the first read. A read that
    /// gives no camera serves the phantom OV08X40 when that sensor is in
    /// the measured list and its driver is bound ([`state::keep_phantom`]),
    /// and nothing otherwise ([`Self::keep_or_drop`]). One journal line says
    /// what came of it, and the `served` file says it too. Telling the
    /// clients is [`Self::announce`], after the reply in progress.
    fn discover(&mut self) {
        if self.discovered || self.stream.is_some() {
            return;
        }
        match self.survey() {
            Ok(served) => {
                note!(
                    "camera {}: {}x{} {}, {}/{} frames a second",
                    served.info.id.as_str(),
                    served.full.0,
                    served.full.1,
                    served.format_words(false),
                    served.rate.0,
                    served.rate.1
                );
                self.served = Some(served);
                self.reason = Reason::Ok;
                self.discovered = true;
                // A camera read again: what was known of the last is not.
                self.known = state::Known::default();
            }
            Err(unserved) => self.keep_or_drop(unserved),
        }
        self.publish_state();
    }

    /// A read that gave no camera. The phantom OV08X40 is served only if
    /// its driver is bound and the sensor is measured: a graph read that
    /// holds the OV08X40 proves the driver, a graph read that does not
    /// holds no phantom, and a graph that was not read leaves the driver to
    /// `/sys` (no tree given: not bound). The measured list is read only
    /// when the driver is bound. A camera already read is never here: it
    /// ends the reading.
    fn keep_or_drop(&mut self, unserved: Unserved) {
        let (why, bound) = match unserved {
            Unserved::Read { why, ov08x40 } => (why, ov08x40),
            Unserved::Unread(why) => {
                let bound = self
                    .options
                    .sys_root
                    .as_deref()
                    .is_some_and(|root| state::driver_bound(root, served::CAMERA_ID));
                (why, bound)
            }
        };
        let measured = if bound {
            self.options.data.measured()
        } else {
            Vec::new()
        };
        let phantom = if state::keep_phantom(&measured, bound) {
            Served::ov08x40()
                .map_err(|error| note!("the phantom camera: {error}"))
                .ok()
        } else {
            None
        };
        self.reason = why.reason;
        match phantom {
            Some(phantom) => {
                note!(
                    "the camera graph: {}; serving {} without a read: it is measured and its driver is bound",
                    why.text,
                    phantom.info.id.as_str()
                );
                self.served = Some(phantom);
            }
            None => {
                note!("the camera graph: {}; no camera listed", why.text);
                self.served = None;
            }
        }
    }

    /// Makes the `served` file say what is served and why; a text it
    /// already says is not written again.
    fn publish_state(&mut self) {
        let colour = self.served.as_ref().map(|served| {
            state::colour_of(
                self.options.data.dir.as_deref(),
                &self.options.config_dir,
                served.info.id.as_str(),
            )
        });
        let defaults = self.served.as_ref().map_or(Defaults::Common, |served| {
            state::defaults_of(self.options.data.dir.as_deref(), served.info.id.as_str())
        });
        let now = state::state_of(
            self.served.as_ref(),
            self.reason,
            colour,
            defaults,
            self.known,
            std::process::id(),
        );
        self.state.keep(&now);
    }

    /// Tells every client that may list (ListCameras is permitted to its
    /// grant), the one that asked included, what changed in the camera
    /// served since the clients were last told: CameraChanged, once per
    /// change, each client's own protocol version applied. Nothing is said
    /// at birth. A client the send fails for leaves by its own index; the
    /// others still hear.
    fn announce(&mut self) {
        let now = self.served.as_ref().map(|served| served.info.clone());
        if now == self.announced {
            return;
        }
        let events = state::changes(self.announced.as_ref(), now.as_ref());
        self.announced = now;
        for event in &events {
            note!(
                "the camera served changed ({:?}, {}): the clients that list are told",
                event.change,
                event.camera.id.as_str()
            );
            let mut gone = Vec::new();
            for index in 0..self.clients.len() {
                let Some(client) = self.clients.get(index).and_then(Option::as_ref) else {
                    continue;
                };
                if !client
                    .grant
                    .is_some_and(|grant| grant.permits(MessageKind::ListCameras))
                {
                    continue;
                }
                let message = Message::CameraChanged(CameraChanged {
                    change: event.change,
                    camera: event.camera.for_version(client.version),
                });
                if let Err(leave) = self.reply(index, None, message) {
                    gone.push((index, leave));
                }
            }
            for (index, leave) in gone {
                self.remove(index, leave);
            }
        }
    }

    /// The camera of the sensor a start would take.
    fn survey(&mut self) -> Result<Served, Unserved> {
        let unread = |text: String| Unserved::Unread(Why::new(Reason::Unread, text));
        let (media, info) = self.kernel.find_media().map_err(unread)?;
        let catalog = self.options.data.catalog().map_err(unread)?;
        let platform = self.kernel.platform(&catalog, &info).map_err(unread)?;
        let mut topology = Topology::default();
        let mut trace = Trace::new();
        let surveyed = graph::survey(
            &mut self.kernel,
            &media,
            (&catalog, &platform),
            &mut topology,
            &mut trace,
        );
        drop(media);
        // Read: the topology came back with its entities, so whether
        // today's OV08X40 is in it is known.
        let read = |why: Why| {
            if topology.entities.is_empty() {
                return Unserved::Unread(why);
            }
            let ov08x40 = topology.entities.iter().any(|e| {
                e.function == graph::FUNCTION_CAM_SENSOR
                    && e.name.split_whitespace().next() == Some(served::CAMERA_ID)
            });
            Unserved::Read { why, ov08x40 }
        };
        // The refusal is typed here, before it becomes a sentence.
        let path = surveyed.map_err(|error| read(Why::from(&error)))?;
        for line in &path.notes {
            note!("{line}");
        }
        if let Some(probed) = &path.probed {
            self.keep_probed(probed);
        }
        let catalog = graph::with_probed(&catalog, &path);
        // A sensor the stack has no description, mode or serving for is a
        // part it does not know.
        let unknown = |text: String| read(Why::new(Reason::UnknownPart, text));
        let sensor = path
            .description(&catalog)
            .ok_or_else(|| unknown(format!("no description of {}", path.sensor_file)))?;
        let full = path
            .full_mode(&catalog)
            .ok_or_else(|| unknown(format!("no mode of {}", path.sensor_file)))?;
        Served::of(sensor, full).map_err(unknown)
    }

    /// A sensor described from its driver (its assumptions are in the
    /// path's note): its description in `<state>/probed/<sensor>.yaml`, what
    /// the tool's `sensor-file` starts a tester's file from.
    fn keep_probed(&self, probed: &Probed) {
        let name = probed.description.name().as_str();
        let Some(state) = &self.options.state_dir else {
            return;
        };
        let dir = state.join("probed");
        let file = dir.join(format!("{name}.yaml"));
        let written = std::fs::create_dir_all(&dir)
            .and_then(|()| std::fs::write(&file, probed.text.as_bytes()));
        match written {
            Ok(()) => note!(
                "{name}: its driver's description kept in {}",
                file.display()
            ),
            Err(error) => note!("{name}: {}: {error}", file.display()),
        }
    }

    fn drop_stream(&mut self, why: &str) {
        if let Some(stream) = self.stream.take() {
            note!(
                "camera stream {} closed ({why}): {} frames ready, {} outputs skipped",
                stream.number,
                stream.frames_ready,
                stream.outputs_skipped
            );
        }
    }

    fn remove(&mut self, index: usize, leave: Leave) {
        let Some(client) = self.clients.get_mut(index).and_then(Option::take) else {
            return;
        };
        let _ = self
            .kernel
            .deregister(client.connection.as_fd(), client.token);
        note!("{} left: {leave}", client.describe());
        let owned = self.stream.as_ref().is_some_and(|s| s.owner == index);
        if owned {
            if self.stream.as_ref().is_some_and(|s| s.streaming) {
                self.end = Some(End::Gone);
            } else {
                self.start = None;
                self.drop_stream("relay gone");
            }
        }
    }

    /// The relay's socket while its stream runs: errors and hang-ups only
    /// (`quiet`), read at W1; or readable again.
    fn quiet_owner(&mut self, owner: usize, quiet: bool) {
        let Self {
            clients, kernel, ..
        } = self;
        let Some(client) = clients.get_mut(owner).and_then(Option::as_mut) else {
            return;
        };
        client.reading = !quiet;
        let interest = Interest {
            read: !quiet,
            write: client.queued(),
            ..Interest::default()
        };
        if let Err(error) = kernel.register(client.connection.as_fd(), client.token, interest) {
            note!("{}: watching its socket: {error}", client.describe());
        }
    }

    /// One stream from its first Start to its end.
    fn stream_session(&mut self, start_id: RequestId) {
        let Some(owner) = self.stream.as_ref().map(|s| s.owner) else {
            return;
        };
        self.end = None;
        let started = monotonic_ns();
        let number = self.stream.as_ref().map_or(0, |s| s.number);
        self.description = describe::Description::new(&self.kernel.pipeline_name(), number);
        let mut policy = self.options.lanes;
        let outcome = loop {
            match self.streaming(owner, start_id, policy) {
                Err(refused) if refused.retry_l1 && policy == LanePolicy::Ladder => {
                    note!("capture lane L0a refused ({}); starting on L1", refused.why);
                    self.description.fact(
                        "lanes",
                        format_args!("capture L0a refused: {}", refused.why),
                    );
                    policy = LanePolicy::L1;
                }
                outcome => break outcome,
            }
        };
        // Every GPU and capture resource of the stream is gone here, and the
        // manual gain's bound is no longer known (`clamp` leaves the file).
        self.known.clamp = None;
        self.publish_state();
        let end = match outcome {
            Err(refused) => {
                note!(
                    "camera stream start refused ({:?}): {}",
                    refused.reason,
                    refused.why
                );
                self.description.fact(
                    "stream",
                    format_args!("start refused ({:?}): {}", refused.reason, refused.why),
                );
                self.description.write(self.options.state_dir.as_deref());
                if let Some(stream) = &mut self.stream {
                    stream.streaming = false;
                }
                let answer = Err(refuse(refused.reason, refused.why));
                if let Err(leave) = self.answer(owner, start_id, MessageKind::Start, answer) {
                    self.remove(owner, leave);
                }
                return;
            }
            Ok(end) => end,
        };
        self.quiet_owner(owner, false);
        if let Some(stream) = &mut self.stream {
            stream.streaming = false;
            if let Some(ring) = &mut stream.ring {
                ring.reset();
            }
        }
        note!(
            "camera stream down {} ms after its start: {end:?}",
            (monotonic_ns() - started) / 1_000_000
        );
        self.description.fact(
            "stream",
            format_args!(
                "down {} ms after its start: {end:?}",
                (monotonic_ns() - started) / 1_000_000
            ),
        );
        self.description.write(self.options.state_dir.as_deref());
        let replied = match end {
            End::Stop { id } => self.answer(owner, id, MessageKind::Stop, Ok(Message::Ack)),
            End::Close { id } => {
                self.drop_stream("closed by the relay");
                self.answer(owner, id, MessageKind::Close, Ok(Message::Ack))
            }
            End::Gone => {
                self.drop_stream("relay gone");
                Ok(())
            }
            End::Daemon(reason, why) => {
                note!("camera stream stopped by the daemon ({reason:?}): {why}");
                self.drop_stream("stopped by the daemon");
                if let Ok(client) = client_in(&mut self.clients, owner) {
                    client.phase = Phase::Ready;
                }
                self.reply(owner, None, Message::StreamStopped(reason))
            }
        };
        if let Err(leave) = replied {
            self.remove(owner, leave);
        }
    }

    /// Starts the stream, runs it until its end, takes it down. `Err`: the
    /// start was refused (everything it did is undone).
    fn streaming(
        &mut self,
        owner: usize,
        start_id: RequestId,
        policy: LanePolicy,
    ) -> Result<End, StartRefused> {
        let internal = |why: String| start_refused(RefuseReason::Internal, why);
        let Some(opened) = self.stream.as_ref() else {
            return Err(internal("no stream".into()));
        };
        let (size, format, layout, period_ns) =
            (opened.size, opened.format, opened.layout, opened.period_ns);

        // The graph lock first: another holder is a busy camera.
        let (media, info) = self.kernel.find_media().map_err(internal)?;
        self.description.fact("media", format_args!("{info:?}"));
        let lock = match self.kernel.lock_graph(&media) {
            Ok(Locked::Taken(lock)) => lock,
            Ok(Locked::Busy) => {
                return Err(start_refused(
                    RefuseReason::Busy,
                    "another process holds the camera graph",
                ))
            }
            Err(error) => return Err(internal(error.to_string())),
        };
        let catalog = self.options.data.catalog().map_err(internal)?;
        let platform = self.kernel.platform(&catalog, &info).map_err(internal)?;
        self.description
            .fact("media", format_args!("platform file {:?}", platform.name()));

        // The Vulkan device, on the Intel GPU only.
        let minor = intel_render_minor().map_err(internal)?;
        let instance = VulkanInstance::new().map_err(|e| internal(e.to_string()))?;
        let device = ComputeDevice::open(&instance, minor).map_err(|e| internal(e.to_string()))?;
        if device.facts().adapter.vendor_id != VENDOR_INTEL {
            return Err(internal(format!(
                "render node {minor:?} is not an Intel GPU"
            )));
        }
        self.description.fact(
            "lanes",
            format_args!(
                "GPU {} on render node {minor:?}",
                device.facts().adapter.name
            ),
        );

        // The capture on the policy's first lane (L0a: the exports imported
        // once; refused, the session starts again on L1).
        let served = self
            .served
            .clone()
            .ok_or_else(|| internal("no camera is served".to_owned()))?;
        let full =
            SensorSize::new(served.full.0, served.full.1).map_err(|e| internal(e.to_string()))?;
        // Above 1080p, the queue of frames waiting for the GPU takes more.
        let buffers = frame::capture_buffers(platform.raw_buffers(), (size.width(), size.height()));
        let lane = match policy {
            LanePolicy::Ladder => CaptureLane::L0a,
            LanePolicy::L1 => CaptureLane::L1,
        };
        let mut topology = Topology::default();
        let mut trace = Trace::new();
        let mut packed = true;
        let walked = loop {
            let want = Want {
                catalog: &catalog,
                platform: &platform,
                size: full,
                packed,
            };
            match graph::start_locked(&mut self.kernel, &media, want, &mut topology, &mut trace) {
                Ok(walked) => break Ok(walked),
                Err(error) if packed => {
                    note!("packed lines refused ({error}); trying 16-bit containers");
                    self.description.fact(
                        "format",
                        format_args!("{} refused: {error}", served.format_words(true)),
                    );
                    packed = false;
                }
                Err(error) => break Err(error),
            }
        };
        let (path, graph) = walked.map_err(|e| internal(format!("the graph: {e}")))?;
        // The probed description's text is kept in the state folder, not
        // in this line.
        let shown = graph::Path {
            probed: None,
            notes: Vec::new(),
            ..path.clone()
        };
        let probed = if path.probed.is_some() {
            "described from its driver"
        } else {
            "its sensor file"
        };
        self.description
            .fact("graph", format_args!("{shown:?} ({probed})"));
        self.description.fact(
            "routing",
            format_args!("CSI2 streams-capable: {}", graph.streams),
        );
        self.description
            .fact("queue", format_args!("{:?}", graph.caps));
        // The mode streamed: the served full mode, or a sensor's own when
        // the graph holds another than the one served.
        let streamed = (graph.format.width, graph.format.height);
        let catalog = graph::with_probed(&catalog, &path);
        let mode = path
            .modes(&catalog)
            .into_iter()
            .find(|m| (m.size().w(), m.size().h()) == streamed)
            .ok_or_else(|| internal("the full mode vanished".into()))?;
        let sensor_file = path
            .description(&catalog)
            .cloned()
            .ok_or_else(|| internal(format!("no sensor file {}", path.sensor_file)))?;
        let format_words = Served {
            code: mode.bus_code(),
            ..served.clone()
        }
        .format_words(packed);
        self.description.fact(
            "format",
            format_args!(
                "asked {format_words} at {}x{}, returned {:?}",
                streamed.0, streamed.1, graph.format
            ),
        );
        // The bench paints by the description the stream runs (a no-op on
        // a real camera and on the OV08X40 fixture).
        self.kernel.stream_as(&sensor_file);
        if let Some(probed) = &path.probed {
            self.sensor_files
                .know_text(sensor_file.name().as_str(), &probed.text);
        }
        // Every level read now: what changed before the start is in it.
        self.reload = None;
        let base = sensor_file;
        let (data, config_dir) = (self.options.data.dir.as_deref(), &self.options.config_dir);
        let user = self.stream.as_ref().map(|s| &s.settings);
        let mut tuning = files::read(
            &mut self.settings,
            (data, config_dir),
            (&base, mode),
            user,
            files::Reread::ALL,
        );
        let module = tuning.calibration.take();
        let layered = self.sensor_files.read(
            data,
            config_dir,
            &base,
            module.as_ref(),
            user.and_then(|user| user.sensor.as_deref()),
        );
        tuning.refused += layered.refused;
        let sensor_file = layered.sensor;
        // The `served` file's `clamp` line: the manual gain asked for is
        // beyond the sensor's bound (the note the settling posed). The
        // `digital` line is set below, once the control was queried.
        self.known.clamp = Some(tuning.effective.gain_beyond_sensor());
        // The structure (the processing, the reduction, the per-sensor
        // levels) picks the GPU work built below, and again live when it
        // changes ([`rebuild`]); the look keys go to each frame's tuning
        // (`CameraLoops::tuning_for`), on either path.
        let structure = rebuild::Structure::of(&tuning.settings, &sensor_file);
        let not_applied =
            files::not_applied_yet(&tuning.settings, sensor_file.quad_field().is_some());
        note!("{}", not_applied);
        let colour = ColourTuning::new(layered.colour, files::matrix_strength(&tuning.effective));
        let in_force = files::InForce {
            effective: tuning.effective.clone(),
            colour: colour.clone(),
            sensor: sensor_file.clone(),
        };
        // The digital gain's range before the warm batch: when the driver
        // has the control, every start writes the wanted code (the driver
        // keeps the one an earlier stream or process wrote).
        let digital = self
            .kernel
            .query_control(&graph.sensor, CID_DIGITAL_GAIN)
            .map_err(|e| e.to_string());
        // The graph survey makes no such query for a described sensor, so
        // `digital` is taken here, from the same answer (no new kernel
        // operation): the control is there or it is not.
        self.known.digital = Some(digital.is_ok());
        self.publish_state();
        // The controls the driver lacks, before the warm batch too: the
        // loops hold them. Judged as the capture judges them
        // ([`DriverLimits::read`]): only a permanent answer means absent;
        // a control that gave a passing error twice is still written, in
        // the file's range, with one journal line. The device gone is the
        // capture's: its own read refuses the start.
        let limits = DriverLimits::read(
            &mut self.kernel,
            &graph.sensor,
            path.sensor.entity,
            &mut Trace::new(),
        );
        let missing = limits.as_ref().map(Missing::of).unwrap_or_default();
        if let Ok(limits) = &limits {
            for (control, errno) in limits.unread.list() {
                note!(
                    "{}: {control} not read (errno {}: {errno}, asked twice): still written, in the sensor file's range",
                    path.sensor.name,
                    errno.raw_os_error()
                );
            }
        }
        let camera_loops = CameraLoops::new(&sensor_file, mode, tuning)
            .map_err(internal)?
            .with_missing(&sensor_file, &path.sensor.name, missing)
            .with_colour(colour)
            .with_digital_control(digital.as_ref().ok());
        let (readout_ns, capture_period) = CameraLoops::capture_timing(mode, mode.line_time().ps());
        let stride = graph.format.bytesperline;
        let sizeimage = graph.format.sizeimage;
        let config = StreamConfig {
            buffers,
            readout_ns,
            period_ns: capture_period,
            events_token: EVENTS,
            capture_token: CAPTURE,
            warm: camera_loops.warm(),
            fallback: false,
        };
        let kind = match lane {
            CaptureLane::L0a => Lane::Export,
            CaptureLane::L1 => Lane::Map,
        };
        // Everything but STREAMON: the GPU work below is built and run once
        // before the sensor streams, so no frame waits for it.
        let mut capture =
            match Stream::prepare_with(&mut self.kernel, graph, &path, config, kind, trace) {
                Ok(capture) => capture,
                Err(error) => {
                    return Err(StartRefused {
                        reason: RefuseReason::Internal,
                        why: format!("the capture start on {}: {error}", lane.name()),
                        retry_l1: lane == CaptureLane::L0a,
                    })
                }
            };
        // A refusal from here on closes the capture first.
        macro_rules! or_close {
            ($result:expr) => {
                match $result {
                    Ok(value) => value,
                    Err(why) => {
                        close_capture(&mut self.kernel, capture);
                        return Err(internal(why));
                    }
                }
            };
        }
        let packing = served::packing_of(mode.bus_code(), packed);
        let raw = match stream_layout(&base, mode, packing, stride) {
            Ok(raw) if raw.frame_bytes() <= u64::from(sizeimage) => raw,
            Ok(raw) => {
                close_capture(&mut self.kernel, capture);
                return Err(internal(format!(
                    "the capture image is {sizeimage} bytes, the ISP reads {}",
                    raw.frame_bytes()
                )));
            }
            Err(error) => {
                close_capture(&mut self.kernel, capture);
                return Err(internal(error));
            }
        };
        let mut camera_loops = camera_loops;
        self.description.fact(
            "queue",
            format_args!(
                "{} buffers, REQBUFS capabilities {:#x}, capture lane {}",
                buffers,
                capture.buffer_caps(),
                lane.name()
            ),
        );
        self.description.fact(
            "events",
            format_args!("frame_sync from {:?}", capture.sync_source()),
        );
        self.description.fact(
            "driver",
            format_args!("{:?}; digital gain {digital:?}", capture.driver_limits()),
        );
        camera_loops.driver_limits(&sensor_file, capture.driver_limits(), digital);
        // The warm batch may have given up an unread control already.
        note_given_up(&mut capture);
        let capture_imports = match lane {
            CaptureLane::L0a => match import_exports(&device, &capture, buffers) {
                Ok(imports) => imports,
                Err(why) => {
                    close_capture(&mut self.kernel, capture);
                    return Err(StartRefused {
                        reason: RefuseReason::Internal,
                        why: format!("L0a imports: {why}"),
                        retry_l1: true,
                    });
                }
            },
            CaptureLane::L1 => Vec::new(),
        };

        // L1: one staging buffer the GPU imported once.
        let (mut staging_cpu, staging_dev) = match lane {
            CaptureLane::L1 => {
                let (cpu, dev) = or_close!(lanes::staging(raw.frame_bytes()));
                (Some(cpu), Some(dev))
            }
            CaptureLane::L0a => (None, None),
        };
        let staging_import = match &staging_dev {
            Some(dev) => Some(or_close!(device
                .import_host_mapping(dev, ImportMemoryType::Lowest)
                .map_err(|e| format!("L1 staging import: {e}")))),
            None => None,
        };

        // The relay's buffers, imported once.
        let Some(ring) = self.stream.as_ref().and_then(|s| s.ring.as_ref()) else {
            close_capture(&mut self.kernel, capture);
            return Err(internal("no buffers".into()));
        };
        let output_lane = lanes::output_lane(ring);
        self.description.fact(
            "lanes",
            format_args!("capture {}, output {output_lane}", lane.name()),
        );
        let output_mappings = or_close!(lanes::output_mappings(ring));
        let output_imports = or_close!(lanes::import_outputs(&device, ring, &output_mappings));

        // The ISP pass, its outputs the relay's buffers: built from the
        // stream's structure ([`rebuild`]), as a live rebuild builds it.
        let grid =
            or_close!(GainGrid::identity(1, raw.width(), raw.height()).map_err(|e| e.to_string()));
        let defects = Defects::load(
            self.options.state_dir.as_deref(),
            sensor_file.name().as_str(),
            raw.width(),
            raw.height(),
        );
        let map = defects.map().clone();
        let sensor = SensorConfig::default();
        // What the GPU owns before any pass: the level a stream's end
        // comes back to.
        let idle_ledger = device.ledger();
        let builder = rebuild::Builder {
            device: &device,
            raw,
            layout,
            period_ns,
            shipped: base.clone(),
            staging: staging_import.as_ref(),
            grid: &grid,
            bins: HistogramBins::default(),
            host_state: self.options.check_exact,
        };
        // Each frame's noise fit follows its gain; the dynamic defect
        // thresholds stay a stream table at the highest measured gain. The
        // light path when the processing asks for it and serves the
        // stream; else the full pipeline, with one note (never a refusal).
        let planned = or_close!(builder.plan(&structure));
        for line in &planned.notes {
            note!("{line}");
        }
        let built = or_close!(builder.build(&planned, &map));
        let light = built.engine.is_light();
        let engine_name = built.name.clone();
        if light && self.options.check_exact {
            note!("--check-exact: N14 judges the full pipeline only; not run on the light path");
        }
        let shared = Shared {
            grid: &grid,
            capture_imports: &capture_imports,
            output_imports: &output_imports,
            lane,
            check: self.options.check_exact && !light,
            frame_bytes: planned.raw.frame_bytes(),
            output_bytes: planned.shape.tables.output.size(),
        };
        let mut path = FramePath::new(built, shared);
        if let Some(options) = &self.options.save_raw {
            path.save_raw(raw_save::RawSaver::new(options.clone()));
        }
        #[cfg(feature = "fake-camera")]
        if let Some(knob) = self.options.slow_gpu {
            match slow::Delay::new(knob) {
                Ok(delay) => path.slow_gpu(delay),
                Err(error) => {
                    drop(path);
                    close_capture(&mut self.kernel, capture);
                    return Err(internal(error));
                }
            }
            note!(
                "slow-GPU knob (fake pipeline): every GPU pass takes at least {} ms from its submission, the first after STREAMON at least {} ms",
                knob.every_ns / 1_000_000,
                knob.first_ns.unwrap_or(knob.every_ns) / 1_000_000
            );
        }
        let warm_ns = match path.warm_up() {
            Ok(times) => times,
            Err(error) => {
                drop(path);
                close_capture(&mut self.kernel, capture);
                return Err(internal(error));
            }
        };
        let warm_line = format!(
            "GPU warm-up before STREAMON: {} runs, GPU ms {:?}",
            warm_ns.len(),
            warm_ns
                .iter()
                .map(|&ns| (ns / 1e5).round() / 10.0)
                .collect::<Vec<f64>>()
        );
        note!("{warm_line}");
        self.description.fact("lanes", format_args!("{warm_line}"));
        // G5: what the GPU holds from here on, and nothing allocated after
        // the warm-up (every slot has run once).
        let warm_ledger = device.ledger();
        // The GPU allocations beyond the running pass's: a rebuilt pass
        // must leave them as they are.
        let warm_residual = warm_ledger
            .owned_live
            .saturating_sub(path.pass_allocations());
        let ring_bytes = (
            capture_imports
                .iter()
                .chain(staging_import.iter())
                .map(ImportedBuffer::size)
                .sum::<u64>(),
            output_imports.len(),
            output_imports.iter().map(ImportedBuffer::size).sum::<u64>(),
        );
        if let Err(error) = capture.stream_on(&mut self.kernel) {
            drop(path);
            close_capture(&mut self.kernel, capture);
            return Err(StartRefused {
                reason: RefuseReason::Internal,
                why: format!("the capture start on {}: {error}", lane.name()),
                retry_l1: lane == CaptureLane::L0a,
            });
        }
        let pipeline = self.kernel.pipeline_name();
        note!(
            "camera stream started on {pipeline}: {:?} {}x{}, capture {}x{} {} ({} bytes a line), {} capture buffers, lane {}, {}, {}, period {} ns, GPU {}",
            format,
            size.width(),
            size.height(),
            raw.width(),
            raw.height(),
            if raw.packing() == Packing::Csi2Raw10 { "packed" } else { "16-bit" },
            raw.stride(),
            buffers,
            lane.name(),
            output_lane,
            engine_name,
            capture_period,
            device.facts().adapter.name
        );

        // Ack, then the relay's socket is read at W1 only.
        if let Some(stream) = &mut self.stream {
            stream.streaming = true;
        }
        if let Err(leave) = self.answer(owner, start_id, MessageKind::Start, Ok(Message::Ack)) {
            self.remove(owner, leave);
        }
        self.quiet_owner(owner, true);

        let mut counters = Counters::default();
        let mut window = Window::new(self.options.measure_cpu);
        let target_share = camera_loops.target_share();
        let proof = self
            .kernel
            .sim_calls()
            .map(|_| Proof::new(&sensor_file, self.kernel.step_frames(), target_share));
        let mut live = Live {
            loops: camera_loops,
            defects,
            proof,
            truths: [None; TRUTHS],
            next_truth: 0,
            number: self.stream.as_ref().map_or(0, |stream| stream.number),
            base,
            mode: mode.clone(),
            in_force,
            not_applied,
            switches: rebuild::Switches::default(),
        };
        // The pipelines of a live rebuild compile on a thread of this
        // scope; one still compiling at the end is waited for (it borrows
        // the device).
        let end = std::thread::scope(|scope| {
            let mut preparing = None;
            let end = self.frames(
                owner,
                &mut capture,
                (&mut path, &builder),
                staging_cpu.as_mut(),
                capture_period,
                &mut counters,
                &mut window,
                &mut live,
                (scope, &mut preparing),
            );
            if let Some(preparing) = preparing {
                let _ = preparing.finish();
            }
            end
        });

        let starts = capture.starts();
        self.description.fact(
            "events",
            format_args!(
                "{} starts of frame seen, {} events lost, period {} ns",
                starts.seen(),
                starts.lost(),
                starts.period_ns()
            ),
        );
        self.description
            .fact("stamps", format_args!("{:?}", capture.stamps()));
        self.description
            .fact("queue", format_args!("{:?}", capture.counters()));

        // Down, in the same wake: STREAMOFF, the GPU work finished, the
        // imports dropped, REQBUFS(0), the device destroyed, the lock.
        let mut out = Outcomes::new();
        capture.stop(&mut self.kernel, &mut out);
        let snapshot = path.finish(&mut self.kernel, &mut capture);
        let raw_frames = path.take_raw_save();
        let noise_follow = path.noise_follow();
        let quad_line = path.quad_line();
        let owned = path.owned_bytes();
        let light = path.is_light();
        // The builder's borrows end here: the judge below reads its bins.
        let bins = builder.bins;
        let end_residual = device
            .ledger()
            .owned_live
            .saturating_sub(path.pass_allocations());
        drop(path);
        drop(staging_import);
        drop(output_imports);
        drop(capture_imports);
        drop(output_mappings);
        let ledger = device.ledger();
        let idle_again = ledger.owned_live == idle_ledger.owned_live;
        close_capture(&mut self.kernel, capture);
        drop(device);
        drop(instance);
        drop(lock);
        drop(media);
        let pipeline_line = format!("{pipeline} {}x{} {:?}", size.width(), size.height(), format);
        self.description
            .fact("lanes", format_args!("GPU ledger {ledger:?}"));
        self.description.fact(
            "frames",
            format_args!(
                "{} published, {} outputs skipped",
                counters.published,
                counters.skipped()
            ),
        );
        self.description
            .fact("controls", format_args!("{:?}", live.loops.counters()));
        stats::report(&pipeline_line, &counters, &window, &ledger, lane);
        // G5's allocations are the steady ones: a live rebuild's are its
        // own, on the rebuilds' line.
        note!(
            "{}",
            g5_line(
                &pipeline_line,
                (size.width(), size.height()),
                if light { "light path" } else { "full pipeline" },
                owned,
                ring_bytes,
                allocations_since(&ledger, &warm_ledger).saturating_sub(live.switches.allocations)
            )
        );
        let switches = live.switches;
        if switches.rebuilds + switches.failed > 0 {
            let line = switches.line(&pipeline_line, ring_bytes.0, (warm_residual, end_residual));
            note!(
                "{line}; after the stream {}",
                if idle_again {
                    "the GPU owns what it owned before the first pass"
                } else {
                    "the GPU still owns more than before the first pass"
                }
            );
        }
        self.loops_report(&pipeline_line, &live, counters.published);
        note!("{}", noise_follow.line(&pipeline_line));
        if let Some(line) = quad_line {
            self.description.fact("frames", format_args!("{line}"));
        }
        if let Some(stream) = &mut self.stream {
            stream.frames_ready = counters.published;
            stream.outputs_skipped = counters.skipped();
        }
        if let Some(snapshot) = snapshot {
            frame::judge(
                &pipeline_line,
                &snapshot,
                &planned.raw,
                &planned.shape,
                snapshot.grid.as_ref().unwrap_or(&grid),
                &planned.thresholds,
                &bins,
                &map,
                &sensor,
            );
        }
        if let Some(raw_frames) = raw_frames {
            raw_frames.write(&raw);
        }
        Ok(end)
    }

    /// The streaming loop: W1 (a captured frame: the relay read, the GPU
    /// submit), W2 (the GPU done: QBUF, statistics, FrameReady), the
    /// clients, the stall bound. `builder` builds the passes a structure
    /// change asks for while the stream runs ([`rebuild`]), their pipelines
    /// compiled on a thread of `scope` (`preparing`).
    #[allow(clippy::too_many_arguments)]
    fn frames<'s, 'p, 'd: 's>(
        &mut self,
        owner: usize,
        capture: &mut Stream<K>,
        (path, builder): (&mut FramePath<'p, 'd>, &rebuild::Builder<'p, 'd>),
        mut staging: Option<&mut MappedMemfd>,
        period_ns: u64,
        counters: &mut Counters,
        window: &mut Window,
        live: &mut Live,
        (scope, preparing): (&'s Scope<'s, '_>, &mut Option<rebuild::Preparing<'s>>),
    ) -> End {
        let mut ready = [Ready::default(); 16];
        let mut out = Outcomes::new();
        let mut captured = Vec::with_capacity(8);
        let mut last_sof = monotonic_ns();
        let stall_ns = STALL_PERIODS * period_ns;
        loop {
            if let Some(end) = self.end.take() {
                return end;
            }
            let now = monotonic_ns();
            let bound = (last_sof + stall_ns).saturating_sub(now);
            let count = match self.kernel.wait_timeout(&mut ready, Some(bound)) {
                Ok(count) => count,
                Err(error) => return End::Daemon(StopReason::Error, error.to_string()),
            };
            let cpu_mark = window.wake_start();
            self.wakes += 1;
            counters.wakes += 1;
            let stalled = |capture: &Stream<K>| {
                End::Daemon(
                    StopReason::Error,
                    format!(
                        "no frame within {} periods of the last start of frame ({} capture buffers queued)",
                        STALL_PERIODS,
                        capture.queued()
                    ),
                )
            };
            if count == 0 {
                return stalled(capture);
            }
            let mut gpu_done = false;
            captured.clear();
            for &event in &ready[..count] {
                match event.token {
                    EVENTS | CAPTURE => {
                        out.clear();
                        capture.on_ready(&mut self.kernel, event, &mut out);
                        let mut write = None;
                        for outcome in out.iter() {
                            match outcome {
                                Outcome::StartOfFrame { ts, .. } => {
                                    last_sof = monotonic_ns();
                                    let now = self.kernel.now();
                                    write = live.loops.on_start_of_frame(ts, now).or(write);
                                }
                                Outcome::Captured { slot, done } => {
                                    live.note_truth(done.sequence, self.kernel.truth_of(slot));
                                    captured.push((slot, done));
                                }
                                Outcome::BufferError { .. } => counters.buffer_errors += 1,
                                Outcome::Stopped(reason) => {
                                    return End::Daemon(
                                        StopReason::Error,
                                        format!("the capture stopped: {reason:?}"),
                                    )
                                }
                            }
                        }
                        // The window's batch, inline in W1.
                        if let Some(batch) = write {
                            self.write_controls(capture, live, batch, counters);
                        }
                    }
                    GPU => gpu_done = true,
                    other => self.dispatch(Ready {
                        token: other,
                        ..event
                    }),
                }
            }
            // The deadline after every wait, not only after an empty one:
            // a client whose fd stays ready on every wait would otherwise
            // postpone the stall forever. Checked after this wake's events,
            // so a start of frame among them counts.
            if monotonic_ns() >= last_sof + stall_ns {
                return stalled(capture);
            }
            #[cfg(feature = "fake-camera")]
            let gpu_done = gpu_done
                && match path.slow_gate(&mut self.kernel) {
                    Ok(done) => done,
                    Err(why) => return End::Daemon(StopReason::Error, why),
                };
            if gpu_done {
                counters.w2 += 1;
                let published = self
                    .publish(owner, capture, path, counters, window, live)
                    .and_then(|()| {
                        self.submit_waiting(
                            owner,
                            capture,
                            path,
                            staging.as_deref_mut(),
                            counters,
                            window,
                            live,
                        )
                    });
                if let Err(why) = published {
                    return End::Daemon(StopReason::Error, why);
                }
            }
            if !captured.is_empty() {
                counters.w1 += 1;
                // The relay's messages (ReleaseBuffer, Stop) at the start of
                // frame, before the submit.
                counters.calls.recvs += 1;
                if let Err(leave) = self.serve(owner) {
                    self.remove(owner, leave);
                }
                // A settings change since the last W1, before the tuning; a
                // structure change compiles its pass's pipelines off the
                // loop, then the pass is built beside the running one at a
                // W1.
                if let Some(reread) = self.reload.take() {
                    if let Some((structure, what)) = self.reload_settings(reread, live) {
                        let structure = structure.at_floor(path.floor_asked());
                        rebuild_live(path, builder, &structure, &what, live, (scope, preparing));
                    }
                }
                // The detail floor the gain imposes, when it moved since the
                // last W1: for the light path a structure change like a
                // change of `detail`.
                rebuild::follow_gain(path, builder, live, (scope, preparing));
                build_prepared(path, builder, live, (scope, preparing));
                for &(slot, done) in &captured {
                    counters.captured += 1;
                    window.captured(&self.kernel, counters);
                    let Some(stream) = self.stream.as_mut() else {
                        continue;
                    };
                    let Some(ring) = stream.ring.as_mut() else {
                        continue;
                    };
                    path.tune(live.loops.tuning_for(done.sequence));
                    let submitted = path.submit(
                        &mut self.kernel,
                        capture,
                        ring,
                        slot,
                        done,
                        staging.as_deref_mut(),
                        counters,
                    );
                    match submitted {
                        Ok(Submitted::Waiting | Submitted::Skipped | Submitted::Held) => {}
                        // No sync_file: completed in place.
                        Ok(Submitted::CompleteNow) => {
                            if let Err(why) =
                                self.publish(owner, capture, path, counters, window, live)
                            {
                                return End::Daemon(StopReason::Error, why);
                            }
                        }
                        Err(why) => return End::Daemon(StopReason::Error, why),
                    }
                }
            }
            window.wake_end(cpu_mark);
        }
    }

    /// Reads the settings again while the stream runs (PARITY C.2, C.3):
    /// the `config.toml` levels of `reread`, the relay's texts, the
    /// presets, the sensor files and the calibration. What differs from
    /// what the stream has is applied by class: the per-frame and table
    /// keys and the colour staged in the loops for the next frame; a
    /// change of the rebuild class returns the new structure and what
    /// changed, for a live rebuild ([`rebuild_live`]). Nothing differs:
    /// nothing is applied.
    fn reload_settings(
        &mut self,
        reread: files::Reread,
        live: &mut Live,
    ) -> Option<(rebuild::Structure, Vec<&'static str>)> {
        let (data, config_dir) = (self.options.data.dir.as_deref(), &self.options.config_dir);
        let user = self.stream.as_ref().map(|s| &s.settings);
        let mut tuning = files::read(
            &mut self.settings,
            (data, config_dir),
            (&live.base, &live.mode),
            user,
            reread,
        );
        let module = tuning.calibration.take();
        let layered = self.sensor_files.read(
            data,
            config_dir,
            &live.base,
            module.as_ref(),
            user.and_then(|user| user.sensor.as_deref()),
        );
        // The `clamp` line follows the settings read again.
        let clamp = tuning.effective.gain_beyond_sensor();
        if self.known.clamp != Some(clamp) {
            self.known.clamp = Some(clamp);
            self.publish_state();
        }
        let next = files::InForce {
            colour: ColourTuning::new(layered.colour, files::matrix_strength(&tuning.effective)),
            effective: tuning.effective,
            sensor: layered.sensor,
        };
        let changes = live.in_force.changes(&next);
        let structure = (!changes.rebuild.is_empty())
            .then(|| rebuild::Structure::of(&next.effective.settings, &next.sensor));
        let not_applied =
            files::not_applied_yet(&next.effective.settings, next.sensor.quad_field().is_some());
        live.in_force = next;
        let number = live.number;
        if changes.is_empty() {
            note!("camera stream {number}: settings read again, nothing changed");
            return None;
        }
        // What the new settings read without applying changed: say it
        // again, once, never when the line is the one already said.
        if not_applied != live.not_applied {
            note!("camera stream {number}: {not_applied}");
            live.not_applied = not_applied;
        }
        let what: Vec<&str> = [
            changes
                .settings
                .is_some()
                .then_some("the per-frame and look keys"),
            changes
                .colour
                .is_some()
                .then_some("the colour data and matrix"),
        ]
        .into_iter()
        .flatten()
        .collect();
        let at = live.loops.last_sequence();
        if live.loops.stage(changes.settings, changes.colour) {
            let at = at.map_or_else(|| "the stream's start".into(), |at| format!("frame {at}"));
            note!(
                "camera stream {number}: settings reloaded at {at}: {}",
                what.join(" and ")
            );
        }
        structure.map(|structure| (structure, changes.rebuild))
    }

    /// W2, after the FrameReady: a frame that waited for the GPU goes to it
    /// (the oldest, or the newest once the GPU fell behind by more than the
    /// queue holds; with no sync_file it completes in place, and the next
    /// one goes).
    #[allow(clippy::too_many_arguments)]
    fn submit_waiting(
        &mut self,
        owner: usize,
        capture: &mut Stream<K>,
        path: &mut FramePath<'_, '_>,
        mut staging: Option<&mut MappedMemfd>,
        counters: &mut Counters,
        window: &mut Window,
        live: &mut Live,
    ) -> Result<(), String> {
        // The slots the relay released since the last W1. Its socket is
        // read at W1 only otherwise, and a GPU catching up runs W2 after
        // W2: at 3852x2176 frames went with no free slot while the slot
        // they needed sat unread on the socket.
        if path.next_waiting().is_some() {
            counters.calls.recvs += 1;
            if let Err(leave) = self.serve(owner) {
                self.remove(owner, leave);
            }
        }
        loop {
            if let Some(sequence) = path.next_waiting() {
                path.tune(live.loops.tuning_for(sequence));
            }
            let Some(stream) = self.stream.as_mut() else {
                return Ok(());
            };
            let Some(ring) = stream.ring.as_mut() else {
                return Ok(());
            };
            let submitted = path.submit_waiting(
                &mut self.kernel,
                capture,
                ring,
                staging.as_deref_mut(),
                counters,
            )?;
            match submitted {
                Some(Submitted::CompleteNow) => {
                    self.publish(owner, capture, path, counters, window, live)?
                }
                _ => return Ok(()),
            }
        }
    }

    /// W2: the frame in flight completes; the loops and the defect map
    /// take its statistics; its FrameReady goes to the relay; then the
    /// control batch the loops asked for is written, its window's deadline
    /// judged at that time (past it, the batch waits for the next SOF).
    fn publish(
        &mut self,
        owner: usize,
        capture: &mut Stream<K>,
        path: &mut FramePath<'_, '_>,
        counters: &mut Counters,
        window: &mut Window,
        live: &mut Live,
    ) -> Result<(), String> {
        let Some(stream) = self.stream.as_mut() else {
            return Ok(());
        };
        let Some(ring) = stream.ring.as_mut() else {
            return Ok(());
        };
        let Some(mut frame) =
            path.complete(&mut self.kernel, capture, ring, counters, stream.period_ns)?
        else {
            return Ok(());
        };
        // The frames dropped before this one land first, without statistics.
        while let Some(ts) = path.dropped_before(frame.timestamp_ns) {
            live.loops.land_dropped(Timestamp::from_ns(ts));
        }
        let landed = live.loops.on_frame(
            Timestamp::from_ns(frame.timestamp_ns),
            frame.sequence,
            frame.digital,
            path.stats(),
            frame.stats_on,
        );
        // The clock measured a line time: the running capture follows, no
        // restart.
        if let Some((readout_ns, period_ns)) = live.loops.take_line_timing() {
            capture.set_timing(readout_ns, period_ns);
        }
        frame.ready.exposure_ns = landed.exposure_ns;
        frame.ready.gain_milli = landed.gain_milli;
        path.landed(&frame, landed.exposure_ns, landed.gain_milli.get());
        let truth = live.truth(frame.sequence);
        if let (Some(proof), Some(view), Some(truth)) = (live.proof.as_mut(), landed.view, truth) {
            let light = self.kernel.light_at(truth.0).unwrap_or(1.0);
            let stats = live.loops.stats().filter(|_| frame.stats_on);
            let tone = (f64::from(frame.digital), frame.lift);
            proof.record(truth, light, tone, &view, stats);
        }
        // A promotion marks the map dirty; its GPU write comes last, after
        // the FrameReady and the control write, and an early
        // return below leaves it dirty for the next publish().
        live.defects.learn(frame.frame_index, path.defects());
        // The frame boundary: the old pass's last frame completed and its
        // statistics are read; a pass built live takes over here.
        path.swap_pending();
        let Some(stream) = self.stream.as_mut() else {
            return Ok(());
        };
        let Some(ring) = stream.ring.as_mut() else {
            return Ok(());
        };
        let Some(client) = self.clients.get(owner).and_then(Option::as_ref) else {
            ring.untake(frame.ring_index);
            return Ok(());
        };
        counters.calls.sends += 1;
        let sent = Envelope::event(Message::FrameReady(frame.ready))
            .map_err(|error| SendError::Io(std::io::Error::other(error.to_string())))
            .and_then(|envelope| client.connection.send(&envelope));
        match sent {
            Ok(()) => {
                counters.published += 1;
                stream.frames_ready = counters.published;
                path.published();
                window.published(&self.kernel, counters);
            }
            Err(SendError::WouldBlock) => {
                ring.untake(frame.ring_index);
                counters.skipped_socket_full += 1;
                path.skipped();
            }
            Err(error) => {
                let leave: Leave = error.into();
                self.remove(owner, leave);
            }
        }
        if let Some(stream) = self.stream.as_mut() {
            stream.outputs_skipped = counters.skipped();
        }
        // The time of the write, not of the statistics: the FrameReady, the
        // proof and the defect map took some since.
        let now = self.kernel.now();
        if let Some(batch) = live.loops.request_ready(now) {
            self.write_controls(capture, live, batch, counters);
        }
        // No frame is on the GPU here (complete() took it, nothing was
        // submitted since), as write_defect_map needs; the next frame
        // reads the map from its submit on.
        if let Some(map) = live.defects.take_dirty() {
            path.write_defect_map(map)?;
            live.defects.wrote_after_controls();
        }
        Ok(())
    }

    /// One control call inline (S_EXT_CTRLS), then the one the scheduler
    /// gives right after it, if any (two calls at most per wake).
    fn write_controls(
        &mut self,
        capture: &mut Stream<K>,
        live: &mut Live,
        batch: ControlBatch,
        counters: &mut Counters,
    ) {
        let mut next = Some(batch);
        for _ in 0..2 {
            let Some(batch) = next.take() else {
                return;
            };
            let start = self.kernel.now();
            let result = capture.set_controls(&mut self.kernel, &batch);
            let end = self.kernel.now();
            counters.calls.set_controls += 1;
            if let Err(error) = &result {
                if live.loops.counters().failed < 4 {
                    note!("control write refused: {error}");
                }
            }
            note_given_up(capture);
            // What the driver wrote before a refusal: the prefix its
            // error_idx gives, unknown when the refusal carries none.
            let refused = result.err().map(|error| {
                error
                    .controls
                    .map_or(Applied::Unknown, |controls| controls.written())
            });
            next = live.loops.call_done(CallSpan { start, end }, refused);
        }
    }

    /// The stream's end: the loops' line, the fake's `LOOK` line, N2 and N3
    /// on the fake's light steps, the defect map's line (N13 on the fake)
    /// and its save when this stream changed it.
    fn loops_report(&self, name: &str, live: &Live, frames: u64) {
        note!("camera loops {name}: {}", live.loops.report());
        if let Some(proof) = &live.proof {
            let look = look::look_of(live.loops.settings());
            eprintln!("{}", proof.look_line(name, &look));
        }
        let steps = self.kernel.step_frames().is_some();
        if let (Some(proof), true) = (&live.proof, steps) {
            eprintln!("{}", proof.n2(name, self.kernel.sim_calls()));
            if let Some(line) = proof.n3(name) {
                eprintln!("{line}");
            }
        }
        let defects = &live.defects;
        let c = defects.counters();
        // Unchanged: the file stays as it is (a refused one is kept).
        let saved = if c.promoted == 0 {
            Ok(None)
        } else {
            defects.save()
        };
        let saved = match saved {
            _ if c.promoted == 0 => "not saved (unchanged in this stream)".to_owned(),
            Ok(Some(path)) => format!(
                "saved to {}: {} pixels, fnv1a64={:016x}",
                path.display(),
                defects.len(),
                defects.checksum()
            ),
            Ok(None) => "not saved (no state directory)".to_owned(),
            Err(why) => format!("not saved ({why})"),
        };
        note!(
            "defect map {name}: {} detections, {} promoted (the last at frame {:?}), {} candidates evicted, {} GPU writes ({} after the frame's FrameReady and control write); {saved}",
            c.detections,
            c.promoted,
            c.last_promotion,
            c.evicted,
            c.writes,
            c.writes_after_controls
        );
        if let Some(hot) = self.kernel.hot_pixels() {
            let bound: u32 = 256 + 32;
            let in_map = hot
                .iter()
                .filter(|&&(x, y)| defects.map().get(x, y))
                .count();
            let late: Vec<(u32, u32, u32)> = hot
                .iter()
                .filter_map(|&(x, y)| defects.promoted_at(x, y).map(|f| (x, y, f)))
                .filter(|&(_, _, f)| f > bound)
                .collect();
            let last = hot
                .iter()
                .filter_map(|&(x, y)| defects.promoted_at(x, y))
                .max();
            let pass = in_map == hot.len() && late.is_empty();
            // A verdict on a still scene long enough to promote them all.
            let verdict = match (pass, steps, frames > u64::from(bound)) {
                (_, true, _) => "PRINT (light steps)",
                (true, false, _) => "PASS",
                (false, false, false) => "PRINT (shorter than the bound)",
                (false, false, true) => "FAIL",
            };
            eprintln!(
                "N13 {verdict} {name} over {frames} frames: {in_map} of {} seeded hot pixels in the map ({} promoted in this stream, the last at frame {last:?}, bound {bound}; late {late:?}); the map holds {} pixels, fnv1a64={:016x}",
                hot.len(),
                hot.iter()
                    .filter(|&&(x, y)| defects.promoted_at(x, y).is_some())
                    .count(),
                defects.len(),
                defects.checksum()
            );
        }
    }
}

/// G5's GPU memory bound (MB, 10⁶ bytes) at the three resource sizes, the
/// tool's (`isp_output::RESOURCE_LIMITS`).
const G5_LIMITS: [((u16, u16), f64); 3] = [
    ((1280, 720), 76.0),
    ((1920, 1080), 91.0),
    ((3852, 2176), 175.0),
];

/// The GPU allocations made after `earlier`: owned buffers and imports.
fn allocations_since(ledger: &LedgerSnapshot, earlier: &LedgerSnapshot) -> u64 {
    ledger.owned_since(earlier).len() as u64
        + ledger.imports_since(earlier, ImportKind::DmaBuf)
        + ledger.imports_since(earlier, ImportKind::HostPointer)
}

/// G5 of one stream, as the tool counts it: the buffers the GPU work
/// created and the input ring it imports (the capture buffers, or the L1
/// staging) under the size's bound, and no allocation after the warm-up.
/// The relay's buffers it writes are the relay's, their number its choice:
/// printed beside, not counted. Judged at the three resource sizes,
/// printed at any other.
fn g5_line(
    name: &str,
    size: (u16, u16),
    path: &str,
    owned: OwnedBytes,
    (input, outputs, output): (u64, usize, u64),
    allocations: u64,
) -> String {
    let mb = |bytes: u64| bytes as f64 / 1e6;
    let total = owned.total() + input;
    let measured = format!(
        "{:.1} MB (pass {:.1} + input {:.1}), {allocations} allocations after the warm-up, \
         the relay's {outputs} buffers {:.1} MB imported (theirs, not counted)",
        mb(total),
        mb(owned.total()),
        mb(input),
        mb(output)
    );
    match G5_LIMITS.iter().find(|(at, _)| *at == size) {
        Some((_, limit)) => format!(
            "G5 {} {name} ({path}): {measured}; ≤ {limit:.0} MB, 0 allocations",
            if mb(total) <= *limit && allocations == 0 {
                "PASS"
            } else {
                "FAIL"
            }
        ),
        None => format!("G5 PRINT {name} ({path}): {measured}"),
    }
}

/// The journal's words for a pass released unused.
const RELEASED: &str = " (the pass built for the last change is released unused)";

/// A structure change while the stream runs (TREATMENT.md step 12): the
/// pass it asks for is planned at once and its pipelines compiled on a
/// thread of `scope` while the running pass serves frames
/// ([`rebuild::Preparing`]); [`build_prepared`] then builds it beside the
/// running one at a W1, and it takes over at the next frame boundary
/// ([`FramePath::swap_pending`]). A structure the running pass runs
/// already builds nothing (and releases a pass built for an earlier change
/// and not running yet); a plan or a build that fails keeps the running
/// pass, with one line. A pass wanted while another's pipelines compile
/// waits for that thread, then compiles its own if they differ; the pass
/// it replaces gets its line then.
fn rebuild_live<'s, 'p, 'd: 's>(
    path: &mut FramePath<'p, 'd>,
    builder: &rebuild::Builder<'p, 'd>,
    structure: &rebuild::Structure,
    what: &[&str],
    live: &mut Live,
    (scope, preparing): (&'s Scope<'s, '_>, &mut Option<rebuild::Preparing<'s>>),
) {
    let number = live.number;
    let what = what.join(", ");
    let planned = match builder.plan(structure) {
        Ok(planned) => planned,
        Err(why) => {
            note!(
                "camera stream {number}: {what} changed; no new pass ({why}): the running pass \
                 stays"
            );
            return;
        }
    };
    if path.pending_runs() == Some(&planned.runs) {
        note!(
            "camera stream {number}: {what} changed; the pass built for it waits for the next \
             frame boundary"
        );
        return;
    }
    // The pass built for an earlier change and not running yet: released
    // before the new one is built. One wanted and not built yet: replaced.
    let released = path.cancel_pending();
    if let Some(earlier) = preparing.as_mut().and_then(|p| p.wanted.take()) {
        note!(
            "camera stream {number}: {} changed; its pass is not built: a later change replaced \
             it",
            earlier.what
        );
    }
    if planned.runs == *path.runs() {
        // The plan's notes past its processing line: a reduction or a
        // sensor level that falls back, say.
        let notes: String = planned
            .notes
            .iter()
            .skip(1)
            .map(|n| format!("; {n}"))
            .collect();
        let released = if released { RELEASED } else { "" };
        note!(
            "camera stream {number}: {what} changed; the running pass runs it already\
             {released}{notes}"
        );
        return;
    }
    let wanted = rebuild::Wanted {
        planned,
        what,
        released,
    };
    match preparing {
        // The thread compiles on; this pass is built (or its own
        // pipelines compiled) once it is done.
        Some(running) => running.wanted = Some(wanted),
        None => prepare_or_build(path, builder, live, (scope, preparing), wanted),
    }
}

/// Compiles the pipelines of `wanted`'s pass on a thread of `scope`; when
/// the plan names none (an error the build reports), builds it at once.
fn prepare_or_build<'s, 'p, 'd: 's>(
    path: &mut FramePath<'p, 'd>,
    builder: &rebuild::Builder<'p, 'd>,
    live: &mut Live,
    (scope, preparing): (&'s Scope<'s, '_>, &mut Option<rebuild::Preparing<'s>>),
    wanted: rebuild::Wanted,
) {
    match builder.pipelines(&wanted.planned, live.defects.map()) {
        Ok(pipelines) => {
            *preparing = Some(rebuild::Preparing::start(
                scope,
                builder.device,
                pipelines,
                wanted,
            ));
        }
        Err(why) => build_live(path, builder, live, wanted, Err(why)),
    }
}

/// At a W1: the pipelines compiled off the loop are done, so the pass
/// wanted is built beside the running one ([`build_live`]), or, when the
/// last change asks for another pass, that pass's pipelines are compiled
/// next. A thread still running, or nothing wanted: nothing.
fn build_prepared<'s, 'p, 'd: 's>(
    path: &mut FramePath<'p, 'd>,
    builder: &rebuild::Builder<'p, 'd>,
    live: &mut Live,
    (scope, preparing): (&'s Scope<'s, '_>, &mut Option<rebuild::Preparing<'s>>),
) {
    let Some(done) = preparing.take_if(|p| p.is_finished()) else {
        return;
    };
    let (runs, wanted, compiled) = done.finish();
    if let Ok(ns) = compiled {
        live.switches
            .prepared(ns, builder.device.pipeline_cache_bytes());
    }
    match wanted {
        None => {}
        Some(wanted) if wanted.planned.runs != runs => {
            prepare_or_build(path, builder, live, (scope, preparing), wanted)
        }
        Some(wanted) => build_live(path, builder, live, wanted, compiled),
    }
}

/// Builds `wanted`'s pass beside the running one on the loop thread (its
/// pipelines compiled off the loop: `compiled`, the time or why not) and
/// stages it for the next frame boundary, with its line.
fn build_live<'p, 'd>(
    path: &mut FramePath<'p, 'd>,
    builder: &rebuild::Builder<'p, 'd>,
    live: &mut Live,
    wanted: rebuild::Wanted,
    compiled: Result<u64, String>,
) {
    let number = live.number;
    let rebuild::Wanted {
        planned,
        what,
        released,
    } = wanted;
    let released = if released { RELEASED } else { "" };
    let compiled = match compiled {
        Ok(ns) => format!(
            " (its pipelines compiled off the loop in {:.1} ms)",
            ns as f64 / 1e6
        ),
        Err(why) => format!(" (its pipelines not compiled off the loop: {why})"),
    };
    let before = builder.device.ledger();
    let start = monotonic_ns();
    let built = builder.build(&planned, live.defects.map());
    let ns = monotonic_ns().saturating_sub(start);
    // The switch peak: the running pass and the new one, both held until
    // the frame boundary.
    let held = built.as_ref().ok().map(|built| {
        (
            path.owned_bytes().total(),
            built.engine.owned_bytes().total(),
        )
    });
    live.switches
        .record(&before, &builder.device.ledger(), ns, held);
    match built {
        Ok(built) => {
            note!(
                "camera stream {number}: {what} changed: the {} built beside the running pass \
                 in {:.1} ms{compiled}{released}; it takes over at the next frame boundary; {}",
                built.name,
                ns as f64 / 1e6,
                planned.notes.join("; ")
            );
            path.stage(built);
        }
        Err(why) => note!(
            "camera stream {number}: {what} changed; the new pass did not build ({why}): the \
             running pass stays{released}"
        ),
    }
}

/// Every exported capture buffer imported once (lane L0a).
fn import_exports<'d, K: Kernel<Export = DmaBuf>>(
    device: &'d ComputeDevice<'d>,
    capture: &Stream<K>,
    buffers: u32,
) -> Result<Vec<ImportedBuffer<'d>>, String> {
    (0..buffers as usize)
        .map(|slot| {
            let export = capture
                .export(slot)
                .ok_or_else(|| format!("no export of buffer {slot}"))?;
            device
                .import_dma_buf(export, ImportMemoryType::Lowest)
                .map_err(|e| format!("buffer {slot}: {e}"))
        })
        .collect()
}

/// One journal line when the capture stopped writing a control the driver
/// did not answer at start, its own write refused (N2): once per control
/// and stream at most, never per frame.
fn note_given_up<K: Kernel>(capture: &mut Stream<K>) {
    if let Some((id, error)) = capture.take_given_up() {
        note!(
            "control {id:#x} (not read at start) refused in its own write: {error}; no longer written in this stream, the others go on"
        );
    }
}

/// Stops (if needed) and closes a capture stream: its slots back, its
/// exports dropped, REQBUFS(0), its nodes closed.
fn close_capture<K: Kernel>(kernel: &mut K, mut capture: Stream<K>) {
    let mut out = Outcomes::new();
    capture.stop(kernel, &mut out);
    for slot in 0..16 {
        capture.release(kernel, slot, &mut out);
    }
    if let Err(capture) = capture.close(kernel) {
        note!(
            "the capture stream did not close ({} slots out); dropped",
            capture.out()
        );
    }
}

/// The Intel render node, found through sysfs (vendor 0x8086), never by a
/// node number.
fn intel_render_minor() -> Result<RenderMinor, String> {
    let entries =
        std::fs::read_dir("/sys/class/drm").map_err(|e| format!("/sys/class/drm: {e}"))?;
    let mut names: Vec<String> = entries
        .flatten()
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("renderD"))
        .collect();
    names.sort();
    for name in names {
        let vendor = std::fs::read_to_string(format!("/sys/class/drm/{name}/device/vendor"))
            .unwrap_or_default();
        if vendor.trim() == "0x8086" {
            let minor: i64 = name
                .trim_start_matches("renderD")
                .parse()
                .map_err(|_| format!("{name}: not a render node"))?;
            return RenderMinor::new(minor).map_err(|e| e.to_string());
        }
    }
    Err("no Intel render node".into())
}

fn read_only() -> Interest {
    Interest {
        read: true,
        ..Interest::default()
    }
}

fn client_in(clients: &mut [Option<Client>], index: usize) -> Result<&mut Client, Leave> {
    clients
        .get_mut(index)
        .and_then(Option::as_mut)
        .ok_or(Leave::Gone)
}

/// FrameReady's gain placeholder until the loops land: 1000 = 1.0x.
pub(crate) const UNITY_GAIN: NonZeroU32 = NonZeroU32::MIN.saturating_add(999);

/// The CPU reference's threads (N14 only).
pub(crate) const REFERENCE_THREADS: NonZeroUsize = NonZeroUsize::MIN.saturating_add(3);

/// A frame period as FrameReady carries it.
pub(crate) fn period(period_ns: u64) -> NonZeroU64 {
    NonZeroU64::new(period_ns).unwrap_or(NonZeroU64::MIN)
}
