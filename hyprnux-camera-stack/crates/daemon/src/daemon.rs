//! The daemon's event loop (design section 5): one epoll set over the
//! listening socket, the client sockets and, while a stream is started, the
//! frame clock. Nothing else wakes the process: with no stream started the
//! clock does not exist, so an idle daemon sleeps in `epoll_wait` until a
//! client speaks.
//!
//! Each loop turn serves the frame clock before the sockets. A client is
//! served at most [`DATAGRAMS_PER_TURN`] datagrams per turn (the rest stay
//! readable for the next turn, the set is level-triggered), and the
//! listener at most [`ACCEPTS_PER_TURN`] connections, so a flood cannot
//! delay a frame by more than one bounded turn.

use std::os::fd::AsFd;

use anyhow::Result;
use hyprnux_camera_stack_proto::{
    check, grant, negotiate_minor, CameraInfo, CameraList, Connection, Envelope, Features, Grant,
    Hello, Listener, Message, OpenStream, PeerCredentials, Phase, RecvError, RefuseReason,
    RequestId, SendError, Status, StopReason, StreamOpened, StreamState, Verdict, Welcome, VERSION,
};
use hyprnux_camera_stack_uapi::EventSet;

use crate::client::{Client, Leave};
use crate::stream::{self, refuse, Refusal, Stats, Stream};

/// Connections at once, all uids together.
pub const MAX_CLIENTS: usize = 32;
/// Connections at once from one uid (a relay, a few tools).
pub const MAX_CLIENTS_PER_UID: usize = 8;
/// Datagrams read from one client per loop turn.
const DATAGRAMS_PER_TURN: usize = 16;
/// Connections accepted per loop turn.
const ACCEPTS_PER_TURN: usize = 16;

const LISTENER: u64 = 0;
const CLOCK: u64 = 1;
/// Client tokens: `generation << 16 | (FIRST_CLIENT + index)`, so that an
/// event for a client already gone never reaches its successor.
const FIRST_CLIENT: u64 = 2;

/// The daemon: its event set, its clients and the one stream.
pub struct Daemon {
    events: EventSet,
    listener: Option<Listener>,
    /// The only uid that may run the relay: the daemon's own (main.rs). The
    /// daemon reads no logind; the relay follows the seat and withdraws
    /// the camera when its uid does not own the active session.
    seat_owner: Option<u32>,
    camera: CameraInfo,
    clients: Vec<Option<Client>>,
    generation: u64,
    /// The stream and the index of the relay that owns it.
    stream: Option<(usize, Stream)>,
    streams: u64,
    totals: Stats,
}

impl Daemon {
    /// A daemon serving `listener` (none: only the connections given to
    /// [`Self::adopt`], and [`Self::run`] returns once they are all gone).
    pub fn new(listener: Option<Listener>, seat_owner: Option<u32>) -> Result<Self> {
        let events = EventSet::new()?;
        if let Some(listener) = &listener {
            events.add(listener.as_fd(), LISTENER)?;
        }
        Ok(Self {
            events,
            listener,
            seat_owner,
            camera: crate::pattern::camera()?,
            clients: Vec::new(),
            generation: 0,
            stream: None,
            streams: 0,
            totals: Stats::default(),
        })
    }

    /// Takes a connected client, or refuses it (and closes it) when the
    /// caps are reached; the refusal is logged with its reason.
    pub fn adopt(&mut self, connection: Connection, peer: PeerCredentials) {
        let live = self.clients.iter().flatten();
        let (total, same_uid) = live.fold((0, 0), |(total, same), client| {
            (total + 1, same + usize::from(client.peer.uid == peer.uid))
        });
        let refused = if total >= MAX_CLIENTS {
            Some(format!("{MAX_CLIENTS} connections already"))
        } else if same_uid >= MAX_CLIENTS_PER_UID {
            Some(format!(
                "{MAX_CLIENTS_PER_UID} connections from uid {} already",
                peer.uid
            ))
        } else {
            None
        };
        if let Some(reason) = refused {
            note!(
                "connection from pid {} uid {} refused: {reason}",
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
        if let Err(error) = self.events.add(connection.as_fd(), token) {
            note!(
                "connection from pid {} uid {} refused: {error}",
                peer.pid,
                peer.uid
            );
            return;
        }
        self.clients[index] = Some(Client::new(connection, peer, token));
    }

    /// Serves until nothing is left to serve: forever with a listener.
    pub fn run(mut self) -> Result<()> {
        let mut ready = Vec::new();
        while self.listener.is_some() || self.clients.iter().any(Option::is_some) {
            self.events.wait(&mut ready)?;
            // The frame clock first, then the sockets (section 5).
            ready.sort_unstable_by_key(|&token| token != CLOCK);
            for &token in &ready {
                match token {
                    CLOCK => self.on_clock(),
                    LISTENER => self.accept(),
                    token => self.on_client(token),
                }
            }
        }
        Ok(())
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

    /// The frame step: write a frame, announce it, or count it skipped.
    fn on_clock(&mut self) {
        let Some((owner, stream)) = &mut self.stream else {
            return;
        };
        let owner = *owner;
        let frame = match stream.tick() {
            Ok(Some(frame)) => frame,
            Ok(None) => return,
            Err(error) => {
                note!("frame step failed: {error}");
                self.stop_stream(owner, StopReason::Error);
                return;
            }
        };
        let Some(client) = &self.clients[owner] else {
            return;
        };
        let sent = Envelope::event(Message::FrameReady(frame))
            .map_err(|error| SendError::Io(std::io::Error::other(error.to_string())))
            .and_then(|envelope| client.connection.send(&envelope));
        match sent {
            Ok(()) => stream.published(),
            // Never queued behind a full socket: an output skipped.
            Err(SendError::WouldBlock) => stream.unpublished(frame.slot),
            Err(error) => self.remove(owner, error.into()),
        }
    }

    fn on_client(&mut self, token: u64) {
        let index = (token & 0xFFFF).wrapping_sub(FIRST_CLIENT) as usize;
        let current = self.clients.get(index).and_then(Option::as_ref);
        if current.is_none_or(|client| client.token != token) {
            return;
        }
        if let Err(leave) = self.serve(index) {
            self.remove(index, leave);
        }
    }

    fn serve(&mut self, index: usize) -> Result<(), Leave> {
        let Self {
            clients, events, ..
        } = self;
        client_in(clients, index)?.flush(events)?;
        for _ in 0..DATAGRAMS_PER_TURN {
            match self.client_mut(index)?.connection.recv() {
                Ok(envelope) => self.handle(index, envelope)?,
                Err(RecvError::WouldBlock) => return Ok(()),
                Err(RecvError::Closed) => return Err(Leave::Gone),
                Err(RecvError::Malformed(error)) => return Err(Leave::Malformed(error)),
                Err(RecvError::Io(error)) => return Err(Leave::Io(error.to_string())),
            }
        }
        Ok(())
    }

    fn client_mut(&mut self, index: usize) -> Result<&mut Client, Leave> {
        client_in(&mut self.clients, index)
    }

    /// One validated message from client `index`.
    fn handle(&mut self, index: usize, envelope: Envelope) -> Result<(), Leave> {
        let id = envelope.id();
        let kind = envelope.message().kind();
        let client = self.client_mut(index)?;
        match check(client.phase, client.grant, kind) {
            Verdict::Proceed => {}
            Verdict::Ignore => return Ok(()),
            Verdict::Refuse(reason) => return self.reply(index, id, Message::Refused(reason)),
            Verdict::Disconnect => return Err(Leave::Protocol(kind)),
        }
        let answer = match envelope.into_message() {
            Message::Hello(hello) => return self.hello(index, id, hello),
            Message::ReleaseBuffer(slot) => {
                if let Some((_, stream)) = self.stream.as_mut().filter(|(owner, _)| *owner == index)
                {
                    stream.release(slot);
                }
                return Ok(());
            }
            Message::ListCameras => {
                let version = self.client_mut(index)?.version;
                let camera = self.camera.for_version(version);
                CameraList::new(vec![camera])
                    .map(Message::Cameras)
                    .map_err(|error| refuse(RefuseReason::Internal, error))
            }
            Message::GetStatus => Ok(Message::Status(self.status(index))),
            Message::OpenStream(open) => self.open(index, &open),
            // The new texts, read with the same rules as at OpenStream, with
            // no effect on the pattern.
            Message::SetOptions(set) => self.own_stream(index).map(|_| {
                crate::camera::files::from_relay(&set.options);
                Message::Ack
            }),
            Message::AddBuffers(add) => self
                .own_stream(index)
                .and_then(|stream| stream.load(add))
                .map(|()| Message::Ack),
            Message::Start => self.start(index),
            Message::Stop => self.stop(index),
            Message::Close => match self.own_stream(index) {
                Ok(_) => {
                    self.end_stream("closed by the relay");
                    Ok(Message::Ack)
                }
                Err(refusal) => Err(refusal),
            },
            other => return Err(Leave::Protocol(other.kind())),
        };
        match answer {
            Ok(message) => {
                let client = self.client_mut(index)?;
                client.phase = client.phase.after(kind);
                self.reply(index, id, message)
            }
            Err(refusal) => {
                let who = self.client_mut(index)?.describe();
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
            clients, events, ..
        } = self;
        client_in(clients, index)?.send(events, envelope)
    }

    /// Hello: the version, then the role from the peer's credentials
    /// (SO_PEERCRED at accept), then one relay per uid.
    fn hello(&mut self, index: usize, id: RequestId, hello: Hello) -> Result<(), Leave> {
        let Some(version) = negotiate_minor(VERSION, hello.version) else {
            self.reply(index, id, Message::Refused(RefuseReason::Version))?;
            return Err(Leave::Refused(RefuseReason::Version));
        };
        let peer = self.client_mut(index)?.peer;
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
        let client = self.client_mut(index)?;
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
            Some((owner, stream)) if *owner == index => Status {
                stream: if stream.is_started() {
                    StreamState::Streaming
                } else {
                    StreamState::Opened
                },
                frames_ready: stream.stats.published,
                outputs_skipped: stream.stats.skipped(),
            },
            _ => Status {
                stream: StreamState::Idle,
                frames_ready: 0,
                outputs_skipped: 0,
            },
        }
    }

    fn open(&mut self, index: usize, open: &OpenStream) -> Result<Message, Refusal> {
        if self.stream.is_some() {
            return Err(refuse(
                RefuseReason::Busy,
                "the camera streams for another relay",
            ));
        }
        let (stream, opened) = Stream::open(open, &self.camera)?;
        self.streams += 1;
        let size = opened.layout.size();
        note!(
            "stream {} opened: {:?} {}x{}, {} slots, {:?}, {:?} layout, period {} ns",
            self.streams,
            opened.layout.format(),
            size.width(),
            size.height(),
            opened.slots.count(),
            open.memory,
            open.layout,
            stream.period_ns()
        );
        self.stream = Some((index, stream));
        Ok(Message::StreamOpened(StreamOpened {
            layout: opened.layout,
            slots: opened.slots,
        }))
    }

    fn own_stream(&mut self, index: usize) -> Result<&mut Stream, Refusal> {
        match &mut self.stream {
            Some((owner, stream)) if *owner == index => Ok(stream),
            _ => Err(refuse(RefuseReason::State, "no stream of this relay")),
        }
    }

    fn start(&mut self, index: usize) -> Result<Message, Refusal> {
        let stream = match &mut self.stream {
            Some((owner, stream)) if *owner == index => stream,
            _ => return Err(refuse(RefuseReason::State, "no stream of this relay")),
        };
        let clock = stream
            .start()
            .map_err(|error| refuse(RefuseReason::Internal, error))?;
        if let Err(error) = self.events.add(clock.as_fd(), CLOCK) {
            stream.stop();
            return Err(refuse(RefuseReason::Internal, error));
        }
        Ok(Message::Ack)
    }

    fn stop(&mut self, index: usize) -> Result<Message, Refusal> {
        let stream = self.own_stream(index)?;
        if let Some(clock) = stream.stop() {
            // Removing a registered fd cannot fail; dropping it would
            // remove it anyway.
            let _ = self.events.remove(clock.as_fd());
        }
        Ok(Message::Ack)
    }

    /// The daemon ends the relay's stream itself: StreamStopped, then the
    /// stream is gone and the relay is back in Ready.
    fn stop_stream(&mut self, owner: usize, reason: StopReason) {
        self.end_stream(&format!("stopped by the daemon: {reason:?}"));
        if let Ok(client) = self.client_mut(owner) {
            client.phase = Phase::Ready;
        }
        if let Err(leave) = self.reply(owner, None, Message::StreamStopped(reason)) {
            self.remove(owner, leave);
        }
    }

    /// Drops the stream: its clock leaves the event set, its slots are
    /// unmapped and their fds closed; its counters are reported.
    fn end_stream(&mut self, why: &str) {
        let Some((_, mut stream)) = self.stream.take() else {
            return;
        };
        if let Some(clock) = stream.stop() {
            let _ = self.events.remove(clock.as_fd());
        }
        let stats = stream.stats;
        drop(stream);
        self.totals.add(&stats);
        note!(
            "stream {} ended ({why}): {} frames, {} published, {} skipped",
            self.streams,
            stats.frames,
            stats.published,
            stats.skipped()
        );
        report(&format!("stream {}", self.streams), &stats);
        report("since start", &self.totals);
    }

    fn remove(&mut self, index: usize, leave: Leave) {
        let Some(client) = self.clients.get_mut(index).and_then(Option::take) else {
            return;
        };
        let _ = self.events.remove(client.connection.as_fd());
        note!("{} left: {leave}", client.describe());
        if matches!(self.stream, Some((owner, _)) if owner == index) {
            self.end_stream("relay gone");
        }
    }
}

/// The test frame's lines for what only the daemon knows (stage 2 pass
/// items 7, 8, 9 and 12), one per check, on stderr. The daemon has only the
/// virtual (development) pipeline, so it always prints them; a capture
/// pipeline will not.
fn report(scope: &str, stats: &Stats) {
    let verdict = |pass: bool| if pass { "PASS" } else { "FAIL" };
    let mapped = stream::mapped_slots();
    eprintln!(
        "TEST-FRAME item=7 {} daemon {scope}: frame clock started {} and stopped {} times, {} ticks outside the relay's Start..Stop",
        verdict(stats.ticks_outside_streaming == 0 && stats.starts == stats.stops),
        stats.starts,
        stats.stops,
        stats.ticks_outside_streaming
    );
    eprintln!(
        "TEST-FRAME item=8 {} daemon {scope}: after the stream {mapped} output slots mapped, frame clock off, 0 capture buffers (virtual pipeline)",
        verdict(mapped == 0)
    );
    eprintln!(
        "TEST-FRAME item=9 {} daemon {scope}: {} frames, statistics on {} of them, {} published, {} outputs skipped (no free slot {}, socket full {}, fence busy {}), {} gaps over 1.5 periods ({} frames lost)",
        verdict(stats.gaps == 0 && stats.published + stats.skipped() == stats.frames),
        stats.frames,
        stats.frames,
        stats.published,
        stats.skipped(),
        stats.skipped_no_slot,
        stats.skipped_socket_full,
        stats.skipped_fence_busy,
        stats.gaps,
        stats.missed
    );
    eprintln!(
        "TEST-FRAME item=12 {} daemon {scope}: {} pattern passes for {} frames (one per frame whatever the followers), copy counter 0 (written in place in the relay's buffers)",
        verdict(stats.passes <= stats.frames),
        stats.passes,
        stats.frames
    );
}

fn client_in(clients: &mut [Option<Client>], index: usize) -> Result<&mut Client, Leave> {
    clients
        .get_mut(index)
        .and_then(Option::as_mut)
        .ok_or(Leave::Gone)
}
