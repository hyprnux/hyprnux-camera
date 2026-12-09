//! `camera-sink`: a consumer that discards the frames, for runs without
//! PipeWire (the comparison runners, the real takes). It talks to the
//! daemon's socket as the relay does: Hello as Relay, one OpenStream in
//! NV12 on sealed memfds with their udmabufs (the relay's memory), Start,
//! then each FrameReady is released at once without reading a pixel. It
//! counts the frames, the sequence holes and the time they span, and stops
//! on SIGTERM or SIGINT (a signalfd, no handler) or after `--frames N`.
//!
//! ```text
//! camera-sink --socket PATH --size WxH [--frames N] [--seconds S]
//!             [--framelog FILE] [--save-after N [--save-settled M] --save FILE]
//! ```
//!
//! `--seconds S` ends the stream with the first frame that comes S seconds
//! or more after the first one (on this process's clock).
//!
//! stdout, one line each: `OPENED ...`, `STARTED`, `FLOWING <frames>` once
//! three frames came, then at the end `FRAMES <count> <seconds>` (the first
//! to the last FrameReady, on this process's CLOCK_MONOTONIC), `INFO ...`
//! lines and `STOPPED <why>`. Exit 0 after a clean Stop and Close, 1 when
//! the daemon stopped the stream or the connection broke, 64 on a bad
//! command line. `--framelog FILE` appends one line per frame
//! (`frame <sequence> <timestamp_ns> <exposure_ns> <gain_milli> <arrival_ns>`),
//! written as it comes; `arrival_ns` is when this process got the
//! FrameReady, on CLOCK_MONOTONIC like the sensor stamp, so the two give
//! each frame's latency.
//!
//! `--save-after N --save FILE` writes ONE frame to FILE before it is
//! released: the one that comes once N frames came (N = 0 is the first);
//! with `--save-settled M`, the first from there on whose exposure and gain
//! are those of the M frames before it (the exposure settled). When the
//! stream ends (`--frames`, `--seconds`) before that frame, the last frame
//! is saved instead. FILE
//! holds the whole buffer as the consumer reads it (NV12 with its stride and
//! the plane offsets, the buffer's tail included), read after its cached
//! lines are evicted, as the daemon's own snapshot does; `FILE.txt` beside it
//! gives the size, the planes, the frame's fields and the colorimetry the
//! daemon's ISP writes the stream in. Both files are created new (an existing
//! one is an error). stdout gets `SAVED <sequence> FILE`.

use std::io::Write;
use std::num::NonZeroU32;
use std::os::fd::{AsFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{anyhow, bail, Context, Result};
use hyprnux_camera_stack_proto::{
    AddBuffers, BufferCount, CameraId, ClientName, Connection, Envelope, Fraction, FrameRateRange,
    FrameReady, Hello, Layout, LayoutKind, MemoryKind, Message, OpenStream, PixelFormat, RecvError,
    Role, Size, SlotBuffer, SlotId, SocketPath, StreamOptions, VERSION,
};
use hyprnux_camera_stack_uapi::{
    monotonic_ns, store_fence, MappedMemfd, SealedMemfd, UdmabufDevice, UDMABUF_DEVICE,
};
use rustix::event::{poll, PollFd, PollFlags};
use rustix::io::Errno;

/// The camera's id and only rate (200/7 frames a second).
const CAMERA: &str = "ov08x40";
const RATE: (u32, u32) = (200, 7);
const BUFFERS: u8 = 4;
/// Frames before `FLOWING` is printed.
const FLOWING_AFTER: u64 = 3;
/// The frame period at [`RATE`], ns.
const PERIOD_NS: u64 = 1_000_000_000 * RATE.1 as u64 / RATE.0 as u64;
/// Frames counted as the start: the IPU6 numbers the buffers it fills, not
/// the frames it dropped, so the sensor stamps show the frames missed while
/// the stream started (and later).
const START_FRAMES: u64 = 8;

struct Options {
    socket: SocketPath,
    size: (u16, u16),
    frames: Option<u64>,
    /// The stream's length by the first frame's arrival, ns.
    seconds_ns: Option<u64>,
    framelog: Option<PathBuf>,
    /// The first frame index to save, the frames its controls must have
    /// held for, and the file.
    save: Option<(u64, u64, PathBuf)>,
}

fn parse() -> Result<Options, String> {
    let mut args = std::env::args().skip(1);
    let (mut socket, mut size, mut frames, mut framelog) = (None, None, None, None);
    let (mut save_after, mut save, mut settled, mut seconds_ns) = (None, None, 0, None);
    while let Some(arg) = args.next() {
        let value = args.next().ok_or_else(|| format!("{arg} needs a value"))?;
        match arg.as_str() {
            "--socket" => socket = Some(SocketPath::new(value).map_err(|e| e.to_string())?),
            "--size" => {
                let (w, h) = value
                    .split_once('x')
                    .ok_or_else(|| format!("--size {value}: WxH"))?;
                let w = w.parse().map_err(|_| format!("--size {value}: width"))?;
                let h = h.parse().map_err(|_| format!("--size {value}: height"))?;
                size = Some((w, h));
            }
            "--frames" => {
                frames = Some(
                    value
                        .parse::<u64>()
                        .map_err(|_| format!("--frames {value}"))?,
                )
            }
            "--framelog" => framelog = Some(PathBuf::from(value)),
            "--save-after" => {
                save_after = Some(
                    value
                        .parse::<u64>()
                        .map_err(|_| format!("--save-after {value}"))?,
                )
            }
            "--save" => save = Some(PathBuf::from(value)),
            "--save-settled" => {
                settled = value
                    .parse::<u64>()
                    .map_err(|_| format!("--save-settled {value}"))?
            }
            "--seconds" => {
                let seconds = value
                    .parse::<u64>()
                    .map_err(|_| format!("--seconds {value}"))?;
                seconds_ns = Some(seconds.saturating_mul(1_000_000_000));
            }
            _ => return Err(format!("unknown argument {arg:?}")),
        }
    }
    let save = match (save_after, save) {
        (Some(after), Some(path)) => Some((after, settled, path)),
        (None, None) if settled == 0 => None,
        _ => {
            return Err(
                "--save-after and --save go together (and --save-settled with them)".to_owned(),
            )
        }
    };
    Ok(Options {
        socket: socket.ok_or("--socket is required")?,
        size: size.ok_or("--size is required")?,
        frames,
        seconds_ns,
        framelog,
        save,
    })
}

/// The one frame to write to a file, and the slots' mappings to read it from.
struct Saver {
    after: u64,
    /// Frames before the saved one whose exposure and gain it must share.
    settled: u64,
    path: PathBuf,
    layout: Layout,
    slots: Vec<(SlotId, MappedMemfd)>,
    saved: bool,
    /// The newest frame's exposure and gain, and the frames before it
    /// that had the same.
    controls: Option<(u64, u32)>,
    held: u64,
}

impl Saver {
    /// Writes `frame` when `index` (the frames that came before it) is the
    /// one asked for, or when it is the `last` and none was saved; called
    /// before the frame is released.
    fn offer(&mut self, frame: &FrameReady, index: u64, last: bool) -> Result<()> {
        let controls = (frame.exposure_ns, frame.gain_milli.get());
        self.held = if self.controls == Some(controls) {
            self.held + 1
        } else {
            0
        };
        self.controls = Some(controls);
        let asked = index >= self.after && self.held >= self.settled;
        if self.saved || !(asked || last) {
            return Ok(());
        }
        let arrival_ns = monotonic_ns();
        self.saved = true;
        let mapping = self
            .slots
            .iter()
            .find(|(slot, _)| *slot == frame.slot)
            .map(|(_, mapping)| mapping)
            .ok_or_else(|| anyhow!("FrameReady names an unknown slot {:?}", frame.slot))?;
        let bytes = read_evicted(mapping, self.layout.buffer_size());
        let create = |path: &Path| {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .with_context(|| format!("{}", path.display()))
        };
        create(&self.path)?.write_all(&bytes)?;
        let mut text_path = self.path.clone().into_os_string();
        text_path.push(".txt");
        let text_path = PathBuf::from(text_path);
        let size = self.layout.size();
        let colour = hyprnux_camera_stack_isp::StreamConfig::default().colorimetry;
        let mut text = format!(
            "format = {:?}\nwidth = {}\nheight = {}\nbuffer_bytes = {}\nplanes = {}\n",
            self.layout.format(),
            size.width(),
            size.height(),
            bytes.len(),
            self.layout.planes().len()
        );
        for (n, plane) in self.layout.planes().iter().enumerate() {
            text += &format!(
                "plane{n}_offset = {}\nplane{n}_stride = {}\n",
                plane.offset, plane.stride
            );
        }
        text += &format!(
            "frame_index = {index}\nsequence = {}\ntimestamp_ns = {}\nduration_ns = {}\n\
             exposure_ns = {}\ngain_milli = {}\noutputs_skipped = {}\nflags = {}\n\
             arrival_ns = {arrival_ns}\ncontrols_held_frames = {}\nsaved_as = {}\n",
            frame.sequence,
            frame.timestamp_ns,
            frame.duration_ns,
            frame.exposure_ns,
            frame.gain_milli,
            frame.outputs_skipped,
            frame.flags.bits(),
            self.held,
            if asked { "asked" } else { "last" }
        );
        text += &format!(
            "colour_matrix = {}\ncolour_range = {}\ncolour_transfer = {}\nchroma_siting = {}\n\
             colour_source = hyprnux_camera_stack_isp::StreamConfig::default().colorimetry, \
             which the daemon's IspShape::new keeps for every stream\n",
            format!("{:?}", colour.matrix).to_lowercase(),
            format!("{:?}", colour.range).to_lowercase(),
            format!("{:?}", colour.transfer).to_lowercase(),
            format!("{:?}", colour.siting).to_lowercase()
        );
        create(&text_path)?.write_all(text.as_bytes())?;
        println!("SAVED {} {}", frame.sequence, self.path.display());
        std::io::stdout().flush()?;
        Ok(())
    }
}

/// The first `len` bytes of `mapping` as a consumer reads them, after its
/// cached lines are evicted (the GPU wrote the pages without the CPU
/// caches): the daemon's own snapshot read.
fn read_evicted(mapping: &MappedMemfd, len: u32) -> Vec<u8> {
    let len = usize::try_from(len)
        .unwrap_or(usize::MAX)
        .min(mapping.len());
    let _ = mapping.write_back(0..len);
    store_fence();
    let mut out = Vec::with_capacity(len.div_ceil(8) * 8);
    for at in (0..len).step_by(8) {
        out.extend_from_slice(&mapping.load_u64(at).unwrap_or(0).to_le_bytes());
    }
    out.truncate(len);
    out
}

fn main() -> ExitCode {
    let options = match parse() {
        Ok(options) => options,
        Err(line) => {
            eprintln!("camera-sink: {line}");
            return ExitCode::from(64);
        }
    };
    match run(&options) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            println!("ERROR {error:#}");
            println!("STOPPED error");
            ExitCode::from(1)
        }
    }
}

/// SIGTERM and SIGINT blocked and read from a signalfd (one thread: this
/// is called before any other exists).
fn signal_fd() -> Result<OwnedFd> {
    // SAFETY: `set` is a local sigset_t, initialised by sigemptyset before
    // any other use; sigprocmask and signalfd only read it. signalfd
    // returns a new fd or -1, checked before it is owned.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGTERM);
        libc::sigaddset(&mut set, libc::SIGINT);
        if libc::sigprocmask(libc::SIG_BLOCK, &set, std::ptr::null_mut()) != 0 {
            bail!("sigprocmask: {}", std::io::Error::last_os_error());
        }
        let fd = libc::signalfd(-1, &set, libc::SFD_CLOEXEC | libc::SFD_NONBLOCK);
        if fd < 0 {
            bail!("signalfd: {}", std::io::Error::last_os_error());
        }
        Ok(OwnedFd::from_raw_fd(fd))
    }
}

/// The client side of one request at a time; events that come first are
/// handed to `on_event`.
struct Client {
    connection: Connection,
    next_id: u32,
}

impl Client {
    fn receive(&self) -> Result<Envelope> {
        loop {
            match self.connection.recv() {
                Err(RecvError::WouldBlock) => self.connection.wait_readable()?,
                Err(error) => bail!("the daemon's socket: {error}"),
                Ok(envelope) => return Ok(envelope),
            }
        }
    }

    fn request(
        &mut self,
        message: Message,
        mut on_event: impl FnMut(&Client, Message) -> Result<()>,
    ) -> Result<Message> {
        let id = NonZeroU32::new(self.next_id).ok_or_else(|| anyhow!("request ids ran out"))?;
        self.next_id += 1;
        let kind = message.kind();
        self.connection
            .send(&Envelope::new(Some(id), message)?)
            .map_err(|e| anyhow!("{kind:?}: {e}"))?;
        loop {
            let envelope = self.receive()?;
            match envelope.id() {
                None => on_event(self, envelope.into_message())?,
                Some(reply) if reply == id => {
                    return match envelope.into_message() {
                        Message::Refused(reason) => Err(anyhow!("{kind:?} refused: {reason:?}")),
                        message => Ok(message),
                    }
                }
                Some(_) => bail!("a reply to another request"),
            }
        }
    }

    fn release(&self, frame: &FrameReady) -> Result<()> {
        self.connection
            .send(&Envelope::event(Message::ReleaseBuffer(frame.slot))?)
            .map_err(|e| anyhow!("ReleaseBuffer: {e}"))
    }
}

/// What the frames showed.
#[derive(Default)]
struct Tally {
    frames: u64,
    first_seq: Option<u64>,
    last_seq: u64,
    holes: u64,
    out_of_order: u64,
    skipped: u64,
    first_at: u64,
    last_at: u64,
    first_ts: u64,
    last_ts: u64,
    exposure_ns: u64,
    gain_milli: u32,
    /// Frames missing by the sensor stamps (a gap of n periods misses
    /// n - 1), within the first [`START_FRAMES`] and after them.
    missing_at_start: u64,
    missing_after: u64,
    /// The stream's last frame was taken (`--frames`, `--seconds`).
    ended: bool,
}

impl Options {
    /// Whether the frame that comes now, after the `tally`'s, is the
    /// stream's last.
    fn last(&self, tally: &Tally) -> bool {
        self.frames.is_some_and(|n| tally.frames + 1 >= n)
            || self.seconds_ns.is_some_and(|s| {
                tally.frames > 0 && monotonic_ns().saturating_sub(tally.first_at) >= s
            })
    }
}

impl Tally {
    fn take(&mut self, frame: &FrameReady, log: Option<&mut std::fs::File>) -> Result<()> {
        let now = monotonic_ns();
        match self.first_seq {
            None => {
                self.first_seq = Some(frame.sequence);
                self.first_at = now;
                self.first_ts = frame.timestamp_ns;
            }
            Some(_) if frame.sequence > self.last_seq => {
                self.holes += frame.sequence - self.last_seq - 1;
            }
            Some(_) => self.out_of_order += 1,
        }
        if self.frames > 0 && frame.timestamp_ns > self.last_ts {
            let periods = (frame.timestamp_ns - self.last_ts + PERIOD_NS / 2) / PERIOD_NS;
            let missing = periods.saturating_sub(1);
            if self.frames < START_FRAMES {
                self.missing_at_start += missing;
            } else {
                self.missing_after += missing;
            }
        }
        self.frames += 1;
        self.last_seq = frame.sequence.max(self.last_seq);
        self.last_at = now;
        self.last_ts = frame.timestamp_ns;
        self.skipped += u64::from(frame.outputs_skipped);
        self.exposure_ns = frame.exposure_ns;
        self.gain_milli = frame.gain_milli.get();
        if let Some(log) = log {
            writeln!(
                log,
                "frame {} {} {} {} {now}",
                frame.sequence, frame.timestamp_ns, frame.exposure_ns, frame.gain_milli
            )?;
        }
        if self.frames == FLOWING_AFTER {
            println!("FLOWING {}", self.frames);
            std::io::stdout().flush()?;
        }
        Ok(())
    }

    fn print(&self) {
        let seconds = (self.last_at.saturating_sub(self.first_at)) as f64 / 1e9;
        println!("FRAMES {} {seconds:.6}", self.frames);
        let sensor = (self.last_ts.saturating_sub(self.first_ts)) as f64 / 1e9;
        let rate = |span: f64| {
            if span > 0.0 {
                (self.frames.saturating_sub(1)) as f64 / span
            } else {
                0.0
            }
        };
        println!(
            "INFO sequences {}..{} holes {} out_of_order {} outputs_skipped {}",
            self.first_seq.unwrap_or(0),
            self.last_seq,
            self.holes,
            self.out_of_order,
            self.skipped
        );
        println!(
            "INFO rate {:.3} fps by arrival, {:.3} fps by sensor timestamps over {sensor:.6} s; last exposure {} ns, gain {} milli",
            rate(seconds),
            rate(sensor),
            self.exposure_ns,
            self.gain_milli
        );
        println!(
            "INFO by sensor stamps: {} frames missing within the first {START_FRAMES}, {} after them",
            self.missing_at_start, self.missing_after
        );
    }
}

/// One FrameReady: offered to the saver, released, counted.
fn take_frame(
    options: &Options,
    saver: Option<&mut Saver>,
    tally: &mut Tally,
    client: &Client,
    frame: &FrameReady,
    log: Option<&mut std::fs::File>,
) -> Result<()> {
    let last = options.last(tally);
    if let Some(saver) = saver {
        saver.offer(frame, tally.frames, last)?;
    }
    client.release(frame)?;
    tally.take(frame, log)?;
    tally.ended |= last;
    Ok(())
}

fn run(options: &Options) -> Result<bool> {
    let signals = signal_fd()?;
    let mut log = match &options.framelog {
        Some(path) => Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .with_context(|| format!("{}", path.display()))?,
        ),
        None => None,
    };
    let connection = Connection::connect(&options.socket)
        .with_context(|| format!("connecting to {}", options.socket.as_path().display()))?;
    let mut client = Client {
        connection,
        next_id: 1,
    };
    let no_event = |_: &Client, message: Message| -> Result<()> {
        match message {
            // The open that read the camera is followed by the daemon
            // telling every client that lists.
            Message::CameraChanged(_) => Ok(()),
            other => bail!("an event before the stream: {:?}", other.kind()),
        }
    };
    let hello = Hello {
        version: VERSION,
        role: Role::Relay,
        name: ClientName::new("camera-sink")?,
    };
    match client.request(Message::Hello(hello), no_event)? {
        Message::Welcome(_) => {}
        other => bail!("Hello answered {:?}", other.kind()),
    }
    let rate = Fraction::new(RATE.0, RATE.1)?;
    let open = OpenStream {
        camera: CameraId::new(CAMERA)?,
        size: Size::new(options.size.0, options.size.1)?,
        format: PixelFormat::Nv12,
        memory: MemoryKind::MemfdUdmabuf,
        layout: LayoutKind::Linear,
        rates: FrameRateRange::new(rate, rate)?,
        buffers: BufferCount::new(BUFFERS)?,
        options: StreamOptions::default(),
    };
    let opened = match client.request(Message::OpenStream(open), no_event)? {
        Message::StreamOpened(opened) => opened,
        other => bail!("OpenStream answered {:?}", other.kind()),
    };
    let bytes = u64::from(opened.layout.buffer_size());
    let device = UdmabufDevice::open(Path::new(UDMABUF_DEVICE))?;
    let mut buffers = Vec::new();
    let mut mappings = Vec::new();
    for slot in opened.slots.iter() {
        let memfd = SealedMemfd::create(c"camera-sink-slot", bytes)?;
        let udmabuf = device.create(&memfd)?;
        buffers.push(SlotBuffer {
            slot,
            memfd: memfd.as_fd().try_clone_to_owned()?,
            udmabuf: Some(udmabuf.as_fd().try_clone_to_owned()?),
        });
        if options.save.is_some() {
            // No line of these pages stays in the CPU caches (dirty ones
            // would be written back over the GPU's writes).
            let mapping = memfd.into_mapped()?;
            let _ = mapping.write_back(0..mapping.len());
            mappings.push((slot, mapping));
        }
    }
    store_fence();
    let mut saver = options.save.as_ref().map(|(after, settled, path)| Saver {
        after: *after,
        settled: *settled,
        path: path.clone(),
        layout: opened.layout,
        slots: mappings,
        saved: false,
        controls: None,
        held: 0,
    });
    println!(
        "OPENED {}x{} Nv12 slots={} buffer={bytes} bytes",
        options.size.0,
        options.size.1,
        buffers.len()
    );
    let add = AddBuffers::new(MemoryKind::MemfdUdmabuf, buffers)?;
    match client.request(Message::AddBuffers(add), no_event)? {
        Message::Ack => {}
        other => bail!("AddBuffers answered {:?}", other.kind()),
    }

    let mut tally = Tally::default();
    let mut stopped = None;
    {
        let mut on_event = |client: &Client, message: Message| -> Result<()> {
            match message {
                Message::FrameReady(frame) => take_frame(
                    options,
                    saver.as_mut(),
                    &mut tally,
                    client,
                    &frame,
                    log.as_mut(),
                ),
                Message::StreamStopped(reason) => {
                    stopped = Some(format!("{reason:?}"));
                    Ok(())
                }
                _ => Ok(()),
            }
        };
        match client.request(Message::Start, &mut on_event)? {
            Message::Ack => {}
            other => bail!("Start answered {:?}", other.kind()),
        }
    }
    println!("STARTED");
    std::io::stdout().flush()?;

    // Frames until a signal, the count, or the daemon's stop.
    let why = loop {
        if let Some(reason) = &stopped {
            break format!("daemon {reason}");
        }
        if options.frames.is_some_and(|n| tally.frames >= n) {
            break "frames".to_owned();
        }
        if tally.ended {
            break "seconds".to_owned();
        }
        let mut fds = [
            PollFd::new(&client.connection, PollFlags::IN),
            PollFd::new(&signals, PollFlags::IN),
        ];
        match poll(&mut fds, None) {
            Err(Errno::INTR) => continue,
            result => {
                result?;
            }
        }
        let (socket, signal) = (fds[0].revents(), fds[1].revents());
        if !signal.is_empty() {
            break "signal".to_owned();
        }
        if socket.is_empty() {
            continue;
        }
        loop {
            let envelope = match client.connection.recv() {
                Err(RecvError::WouldBlock) => break,
                Err(error) => {
                    tally.print();
                    println!("ERROR the daemon's socket: {error}");
                    println!("STOPPED error");
                    return Ok(false);
                }
                Ok(envelope) => envelope,
            };
            match envelope.into_message() {
                Message::FrameReady(frame) => {
                    take_frame(
                        options,
                        saver.as_mut(),
                        &mut tally,
                        &client,
                        &frame,
                        log.as_mut(),
                    )?;
                    if tally.ended {
                        // Later frames are released after the stop asked.
                        break;
                    }
                }
                Message::StreamStopped(reason) => {
                    stopped = Some(format!("{reason:?}"));
                    break;
                }
                _ => {}
            }
        }
    };
    if let Some(reason) = stopped {
        tally.print();
        println!("ERROR the daemon stopped the stream: {reason}");
        println!("STOPPED daemon");
        return Ok(false);
    }

    // Stop, then Close; frames that still come are released.
    let mut late = 0u64;
    let mut ended = None;
    let mut on_event = |client: &Client, message: Message| -> Result<()> {
        match message {
            Message::FrameReady(frame) => {
                late += 1;
                client.release(&frame)
            }
            Message::StreamStopped(reason) => {
                ended = Some(format!("{reason:?}"));
                Ok(())
            }
            _ => Ok(()),
        }
    };
    let stop = client.request(Message::Stop, &mut on_event);
    let close = client.request(Message::Close, &mut on_event);
    tally.print();
    println!("INFO after the stop asked: {late} frames released unread");
    if saver.as_ref().is_some_and(|s| !s.saved) {
        println!("INFO the frame to save never came");
    }
    match (stop, close, ended) {
        (Ok(Message::Ack), Ok(Message::Ack), None) => {
            println!("STOPPED {why}");
            Ok(true)
        }
        (stop, close, ended) => {
            println!(
                "ERROR stop {:?}, close {:?}, stream stopped {ended:?}",
                stop.map(|m| m.kind()),
                close.map(|m| m.kind())
            );
            println!("STOPPED error");
            Ok(false)
        }
    }
}
