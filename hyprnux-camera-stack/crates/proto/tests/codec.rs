//! The codec: every message round-trips byte-equal at its largest, and every
//! bound is refused one past its limit with the error that names it.

use std::collections::HashSet;
use std::num::NonZeroU32;
use std::os::fd::OwnedFd;

use hyprnux_camera_stack_proto::testing::{samples, sealed_memfd};
use hyprnux_camera_stack_proto::{
    decode, encode, DecodeError, Envelope, Message, MessageKind, SensorName, SensorText, Side,
    StreamOptions, UserPreset, Version, HEADER_BYTES, MAGIC, MAX_BODY_BYTES, MAX_DATAGRAM_BYTES,
    MAX_FDS, VERSION,
};
use rustix::fs::fstat;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn encoded(envelope: &Envelope) -> Vec<u8> {
    let mut out = [0u8; MAX_DATAGRAM_BYTES];
    let len = encode(envelope, &mut out);
    out[..len].to_vec()
}

/// Copies of the envelope's descriptors, as the receiver gets them.
fn dup_fds(envelope: &Envelope) -> Result<Vec<OwnedFd>> {
    let fds = envelope.message().fds();
    Ok(fds
        .into_iter()
        .map(|fd| fd.try_clone_to_owned())
        .collect::<std::io::Result<_>>()?)
}

fn sample(samples: &[Envelope], kind: MessageKind) -> Result<&Envelope> {
    Ok(samples
        .iter()
        .find(|envelope| envelope.message().kind() == kind)
        .ok_or("no sample")?)
}

/// A datagram with a well-formed header around `body`.
fn raw(kind: MessageKind, id: u32, body: &[u8]) -> Vec<u8> {
    let mut datagram = Vec::with_capacity(HEADER_BYTES + body.len());
    datagram.extend(MAGIC.to_le_bytes());
    datagram.extend(kind.code().to_le_bytes());
    datagram.extend(0u16.to_le_bytes());
    datagram.extend(u32::try_from(body.len()).unwrap_or(u32::MAX).to_le_bytes());
    datagram.extend(id.to_le_bytes());
    datagram.extend(body);
    datagram
}

fn refused(datagram: &[u8], fds: Vec<OwnedFd>, sender: Side) -> Option<DecodeError> {
    decode(datagram, fds, sender).err()
}

#[test]
fn every_message_round_trips_byte_equal_at_its_largest() -> Result {
    let samples = samples()?;
    let mut kinds = HashSet::new();
    for envelope in &samples {
        let kind = envelope.message().kind();
        let datagram = encoded(envelope);
        let fds = dup_fds(envelope)?;
        let inodes = fds
            .iter()
            .map(|fd| fstat(fd).map(|stat| stat.st_ino))
            .collect::<rustix::io::Result<Vec<_>>>()?;
        let decoded = decode(&datagram, fds, kind.sender())?;
        assert_eq!(decoded.message().kind(), kind);
        assert_eq!(decoded.id(), envelope.id());
        assert_eq!(encoded(&decoded), datagram, "{kind:?}");
        let decoded_inodes = decoded
            .message()
            .fds()
            .into_iter()
            .map(|fd| fstat(fd).map(|stat| stat.st_ino))
            .collect::<rustix::io::Result<Vec<_>>>()?;
        assert_eq!(decoded_inodes, inodes, "{kind:?} descriptors in order");
        let body = datagram.len() - HEADER_BYTES;
        assert!(body <= MAX_BODY_BYTES, "{kind:?}: {body} bytes");
        println!("{kind:?}: largest body {body} bytes, {} fds", inodes.len());
        kinds.insert(kind);
    }
    assert_eq!(kinds.len(), 19, "a sample of every message kind");
    Ok(())
}

#[test]
fn message_kinds_are_exactly_the_listed_codes() {
    let known: Vec<u16> = (0..=u16::MAX)
        .filter(|&code| MessageKind::from_code(code).is_some_and(|kind| kind.code() == code))
        .collect();
    assert_eq!(
        known,
        [1, 2, 3, 4, 16, 17, 18, 19, 20, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41]
    );
    let defined = (0..=u16::MAX)
        .filter(|&code| MessageKind::from_code(code).is_some())
        .count();
    assert_eq!(defined, known.len());
}

#[test]
fn the_header_is_checked_before_the_body() -> Result {
    let samples = samples()?;
    let hello = sample(&samples, MessageKind::Hello)?;
    let good = encoded(hello);
    let side = Side::Client;
    let patched = |at: usize, bytes: &[u8]| {
        let mut datagram = good.clone();
        datagram[at..at + bytes.len()].copy_from_slice(bytes);
        datagram
    };

    assert_eq!(
        refused(&good[..15], vec![], side),
        Some(DecodeError::Short(15))
    );
    assert_eq!(refused(&[], vec![], side), Some(DecodeError::Short(0)));
    let long = vec![0u8; MAX_DATAGRAM_BYTES + 1];
    assert_eq!(refused(&long, vec![], side), Some(DecodeError::Oversized));
    let longest = vec![0u8; MAX_DATAGRAM_BYTES];
    assert_eq!(refused(&longest, vec![], side), Some(DecodeError::Magic(0)));

    let too_many = (0..=MAX_FDS)
        .map(|_| sealed_memfd(4096))
        .collect::<std::io::Result<Vec<_>>>()?;
    let add = sample(&samples, MessageKind::AddBuffers)?;
    let add_datagram = encoded(add);
    assert_eq!(
        refused(&add_datagram, too_many, side),
        Some(DecodeError::TooManyFds)
    );

    let bad_magic = patched(0, b"HXCT");
    assert_eq!(
        refused(&bad_magic, vec![], side),
        Some(DecodeError::Magic(u32::from_le_bytes(*b"HXCT")))
    );
    for code in [0u16, 5, 15, 21, 31, 42, 0x1000, u16::MAX] {
        let unknown = patched(4, &code.to_le_bytes());
        assert_eq!(
            refused(&unknown, vec![], side),
            Some(DecodeError::UnknownType(code))
        );
    }
    let kind = MessageKind::Hello;
    let flagged = patched(6, &1u16.to_le_bytes());
    assert_eq!(
        refused(&flagged, vec![], side),
        Some(DecodeError::Flags { kind, flags: 1 })
    );
    let body = good.len() - HEADER_BYTES;
    for declared in [body as u32 + 1, body as u32 - 1, u32::MAX] {
        let lying = patched(8, &declared.to_le_bytes());
        assert_eq!(
            refused(&lying, vec![], side),
            Some(DecodeError::BodyLength {
                kind,
                declared,
                actual: body
            })
        );
    }
    assert_eq!(
        refused(&good, vec![], Side::Daemon),
        Some(DecodeError::WrongSide {
            kind,
            sender: Side::Daemon
        })
    );
    let frame = encoded(sample(&samples, MessageKind::FrameReady)?);
    assert_eq!(
        refused(&frame, vec![], Side::Client),
        Some(DecodeError::WrongSide {
            kind: MessageKind::FrameReady,
            sender: Side::Client
        })
    );

    let no_id = patched(12, &0u32.to_le_bytes());
    assert_eq!(
        refused(&no_id, vec![], side),
        Some(DecodeError::RequestId { kind, id: 0 })
    );
    let mut event_with_id = frame.clone();
    event_with_id[12..16].copy_from_slice(&7u32.to_le_bytes());
    assert_eq!(
        refused(&event_with_id, vec![], Side::Daemon),
        Some(DecodeError::RequestId {
            kind: MessageKind::FrameReady,
            id: 7
        })
    );

    let stray = vec![sealed_memfd(4096)?];
    assert_eq!(
        refused(&good, stray, side),
        Some(DecodeError::Fds {
            kind,
            expected: 0,
            got: 1
        })
    );
    Ok(())
}

#[test]
fn bodies_end_exactly_where_their_fields_do() -> Result {
    let samples = samples()?;
    let hello = encoded(sample(&samples, MessageKind::Hello)?);
    let body = &hello[HEADER_BYTES..];
    let kind = MessageKind::Hello;
    let short = raw(kind, 1, &body[..body.len() - 1]);
    assert_eq!(
        refused(&short, vec![], Side::Client),
        Some(DecodeError::Truncated { kind })
    );
    let mut longer = body.to_vec();
    longer.push(0);
    assert_eq!(
        refused(&raw(kind, 1, &longer), vec![], Side::Client),
        Some(DecodeError::Trailing { kind, extra: 1 })
    );
    let ack = MessageKind::Ack;
    assert_eq!(
        refused(&raw(ack, 1, &[0]), vec![], Side::Daemon),
        Some(DecodeError::Trailing {
            kind: ack,
            extra: 1
        })
    );
    let status = MessageKind::Status;
    assert_eq!(
        refused(&raw(status, 1, &[]), vec![], Side::Daemon),
        Some(DecodeError::Truncated { kind: status })
    );
    Ok(())
}

#[test]
fn buffer_descriptors_match_the_slots_exactly() -> Result {
    let samples = samples()?;
    let add = sample(&samples, MessageKind::AddBuffers)?;
    let kind = MessageKind::AddBuffers;
    let datagram = encoded(add);
    let mut fds = dup_fds(add)?;
    assert_eq!(fds.len(), MAX_FDS);
    fds.pop();
    assert_eq!(
        refused(&datagram, fds, Side::Client),
        Some(DecodeError::Fds {
            kind,
            expected: 16,
            got: 15
        })
    );
    // Memfd only: one descriptor per slot, so 16 is 8 too many.
    let mut memfd_only = datagram.clone();
    memfd_only[HEADER_BYTES] = 2;
    assert_eq!(
        refused(&memfd_only, dup_fds(add)?, Side::Client),
        Some(DecodeError::Fds {
            kind,
            expected: 8,
            got: 16
        })
    );
    Ok(())
}

/// Bytes written at an offset in the body.
type Patch = (usize, Vec<u8>);

/// `bytes` written at `offset` in the body.
fn at(offset: usize, bytes: impl AsRef<[u8]>) -> Patch {
    (offset, bytes.as_ref().to_vec())
}

#[test]
fn every_field_is_refused_one_past_its_bound() -> Result {
    use MessageKind as K;
    let samples = samples()?;
    let u16le = |value: u16| value.to_le_bytes();
    let u32le = |value: u32| value.to_le_bytes();
    let u64le = |value: u64| value.to_le_bytes();
    // Body offsets: Hello major 0, minor 2, role 4, name 5. Cameras count 0,
    // then the first camera: id 1, kind 66, location 67, formats 68, size
    // count 69, sizes 70, rates 134 (min num, den, max num, den). OpenStream
    // id 0, width 65, height 67, fourcc 69, memory 73, layout 74, buffers
    // 75, rates 76, options 92. StreamOpened fourcc 0, width 4, height 6, plane count 8,
    // planes 9, buffer size 33, slots 37. FrameReady slot 0, flags 1,
    // duration 18, gain 34. The 1.1 texts: Cameras sensor names 1193 (33
    // bytes each); OpenStream options flags 2142, preset name 2143, preset
    // text 2192, sensor text 3218; SetOptions camera id 0, options 65, flags
    // 2115.
    let cases: Vec<(MessageKind, Vec<Patch>, &str)> = vec![
        (K::Hello, vec![at(4, [0])], "role"),
        (K::Hello, vec![at(4, [4])], "role"),
        (K::Hello, vec![at(5, [65])], "client name"),
        (K::Hello, vec![at(5, [0])], "client name"),
        (K::Hello, vec![at(6, [0x7F])], "client name"),
        (K::Hello, vec![at(6, [0x1F])], "client name"),
        (K::Hello, vec![at(6, [0xC3])], "client name"),
        (K::Welcome, vec![at(4, u64le(1))], "features"),
        (K::Welcome, vec![at(4, u64le(1 << 63))], "features"),
        (K::Refused, vec![at(0, [0])], "reason"),
        (K::Refused, vec![at(0, [10])], "reason"),
        (K::Cameras, vec![at(0, [9])], "camera list"),
        (K::Cameras, vec![at(1, [65])], "camera id"),
        (K::Cameras, vec![at(1, [0])], "camera id"),
        (K::Cameras, vec![at(2, b"/")], "camera id"),
        (K::Cameras, vec![at(2, b" ")], "camera id"),
        (K::Cameras, vec![at(66, [0])], "camera kind"),
        (K::Cameras, vec![at(66, [3])], "camera kind"),
        (K::Cameras, vec![at(67, [0])], "location"),
        (K::Cameras, vec![at(67, [4])], "location"),
        (K::Cameras, vec![at(68, [0])], "format set"),
        (K::Cameras, vec![at(68, [0x20])], "format set"),
        (K::Cameras, vec![at(69, [0])], "size list"),
        (K::Cameras, vec![at(69, [17])], "size list"),
        (K::Cameras, vec![at(70, u16le(0))], "size"),
        (K::Cameras, vec![at(70, u16le(481))], "size"),
        (K::Cameras, vec![at(72, u16le(8194))], "size"),
        (K::Cameras, vec![at(134, u32le(0))], "fraction"),
        (K::Cameras, vec![at(138, u32le(0))], "fraction"),
        (
            K::Cameras,
            vec![
                at(134, u32le(u32::MAX)),
                at(138, u32le(1)),
                at(146, u32le(2)),
            ],
            "frame-rate range",
        ),
        (K::CameraChanged, vec![at(0, [0])], "change"),
        (K::CameraChanged, vec![at(0, [4])], "change"),
        (K::Status, vec![at(0, [0])], "stream state"),
        (K::Status, vec![at(0, [4])], "stream state"),
        (K::OpenStream, vec![at(0, [65])], "camera id"),
        (K::OpenStream, vec![at(65, u16le(8194))], "size"),
        (K::OpenStream, vec![at(67, u16le(1))], "size"),
        (K::OpenStream, vec![at(69, u32le(0))], "format"),
        (K::OpenStream, vec![at(69, *b"NV21")], "format"),
        (K::OpenStream, vec![at(73, [0])], "memory kind"),
        (K::OpenStream, vec![at(73, [3])], "memory kind"),
        (K::OpenStream, vec![at(74, [0])], "layout kind"),
        (K::OpenStream, vec![at(74, [3])], "layout kind"),
        (K::OpenStream, vec![at(75, [1])], "buffer count"),
        (K::OpenStream, vec![at(75, [9])], "buffer count"),
        (K::OpenStream, vec![at(84, u32le(0))], "fraction"),
        (K::OpenStream, vec![at(92, u16le(2049))], "stream options"),
        (K::OpenStream, vec![at(94, [0xFF])], "stream options"),
        (K::OpenStream, vec![at(2142, [0])], "options flags"),
        (K::OpenStream, vec![at(2142, [4])], "options flags"),
        (K::OpenStream, vec![at(2143, [49])], "preset name"),
        (K::OpenStream, vec![at(2144, b"-")], "preset name"),
        (K::OpenStream, vec![at(2192, u16le(1025))], "preset text"),
        (K::OpenStream, vec![at(3218, u16le(4097))], "sensor text"),
        (K::OpenStream, vec![at(3220, [0xFF])], "sensor text"),
        (K::Cameras, vec![at(1193, [33])], "sensor name"),
        (K::Cameras, vec![at(1194, b"S")], "sensor name"),
        (K::SetOptions, vec![at(0, [65])], "camera id"),
        (K::SetOptions, vec![at(65, u16le(2049))], "stream options"),
        (K::SetOptions, vec![at(2115, [8])], "options flags"),
        (K::StreamOpened, vec![at(0, u32le(0))], "format"),
        (K::StreamOpened, vec![at(4, u16le(3857))], "size"),
        (K::StreamOpened, vec![at(8, [2])], "plane count"),
        (K::StreamOpened, vec![at(8, [4])], "plane count"),
        (K::StreamOpened, vec![at(13, u32le(3855))], "plane"),
        (K::StreamOpened, vec![at(17, u32le(1))], "plane"),
        (K::StreamOpened, vec![at(33, u32le(0))], "buffer size"),
        (
            K::StreamOpened,
            vec![at(33, u32le((1 << 28) + 4096))],
            "buffer size",
        ),
        // The sample's buffer: I420 3856x2176, strides 4096: 17_825_792.
        (
            K::StreamOpened,
            vec![at(33, u32le(17_825_792 + 1))],
            "buffer size",
        ),
        (
            K::StreamOpened,
            vec![at(33, u32le(17_825_792 - 4096))],
            "plane",
        ),
        (K::StreamOpened, vec![at(37, [0])], "slot set"),
        (K::StreamOpened, vec![at(37, [0x10])], "slot set"),
        (K::AddBuffers, vec![at(0, [0])], "memory kind"),
        (K::AddBuffers, vec![at(0, [3])], "memory kind"),
        (K::AddBuffers, vec![at(1, [0x01])], "slot set"),
        (K::FrameReady, vec![at(0, [8])], "slot id"),
        (K::FrameReady, vec![at(1, [8])], "frame flags"),
        (K::FrameReady, vec![at(18, u64le(0))], "frame duration"),
        (K::FrameReady, vec![at(34, u32le(0))], "gain"),
        (K::ReleaseBuffer, vec![at(0, [8])], "slot id"),
        (K::StreamStopped, vec![at(0, [0])], "stop reason"),
        (K::StreamStopped, vec![at(0, [8])], "stop reason"),
    ];
    for (kind, patches, field) in cases {
        let envelope = sample(&samples, kind)?;
        let mut datagram = encoded(envelope);
        for (offset, bytes) in &patches {
            let start = HEADER_BYTES + offset;
            datagram[start..start + bytes.len()].copy_from_slice(bytes);
        }
        assert_eq!(
            refused(&datagram, dup_fds(envelope)?, kind.sender()),
            Some(DecodeError::Field { kind, field }),
            "{kind:?} {patches:?}"
        );
    }
    Ok(())
}

#[test]
fn the_1_1_texts_are_optional_and_checked() -> Result {
    // Preset names follow the file names; "none" means no preset.
    assert!(UserPreset::new("night.dim-2", "exposure = 1\n".into()).is_ok());
    for name in ["none", "Night", "-night", "", &"p".repeat(49)] {
        assert!(UserPreset::new(name, String::new()).is_err(), "{name}");
    }
    assert!(UserPreset::new("night", "#".repeat(1025)).is_err());
    assert!(SensorText::new("#".repeat(4096)).is_ok());
    assert!(SensorText::new("#".repeat(4097)).is_err());
    assert!(SensorName::new("ov08x40").is_ok());
    for name in ["", "OV08X40", "ov08x40/", &"s".repeat(33)] {
        assert!(SensorName::new(name).is_err(), "{name}");
    }

    // A 1.0 body ends after the options text or after the last camera: it
    // decodes with no 1.1 text and encodes back to the same bytes.
    let samples = samples()?;
    for (kind, end) in [
        (MessageKind::OpenStream, 2142),
        (MessageKind::SetOptions, 2115),
        (MessageKind::Cameras, 1193),
    ] {
        let envelope = sample(&samples, kind)?;
        let full = encoded(envelope);
        let id = envelope.id().map_or(0, NonZeroU32::get);
        let old = raw(kind, id, &full[HEADER_BYTES..HEADER_BYTES + end]);
        let decoded = decode(&old, vec![], kind.sender())?;
        assert_eq!(encoded(&decoded), old, "{kind:?}");
        let plain =
            |options: &StreamOptions| options.preset().is_none() && options.sensor().is_none();
        assert!(match decoded.message() {
            Message::OpenStream(open) => plain(&open.options),
            Message::SetOptions(set) => plain(&set.options),
            Message::Cameras(list) => list.as_slice().iter().all(|camera| camera.sensor.is_none()),
            _ => false,
        });
    }

    // Sensor names are sent only when one is known: never all empty.
    let cameras = sample(&samples, MessageKind::Cameras)?;
    let id = cameras.id().map_or(0, NonZeroU32::get);
    let mut body = encoded(cameras)[HEADER_BYTES..HEADER_BYTES + 1193].to_vec();
    body.extend([0u8; 8]);
    let kind = MessageKind::Cameras;
    assert_eq!(
        refused(&raw(kind, id, &body), vec![], Side::Daemon),
        Some(DecodeError::Field {
            kind,
            field: "sensor names"
        })
    );
    // One name of the eight is enough.
    body[1193] = 7;
    body.splice(1194..1194, *b"ov08x40");
    let decoded = decode(&raw(kind, id, &body), vec![], Side::Daemon)?;
    let Message::Cameras(list) = decoded.message() else {
        return Err("not a camera list".into());
    };
    let names: Vec<_> = list
        .as_slice()
        .iter()
        .map(|camera| camera.sensor.as_ref().map(SensorName::as_str))
        .collect();
    assert_eq!(names[0], Some("ov08x40"));
    assert!(names[1..].iter().all(Option::is_none));

    // A version 1.0 peer never gets the sensor name.
    let camera = &list.as_slice()[0];
    assert_eq!(
        camera.for_version(Version { major: 1, minor: 0 }).sensor,
        None
    );
    assert_eq!(camera.for_version(VERSION).sensor, camera.sensor);
    Ok(())
}

/// The longest bodies are the ones with every 1.1 text at its longest, added
/// up here from the field widths: the options (2-byte length), the flags
/// byte, the preset (name with a 1-byte length, text with a 2-byte length)
/// and the sensor text (2-byte length). OpenStream carries 92 bytes before
/// the options, SetOptions 65.
#[test]
fn the_longest_bodies_fit_with_every_text_at_its_maximum() -> Result {
    assert!(
        SensorText::MAX_BYTES <= usize::from(u16::MAX),
        "2-byte length"
    );
    let texts = (2 + StreamOptions::MAX_BYTES)
        + 1
        + (1 + UserPreset::NAME_MAX_BYTES)
        + (2 + UserPreset::MAX_BYTES)
        + (2 + SensorText::MAX_BYTES);
    assert_eq!(texts, 7224);
    assert_eq!(92 + texts, 7316);
    assert!(92 + texts <= MAX_BODY_BYTES, "{} bytes", 92 + texts);
    let samples = samples()?;
    for (kind, before) in [(MessageKind::OpenStream, 92), (MessageKind::SetOptions, 65)] {
        // The samples sit at every bound, so the encoded body is the sum.
        let body = encoded(sample(&samples, kind)?).len() - HEADER_BYTES;
        assert_eq!(body, before + texts, "{kind:?}");
        assert!(body <= MAX_BODY_BYTES, "{kind:?}: {body} bytes");
    }
    Ok(())
}

#[test]
fn the_bounds_themselves_are_accepted() -> Result {
    let samples = samples()?;
    // The samples sit at every bound: 64-byte names and ids, 8 cameras of 16
    // sizes with 32-byte sensor names, 2048 bytes of options with a 48-byte
    // preset name, a 1024-byte preset text and a 4096-byte sensor text, 8
    // slots with 16 descriptors, slot 7.
    for envelope in &samples {
        let kind = envelope.message().kind();
        decode(&encoded(envelope), dup_fds(envelope)?, kind.sender())?;
    }
    // A Message of every kind whose body is empty decodes from 16 bytes.
    for kind in [
        MessageKind::Ack,
        MessageKind::ListCameras,
        MessageKind::GetStatus,
        MessageKind::Start,
        MessageKind::Stop,
        MessageKind::Close,
    ] {
        let decoded = decode(&raw(kind, 1, &[]), vec![], kind.sender())?;
        assert!(matches!(
            decoded.message(),
            Message::Ack
                | Message::ListCameras
                | Message::GetStatus
                | Message::Start
                | Message::Stop
                | Message::Close
        ));
    }
    Ok(())
}
