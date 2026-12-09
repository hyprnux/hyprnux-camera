//! The node's SPA parameters (design §5, "Formats", "Sizes", "Frame rate",
//! "Metadata"): what the node offers (EnumFormat), what a consumer fixed
//! (Format), and the buffers and metadata the relay supplies (Buffers,
//! Meta). Pods are built as values and serialized by libspa; no PipeWire
//! remote is involved.

use std::io::Cursor;

use hyprnux_camera_stack_proto::{
    CameraInfo, Fraction, InvalidValue, Layout, LayoutKind, PixelFormat, Size,
};
use hyprnux_camera_stack_sensor::settings::MinSize;
use pipewire::spa;
use spa::param::format::{FormatProperties, MediaSubtype, MediaType};
use spa::param::format_utils::parse_format;
use spa::param::video::{VideoFormat, VideoInfoRaw};
use spa::param::ParamType;
use spa::pod::serialize::PodSerializer;
use spa::pod::{ChoiceValue, Object, Pod, Property, PropertyFlags, Value};
use spa::utils::{Choice, ChoiceEnum, ChoiceFlags, Id, Rectangle, SpaTypes};

/// The sizes the node offers: every size the camera offers from 320x240
/// up, its full image included (no upper bound), largest first;
/// the key `min-size` raises the lower bound ([`Offer::with_min_size`]).
/// The default is the smallest offered size of at least 1280x720 (never
/// the full image while a smaller one of 720p or more is offered).
const MIN_SIZE: (u16, u16) = (320, 240);
const DEFAULT_SIZE: (u16, u16) = (1280, 720);

/// DRM_FORMAT_MOD_LINEAR.
const MODIFIER_LINEAR: i64 = 0;

/// Output buffers PipeWire may ask for: 6 by default, min 2, max 8 (the
/// daemon's slot bound). 6 carries a consumer holding each buffer 3 frame
/// periods (up to 4 graph cycles with jitter), the buffer the daemon is
/// writing, and one free slot, so no frame goes back unqueued (test frame
/// r3, finding R3-F3: with 4, the relay gave such frames back unqueued).
pub(crate) const BUFFERS_DEFAULT: i32 = 6;
const BUFFERS_MIN: i32 = 2;
const BUFFERS_MAX: i32 = 8;

/// The default buffer count of announce `announce` of a buffer set: 6, then
/// 7 on each odd re-announce, so every re-announce differs from the pod in
/// force (an identical one renegotiates nothing: test frame r8, T12s).
pub(crate) fn default_buffers(announce: u32) -> i32 {
    if announce % 2 == 1 {
        BUFFERS_DEFAULT + 1
    } else {
        BUFFERS_DEFAULT
    }
}

/// How consumers get the ring's pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DataKind {
    /// The udmabuf, modifier LINEAR, also mappable.
    DmaBuf,
    /// The memfd.
    MemFd,
}

impl DataKind {
    /// The spa_data type.
    pub fn spa_type(self) -> u32 {
        match self {
            Self::DmaBuf => spa::sys::SPA_DATA_DmaBuf,
            Self::MemFd => spa::sys::SPA_DATA_MemFd,
        }
    }

    /// The ring's layout for these consumers: packed for MemFd, whose
    /// readers (libwebrtc in Chromium and Firefox) take the first block as
    /// the whole frame, so that one block holds every format (test frame
    /// r5, finding 1: Chromium crashed on I420, whose linear V plane starts
    /// at a page); the stack's linear DMA layout for DmaBuf.
    pub fn layout_kind(self) -> LayoutKind {
        match self {
            Self::DmaBuf => LayoutKind::Linear,
            Self::MemFd => LayoutKind::Packed,
        }
    }
}

/// A parameter could not be built or a fixed format was refused.
#[derive(Debug, thiserror::Error)]
pub enum ParamError {
    /// libspa could not serialize a pod (a bug: every value is fixed-size).
    #[error("pod serialization failed: {0}")]
    Serialize(String),
    /// The Format is not raw video.
    #[error("not raw video")]
    NotRawVideo,
    /// libspa could not read the Format.
    #[error("unreadable format: {0}")]
    Unreadable(String),
    /// A pixel format the node did not offer.
    #[error("format {0} not offered")]
    Format(u32),
    /// A size the node did not offer.
    #[error("size {0}x{1} not offered")]
    Size(u32, u32),
    /// A frame rate outside the offered range.
    #[error("frame rate {0}/{1} not offered")]
    Rate(u32, u32),
    /// A DmaBuf modifier other than LINEAR, or DmaBuf without udmabuf.
    #[error("modifier {0:#x} not offered")]
    Modifier(u64),
    /// The layout of the fixed format does not fit a slot.
    #[error(transparent)]
    Layout(#[from] InvalidValue),
}

/// What the node offers for one camera: its formats, its sizes from the
/// node's floor up, its rate range, and DmaBuf when the relay has udmabuf.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Offer {
    formats: Vec<PixelFormat>,
    sizes: Vec<Size>,
    default_size: Size,
    min_rate: Fraction,
    max_rate: Fraction,
    dmabuf: bool,
    /// The `min-size` the sizes were cut to: `Off` when none was asked, or
    /// when the one asked left no size (every fitting size is then kept).
    min_size: MinSize,
}

impl Offer {
    /// The offer for `camera`, or `None` when no size or format fits. The
    /// node always passes its minimum through [`Offer::with_min_size`].
    #[cfg(test)]
    pub fn new(camera: &CameraInfo, dmabuf: bool) -> Option<Self> {
        Self::with_min_size(camera, dmabuf, MinSize::Off)
    }

    /// [`Offer::new`] without the sizes under `min` (the key `min-size`,
    /// PARITY.md A.21). A minimum that leaves no size of the camera is not
    /// applied ([`Offer::min_size`] then says `Off`): the node still
    /// offers the camera.
    pub fn with_min_size(camera: &CameraInfo, dmabuf: bool, min: MinSize) -> Option<Self> {
        let formats: Vec<_> = PixelFormat::ALL
            .into_iter()
            .filter(|format| camera.formats.contains(*format))
            .collect();
        let fits = |size: &&Size| size.width() >= MIN_SIZE.0 && size.height() >= MIN_SIZE.1;
        let mut sizes: Vec<Size> = camera
            .sizes
            .as_slice()
            .iter()
            .filter(fits)
            .copied()
            .collect();
        // Largest first: the camera's full image leads the choices (a
        // stable sort keeps the camera's order between equal areas).
        sizes.sort_by_key(|size| {
            std::cmp::Reverse(u32::from(size.width()) * u32::from(size.height()))
        });
        let above = |size: &Size| min.admits(u32::from(size.width()), u32::from(size.height()));
        let min_size = if sizes.iter().any(above) {
            sizes.retain(above);
            min
        } else {
            MinSize::Off
        };
        // The smallest size from 1280x720 up; with none, the largest.
        let default_size = sizes
            .iter()
            .filter(|size| size.width() >= DEFAULT_SIZE.0 && size.height() >= DEFAULT_SIZE.1)
            .min_by_key(|size| u32::from(size.width()) * u32::from(size.height()))
            .or(sizes.first())
            .copied()?;
        if formats.is_empty() {
            return None;
        }
        Some(Self {
            formats,
            sizes,
            default_size,
            min_rate: camera.rates.min(),
            max_rate: camera.rates.max(),
            dmabuf,
            min_size,
        })
    }

    /// The `min-size` the sizes were cut to ([`Offer::with_min_size`]).
    pub fn min_size(&self) -> MinSize {
        self.min_size
    }

    /// The sizes offered, the default one first (the size a consumer that
    /// states none gets), then the others largest first, the camera's full
    /// image leading them.
    pub fn sizes(&self) -> impl Iterator<Item = Size> + '_ {
        let others = self.sizes.iter().filter(|size| **size != self.default_size);
        std::iter::once(self.default_size).chain(others.copied())
    }

    /// The EnumFormat pods, in preference order: per format, per size (the
    /// default size first, then the others largest first), DmaBuf with
    /// modifier LINEAR (when udmabuf is there), then MemFd on the same
    /// pages; per data kind, the rates of [`Offer::rates`].
    ///
    /// Each pod has one fixed size, as a V4L2 node enumerates them: the
    /// camera capture of Chromium and Firefox (libwebrtc) found no format
    /// in pods whose size was a choice (test frame r3, finding R3-F4).
    pub fn enum_formats(&self) -> Result<Vec<Vec<u8>>, ParamError> {
        let kinds: &[DataKind] = if self.dmabuf {
            &[DataKind::DmaBuf, DataKind::MemFd]
        } else {
            &[DataKind::MemFd]
        };
        let sizes: Vec<Size> = self.sizes().collect();
        let rates = self.rates();
        let mut pods = Vec::new();
        for format in &self.formats {
            for size in &sizes {
                for kind in kinds {
                    for rate in &rates {
                        pods.push(serialize(&self.enum_format(*format, *size, *kind, *rate))?);
                    }
                }
            }
        }
        Ok(pods)
    }

    /// The EnumFormat pods of announce `announce` of the buffer set (0 when
    /// the node is published): [`Offer::enum_formats`], led on each odd
    /// announce by one more pod, the format in force (`fixed`) with its rate
    /// fixed. Every re-announce therefore differs from the list in force,
    /// which makes PipeWire negotiate the node's links again (a Buffers
    /// change alone renegotiated nothing: test frame r9, T12s), and the
    /// lead pod is the format each follower already accepted, so the links
    /// fix the same format again.
    pub fn enum_formats_for(
        &self,
        fixed: Option<&Fixed>,
        announce: u32,
    ) -> Result<Vec<Vec<u8>>, ParamError> {
        let mut pods = self.enum_formats()?;
        if let Some(fixed) = fixed.filter(|_| announce % 2 == 1) {
            let layout = &fixed.layout;
            let lead = self.enum_format(
                layout.format(),
                layout.size(),
                fixed.data,
                Rate::Fixed(fixed.rate),
            );
            pods.insert(0, serialize(&lead)?);
        }
        Ok(pods)
    }

    /// The rates each format and size is offered at: the top rate fixed
    /// first (the default), then its whole-number floor fixed when that
    /// differs (200/7 gives 28/1), then the whole range for any other rate.
    ///
    /// libwebrtc (Chromium and Firefox) reads a rate range as its minimum,
    /// so it captured at 1 fps (test frame r4, finding F1); it reads a fixed
    /// rate as whole frames per second and asks for that rate, which the
    /// whole-number pod matches. pipewiresrc and pw_stream consumers
    /// intersect the range as before.
    fn rates(&self) -> Vec<Rate> {
        let mut rates = vec![Rate::Fixed(self.max_rate)];
        let floor = Fraction::new(self.max_rate.num() / self.max_rate.den(), 1).ok();
        if let Some(floor) = floor.filter(|floor| {
            floor.cmp_value(self.max_rate).is_ne() && floor.cmp_value(self.min_rate).is_ge()
        }) {
            rates.push(Rate::Fixed(floor));
        }
        if self.min_rate.cmp_value(self.max_rate).is_lt() {
            rates.push(Rate::Range);
        }
        rates
    }

    fn enum_format(&self, format: PixelFormat, size: Size, kind: DataKind, rate: Rate) -> Value {
        let mut properties = vec![
            id_property(
                FormatProperties::MediaType.as_raw(),
                MediaType::Video.as_raw(),
            ),
            id_property(
                FormatProperties::MediaSubtype.as_raw(),
                MediaSubtype::Raw.as_raw(),
            ),
            id_property(
                FormatProperties::VideoFormat.as_raw(),
                video_format(format).as_raw(),
            ),
        ];
        if kind == DataKind::DmaBuf {
            // One fixed modifier: MANDATORY makes a consumer without DmaBuf
            // support skip this pod for the MemFd one after it.
            properties.push(Property {
                key: FormatProperties::VideoModifier.as_raw(),
                flags: PropertyFlags::MANDATORY,
                value: Value::Long(MODIFIER_LINEAR),
            });
        }
        properties.push(Property::new(
            FormatProperties::VideoSize.as_raw(),
            Value::Rectangle(rectangle(size)),
        ));
        let framerate = match rate {
            Rate::Fixed(rate) => Value::Fraction(spa_fraction(rate)),
            Rate::Range => Value::Choice(ChoiceValue::Fraction(Choice(
                ChoiceFlags::empty(),
                ChoiceEnum::Range {
                    default: spa_fraction(self.max_rate),
                    min: spa_fraction(self.min_rate),
                    max: spa_fraction(self.max_rate),
                },
            ))),
        };
        properties.push(Property::new(
            FormatProperties::VideoFramerate.as_raw(),
            framerate,
        ));
        Value::Object(Object {
            type_: SpaTypes::ObjectParamFormat.as_raw(),
            id: ParamType::EnumFormat.as_raw(),
            properties,
        })
    }

    /// The format a consumer fixed, checked against this offer.
    pub fn fixed(&self, pod: &Pod) -> Result<Fixed, ParamError> {
        let (media, subtype) =
            parse_format(pod).map_err(|error| ParamError::Unreadable(error.to_string()))?;
        if media != MediaType::Video || subtype != MediaSubtype::Raw {
            return Err(ParamError::NotRawVideo);
        }
        let mut info = VideoInfoRaw::new();
        info.parse(pod)
            .map_err(|error| ParamError::Unreadable(error.to_string()))?;
        let raw = info.format().as_raw();
        let format = self
            .formats
            .iter()
            .copied()
            .find(|format| video_format(*format).as_raw() == raw)
            .ok_or(ParamError::Format(raw))?;
        let spa_size = info.size();
        let size = self
            .sizes
            .iter()
            .copied()
            .find(|size| rectangle(*size) == spa_size)
            .ok_or(ParamError::Size(spa_size.width, spa_size.height))?;
        let spa_rate = info.framerate();
        let rate = Fraction::new(spa_rate.num, spa_rate.denom)
            .ok()
            .filter(|rate| {
                rate.cmp_value(self.min_rate).is_ge() && rate.cmp_value(self.max_rate).is_le()
            })
            .ok_or(ParamError::Rate(spa_rate.num, spa_rate.denom))?;
        let data = if info.flags().bits() & spa::sys::SPA_VIDEO_FLAG_MODIFIER == 0 {
            DataKind::MemFd
        } else if self.dmabuf && info.modifier() == MODIFIER_LINEAR as u64 {
            DataKind::DmaBuf
        } else {
            return Err(ParamError::Modifier(info.modifier()));
        };
        Ok(Fixed {
            layout: Layout::of_kind(format, size, data.layout_kind())?,
            rate,
            data,
        })
    }
}

/// The key `min-size` between the files and the node (PARITY.md A.21): a
/// change publishes the node again when no consumer holds a format, else
/// right after the last one leaves; never while a stream runs, whose size
/// stays.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MinSizeState {
    /// The value of the published node.
    in_force: MinSize,
    /// The files' value, last read.
    wanted: MinSize,
}

impl MinSizeState {
    /// The files read again: `wanted` is their value, `busy` says a
    /// consumer holds a format. True when the node must be published again
    /// now; a change while busy waits for [`MinSizeState::idle`].
    pub fn read(&mut self, wanted: MinSize, busy: bool) -> bool {
        self.wanted = wanted;
        !busy && self.waiting()
    }

    /// The last consumer left: true when a change waits, and the node must
    /// be published again now.
    pub fn idle(&self) -> bool {
        self.waiting()
    }

    /// A change of the files is not on the node yet.
    pub fn waiting(&self) -> bool {
        self.wanted != self.in_force
    }

    /// The node is published with the files' value `now`, read at that
    /// moment: it is in force.
    pub fn publish(&mut self, now: MinSize) -> MinSize {
        self.wanted = now;
        self.in_force = now;
        now
    }
}

/// The frame rate of one EnumFormat pod.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rate {
    /// One fixed rate.
    Fixed(Fraction),
    /// The offer's whole range, the top rate by default.
    Range,
}

/// A format a consumer fixed: the ring's layout, the rate, the data type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fixed {
    /// Format, size and the layout consumers read every ring buffer in
    /// ([`DataKind::layout_kind`]); the daemon writes
    /// [`Fixed::ring_layout`].
    pub layout: Layout,
    /// The fixed frame rate: the daemon runs the sensor at it (§5: a lower
    /// rate means a longer VBLANK, not decimation).
    pub rate: Fraction,
    /// Which descriptor goes in each spa_data.
    pub data: DataKind,
}

impl Fixed {
    /// The layout the daemon writes into the ring, which the flow asks and
    /// every ring buffer is allocated for: the linear layout, the only one
    /// the real camera's ISP writes. For DmaBuf it is
    /// [`Fixed::layout`]; for MemFd it is too where the packed layout is the
    /// linear one, and elsewhere the relay moves each frame in place to
    /// [`Fixed::layout`] before queueing it ([`crate::ring::SlotMemory::repack`]).
    pub fn ring_layout(&self) -> Layout {
        match self.data {
            DataKind::DmaBuf => self.layout,
            DataKind::MemFd => {
                let (format, size) = (self.layout.format(), self.layout.size());
                Layout::of_kind(format, size, LayoutKind::Linear).unwrap_or(self.layout)
            }
        }
    }

    /// The spa_data blocks of each buffer. MemFd with a packed layout (every
    /// MemFd ring since r5, [`DataKind::layout_kind`]): one block holding
    /// the whole frame, as a V4L2 node gives it; libwebrtc
    /// (Chromium and Firefox) reads only the first block as the frame, and
    /// refused or crashed on the luma plane alone (test frame r4, finding
    /// F2). Otherwise one block per plane, each chunk at its plane's
    /// offset: one block cannot place a plane after padding, and DmaBuf
    /// consumers (pipewiresrc's DMA_DRM path) read the planes this way.
    pub fn blocks(&self) -> usize {
        match (self.data, self.layout.packed_size()) {
            (DataKind::MemFd, Some(_)) => 1,
            _ => self.layout.planes().len(),
        }
    }

    /// The Buffers pod of announce `announce` of the buffer set: 2 to 8
    /// buffers ([`default_buffers`] by default: 6 on the first announce),
    /// [`Fixed::blocks`] blocks, the layout's buffer size and first stride,
    /// this data type only.
    pub fn buffers_for(&self, announce: u32) -> Result<Vec<u8>, ParamError> {
        let default = default_buffers(announce);
        let int = |value: u32| Value::Int(i32::try_from(value).unwrap_or(i32::MAX));
        let planes = self.layout.planes();
        let blocks = u32::try_from(self.blocks()).unwrap_or(u32::MAX);
        let stride = planes.first().map_or(0, |plane| plane.stride);
        let data_type = 1i32 << self.data.spa_type();
        serialize(&Value::Object(Object {
            type_: SpaTypes::ObjectParamBuffers.as_raw(),
            id: ParamType::Buffers.as_raw(),
            properties: vec![
                Property::new(
                    spa::sys::SPA_PARAM_BUFFERS_buffers,
                    Value::Choice(ChoiceValue::Int(Choice(
                        ChoiceFlags::empty(),
                        ChoiceEnum::Range {
                            default,
                            min: BUFFERS_MIN,
                            max: BUFFERS_MAX,
                        },
                    ))),
                ),
                Property::new(spa::sys::SPA_PARAM_BUFFERS_blocks, int(blocks)),
                Property::new(
                    spa::sys::SPA_PARAM_BUFFERS_size,
                    int(self.layout.buffer_size()),
                ),
                Property::new(spa::sys::SPA_PARAM_BUFFERS_stride, int(stride)),
                Property::new(
                    spa::sys::SPA_PARAM_BUFFERS_dataType,
                    Value::Choice(ChoiceValue::Int(Choice(
                        ChoiceFlags::empty(),
                        ChoiceEnum::Flags {
                            default: data_type,
                            flags: vec![data_type],
                        },
                    ))),
                ),
            ],
        }))
    }
}

/// The Meta pod: a spa_meta_header on every buffer (pts, seq, flags).
pub fn meta_header() -> Result<Vec<u8>, ParamError> {
    let size = std::mem::size_of::<spa::sys::spa_meta_header>();
    serialize(&Value::Object(Object {
        type_: SpaTypes::ObjectParamMeta.as_raw(),
        id: ParamType::Meta.as_raw(),
        properties: vec![
            id_property(spa::sys::SPA_PARAM_META_type, spa::sys::SPA_META_Header),
            Property::new(
                spa::sys::SPA_PARAM_META_size,
                Value::Int(i32::try_from(size).unwrap_or(i32::MAX)),
            ),
        ],
    }))
}

fn serialize(value: &Value) -> Result<Vec<u8>, ParamError> {
    PodSerializer::serialize(Cursor::new(Vec::new()), value)
        .map(|(cursor, _)| cursor.into_inner())
        .map_err(|error| ParamError::Serialize(format!("{error:?}")))
}

fn id_property(key: u32, id: u32) -> Property {
    Property::new(key, Value::Id(Id(id)))
}

fn rectangle(size: Size) -> Rectangle {
    Rectangle {
        width: u32::from(size.width()),
        height: u32::from(size.height()),
    }
}

fn spa_fraction(rate: Fraction) -> spa::utils::Fraction {
    spa::utils::Fraction {
        num: rate.num(),
        denom: rate.den(),
    }
}

/// The SPA name of a stack format (byte order, as both sides define it).
pub fn video_format(format: PixelFormat) -> VideoFormat {
    match format {
        PixelFormat::Nv12 => VideoFormat::NV12,
        PixelFormat::I420 => VideoFormat::I420,
        PixelFormat::Yuy2 => VideoFormat::YUY2,
        PixelFormat::Bgra => VideoFormat::BGRA,
        PixelFormat::P010 => VideoFormat::P010_10LE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_proto::testing::virtual_camera;
    use hyprnux_camera_stack_proto::{
        CameraKind, FormatSet, FrameRateRange, Location, SizeList, StrideAlign,
    };
    use spa::pod::deserialize::PodDeserializer;

    fn camera() -> CameraInfo {
        let mut camera = virtual_camera().unwrap();
        camera.formats = FormatSet::of(&PixelFormat::ALL).unwrap();
        camera
    }

    fn read_back(bytes: &[u8]) -> Value {
        let (rest, value) = PodDeserializer::deserialize_any_from(bytes).unwrap();
        assert!(rest.is_empty());
        value
    }

    fn properties(value: &Value) -> &[Property] {
        match value {
            Value::Object(object) => &object.properties,
            other => panic!("not an object: {other:?}"),
        }
    }

    fn property(value: &Value, key: u32) -> Option<&Property> {
        properties(value)
            .iter()
            .find(|property| property.key == key)
    }

    /// A consumer's fixation of one EnumFormat: every choice replaced by
    /// one value, as PipeWire's negotiation leaves it.
    fn fixation(format: PixelFormat, size: (u32, u32), rate: (u32, u32), dmabuf: bool) -> Vec<u8> {
        let mut properties = vec![
            id_property(
                FormatProperties::MediaType.as_raw(),
                MediaType::Video.as_raw(),
            ),
            id_property(
                FormatProperties::MediaSubtype.as_raw(),
                MediaSubtype::Raw.as_raw(),
            ),
            id_property(
                FormatProperties::VideoFormat.as_raw(),
                video_format(format).as_raw(),
            ),
            Property::new(
                FormatProperties::VideoSize.as_raw(),
                Value::Rectangle(Rectangle {
                    width: size.0,
                    height: size.1,
                }),
            ),
            Property::new(
                FormatProperties::VideoFramerate.as_raw(),
                Value::Fraction(spa::utils::Fraction {
                    num: rate.0,
                    denom: rate.1,
                }),
            ),
        ];
        if dmabuf {
            properties.push(Property {
                key: FormatProperties::VideoModifier.as_raw(),
                flags: PropertyFlags::MANDATORY,
                value: Value::Long(MODIFIER_LINEAR),
            });
        }
        serialize(&Value::Object(Object {
            type_: SpaTypes::ObjectParamFormat.as_raw(),
            id: ParamType::Format.as_raw(),
            properties,
        }))
        .unwrap()
    }

    fn fixed(offer: &Offer, bytes: &[u8]) -> Result<Fixed, ParamError> {
        offer.fixed(Pod::from_bytes(bytes).unwrap())
    }

    /// The virtual camera's 10 sizes, all from the node's floor up, 1280x720
    /// by default, 1/1 to 200/7; a camera's sizes above 1080p are offered,
    /// largest first after the default; a camera with nothing
    /// from the floor up gets no offer.
    #[test]
    fn the_offer_keeps_every_size_from_the_floor_up() {
        let offer = Offer::new(&camera(), true).unwrap();
        assert_eq!(offer.formats, PixelFormat::ALL);
        assert_eq!(offer.sizes.len(), 10);
        assert_eq!(offer.sizes[0], Size::new(1920, 1080).unwrap());
        assert_eq!(offer.sizes[6], Size::new(854, 480).unwrap());
        assert_eq!(offer.sizes[9], Size::new(320, 240).unwrap());
        assert_eq!(offer.default_size, Size::new(1280, 720).unwrap());
        assert_eq!(offer.max_rate, Fraction::new(200, 7).unwrap());

        // The OV08X40's list as the daemon gives it, in any order: the
        // default first, then its full image and the others largest first.
        let size = |(w, h)| Size::new(w, h).unwrap();
        let mut big = camera();
        big.sizes = SizeList::new(
            [
                (1920, 1080),
                (1280, 720),
                (3840, 2160),
                (640, 480),
                (3852, 2176),
            ]
            .map(size)
            .to_vec(),
        )
        .unwrap();
        let offer = Offer::new(&big, true).unwrap();
        let order: Vec<(u16, u16)> = offer.sizes().map(|s| (s.width(), s.height())).collect();
        assert_eq!(
            order,
            [
                (1280, 720),
                (3852, 2176),
                (3840, 2160),
                (1920, 1080),
                (640, 480)
            ]
        );
        // A consumer that asks for the full image gets it, either way; its
        // ring slot is the linear NV12 frame, 12 742 656 bytes.
        for dmabuf in [true, false] {
            let full = fixed(
                &offer,
                &fixation(PixelFormat::Nv12, (3852, 2176), (200, 7), dmabuf),
            )
            .unwrap();
            assert_eq!(full.layout.size(), size((3852, 2176)));
            assert_eq!(full.ring_layout().buffer_size(), 12_742_656);
        }
        // Above 1080p alone: offered, the smaller the default.
        big.sizes = SizeList::new(vec![size((3840, 2160)), size((3852, 2176))]).unwrap();
        let offer = Offer::new(&big, true).unwrap();
        assert_eq!(offer.default_size, size((3840, 2160)));
        assert_eq!(offer.sizes().count(), 2);
        // Nothing from the floor up: no offer.
        let mut tiny = camera();
        tiny.sizes = SizeList::new(vec![size((160, 120))]).unwrap();
        assert!(Offer::new(&tiny, true).is_none());
        // No 1280x720: the largest fitting size leads.
        let mut small = camera();
        small.sizes = SizeList::new(vec![Size::new(640, 480).unwrap()]).unwrap();
        let offer = Offer::new(&small, false).unwrap();
        assert_eq!(offer.default_size, Size::new(640, 480).unwrap());
    }

    /// The full image's ring at every buffer count PipeWire may
    /// ask (2 to 8, 6 by default): each slot holds the linear layout the
    /// daemon writes, within `Layout::MAX_SLOT_BYTES`; the bytes printed.
    #[test]
    fn the_full_image_ring_fits() {
        let count = |n: i32| u64::try_from(n).unwrap();
        for (w, h) in [(3852, 2176), (3840, 2160)] {
            for format in PixelFormat::ALL {
                let size = Size::new(w, h).unwrap();
                let slot = Layout::of_kind(format, size, LayoutKind::Linear).unwrap();
                let bytes = u64::from(slot.buffer_size());
                assert!(
                    bytes <= u64::from(Layout::MAX_SLOT_BYTES),
                    "{format:?} {w}x{h}"
                );
                eprintln!(
                    "ring {w}x{h} {format:?}: {bytes} bytes a slot, {} with {BUFFERS_DEFAULT} \
                     buffers, {} with {BUFFERS_MAX}",
                    bytes * count(BUFFERS_DEFAULT),
                    bytes * count(BUFFERS_MAX)
                );
            }
        }
        let full = Size::new(3852, 2176).unwrap();
        let nv12 = Layout::of_kind(PixelFormat::Nv12, full, LayoutKind::Linear).unwrap();
        assert_eq!(nv12.buffer_size(), 12_742_656);
    }

    /// `min-size` drops the smaller sizes; 1280x720 still leads when it is
    /// kept, else the largest kept size; a minimum above every size is not
    /// applied; `off` is the offer of today.
    #[test]
    fn min_size_drops_the_smaller_sizes() {
        let min = |word| MinSize::from_word(word).unwrap();
        let all = Offer::new(&camera(), true).unwrap();
        assert_eq!(
            Offer::with_min_size(&camera(), true, MinSize::Off).as_ref(),
            Some(&all)
        );
        assert_eq!(all.min_size(), MinSize::Off);
        for (word, kept, lead) in [
            ("1280x720", 4, (1280, 720)),
            ("1920x1080", 1, (1920, 1080)),
            ("854x480", 7, (1280, 720)),
            ("320x240", 10, (1280, 720)),
        ] {
            let offer = Offer::with_min_size(&camera(), true, min(word)).unwrap();
            assert_eq!(offer.min_size(), min(word), "{word}");
            let sizes: Vec<Size> = offer.sizes().collect();
            assert_eq!(sizes.len(), kept, "{word}: {sizes:?}");
            assert_eq!((sizes[0].width(), sizes[0].height()), lead, "{word}");
            for size in &sizes {
                assert!(
                    min(word).admits(u32::from(size.width()), u32::from(size.height())),
                    "{word}: {size:?}"
                );
            }
            // No pod of a smaller size, and a fixation of one is refused.
            assert_eq!(
                offer.enum_formats().unwrap().len(),
                kept * 2 * offer.rates().len() * PixelFormat::ALL.len()
            );
            if word != "320x240" {
                assert!(matches!(
                    fixed(
                        &offer,
                        &fixation(PixelFormat::Nv12, (320, 240), (15, 1), false)
                    ),
                    Err(ParamError::Size(320, 240))
                ));
            }
        }
        // A camera whose sizes are all under the minimum: offered whole.
        let mut small = camera();
        small.sizes = SizeList::new(vec![
            Size::new(640, 480).unwrap(),
            Size::new(320, 240).unwrap(),
        ])
        .unwrap();
        let offer = Offer::with_min_size(&small, false, min("1280x720")).unwrap();
        assert_eq!(offer.min_size(), MinSize::Off);
        assert_eq!(offer.sizes().count(), 2);
    }

    /// `with_min_size` on the 12 sizes the daemon lists for the
    /// OV08X40, as a literal list. With the default `min-size`, 1280x720,
    /// the six sizes under it are hidden: 1280x720 leads, then the full
    /// image and the others largest first; with `off`, all 12 are offered.
    /// The count of pods is sizes x data kinds x rates x formats.
    ///
    /// The link between this list and `OFFERED_SIZES` of the isp crate is
    /// NOT checked here (the relay does not depend on isp): only the test
    /// of the daemon's `served.rs` ties the daemon's list to that constant,
    /// so a change of the daemon's offer must change this list by hand.
    #[test]
    fn min_size_on_the_twelve_sizes_of_the_ov08x40() {
        const TWELVE: [(u16, u16); 12] = [
            (3852, 2176),
            (3840, 2160),
            (1920, 1080),
            (1440, 1080),
            (1280, 960),
            (1280, 720),
            (1024, 768),
            (960, 540),
            (854, 480),
            (640, 480),
            (640, 360),
            (320, 240),
        ];
        // Given smallest first, so the sort by area of `with_min_size` is
        // exercised; the expected orders below are written largest first.
        let mut ov08x40 = camera();
        ov08x40.sizes = SizeList::new(
            TWELVE
                .iter()
                .rev()
                .map(|&(w, h)| Size::new(w, h).unwrap())
                .collect(),
        )
        .unwrap();
        let order = |offer: &Offer| -> Vec<(u16, u16)> {
            offer.sizes().map(|s| (s.width(), s.height())).collect()
        };

        let default = Offer::with_min_size(&ov08x40, true, MinSize::DEFAULT).unwrap();
        assert_eq!(default.min_size(), MinSize::DEFAULT);
        assert_eq!(
            order(&default),
            [
                (1280, 720),
                (3852, 2176),
                (3840, 2160),
                (1920, 1080),
                (1440, 1080),
                (1280, 960)
            ]
        );

        let off = Offer::with_min_size(&ov08x40, true, MinSize::Off).unwrap();
        assert_eq!(off.min_size(), MinSize::Off);
        let mut want = vec![(1280, 720)];
        want.extend(TWELVE.into_iter().filter(|size| *size != (1280, 720)));
        assert_eq!(order(&off), want);
        assert_eq!(want.len(), 12);

        // DmaBuf and MemFd per size; 3 rates (200/7, 28/1, the range).
        for (offer, kept) in [(&default, 6), (&off, 12)] {
            assert_eq!(offer.rates().len(), 3);
            assert_eq!(
                offer.enum_formats().unwrap().len(),
                kept * 2 * offer.rates().len() * PixelFormat::ALL.len()
            );
        }
        assert_eq!(default.enum_formats().unwrap().len(), 180);
        assert_eq!(off.enum_formats().unwrap().len(), 360);
    }

    /// A change of `min-size` publishes the node again at once when no
    /// consumer holds a format; while one does, it waits for the last one
    /// to leave, and never republishes during the stream.
    #[test]
    fn min_size_waits_for_the_stream_to_close() {
        let hd = MinSize::from_word("1280x720").unwrap();
        let mut state = MinSizeState::default();
        assert_eq!(state.publish(MinSize::Off), MinSize::Off);
        // The same value: nothing to do, busy or not.
        assert!(!state.read(MinSize::Off, false));
        assert!(!state.read(MinSize::Off, true));
        assert!(!state.idle());
        // Idle: at once.
        assert!(state.read(hd, false));
        assert_eq!(state.publish(hd), hd);
        assert!(!state.idle());
        // Busy: waits, then goes when the consumer leaves.
        assert!(!state.read(MinSize::Off, true));
        assert!(state.waiting());
        assert!(state.idle());
        assert_eq!(state.publish(MinSize::Off), MinSize::Off);
        assert!(!state.idle());
        // Changed back before the stream closed: nothing to publish.
        assert!(!state.read(hd, true));
        assert!(!state.read(MinSize::Off, true));
        assert!(!state.idle());
        // A publication reads the files anew: their value of that moment
        // goes in force, even with no watch.
        assert_eq!(state.publish(hd), hd);
        assert!(!state.waiting());
    }

    /// The rates per pod: the top rate fixed, its whole-number floor fixed
    /// when it differs, then the range (F1: libwebrtc reads a range as its
    /// minimum and asks whole rates).
    #[test]
    fn rates_lead_with_fixed_values() {
        let fraction = |num, den| Fraction::new(num, den).unwrap();
        let offer = Offer::new(&camera(), true).unwrap();
        assert_eq!(
            offer.rates(),
            [
                Rate::Fixed(fraction(200, 7)),
                Rate::Fixed(fraction(28, 1)),
                Rate::Range
            ]
        );
        // A whole top rate is offered once.
        let mut whole = camera();
        whole.rates = FrameRateRange::new(fraction(1, 1), fraction(30, 1)).unwrap();
        let offer = Offer::new(&whole, true).unwrap();
        assert_eq!(offer.rates(), [Rate::Fixed(fraction(30, 1)), Rate::Range]);
        // A floor under the minimum is not offered.
        let mut narrow = camera();
        narrow.rates = FrameRateRange::new(fraction(57, 2), fraction(200, 7)).unwrap();
        let offer = Offer::new(&narrow, true).unwrap();
        assert_eq!(offer.rates(), [Rate::Fixed(fraction(200, 7)), Rate::Range]);
        // Every fixed rate is one the fixation check accepts.
        let offer = Offer::new(&camera(), false).unwrap();
        for rate in offer.rates() {
            if let Rate::Fixed(rate) = rate {
                let bytes = fixation(
                    PixelFormat::Nv12,
                    (1280, 720),
                    (rate.num(), rate.den()),
                    false,
                );
                assert_eq!(fixed(&offer, &bytes).unwrap().rate, rate);
            }
        }
    }

    /// Every EnumFormat pod reads back through libspa's parser to the value
    /// it was built from, serializes to the same bytes again, and builds the
    /// same bytes twice: per format, per size (1280x720 first, then the
    /// ladder), DmaBuf LINEAR (mandatory) then MemFd, then per rate (200/7
    /// fixed, 28/1 fixed, the range). Every size is fixed, never a choice
    /// (R3-F4).
    #[test]
    fn enum_formats_read_back_byte_stable() {
        let offer = Offer::new(&camera(), true).unwrap();
        let pods = offer.enum_formats().unwrap();
        let sizes = offer.sizes.len();
        assert_eq!(sizes, 10);
        let rates = offer.rates();
        let per_size = 2 * rates.len();
        assert_eq!(per_size, 6);
        assert_eq!(pods.len(), per_size * sizes * PixelFormat::ALL.len());
        assert_eq!(pods, offer.enum_formats().unwrap());
        let mut order = vec![offer.default_size];
        order.extend(offer.sizes.iter().filter(|s| **s != offer.default_size));
        assert_eq!(order.len(), sizes);
        for (index, bytes) in pods.iter().enumerate() {
            let format = PixelFormat::ALL[index / (per_size * sizes)];
            let size = order[(index / per_size) % sizes];
            let dmabuf = (index / rates.len()).is_multiple_of(2);
            let rate = rates[index % rates.len()];
            let kind = if dmabuf {
                DataKind::DmaBuf
            } else {
                DataKind::MemFd
            };
            let value = read_back(bytes);
            assert_eq!(value, offer.enum_format(format, size, kind, rate));
            assert_eq!(&serialize(&value).unwrap(), bytes);
            assert!(Pod::from_bytes(bytes).unwrap().is_object());
            let modifier = property(&value, FormatProperties::VideoModifier.as_raw());
            assert_eq!(modifier.is_some(), dmabuf);
            if let Some(modifier) = modifier {
                assert_eq!(modifier.value, Value::Long(0));
                assert!(modifier.flags.contains(PropertyFlags::MANDATORY));
            }
            let fixed = property(&value, FormatProperties::VideoSize.as_raw()).unwrap();
            assert_eq!(fixed.value, Value::Rectangle(rectangle(size)));
            let framerate = property(&value, FormatProperties::VideoFramerate.as_raw()).unwrap();
            match rate {
                Rate::Fixed(rate) => {
                    assert_eq!(framerate.value, Value::Fraction(spa_fraction(rate)));
                }
                Rate::Range => assert!(matches!(
                    framerate.value,
                    Value::Choice(ChoiceValue::Fraction(Choice(_, ChoiceEnum::Range { .. })))
                )),
            }
        }
        assert_eq!(
            (order[0].width(), order[0].height()),
            (1280, 720),
            "the default size leads"
        );
        // The first pod: NV12, 1280x720, DmaBuf, 200/7 fixed.
        let first = read_back(&pods[0]);
        assert_eq!(
            property(&first, FormatProperties::VideoFramerate.as_raw()).map(|p| p.value.clone()),
            Some(Value::Fraction(spa::utils::Fraction { num: 200, denom: 7 }))
        );
        // Without udmabuf: MemFd only, no modifier anywhere.
        let memfd = Offer::new(&camera(), false)
            .unwrap()
            .enum_formats()
            .unwrap();
        assert_eq!(memfd.len(), rates.len() * sizes * PixelFormat::ALL.len());
        for bytes in &memfd {
            let value = read_back(bytes);
            assert!(property(&value, FormatProperties::VideoModifier.as_raw()).is_none());
        }
    }

    /// A consumer's fixation, parsed by libspa's own video parser, gives
    /// back the format, size, rate and data type, for every format.
    #[test]
    fn fixed_formats_parse_for_every_format_and_kind() {
        let offer = Offer::new(&camera(), true).unwrap();
        for format in PixelFormat::ALL {
            for dmabuf in [true, false] {
                let bytes = fixation(format, (1280, 720), (200, 7), dmabuf);
                let fixed = fixed(&offer, &bytes).unwrap();
                assert_eq!(fixed.layout.format(), format);
                assert_eq!(fixed.layout.size(), Size::new(1280, 720).unwrap());
                assert_eq!(fixed.rate, Fraction::new(200, 7).unwrap());
                let kind = if dmabuf {
                    DataKind::DmaBuf
                } else {
                    DataKind::MemFd
                };
                assert_eq!(fixed.data, kind);
                // r5 finding 1: MemFd rings are packed, one block for every
                // format (I420 included); DmaBuf rings stay linear.
                let size = Size::new(1280, 720).unwrap();
                let layout = Layout::of_kind(format, size, kind.layout_kind()).unwrap();
                assert_eq!(fixed.layout, layout);
                let blocks = if dmabuf { format.plane_count() } else { 1 };
                assert_eq!(fixed.blocks(), blocks, "{format:?} {kind:?}");
            }
        }
        let fixed = fixed(
            &offer,
            &fixation(PixelFormat::Nv12, (640, 480), (15, 1), false),
        )
        .unwrap();
        assert_eq!(fixed.layout.buffer_size(), 462_848);
        assert_eq!(fixed.rate, Fraction::new(15, 1).unwrap());
    }

    /// Fixations outside the offer are refused with the reason.
    #[test]
    fn fixations_outside_the_offer_are_refused() {
        let offer = Offer::new(&camera(), true).unwrap();
        let nv12 = PixelFormat::Nv12;
        assert!(matches!(
            fixed(&offer, &fixation(nv12, (3840, 2160), (30, 1), false)),
            Err(ParamError::Size(3840, 2160))
        ));
        assert!(matches!(
            fixed(&offer, &fixation(nv12, (1280, 720), (60, 1), false)),
            Err(ParamError::Rate(60, 1))
        ));
        assert!(matches!(
            fixed(&offer, &fixation(nv12, (1280, 720), (0, 1), false)),
            Err(ParamError::Rate(0, 1))
        ));
        // DmaBuf fixed while the relay has no udmabuf.
        let memfd = Offer::new(&camera(), false).unwrap();
        assert!(matches!(
            fixed(&memfd, &fixation(nv12, (1280, 720), (15, 1), true)),
            Err(ParamError::Modifier(0))
        ));
        // A format the camera does not have.
        let mut nv12_only = camera();
        nv12_only.formats = FormatSet::of(&[nv12]).unwrap();
        let offer = Offer::new(&nv12_only, true).unwrap();
        assert!(matches!(
            fixed(
                &offer,
                &fixation(PixelFormat::Bgra, (1280, 720), (30, 1), false)
            ),
            Err(ParamError::Format(_))
        ));
        // Not video at all: an audio-typed object.
        let audio = serialize(&Value::Object(Object {
            type_: SpaTypes::ObjectParamFormat.as_raw(),
            id: ParamType::Format.as_raw(),
            properties: vec![
                id_property(
                    FormatProperties::MediaType.as_raw(),
                    MediaType::Audio.as_raw(),
                ),
                id_property(
                    FormatProperties::MediaSubtype.as_raw(),
                    MediaSubtype::Raw.as_raw(),
                ),
            ],
        }))
        .unwrap();
        assert!(matches!(
            fixed(&offer, &audio),
            Err(ParamError::NotRawVideo)
        ));
    }

    /// Each re-announce of the buffer set differs from the one before it
    /// (test frame r8, T12s: an identical pod renegotiated nothing): the
    /// default count alternates 6, 7, 6, ... within the range the ring and
    /// the daemon's slots carry, and nothing else changes.
    #[test]
    fn each_buffer_announce_differs_from_the_last() {
        let layout = Layout::of_kind(
            PixelFormat::Nv12,
            Size::new(1280, 720).unwrap(),
            DataKind::DmaBuf.layout_kind(),
        )
        .unwrap();
        let fixed = Fixed {
            layout,
            rate: Fraction::new(30, 1).unwrap(),
            data: DataKind::DmaBuf,
        };
        let count =
            |bytes: &[u8]| match property(&read_back(bytes), spa::sys::SPA_PARAM_BUFFERS_buffers)
                .map(|p| p.value.clone())
            {
                Some(Value::Choice(ChoiceValue::Int(Choice(
                    _,
                    ChoiceEnum::Range { default, min, max },
                )))) => (default, min, max),
                other => panic!("{other:?}"),
            };
        for announce in 0..4u32 {
            let (now, next) = (
                fixed.buffers_for(announce).unwrap(),
                fixed.buffers_for(announce + 1).unwrap(),
            );
            assert_ne!(now, next, "announce {announce}");
            let (default, min, max) = count(&next);
            assert_eq!(default, if announce % 2 == 0 { 7 } else { 6 });
            assert_eq!((min, max), (2, 8));
            assert!(default <= i32::from(hyprnux_camera_stack_proto::BufferCount::MAX));
            assert_eq!(now.len(), next.len());
        }
    }

    /// Each re-announce of the formats differs from the list before it (test
    /// frame r9, T12s): odd announces lead with the format in force, which
    /// parses back to that same format; even ones are the published list.
    #[test]
    fn each_format_announce_differs_from_the_last() {
        let offer = Offer::new(&camera(), true).unwrap();
        let published = offer.enum_formats().unwrap();
        for data in [DataKind::DmaBuf, DataKind::MemFd] {
            let force = Fixed {
                layout: Layout::of_kind(
                    PixelFormat::Nv12,
                    Size::new(1280, 720).unwrap(),
                    data.layout_kind(),
                )
                .unwrap(),
                rate: Fraction::new(15, 1).unwrap(),
                data,
            };
            assert_eq!(offer.enum_formats_for(None, 1).unwrap(), published);
            for announce in 0..4u32 {
                let now = offer.enum_formats_for(Some(&force), announce).unwrap();
                let next = offer.enum_formats_for(Some(&force), announce + 1).unwrap();
                assert_ne!(now, next, "{data:?} announce {announce}");
                if announce % 2 == 1 {
                    assert_eq!(now.len(), published.len() + 1);
                    assert_eq!(now[1..], published[..]);
                    assert_eq!(fixed(&offer, &now[0]).unwrap(), force, "{data:?}");
                } else {
                    assert_eq!(now, published);
                }
            }
        }
    }

    /// The Buffers pod for every format at 720p, 1080p, 320x240 and the
    /// OV08X40's 3840x2160 and full image: one block for MemFd
    /// with a packed layout, else one per plane, the layout's size and
    /// stride, the fixed data type only, 6 buffers by default within 2 to
    /// 8; read back and byte-stable.
    #[test]
    fn buffers_and_meta_read_back_byte_stable() {
        for format in PixelFormat::ALL {
            for (width, height) in [
                (1280, 720),
                (1920, 1080),
                (320, 240),
                (3840, 2160),
                (3852, 2176),
            ] {
                for data in [DataKind::DmaBuf, DataKind::MemFd] {
                    let size = Size::new(width, height).unwrap();
                    let layout = Layout::of_kind(format, size, data.layout_kind()).unwrap();
                    let rate = Fraction::new(30, 1).unwrap();
                    let fixed = Fixed { layout, rate, data };
                    let bytes = fixed.buffers_for(0).unwrap();
                    assert_eq!(bytes, fixed.buffers_for(0).unwrap());
                    let value = read_back(&bytes);
                    assert_eq!(serialize(&value).unwrap(), bytes);
                    let int = |key| property(&value, key).map(|p| p.value.clone());
                    let packed = layout.packed_size().is_some();
                    let blocks = if data == DataKind::MemFd && packed {
                        1
                    } else {
                        i32::try_from(format.plane_count()).unwrap()
                    };
                    assert_eq!(fixed.blocks(), usize::try_from(blocks).unwrap());
                    let buffer = i32::try_from(layout.buffer_size()).unwrap();
                    let stride = i32::try_from(layout.planes()[0].stride).unwrap();
                    assert_eq!(
                        int(spa::sys::SPA_PARAM_BUFFERS_blocks),
                        Some(Value::Int(blocks))
                    );
                    assert_eq!(
                        int(spa::sys::SPA_PARAM_BUFFERS_size),
                        Some(Value::Int(buffer))
                    );
                    assert_eq!(
                        int(spa::sys::SPA_PARAM_BUFFERS_stride),
                        Some(Value::Int(stride))
                    );
                    let flag = 1 << data.spa_type();
                    assert_eq!(
                        int(spa::sys::SPA_PARAM_BUFFERS_dataType),
                        Some(Value::Choice(ChoiceValue::Int(Choice(
                            ChoiceFlags::empty(),
                            ChoiceEnum::Flags {
                                default: flag,
                                flags: vec![flag]
                            }
                        ))))
                    );
                    assert_eq!(
                        int(spa::sys::SPA_PARAM_BUFFERS_buffers),
                        Some(Value::Choice(ChoiceValue::Int(Choice(
                            ChoiceFlags::empty(),
                            ChoiceEnum::Range {
                                default: 6,
                                min: 2,
                                max: 8
                            }
                        ))))
                    );
                }
            }
        }
        // F2 and r5 finding 1: the browsers' cases, NV12 and I420 on MemFd,
        // are one block; a linear I420 layout on MemFd would still be three.
        let size = Size::new(1280, 720).unwrap();
        let fixed_at = |format, data: DataKind| Fixed {
            layout: Layout::of_kind(format, size, data.layout_kind()).unwrap(),
            rate: Fraction::new(30, 1).unwrap(),
            data,
        };
        assert_eq!(fixed_at(PixelFormat::Nv12, DataKind::MemFd).blocks(), 1);
        assert_eq!(fixed_at(PixelFormat::Nv12, DataKind::DmaBuf).blocks(), 2);
        assert_eq!(fixed_at(PixelFormat::I420, DataKind::MemFd).blocks(), 1);
        assert_eq!(fixed_at(PixelFormat::I420, DataKind::DmaBuf).blocks(), 3);
        let linear = Fixed {
            layout: Layout::linear(PixelFormat::I420, size, StrideAlign::DEFAULT).unwrap(),
            ..fixed_at(PixelFormat::I420, DataKind::MemFd)
        };
        assert_eq!(linear.blocks(), 3);
        let meta = meta_header().unwrap();
        let value = read_back(&meta);
        assert_eq!(serialize(&value).unwrap(), meta);
        assert_eq!(
            property(&value, spa::sys::SPA_PARAM_META_type).map(|p| p.value.clone()),
            Some(Value::Id(Id(spa::sys::SPA_META_Header)))
        );
        assert_eq!(
            property(&value, spa::sys::SPA_PARAM_META_size).map(|p| p.value.clone()),
            Some(Value::Int(32))
        );
    }

    /// An infrared camera never reaches the offer (the node publishes color
    /// cameras only; the flow picks them), but the offer itself only reads
    /// formats, sizes and rates: this pins that it ignores kind and location.
    #[test]
    fn the_offer_reads_only_formats_sizes_and_rates() {
        let mut other = camera();
        other.kind = CameraKind::Infrared;
        other.location = Location::Front;
        other.rates =
            FrameRateRange::new(Fraction::new(1, 1).unwrap(), Fraction::new(200, 7).unwrap())
                .unwrap();
        assert_eq!(Offer::new(&other, true), Offer::new(&camera(), true));
    }

    /// The OV08X40's sizes as the daemon offers them: its full
    /// image, then every standard size inside it.
    fn ov08x40() -> CameraInfo {
        let mut camera = camera();
        camera.sizes = SizeList::new(
            [
                (3852, 2176),
                (3840, 2160),
                (1920, 1080),
                (1440, 1080),
                (1280, 960),
                (1280, 720),
                (1024, 768),
                (960, 540),
                (854, 480),
                (640, 480),
                (640, 360),
                (320, 240),
            ]
            .map(|(w, h)| Size::new(w, h).unwrap())
            .to_vec(),
        )
        .unwrap();
        camera
    }

    /// The size of each EnumFormat pod, in pod order.
    fn pod_sizes(offer: &Offer) -> Vec<(u32, u32)> {
        offer
            .enum_formats()
            .unwrap()
            .iter()
            .map(|bytes| {
                let value = read_back(bytes);
                match property(&value, FormatProperties::VideoSize.as_raw()).map(|p| &p.value) {
                    Some(Value::Rectangle(size)) => (size.width, size.height),
                    other => panic!("no fixed size: {other:?}"),
                }
            })
            .collect()
    }

    /// A browser's pick: the offered size closest to the 640x480 it asks
    /// for by default.
    fn closest_to_640x480(sizes: &[(u32, u32)]) -> (u32, u32) {
        *sizes
            .iter()
            .min_by_key(|(w, h)| w.abs_diff(640) + h.abs_diff(480))
            .unwrap()
    }

    /// With the shipped `min-size`, the fake's 10 sizes and the
    /// OV08X40's 12 (its full image included) offer no size under
    /// 1280x720, the first pod is 1280x720, and a browser asking for
    /// 640x480 lands on 1280x720 or more.
    #[test]
    fn the_shipped_min_size_offers_720p_or_more() {
        for (name, camera) in [("fake", camera()), ("ov08x40", ov08x40())] {
            let offer = Offer::with_min_size(&camera, true, MinSize::default()).unwrap();
            let sizes = pod_sizes(&offer);
            let small: std::collections::BTreeSet<_> = sizes
                .iter()
                .filter(|(w, h)| *w < 1280 || *h < 720)
                .collect();
            assert!(
                small.is_empty(),
                "{name}: offered under 1280x720: {small:?}"
            );
            assert_eq!(sizes[0], (1280, 720), "{name}: the first pod");
            let picked = closest_to_640x480(&sizes);
            assert!(
                picked.0 >= 1280 && picked.1 >= 720,
                "{name}: a 640x480 picker takes {picked:?}"
            );
        }
    }

    /// A camera whose every size is under 1280x720 is still offered
    /// whole with the shipped `min-size`: it shows a picture.
    #[test]
    fn a_camera_under_720p_is_still_offered() {
        let mut small = camera();
        small.sizes = SizeList::new(
            [(640, 480), (320, 240)]
                .map(|(w, h)| Size::new(w, h).unwrap())
                .to_vec(),
        )
        .unwrap();
        let offer = Offer::with_min_size(&small, true, MinSize::default()).unwrap();
        assert_eq!(offer.min_size(), MinSize::Off);
        assert_eq!(offer.sizes().count(), 2);
        assert_eq!(pod_sizes(&offer)[0], (640, 480));
    }

    /// The default size is the smallest offered size of at least
    /// 1280x720, never the full image while a smaller one of 720p or more
    /// is offered; with none that large, the largest (as before).
    #[test]
    fn the_default_is_the_smallest_size_from_720p() {
        let min = |word| MinSize::from_word(word).unwrap();
        for (word, lead) in [
            ("1920x1080", (1920, 1080)),
            ("1280x720", (1280, 720)),
            ("off", (1280, 720)),
        ] {
            let offer = Offer::with_min_size(&ov08x40(), true, min(word)).unwrap();
            let first = offer.sizes().next().unwrap();
            assert_eq!(
                (u32::from(first.width()), u32::from(first.height())),
                lead,
                "{word}: the default size"
            );
            assert_eq!(pod_sizes(&offer)[0], lead, "{word}: the first pod");
        }
        let mut small = camera();
        small.sizes = SizeList::new(
            [(640, 480), (1024, 768), (1280, 600)]
                .map(|(w, h)| Size::new(w, h).unwrap())
                .to_vec(),
        )
        .unwrap();
        let offer = Offer::with_min_size(&small, true, MinSize::Off).unwrap();
        assert_eq!(pod_sizes(&offer)[0], (1024, 768), "no size from 720p");
    }
}
