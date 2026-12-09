//! The stream's raw layout: the capture's layout for a sensor's mode
//! ([`stream_layout`]) and the same with the sensor file's black level
//! ([`raw_layout`]).

use hyprnux_camera_stack_isp::{Cfa, LayoutSpec, Packing, Quad, RawLayout, Rect};
use hyprnux_camera_stack_sensor::description::{Mode, SensorDescription};

/// The stream's raw layout (`base`, [`stream_layout`] of the shipped file)
/// with the sensor file's black level when it is not the shipped file's
/// (in the capture's DN). A black level the layout refuses (under 63 DN at
/// 10 bits, the 12.4 plane's headroom) keeps the shipped one, with the
/// note that says so.
pub fn raw_layout(
    base: &RawLayout,
    sensor: &SensorDescription,
    shipped: &SensorDescription,
) -> (RawLayout, Option<String>) {
    let level = sensor.black_level();
    if level == shipped.black_level() {
        return (*base, None);
    }
    let bits = base.spec().bit_depth;
    let channels = black_at(level.levels(), level.bits(), bits);
    let cfa = base.spec().cfa;
    let black: [u16; 4] = std::array::from_fn(|position| channels[cfa.stats_index(position)]);
    match RawLayout::new(LayoutSpec {
        black,
        ..*base.spec()
    }) {
        Ok(other) => (other, None),
        Err(e) => (
            *base,
            Some(format!(
                "the sensor file's black level {channels:?} (R, Gr, Gb, B in {bits}-bit DN) \
                 does not fit the ISP ({e}); the shipped file's {:?} runs",
                shipped.black_level().levels()
            )),
        ),
    }
}

/// Levels R, Gr, Gb, B given at `from` bits, at `to` bits.
pub(crate) fn black_at(levels: [u32; 4], from: u32, to: u32) -> [u16; 4] {
    let scale = f64::from(1u32 << to.min(16)) / f64::from(1u32 << from.min(16));
    levels.map(|l| (f64::from(l) * scale).round().min(f64::from(u16::MAX)) as u16)
}

/// The capture's raw layout for `sensor`'s `mode`: the mode's
/// size, colour order and active area, the bus code's depth, the file's
/// black level per position at that depth, white at the depth's top with
/// 4 DN of clip margin at 10 bits (scaled to the depth), and the 4-cell
/// grid at phase (0,0) when the file has a quad field. For the OV08X40's
/// full mode it is [`hyprnux_camera_stack_isp::ov08x40`] exactly.
pub fn stream_layout(
    sensor: &SensorDescription,
    mode: &Mode,
    packing: Packing,
    stride: u32,
) -> Result<RawLayout, String> {
    use hyprnux_camera_stack_sensor::description::Cfa as ModeCfa;
    let bits = u32::from(mode.bus_code().bits());
    let cfa = match mode.cfa() {
        ModeCfa::Rggb => Cfa::Rggb,
        ModeCfa::Grbg => Cfa::Grbg,
        ModeCfa::Gbrg => Cfa::Gbrg,
        ModeCfa::Bggr => Cfa::Bggr,
        ModeCfa::Mono => Cfa::Mono,
    };
    let level = sensor.black_level();
    let channels = black_at(level.levels(), level.bits(), bits);
    let black: [u16; 4] = std::array::from_fn(|position| channels[cfa.stats_index(position)]);
    let top = (1u32 << bits.min(16)) - 1;
    let margin = (4u32 << bits.saturating_sub(10)) >> 10u32.saturating_sub(bits);
    let active = mode.active_area();
    RawLayout::new(LayoutSpec {
        width: mode.size().w(),
        height: mode.size().h(),
        stride,
        packing,
        bit_depth: bits,
        cfa,
        quad: sensor.quad_field().map(|_| Quad { cell_phase: (0, 0) }),
        black,
        white: u16::try_from(top).unwrap_or(u16::MAX),
        clip_margin: u16::try_from(margin.max(1)).unwrap_or(u16::MAX),
        active: Rect {
            x: active.x(),
            y: active.y(),
            width: active.w(),
            height: active.h(),
        },
    })
    .map_err(|e| {
        format!(
            "the raw layout of {} {}: {e}",
            sensor.name().as_str(),
            mode.id().as_str()
        )
    })
}
