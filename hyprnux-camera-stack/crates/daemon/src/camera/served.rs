//! The camera the daemon serves: what ListCameras shows and what
//! an open is checked against, from the sensor the graph holds and its
//! description (its file's, or the one its driver gave). The OV08X40
//! behind the CVS gives today's values exactly. Those values are also the
//! phantom ([`Served::ov08x40`]): served, without the graph having been
//! read, only while the OV08X40 is in the measured list and its driver is
//! bound ([`super::state::keep_phantom`]). Before the first
//! read the daemon serves nothing.

use anyhow::Result;
use hyprnux_camera_stack_isp::{
    ov08x40, plan, Packing, PlanRequest, RawLayout, OV08X40_FULL_IMAGE, STANDARD_SIZES,
};
use hyprnux_camera_stack_proto::{
    CameraId, CameraInfo, CameraKind, FormatSet, Fraction, FrameRateRange, Location, PixelFormat,
    SensorName, Size, SizeList,
};
use hyprnux_camera_stack_route::stream_layout;
use hyprnux_camera_stack_sensor::description::{BusCode, Mode, SensorDescription};

/// The OV08X40's camera id on the socket.
pub const CAMERA_ID: &str = "ov08x40";
/// The OV08X40's full mode, the one the capture runs (the ISP scales).
const FULL: (u32, u32) = (3856, 2176);
/// Packed SGRBG10P lines of the full mode: 3856 / 4 × 5 bytes.
const PACKED_STRIDE: u32 = 4820;
/// The OV08X40's fastest rate: 200/7 frames a second (35.000 ms).
const RATE: (u32, u32) = (200, 7);

/// The camera a daemon serves.
#[derive(Clone, Debug)]
pub struct Served {
    pub info: CameraInfo,
    /// The sensor's full mode, the one the capture runs (the ISP scales).
    pub full: (u32, u32),
    /// Its bus code, for the journal's format words.
    pub code: BusCode,
    /// The capture period at its shortest frame, ns.
    pub period_ns: u64,
    /// That period as a rate: frames a second, numerator and denominator.
    pub rate: (u32, u32),
    /// The full mode's raw layout in packed lines (16-bit containers past
    /// 10 bits), which an open checks the ISP's plan against.
    pub packed: RawLayout,
    /// Served without the graph having been read: the phantom
    /// ([`Served::ov08x40`]). A camera of a read graph is not.
    pub phantom: bool,
}

impl Served {
    /// The phantom: today's camera, the OV08X40 behind the CVS, as the
    /// daemon serves it when its graph cannot be read and the sensor is
    /// measured with its driver bound.
    pub fn ov08x40() -> Result<Served> {
        Ok(Served {
            phantom: true,
            info: info(CAMERA_ID, offered(OV08X40_FULL_IMAGE)?, RATE)?,
            full: FULL,
            code: BusCode::Sgrbg10,
            period_ns: u64::from(RATE.1) * 1_000_000_000 / u64::from(RATE.0),
            rate: RATE,
            packed: ov08x40(Packing::Csi2Raw10, PACKED_STRIDE)?,
        })
    }

    /// The camera of `sensor` streaming `full` (its largest mode): its name
    /// as the id, the mode's active area (the full image) then the
    /// standard sizes within it, each one the ISP plans, the rate of the
    /// mode's shortest frame.
    pub fn of(sensor: &SensorDescription, full: &Mode) -> Result<Served, String> {
        let (w, h) = (full.size().w(), full.size().h());
        let period_ns = u64::from(full.frame_length().min().get()) * full.line_time().ps() / 1000;
        if period_ns == 0 {
            return Err(format!("{}: a frame period of 0 ns", full.id().as_str()));
        }
        let divisor = gcd(1_000_000_000, period_ns);
        let rate = (
            u32::try_from(1_000_000_000 / divisor).map_err(|e| e.to_string())?,
            u32::try_from(period_ns / divisor).map_err(|e| e.to_string())?,
        );
        let code = full.bus_code();
        let packing = packing_of(code, true);
        let stride = line_stride(packing, w);
        let packed = stream_layout(sensor, full, packing, stride)?;
        let active = full.active_area();
        // Only the sizes the ISP plans on this sensor.
        let sizes: Vec<Size> = offered((active.w(), active.h()))
            .map_err(|e| e.to_string())?
            .into_iter()
            .filter(|s| {
                let request = PlanRequest::new(u32::from(s.width()), u32::from(s.height()));
                plan(&packed, &request).is_ok()
            })
            .collect();
        let info = info(sensor.name().as_str(), sizes, rate).map_err(|e| e.to_string())?;
        Ok(Served {
            info,
            full: (w, h),
            code,
            period_ns,
            rate,
            packed,
            phantom: false,
        })
    }

    /// The capture's format in the journal's words: `packed SGRBG10P`,
    /// `16-bit SGRBG10`, `8-bit SBGGR8`.
    pub fn format_words(&self, packed: bool) -> String {
        let name = self.code.file_name();
        let name = name.split('_').next().unwrap_or(name);
        match packing_of(self.code, packed) {
            Packing::Csi2Raw10 | Packing::Csi2Raw12 => format!("packed {name}P"),
            Packing::Raw8 => format!("8-bit {name}"),
            Packing::Unpacked16 => format!("16-bit {name}"),
        }
    }
}

/// The capture's packing for `code`: 8-bit samples, 10-bit packed lines
/// when asked, else 16-bit containers (the capture has no 12-bit packed).
pub fn packing_of(code: BusCode, packed: bool) -> Packing {
    match (code.bits(), packed) {
        (8, _) => Packing::Raw8,
        (10, true) => Packing::Csi2Raw10,
        _ => Packing::Unpacked16,
    }
}

/// The shortest line of `width` samples in `packing`, rounded up to the
/// ISP's 4 bytes (the driver's own stride is read back at a start).
fn line_stride(packing: Packing, width: u32) -> u32 {
    u32::try_from(packing.line_bytes(width).next_multiple_of(4)).unwrap_or(u32::MAX)
}

/// The sensor's full image, `active` (its active area), then every
/// standard size that fits in it, largest first; a sensor too
/// small for a size does not offer it.
fn offered(active: (u32, u32)) -> Result<Vec<Size>> {
    let mut sizes = vec![active];
    sizes.extend(
        STANDARD_SIZES
            .iter()
            .copied()
            .filter(|&(w, h)| w <= active.0 && h <= active.1 && (w, h) != active),
    );
    sizes
        .into_iter()
        .map(|(w, h)| {
            let w = u16::try_from(w)?;
            let h = u16::try_from(h)?;
            Ok(Size::new(w, h)?)
        })
        .collect()
}

/// The camera as ListCameras shows it: the offered sizes (the sensor's
/// full image first, the default 1280x720 among them), every format, up to
/// `rate` frames a second. The relay reads the user's
/// `sensors/<sensor>.toml` by its sensor name (G.2): the camera's id.
fn info(id: &str, sizes: Vec<Size>, rate: (u32, u32)) -> Result<CameraInfo> {
    Ok(CameraInfo {
        id: CameraId::new(id)?,
        kind: CameraKind::Color,
        location: Location::Front,
        formats: FormatSet::of(&PixelFormat::ALL)?,
        sizes: SizeList::new(sizes)?,
        rates: FrameRateRange::new(Fraction::new(1, 1)?, Fraction::new(rate.0, rate.1)?)?,
        sensor: Some(SensorName::new(id)?),
    })
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use hyprnux_camera_stack_isp::OFFERED_SIZES;

    use super::*;
    use crate::pipeline::DataFiles;

    /// Prints each offered size of `served` with the plan the ISP makes:
    /// its step, its mode and its S5 entry point (`isp_reduce` from a step
    /// of 1.5, `isp_full` below), each one a resampling, never a crop.
    fn print_plans(name: &str, served: &Served) {
        for size in served.info.sizes.as_slice() {
            let (w, h) = (u32::from(size.width()), u32::from(size.height()));
            let p = plan(&served.packed, &PlanRequest::new(w, h)).unwrap();
            eprintln!(
                "{name} {w}x{h}: step {:?}, {:?}, {:?}, read {:?} at {:?}",
                p.step, p.mode, p.entry, p.read_size, p.read_origin
            );
        }
    }

    /// The OV08X40's full mode through the CVS serves today's camera.
    #[test]
    fn the_ov08x40_serves_today_s_camera() {
        let catalog = DataFiles { dir: None }.catalog().unwrap();
        let sensor = catalog.sensor("ov08x40").unwrap();
        let full = catalog
            .modes_of("ov08x40", Some("intel-cvs"))
            .max_by_key(|m| u64::from(m.size().w()) * u64::from(m.size().h()))
            .unwrap();
        let served = Served::of(sensor, full).unwrap();
        let today = Served::ov08x40().unwrap();
        assert_eq!(served.info, today.info);
        assert_eq!(served.full, today.full);
        assert_eq!(served.period_ns, 35_000_000);
        assert_eq!(
            (served.period_ns, served.rate),
            (today.period_ns, today.rate)
        );
        assert_eq!(served.packed, today.packed);
        let sizes: Vec<(u32, u32)> = today
            .info
            .sizes
            .as_slice()
            .iter()
            .map(|s| (u32::from(s.width()), u32::from(s.height())))
            .collect();
        assert_eq!(sizes, OFFERED_SIZES);
        // The full image first, then 3840x2160.
        assert_eq!(sizes[..2], [(3852, 2176), (3840, 2160)]);
        print_plans("ov08x40", &today);
        assert_eq!(today.format_words(true), "packed SGRBG10P");
        assert_eq!(today.format_words(false), "16-bit SGRBG10");
    }

    /// Each sensor shipped with a file straight on a CSI2 is
    /// served from its largest mode: its name as the id, its full image
    /// (the mode's active area) first and the default 1280x720 among the
    /// sizes the ISP plans, every one inside the active area,
    /// and the rate of its shortest frame.
    #[test]
    fn each_shipped_sensor_on_a_csi2_is_served() {
        let catalog = DataFiles { dir: None }.catalog().unwrap();
        for (name, full, period_ns) in [
            ("ov02e10", (1928, 1088), 33_285_252),
            ("ov02c10", (1928, 1092), 16_587_000),
            ("ov01a10", (1280, 800), 16_665_600),
            ("ov2740", (1932, 1092), 16_800_000),
            ("hi556", (2592, 1944), 33_315_480),
        ] {
            let sensor = catalog.sensor(name).unwrap();
            let mode = catalog
                .modes_of(name, None)
                .max_by_key(|m| u64::from(m.size().w()) * u64::from(m.size().h()))
                .unwrap();
            let served = Served::of(sensor, mode).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(served.info.id.as_str(), name);
            assert_eq!(served.full, full, "{name}");
            assert_eq!(served.period_ns, period_ns, "{name}");
            let sizes: Vec<(u16, u16)> = served
                .info
                .sizes
                .as_slice()
                .iter()
                .map(|s| (s.width(), s.height()))
                .collect();
            assert!(sizes.contains(&(1280, 720)), "{name}: {sizes:?}");
            let active = mode.active_area();
            let inside =
                |&(w, h): &(u16, u16)| u32::from(w) <= active.w() && u32::from(h) <= active.h();
            assert_eq!(
                sizes.first().map(|&(w, h)| (u32::from(w), u32::from(h))),
                Some((active.w(), active.h())),
                "{name}: {sizes:?}"
            );
            assert!(sizes.iter().all(inside), "{name}: {sizes:?}");
            eprintln!("{name}: {sizes:?}");
            print_plans(name, &served);
        }
    }

    #[test]
    fn a_smaller_sensor_offers_what_fits() {
        let sizes: Vec<(u16, u16)> = offered((1928, 1088))
            .unwrap()
            .iter()
            .map(|s| (s.width(), s.height()))
            .collect();
        assert_eq!(sizes[..2], [(1928, 1088), (1920, 1080)]);
        assert_eq!(sizes.last(), Some(&(320, 240)));
        assert_eq!(sizes.len(), 11);
        assert!(!sizes.contains(&(3852, 2176)) && !sizes.contains(&(3840, 2160)));
        // An active area that is a standard size is offered once.
        let exact: Vec<(u16, u16)> = offered((1920, 1080))
            .unwrap()
            .iter()
            .map(|s| (s.width(), s.height()))
            .collect();
        assert_eq!(exact.iter().filter(|&&s| s == (1920, 1080)).count(), 1);
        assert_eq!(exact.first(), Some(&(1920, 1080)));
        assert_eq!(gcd(1_000_000_000, 22_000_000), 2_000_000);
        assert_eq!(packing_of(BusCode::Srggb12, true), Packing::Unpacked16);
        assert_eq!(packing_of(BusCode::Sbggr8, false), Packing::Raw8);
    }
}
