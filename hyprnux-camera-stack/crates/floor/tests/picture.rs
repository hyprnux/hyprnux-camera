//! The reductions' picture effects, measured on the CPU reference (the
//! kernels equal it bit for bit) with synthetic frames, as numbers only:
//! - noise: a flat grey field (300 DN) with Gaussian noise of 8 DN a
//!   sample; the standard deviation of the output's Y′, Cb and Cr codes;
//! - aliasing: grey vertical gratings of period 2.4 and 2.8 raw pixels (above
//!   every reduced output's Nyquist frequency), amplitude ±200 DN; what
//!   is left of it in the output is alias: the Y′ standard deviation;
//! - sharpness: a grating of period 12 raw pixels (inside every output's
//!   pass band), the same amplitude; its Y′ standard deviation, against
//!   the full-size output's.
//!
//! The ladder stages' picture effects, on the reductions the ladder bench
//! runs (bilinear, bin2c, block4, mean3), the same way:
//! - noise: the flat field's Y′ sd through the denoise, the sharpening, and
//!   the temporal blend (its 12th frame, each frame new noise);
//! - texture: Y′ sd of a period-12 grating through the denoise and the
//!   sharpening, against the floor's, at low contrast (±12 DN, near the
//!   noise) and high (±200 DN), noiseless;
//! - motion: the low- and high-contrast gratings moving 1 raw pixel a
//!   frame; the temporal blend's output against the floor's, over frames
//!   6 to 11: mean |ΔY′| (the trail it leaves) and Y′ sd ratio (the
//!   contrast it keeps);
//! - defects: Y′ codes more than 12 off the flat field's mean, with 3000
//!   hot pixels (1023 DN) scattered, without and with the defect map.
//!
//! Ignored by default (they print tables): `cargo test -p
//! hyprnux-camera-stack-floor --test picture -- --ignored --nocapture`.

use hyprnux_camera_stack_floor::cpu::{reference, Raw};
use hyprnux_camera_stack_floor::ladder::{
    denoise_reference, luma_noise, sharpen_reference, temporal_reference,
};
use hyprnux_camera_stack_floor::setup::{tone_lut, RAW_HEIGHT, RAW_STRIDE, RAW_WIDTH};
use hyprnux_camera_stack_floor::{ColourWords, DefectMap, Geometry, Reduce};

/// Packs `value(x, y)` (10-bit) as the sensor does.
fn packed(value: impl Fn(u32, u32) -> f64) -> Vec<u8> {
    let mut bytes = vec![0u8; (RAW_STRIDE * RAW_HEIGHT) as usize];
    for y in 0..RAW_HEIGHT {
        for g in 0..RAW_WIDTH / 4 {
            let at = (y * RAW_STRIDE + 5 * g) as usize;
            let mut lo = 0u8;
            for i in 0..4 {
                let v = value(4 * g + i, y).round().clamp(0.0, 1023.0) as u16;
                bytes[at + i as usize] = (v >> 2) as u8;
                lo |= ((v & 3) as u8) << (2 * i);
            }
            bytes[at + 4] = lo;
        }
    }
    bytes
}

/// Standard normal deviates from a counter (splitmix64 and Box-Muller).
fn gaussian(n: u64) -> f64 {
    // splitmix64: neighbouring counters give independent words.
    let mut s = n.wrapping_mul(2);
    let mut next = || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let (u, v) = (next(), next());
    (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
}

/// The standard deviations of the Y′, Cb and Cr codes, 16 pixels in from
/// every edge.
fn deviations(geometry: &Geometry, out: &[u8]) -> [f64; 3] {
    let (w, h) = geometry.size();
    let planes = geometry.output.planes();
    let sd = |values: Vec<f64>| {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt()
    };
    let mut y = Vec::new();
    for oy in 16..h - 16 {
        let row = planes[0].offset as usize + oy as usize * planes[0].stride as usize;
        y.extend((16..w - 16).map(|ox| f64::from(out[row + ox as usize])));
    }
    let (mut cb, mut cr) = (Vec::new(), Vec::new());
    for cy in 8..h / 2 - 8 {
        let row = planes[1].offset as usize + cy as usize * planes[1].stride as usize;
        for cx in 8..w / 2 - 8 {
            cb.push(f64::from(out[row + 2 * cx as usize]));
            cr.push(f64::from(out[row + 2 * cx as usize + 1]));
        }
    }
    [sd(y), sd(cb), sd(cr)]
}

fn run(reduce: Reduce, frame: &[u8]) -> Result<[f64; 3], String> {
    let geometry = Geometry::new(reduce).map_err(|e| e.to_string())?;
    Ok(deviations(&geometry, &floor_out(reduce, frame, None)?))
}

/// The floor's output for `frame`, through the defect map when given.
fn floor_out(reduce: Reduce, frame: &[u8], defects: Option<&DefectMap>) -> Result<Vec<u8>, String> {
    let geometry = Geometry::new(reduce).map_err(|e| e.to_string())?;
    let colour = ColourWords::bench(reduce).map_err(|e| e.to_string())?;
    let raw = Raw::new(frame).ok_or("a short frame")?;
    let raw = match defects {
        Some(map) => raw.with_defects(map),
        None => raw,
    };
    let mut out = vec![0u8; geometry.output_bytes()];
    reference(&raw, &geometry, &colour, &tone_lut(), &mut out);
    Ok(out)
}

/// The denoise path's output for `frame`, its noise model the synthetic
/// frames' own (σ 8 DN a sample at every level).
fn denoise_out(reduce: Reduce, frame: &[u8]) -> Result<Vec<u8>, String> {
    let geometry = Geometry::new(reduce).map_err(|e| e.to_string())?;
    let colour = ColourWords::bench(reduce).map_err(|e| e.to_string())?;
    let raw = Raw::new(frame).ok_or("a short frame")?;
    let mut out = vec![0u8; geometry.output_bytes()];
    let noise = luma_noise(reduce, (0.0, 64.0));
    denoise_reference(&raw, &geometry, &colour, &tone_lut(), noise, &mut out);
    Ok(out)
}

fn sharpened(reduce: Reduce, mut out: Vec<u8>) -> Result<Vec<u8>, String> {
    let geometry = Geometry::new(reduce).map_err(|e| e.to_string())?;
    sharpen_reference(&geometry, &mut out);
    Ok(out)
}

/// A frame's temporal blend output and its floor output.
type Blended = (Vec<u8>, Vec<u8>);

/// The temporal blend's output and the floor's for each of `count`
/// frames (`frame(f)`).
fn temporal_frames(
    reduce: Reduce,
    count: u32,
    frame: impl Fn(u32) -> Vec<u8>,
) -> Result<Vec<Blended>, String> {
    let geometry = Geometry::new(reduce).map_err(|e| e.to_string())?;
    let mut past = vec![0u8; geometry.output_bytes()];
    let mut frames = Vec::new();
    for f in 0..count {
        let floor = floor_out(reduce, &frame(f), None)?;
        let mut out = floor.clone();
        temporal_reference(&geometry, &past, &mut out);
        past.clone_from(&out);
        frames.push((out, floor));
    }
    Ok(frames)
}

/// Over frames 6 to 11 of a moving `wave` (1 raw pixel a frame): the
/// mean |ΔY′| between the temporal blend's output and the floor's, and
/// the ratio of their Y′ sd.
fn motion(reduce: Reduce, geometry: &Geometry, amplitude: f64) -> Result<(f64, f64), String> {
    let frames = temporal_frames(reduce, 12, |f| {
        packed(move |x, _| wave(f64::from(x) - f64::from(f), 12.0, amplitude))
    })?;
    let sd = |out: &[u8]| deviations(geometry, out)[0];
    let late = &frames[6..];
    let n = late.len() as f64;
    let trail = late
        .iter()
        .map(|(t, f)| mean_abs_luma(geometry, t, f))
        .sum::<f64>()
        / n;
    let kept = late.iter().map(|(t, f)| sd(t) / sd(f)).sum::<f64>() / n;
    Ok((trail, kept))
}

/// The interior luma codes (16 pixels in from every edge).
fn interior_luma(geometry: &Geometry, out: &[u8]) -> Vec<f64> {
    let (w, h) = geometry.size();
    let plane = geometry.output.planes()[0];
    let mut y = Vec::new();
    for oy in 16..h - 16 {
        let row = plane.offset as usize + oy as usize * plane.stride as usize;
        y.extend((16..w - 16).map(|ox| f64::from(out[row + ox as usize])));
    }
    y
}

/// How many interior luma codes lie more than `limit` from their mean.
fn outliers(geometry: &Geometry, out: &[u8], limit: f64) -> usize {
    let y = interior_luma(geometry, out);
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    y.iter().filter(|v| (*v - mean).abs() > limit).count()
}

/// The mean |a − b| of the interior luma codes.
fn mean_abs_luma(geometry: &Geometry, a: &[u8], b: &[u8]) -> f64 {
    let (a, b) = (interior_luma(geometry, a), interior_luma(geometry, b));
    a.iter().zip(&b).map(|(p, q)| (p - q).abs()).sum::<f64>() / a.len() as f64
}

/// 3000 scattered raw positions (an LCG), as the GPU ladder test's map.
fn scatter() -> DefectMap {
    let mut s = 0x0dd_ba11u32;
    let mut positions = Vec::new();
    for _ in 0..3000 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let x = (s >> 8) % RAW_WIDTH;
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let y = (s >> 8) % RAW_HEIGHT;
        positions.push((x, y));
    }
    DefectMap::new(&positions)
}

fn noisy(seed: u64, x: u32, y: u32) -> f64 {
    300.0 + 8.0 * gaussian((seed << 32) | (u64::from(y) * 4096 + u64::from(x)))
}

fn wave(x: f64, period: f64, amplitude: f64) -> f64 {
    400.0 + amplitude * (2.0 * std::f64::consts::PI * x / period).sin()
}

#[test]
#[ignore = "prints the ladder stages' picture measures"]
fn picture_effects_of_the_ladder_stages() -> Result<(), String> {
    let flat = packed(|x, y| noisy(0, x, y));
    let low = packed(|x, _| wave(f64::from(x), 12.0, 12.0));
    let high = packed(|x, _| wave(f64::from(x), 12.0, 200.0));
    let map = scatter();
    let hot = packed(|x, y| {
        if map.is_defect(x, y) {
            1023.0
        } else {
            noisy(0, x, y)
        }
    });
    println!(
        "reduction | noise sd Y' floor, +n, +h, +t | low texture sd Y' floor, +n, +h | \
         high texture sd ratio +n, +h | motion +t: low |dY'| sd ratio, high |dY'| sd ratio | \
         defect outliers clean, floor, +d"
    );
    for reduce in [
        Reduce::Bilinear,
        Reduce::Bin2Centred,
        Reduce::Block4,
        Reduce::Mean3,
    ] {
        let geometry = Geometry::new(reduce).map_err(|e| e.to_string())?;
        let sd = |out: &[u8]| deviations(&geometry, out)[0];
        let floor_flat = floor_out(reduce, &flat, None)?;
        let n_flat = denoise_out(reduce, &flat)?;
        let h_flat = sharpened(reduce, floor_flat.clone())?;
        let t_flat = temporal_frames(reduce, 12, |f| packed(|x, y| noisy(u64::from(f) + 1, x, y)))?;
        let t_flat = &t_flat.last().ok_or("no frame")?.0;
        let floor_low = floor_out(reduce, &low, None)?;
        let n_low = denoise_out(reduce, &low)?;
        let h_low = sharpened(reduce, floor_low.clone())?;
        let floor_high = floor_out(reduce, &high, None)?;
        let n_high = denoise_out(reduce, &high)?;
        let h_high = sharpened(reduce, floor_high.clone())?;
        let (low_trail, low_kept) = motion(reduce, &geometry, 12.0)?;
        let (high_trail, high_kept) = motion(reduce, &geometry, 200.0)?;
        let clean = outliers(&geometry, &floor_flat, 12.0);
        let floor_hot = outliers(&geometry, &floor_out(reduce, &hot, None)?, 12.0);
        let dpc_hot = outliers(&geometry, &floor_out(reduce, &hot, Some(&map))?, 12.0);
        println!(
            "{} | {:.2} {:.2} {:.2} {:.2} | {:.2} {:.2} {:.2} | {:.3} {:.3} | {:.2} {:.3}, {:.2} {:.3} | {} {} {}",
            reduce.label(),
            sd(&floor_flat),
            sd(&n_flat),
            sd(&h_flat),
            sd(t_flat),
            sd(&floor_low),
            sd(&n_low),
            sd(&h_low),
            sd(&n_high) / sd(&floor_high),
            sd(&h_high) / sd(&floor_high),
            low_trail,
            low_kept,
            high_trail,
            high_kept,
            clean,
            floor_hot,
            dpc_hot
        );
    }
    Ok(())
}

#[test]
#[ignore = "prints the picture measures"]
fn picture_effects_of_the_reductions() {
    let flat = packed(|x, y| 300.0 + 8.0 * gaussian(u64::from(y) * 4096 + u64::from(x)));
    let grating = |period: f64| {
        packed(move |x, _| {
            400.0 + 200.0 * (2.0 * std::f64::consts::PI * f64::from(x) / period).sin()
        })
    };
    let fine = grating(2.4);
    let fine2 = grating(2.8);
    let coarse = grating(12.0);
    let full_coarse = run(Reduce::Bilinear, &coarse).unwrap()[0];
    println!("reduction | noise sd Y' Cb Cr (codes) | alias sd Y' (period 2.4, 2.8) | sharpness (period 12, vs full size)");
    for reduce in Reduce::ALL {
        let n = run(reduce, &flat).unwrap();
        let a = run(reduce, &fine).unwrap()[0];
        let a2 = run(reduce, &fine2).unwrap()[0];
        let s = run(reduce, &coarse).unwrap()[0];
        println!(
            "{} | {:.2} {:.2} {:.2} | {:.2} {:.2} | {:.2} ({:.3})",
            reduce.label(),
            n[0],
            n[1],
            n[2],
            a,
            a2,
            s,
            s / full_coarse
        );
    }
}
