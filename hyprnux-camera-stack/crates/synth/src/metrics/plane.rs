//! A plane of values every metric reads: row by row, no padding, f64.
//!
//! Decoders (see [`super::decode`]) turn output buffers into planes; raw
//! frames give per-channel planes or are binned into quads here.

use crate::error::{invalid, SynthError};
use crate::sensor::{Channel, Rect, SensorDesc};

/// A width × height grid of values.
#[derive(Debug, Clone, PartialEq)]
pub struct Plane {
    width: usize,
    height: usize,
    data: Vec<f64>,
}

impl Plane {
    /// A plane from its values, refused when empty or the wrong length.
    pub fn new(width: usize, height: usize, data: Vec<f64>) -> Result<Self, SynthError> {
        if width == 0 || height == 0 || data.len() != width * height {
            return Err(invalid(
                "plane",
                format!("{} values for {width}x{height}", data.len()),
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// A plane whose value at (x, y) is `f(x, y)`.
    pub fn from_fn(
        width: usize,
        height: usize,
        f: impl Fn(usize, usize) -> f64,
    ) -> Result<Self, SynthError> {
        let data = (0..height)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .map(|(x, y)| f(x, y))
            .collect();
        Self::new(width, height, data)
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn data(&self) -> &[f64] {
        &self.data
    }

    pub fn get(&self, x: usize, y: usize) -> f64 {
        self.data[y * self.width + x]
    }

    pub fn row(&self, y: usize) -> &[f64] {
        &self.data[y * self.width..(y + 1) * self.width]
    }

    /// The whole plane as a region.
    pub fn bounds(&self) -> Rect {
        Rect::new(0, 0, self.width as u32, self.height as u32)
    }

    /// Checks that `region` is a non-empty part of the plane.
    pub fn check_region(&self, region: Rect) -> Result<(), SynthError> {
        let fits = region.w > 0
            && region.h > 0
            && region.x as usize + region.w as usize <= self.width
            && region.y as usize + region.h as usize <= self.height;
        if fits {
            Ok(())
        } else {
            Err(invalid(
                "region",
                format!("{region:?} is not inside {}x{}", self.width, self.height),
            ))
        }
    }

    /// The values of `region`, row by row.
    pub fn values(&self, region: Rect) -> Result<Vec<f64>, SynthError> {
        self.check_region(region)?;
        let (x0, x1) = (region.x as usize, (region.x + region.w) as usize);
        Ok((region.y as usize..(region.y + region.h) as usize)
            .flat_map(|y| self.row(y)[x0..x1].iter().copied())
            .collect())
    }

    pub fn mean(&self) -> f64 {
        self.data.iter().sum::<f64>() / self.data.len() as f64
    }

    /// The mean of each row.
    pub fn row_means(&self) -> Vec<f64> {
        (0..self.height)
            .map(|y| self.row(y).iter().sum::<f64>() / self.width as f64)
            .collect()
    }
}

/// Mean and sample standard deviation; refused below two values.
pub fn mean_sd(values: &[f64]) -> Result<(f64, f64), SynthError> {
    if values.len() < 2 {
        return Err(invalid("statistics", format!("{} values", values.len())));
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    Ok((mean, var.sqrt()))
}

/// The p-quantile (0..=1) by linear interpolation between order statistics;
/// refused on an empty set.
pub fn quantile(values: &[f64], p: f64) -> Result<f64, SynthError> {
    if values.is_empty() || !(0.0..=1.0).contains(&p) {
        return Err(invalid(
            "quantile",
            format!("p {p} of {} values", values.len()),
        ));
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let pos = p * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    Ok(sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64))
}

/// One channel of a raw frame inside `region` (mode coordinates), as a plane
/// of its samples (half size for Bayer). `region` must start on the CFA grid.
/// High bits are masked off.
pub fn raw_channel(
    sensor: &SensorDesc,
    samples: &[u16],
    channel: Channel,
    region: Rect,
) -> Result<Plane, SynthError> {
    let (px, py) = sensor
        .cfa()
        .position(channel)
        .ok_or_else(|| invalid("raw channel", format!("{channel:?} is not in the CFA")))?;
    let period = sensor.cfa().period();
    let inside = region.x + region.w <= sensor.width() && region.y + region.h <= sensor.height();
    if !inside
        || !region.x.is_multiple_of(period)
        || !region.y.is_multiple_of(period)
        || samples.len() != sensor.samples()
    {
        return Err(invalid("raw channel", format!("region {region:?}")));
    }
    let mask = sensor.max_code();
    let (w, h) = ((region.w / period) as usize, (region.h / period) as usize);
    Plane::from_fn(w, h, |i, j| {
        let x = region.x as usize + i * period as usize + px as usize;
        let y = region.y as usize + j * period as usize + py as usize;
        f64::from(samples[y * sensor.width() as usize + x] & mask)
    })
}

/// A raw frame binned into 2x2 quads (the mean of the four samples, black
/// subtracted) inside `region`, which must start on the CFA grid.
pub fn raw_quads(sensor: &SensorDesc, samples: &[u16], region: Rect) -> Result<Plane, SynthError> {
    let inside = region.x + region.w <= sensor.width() && region.y + region.h <= sensor.height();
    if !inside
        || !region.x.is_multiple_of(2)
        || !region.y.is_multiple_of(2)
        || samples.len() != sensor.samples()
    {
        return Err(invalid("raw quads", format!("region {region:?}")));
    }
    let mask = sensor.max_code();
    let width = sensor.width() as usize;
    let black = f64::from(sensor.black());
    Plane::from_fn((region.w / 2) as usize, (region.h / 2) as usize, |i, j| {
        let x = region.x as usize + 2 * i;
        let y = region.y as usize + 2 * j;
        let s = |dx: usize, dy: usize| f64::from(samples[(y + dy) * width + x + dx] & mask);
        (s(0, 0) + s(1, 0) + s(0, 1) + s(1, 1)) / 4.0 - black
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planes_and_statistics() {
        assert!(Plane::new(2, 2, vec![0.0; 3]).is_err());
        assert!(Plane::new(0, 2, vec![]).is_err());
        let p = Plane::from_fn(4, 3, |x, y| (x + 10 * y) as f64).unwrap();
        assert_eq!(p.get(3, 2), 23.0);
        assert_eq!(
            p.values(Rect::new(1, 1, 2, 2)).unwrap(),
            vec![11.0, 12.0, 21.0, 22.0]
        );
        assert!(p.values(Rect::new(3, 0, 2, 1)).is_err());
        assert_eq!(p.row_means(), vec![1.5, 11.5, 21.5]);
        assert_eq!(quantile(&[3.0, 1.0, 2.0, 4.0], 0.5).unwrap(), 2.5);
        assert!(quantile(&[], 0.5).is_err());
        let (m, sd) = mean_sd(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!((m, sd), (2.0, 1.0));
    }

    #[test]
    fn raw_channels_pick_their_sites() {
        let sensor = SensorDesc::new(
            "t",
            8,
            4,
            crate::sensor::Cfa::Grbg,
            10,
            64,
            1023,
            Rect::new(0, 0, 8, 4),
            None,
        )
        .unwrap();
        let samples: Vec<u16> = (0..32).collect();
        let r = raw_channel(&sensor, &samples, Channel::R, Rect::new(0, 0, 8, 4)).unwrap();
        assert_eq!(r.data(), &[1.0, 3.0, 5.0, 7.0, 17.0, 19.0, 21.0, 23.0]);
        let q = raw_quads(&sensor, &samples, Rect::new(2, 2, 4, 2)).unwrap();
        assert_eq!(
            q.data(),
            &[
                (18.0 + 19.0 + 26.0 + 27.0) / 4.0 - 64.0,
                (20.0 + 21.0 + 28.0 + 29.0) / 4.0 - 64.0
            ]
        );
    }
}
