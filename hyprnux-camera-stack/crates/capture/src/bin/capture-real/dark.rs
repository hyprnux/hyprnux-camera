//! `capture-real dark-stats --sets name=dir[,name=dir...] --out DIR --tag T`:
//! statistics of saved dark raw sets, per set and per Bayer channel (GRBG:
//! Gr, R, B, Gb), and the candidate hot pixels shared between sets.
//!
//! A raw file is what `stream --save` writes: 2176 lines of 7744 bytes,
//! 3856 little-endian 16-bit samples (10 bits used) then 32 bytes of
//! padding per line. Only counts and measures leave: the files are read,
//! never shown or converted.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use super::{Failure, Options};

const WIDTH: usize = 3856;
const HEIGHT: usize = 2176;
const STRIDE: usize = 7744;
const CHANNELS: [&str; 4] = ["Gr", "R", "B", "Gb"];
/// Temporal-noise histogram: bins of 1/64 DN up to 128 DN.
const NOISE_SCALE: f64 = 64.0;
const NOISE_BINS: usize = 128 * 64;
/// A candidate hot pixel: mean over the set above black + this many
/// times the temporal noise (both the channel's medians).
const HOT_SIGMAS: f64 = 8.0;

const fn channel(x: usize, y: usize) -> usize {
    (y & 1) * 2 + (x & 1)
}

fn median_of(hist: &[u64], total: u64) -> usize {
    let half = total.div_ceil(2);
    let mut seen = 0;
    for (i, n) in hist.iter().enumerate() {
        seen += n;
        if seen >= half {
            return i;
        }
    }
    hist.len() - 1
}

fn spread(values: &[f64]) -> (f64, f64) {
    let n = values.len().max(1) as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let (lo, hi) = values
        .iter()
        .fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(*v), hi.max(*v)));
    (var.sqrt(), hi - lo)
}

struct SetResult {
    name: String,
    hot: HashSet<(u32, u32)>,
}

fn raw_files(dir: &Path) -> Result<Vec<PathBuf>, Failure> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "raw"))
        .collect();
    files.sort();
    Ok(files)
}

#[allow(clippy::too_many_lines)]
fn one_set(
    name: &str,
    dir: &Path,
    out: &Path,
    tag: &str,
    summary: &mut String,
) -> Result<SetResult, Failure> {
    let files = raw_files(dir)?;
    if files.len() < 2 {
        return Err(format!(
            "{}: {} raw files, need 2 or more",
            dir.display(),
            files.len()
        )
        .into());
    }
    let n = files.len();
    let mut sum = vec![0u32; WIDTH * HEIGHT];
    let mut sumsq = vec![0u64; WIDTH * HEIGHT];
    let mut hist = [[0u64; 1024]; 4];
    for file in &files {
        let bytes = std::fs::read(file)?;
        if bytes.len() != STRIDE * HEIGHT {
            return Err(format!(
                "{}: {} bytes, not {}",
                file.display(),
                bytes.len(),
                STRIDE * HEIGHT
            )
            .into());
        }
        for y in 0..HEIGHT {
            let row = &bytes[y * STRIDE..y * STRIDE + WIDTH * 2];
            for x in 0..WIDTH {
                let v = u16::from_le_bytes([row[2 * x], row[2 * x + 1]]);
                let i = y * WIDTH + x;
                sum[i] += u32::from(v);
                sumsq[i] += u64::from(v) * u64::from(v);
                hist[channel(x, y)][usize::from(v.min(1023))] += 1;
            }
        }
    }
    let nf = n as f64;
    // Per channel: black mean and median, temporal noise median, spatial
    // spread of the pixel means.
    let mut noise_hist = vec![[0u64; 4]; NOISE_BINS];
    let mut mean_sum = [0f64; 4];
    let mut mean_sq = [0f64; 4];
    let mut count = [0u64; 4];
    let mut max_mean = [0f64; 4];
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let i = y * WIDTH + x;
            let c = channel(x, y);
            let s = f64::from(sum[i]);
            let m = s / nf;
            let var = ((sumsq[i] as f64 - s * s / nf) / (nf - 1.0)).max(0.0);
            let bin = ((var.sqrt() * NOISE_SCALE) as usize).min(NOISE_BINS - 1);
            noise_hist[bin][c] += 1;
            mean_sum[c] += m;
            mean_sq[c] += m * m;
            count[c] += 1;
            max_mean[c] = max_mean[c].max(m);
        }
    }
    let mut black_median = [0f64; 4];
    let mut noise = [0f64; 4];
    for c in 0..4 {
        let total: u64 = hist[c].iter().sum();
        black_median[c] = median_of(&hist[c], total) as f64;
        let column: Vec<u64> = noise_hist.iter().map(|b| b[c]).collect();
        noise[c] = (median_of(&column, count[c]) as f64 + 0.5) / NOISE_SCALE;
    }
    // Candidate hot pixels.
    let mut hot = HashSet::new();
    let mut hot_count = [0u64; 4];
    let mut hot_text = String::from("x\ty\tchannel\tmean\n");
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let c = channel(x, y);
            let m = f64::from(sum[y * WIDTH + x]) / nf;
            if m > black_median[c] + HOT_SIGMAS * noise[c] {
                hot_count[c] += 1;
                hot.insert((x as u32, y as u32));
                let _ = writeln!(hot_text, "{x}\t{y}\t{}\t{m:.3}", CHANNELS[c]);
            }
        }
    }
    std::fs::write(out.join(format!("{tag}-{name}-hot.tsv")), hot_text)?;
    // Row and column means of the pixel means, per channel.
    let mut rows: [Vec<f64>; 4] = Default::default();
    let mut cols: [Vec<f64>; 4] = Default::default();
    for c in 0..4 {
        let (py, px) = (c / 2, c % 2);
        for y in (py..HEIGHT).step_by(2) {
            let s: f64 = (px..WIDTH)
                .step_by(2)
                .map(|x| f64::from(sum[y * WIDTH + x]))
                .sum();
            rows[c].push(s / nf / (WIDTH / 2) as f64);
        }
        for x in (px..WIDTH).step_by(2) {
            let s: f64 = (py..HEIGHT)
                .step_by(2)
                .map(|y| f64::from(sum[y * WIDTH + x]))
                .sum();
            cols[c].push(s / nf / (HEIGHT / 2) as f64);
        }
    }
    println!("set {name}: {n} frames from {}", dir.display());
    for c in 0..4 {
        let k = count[c] as f64;
        let mean = mean_sum[c] / k;
        let spatial = (mean_sq[c] / k - mean * mean).max(0.0).sqrt();
        let (row_sd, row_range) = spread(&rows[c]);
        let (col_sd, col_range) = spread(&cols[c]);
        let line = format!(
            "{name}\t{}\t{n}\t{mean:.3}\t{:.0}\t{:.4}\t{spatial:.4}\t{:.1}\t{}\t{row_sd:.4}\t{row_range:.4}\t{col_sd:.4}\t{col_range:.4}\t{:.2}",
            CHANNELS[c],
            black_median[c],
            noise[c],
            black_median[c] + HOT_SIGMAS * noise[c],
            hot_count[c],
            max_mean[c]
        );
        println!(
            "set {name} {}: black mean={mean:.3} median={:.0} temporal_noise_median={:.4} spatial_sd_of_means={spatial:.4} hot_threshold={:.1} hot={} row_means sd={row_sd:.4} range={row_range:.4} column_means sd={col_sd:.4} range={col_range:.4} max_pixel_mean={:.2}",
            CHANNELS[c],
            black_median[c],
            noise[c],
            black_median[c] + HOT_SIGMAS * noise[c],
            hot_count[c],
            max_mean[c]
        );
        let _ = writeln!(summary, "{line}");
    }
    println!("set {name}: hot candidates all channels={}", hot.len());
    Ok(SetResult {
        name: name.to_owned(),
        hot,
    })
}

pub fn dark_stats(o: &Options) -> Result<i32, Failure> {
    let sets = o.text("sets").ok_or("--sets name=dir[,name=dir...]")?;
    let out = PathBuf::from(o.text("out").unwrap_or("."));
    let tag = o.text("tag").unwrap_or("dark");
    let mut summary = String::from(
        "set\tchannel\tframes\tblack_mean\tblack_median\ttemporal_noise_median\tspatial_sd\thot_threshold\thot\trow_sd\trow_range\tcol_sd\tcol_range\tmax_pixel_mean\n",
    );
    let mut results = Vec::new();
    for item in sets.split(',') {
        let (name, dir) = item
            .split_once('=')
            .ok_or_else(|| format!("{item}: name=dir"))?;
        results.push(one_set(name, Path::new(dir), &out, tag, &mut summary)?);
    }
    std::fs::write(out.join(format!("{tag}-summary.tsv")), summary)?;
    if let Some((first, rest)) = results.split_first() {
        let common = first
            .hot
            .iter()
            .filter(|p| rest.iter().all(|r| r.hot.contains(p)))
            .count();
        println!(
            "hot candidates common to all {} sets: {common}",
            results.len()
        );
    }
    for (i, a) in results.iter().enumerate() {
        for b in &results[i + 1..] {
            let both = a.hot.intersection(&b.hot).count();
            println!(
                "hot candidates in both {} ({}) and {} ({}): {both}",
                a.name,
                a.hot.len(),
                b.name,
                b.hot.len()
            );
        }
    }
    Ok(0)
}
