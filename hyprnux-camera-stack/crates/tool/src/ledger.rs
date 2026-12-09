//! The resource ledger's readers: what our process costs the machine while
//! a stream runs ([`crate::timing`] reads them at a frame's boundaries), all
//! without root.
//!
//! - Our DRM clients: the fdinfo of each of our descriptors on the timed
//!   device, one per `drm-client-id`, opened once and re-read at offset 0
//!   into a stack buffer: render-engine busy time and the memory the kernel
//!   counts for them.
//! - The process: VmRSS, VmHWM and the RSS parts from `/proc/self/status`;
//!   per thread, CPU time (`schedstat`) and context switches (`status`).
//!   The one write of the module is `5` into `/proc/self/clear_refs`, which
//!   resets our own VmHWM to the current RSS.
//! - The GT: its actual clock ([`ActualFrequency`]), RC6 residency and
//!   throttle reasons from the card's `gt/gt0`. While a stream runs, the
//!   clock is read densely by a separate process ([`ClockSampler`]: this
//!   tool as `gt-clock`, off the bench thread's CPU), so its reads and
//!   wake-ups are never our threads'; its reads are joined afterwards on
//!   the work's GPU intervals ([`WorkClock`]).
//! - Heat: the package temperature (the thermal zone of type `x86_pkg_temp`,
//!   or the hwmon temperature labelled `Package id …`), every hwmon fan but
//!   `dell_smm`'s (its reads go through SMM, which stalls every CPU), and the
//!   fan cooling devices' states (`dell-smm-fan*`, SMM too: read only before
//!   and after a stream, never between its frames). Sensors are found by
//!   type, name or label, never by number: numbers change at boot.
//!
//! No read here blocks, so the ledger adds no wake-up to a frame.

use std::fs::File;
use std::io::Write as _;
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use anyhow::{ensure, Context as _, Result};
use hyprnux_camera_stack_gpu::{
    card_dir, gpu_frequency, ActualFrequency, ComputeDevice, RenderMinor,
};
use hyprnux_camera_stack_uapi::{
    boottime_ns, keep_current_thread_off, monotonic_ns, process_cpu_ns, EventSet, FrameClock,
    UapiError,
};
use serde::Serialize;

use crate::gpu_clients::{self, Fdinfo, SharedUse};
use crate::s1::Percentiles;

/// The largest fdinfo text read on the frame path; i915's is about 1 KiB.
const FDINFO_LIMIT: usize = 8192;
/// The idle baseline's sampling step.
const IDLE_STEP: Duration = Duration::from_secs(10);

/// Our DRM clients on the device, summed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ClientTotals {
    pub clients: u32,
    /// `drm-engine-render`: our queue runs on the render engine.
    pub render_ns: Option<u64>,
    /// `drm-total-*` and `drm-resident-*` over every memory region.
    pub total_bytes: u64,
    pub resident_bytes: u64,
}

/// The process's memory from `/proc/self/status`, in KiB.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ProcStatus {
    pub vm_rss_kib: u64,
    pub vm_hwm_kib: u64,
    pub rss_anon_kib: u64,
    pub rss_file_kib: u64,
    pub rss_shmem_kib: u64,
    pub threads: u64,
}

/// One of our threads, its totals since it started.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TaskCounts {
    pub tid: u32,
    pub comm: String,
    pub run_ns: u64,
    pub voluntary: u64,
    pub involuntary: u64,
}

/// The ledger's reads every [`crate::timing::WINDOW_FRAMES`] frames.
#[derive(Debug, Clone, Serialize)]
pub struct Window {
    /// Read before this frame (the stream's frame count: after the last).
    pub frame: u64,
    pub at_ns: u64,
    pub status: Option<ProcStatus>,
    /// The GT's RC6 residency (every client's idle time counts).
    pub rc6_ms: Option<u64>,
    /// Context switches summed over our threads, and their count.
    pub voluntary: u64,
    pub involuntary: u64,
    pub threads: usize,
}

/// Heat at one moment.
#[derive(Debug, Clone, Serialize)]
pub struct Thermal {
    pub at_ns: u64,
    /// The package temperature, in m°C.
    pub package_mc: Option<i64>,
    /// (label, rpm) of each fan read.
    pub fans_rpm: Vec<(String, u64)>,
    /// (type, state) of each fan cooling device, when asked for.
    pub cooling_states: Vec<(String, u64)>,
}

/// A stretch with our process idle, just before a stream: what the
/// machine does without us.
#[derive(Debug, Clone, Serialize)]
pub struct IdleBaseline {
    pub wall_ns: u64,
    /// At the start, every 10 s and at the end (cooling states at both
    /// ends).
    pub thermal: Vec<Thermal>,
    /// The GT's clock at each step.
    pub act_mhz: Vec<Option<u32>>,
    pub rc6_fraction: Option<f64>,
    /// The device's other clients over the stretch.
    pub others: SharedUse,
    pub load_average: String,
    pub suspended_ns: u64,
}

/// Where the sensors are.
#[derive(Debug, Default)]
struct Sensors {
    package: Option<PathBuf>,
    fans: Vec<(String, PathBuf)>,
    cooling: Vec<(String, PathBuf)>,
}

/// The readers, opened for one device (see the module documentation).
#[derive(Debug)]
pub struct Ledger {
    pdev: String,
    node: String,
    act: Option<ActualFrequency>,
    clients: Vec<File>,
    gt: Option<PathBuf>,
    rp0: Option<u32>,
    rpn: Option<u32>,
    sensors: Sensors,
}

impl Ledger {
    /// The readers of `device`, which must be open (its descriptors are
    /// looked up now).
    pub fn open(device: &ComputeDevice<'_>, drm_class_dir: &Path) -> Self {
        let adapter = &device.facts().adapter;
        let pdev = adapter
            .pci_address
            .as_ref()
            .map(ToString::to_string)
            .unwrap_or_default();
        let minor = adapter.render_minor;
        let frequency = minor.map(|m| gpu_frequency(drm_class_dir, m));
        Self {
            node: minor.map_or(String::new(), |m| format!("/dev/dri/renderD{}", m.get())),
            act: minor.and_then(|m| ActualFrequency::open(drm_class_dir, m)),
            clients: own_clients(&pdev),
            gt: minor
                .and_then(|m| card_dir(drm_class_dir, m))
                .map(|card| card.join("gt/gt0")),
            rp0: frequency.as_ref().and_then(|f| f.rp0),
            rpn: frequency.as_ref().and_then(|f| f.rpn),
            sensors: Sensors::find(),
            pdev,
        }
    }

    pub fn pdev(&self) -> &str {
        &self.pdev
    }

    pub fn node(&self) -> &str {
        &self.node
    }

    /// The GT's clock now, in MHz (0 when idle).
    pub fn act_mhz(&self) -> Option<u32> {
        self.act.as_ref()?.read_mhz()
    }

    pub fn rp0_mhz(&self) -> Option<u32> {
        self.rp0
    }

    /// `gt_RPn_freq_mhz`, the GT's lowest clock while it runs.
    pub fn rpn_mhz(&self) -> Option<u32> {
        self.rpn
    }

    /// Our DRM clients now (those open when the ledger was).
    pub fn own(&self) -> ClientTotals {
        totals(&self.clients)
    }

    /// `throttle_reason_status` of the GT.
    pub fn throttle(&self) -> Option<String> {
        read_text(&self.gt.as_ref()?.join("throttle_reason_status"))
    }

    fn rc6_ms(&self) -> Option<u64> {
        read_text(&self.gt.as_ref()?.join("rc6_residency_ms"))?
            .parse()
            .ok()
    }

    /// The memory, RC6 and context-switch reads before `frame`.
    pub fn window(&self, frame: u64) -> Window {
        let tasks = tasks();
        Window {
            frame,
            at_ns: monotonic_ns(),
            status: proc_status(),
            rc6_ms: self.rc6_ms(),
            voluntary: tasks.iter().map(|t| t.voluntary).sum(),
            involuntary: tasks.iter().map(|t| t.involuntary).sum(),
            threads: tasks.len(),
        }
    }

    /// The package temperature and the fans; the cooling states too when
    /// `cooling` (SMM: never between a stream's frames).
    pub fn thermal(&self, cooling: bool) -> Thermal {
        let sensors = &self.sensors;
        let number = |path: &Path| read_text(path)?.parse::<u64>().ok();
        Thermal {
            at_ns: monotonic_ns(),
            package_mc: sensors
                .package
                .as_deref()
                .and_then(read_text)
                .and_then(|text| text.parse().ok()),
            fans_rpm: sensors
                .fans
                .iter()
                .filter_map(|(label, path)| Some((label.clone(), number(path)?)))
                .collect(),
            cooling_states: if cooling {
                sensors
                    .cooling
                    .iter()
                    .filter_map(|(kind, path)| Some((kind.clone(), number(path)?)))
                    .collect()
            } else {
                Vec::new()
            },
        }
    }

    /// `wall` of our process idle, read every 10 s: the thread waits on a
    /// timerfd, so it sleeps with no other wake-up.
    pub fn idle(&self, wall: Duration) -> Result<IdleBaseline, UapiError> {
        let step_ns = u64::try_from(IDLE_STEP.as_nanos()).unwrap_or(u64::MAX);
        let steps = (wall.as_secs() / IDLE_STEP.as_secs()).max(1);
        let gap = || boottime_ns().saturating_sub(monotonic_ns());
        let (gap_start, at_start, rc6_start) = (gap(), monotonic_ns(), self.rc6_ms());
        let before = gpu_clients::sample(&self.pdev);
        let mut thermal = vec![self.thermal(true)];
        let mut act_mhz = vec![self.act_mhz()];
        let clock = FrameClock::start(step_ns)?;
        let events = EventSet::new()?;
        events.add(clock.as_fd(), 0)?;
        let mut ready = Vec::new();
        let mut step = 0;
        while step < steps {
            events.wait(&mut ready)?;
            step += clock.take_expirations()?;
            thermal.push(self.thermal(step >= steps));
            act_mhz.push(self.act_mhz());
        }
        let wall_ns = monotonic_ns().saturating_sub(at_start);
        let rc6_fraction = rc6_start
            .zip(self.rc6_ms())
            .filter(|_| wall_ns > 0)
            .map(|(start, end)| end.saturating_sub(start) as f64 * 1e6 / wall_ns as f64);
        Ok(IdleBaseline {
            wall_ns,
            thermal,
            act_mhz,
            rc6_fraction,
            others: gpu_clients::shared_use(
                &before,
                &gpu_clients::sample(&self.pdev),
                std::process::id(),
                &self.node,
                wall_ns,
            ),
            load_average: load_average(),
            suspended_ns: gap().saturating_sub(gap_start),
        })
    }
}

/// The dense clock sampler's read period: 3.917 ms, about 255 reads a
/// second. A 33.33 ms frame is no multiple of it, so the reads walk across
/// the frame instead of landing at a few fixed offsets in it.
pub const CLOCK_READ_PERIOD_NS: u64 = 3_917_000;

const READ_TOKEN: u64 = 1;
const STOP_TOKEN: u64 = 2;

/// How a stream starts its dense clock sampler: this tool's executable
/// (run as `gt-clock`), the render node whose GT it reads, and the CPU the
/// bench thread is pinned to, which the sampler keeps off.
#[derive(Debug, Clone)]
pub struct ClockSampling {
    pub executable: PathBuf,
    pub render_minor: RenderMinor,
    pub bench_cpu: usize,
}

/// One read of the GT's clock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClockRead {
    /// CLOCK_MONOTONIC, the clock the harness places GPU work on.
    pub at_ns: u64,
    pub mhz: u32,
}

/// What the sampler process cost, by its own reads at its end.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct SamplerCost {
    pub wall_ns: u64,
    pub reads: u64,
    pub failed_reads: u64,
    /// The process's whole CPU time, its start included.
    pub cpu_ns: u64,
    /// The reads' own time, summed.
    pub read_ns: u64,
    pub voluntary: u64,
    pub involuntary: u64,
}

/// A stream's dense clock reads, in time order, and what they cost.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ClockTrace {
    pub reads: Vec<ClockRead>,
    pub cost: SamplerCost,
}

impl ClockTrace {
    /// The text the sampler writes on its stdout: a `cost` line, then one
    /// `at_ns mhz` line per read.
    pub fn to_text(&self) -> String {
        let c = &self.cost;
        let mut text = format!(
            "cost {} {} {} {} {} {} {}\n",
            c.wall_ns, c.reads, c.failed_reads, c.cpu_ns, c.read_ns, c.voluntary, c.involuntary
        );
        text.extend(
            self.reads
                .iter()
                .map(|read| format!("{} {}\n", read.at_ns, read.mhz)),
        );
        text
    }

    /// [`Self::to_text`]'s output, read back; the reads must be in time
    /// order.
    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines();
        let cost = lines
            .next()
            .and_then(|line| line.strip_prefix("cost "))
            .context("the trace has no cost line")?
            .split(' ')
            .map(str::parse)
            .collect::<Result<Vec<u64>, _>>()?;
        let &[wall_ns, reads, failed_reads, cpu_ns, read_ns, voluntary, involuntary] =
            cost.as_slice()
        else {
            anyhow::bail!("the cost line needs 7 numbers, not {}", cost.len());
        };
        let reads_found = lines
            .map(|line| {
                let (at, mhz) = line.split_once(' ').context("a read is two numbers")?;
                Ok(ClockRead {
                    at_ns: at.parse()?,
                    mhz: mhz.parse()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            reads_found.len() as u64 == reads,
            "the trace holds {} reads, its cost line {reads}",
            reads_found.len()
        );
        ensure!(
            reads_found.windows(2).all(|w| w[0].at_ns <= w[1].at_ns),
            "the trace's reads are out of order"
        );
        Ok(Self {
            reads: reads_found,
            cost: SamplerCost {
                wall_ns,
                reads,
                failed_reads,
                cpu_ns,
                read_ns,
                voluntary,
                involuntary,
            },
        })
    }

    /// The reads inside each of `intervals` (CLOCK_MONOTONIC ns, both ends
    /// included), interval by interval.
    pub fn inside<'t>(
        &'t self,
        intervals: &'t [(i64, i64)],
    ) -> impl Iterator<Item = &'t [ClockRead]> + 't {
        let at = |ns: i64| u64::try_from(ns).unwrap_or(0);
        intervals.iter().map(move |&(begin, end)| {
            let from = self.reads.partition_point(|r| r.at_ns < at(begin));
            let to = self.reads.partition_point(|r| r.at_ns <= at(end));
            &self.reads[from..to.max(from)]
        })
    }
}

/// The GT's clock while some of our work ran: the dense reads inside the
/// work's GPU intervals. They are a sample uniform in time, so their mean
/// is the work's time-weighted clock. A read of 0 (the GT in RC6, so none
/// of our work ran at that instant) is counted apart and left out of the
/// rest.
#[derive(Debug, Clone, Serialize)]
pub struct WorkClock {
    pub intervals: u64,
    pub reads: u64,
    pub zero_reads: u64,
    pub mean_mhz: Option<f64>,
    pub mhz: Option<Percentiles>,
    /// Shares of the nonzero reads at RPn (the floor) or below, and at RP0
    /// or above; the reads at RP0 or above.
    pub at_rpn_share: Option<f64>,
    pub at_rp0_share: Option<f64>,
    pub at_rp0_reads: u64,
    /// Intervals with a read at RP0 or above, and with no nonzero read.
    pub intervals_at_rp0: u64,
    pub unread_intervals: u64,
}

impl WorkClock {
    pub fn of(
        trace: &ClockTrace,
        intervals: &[(i64, i64)],
        rpn_mhz: Option<u32>,
        rp0_mhz: Option<u32>,
    ) -> Self {
        let at_rp0 = |mhz: f64| rp0_mhz.is_some_and(|rp0| mhz >= f64::from(rp0));
        let mut running = Vec::new();
        let (mut reads, mut intervals_at_rp0, mut unread_intervals) = (0, 0, 0);
        for inside in trace.inside(intervals) {
            reads += inside.len() as u64;
            let before = running.len();
            running.extend(
                inside
                    .iter()
                    .filter(|read| read.mhz > 0)
                    .map(|read| f64::from(read.mhz)),
            );
            let interval = &running[before..];
            unread_intervals += u64::from(interval.is_empty());
            intervals_at_rp0 += u64::from(interval.iter().any(|&mhz| at_rp0(mhz)));
        }
        let count = running.len();
        let share = |hits: usize| (count > 0).then(|| hits as f64 / count as f64);
        let at_rp0_reads = running.iter().filter(|&&mhz| at_rp0(mhz)).count();
        let at_rpn =
            rpn_mhz.map(|rpn| running.iter().filter(|&&mhz| mhz <= f64::from(rpn)).count());
        Self {
            intervals: intervals.len() as u64,
            reads,
            zero_reads: reads - count as u64,
            mean_mhz: share(1).map(|_| running.iter().sum::<f64>() / count as f64),
            at_rpn_share: at_rpn.and_then(share),
            at_rp0_share: share(at_rp0_reads),
            at_rp0_reads: at_rp0_reads as u64,
            intervals_at_rp0,
            unread_intervals,
            mhz: Percentiles::of(running),
        }
    }

    /// W: `time_us` of work at this clock, in µs at the RP0 equivalent
    /// (time × mean clock ÷ RP0). It holds for clock-bound work: a
    /// memory-bound stretch does not shorten with the clock, so W
    /// overstates it.
    pub fn work_at_rp0_us(&self, time_us: f64, rp0_mhz: u32) -> Option<f64> {
        let mean = self.mean_mhz?;
        (rp0_mhz > 0).then(|| time_us * mean / f64::from(rp0_mhz))
    }
}

/// A dense clock sampler running beside a stream (see [`run_clock_sampler`]).
#[derive(Debug)]
pub struct ClockSampler {
    child: Child,
}

impl ClockSampler {
    pub fn start(how: &ClockSampling) -> Result<Self> {
        let child = Command::new(&how.executable)
            .args([
                "gt-clock",
                "--render-minor",
                &how.render_minor.to_string(),
                "--cpu",
                &how.bench_cpu.to_string(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .with_context(|| format!("starting {} gt-clock", how.executable.display()))?;
        Ok(Self { child })
    }

    /// Stops the sampler (closes its stdin) and takes its reads.
    pub fn finish(mut self) -> Result<ClockTrace> {
        drop(self.child.stdin.take());
        let output = self
            .child
            .wait_with_output()
            .context("waiting for gt-clock")?;
        ensure!(output.status.success(), "gt-clock ended: {}", output.status);
        ClockTrace::parse(std::str::from_utf8(&output.stdout)?)
    }
}

/// `gt-clock`: reads the clock of the GT behind `renderD<minor>` every
/// [`CLOCK_READ_PERIOD_NS`], off CPU `bench_cpu`, until its stdin closes,
/// then writes its trace ([`ClockTrace::to_text`]) on its stdout. It sleeps
/// in one epoll set holding a timerfd and stdin: nothing polls.
pub fn run_clock_sampler(drm_class_dir: &Path, minor: RenderMinor, bench_cpu: usize) -> Result<()> {
    keep_current_thread_off(bench_cpu)?;
    let act = ActualFrequency::open(drm_class_dir, minor)
        .with_context(|| format!("renderD{minor} has no gt_act_freq_mhz"))?;
    let started = monotonic_ns();
    let clock = FrameClock::start(CLOCK_READ_PERIOD_NS)?;
    let stdin = std::io::stdin();
    let events = EventSet::new()?;
    events.add(clock.as_fd(), READ_TOKEN)?;
    events.add(stdin.as_fd(), STOP_TOKEN)?;
    let mut trace = ClockTrace::default();
    let mut ready = Vec::new();
    loop {
        events.wait(&mut ready)?;
        if ready.contains(&STOP_TOKEN) {
            break;
        }
        if clock.take_expirations()? == 0 {
            continue;
        }
        let at_ns = monotonic_ns();
        match act.read_mhz() {
            Some(mhz) => trace.reads.push(ClockRead { at_ns, mhz }),
            None => trace.cost.failed_reads += 1,
        }
        trace.cost.read_ns += monotonic_ns().saturating_sub(at_ns);
    }
    let own = tasks();
    trace.cost.wall_ns = monotonic_ns().saturating_sub(started);
    trace.cost.reads = trace.reads.len() as u64;
    trace.cost.cpu_ns = process_cpu_ns();
    trace.cost.voluntary = own.iter().map(|t| t.voluntary).sum();
    trace.cost.involuntary = own.iter().map(|t| t.involuntary).sum();
    std::io::stdout()
        .lock()
        .write_all(trace.to_text().as_bytes())
        .context("writing the trace")?;
    Ok(())
}

/// Every DRM client our process holds on the device at `pdev` now.
pub fn own_clients_now(pdev: &str) -> ClientTotals {
    totals(&own_clients(pdev))
}

/// `clients`' fdinfo, each read at offset 0 into a stack buffer, summed.
fn totals(clients: &[File]) -> ClientTotals {
    let mut totals = ClientTotals::default();
    let mut buffer = [0u8; FDINFO_LIMIT];
    for file in clients {
        let Some(text) = file
            .read_at(&mut buffer, 0)
            .ok()
            .and_then(|count| std::str::from_utf8(buffer.get(..count)?).ok())
        else {
            continue;
        };
        let fdinfo = Fdinfo::parse(text);
        totals.clients += 1;
        if let Some((_, ns)) = fdinfo.engines_ns().find(|(class, _)| *class == "render") {
            totals.render_ns = Some(totals.render_ns.unwrap_or(0) + ns);
        }
        let (total, resident) = fdinfo.memory_bytes();
        totals.total_bytes += total;
        totals.resident_bytes += resident;
    }
    totals
}

/// The fdinfo of each of our descriptors on the device at `pdev`, one per
/// DRM client.
fn own_clients(pdev: &str) -> Vec<File> {
    let mut clients = Vec::new();
    let mut seen = Vec::new();
    let Ok(fds) = std::fs::read_dir("/proc/self/fd") else {
        return clients;
    };
    for fd in fds.flatten() {
        let is_drm =
            std::fs::read_link(fd.path()).is_ok_and(|target| target.starts_with("/dev/dri/"));
        if !is_drm {
            continue;
        }
        let path = Path::new("/proc/self/fdinfo").join(fd.file_name());
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let fdinfo = Fdinfo::parse(&text);
        let Some(id) = fdinfo.client_id.filter(|_| fdinfo.pdev == Some(pdev)) else {
            continue;
        };
        if !seen.contains(&id) {
            if let Ok(file) = File::open(&path) {
                seen.push(id);
                clients.push(file);
            }
        }
    }
    clients
}

/// Our open file descriptors.
pub fn open_fds() -> usize {
    std::fs::read_dir("/proc/self/fd").map_or(0, |fds| fds.count())
}

/// Our process's memory now.
pub fn proc_status() -> Option<ProcStatus> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let mut status = ProcStatus::default();
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let field = match key {
            "VmRSS" => &mut status.vm_rss_kib,
            "VmHWM" => &mut status.vm_hwm_kib,
            "RssAnon" => &mut status.rss_anon_kib,
            "RssFile" => &mut status.rss_file_kib,
            "RssShmem" => &mut status.rss_shmem_kib,
            "Threads" => &mut status.threads,
            _ => continue,
        };
        let number = value.trim().trim_end_matches(" kB");
        *field = number.parse().ok()?;
    }
    Some(status)
}

/// Resets our VmHWM to the current RSS; false when the kernel refused.
pub fn reset_peak_rss() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}

/// Our threads now (a thread that exits between the reads is skipped).
pub fn tasks() -> Vec<TaskCounts> {
    let Ok(entries) = std::fs::read_dir("/proc/self/task") else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let tid = entry.file_name().to_str()?.parse().ok()?;
            let dir = entry.path();
            let schedstat = read_text(&dir.join("schedstat"))?;
            let status = std::fs::read_to_string(dir.join("status")).ok()?;
            let switches = |key: &str| -> Option<u64> {
                status
                    .lines()
                    .find_map(|line| line.strip_prefix(key))?
                    .trim()
                    .parse()
                    .ok()
            };
            Some(TaskCounts {
                tid,
                comm: read_text(&dir.join("comm")).unwrap_or_default(),
                run_ns: schedstat.split_whitespace().next()?.parse().ok()?,
                voluntary: switches("voluntary_ctxt_switches:")?,
                involuntary: switches("nonvoluntary_ctxt_switches:")?,
            })
        })
        .collect()
}

/// `/proc/loadavg`, trimmed.
pub fn load_average() -> String {
    read_text(Path::new("/proc/loadavg")).unwrap_or_default()
}

impl Sensors {
    fn find() -> Self {
        let mut sensors = Self::default();
        for zone in entries("/sys/class/thermal", "thermal_zone") {
            if read_text(&zone.join("type")).as_deref() == Some("x86_pkg_temp") {
                sensors.package = Some(zone.join("temp"));
            }
        }
        for device in entries("/sys/class/thermal", "cooling_device") {
            if let Some(kind) = read_text(&device.join("type")).filter(|k| k.contains("fan")) {
                sensors.cooling.push((kind, device.join("cur_state")));
            }
        }
        for hwmon in entries("/sys/class/hwmon", "hwmon") {
            let name = read_text(&hwmon.join("name")).unwrap_or_default();
            for input in entries(&hwmon, "") {
                let Some(file) = input.file_name().and_then(|f| f.to_str()) else {
                    continue;
                };
                let Some(stem) = file.strip_suffix("_input") else {
                    continue;
                };
                let label = read_text(&hwmon.join(format!("{stem}_label")));
                if stem.starts_with("fan") && name != "dell_smm" {
                    let label = label.unwrap_or_else(|| format!("{name} {stem}"));
                    sensors.fans.push((label, input.clone()));
                } else if sensors.package.is_none()
                    && stem.starts_with("temp")
                    && label.is_some_and(|l| l.starts_with("Package id"))
                {
                    sensors.package = Some(input.clone());
                }
            }
        }
        sensors.fans.sort();
        sensors
    }
}

/// The entries of `dir` whose names start with `prefix`, sorted.
fn entries(dir: impl AsRef<Path>, prefix: &str) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with(prefix))
                .map(|e| e.path())
                .collect()
        })
        .unwrap_or_default();
    paths.sort();
    paths
}

/// A short procfs or sysfs file, trimmed; `None` when absent or unreadable.
fn read_text(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|text| text.trim().to_owned())
}

/// A stream's heat against the idle stretch before it (G7, reported, never
/// judged): the package temperature's mean and highest reading over each
/// (the sensor jumps by tens of °C between two reads, so a first-to-last
/// drift says little), the fans' mean speeds, the highest cooling state.
#[derive(Debug, Clone, Serialize)]
pub struct ThermalOutcome {
    /// (mean, highest) in °C.
    pub idle_package_c: Option<(f64, f64)>,
    pub stream_package_c: Option<(f64, f64)>,
    /// (label, idle mean rpm, stream mean rpm).
    pub fans_mean_rpm: Vec<(String, f64, f64)>,
    pub idle_cooling_max: Option<u64>,
    pub stream_cooling_max: Option<u64>,
}

impl ThermalOutcome {
    pub fn of(idle: &[Thermal], stream: &[Thermal]) -> Self {
        let package = |samples: &[Thermal]| {
            let celsius: Vec<f64> = samples
                .iter()
                .filter_map(|s| Some(s.package_mc? as f64 / 1e3))
                .collect();
            let highest = celsius.iter().copied().reduce(f64::max)?;
            Some((celsius.iter().sum::<f64>() / celsius.len() as f64, highest))
        };
        let fan_mean = |samples: &[Thermal], label: &str| {
            let speeds: Vec<f64> = samples
                .iter()
                .flat_map(|s| &s.fans_rpm)
                .filter(|(l, _)| l == label)
                .map(|&(_, rpm)| rpm as f64)
                .collect();
            speeds.iter().sum::<f64>() / speeds.len().max(1) as f64
        };
        let cooling_max = |samples: &[Thermal]| {
            samples
                .iter()
                .flat_map(|s| &s.cooling_states)
                .map(|&(_, state)| state)
                .max()
        };
        let labels: Vec<&String> = idle
            .first()
            .map(|s| s.fans_rpm.iter().map(|(label, _)| label).collect())
            .unwrap_or_default();
        Self {
            idle_package_c: package(idle),
            stream_package_c: package(stream),
            fans_mean_rpm: labels
                .into_iter()
                .map(|label| {
                    (
                        label.clone(),
                        fan_mean(idle, label),
                        fan_mean(stream, label),
                    )
                })
                .collect(),
            idle_cooling_max: cooling_max(idle),
            stream_cooling_max: cooling_max(stream),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn our_process_reads_itself() {
        let status = proc_status().unwrap();
        assert!(status.vm_rss_kib > 0 && status.vm_hwm_kib >= status.vm_rss_kib);
        assert!(status.threads >= 1);
        let tasks = tasks();
        assert!(!tasks.is_empty());
        assert!(tasks.iter().any(|t| t.run_ns > 0));
        assert!(open_fds() >= 3);
    }

    fn trace(reads: &[(u64, u32)]) -> ClockTrace {
        ClockTrace {
            reads: reads
                .iter()
                .map(|&(at_ns, mhz)| ClockRead { at_ns, mhz })
                .collect(),
            cost: SamplerCost {
                wall_ns: 9,
                reads: reads.len() as u64,
                failed_reads: 1,
                cpu_ns: 7,
                read_ns: 5,
                voluntary: 3,
                involuntary: 2,
            },
        }
    }

    #[test]
    fn a_trace_reads_back_its_text_and_refuses_a_bad_one() {
        let sent = trace(&[(10, 0), (20, 800), (20, 1200)]);
        assert_eq!(ClockTrace::parse(&sent.to_text()).unwrap(), sent);
        assert!(ClockTrace::parse("").is_err());
        assert!(ClockTrace::parse("cost 1 2 3\n").is_err());
        assert!(ClockTrace::parse("cost 0 1 0 0 0 0 0\n").is_err());
        assert!(ClockTrace::parse("cost 0 2 0 0 0 0 0\n20 800\n10 800\n").is_err());
    }

    #[test]
    fn reads_join_the_intervals_that_hold_them() {
        let t = trace(&[
            (5, 800),
            (10, 800),
            (15, 0),
            (20, 2300),
            (30, 900),
            (40, 800),
        ]);
        let joined: Vec<Vec<u32>> = t
            .inside(&[(-3, 4), (10, 20), (21, 29), (30, 30), (35, 100)])
            .map(|reads| reads.iter().map(|r| r.mhz).collect())
            .collect();
        assert_eq!(
            joined,
            [vec![], vec![800, 0, 2300], vec![], vec![900], vec![800]]
        );
    }

    #[test]
    fn the_work_clock_leaves_out_rc6_and_weighs_the_work() {
        let t = trace(&[
            (5, 800),
            (10, 800),
            (15, 0),
            (20, 2300),
            (30, 900),
            (40, 800),
        ]);
        let clock = WorkClock::of(&t, &[(10, 20), (21, 29), (30, 40)], Some(800), Some(2300));
        assert_eq!((clock.intervals, clock.reads, clock.zero_reads), (3, 5, 1));
        assert_eq!(clock.mean_mhz, Some((800.0 + 2300.0 + 900.0 + 800.0) / 4.0));
        assert_eq!(clock.at_rpn_share, Some(0.5));
        assert_eq!((clock.at_rp0_share, clock.at_rp0_reads), (Some(0.25), 1));
        assert_eq!((clock.intervals_at_rp0, clock.unread_intervals), (1, 1));
        assert_eq!(clock.mhz.as_ref().map(|q| q.p50), Some(800.0));
        // W = time × mean clock ÷ RP0: 4.6 ms at 1200 MHz is 2.4 ms at 2300.
        assert_eq!(
            clock.work_at_rp0_us(4600.0, 2300),
            Some(4600.0 * 1200.0 / 2300.0)
        );
        assert_eq!(clock.work_at_rp0_us(4600.0, 0), None);
        let idle = WorkClock::of(&t, &[(15, 15)], Some(800), Some(2300));
        assert_eq!(
            (idle.reads, idle.zero_reads, idle.unread_intervals),
            (1, 1, 1)
        );
        assert_eq!((idle.mean_mhz, idle.at_rpn_share), (None, None));
        assert_eq!(idle.work_at_rp0_us(1000.0, 2300), None);
    }

    #[test]
    fn the_thermal_outcome_compares_with_idle() {
        let sample = |at_ns, mc, rpm, cooling: &[u64]| Thermal {
            at_ns,
            package_mc: Some(mc),
            fans_rpm: vec![("CPU Fan".to_owned(), rpm)],
            cooling_states: cooling.iter().map(|&s| ("fan".to_owned(), s)).collect(),
        };
        let idle = [sample(0, 50_000, 0, &[0]), sample(1, 49_000, 0, &[0])];
        let stream = [
            sample(2, 49_000, 1000, &[0]),
            sample(3, 53_000, 2000, &[]),
            sample(4, 55_000, 3000, &[1]),
        ];
        let outcome = ThermalOutcome::of(&idle, &stream);
        assert_eq!(outcome.idle_package_c, Some((49.5, 50.0)));
        assert_eq!(outcome.stream_package_c, Some((157.0 / 3.0, 55.0)));
        assert_eq!(outcome.fans_mean_rpm, [("CPU Fan".to_owned(), 0.0, 2000.0)]);
        assert_eq!(
            (outcome.idle_cooling_max, outcome.stream_cooling_max),
            (Some(0), Some(1))
        );
    }
}
