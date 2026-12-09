//! Who else uses the GPU while a stream is timed: the DRM clients of the
//! timed device, read from `/proc/<pid>/fdinfo` (the kernel's per-client
//! engine counters), so a report can say which processes shared the
//! single Intel queue during each timing run and how much engine time they
//! took from it.
//!
//! A DRM client is one open file description of a DRM node; several file
//! descriptors (and processes, after a fork) can share it, so clients are
//! keyed by the kernel's `drm-client-id`. Only clients of the timed device
//! (`drm-pdev`, the PCI address) count. Reading another process's fdinfo
//! needs the same user; processes that cannot be read are skipped, never
//! guessed. Nothing here writes or signals anything.

use std::collections::BTreeMap;
use std::path::Path;

use serde::Serialize;

/// One DRM client of the device at a moment: its engine counters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ClientSample {
    pub client_id: u64,
    pub pid: u32,
    pub comm: String,
    /// The DRM node the first descriptor seen points at.
    pub node: String,
    /// Busy nanoseconds per engine class (`drm-engine-<class>`).
    pub engines_ns: BTreeMap<String, u64>,
}

/// Every client of the device at `pdev`, by client id.
pub fn sample(pdev: &str) -> BTreeMap<u64, ClientSample> {
    let mut clients = BTreeMap::new();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return clients;
    };
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        else {
            continue;
        };
        let dir = entry.path();
        let Ok(fds) = std::fs::read_dir(dir.join("fd")) else {
            continue;
        };
        for fd in fds.flatten() {
            let Ok(target) = std::fs::read_link(fd.path()) else {
                continue;
            };
            let node = target.to_string_lossy().into_owned();
            if !node.starts_with("/dev/dri/") {
                continue;
            }
            let info = dir.join("fdinfo").join(fd.file_name());
            if let Some(client) = parse_fdinfo(&info, pid, &dir, node, pdev) {
                clients.entry(client.client_id).or_insert(client);
            }
        }
    }
    clients
}

fn parse_fdinfo(
    info: &Path,
    pid: u32,
    dir: &Path,
    node: String,
    pdev: &str,
) -> Option<ClientSample> {
    let text = std::fs::read_to_string(info).ok()?;
    let fdinfo = Fdinfo::parse(&text);
    if fdinfo.pdev != Some(pdev) {
        return None;
    }
    let comm = std::fs::read_to_string(dir.join("comm"))
        .map(|c| c.trim().to_owned())
        .unwrap_or_default();
    Some(ClientSample {
        client_id: fdinfo.client_id?,
        pid,
        comm,
        node,
        engines_ns: fdinfo
            .engines_ns()
            .map(|(class, ns)| (class.to_owned(), ns))
            .collect(),
    })
}

/// The DRM fdinfo keys read here, from one fdinfo text (the kernel's
/// `drm-usage-stats`): the client id, the PCI device, the busy time per
/// engine class and the memory per region. Parsing allocates nothing, so
/// the resource ledger reads its own clients with it on every frame.
#[derive(Debug, Clone, Copy)]
pub struct Fdinfo<'t> {
    pub client_id: Option<u64>,
    pub pdev: Option<&'t str>,
    text: &'t str,
}

impl<'t> Fdinfo<'t> {
    pub fn parse(text: &'t str) -> Self {
        let mut fdinfo = Self {
            client_id: None,
            pdev: None,
            text,
        };
        for (key, value) in fdinfo.fields() {
            match key {
                "drm-client-id" => fdinfo.client_id = value.parse().ok(),
                "drm-pdev" => fdinfo.pdev = Some(value),
                _ => {}
            }
        }
        fdinfo
    }

    fn fields(&self) -> impl Iterator<Item = (&'t str, &'t str)> {
        self.text.lines().filter_map(|line| {
            let (key, value) = line.split_once(':')?;
            Some((key, value.trim()))
        })
    }

    /// Busy nanoseconds per engine class (`drm-engine-<class>: <n> ns`).
    pub fn engines_ns(&self) -> impl Iterator<Item = (&'t str, u64)> {
        self.fields().filter_map(|(key, value)| {
            let class = key.strip_prefix("drm-engine-")?;
            Some((class, value.strip_suffix(" ns")?.parse().ok()?))
        })
    }

    /// The memory of every region, summed, in bytes: (`drm-total-*`,
    /// `drm-resident-*`), each `<n>` bytes or `<n> KiB`/`MiB`/`GiB`.
    pub fn memory_bytes(&self) -> (u64, u64) {
        let bytes = |value: &str| -> Option<u64> {
            let (number, unit) = value.split_once(' ').unwrap_or((value, ""));
            let shift = match unit {
                "" => 0,
                "KiB" => 10,
                "MiB" => 20,
                "GiB" => 30,
                _ => return None,
            };
            Some(number.parse::<u64>().ok()? << shift)
        };
        let sum = |prefix: &str| -> u64 {
            self.fields()
                .filter(|(key, _)| key.starts_with(prefix))
                .filter_map(|(_, value)| bytes(value))
                .sum()
        };
        (sum("drm-total-"), sum("drm-resident-"))
    }
}

/// One client's engine time between two samples.
#[derive(Debug, Clone, Serialize)]
pub struct ClientUse {
    pub pid: u32,
    pub comm: String,
    pub node: String,
    /// Busy nanoseconds per engine class over the interval (only classes
    /// that moved).
    pub engines_ns: BTreeMap<String, u64>,
}

/// The device's clients over an interval: who held it, and who used it.
#[derive(Debug, Clone, Default, Serialize)]
pub struct SharedUse {
    /// The interval's wall time (ns), from the caller.
    pub wall_ns: u64,
    /// Every other client present at the end (the bench's own excluded),
    /// as `comm (pid)`, sorted, with the render node's holders first.
    pub holders: Vec<String>,
    /// The other clients whose engine counters moved, with their busy time.
    pub busy: Vec<ClientUse>,
    /// Their busy time summed over clients and engines (ns): an upper bound
    /// on the time they took from the queue (engines can overlap).
    pub others_busy_ns: u64,
    /// The bench's own clients' busy time (ns), for scale.
    pub own_busy_ns: u64,
}

/// What changed between `before` and `after`, `own` being the bench's pid.
pub fn shared_use(
    before: &BTreeMap<u64, ClientSample>,
    after: &BTreeMap<u64, ClientSample>,
    own: u32,
    render_node: &str,
    wall_ns: u64,
) -> SharedUse {
    let mut out = SharedUse {
        wall_ns,
        ..SharedUse::default()
    };
    let mut holders: Vec<(bool, String)> = Vec::new();
    for (id, now) in after {
        let moved: BTreeMap<String, u64> = now
            .engines_ns
            .iter()
            .filter_map(|(class, &ns)| {
                let was = before
                    .get(id)
                    .and_then(|b| b.engines_ns.get(class))
                    .copied()
                    .unwrap_or(0);
                let delta = ns.saturating_sub(was);
                (delta > 0).then(|| (class.clone(), delta))
            })
            .collect();
        let total: u64 = moved.values().sum();
        if now.pid == own {
            out.own_busy_ns += total;
            continue;
        }
        holders.push((
            now.node != render_node,
            format!("{} ({})", now.comm, now.pid),
        ));
        if total > 0 {
            out.others_busy_ns += total;
            out.busy.push(ClientUse {
                pid: now.pid,
                comm: now.comm.clone(),
                node: now.node.clone(),
                engines_ns: moved,
            });
        }
    }
    holders.sort();
    let mut seen = std::collections::BTreeSet::new();
    out.holders = holders
        .into_iter()
        .filter_map(|(_, h)| seen.insert(h.clone()).then_some(h))
        .collect();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn client(id: u64, pid: u32, render: u64) -> (u64, ClientSample) {
        (
            id,
            ClientSample {
                client_id: id,
                pid,
                comm: format!("p{pid}"),
                node: "/dev/dri/renderD128".to_owned(),
                engines_ns: BTreeMap::from([("render".to_owned(), render)]),
            },
        )
    }

    #[test]
    fn an_fdinfo_text_gives_its_client_engines_and_memory() {
        let text = "pos:\t0\nflags:\t02100002\ndrm-driver:\ti915\ndrm-client-id:\t42\n\
                    drm-pdev:\t0000:00:02.0\ndrm-total-system0:\t3 MiB\n\
                    drm-resident-system0:\t1024 KiB\ndrm-total-stolen-system0:\t0\n\
                    drm-engine-render:\t7957752244 ns\ndrm-engine-capacity-video:\t2\n\
                    drm-engine-copy:\t0 ns\n";
        let fdinfo = Fdinfo::parse(text);
        assert_eq!(fdinfo.client_id, Some(42));
        assert_eq!(fdinfo.pdev, Some("0000:00:02.0"));
        let engines: Vec<(&str, u64)> = fdinfo.engines_ns().collect();
        assert_eq!(engines, [("render", 7_957_752_244), ("copy", 0)]);
        assert_eq!(fdinfo.memory_bytes(), (3 << 20, 1 << 20));
    }

    #[test]
    fn the_shared_use_splits_own_and_other_clients() {
        let before = BTreeMap::from([client(1, 10, 100), client(2, 20, 500)]);
        let mut card = client(4, 20, 0);
        card.1.node = "/dev/dri/card1".to_owned();
        let after = BTreeMap::from([
            client(1, 10, 160),
            client(2, 20, 500),
            client(3, 30, 7),
            card,
        ]);
        let used = shared_use(&before, &after, 10, "/dev/dri/renderD128", 1000);
        assert_eq!(used.own_busy_ns, 60);
        assert_eq!(used.others_busy_ns, 7);
        assert_eq!(used.holders, vec!["p20 (20)", "p30 (30)"]);
        assert_eq!(used.busy.len(), 1);
        assert_eq!(used.busy[0].pid, 30);
    }
}
