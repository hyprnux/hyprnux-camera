//! Folders watched by inotify, never polled (live reload, PARITY C.1-C.2):
//! one non-blocking fd for a caller's event set, readable when a file of a
//! watched kind was written, renamed in or out, or deleted in one of the
//! folders, or when a folder appeared or went.
//!
//! - **The mask.** A folder that exists is watched for
//!   `IN_CLOSE_WRITE | IN_MOVED_TO | IN_MOVED_FROM | IN_CREATE | IN_DELETE |
//!   IN_DELETE_SELF | IN_MOVE_SELF`. A save by rename arrives as
//!   `IN_MOVED_TO`. A file's `IN_CREATE` alone touches nothing: its content
//!   comes with the `IN_CLOSE_WRITE` that follows, and reading it at its
//!   creation would read it empty.
//! - **A folder that does not exist yet.** Its nearest existing parent is
//!   watched for `IN_CREATE | IN_MOVED_TO` (and for its own removal); when a
//!   folder appears there the watches are armed again, one level lower or on
//!   the folder itself. A folder that appears or goes counts as touched: the
//!   files it brought were written before its watch existed.
//! - **Coalescing.** [`FolderWatch::read`] reads until `EAGAIN` and answers
//!   which folders were touched, each once, whatever the number of events.
//!   Names without one of the wanted extensions (editor swap files, temporary
//!   names) touch nothing.
//!
//! A rename of a folder above the nearest watched one is not seen.

use std::ffi::OsStr;
use std::mem::MaybeUninit;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use rustix::fs::inotify::{self, CreateFlags, ReadFlags, WatchFlags};
use rustix::io::Errno;

use crate::error::UapiError;

/// What a folder that exists is watched for.
const FOLDER: WatchFlags = WatchFlags::CLOSE_WRITE
    .union(WatchFlags::MOVED_TO)
    .union(WatchFlags::MOVED_FROM)
    .union(WatchFlags::CREATE)
    .union(WatchFlags::DELETE)
    .union(WatchFlags::DELETE_SELF)
    .union(WatchFlags::MOVE_SELF);

/// What the nearest existing parent of a missing folder is watched for: the
/// folder (or one above it) appearing, and the parent itself going.
const PARENT: WatchFlags = WatchFlags::CREATE
    .union(WatchFlags::MOVED_TO)
    .union(WatchFlags::DELETE_SELF)
    .union(WatchFlags::MOVE_SELF);

/// The events that touch a folder when they name a file of a wanted kind.
const FILE_EVENTS: ReadFlags = ReadFlags::CLOSE_WRITE
    .union(ReadFlags::MOVED_TO)
    .union(ReadFlags::MOVED_FROM)
    .union(ReadFlags::DELETE);

/// The events after which the watches are armed again: a watch dropped by
/// the kernel, a watched folder removed or moved, a folder created, removed
/// or renamed inside a watched one.
const REARM_EVENTS: ReadFlags = ReadFlags::IGNORED
    .union(ReadFlags::DELETE_SELF)
    .union(ReadFlags::MOVE_SELF)
    .union(ReadFlags::ISDIR);

/// Passes of [`FolderWatch::arm`] before a folder that keeps appearing and
/// going between its check and its watch is given up on.
const ARM_PASSES: usize = 4;

/// The events read per `read` call: about 100 events with short names.
const EVENT_BUFFER_BYTES: usize = 4096;

/// One watch in force.
#[derive(Debug)]
struct Armed {
    wd: i32,
    path: PathBuf,
    /// The wanted folder this watch is (not a parent standing in for one).
    folder: Option<usize>,
}

/// Wanted folders, each watched itself while it exists and through its
/// nearest existing parent while it does not.
#[derive(Debug)]
pub struct FolderWatch {
    fd: OwnedFd,
    folders: Vec<PathBuf>,
    extensions: &'static [&'static str],
    armed: Vec<Armed>,
    /// Whether each wanted folder existed at the last arming.
    present: Vec<bool>,
}

impl FolderWatch {
    /// Watches `folders` for files ending in one of `extensions` (without
    /// the dot: `["toml", "yaml"]`).
    pub fn new(
        folders: Vec<PathBuf>,
        extensions: &'static [&'static str],
    ) -> Result<Self, UapiError> {
        let fd = inotify::init(CreateFlags::CLOEXEC | CreateFlags::NONBLOCK)
            .map_err(UapiError::InotifyInit)?;
        let present = vec![false; folders.len()];
        let mut watch = Self {
            fd,
            folders,
            extensions,
            armed: Vec::new(),
            present,
        };
        // The caller reads every folder once at its start: what is there
        // now is not a change.
        watch.arm()?;
        Ok(watch)
    }

    /// The wanted folders, in the order given; [`Self::read`] answers
    /// indices into it.
    pub fn folders(&self) -> &[PathBuf] {
        &self.folders
    }

    /// Reads every pending event (until `EAGAIN`) and arms the watches
    /// again where a folder appeared or went. The wanted folders touched,
    /// each once, in order; empty when nothing of a wanted kind changed.
    pub fn read(&mut self) -> Result<Vec<usize>, UapiError> {
        let mut touched = vec![false; self.folders.len()];
        let mut rearm = false;
        let mut buffer = [MaybeUninit::<u8>::uninit(); EVENT_BUFFER_BYTES];
        let mut reader = inotify::Reader::new(&self.fd, &mut buffer);
        loop {
            let event = match reader.next() {
                Ok(event) => event,
                Err(Errno::AGAIN) => break,
                Err(Errno::INTR) => continue,
                Err(errno) => return Err(UapiError::InotifyRead(errno)),
            };
            let flags = event.events();
            if flags.contains(ReadFlags::QUEUE_OVERFLOW) {
                // Events were lost: every folder is read again.
                touched.fill(true);
                rearm = true;
                continue;
            }
            rearm |= flags.intersects(REARM_EVENTS);
            if flags.contains(ReadFlags::ISDIR) || !flags.intersects(FILE_EVENTS) {
                continue;
            }
            let wanted = event
                .file_name()
                .is_some_and(|name| self.wanted(OsStr::from_bytes(name.to_bytes())));
            if !wanted {
                continue;
            }
            for armed in self.armed.iter().filter(|armed| armed.wd == event.wd()) {
                if let Some(folder) = armed.folder {
                    touched[folder] = true;
                }
            }
        }
        if rearm {
            for folder in self.arm()? {
                touched[folder] = true;
            }
        }
        Ok((0..touched.len()).filter(|&i| touched[i]).collect())
    }

    fn wanted(&self, name: &OsStr) -> bool {
        Path::new(name)
            .extension()
            .is_some_and(|ext| self.extensions.iter().any(|wanted| ext == *wanted))
    }

    /// Arms each wanted folder, or its nearest existing parent, and drops
    /// the watches no longer needed. The wanted folders that appeared or
    /// went since the last arming.
    fn arm(&mut self) -> Result<Vec<usize>, UapiError> {
        let mut pass = 0;
        let (armed, present) = loop {
            pass += 1;
            match self.arm_once() {
                Ok(done) => break done,
                // A folder went between its check and its watch: once more.
                Err(UapiError::InotifyWatch { errno, .. })
                    if pass < ARM_PASSES && matches!(errno, Errno::NOENT | Errno::NOTDIR) => {}
                Err(error) => return Err(error),
            }
        };
        for old in &self.armed {
            if !armed.iter().any(|new| new.wd == old.wd) {
                // EINVAL: the kernel already dropped it (its folder went).
                let _ = inotify::remove_watch(&self.fd, old.wd);
            }
        }
        let changed = (0..present.len())
            .filter(|&i| present[i] != self.present[i])
            .collect();
        self.armed = armed;
        self.present = present;
        Ok(changed)
    }

    /// One pass: the watch (path and mask) each wanted folder needs, masks
    /// of one path merged, then the watches added (an existing one gets its
    /// new mask).
    fn arm_once(&self) -> Result<(Vec<Armed>, Vec<bool>), UapiError> {
        let mut wanted: Vec<(PathBuf, WatchFlags, Option<usize>)> = Vec::new();
        let mut present = Vec::with_capacity(self.folders.len());
        for (index, folder) in self.folders.iter().enumerate() {
            let exists = folder.is_dir();
            present.push(exists);
            let (path, mask, own) = if exists {
                (folder.as_path(), FOLDER, Some(index))
            } else {
                let Some(parent) = folder.ancestors().skip(1).find(|p| p.is_dir()) else {
                    // A relative path with no existing ancestor: nothing to
                    // watch.
                    continue;
                };
                (parent, PARENT, None)
            };
            match wanted.iter_mut().find(|(at, ..)| at == path) {
                Some((_, merged, folder)) => {
                    *merged |= mask;
                    *folder = folder.or(own);
                }
                None => wanted.push((path.to_path_buf(), mask, own)),
            }
        }
        let mut armed = Vec::with_capacity(wanted.len());
        for (path, mask, folder) in wanted {
            let wd = inotify::add_watch(&self.fd, &path, mask | WatchFlags::ONLYDIR).map_err(
                |errno| UapiError::InotifyWatch {
                    path: path.clone(),
                    errno,
                },
            )?;
            armed.push(Armed { wd, path, folder });
        }
        Ok((armed, present))
    }

    /// The paths watched now (the wanted folders that exist, the parents
    /// standing in for the others).
    pub fn watched(&self) -> impl Iterator<Item = &Path> {
        self.armed.iter().map(|armed| armed.path.as_path())
    }
}

impl AsFd for FolderWatch {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

impl AsRawFd for FolderWatch {
    fn as_raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;

    const KINDS: &[&str] = &["toml", "yaml"];

    /// A fresh folder under the test run folder.
    fn fresh(name: &str) -> PathBuf {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("uapi-{name}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_rename_in_and_a_delete_touch_their_folder_once() {
        let root = fresh("rename");
        let presets = root.join("presets");
        fs::create_dir_all(&presets).unwrap();
        let mut watch = FolderWatch::new(vec![root.clone(), presets.clone()], KINDS).unwrap();
        assert!(watch.read().unwrap().is_empty());

        // A save by rename: the temporary name is not a wanted kind.
        let temporary = presets.join(".night.toml.part");
        fs::write(&temporary, "brightness = 0.2\n").unwrap();
        fs::rename(&temporary, presets.join("night.toml")).unwrap();
        assert_eq!(watch.read().unwrap(), [1]);
        assert!(watch.read().unwrap().is_empty());

        // Many writes, one answer.
        for n in 0..20 {
            fs::write(root.join("config.toml"), format!("# {n}\n")).unwrap();
        }
        fs::remove_file(presets.join("night.toml")).unwrap();
        assert_eq!(watch.read().unwrap(), [0, 1]);

        // Other kinds touch nothing.
        fs::write(root.join("notes.txt"), "x").unwrap();
        fs::write(root.join("config.toml.swp"), "x").unwrap();
        assert!(watch.read().unwrap().is_empty());
    }

    #[test]
    fn a_folder_created_later_is_watched_through_its_parent() {
        let root = fresh("later");
        let camera = root.join("hyprnux/camera");
        let sensors = camera.join("sensors");
        let mut watch = FolderWatch::new(vec![camera.clone(), sensors.clone()], KINDS).unwrap();
        assert_eq!(watch.watched().collect::<Vec<_>>(), [root.as_path()]);

        // Created two levels at once, then a file inside: whether the file
        // was written before or after the watch reached it, its folder is
        // read again.
        fs::create_dir_all(&sensors).unwrap();
        fs::write(sensors.join("ov08x40.toml"), "black-level = 64\n").unwrap();
        let mut touched = watch.read().unwrap();
        touched.extend(watch.read().unwrap());
        touched.dedup();
        assert!(touched.contains(&0) && touched.contains(&1), "{touched:?}");
        let mut watched: Vec<_> = watch.watched().map(Path::to_path_buf).collect();
        watched.sort();
        assert_eq!(watched, [camera.clone(), sensors.clone()]);

        // Watched itself now.
        fs::write(sensors.join("ov08x40.toml"), "black-level = 60\n").unwrap();
        assert_eq!(watch.read().unwrap(), [1]);

        // Gone again: its parent stands in, and the folder counts as
        // touched (its files went with it).
        fs::remove_file(sensors.join("ov08x40.toml")).unwrap();
        fs::remove_dir(&sensors).unwrap();
        assert_eq!(watch.read().unwrap(), [1]);
        assert_eq!(watch.watched().collect::<Vec<_>>(), [camera.as_path()]);

        // A folder moved in.
        let elsewhere = root.join("elsewhere");
        fs::create_dir_all(&elsewhere).unwrap();
        fs::write(elsewhere.join("ov08x40.toml"), "black-level = 62\n").unwrap();
        fs::rename(&elsewhere, &sensors).unwrap();
        assert_eq!(watch.read().unwrap(), [1]);
        fs::write(sensors.join("ov08x40.toml"), "black-level = 63\n").unwrap();
        assert_eq!(watch.read().unwrap(), [1]);
    }
}
