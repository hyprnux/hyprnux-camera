//! The `served` file: where the daemon says what it serves
//! and why, in the text [`ServedState::render`] gives.
//!
//! - written once the daemon listens, and again whenever its content
//!   changes (what is served, or why), never otherwise;
//! - each write is a whole new file under another name, then a rename onto
//!   `served`: a reader sees the old text or the new one, never half of one.
//!   The mode is 0600, set on the open and again before the rename;
//! - a file left by an earlier daemon is replaced by the first write;
//! - a write that fails costs one line of the journal and nothing else, the
//!   daemon goes on; the file of an earlier daemon, which would now say
//!   something false, is removed;
//! - the file is removed when the [`StateFile`] is dropped, that is when the
//!   daemon's loop returns an error or panics. The daemon has no handler
//!   for SIGTERM, so a stop by signal leaves the file; the next daemon
//!   replaces it.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use hyprnux_camera_stack_sensor::served_state::ServedState;

/// The file mode: the owner reads and writes.
const MODE: u32 = 0o600;

/// The `served` file, or nothing when no place for it was given.
pub(super) struct StateFile {
    path: Option<PathBuf>,
    /// The text the file holds now (`None`: none written by this daemon).
    last: Option<String>,
}

impl StateFile {
    pub(super) fn new(path: Option<PathBuf>) -> StateFile {
        StateFile { path, last: None }
    }

    /// Makes the file say `state`: written when its text differs from what
    /// this daemon wrote last, left alone otherwise.
    pub(super) fn keep(&mut self, state: &ServedState) {
        let Some(path) = &self.path else {
            return;
        };
        let text = state.render();
        if self.last.as_deref() == Some(text.as_str()) {
            return;
        }
        match write_whole(path, text.as_bytes()) {
            Ok(()) => self.last = Some(text),
            Err(error) => {
                self.last = None;
                let _ = fs::remove_file(path);
                note!(
                    "served state: {}: {error}; going on without the file",
                    path.display()
                );
            }
        }
    }
}

impl Drop for StateFile {
    fn drop(&mut self) {
        if let Some(path) = &self.path {
            let _ = fs::remove_file(path);
        }
    }
}

/// `bytes` as the whole content of `path`: a new file beside it, then a
/// rename. The new file's name is `path`'s with `.new` after it, so it is
/// never the socket's or the file's own.
fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut name = path.as_os_str().to_owned();
    name.push(".new");
    let new = PathBuf::from(name);
    // A leftover of a daemon that ended in the middle of a write, or
    // anything else at that name, goes first: the file is made, not reused.
    if let Err(error) = fs::remove_file(&new) {
        if error.kind() != io::ErrorKind::NotFound {
            return Err(error);
        }
    }
    if let Err(error) = fill(&new, bytes).and_then(|()| fs::rename(&new, path)) {
        let _ = fs::remove_file(&new);
        return Err(error);
    }
    Ok(())
}

/// A new file at `path` (it must not exist) with `bytes`, mode 0600.
fn fill(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(MODE)
        .open(path)?;
    file.set_permissions(fs::Permissions::from_mode(MODE))?;
    file.write_all(bytes)?;
    file.flush()
}

#[cfg(test)]
mod tests {
    use hyprnux_camera_stack_sensor::served_state::{Defaults, Reason};

    use super::*;

    fn fresh(name: &str) -> PathBuf {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("{name}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn state(reason: Reason) -> ServedState {
        ServedState {
            serves: false,
            reason,
            sensor: None,
            colour: None,
            quad: None,
            defaults: Defaults::Common,
            digital: None,
            clamp: None,
            pid: std::process::id(),
        }
    }

    fn mode(path: &Path) -> u32 {
        fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[test]
    fn the_file_holds_the_text_with_mode_0600_and_nothing_stays_beside_it() {
        let dir = fresh("state-file");
        let path = dir.join("served");
        let mut file = StateFile::new(Some(path.clone()));
        file.keep(&state(Reason::Unread));
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            state(Reason::Unread).render()
        );
        assert_eq!(mode(&path), 0o600);
        let names: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, ["served"]);
    }

    #[test]
    fn a_new_state_replaces_the_text_and_the_same_one_leaves_the_file_alone() {
        let dir = fresh("state-file-rewrite");
        let path = dir.join("served");
        let mut file = StateFile::new(Some(path.clone()));
        file.keep(&state(Reason::Unread));
        // Another file in the place of the written one: a second keep of
        // the same state does not write over it.
        fs::write(&path, "touched").unwrap();
        file.keep(&state(Reason::Unread));
        assert_eq!(fs::read_to_string(&path).unwrap(), "touched");
        file.keep(&state(Reason::Busy));
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            state(Reason::Busy).render()
        );
        assert_eq!(mode(&path), 0o600);
    }

    #[test]
    fn a_file_left_by_an_earlier_daemon_is_replaced_with_mode_0600() {
        let dir = fresh("state-file-stale");
        let path = dir.join("served");
        fs::write(&path, "serves=yes\nreason=ok\npid=1\n").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o666)).unwrap();
        // A leftover of the temporary name, too.
        fs::write(dir.join("served.new"), "half").unwrap();
        let mut file = StateFile::new(Some(path.clone()));
        file.keep(&state(Reason::NoCamera));
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            state(Reason::NoCamera).render()
        );
        assert_eq!(mode(&path), 0o600);
        assert!(!dir.join("served.new").exists());
    }

    #[test]
    fn the_file_is_removed_when_the_guard_is_dropped() {
        let dir = fresh("state-file-drop");
        let path = dir.join("served");
        let mut file = StateFile::new(Some(path.clone()));
        file.keep(&state(Reason::Unread));
        assert!(path.is_file());
        drop(file);
        assert!(!path.exists());
    }

    #[test]
    fn a_write_that_fails_does_not_stop_the_daemon() {
        // No folder to write in: the write fails, nothing panics, and the
        // text is not taken for written.
        let missing = fresh("state-file-missing")
            .join("no-such-folder")
            .join("served");
        let mut file = StateFile::new(Some(missing.clone()));
        file.keep(&state(Reason::Unread));
        assert!(!missing.exists());
        assert!(file.last.is_none());
        file.keep(&state(Reason::Busy));
        assert!(!missing.exists());
    }

    #[test]
    fn a_write_that_fails_removes_the_stale_file_it_could_not_replace() {
        let dir = fresh("state-file-stale-kept");
        let path = dir.join("served");
        fs::write(&path, "serves=yes\nreason=ok\npid=1\n").unwrap();
        // A folder with a file in it where the temporary file goes: it
        // cannot be removed as a file, so the write is refused.
        let blocked = dir.join("served.new");
        fs::create_dir_all(&blocked).unwrap();
        fs::write(blocked.join("inside"), "").unwrap();
        let mut file = StateFile::new(Some(path.clone()));
        file.keep(&state(Reason::Unread));
        assert!(!path.exists());
        assert!(blocked.is_dir());
    }

    #[test]
    fn no_place_given_writes_nothing() {
        let mut file = StateFile::new(None);
        file.keep(&state(Reason::Unread));
        assert!(file.last.is_none());
    }
}
