//! Opening a character device by its (major, minor) number, the identity the
//! media graph gives an interface, never by a path a caller assembled.
//!
//! The node name comes from `/sys/dev/char/<major>:<minor>/uevent`
//! (`DEVNAME=`); the node is opened under `/dev` with O_NOFOLLOW and then
//! checked with fstat: a character device whose st_rdev is (major, minor), or
//! refused. A node replaced between the two steps is therefore refused, not
//! used.

use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::path::{Path, PathBuf};

use rustix::fs::{FileType, Mode, OFlags};

use crate::UapiError;

/// Opens the character device (major, minor) read-write, non-blocking and
/// close-on-exec.
pub fn open_char_device(major: u32, minor: u32) -> Result<OwnedFd, UapiError> {
    open_checked(&char_device_path(major, minor)?, major, minor)
}

/// The `/dev` path of the character device (major, minor), from its
/// uevent's DEVNAME (a plain name under `/dev`, or refused). A path is only
/// a name: whoever opens it checks what it opened.
pub fn char_device_path(major: u32, minor: u32) -> Result<PathBuf, UapiError> {
    let refused = |reason| UapiError::DeviceNode {
        major,
        minor,
        reason,
    };
    let uevent = std::fs::read_to_string(format!("/sys/dev/char/{major}:{minor}/uevent"))
        .map_err(|_| refused("no uevent in /sys/dev/char"))?;
    let name = uevent
        .lines()
        .find_map(|line| line.strip_prefix("DEVNAME="))
        .ok_or_else(|| refused("the uevent has no DEVNAME"))?;
    if !is_plain_node_name(name) {
        return Err(refused("the uevent's DEVNAME is not a plain /dev name"));
    }
    Ok(Path::new("/dev").join(name))
}

/// Opens `path` and keeps it only if it is the character device
/// (major, minor).
fn open_checked(path: &Path, major: u32, minor: u32) -> Result<OwnedFd, UapiError> {
    let fd = rustix::fs::open(
        path,
        OFlags::RDWR | OFlags::NONBLOCK | OFlags::CLOEXEC | OFlags::NOFOLLOW,
        Mode::empty(),
    )
    .map_err(|errno| UapiError::DeviceOpen {
        major,
        minor,
        errno,
    })?;
    check_char_device(fd.as_fd(), major, minor)?;
    Ok(fd)
}

/// Refuses an fd that is not the character device (major, minor).
fn check_char_device(fd: BorrowedFd<'_>, major: u32, minor: u32) -> Result<(), UapiError> {
    let refused = |reason| UapiError::DeviceNode {
        major,
        minor,
        reason,
    };
    let stat = rustix::fs::fstat(fd).map_err(|errno| UapiError::DeviceOpen {
        major,
        minor,
        errno,
    })?;
    if FileType::from_raw_mode(stat.st_mode) != FileType::CharacterDevice {
        return Err(refused("the node is not a character device"));
    }
    if rustix::fs::major(stat.st_rdev) != major || rustix::fs::minor(stat.st_rdev) != minor {
        return Err(refused("the node carries another device number"));
    }
    Ok(())
}

/// A relative name of letters, digits, `_`, `-` and `/`-separated parts,
/// none of them empty, `.` or `..`.
fn is_plain_node_name(name: &str) -> bool {
    !name.is_empty()
        && name.split('/').all(|part| {
            !part.is_empty()
                && part != "."
                && part != ".."
                && part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// U2: /dev/null is 1:3; the same node under another number and a
    /// regular file are refused.
    #[test]
    fn only_the_named_character_device_is_kept() {
        let null = open_char_device(1, 3).unwrap();
        check_char_device(null.as_fd(), 1, 3).unwrap();
        assert!(matches!(
            check_char_device(null.as_fd(), 1, 5),
            Err(UapiError::DeviceNode { .. })
        ));
        assert!(matches!(
            open_checked(Path::new("/dev/null"), 1, 5),
            Err(UapiError::DeviceNode { .. })
        ));
        let regular =
            std::fs::File::open(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
        assert!(matches!(
            check_char_device(regular.as_fd(), 1, 3),
            Err(UapiError::DeviceNode { .. })
        ));
    }

    #[test]
    fn node_names_stay_under_dev() {
        for good in ["media0", "v4l-subdev12", "dri/card1", "video3"] {
            assert!(is_plain_node_name(good), "{good}");
        }
        for bad in ["", "/etc/passwd", "../etc", "a//b", "a/./b", "a b", "x\n"] {
            assert!(!is_plain_node_name(bad), "{bad:?}");
        }
    }
}
