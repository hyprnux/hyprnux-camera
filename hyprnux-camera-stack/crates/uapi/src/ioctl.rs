//! The one pointer-argument ioctl of the media, video and subdev calls.

use std::os::fd::BorrowedFd;

use rustix::ioctl::{Opcode, Updater};

use crate::UapiError;

/// Runs the ioctl `OP` on `fd` with a pointer to `value`, which the kernel
/// may read and write; a refusal becomes [`UapiError::Ioctl`] naming `call`.
///
/// # Safety
///
/// `OP` must be a request whose argument is a pointer to a `T`, laid out as
/// the kernel's struct for that request (the caller's size assertion), and
/// every pointer stored in `value` must be valid for what the kernel does
/// with it during the call.
pub(crate) unsafe fn update<const OP: Opcode, T>(
    fd: BorrowedFd<'_>,
    call: &'static str,
    value: &mut T,
) -> Result<(), UapiError> {
    // SAFETY: the caller guarantees that `OP` takes a pointer to a `T`; the
    // borrow lasts for the call only.
    let request = unsafe { Updater::<OP, T>::new(value) };
    // SAFETY: the request is well formed (above) and the caller vouches for
    // the pointers inside `value`.
    unsafe { rustix::ioctl::ioctl(fd, request) }.map_err(|errno| UapiError::Ioctl { call, errno })
}
