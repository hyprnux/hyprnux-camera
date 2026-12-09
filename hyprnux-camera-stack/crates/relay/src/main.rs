//! `hyprnux-camera-stack-relay`: the per-user relay that publishes the
//! Hyprnux camera in PipeWire (design section 5).
//!
//! ```text
//! hyprnux-camera-stack-relay --socket PATH
//! ```
//!
//! Its PipeWire remote comes from the standard environment
//! (XDG_RUNTIME_DIR, PIPEWIRE_RUNTIME_DIR, PIPEWIRE_REMOTE). It publishes
//! one node while its uid owns the seat's active session and the daemon
//! names a color camera; it opens the daemon's stream only while a consumer
//! is linked, and supplies the output buffers (sealed memfds and their
//! udmabuf). With HYPRNUX_CAMERA_TEST_FRAME=1 it prints the stage-2 test
//! frame's counters on stderr at each stream close and at exit.
//!
//! Exit status: 0 on SIGTERM or SIGINT, 64 on a bad command line, 76 when
//! the daemon refuses its protocol version, 1 on any other failure (the
//! PipeWire remote lost included, and logind that can no longer be
//! followed: the seat watch fails closed).

#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod ffi;
mod flow;
mod node;
mod options;
mod params;
mod peers;
mod report;
mod ring;
mod seat;

use std::process::ExitCode;

use anyhow::{bail, Context, Result};
use hyprnux_camera_stack_proto::SocketPath;

/// EX_USAGE.
const EXIT_USAGE: u8 = 64;

fn parse(mut args: impl Iterator<Item = String>) -> Result<SocketPath> {
    let mut socket = None;
    while let Some(arg) = args.next() {
        let value = args
            .next()
            .with_context(|| format!("{arg} needs a value"))?;
        match arg.as_str() {
            "--socket" => socket = Some(SocketPath::new(value)?),
            _ => bail!("unknown argument {arg:?}"),
        }
    }
    socket.context("--socket is required")
}

fn main() -> ExitCode {
    let socket = match parse(std::env::args().skip(1)) {
        Ok(socket) => socket,
        Err(error) => {
            eprintln!("hyprnux-camera-stack-relay: {error:#}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    let test_frame = std::env::var_os("HYPRNUX_CAMERA_TEST_FRAME").is_some_and(|v| v == "1");
    match node::run(socket, test_frame) {
        Ok(status) => ExitCode::from(status),
        Err(error) => {
            eprintln!("hyprnux-camera-stack-relay: {error:#}");
            ExitCode::FAILURE
        }
    }
}

/// Tests that count open descriptors run one at a time.
#[cfg(test)]
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> impl Iterator<Item = String> {
        list.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .into_iter()
    }

    /// The command line of the CLI contract, and nothing else.
    #[test]
    fn the_command_line_is_the_contract() {
        let socket = parse(args(&["--socket", "run/s"])).unwrap();
        assert_eq!(socket.as_path(), std::path::Path::new("run/s"));
        assert!(parse(args(&[])).is_err());
        assert!(parse(args(&["--socket"])).is_err());
        assert!(parse(args(&["--pipeline", "virtual"])).is_err());
        let long = "x".repeat(SocketPath::MAX_BYTES + 1);
        assert!(parse(args(&["--socket", &long])).is_err());
    }
}
