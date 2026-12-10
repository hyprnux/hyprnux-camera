//! The `graph-check` command, run as the real binary on recorded graphs:
//! one line on stdout and the exit status (0 served, 1 refused, 2 a
//! command-line mistake, 66 a file that cannot be read).
//!
//! The binary runs with an empty environment; the data folder is an empty
//! one, so that the compiled-in description files are the ones used. No
//! camera, no GPU and no socket is involved.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::PathBuf;
use std::process::{Command, Output};

const BIN: &str = env!("CARGO_BIN_EXE_hyprnux-camera-stack-tool");
/// The machine's recorded graph (2026-11-19), the capture crate's own.
const RECORDED: &str = include_str!("../../capture/tests/data/media-ctl-2026-11-19.txt");

/// A fresh folder with the graph in it: (data folder, graph file).
fn world(name: &str, graph: &str) -> (PathBuf, PathBuf) {
    let root = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
        .map_or_else(std::env::temp_dir, PathBuf::from);
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let base = root.join(format!("graph-check-{name}-{}-{stamp}", std::process::id()));
    let data = base.join("data");
    std::fs::create_dir_all(&data).expect("create the test folder");
    let file = base.join("graph.txt");
    std::fs::write(&file, graph).expect("write the graph");
    (data, file)
}

fn run(args: &[&std::ffi::OsStr]) -> Output {
    Command::new(BIN)
        .arg("graph-check")
        .args(args)
        .env_clear()
        .env("VK_ICD_FILENAMES", "/nonexistent/icd.json")
        .output()
        .expect("run the tool")
}

fn check(name: &str, graph: &str) -> (Output, String) {
    let (data, file) = world(name, graph);
    let out = run(&[file.as_os_str(), "--data-dir".as_ref(), data.as_os_str()]);
    let stdout = String::from_utf8(out.stdout.clone()).expect("utf-8");
    (out, stdout)
}

#[test]
fn a_served_graph_prints_one_served_line_and_exits_0() {
    let (out, stdout) = check("served", RECORDED);
    assert_eq!(out.status.code(), Some(0), "{stdout}");
    assert_eq!(
        stdout,
        "served ov08x40 3856x2176 ov08x40 18-0036 > Intel CVS > Intel IPU6 CSI2 4 > \
         Intel IPU6 ISYS Capture 32\n"
    );
}

#[test]
fn a_refused_graph_prints_the_sentence_and_exits_1() {
    let cut = RECORDED.replacen(
        "-> \"Intel CVS\":0 [ENABLED,IMMUTABLE]",
        "-> \"Intel CVS\":0 []",
        1,
    );
    assert_ne!(cut, RECORDED);
    let (out, stdout) = check("refused", &cut);
    assert_eq!(out.status.code(), Some(1), "{stdout}");
    assert_eq!(stdout.lines().count(), 1, "{stdout}");
    assert!(stdout.starts_with("refused: "), "{stdout}");
    assert!(stdout.contains("switched off"), "{stdout}");
}

#[test]
fn an_ipu7_graph_is_refused_for_its_driver() {
    let ipu7 = RECORDED.replacen("intel-ipu6", "intel-ipu7", 1);
    let (out, stdout) = check("ipu7", &ipu7);
    assert_eq!(out.status.code(), Some(1), "{stdout}");
    assert!(stdout.starts_with("refused: "), "{stdout}");
    assert!(stdout.contains("intel-ipu7"), "{stdout}");
}

#[test]
fn a_file_that_is_missing_or_a_mistake_has_its_own_status() {
    let (data, file) = world("missing", RECORDED);
    let gone = file.with_file_name("gone.txt");
    let out = run(&[gone.as_os_str(), "--data-dir".as_ref(), data.as_os_str()]);
    assert_eq!(out.status.code(), Some(66));
    assert!(out.stdout.is_empty());
    let out = run(&[]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("usage:"));
}
