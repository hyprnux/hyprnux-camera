//! What a stream start found on this machine (SPEC 4 (ii) R0): text facts,
//! never pixels, by section (media, graph, routing, queue, format, events,
//! driver, lanes, controls, stamps, frames). The first stream's go to
//! `<state>/first-start.txt`, written once; every stream's replace
//! `<state>/streams/last.txt` at its stop. Without a state directory they
//! go to the journal only.

use std::fmt::Display;
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::Path;

/// The facts of one stream session, in the order they were found.
#[derive(Debug, Default)]
pub struct Description {
    facts: Vec<(&'static str, String)>,
}

impl Description {
    /// A new session's description, headed by the pipeline it runs on.
    pub fn new(pipeline: &str, stream: u64) -> Self {
        let mut description = Self::default();
        description.fact("stream", format_args!("{stream} on {pipeline}"));
        description
    }

    /// One fact of `section`, also written to the journal.
    pub fn fact(&mut self, section: &'static str, text: impl Display) {
        let text = text.to_string();
        note!("describe {section}: {text}");
        self.facts.push((section, text));
    }

    /// The text: each section once, in the order of its first fact.
    pub fn text(&self) -> String {
        let mut sections: Vec<&'static str> = Vec::new();
        for (section, _) in &self.facts {
            if !sections.contains(section) {
                sections.push(section);
            }
        }
        let mut out = String::new();
        for section in sections {
            out.push_str(&format!("[{section}]\n"));
            for (_, text) in self.facts.iter().filter(|(s, _)| *s == section) {
                out.push_str(text);
                out.push('\n');
            }
            out.push('\n');
        }
        out
    }

    /// Writes `first-start.txt` when it does not exist yet, and replaces
    /// `streams/last.txt` (through a temporary name, so a reader never sees
    /// half of it). A failed write is a journal line, never an error.
    pub fn write(&self, state: Option<&Path>) {
        let Some(state) = state else {
            return;
        };
        let text = self.text();
        let first = state.join("first-start.txt");
        match OpenOptions::new().write(true).create_new(true).open(&first) {
            Ok(mut file) => {
                if let Err(error) = file.write_all(text.as_bytes()) {
                    note!("{}: {error}", first.display());
                }
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
            Err(error) => note!("{}: {error}", first.display()),
        }
        let streams = state.join("streams");
        let last = streams.join("last.txt");
        let partial = streams.join("last.txt.partial");
        let written = fs::create_dir_all(&streams)
            .and_then(|()| fs::write(&partial, text.as_bytes()))
            .and_then(|()| fs::rename(&partial, &last));
        if let Err(error) = written {
            note!("{}: {error}", last.display());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sections_group_in_first_order_and_first_start_is_written_once() {
        let mut d = Description::new("fake:steady", 1);
        d.fact("media", "intel-ipu6");
        d.fact("lanes", "capture L0a");
        d.fact("media", "PCI:0000:00:05.0");
        assert_eq!(
            d.text(),
            "[stream]\n1 on fake:steady\n\n[media]\nintel-ipu6\nPCI:0000:00:05.0\n\n[lanes]\ncapture L0a\n\n"
        );
        let Some(base) = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR") else {
            return;
        };
        let dir = Path::new(&base).join(format!("describe-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        d.write(Some(&dir));
        let mut second = Description::new("fake:steady", 2);
        second.fact("lanes", "capture L1");
        second.write(Some(&dir));
        let first = fs::read_to_string(dir.join("first-start.txt")).unwrap();
        let last = fs::read_to_string(dir.join("streams/last.txt")).unwrap();
        assert!(first.contains("capture L0a"));
        assert!(last.contains("2 on fake:steady") && last.contains("capture L1"));
    }
}
