//! The device-loss injection, for tests and the fake camera only:
//! `--inject-device-loss FRAME[:submit|completion]` with
//! `--pipeline fake:<scenario>`.
//!
//! Just before the submission of the first frame whose buffer sequence is
//! FRAME or later, a loss is armed on the GPU device: at `submit` the
//! submission itself answers VK_ERROR_DEVICE_LOST, at `completion` (the
//! default) the wait for the submission does. The device then stays lost, as
//! a real one does, until the stream recreates it. The option repeats: each
//! loss is armed after the one before it struck, on the device the stream
//! recovered with. A real loss cannot be caused safely (a hung shader resets
//! the GPU under the whole desktop), so this is how the recovery is proved.
//!
//! It exists only in a build with the `fault-injection` feature, which the
//! package never enables: without it this module, the option and every call
//! to it are not compiled, and `--inject-device-loss` is an unknown argument
//! (exit 64). With the feature, `main` refuses it unless the pipeline is a
//! fake.

use hyprnux_camera_stack_gpu::LossPoint;

/// One loss to inject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Loss {
    /// The buffer sequence of the frame the loss is armed for.
    pub frame: u64,
    pub point: LossPoint,
}

impl Loss {
    /// `FRAME` or `FRAME:submit` or `FRAME:completion`, FRAME a whole buffer
    /// sequence number (the default point is the completion).
    pub fn parse(value: &str) -> Option<Loss> {
        let (frame, point) = match value.split_once(':') {
            Some((frame, "submit")) => (frame, LossPoint::Submit),
            Some((frame, "completion")) => (frame, LossPoint::Completion),
            Some(_) => return None,
            None => (value, LossPoint::Completion),
        };
        if frame.is_empty() || !frame.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let frame = frame
            .parse::<u64>()
            .ok()
            .filter(|&frame| frame <= u64::from(u32::MAX))?;
        Some(Loss { frame, point })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_loss_reads_a_frame_and_a_point_that_defaults_to_the_completion() {
        let loss = |frame, point| Some(Loss { frame, point });
        assert_eq!(Loss::parse("100"), loss(100, LossPoint::Completion));
        assert_eq!(Loss::parse("0:submit"), loss(0, LossPoint::Submit));
        assert_eq!(
            Loss::parse("4294967295:completion"),
            loss(u64::from(u32::MAX), LossPoint::Completion)
        );
        for wrong in [
            "",
            ":",
            "x",
            "-1",
            "+1",
            "1.5",
            "4294967296",
            "1:",
            "1:wait",
            "1:Submit",
            ":submit",
            "1:submit:",
            "1,2",
        ] {
            assert_eq!(Loss::parse(wrong), None, "{wrong:?}");
        }
    }
}
