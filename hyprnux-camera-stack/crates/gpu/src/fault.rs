//! Device-loss injection, for the S9 bench (design, stage 1: "an injected
//! DEVICE_LOST recreates the device"). A real loss cannot be caused safely:
//! a hung shader resets the GPU under the whole desktop. So the bench arms a
//! loss on one device, and the frame path reports it at one of the two places
//! where a real loss shows ([`LossPoint`]):
//! - at a submission, `vkQueueSubmit2` is not called and VK_ERROR_DEVICE_LOST
//!   is its result;
//! - at a completion, once the CPU wait for the submission has returned, the
//!   completion's status is VK_ERROR_DEVICE_LOST (a real loss signals the
//!   completion sync_file in error, or makes vkWaitForFences return it).
//!
//! Either result goes through the mapping a real one takes, so the caller
//! gets the same `GpuError::DeviceLost` from the same call. From then on the
//! device stays lost, as a real one does: every later submission and
//! completion on it reports the loss again.
//!
//! The injector exists only with the crate's `fault-injection` feature, off by
//! default; without it the two places ask nothing and go on.

use serde::Serialize;

/// Where an injected device loss strikes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LossPoint {
    /// The next submission on the device returns VK_ERROR_DEVICE_LOST.
    Submit,
    /// The next completion on the device, after its wait, reports
    /// VK_ERROR_DEVICE_LOST.
    Completion,
}

#[cfg(feature = "fault-injection")]
pub(crate) use injector::FaultInjector;

#[cfg(feature = "fault-injection")]
mod injector {
    use std::sync::{Mutex, MutexGuard, PoisonError};

    use ash::vk;

    use super::LossPoint;
    use crate::GpuError;

    /// The armed loss of one device, and the loss once it has struck.
    #[derive(Debug, Default)]
    pub(crate) struct FaultInjector {
        state: Mutex<State>,
    }

    #[derive(Debug, Default)]
    struct State {
        armed: Option<LossPoint>,
        struck: Option<LossPoint>,
    }

    impl FaultInjector {
        /// Arms a loss at `point`. Refused while one is armed, and once the
        /// device is lost.
        pub(crate) fn arm(&self, point: LossPoint) -> Result<(), GpuError> {
            let mut state = self.lock();
            if state.struck.is_some() {
                return Err(GpuError::InjectionRefused("the device is already lost"));
            }
            if state.armed.is_some() {
                return Err(GpuError::InjectionRefused("a loss is already armed"));
            }
            state.armed = Some(point);
            Ok(())
        }

        /// The frame path at `point`: VK_ERROR_DEVICE_LOST when the armed
        /// loss strikes here, or when one struck before.
        pub(crate) fn strike(&self, point: LossPoint) -> Result<(), vk::Result> {
            let mut state = self.lock();
            if state.struck.is_some() {
                return Err(vk::Result::ERROR_DEVICE_LOST);
            }
            if state.armed == Some(point) {
                state.armed = None;
                state.struck = Some(point);
                return Err(vk::Result::ERROR_DEVICE_LOST);
            }
            Ok(())
        }

        /// Where the loss struck, once it has.
        pub(crate) fn struck(&self) -> Option<LossPoint> {
            self.lock().struck
        }

        fn lock(&self) -> MutexGuard<'_, State> {
            // Two plain fields; a panic while they were held leaves them valid.
            self.state.lock().unwrap_or_else(PoisonError::into_inner)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const LOST: Result<(), vk::Result> = Err(vk::Result::ERROR_DEVICE_LOST);

        #[test]
        fn nothing_strikes_unless_armed() {
            let injector = FaultInjector::default();
            assert_eq!(injector.strike(LossPoint::Submit), Ok(()));
            assert_eq!(injector.strike(LossPoint::Completion), Ok(()));
            assert_eq!(injector.struck(), None);
        }

        #[test]
        fn an_armed_loss_strikes_at_its_point_and_the_device_stays_lost() {
            let injector = FaultInjector::default();
            injector.arm(LossPoint::Completion).unwrap();
            // A submission passes: the loss waits for the completion.
            assert_eq!(injector.strike(LossPoint::Submit), Ok(()));
            assert_eq!(injector.strike(LossPoint::Completion), LOST);
            assert_eq!(injector.struck(), Some(LossPoint::Completion));
            // Lost for good, at both points.
            assert_eq!(injector.strike(LossPoint::Submit), LOST);
            assert_eq!(injector.strike(LossPoint::Completion), LOST);
            assert!(matches!(
                injector.arm(LossPoint::Submit),
                Err(GpuError::InjectionRefused(_))
            ));
        }

        #[test]
        fn one_loss_is_armed_at_a_time() {
            let injector = FaultInjector::default();
            injector.arm(LossPoint::Submit).unwrap();
            assert!(matches!(
                injector.arm(LossPoint::Completion),
                Err(GpuError::InjectionRefused(_))
            ));
            assert_eq!(injector.strike(LossPoint::Submit), LOST);
            assert_eq!(injector.struck(), Some(LossPoint::Submit));
        }
    }
}
