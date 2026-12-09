//! What a stream does when its device is lost (design, "Fallback ladder"):
//! the lane switch, and the output sequence that shows what the loss cost.
//!
//! A lost device ([`GpuError::is_device_lost`]) loses the frame it struck.
//! The stream then drops the device's pipelines, its imports and the device,
//! in that order, recreates the device through the adapter rule, imports the
//! same ring again and goes on at the next frame. [`LaneSwitch`] decides
//! between that and the CPU lane, L2: a second loss within
//! [`L2_LOSS_WINDOW_FRAMES`] frames of an earlier one moves the stream to L2
//! for good, as does an adapter rule that no device passes on recreation. The
//! stream is kept either way; only its lane changes.
//!
//! [`OutputSequence`] takes the frames as they are published, in order, and
//! records each gap: a loss the stream recovers from shows as one missing
//! sequence number, and nothing else should.
//!
//! The switch is the stream's, not the bench's: the ISP's stream takes it as
//! it is, with its CPU ISP as the L2 lane.

use serde::Serialize;

use crate::GpuError;

/// Two losses within this many frames move the stream to L2: a loss at
/// sequence `b` after one at `a` counts when `b - a` is below it.
pub const L2_LOSS_WINDOW_FRAMES: u64 = 300;

/// The losses within [`L2_LOSS_WINDOW_FRAMES`] that move the stream to L2.
pub const L2_LOSSES: usize = 2;

/// Where the stream's frames are processed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum StreamLane {
    /// On the GPU, through the adapter rule's device (an L0 lane or L1).
    #[default]
    Gpu,
    /// On the CPU (L2): the stream stays, no GPU is used again.
    L2,
}

/// What the stream does after a device loss.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Recovery {
    /// Drop the pipelines, the imports and the device, recreate the device
    /// through the adapter rule, import the ring again, go on at the next
    /// frame.
    RecreateDevice,
    /// Drop them likewise, and go on at the next frame on L2.
    MoveToL2,
}

/// Why the stream moved to L2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum L2Reason {
    /// [`L2_LOSSES`] device losses within [`L2_LOSS_WINDOW_FRAMES`] frames.
    RepeatedDeviceLoss,
    /// No device passed the adapter rule when the device was recreated.
    NoAdapterPassed,
}

/// One device loss, as the switch took it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct DeviceLoss {
    /// The output sequence number of the frame the loss struck.
    pub sequence: u64,
    pub recovery: Recovery,
}

/// The stream's lane, and the losses that decided it.
#[derive(Debug, Clone, Default)]
pub struct LaneSwitch {
    lane: StreamLane,
    losses: Vec<DeviceLoss>,
    l2_reason: Option<L2Reason>,
}

impl LaneSwitch {
    /// A stream on the GPU, with no loss yet.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn lane(&self) -> StreamLane {
        self.lane
    }

    /// Every loss taken so far, in sequence order.
    pub fn losses(&self) -> &[DeviceLoss] {
        &self.losses
    }

    /// Why the stream is on L2; `None` while it is on the GPU.
    pub fn l2_reason(&self) -> Option<L2Reason> {
        self.l2_reason
    }

    /// Takes the loss of the frame at `sequence`: the device is recreated,
    /// or, with an earlier loss within [`L2_LOSS_WINDOW_FRAMES`], the stream
    /// moves to L2. Refused on L2 (no device is left to lose) and for a
    /// sequence not after the last loss.
    pub fn device_lost(&mut self, sequence: u64) -> Result<Recovery, GpuError> {
        if self.lane == StreamLane::L2 {
            return Err(GpuError::LaneSwitch("the stream is on L2, with no device"));
        }
        if self
            .losses
            .last()
            .is_some_and(|last| sequence <= last.sequence)
        {
            return Err(GpuError::LaneSwitch(
                "a loss must strike a frame after the last one",
            ));
        }
        let in_window = self
            .losses
            .iter()
            .filter(|earlier| sequence - earlier.sequence < L2_LOSS_WINDOW_FRAMES)
            .count()
            + 1;
        let recovery = if in_window >= L2_LOSSES {
            self.move_to_l2(L2Reason::RepeatedDeviceLoss);
            Recovery::MoveToL2
        } else {
            Recovery::RecreateDevice
        };
        self.losses.push(DeviceLoss { sequence, recovery });
        Ok(recovery)
    }

    /// No device passed the adapter rule when the device was recreated: the
    /// stream moves to L2.
    pub fn no_adapter_passed(&mut self) {
        self.move_to_l2(L2Reason::NoAdapterPassed);
    }

    fn move_to_l2(&mut self, reason: L2Reason) {
        if self.lane == StreamLane::Gpu {
            self.lane = StreamLane::L2;
            self.l2_reason = Some(reason);
        }
    }
}

/// Sequence numbers skipped between two published frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SequenceGap {
    /// The first sequence number not published.
    pub first_missing: u64,
    /// How many were not.
    pub missing: u64,
}

/// The output sequence numbers of a stream's published frames, from 0, in
/// increasing order, and the gaps between them.
#[derive(Debug, Clone, Default)]
pub struct OutputSequence {
    next: u64,
    published: u64,
    gaps: Vec<SequenceGap>,
}

impl OutputSequence {
    /// A stream that has published nothing; its first frame is sequence 0.
    pub fn new() -> Self {
        Self::default()
    }

    /// Publishes the frame at `sequence`, and returns the gap before it when
    /// numbers were skipped. Refused for a sequence before the next one: a
    /// frame published twice or out of order.
    pub fn publish(&mut self, sequence: u64) -> Result<Option<SequenceGap>, GpuError> {
        if sequence < self.next {
            return Err(GpuError::SequenceOrder {
                sequence,
                next: self.next,
            });
        }
        let gap = (sequence > self.next).then(|| SequenceGap {
            first_missing: self.next,
            missing: sequence - self.next,
        });
        if let Some(gap) = gap {
            self.gaps.push(gap);
        }
        self.next = sequence + 1;
        self.published += 1;
        Ok(gap)
    }

    /// The sequence number the next frame should carry.
    pub fn next(&self) -> u64 {
        self.next
    }

    /// How many frames were published.
    pub fn published(&self) -> u64 {
        self.published
    }

    /// Every gap so far, in order.
    pub fn gaps(&self) -> &[SequenceGap] {
        &self.gaps
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_second_loss_within_the_window_moves_to_l2() {
        let mut switch = LaneSwitch::new();
        assert_eq!(switch.device_lost(0).unwrap(), Recovery::RecreateDevice);
        assert_eq!(switch.lane(), StreamLane::Gpu);
        assert_eq!(switch.device_lost(299).unwrap(), Recovery::MoveToL2);
        assert_eq!(switch.lane(), StreamLane::L2);
        assert_eq!(switch.l2_reason(), Some(L2Reason::RepeatedDeviceLoss));
        assert_eq!(switch.losses().len(), 2);
        // No device is left to lose.
        assert!(switch.device_lost(400).is_err());
    }

    #[test]
    fn losses_a_window_apart_recreate_the_device() {
        let mut switch = LaneSwitch::new();
        assert_eq!(switch.device_lost(0).unwrap(), Recovery::RecreateDevice);
        assert_eq!(switch.device_lost(300).unwrap(), Recovery::RecreateDevice);
        assert_eq!(switch.lane(), StreamLane::Gpu);
        // The window slides: 450 is within 300 of the loss at 300.
        assert_eq!(switch.device_lost(450).unwrap(), Recovery::MoveToL2);
        assert_eq!(switch.lane(), StreamLane::L2);
    }

    #[test]
    fn losses_are_taken_in_order() {
        let mut switch = LaneSwitch::new();
        switch.device_lost(10).unwrap();
        assert!(switch.device_lost(10).is_err());
        assert!(switch.device_lost(5).is_err());
        assert_eq!(switch.losses().len(), 1);
    }

    #[test]
    fn no_adapter_on_recreation_moves_to_l2() {
        let mut switch = LaneSwitch::new();
        switch.device_lost(10).unwrap();
        switch.no_adapter_passed();
        assert_eq!(switch.lane(), StreamLane::L2);
        assert_eq!(switch.l2_reason(), Some(L2Reason::NoAdapterPassed));
    }

    #[test]
    fn the_output_sequence_records_each_gap() {
        let mut sequence = OutputSequence::new();
        assert_eq!(sequence.publish(0).unwrap(), None);
        assert_eq!(sequence.publish(1).unwrap(), None);
        assert_eq!(
            sequence.publish(3).unwrap(),
            Some(SequenceGap {
                first_missing: 2,
                missing: 1
            })
        );
        assert!(matches!(
            sequence.publish(3),
            Err(GpuError::SequenceOrder {
                sequence: 3,
                next: 4
            })
        ));
        assert_eq!(sequence.next(), 4);
        assert_eq!(sequence.published(), 3);
        assert_eq!(sequence.gaps().len(), 1);
    }
}
