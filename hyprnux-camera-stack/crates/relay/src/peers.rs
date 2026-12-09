//! The node's links as the registry shows them, and which one to cut when
//! consumers hold the whole ring (test frame r6, point 12f).
//!
//! An output port with several links shares one set of buffers, and a
//! buffer comes back only once every linked input released it. A peer that
//! never reads (a client whose format change failed, its link still
//! active) therefore holds the whole ring, and every other consumer of the
//! node freezes for as long as that client stays connected. The flow sees
//! the symptom on its own clock, with no timer: FrameReady after FrameReady
//! goes back unqueued because no buffer came back ([`crate::flow::Notices`]
//! `starved`). The glue then cuts the link this book names.
//!
//! A cut does not always free the ring (test frame r7, T12s): buffers a
//! peer had dequeued stay with it once its link is gone, and nothing gives
//! them back to our stream. If the stall goes on after the cut, the book
//! asks for a new buffer set: the EnumFormat, Buffers and Meta params
//! announced again, then, if
//! that changed nothing, the stream connected again under the same name.
//!
//! The book is plain logic over registry events, so it is tested without
//! PipeWire.

/// One link global.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Link {
    id: u32,
    output: u32,
    input: u32,
    /// When the registry announced it (monotonic ns, the flow's clock).
    seen: u64,
}

/// What the glue does about a stall ([`Peers::starved`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Nothing (a lone consumer holds its own buffers, or every step was
    /// taken).
    Wait,
    /// Destroy this link; its peer node is now refused.
    Cut { link: u32, peer: u32 },
    /// The cut link is gone and nothing came back: a peer that dequeued
    /// buffers keeps them past its link (test frame r7, T12s). Announce the
    /// formats and the Buffers param again (r9) so PipeWire negotiates the
    /// links again and allocates a new set, and the old
    /// ring, with what the graph held, goes.
    Renegotiate,
    /// The new announce did not renegotiate: destroy the stream and connect
    /// it again under the same node.name.
    Reconnect,
}

/// How far the recovery of one stall went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Cut(u32),
    Renegotiated,
    Reconnected,
}

/// The links of the graph and the peers the relay cut.
#[derive(Debug, Default)]
pub struct Peers {
    links: Vec<Link>,
    /// Input nodes whose link was cut: a new link from our node to one of
    /// them is cut at once, until that node goes away. Without it the
    /// session manager could link the same silent peer again.
    refused: Vec<u32>,
    /// The stall being recovered (its start, as the flow gives it) and the
    /// last step taken. A buffer coming back ends the stall, and the next
    /// one has another start.
    stall: Option<(u64, Stage)>,
    /// The last link that went away: its output node and when (monotonic
    /// ns). A peer that leaves on its own (its stream disconnected, its
    /// process gone) keeps the buffers it had dequeued, as a cut one does.
    lost: Option<(u32, u64)>,
}

/// A stall that begins at most this long after one of the node's links went
/// away is taken as caused by it (1 s, as [`crate::flow::STARVED_FRAMES`] at
/// 28/1): a peer that left with most of the ring starves it within a few
/// frames, and one that left with fewer buffers starves nothing.
const LOST_BEFORE_NS: u64 = 1_000_000_000;

impl Peers {
    /// The flow's starved notice for `node`, stalled since `since`: the next
    /// step. A first cut is taken only with 2 links or more
    /// ([`Peers::culprit`]); while the cut link is still announced, the cut
    /// is asked again (PipeWire may have refused it). Once it is gone and
    /// the stall goes on, the buffer set is rebuilt: first by a new announce
    /// of the formats and the Buffers param, then by a reconnect. A stall with one link that
    /// began during or just after the loss of another link is rebuilt the
    /// same way (the peer left with the buffers). Any other stall is left
    /// alone: a lone consumer holding its buffers starves only itself.
    pub fn starved(&mut self, node: u32, since: u64) -> Step {
        let stage = self
            .stall
            .filter(|(start, _)| *start == since)
            .map(|(_, stage)| stage);
        let (step, next) = match stage {
            None => match self.culprit(node, since) {
                Some((link, peer)) => (Step::Cut { link, peer }, Some(Stage::Cut(link))),
                None if self.lost.is_some_and(|(output, when)| {
                    output == node && when.saturating_add(LOST_BEFORE_NS) >= since
                }) =>
                {
                    (Step::Renegotiate, Some(Stage::Renegotiated))
                }
                None => (Step::Wait, None),
            },
            Some(Stage::Cut(link)) => match self.links.iter().find(|l| l.id == link) {
                Some(cut) => (
                    Step::Cut {
                        link,
                        peer: cut.input,
                    },
                    Some(Stage::Cut(link)),
                ),
                None => (Step::Renegotiate, Some(Stage::Renegotiated)),
            },
            Some(Stage::Renegotiated) => (Step::Reconnect, Some(Stage::Reconnected)),
            Some(Stage::Reconnected) => (Step::Wait, Some(Stage::Reconnected)),
        };
        if let Some(next) = next {
            self.stall = Some((since, next));
        }
        step
    }

    /// A link global from `output` to `input`, announced at `now`. When the
    /// output is `node` and the input a refused peer, its id: the link to
    /// cut at once.
    pub fn added(&mut self, id: u32, output: u32, input: u32, now: u64, node: u32) -> Option<u32> {
        self.links.retain(|link| link.id != id);
        self.links.push(Link {
            id,
            output,
            input,
            seen: now,
        });
        (output == node && self.refused.contains(&input)).then_some(id)
    }

    /// A global went away at `now`: a link (booked as lost), or a node (a
    /// refused peer is forgotten).
    pub fn removed(&mut self, id: u32, now: u64) {
        if let Some(link) = self.links.iter().find(|link| link.id == id) {
            self.lost = Some((link.output, now));
        }
        self.links.retain(|link| link.id != id);
        self.refused.retain(|peer| *peer != id);
    }

    /// The links whose output is `node`.
    pub fn count(&self, node: u32) -> usize {
        self.links.iter().filter(|link| link.output == node).count()
    }

    /// Consumers held every buffer of `node` since `since`: the link to cut,
    /// with its peer, now refused. It is the newest of the node's links
    /// announced before the stall began (one announced later cannot have
    /// caused it), and only while the node has 2 links or more: a lone
    /// consumer that holds its buffers starves only itself.
    pub fn culprit(&mut self, node: u32, since: u64) -> Option<(u32, u32)> {
        if self.count(node) < 2 {
            return None;
        }
        let link = self
            .links
            .iter()
            .filter(|link| link.output == node && link.seen <= since)
            .max_by_key(|link| (link.seen, link.id))
            .copied()?;
        if !self.refused.contains(&link.input) {
            self.refused.push(link.input);
        }
        Some((link.id, link.input))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NODE: u32 = 44;

    /// The 12f case: a first follower streams, a second one links and never
    /// reads. The second link is the one cut, its peer is refused, and a
    /// new link to it is cut at once; once that node goes, it may link
    /// again.
    #[test]
    fn the_newest_link_before_the_stall_is_cut() {
        let mut peers = Peers::default();
        assert_eq!(peers.added(49, NODE, 50, 1_000, NODE), None);
        assert_eq!(peers.added(51, NODE, 48, 2_000, NODE), None);
        // Another node's link, newer, is never ours to cut.
        assert_eq!(peers.added(60, 30, 31, 2_500, NODE), None);
        // A link announced after the stall began is not its cause.
        assert_eq!(peers.added(62, NODE, 52, 9_000, NODE), None);
        assert_eq!(peers.culprit(NODE, 5_000), Some((51, 48)));
        peers.removed(51, 6_000);
        assert_eq!(peers.count(NODE), 2);
        // The session manager links the silent peer again: cut at once.
        assert_eq!(peers.added(53, NODE, 48, 10_000, NODE), Some(53));
        peers.removed(53, 10_500);
        // The peer node goes; a new node with any id links normally.
        peers.removed(48, 10_600);
        assert_eq!(peers.added(54, NODE, 48, 11_000, NODE), None);
    }

    /// Test frame r7, T12s: the silent peer dequeued buffers and keeps
    /// them, so the cut gives nothing back. The steps go cut, cut again
    /// while the link is still announced, then (link gone) renegotiate,
    /// then reconnect, then nothing more for that stall. A new stall with
    /// one link left (a lone holder) gets no step at all.
    #[test]
    fn a_cut_that_frees_nothing_rebuilds_the_buffer_set() {
        let mut peers = Peers::default();
        peers.added(49, NODE, 50, 1_000, NODE);
        peers.added(51, NODE, 48, 2_000, NODE);
        let cut = Step::Cut { link: 51, peer: 48 };
        assert_eq!(peers.starved(NODE, 5_000), cut);
        // PipeWire has not removed it yet (or refused): asked again, and no
        // other link is chosen meanwhile.
        assert_eq!(peers.starved(NODE, 5_000), cut);
        peers.removed(51, 6_000);
        assert_eq!(peers.count(NODE), 1);
        assert_eq!(peers.starved(NODE, 5_000), Step::Renegotiate);
        assert_eq!(peers.starved(NODE, 5_000), Step::Reconnect);
        assert_eq!(peers.starved(NODE, 5_000), Step::Wait);
        assert_eq!(peers.starved(NODE, 5_000), Step::Wait);
        // Buffers came back; seconds later the lone follower holds its own:
        // nothing.
        assert_eq!(peers.starved(NODE, 3_000_000_000), Step::Wait);
        assert_eq!(peers.starved(NODE, 3_000_000_000), Step::Wait);
    }

    /// A peer that leaves on its own with most of the ring (its stream
    /// disconnected while it held dequeued buffers): no link is left to
    /// cut, and the stall that follows within 1 s, or began before it left,
    /// is rebuilt as after a cut. Another node's lost link, or one lost long
    /// before the stall, leaves a lone holder alone.
    #[test]
    fn a_peer_that_leaves_with_the_ring_rebuilds_the_buffer_set() {
        const S: u64 = 1_000_000_000;
        let mut peers = Peers::default();
        peers.added(49, NODE, 50, 10 * S, NODE);
        peers.added(51, NODE, 48, 11 * S, NODE);
        peers.added(60, 30, 31, 11 * S, NODE);
        peers.removed(51, 12 * S);
        // The stall began just before the peer left (it held the ring while
        // linked, then left before the 28th frame) or soon after.
        assert_eq!(peers.starved(NODE, 12 * S - 1), Step::Renegotiate);
        assert_eq!(peers.starved(NODE, 12 * S - 1), Step::Reconnect);
        assert_eq!(peers.starved(NODE, 12 * S - 1), Step::Wait);
        assert_eq!(peers.starved(NODE, 13 * S), Step::Renegotiate);
        // Long after: a lone holder, left alone.
        assert_eq!(peers.starved(NODE, 14 * S), Step::Wait);
        // Another node's link lost: not ours.
        peers.removed(60, 20 * S);
        assert_eq!(peers.starved(NODE, 20 * S), Step::Wait);
        // Nothing was refused: the peer may link again.
        assert_eq!(peers.added(52, NODE, 48, 21 * S, NODE), None);
    }

    /// The 12f case through `starved`: the cut frees the ring, the stall
    /// ends, and no rebuild follows; a later stall of 2 links starts again
    /// from a cut.
    #[test]
    fn a_cut_that_frees_the_ring_ends_the_steps() {
        let mut peers = Peers::default();
        peers.added(49, NODE, 50, 1_000, NODE);
        peers.added(51, NODE, 48, 2_000, NODE);
        assert_eq!(peers.starved(NODE, 5_000), Step::Cut { link: 51, peer: 48 });
        peers.removed(51, 6_000);
        peers.added(57, NODE, 52, 6_000, NODE);
        assert_eq!(peers.starved(NODE, 8_000), Step::Cut { link: 57, peer: 52 });
    }

    /// A lone consumer holding its buffers is never cut, and a stall with
    /// no link announced before it names nothing.
    #[test]
    fn a_lone_consumer_is_never_cut() {
        let mut peers = Peers::default();
        assert_eq!(peers.culprit(NODE, 5_000), None);
        peers.added(49, NODE, 50, 1_000, NODE);
        assert_eq!(peers.culprit(NODE, 5_000), None);
        peers.added(51, NODE, 48, 6_000, NODE);
        assert_eq!(peers.culprit(NODE, 5_000), Some((49, 50)));
        peers.removed(49, 7_000);
        assert_eq!(peers.culprit(NODE, 7_000), None);
        // Nothing was refused but the peer of the one cut.
        assert_eq!(peers.added(55, NODE, 48, 8_000, NODE), None);
        assert_eq!(peers.added(56, NODE, 50, 8_000, NODE), Some(56));
    }
}
