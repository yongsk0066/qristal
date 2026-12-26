//! Each admitted observation owns one immutable transport graph and one
//! cursor. A competing completed probe is scored only for the single
//! deep-repair slot. A paused probe cannot lose ownership in that vote.
mod receipt;
use super::GraphCheckpoint;
use alloc::{boxed::Box, collections::VecDeque};
pub(in crate::engine) use receipt::Dispatch;

/// Up to three independent acquisitions per portfolio. An angular parent
/// or a remeasured metric can suspend too. A generation check precedes
/// admitting any new observation. Never clone graph or image storage.
const PROBE_LIMIT: usize = 3;

#[derive(Default)]
pub(in crate::engine) struct Frontier {
    #[cfg(feature = "learned-lattice")]
    pub(in crate::engine) phase: Option<(
        Box<crate::lattice_transport::PhaseObservation>,
        super::View,
        u8,
    )>,
    #[cfg(feature = "learned-lattice")]
    pub(in crate::engine) refit: Option<crate::lattice_transport::observation::decision::Refit>,
    origin: Option<(u64, u64)>,
    seq: u8,
    turn: u8,
    paused: VecDeque<Box<GraphCheckpoint>>,
    /// Only graphs whose inexpensive probes finished compete here.
    repair: Option<Box<GraphCheckpoint>>,
    /// Once deep work starts, no later probe can replace its cursor.
    active: Option<Box<GraphCheckpoint>>,
}

impl Frontier {
    #[cfg(test)]
    pub(in crate::engine) fn single(g: Box<GraphCheckpoint>) -> Self {
        let mut work = Self::default();
        work.retain(g);
        work
    }

    pub(in crate::engine) fn stamp(&mut self, g: &mut super::ChartProgress) {
        if g.ordinal == 0 {
            self.seq += 1;
            g.ordinal = self.seq;
        }
    }
    pub(in crate::engine) fn last_ordinal(&self) -> u8 {
        self.seq
    }
    pub(in crate::engine) fn begin(&mut self) {
        self.turn = self.turn.saturating_add(1);
    }
    pub(in crate::engine) fn started(&self, g: &mut super::ChartProgress) {
        if g.exposure != self.turn {
            g.note_exposure();
            g.exposure = self.turn;
        }
    }
    pub(in crate::engine) fn has_other(&self) -> bool {
        #[cfg(feature = "learned-lattice")]
        if self.refit.is_some() {
            return true;
        }
        self.has_work()
    }
    pub(in crate::engine) fn has_work(&self) -> bool {
        #[cfg(feature = "learned-lattice")]
        if self.phase.is_some() {
            return true;
        }
        !self.paused.is_empty() || self.repair.is_some() || self.active.is_some()
    }
    pub(in crate::engine) fn paused(&self) -> usize {
        self.paused.len()
    }
    pub(in crate::engine) fn capacity(&self) -> bool {
        self.paused.len() < PROBE_LIMIT
    }

    /// True only if this completed probe became the owner of the
    /// repair slot. Pending probes have independent storage.
    pub(in crate::engine) fn retain(&mut self, mut g: Box<GraphCheckpoint>) -> bool {
        self.stamp(&mut g.progress);
        if g.progress.pending_probe() {
            // The dispatch loop stops creating proposals before capacity.
            debug_assert!(self.capacity());
            self.paused.push_back(g);
            false
        } else if self
            .repair
            .as_ref()
            .is_none_or(|old| g.progress.agreement > old.progress.agreement)
        {
            self.repair = Some(g);
            true
        } else {
            false
        }
    }

    pub(in crate::engine) fn next(&mut self) -> Option<Box<GraphCheckpoint>> {
        self.paused
            .pop_front()
            .or_else(|| self.active.take())
            .or_else(|| self.repair.take())
    }

    #[cfg(feature = "learned-lattice")]
    pub(in crate::engine) fn retire(&mut self, g: &super::ChartProgress) {
        // Failure to finish the parent's probe is not a completed miss.
        // Do not run, train from, or strand an unresolvable child.
        if self
            .refit
            .as_ref()
            .is_some_and(|f| f.waiting && f.parent == g.ordinal)
        {
            self.refit = None;
        }
    }

    /// A yield is not a second admission. Preserve the owner's original
    /// position and never put the same graph into the repair vote as well.
    pub(in crate::engine) fn suspend(&mut self, g: Box<GraphCheckpoint>) {
        if g.progress.pending_probe() {
            debug_assert!(self.capacity());
            self.paused.push_front(g);
        } else {
            debug_assert!(self.active.is_none());
            self.active = Some(g);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chart_atlas::{prepare_probe, ChartProgress};
    use crate::lattice_transport::{observation::View, LatticeTransportState};
    use alloc::{vec, vec::Vec};

    fn graph(signal: f32, pause: bool) -> Box<GraphCheckpoint> {
        let state = LatticeTransportState {
            rough_n: 21,
            pitch_px: 5.,
            basis: [5., 0., 0., 5.],
            tl_center: [20., 20.],
            pts: vec![[20., 20.]],
            component: vec![0],
            finder_rings: Vec::new(),
            tree_addresses: vec![[0, 0]],
            tree_conflicts: 0,
            edges: Vec::new(),
            local_frames: Vec::new(),
            z_norm: Vec::new(),
        };
        let mut progress = ChartProgress::default();
        progress.agreement = Some(signal);
        if pause {
            prepare_probe(&state, &mut progress, View::Compact);
        }
        Box::new(GraphCheckpoint { state, progress })
    }

    #[test]
    fn only_the_winning_finished_probe_sets_the_cost_of_repair() {
        let mut work = Frontier::default();
        assert!(work.retain(graph(0.8, false)));
        assert!(!work.retain(graph(0.9, true)));
        assert!(!work.retain(graph(0.6, false)));
        assert!(!work.retain(graph(0.8, false)));
        assert!(work.retain(graph(0.9, false)));
        assert!(work.next().unwrap().progress.pending_probe());
        assert_eq!(work.next().unwrap().progress.agreement, Some(0.9));
        assert!(work.next().is_none());
    }

    #[test]
    fn cross_root_handoff_preserves_an_unfinished_graph_until_a_verified_offer() {
        use crate::engine::{
            LatticeCheckpoint as Save, LatticeContinuation, LatticeImageKey, LatticeSlots,
        };
        use crate::geometry::{FinderObs, ThreeFinderPose};
        use qristal_codec::Version;

        // Registration requires contrast in each finder patch.
        fn image(key: u8) -> Vec<u8> {
            (0..64 * 64)
                .map(|i| {
                    if (i / 2 + i / 128) % 2 == 0 {
                        key
                    } else {
                        255 - key
                    }
                })
                .collect()
        }
        let bind = |key: u8| {
            move |checkpoint| {
                let f = FinderObs {
                    cx: 12.,
                    cy: 14.,
                    size: 14.,
                    score: 1.,
                    polarity: 0,
                    corners: None,
                    run_confirmed: true,
                };
                LatticeContinuation {
                    seed: crate::scheduler::HypothesisKind::ThreeFinder(ThreeFinderPose {
                        tl: f,
                        tr: f,
                        bl: f,
                        avg_finder_px: 14.,
                        est_version: Version::new(1).unwrap(),
                    }),
                    checkpoint,
                    identity: LatticeImageKey::capture(
                        2.,
                        &image(key),
                        (64, 64),
                        [(12., 14.), (40., 14.), (12., 42.)],
                    ),
                }
            }
        };
        let mut input = None;
        let mut output = None;
        let mut handoff = LatticeSlots {
            input: &mut input,
            output: &mut output,
        };
        let mut paused = Frontier::single(graph(0.22, true));
        paused.retain(graph(0.47, true));
        let first = Save::Graph(paused, Default::default());
        assert_eq!(handoff.publish(first, bind(24)), "graph");
        // A later detector can be admitted without producing a single
        // observation. Neither it nor another root gets to spend this cursor.
        for offer in [
            Save::Observe(Default::default()),
            Save::Graph(Frontier::single(graph(0.99, false)), Default::default()),
            Save::Pose,
        ] {
            assert_eq!(
                handoff.publish(offer, |_| panic!("replaced identity")),
                "kept-graph"
            );
        }
        let old = handoff.output.as_ref().unwrap();
        let Save::Graph(owned, _) = &old.checkpoint else {
            panic!()
        };
        assert_eq!(owned.paused(), 2);
        assert!(old.identity.stationary(&image(24), (64, 64)));
        assert!(!old.identity.stationary(&image(200), (64, 64)));
        let verified = Save::Measured {
            n: 21,
            xy: vec![[1., 1.]; 441],
            review: Default::default(),
            plane: None,
        };
        assert_eq!(handoff.publish(verified, bind(200)), "measured");
        assert_eq!(handoff.publish(Save::Pose, bind(24)), "kept-measured");
        assert!(handoff
            .output
            .as_ref()
            .unwrap()
            .identity
            .stationary(&image(200), (64, 64)));
    }

    #[test]
    fn two_paused_survive_a_higher_scoring_ready_graph_and_keep_fifo() {
        let mut queue = Frontier::default();
        let first = graph(0.1, true);
        let exact = first.state.pts.as_ptr();
        queue.retain(first);
        queue.retain(graph(0.2, true));
        queue.retain(graph(1., false));
        queue.begin();
        assert_eq!(queue.paused(), 2);
        let mut owner = queue.next().unwrap();
        assert_eq!(owner.state.pts.as_ptr(), exact);
        queue.started(&mut owner.progress);
        queue.suspend(owner);
        assert_eq!(queue.paused(), 2);
        let first = queue.next().unwrap();
        assert_eq!(first.progress.ordinal, 1);
        assert_eq!(first.state.pts.as_ptr(), exact);
        assert_eq!(queue.next().unwrap().progress.ordinal, 2);
        assert_eq!(queue.next().unwrap().progress.ordinal, 3);
        assert!(queue.next().is_none());
    }

    #[test]
    fn suspended_deep_continuation_is_not_a_vote_and_not_a_new_exposure() {
        let mut queue = Frontier::single(graph(0.45, false));
        queue.begin();
        let mut owner = queue.next().unwrap();
        for _ in 0..32 {
            queue.started(&mut owner.progress);
        }
        assert!(owner.progress.resumable());
        queue.suspend(owner);
        queue.retain(graph(0.95, false));
        queue.retain(graph(0.7, false));
        let mut active = queue.next().unwrap();
        assert_eq!(active.progress.ordinal, 1);
        for _ in 0..6 {
            queue.begin();
            queue.started(&mut active.progress);
            assert!(active.progress.resumable());
        }
        queue.begin();
        queue.started(&mut active.progress);
        assert!(!active.progress.resumable());
        assert!(!active.progress.finished());
        assert_eq!(queue.next().unwrap().progress.ordinal, 2);
        assert!(!queue.has_other());
    }

    #[test]
    fn capacity_is_checked_before_creating_another_pending_observation() {
        let mut queue = Frontier::default();
        for i in 0..PROBE_LIMIT {
            assert!(queue.capacity());
            queue.retain(graph(i as f32, true));
        }
        assert!(!queue.capacity());
        let active = queue.next().unwrap();
        assert!(queue.capacity());
        queue.suspend(active);
        assert!(!queue.capacity());
    }
}
