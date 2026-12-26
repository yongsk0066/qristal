//! A view changes the *measurement* of the lattice, never the evidence
//! used by the codec. Every transported grid is read on the original plane.
use super::{origins, AddressField, LatticePolicy, LatticeTransportState};
use crate::geometry::ThreeFinderPose;
use crate::pose_graph::compute_dlt_homography;
use alloc::{vec, vec::Vec};

#[derive(Clone, Copy, PartialEq)]
pub(crate) struct AnchorPrior {
    pub weight: f64,
    pub radius: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum View {
    #[default]
    Native,
    Refined,
    Compact,
    Medium,
    Detail,
}

impl View {
    pub(crate) fn admission_us(self) -> u64 {
        match self {
            Self::Compact => 6500,
            Self::Medium | Self::Detail => 9000,
            Self::Refined | Self::Native => 6000,
        }
    }
    pub(crate) fn target(self) -> Option<f64> {
        match self {
            Self::Native | Self::Refined => None,
            Self::Compact => Some(11.),
            Self::Medium => Some(13.),
            Self::Detail => Some(super::DETAIL_MAX_PITCH),
        }
    }

    pub(crate) fn tree_tag(self) -> &'static str {
        match self {
            Self::Refined => "lattice-refined-tree",
            Self::Compact => "lattice-compact-tree",
            Self::Medium => "lattice-medium-tree",
            Self::Detail => "lattice-detail-tree",
            Self::Native => "lattice-native-tree",
        }
    }

    // The larger penalty compensates for the measured response of the
    // fitted reliability on an intermediate detector octave. This is a
    // proposal hyperparameter, never a hard boundary or certified capacity.
    pub(crate) fn prior(self, policy: LatticePolicy) -> AnchorPrior {
        let (weight, radius) = match (policy, self) {
            (LatticePolicy::Analytic, _) | (_, View::Detail) => (160., 4.),
            (_, View::Medium) => (1200., 4.),
            _ => (160., 6.),
        };
        AnchorPrior { weight, radius }
    }

    pub(crate) fn prior_tag(
        view: Option<Self>,
        policy: LatticePolicy,
        sparse: bool,
    ) -> &'static str {
        #[cfg(feature = "learned-lattice")]
        if policy.adaptive() {
            return match (view, sparse) {
                (None, _) => "lattice-joint",
                (Some(Self::Native), true) => "lattice-joint-native-sparse",
                (Some(Self::Native), false) => "lattice-joint-native",
                (Some(Self::Compact), true) => "lattice-joint-compact-sparse",
                (Some(Self::Compact), false) => "lattice-joint-compact",
                (Some(Self::Medium), true) => "lattice-joint-medium-sparse",
                (Some(Self::Medium), false) => "lattice-joint-medium",
                (Some(Self::Detail), true) => "lattice-joint-detail-sparse",
                (Some(Self::Detail), false) => "lattice-joint-detail",
                (Some(Self::Refined), true) => "lattice-joint-refined-sparse",
                (Some(Self::Refined), false) => "lattice-joint-refined",
            };
        }
        let Some(view) = view else {
            // Historical, unanchored proposals do not imply a detector scale.
            #[cfg(feature = "learned-lattice")]
            if policy == LatticePolicy::Learned {
                return "lattice-learned";
            }
            return "lattice-analytic";
        };
        match (view, policy, sparse) {
            #[cfg(feature = "learned-lattice")]
            (Self::Native, LatticePolicy::Learned, false) => "lattice-learned-native",
            #[cfg(feature = "learned-lattice")]
            (Self::Native, LatticePolicy::Learned, true) => "lattice-learned-native-sparse",
            #[cfg(feature = "learned-lattice")]
            (Self::Compact, LatticePolicy::Learned, false) => "lattice-learned-compact",
            #[cfg(feature = "learned-lattice")]
            (Self::Compact, LatticePolicy::Learned, true) => "lattice-learned-compact-sparse",
            #[cfg(feature = "learned-lattice")]
            (Self::Medium, LatticePolicy::Learned, false) => "lattice-learned-medium",
            #[cfg(feature = "learned-lattice")]
            (Self::Medium, LatticePolicy::Learned, true) => "lattice-learned-medium-sparse",
            #[cfg(feature = "learned-lattice")]
            (Self::Detail, LatticePolicy::Learned, false) => "lattice-learned-detail",
            #[cfg(feature = "learned-lattice")]
            (Self::Detail, LatticePolicy::Learned, true) => "lattice-learned-detail-sparse",
            #[cfg(feature = "learned-lattice")]
            (Self::Refined, LatticePolicy::Learned, false) => "lattice-learned-refined",
            #[cfg(feature = "learned-lattice")]
            (Self::Refined, LatticePolicy::Learned, true) => "lattice-learned-refined-sparse",
            (Self::Native, _, false) => "lattice-analytic-native",
            (Self::Native, _, true) => "lattice-analytic-native-sparse",
            (Self::Compact, _, false) => "lattice-analytic-compact",
            (Self::Compact, _, true) => "lattice-analytic-compact-sparse",
            (Self::Medium, _, false) => "lattice-analytic-medium",
            (Self::Medium, _, true) => "lattice-analytic-medium-sparse",
            (Self::Detail, _, false) => "lattice-analytic-detail",
            (Self::Detail, _, true) => "lattice-analytic-detail-sparse",
            (Self::Refined, _, false) => "lattice-analytic-refined",
            (Self::Refined, _, true) => "lattice-analytic-refined-sparse",
        }
    }
}

mod coverage;
pub(crate) use coverage::Coverage;
#[cfg(feature = "learned-lattice")]
pub(crate) use coverage::Peer;

/// Detail views share an origin, a phase and a bound on area. Two targets
/// that round to the same eighth must not buy a second copy of that graph.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Window {
    #[default]
    Original,
    #[cfg(feature = "observation-study")]
    Symmetric,
    #[cfg(feature = "observation-study")]
    Enclosing,
}

impl Window {
    // Padding in *module* coordinates. Use for both resampling and the
    // active-pixel mask. Opposite role assignments swap the two ends.
    pub(super) fn padding(self) -> (f64, f64) {
        match self {
            Self::Original => (5., 4.),
            #[cfg(feature = "observation-study")]
            Self::Symmetric => (4.5, 4.5),
            #[cfg(feature = "observation-study")]
            Self::Enclosing => (5., 5.),
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ObservedScales {
    phases: u16,
    duplicate: bool,
    pub(crate) window: Window,
}
impl ObservedScales {
    pub(crate) fn claim(&mut self, ceiling: f64, pitch: f64, target: f64) -> Option<f64> {
        let floor = if ceiling < 1. { 0.5 } else { 1. };
        let scale = ceiling.min(((8. * target / pitch).round() / 8.).max(floor));
        // Thirteen distinct phases (4/8 through 16/8) fit the same mask.
        let key = 1u16 << ((scale * 8.) as u32 - 4);
        if self.phases & key != 0 {
            self.duplicate = true;
            return None;
        }
        self.phases |= key;
        Some(scale)
    }
}

pub(crate) fn order(pose: &ThreeFinderPose, remaining_us: u64) -> [View; 3] {
    let mut spans = [pose.tl.size, pose.tr.size, pose.bl.size];
    spans.sort_by(f64::total_cmp);
    order_for_widths(spans, pose.avg_finder_px, remaining_us)
}

// Empirical cost threshold shared by analytic ordering and the adaptive
// density projection. It grants an opportunity, never a time guarantee.
const TWO_VIEWS_US: u64 = 17_000;

pub(crate) fn order_for_widths(
    [small, median, large]: [f64; 3],
    mean: f64,
    remaining_us: u64,
) -> [View; 3] {
    use View::*;
    let one_compressed = small < 0.72 * median && median >= 0.88 * large;
    let scarce = remaining_us < TWO_VIEWS_US;

    // The small finder is under-resolved along one axis. Compact wins
    // on the simulator but loses independent detail on recaptured edges.
    // Try complementary phases before relying on an unscaled graph.
    if small < 43. {
        if one_compressed {
            if scarce {
                [Medium, Compact, Detail]
            } else {
                [Medium, Detail, Compact]
            }
        } else if scarce {
            [Compact, Medium, Detail]
        } else {
            [Compact, Refined, Medium]
        }
    } else if scarce {
        [Refined, Compact, Medium]
    } else if small < 0.70 * large && mean < 7. * 11. {
        if remaining_us < 28_000 {
            [Compact, Refined, Native]
        } else {
            [Compact, Refined, Detail]
        }
    } else {
        [Refined, Compact, Detail]
    }
}

/// Convert each local ring projection to a soft observation of its component's
/// *relative* address. The tree and its integer origin define one gauge.
pub(super) fn finder_constraints(
    state: &LatticeTransportState,
    prior: AnchorPrior,
    frame: &origins::Origins,
) -> Vec<(usize, [f64; 2], f64)> {
    use crate::pose_graph::map_homography;
    let (n, shifts) = (frame.n, &frame.shifts);
    let mut constraints = Vec::new();
    for f in &state.finder_rings {
        let mut corrs = Vec::new();
        for (level, ring) in f.rings.iter().enumerate() {
            let lo = level as f64;
            let hi = 7. - lo;
            for (p, uv) in ring.iter().zip([(lo, lo), (hi, lo), (hi, hi), (lo, hi)]) {
                corrs.push(((p[0], p[1]), uv));
            }
        }
        let Some(h) = compute_dlt_homography(&corrs) else {
            continue;
        };
        let offset = match f.role {
            0 => [0, 0],
            1 => [n as i32 - 7, 0],
            _ => [0, n as i32 - 7],
        };
        for (i, p) in state.pts.iter().enumerate() {
            let Some((u, v)) = map_homography(&h, p[0], p[1]) else {
                continue;
            };
            if !u.is_finite()
                || !v.is_finite()
                || (u - 3.5).abs().max((v - 3.5).abs()) > prior.radius
            {
                continue;
            }
            if (u - u.round()).abs().max((v - v.round()).abs()) > 0.26 {
                continue;
            }
            let Some((_, shift, _)) = shifts.iter().find(|x| x.0 == state.component[i]) else {
                continue;
            };
            let q = [u.round() as i32 + offset[0], v.round() as i32 + offset[1]];
            if q.iter().all(|&x| x >= 0 && x <= n as i32) {
                constraints.push((i, [0, 1].map(|c| f64::from(q[c] - shift[c])), prior.weight));
            }
        }
    }
    constraints
}

/// The phase distance bounds the perturbation that can preserve rounding.
/// A corner with at most 80% incident support is withheld even if its phase
/// is sharp. Both tests are proposal heuristics, not correctness certificates.
pub(super) fn round_field(
    state: &LatticeTransportState,
    x: &[[f64; 2]],
    offsets: &[[f64; 2]],
    assess: bool,
) -> AddressField {
    let mut reliable = if assess {
        vec![true; x.len()]
    } else {
        Vec::new()
    };
    let addresses: Vec<_> = x
        .iter()
        .zip(&state.component)
        .enumerate()
        .map(|(i, (&p, &root))| {
            [0, 1].map(|c| {
                let z = p[c] - offsets[root][c];
                if assess && (z - z.round()).abs() > 0.31 {
                    reliable[i] = false;
                }
                z.round() as i32
            })
        })
        .collect();
    if assess {
        let mut balance = vec![0i64; x.len()];
        for &(i, j, u, v, weight) in &state.edges {
            let agrees =
                addresses[j][0] - addresses[i][0] == u && addresses[j][1] - addresses[i][1] == v;
            let support = if agrees { weight } else { -4 * weight };
            balance[i] += support;
            balance[j] += support;
        }
        for (ok, b) in reliable.iter_mut().zip(balance) {
            *ok &= b > 0;
        }
    }
    AddressField {
        #[cfg(feature = "learned-lattice")]
        marginal: None,
        anchor_frame: None,
        addresses,
        reliable,
    }
}

/// The image has been measured once. A plan ranks relative addresses
/// before any payload is inspected. A second prior is optional and pays
/// for its own solve. The codec's admission and verification ledger are
/// unchanged.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plan {
    pub tree: bool,
    pub first: LatticePolicy,
    pub second: Option<LatticePolicy>,
    // A deterministic sibling plan must not consult learned peer selection.
    #[cfg(feature = "learned-lattice")]
    pub may_revisit: bool,
    pub name: &'static str,
}

pub(crate) const VIEWS: [View; 5] = [
    View::Native,
    View::Compact,
    View::Refined,
    View::Medium,
    View::Detail,
];
impl View {
    pub(crate) fn index(self) -> usize {
        match self {
            Self::Native => 0,
            Self::Compact => 1,
            Self::Refined => 2,
            Self::Medium => 3,
            Self::Detail => 4,
        }
    }
    pub(crate) fn name(self) -> &'static str {
        ["native", "compact", "refined", "medium", "detail"][self.index()]
    }
}
impl ObservedScales {
    pub(crate) fn begin(&mut self) {
        self.duplicate = false;
    }
    pub(crate) fn duplicate(&self) -> bool {
        self.duplicate
    }
}

#[cfg(feature = "learned-lattice")]
pub(crate) mod decision;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice_transport::{propose_addresses, repair_lattice_mincut, FinderAnchorRings};
    use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};

    fn graph() -> LatticeTransportState {
        // Three measured corners are collinear in the image. The finder
        // quads supply a separate two-dimensional address reference.
        LatticeTransportState {
            rough_n: 21,
            pitch_px: 8.,
            tl_center: [28., 28.],
            basis: [8., 0., 0., 8.],
            finder_rings: vec![FinderAnchorRings {
                role: 0,
                rings: core::array::from_fn(|i| {
                    let a = i as f64 * 8.;
                    let b = 56. - a;
                    [[a, a], [b, a], [b, b], [a, b]]
                }),
            }],
            pts: vec![[0., 0.], [8., 0.], [32., 0.]],
            z_norm: vec![[0., 0.], [1., 0.], [4., 0.]],
            local_frames: vec![[1., 0., 0., 1.]; 3],
            tree_addresses: vec![[0, 0], [1, 0], [2, 0]],
            component: vec![0; 3],
            edges: vec![(0, 1, 1, 0, 20), (1, 2, 1, 0, 20), (0, 2, 3, 0, 5)],
            tree_conflicts: 1,
        }
    }

    #[test]
    fn soft_constraints_respect_translation_and_do_not_change_the_dual() {
        let mut g = graph();
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let canonical = repair_lattice_mincut(&g);
        let field = |state: &LatticeTransportState| {
            propose_addresses(
                state,
                LatticePolicy::Analytic,
                &budget,
                Some(View::Refined.prior(LatticePolicy::Analytic)),
            )
            .unwrap()
            .addresses
        };
        assert_eq!(field(&g), vec![[0, 0], [1, 0], [4, 0]]);
        for address in &mut g.tree_addresses {
            address[0] += 19;
            address[1] -= 4;
        }
        assert_eq!(field(&g), vec![[19, -4], [20, -4], [23, -4]]);
        let verified = repair_lattice_mincut(&g);
        assert!(verified.dual_certified);
        assert_eq!(canonical.addresses, verified.addresses);
        assert_eq!(canonical.tight_slack_u, verified.tight_slack_u);
        assert_eq!(canonical.tight_slack_v, verified.tight_slack_v);
    }

    #[test]
    fn sparse_support_checks_both_rounding_margin_and_incident_mass() {
        let g = graph();
        let x = [[0., 0.], [1.4, 0.], [2., 0.]];
        let field = round_field(&g, &x, &[[0.; 2]], true);
        // Endpoints have 20 agreeing and 5 disagreeing. Exactly 80% is insufficient.
        assert_eq!(field.addresses, g.tree_addresses);
        assert_eq!(field.reliable, [false, false, false]);
        let field = round_field(&g, &[[0., 0.], [1.2, 0.], [2., 0.]], &[[0.; 2]], true);
        assert_eq!(field.reliable, [false, true, false]);
    }
    #[test]
    fn rounded_detector_scales_are_claimed_once_per_entry() {
        let mut phases = ObservedScales::default();
        assert_eq!(phases.claim(1.5, 8., 13.), Some(1.5));
        assert_eq!(phases.claim(1.5, 8., 15.), None);
        assert_eq!(phases.claim(1.5, 8., 11.), Some(1.375));
        assert_eq!(phases.claim(2., 6., 15.), Some(2.));
        assert_eq!(phases.claim(1., 15., 11.), Some(1.));
        assert_eq!(phases.claim(0.875, 18., 11.), Some(0.625));
        assert_eq!(phases.claim(0.625, 18., 13.), None);
        assert_eq!(phases.claim(0.5, 18., 13.), Some(0.5));
    }
}
