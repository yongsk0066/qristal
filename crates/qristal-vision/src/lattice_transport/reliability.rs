//! Observation reliability is a proposal prior. The certified integer graph,
//! its dual capacities and the optical verification ledger stay canonical.
use super::LatticeTransportState;
use qristal_hal::BudgetTracker;

/// Immutable for the lifetime of a VisionEngine, including resumed frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LatticePolicy {
    /// Original scheduling and unmodified observation weights.
    Legacy,
    /// Compete with planar hypotheses at native resolution even for large modules.
    Native,
    /// Use local frame disagreement and adjacent cycle conflicts for relaxation.
    #[default]
    Analytic,
    /// Offline-trained local reliability with a signed region-margin loss.
    #[cfg(feature = "learned-lattice")]
    Learned,
    /// Joint integer jump candidates and conditional observation scheduling.
    #[cfg(feature = "learned-lattice")]
    Adaptive,
}

impl LatticePolicy {
    pub(crate) fn adaptive(self) -> bool {
        #[cfg(feature = "learned-lattice")]
        {
            self == Self::Adaptive
        }
        #[cfg(not(feature = "learned-lattice"))]
        {
            false
        }
    }

    pub(crate) fn calibrated(self) -> bool {
        !matches!(self, Self::Legacy | Self::Native)
    }
}

#[inline]
fn norm2(p: [f64; 2]) -> f64 {
    p[0] * p[0] + p[1] * p[1]
}

#[inline]
fn diff(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[derive(Default, Clone, Copy)]
struct Incident {
    degree: usize,
    conflicts: usize,
}
impl Incident {
    fn rate(self) -> f64 {
        self.conflicts as f64 / self.degree.max(1) as f64
    }
}

/// Reweight the *proposal* once, before either IRLS pass. The neighborhood
/// statistics must come from the same spanning forest as the integer jumps.
pub(super) fn proposal_weights(
    state: &LatticeTransportState,
    policy: LatticePolicy,
    budget: &BudgetTracker<'_>,
) -> Option<Vec<f64>> {
    let mut counts = vec![Incident::default(); state.tree_addresses.len()];
    let clash = |i: usize, j: usize, du: i32, dv: i32| {
        let [a, b] = state.tree_addresses[i];
        let [c, d] = state.tree_addresses[j];
        c - a != du || d - b != dv
    };
    for (k, &(i, j, du, dv, _)) in state.edges.iter().enumerate() {
        if k % 512 == 0 && !budget.has_time_budget() {
            return None;
        }
        let bad = usize::from(clash(i, j, du, dv));
        for p in [i, j] {
            counts[p].degree += 1;
            counts[p].conflicts += bad;
        }
    }
    let mut out = Vec::with_capacity(state.edges.len());
    for (k, &(i, j, du, dv, w)) in state.edges.iter().enumerate() {
        if k % 512 == 0 && !budget.has_time_budget() {
            return None;
        }
        let step = [f64::from(du), f64::from(dv)];
        let a = state.local_frames[i];
        let b = state.local_frames[j];
        let l = super::apply_2x2(a, step);
        let r = super::apply_2x2(b, step);
        let delta = norm2(diff(l, r));
        let [p, q] = [counts[i], counts[j]];
        let high = p.rate().max(q.rate());
        let scale = match policy {
            LatticePolicy::Analytic => (1. - high) / (1. + delta),
            #[cfg(feature = "learned-lattice")]
            LatticePolicy::Learned => {
                let dz = diff(state.z_norm[j], state.z_norm[i]);
                let area = |m: [f64; 4]| (m[0] * m[3] - m[1] * m[2]).abs();
                let features = [
                    w as f64,
                    norm2(step),
                    norm2(diff(dz, [(l[0] + r[0]) / 2., (l[1] + r[1]) / 2.])),
                    norm2(diff(dz, l)).max(norm2(diff(dz, r))),
                    delta,
                    (0..4).map(|k| (a[k] - b[k]).powi(2)).sum(),
                    norm2(dz) / norm2(step),
                    area(a).min(area(b)) / area(a).max(area(b)).max(1e-6),
                    f64::from(clash(i, j, du, dv)),
                    p.degree.min(q.degree) as f64,
                    p.degree.max(q.degree) as f64,
                    p.rate().min(q.rate()),
                    high,
                ];
                super::trained::reliability(&features.map(|x| x as f32 as f64))
            }
            _ => 1.,
        };
        out.push(
            (w as f64 * scale)
                .round_ties_even()
                .clamp(1., w.max(1) as f64),
        );
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_hal::{BudgetPolicy, FixedClock};

    fn triangle() -> LatticeTransportState {
        LatticeTransportState {
            rough_n: 21,
            pitch_px: 6.,
            tl_center: [0., 0.],
            basis: [6., 0., 0., 6.],
            finder_rings: vec![],
            pts: vec![[0., 0.], [6., 0.], [12., 0.]],
            z_norm: vec![[0., 0.], [1., 0.], [2., 0.]],
            local_frames: vec![[1., 0., 0., 1.], [1., 0., 0., 1.], [0.5, 0., 0., 1.]],
            tree_addresses: vec![[0, 0], [1, 0], [2, 0]],
            component: vec![0, 0, 0],
            edges: vec![(0, 1, 1, 0, 20), (1, 2, 1, 0, 20), (0, 2, 3, 0, 10)],
            tree_conflicts: 1,
        }
    }

    #[test]
    fn correction_is_local_and_preserves_canonical_cut() {
        let state = triangle();
        let b = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let base = super::super::repair_lattice_mincut(&state);
        assert!(base.dual_certified);
        let policies = [
            LatticePolicy::Analytic,
            #[cfg(feature = "learned-lattice")]
            LatticePolicy::Learned,
        ];
        for policy in policies {
            let w = proposal_weights(&state, policy, &b).unwrap();
            if policy == LatticePolicy::Analytic {
                assert_eq!(w, [10., 8., 2.]);
            }
            assert!(w
                .iter()
                .zip(&state.edges)
                .all(|(a, e)| (1.0..=e.4 as f64).contains(a)));
            let mut translated = state.clone();
            for v in &mut translated.tree_addresses {
                v[0] += 14;
                v[1] -= 6;
            }
            assert_eq!(w, proposal_weights(&translated, policy, &b).unwrap());
            let mut reversed = state.clone();
            for (i, j, x, y, _) in &mut reversed.edges {
                core::mem::swap(i, j);
                *x = -*x;
                *y = -*y;
            }
            assert_eq!(w, proposal_weights(&reversed, policy, &b).unwrap());
            assert!(super::super::relaxed_lattice_addresses(&state, policy, &b).is_some());
            let verified = super::super::repair_lattice_mincut(&state);
            assert!(verified.dual_certified);
            assert_eq!(verified.addresses, base.addresses);
            assert_eq!(verified.tight_slack_u, base.tight_slack_u);
            assert_eq!(verified.tight_slack_v, base.tight_slack_v);
        }
    }

    #[test]
    fn abort_does_not_publish_a_partial_weight_vector() {
        let stop = core::sync::atomic::AtomicBool::new(true);
        let b =
            BudgetTracker::with_abort(&FixedClock(0), BudgetPolicy::realtime_42ms(), Some(&stop));
        assert!(proposal_weights(&triangle(), LatticePolicy::Analytic, &b).is_none());
    }
}
