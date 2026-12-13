//! Matrix-free, two-coordinate graph potentials. One owner per immutable
//! transport graph. A checkpoint contains geometric state only, never sampled
//! luma, LLRs, or authority to spend a second verification budget.
#[cfg(feature = "learned-lattice")]
use super::jumps;
use super::{
    observation, origins, reliability, AddressField, BudgetTracker, Displacement, LatticePolicy,
    LatticeTransportState,
};
use alloc::{boxed::Box, vec, vec::Vec};

type P = [f64; 2];
type Anchor = (usize, P, f64);

/// The inner iteration needs neither integer jumps nor posterior parameters.
/// Keep the two endpoints and the current weight contiguous. Graphs have at
/// most MAX_SITES vertices, and the chord quotient can only reduce that count.
#[derive(Clone, Copy)]
struct Row {
    i: u32,
    j: u32,
    w: f64,
}

struct Iterations {
    rows: Vec<Row>,
    residual: Vec<P>,
    direction: Vec<P>,
    product: Vec<P>,
    diagonal: Vec<f64>,
    rz: P,
    pass: u8,
    step: usize,
    done: u32,
    prepared: bool,
}

impl Iterations {
    fn new(n: usize, edges: usize) -> Self {
        assert!(u32::try_from(n).is_ok());
        Self {
            rows: Vec::with_capacity(edges),
            residual: vec![[0.; 2]; n],
            direction: vec![[0.; 2]; n],
            product: vec![[0.; 2]; n],
            diagonal: vec![0.; n],
            rz: [0.; 2],
            pass: 0,
            step: 0,
            done: 0,
            prepared: false,
        }
    }

    fn prepare<E: Displacement>(
        &mut self,
        edges: &[E],
        anchors: &[Anchor],
        x: &[P],
        model: &impl Fn(usize, P, bool) -> (f64, P),
    ) {
        self.rows.clear();
        let residual = &mut self.residual;
        let diagonal = &mut self.diagonal;
        residual.fill([0.; 2]);
        diagonal.fill(0.);
        for (k, edge) in edges.iter().enumerate() {
            let (i, j) = edge.ends();
            let [u, v] = edge.jump();
            let err = [
                x[j][0] - x[i][0] - f64::from(u),
                x[j][1] - x[i][1] - f64::from(v),
            ];
            let (w, force) = model(k, err, self.pass != 0);
            self.rows.push(Row {
                i: i as u32,
                j: j as u32,
                w,
            });
            diagonal[i] += w;
            diagonal[j] += w;
            for c in 0..2 {
                residual[i][c] += force[c];
                residual[j][c] -= force[c];
            }
        }
        // A = BᵀWB + Σ λ eᵢeᵢᵀ. Without anchors the right hand side on
        // each component is a zero-sum divergence. Strip its gauge later.
        for &(i, y, w) in anchors {
            diagonal[i] += w;
            for c in 0..2 {
                residual[i][c] += w * (y[c] - x[i][c]);
            }
        }
        let mut rz = [0.; 2];
        for i in 0..x.len() {
            diagonal[i] = 1. / diagonal[i].max(1.);
            for c in 0..2 {
                self.direction[i][c] = residual[i][c] * diagonal[i];
                rz[c] += residual[i][c] * self.direction[i][c];
            }
        }
        self.rz = rz;
        self.prepared = true;
    }

    /// A step commits x, residual, direction and both reductions together.
    /// Keep vertex and edge reduction order identical across suspensions.
    // Pass disjoint slices to the loop. This also keeps alias checks
    // out of the two vector reductions in optimized native builds.
    #[inline(never)]
    fn step(
        x: &mut [P],
        anchors: &[Anchor],
        residual: &mut [P],
        direction: &mut [P],
        product: &mut [P],
        diagonal: &[f64],
        rz: &mut P,
        rows: &[Row],
    ) -> bool {
        assert_eq!(x.len(), direction.len());
        assert_eq!(x.len(), residual.len());
        assert_eq!(x.len(), product.len());
        assert_eq!(x.len(), diagonal.len());
        product.fill([0.; 2]);
        let mut curvature = [0.; 2];
        for &Row { i, j, w } in rows {
            let (i, j) = (i as usize, j as usize);
            let dx = direction[i][0] - direction[j][0];
            let dy = direction[i][1] - direction[j][1];
            let fx = w * dx;
            let fy = w * dy;
            let from = product[i];
            let to = product[j];
            product[i] = [from[0] + fx, from[1] + fy];
            product[j] = [to[0] - fx, to[1] - fy];
            curvature[0] += fx * dx;
            curvature[1] += fy * dy;
        }
        for &(i, _, w) in anchors {
            for c in 0..2 {
                product[i][c] += w * direction[i][c];
                curvature[c] += w * direction[i][c] * direction[i][c];
            }
        }
        let alpha = [0, 1].map(|c| {
            if curvature[c] > 1e-14 {
                rz[c] / curvature[c]
            } else {
                0.
            }
        });
        let mut next = [0.; 2];
        for i in 0..x.len() {
            for c in 0..2 {
                x[i][c] += alpha[c] * direction[i][c];
                residual[i][c] -= alpha[c] * product[i][c];
                next[c] += residual[i][c] * residual[i][c] * diagonal[i];
            }
        }
        if next[0].max(next[1]) < 1e-8 {
            return true;
        }
        let beta = [0, 1].map(|c| next[c] / rz[c].max(1e-20));
        for i in 0..x.len() {
            for c in 0..2 {
                direction[i][c] = diagonal[i] * residual[i][c] + beta[c] * direction[i][c];
            }
        }
        *rz = next;
        false
    }

    fn advance<E: Displacement>(
        &mut self,
        edges: &[E],
        anchors: &[Anchor],
        x: &mut [P],
        steps: usize,
        budget: &BudgetTracker<'_>,
        branch: &'static str,
        model: impl Fn(usize, P, bool) -> (f64, P),
        stop_after: u32,
    ) -> bool {
        debug_assert!(steps > 0);
        while self.pass < 2 {
            if self.done >= stop_after || !budget.can_afford_us(350) {
                return false;
            }
            if !self.prepared {
                self.prepare(edges, anchors, x, &model);
                budget.completed("weights", branch, u64::from(self.pass));
                if !budget.can_afford_us(350) {
                    return false;
                }
            }
            let converged = Self::step(
                x,
                anchors,
                &mut self.residual,
                &mut self.direction,
                &mut self.product,
                &self.diagonal,
                &mut self.rz,
                &self.rows,
            );
            self.step += 1;
            self.done += 1;
            let end = converged || self.step == steps;
            if end || self.step % 8 == 0 {
                budget.completed(
                    "pcg",
                    branch,
                    (u64::from(self.pass) << 32) | self.step as u64,
                );
            }
            if end {
                self.pass += 1;
                self.step = 0;
                self.prepared = false;
            }
        }
        true
    }
}

#[cfg(feature = "learned-lattice")]
pub(super) fn integrate<E: Displacement>(
    edges: &[E],
    anchors: &[Anchor],
    x: &mut [P],
    steps: usize,
    budget: &BudgetTracker<'_>,
    model: impl Fn(usize, P, bool) -> (f64, P),
) -> Option<()> {
    Iterations::new(x.len(), edges.len())
        .advance(edges, anchors, x, steps, budget, "chord", model, u32::MAX)
        .then_some(())
}

/// Only a suspended solve is boxed. A completed field moves into the
/// appropriate proposal cache and releases the working vectors.
pub(crate) struct Progress {
    policy: LatticePolicy,
    prior: Option<observation::AnchorPrior>,
    origin: Option<origins::Origins>,
    anchors: Vec<Anchor>,
    #[cfg(feature = "learned-lattice")]
    mixture: Option<Vec<jumps::Mixture>>,
    weights: Option<Vec<f64>>,
    x: Vec<P>,
    solver: Iterations,
}

pub(crate) enum Outcome {
    Ready(AddressField),
    Interrupted,
    Inapplicable,
}

impl Progress {
    fn start(
        state: &LatticeTransportState,
        policy: LatticePolicy,
        prior: Option<observation::AnchorPrior>,
        budget: &BudgetTracker<'_>,
    ) -> Option<Self> {
        let origin = prior.map(|_| origins::select(state, &state.tree_addresses));
        let anchors = prior
            .zip(origin.as_ref())
            .map(|(a, frame)| observation::finder_constraints(state, a, frame))
            .unwrap_or_default();
        #[cfg(feature = "learned-lattice")]
        let mixture = if policy.adaptive() {
            Some(jumps::infer(state, budget)?)
        } else {
            None
        };
        let weights = if policy.calibrated() && !policy.adaptive() {
            Some(reliability::proposal_weights(state, policy, budget)?)
        } else {
            None
        };
        let x = state
            .tree_addresses
            .iter()
            .map(|p| p.map(f64::from))
            .collect();
        Some(Self {
            policy,
            prior,
            origin,
            anchors,
            #[cfg(feature = "learned-lattice")]
            mixture,
            weights,
            x,
            solver: Iterations::new(state.pts.len(), state.edges.len()),
        })
    }

    fn run(
        &mut self,
        state: &LatticeTransportState,
        budget: &BudgetTracker<'_>,
        tag: &'static str,
        stop_after: u32,
    ) -> bool {
        self.solver.advance(
            &state.edges,
            &self.anchors,
            &mut self.x,
            48,
            budget,
            tag,
            |k, e, robust| {
                let weight = state.edges[k].4 as f64;
                #[cfg(feature = "learned-lattice")]
                if let Some(rows) = &self.mixture {
                    return rows[k].majorize(e, weight, robust);
                }
                let base = self.weights.as_ref().map_or(weight, |p| p[k]);
                let w = if robust {
                    base / (0.25 * 0.25 + e[0] * e[0] + e[1] * e[1]).sqrt()
                } else {
                    base
                };
                (w, [w * e[0], w * e[1]])
            },
            stop_after,
        )
    }

    fn finish(self, state: &LatticeTransportState) -> AddressField {
        // Align each component's fractional gauge before rounding. The
        // finder observations still choose its integer origin independently.
        let mut phase = vec![[[0.; 2]; 2]; self.x.len()];
        for (p, &root) in self.x.iter().zip(&state.component) {
            for c in 0..2 {
                let (sin, cos) = (core::f64::consts::TAU * p[c]).sin_cos();
                phase[root][c][0] += sin;
                phase[root][c][1] += cos;
            }
        }
        let offsets: Vec<_> = phase
            .iter()
            .map(|v| v.map(|[sin, cos]| sin.atan2(cos) / core::f64::consts::TAU))
            .collect();
        let mut field = observation::round_field(state, &self.x, &offsets, self.prior.is_some());
        #[cfg(feature = "learned-lattice")]
        {
            field.marginal = self.mixture.map(jumps::Marginal::Observed);
        }
        field.anchor_frame = self.origin;
        field
    }
}

/// 'saved' is part of the same GraphCheckpoint as 'state'. Building a
/// different graph always constructs a fresh ChartProgress. A changed
/// policy or absolute constraint also invalidates the matrix and iterates.
pub(crate) fn solve(
    state: &LatticeTransportState,
    policy: LatticePolicy,
    budget: &BudgetTracker<'_>,
    prior: Option<observation::AnchorPrior>,
    saved: &mut Option<Box<Progress>>,
    tag: &'static str,
    record: &mut qristal_trace::DecisionRecord,
) -> Outcome {
    use Outcome::*;
    let job = saved.take();
    if state.pts.is_empty() || (state.tree_conflicts == 0 && !policy.adaptive()) {
        return Inapplicable;
    }
    let mut job = match job.filter(|p| p.policy == policy && p.prior == prior) {
        Some(p) => *p,
        None => {
            let Some(fresh) = Progress::start(state, policy, prior, budget) else {
                return Interrupted;
            };
            fresh
        }
    };
    let restored = job.solver.done;
    let ready = job.run(state, budget, tag, u32::MAX);
    let row = record.route.get_or_insert_with(Default::default);
    row.restored_steps += restored;
    row.computed_steps += job.solver.done - restored;
    if !ready {
        row.suspended_pass = job.solver.pass + 1;
        row.suspended_step = job.solver.step as u8;
        *saved = Some(Box::new(job));
        return Interrupted;
    }
    Ready(job.finish(state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_hal::{BudgetPolicy, FixedClock};

    fn graph() -> LatticeTransportState {
        let n = 72;
        let mut edges = vec![];
        for i in 0..n - 2 {
            for step in [1, 2, 9, 10] {
                let j = (i + step) % (n - 2);
                edges.push((
                    i,
                    j,
                    ((j % 9) as i32 - (i % 9) as i32) + i32::from((i + step) % 13 == 0),
                    ((j / 9) as i32 - (i / 9) as i32) - i32::from((i + step) % 17 == 0),
                    ((i * 29 + j) % 19 + 1) as i64,
                ));
            }
        }
        let tree: Vec<[i32; 2]> = (0..n).map(|i| [(i % 9) as i32, (i / 9) as i32]).collect();
        let pts: Vec<_> = tree.iter().map(|p| p.map(f64::from)).collect();
        LatticeTransportState {
            rough_n: 21,
            pitch_px: 1.,
            tl_center: [3.5; 2],
            basis: [1., 0., 0., 1.],
            finder_rings: vec![super::super::FinderAnchorRings {
                role: 0,
                rings: core::array::from_fn(|i| {
                    let a = i as f64;
                    let b = 7. - a;
                    [[a, a], [b, a], [b, b], [a, b]]
                }),
            }],
            pts: pts.clone(),
            z_norm: pts,
            local_frames: vec![[1., 0., 0., 1.]; n],
            tree_addresses: tree,
            component: (0..n).map(|i| if i < n - 2 { 0 } else { i }).collect(),
            edges,
            tree_conflicts: 4,
        }
    }

    #[test]
    fn every_krylov_boundary_reproduces_potentials_and_gauge_bitwise() {
        let g = graph();
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        for policy in [
            LatticePolicy::Native,
            LatticePolicy::Analytic,
            #[cfg(feature = "learned-lattice")]
            LatticePolicy::Learned,
            #[cfg(feature = "learned-lattice")]
            LatticePolicy::Adaptive,
        ] {
            for prior in [None, Some(observation::View::Refined.prior(policy))] {
                let fresh = || Progress::start(&g, policy, prior, &budget).unwrap();
                let mut direct = fresh();
                assert!(direct.run(&g, &budget, "test", u32::MAX));
                let mut yielded = fresh();
                for k in 0..direct.solver.done {
                    assert!(!yielded.run(&g, &budget, "test", k));
                    assert_eq!(yielded.solver.done, k);
                    let before = yielded.x.clone();
                    assert!(!yielded.run(&g, &budget, "test", k));
                    assert_eq!(yielded.x, before);
                }
                assert!(yielded.run(&g, &budget, "test", direct.solver.done));
                assert_eq!(yielded.solver.done, direct.solver.done);
                for (a, b) in direct.x.iter().zip(&yielded.x) {
                    assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
                }
                let (a, b) = (direct.finish(&g), yielded.finish(&g));
                assert_eq!(a.addresses, b.addresses);
                assert_eq!(a.reliable, b.reliable);
            }
        }
        assert_eq!(budget.evaluations(), 0);
        assert_eq!(budget.verification_ledger().trials(), 0);
    }

    #[test]
    fn handle_budget_stop_and_invalidate_changes_to_absolute_prior() {
        let state = graph();
        let b = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let mut policy = BudgetPolicy::realtime_42ms();
        policy.deadline_us = 349;
        let short = BudgetTracker::new(&FixedClock(0), policy);
        let prior = Some(observation::View::Medium.prior(LatticePolicy::Analytic));
        let new = || {
            let mut job = Progress::start(&state, LatticePolicy::Analytic, None, &b).unwrap();
            assert!(!job.run(&state, &b, "test", 7));
            Some(Box::new(job))
        };
        let mut saved = new();
        let mut row = Default::default();
        assert!(matches!(
            solve(
                &state,
                LatticePolicy::Analytic,
                &short,
                None,
                &mut saved,
                "test",
                &mut row
            ),
            Outcome::Interrupted
        ));
        let r = row.route.unwrap();
        assert_eq!(
            (
                r.restored_steps,
                r.computed_steps,
                r.suspended_pass,
                r.suspended_step
            ),
            (7, 0, 1, 7)
        );
        let mut row = Default::default();
        assert!(matches!(
            solve(
                &state,
                LatticePolicy::Analytic,
                &b,
                None,
                &mut saved,
                "test",
                &mut row
            ),
            Outcome::Ready(_)
        ));
        assert!(saved.is_none());
        assert_eq!(row.route.unwrap().restored_steps, 7);
        let mut row = Default::default();
        let mut saved = new();
        let Outcome::Ready(field) = solve(
            &state,
            LatticePolicy::Analytic,
            &b,
            prior,
            &mut saved,
            "test",
            &mut row,
        ) else {
            panic!("changed prior")
        };
        assert!(saved.is_none());
        assert_eq!(row.route.unwrap().restored_steps, 0);
        assert!(field.anchor_frame.is_some());
        assert_eq!(
            field.addresses,
            super::super::propose_addresses(&state, LatticePolicy::Analytic, &b, prior)
                .unwrap()
                .addresses
        );
    }
}
