//! One detector measurement can support two different local metrics.
//! The solver only sees a complete, reindexed graph. If no graph finishes,
//! a previous detector checkpoint may advance on a verified stationary scene.
use super::GraphCheckpoint;
use crate::chart_atlas::ChartProgress;
use crate::lattice_transport::{
    AcquisitionStop, DetectedSites, LatticePolicy, LatticeSites, LatticeTransportState,
    PreparedLatticeSites,
};
use alloc::boxed::Box;
use qristal_hal::{BudgetTracker, ParallelPool};
use qristal_trace::{DecisionRecord, MetricDecision, MetricGeometry};

fn stopped(stop: AcquisitionStop) -> &'static str {
    match stop {
        AcquisitionStop::Interrupted => "interrupted",
        AcquisitionStop::Unsupported => "unsupported",
    }
}

fn conflict(g: &LatticeTransportState) -> f64 {
    g.tree_conflicts as f64 / g.edges.len().max(1) as f64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Basis {
    /// Estimate a weak finder prior, then take a robust local consensus.
    Phase,
    /// Fit the angular displacement prior. Re-measure if it conflicts.
    Angular,
    /// Reuse the detector, with no continuation or graph-local state from
    /// the failed read. A conditional refit is independent of the
    /// legacy conflict-ratio heuristic.
    #[cfg(feature = "learned-lattice")]
    Refit(crate::lattice_transport::observation::decision::Remeasure),
}
impl Basis {
    pub fn choose(policy: LatticePolicy) -> Self {
        if policy.adaptive() {
            Self::Phase
        } else {
            Self::Angular
        }
    }
}

pub(super) struct Measurement {
    pub primary: GraphCheckpoint,
    pub parent: Option<LatticeTransportState>,
}

impl Measurement {
    pub fn acquire<P: ParallelPool>(
        filtered: &PreparedLatticeSites,
        points: &DetectedSites<'_>,
        basis: Basis,
        budget: &BudgetTracker<'_>,
        pool: &P,
        policy: LatticePolicy,
        record: &mut DecisionRecord,
        capture: bool,
        stalled: &mut Option<LatticeSites>,
    ) -> Result<Self, AcquisitionStop> {
        let progress = ChartProgress::with_policy(policy);
        let direct = |state, progress| Self {
            primary: GraphCheckpoint { state, progress },
            parent: None,
        };
        #[cfg(feature = "learned-lattice")]
        let (alternative, condition) = match basis {
            Basis::Refit(mode) => (
                true,
                mode != crate::lattice_transport::observation::decision::Remeasure::Angular,
            ),
            _ => (false, false),
        };
        #[cfg(not(feature = "learned-lattice"))]
        let (alternative, condition) = (false, false);
        #[cfg(feature = "learned-lattice")]
        let progress = {
            let mut progress = progress;
            // A refit may use the analytic address prior. It is still a
            // new observation in the adaptive acquisition portfolio.
            progress.pattern_refinement = basis == Basis::Phase || alternative;
            progress
        };
        let mut trial = MetricDecision {
            alternative,
            ..Default::default()
        };
        let mut parent = None;
        let start = budget.elapsed_us();
        if basis == Basis::Angular || alternative && !condition {
            let base = filtered
                .complete(points, budget, pool)
                .and_then(|mut sites| {
                    let graph = sites.fit_transport(budget, pool);
                    if matches!(graph, Err(AcquisitionStop::Interrupted)) && !alternative {
                        *stalled = Some(sites);
                    }
                    graph
                })
                .inspect_err(|&e| {
                    if alternative {
                        trial.outcome = stopped(e);
                        trial.cost_us = budget.elapsed_us().saturating_sub(start);
                        record.metric = Some(trial);
                    }
                })?;
            trial.prior_edges = base.edges.len() as u32;
            trial.prior_conflicts = base.tree_conflicts as u32;
            if alternative {
                trial.outcome = "angular";
                trial.used = true;
                trial.cost_us = budget.elapsed_us().saturating_sub(start);
                record.metric = Some(trial);
                return Ok(direct(base, progress));
            }
            if record.previous_graphs != 0
                || conflict(&base) <= 0.07
                || !budget.can_afford_us(3000 + 2 * points.len() as u64)
            {
                return Ok(direct(base, progress));
            }
            parent = Some(base);
        }
        let start = budget.elapsed_us();
        let result = match &parent {
            Some(base) => filtered.reciprocal(base, &points.sensor, budget, pool, capture),
            #[cfg(feature = "learned-lattice")]
            None if condition => filtered.refit_phase(points, budget, pool, capture),
            None => filtered.phase_graph(points, budget, pool, capture),
        };
        trial.cost_us = budget.elapsed_us().saturating_sub(start);
        let other = match result {
            Ok(branch) => branch,
            Err(stop) => {
                trial.outcome = stopped(stop);
                record.metric = Some(trial);
                if alternative {
                    return Err(stop);
                }
                return parent.map(|g| direct(g, progress)).ok_or(stop);
            }
        };
        annotate_metric(&other, &mut trial);
        if let Some(g) = parent.as_ref() {
            if conflict(&other.graph) > conflict(g) {
                trial.outcome = "prior";
                record.metric = Some(trial);
                return parent
                    .map(|g| direct(g, progress))
                    .ok_or(AcquisitionStop::Unsupported);
            }
        }
        let method = if basis == Basis::Phase {
            "phase"
        } else {
            "reciprocal"
        };
        let primary = use_metric(other, progress, trial, method, false, record);
        Ok(Self { primary, parent })
    }
}

// Preserve an inexpensive sibling on the same observation if its
// measured contradictions are limited. No pixel or previous byte is
// used as an answer. Reserve enough time to open a complete solve.
pub(super) fn parent_price(parent: &LatticeTransportState) -> Option<u64> {
    (conflict(parent) <= 0.20).then_some(1300 + 3 * parent.pts.len() as u64)
}

pub(super) fn describe(g: &LatticeTransportState, r: &mut DecisionRecord) {
    r.graph_size = g.pts.len() as u32;
    r.edges = g.edges.len() as u32;
    r.disagreements = g.tree_conflicts as u32;
    r.pitch = g.pitch_px as f32;
    r.components = g
        .component
        .iter()
        .enumerate()
        .filter(|(i, root)| *i == **root)
        .count() as u32;
}

// A live option belongs to one dispatch of observe_lattice_views. The
// graph can survive in a checkpoint. This offer cannot cross a frame.
#[cfg(feature = "learned-lattice")]
use crate::lattice_transport::observation::{Peer, View};

#[cfg(feature = "learned-lattice")]
pub(super) fn offer(
    progress: &mut ChartProgress,
    row: &mut DecisionRecord,
    coverage: super::observation::Coverage,
    attempts: u8,
    dimensions: (usize, usize),
    pose: &crate::geometry::ThreeFinderPose,
) {
    if !progress.pattern_refinement {
        return;
    }
    let route = row.route.get_or_insert_with(Default::default);
    if row.phase != "metric" {
        route.offer = "primary";
        return;
    }
    match coverage.independent_detail(
        attempts,
        dimensions,
        [pose.tl, pose.tr, pose.bl],
        View::Compact,
    ) {
        Err(reason) => route.offer = reason,
        Ok(peer) => {
            progress.peer = Some(peer);
            route.scale_eighths = peer.eighths;
            route.offer = "available";
        }
    }
}

#[cfg(feature = "learned-lattice")]
pub(super) fn release(
    progress: &mut ChartProgress,
    budget: &BudgetTracker<'_>,
    accepted: bool,
) -> Option<Peer> {
    let peer = progress.peer.take()?;
    let r = progress.record.route.as_mut()?;
    if r.reserve_us == 0 {
        if r.projection == "eligible" || r.projection == "time-gate" {
            r.transfer = "too-late";
        }
        return None;
    }
    let ledger = budget.verification_ledger();
    r.handoff_remaining_us = budget.remaining_us();
    r.handoff_evaluations = budget.evaluations() as u64;
    r.handoff_trials = ledger.trials() as u64;
    r.handoff_spent_q48 = ledger.spent_alpha_q48();
    r.transfer = if accepted {
        "verified"
    } else if budget.is_aborted() {
        "cancelled"
    } else if budget.evaluations() >= budget.evaluation_limit() {
        "evaluations"
    } else if ledger.remaining_alpha_q48() == 0 {
        "ledger"
    } else if r.handoff_remaining_us < peer.view.admission_us() {
        "expired"
    } else {
        "yield"
    };
    (r.transfer == "yield").then_some(peer)
}

mod frontier;
pub(super) use frontier::{Dispatch, Frontier};

/// A held remeasurement can cross exposures only as a scheduling
/// descriptor. Run the same detector, basis estimator and probe on the
/// newly registered raw image. Its former sites are not samples.
#[cfg(feature = "learned-lattice")]
pub(super) fn refresh(
    request: &mut crate::lattice_transport::observation::decision::Refit,
    decision: crate::lattice_transport::observation::decision::Admission,
    forecast: Option<qristal_trace::DecisionEstimate>,
    pixels: &[u8],
    width: usize,
    height: usize,
    pose: &crate::geometry::ThreeFinderPose,
    budget: &BudgetTracker<'_>,
    pool: &impl ParallelPool,
    capture: bool,
    row: &mut DecisionRecord,
) -> Result<Option<GraphCheckpoint>, AcquisitionStop> {
    use crate::lattice_transport::{observation::decision::Admission, prepare_lattice_sites};
    row.phase = "metric";
    row.view = request.view.name();
    row.resumed = true;
    row.route.get_or_insert_with(Default::default).refit = "reevaluate";
    let mode = match decision {
        Admission::Held => unreachable!("held by the frontier"),
        Admission::Declined => {
            row.route.as_mut().unwrap().refit = "declined";
            return Ok(None);
        }
        Admission::Open(v) => v,
    };
    row.requested = mode.name();
    row.conditioned = "refresh";
    // Compare to this proposal's registered parent, never an unrelated
    // current graph. Only the projection order consumes the statistic.
    row.previous_conflict = Some(request.parent_conflict());
    request.opened();
    request.selected(mode);
    let mut anchors = [(0, pose.tl), (1, pose.tr), (2, pose.bl)];
    if request.view == View::Refined {
        for (_, finder) in &mut anchors {
            *finder =
                crate::arena_pyramid::refine_coarse_finder_on_l0(*finder, pixels, width, height);
        }
    }
    // This is an explicit refit of a visited view. Reuse is allowed
    // only at the same optical scale. No new scale is claimed here.
    let input = prepare_lattice_sites(
        pixels,
        width,
        height,
        &anchors,
        budget,
        request.view.target(),
        &mut Default::default(),
    );
    budget.completed("prepare", row.view, 1);
    row.prepare_us = budget.elapsed_us().saturating_sub(row.start_us);
    let Some(filtered) = input else {
        return Err(if budget.can_afford_us(350) {
            AcquisitionStop::Unsupported
        } else {
            AcquisitionStop::Interrupted
        });
    };
    if let Some(s) = row.step.as_mut() {
        s.scale_eighths = filtered.scale_eighths();
    }
    if filtered.scale_eighths() != request.scale {
        return Err(AcquisitionStop::Unsupported);
    }
    let points = filtered.detect(budget, pool, true);
    budget.completed("sites", row.view, 1);
    row.sites_us = budget.elapsed_us().saturating_sub(row.start_us);
    let points = points?;
    let branch = Measurement::acquire(
        &filtered,
        &points,
        Basis::Refit(mode),
        budget,
        pool,
        LatticePolicy::Analytic,
        row,
        capture,
        &mut None,
    );
    budget.completed("metric", row.view, u64::from(mode as u8));
    row.graph_us = budget.elapsed_us().saturating_sub(row.start_us);
    if let Some(m) = &mut row.metric {
        m.forecast = forecast;
        m.cost_us = row.graph_us.saturating_sub(row.sites_us);
    }
    let mut job = branch?.primary;
    job.progress.plan = Some(fallback(&job.state));
    Ok(Some(job))
}

pub(super) fn fallback(
    graph: &LatticeTransportState,
) -> crate::lattice_transport::observation::Plan {
    let tree = graph.tree_conflicts <= graph.edges.len() / 8;
    crate::lattice_transport::observation::Plan {
        #[cfg(feature = "learned-lattice")]
        may_revisit: false,
        name: if tree { "TA" } else { "A" },
        tree,
        first: LatticePolicy::Analytic,
        second: None,
    }
}

/// Recreate the phase branch of the original measurement on its own
/// registered support. No old grayscale, histogram or decoded symbol is
/// needed. Proposals are always evaluated against this call's pixels.
#[cfg(feature = "learned-lattice")]
pub(super) fn resume_phase(
    staged: &mut crate::lattice_transport::PhaseObservation,
    view: View,
    pose: &crate::geometry::ThreeFinderPose,
    size: (usize, usize),
    budget: &BudgetTracker<'_>,
    pool: &impl ParallelPool,
    capture: bool,
    row: &mut DecisionRecord,
) -> Result<GraphCheckpoint, AcquisitionStop> {
    use crate::lattice_transport::observation::decision::History;
    let start = budget.elapsed_us();
    let result = staged.resume(budget, pool, capture);
    budget.completed("phase", view.name(), 1);
    row.phase = "resume";
    row.view = view.name();
    row.resumed = true;
    row.start_us = start;
    row.conditioned = "phase-fit";
    row.graph_us = budget.elapsed_us().saturating_sub(start);
    let mut metric = MetricDecision {
        cost_us: row.graph_us,
        ..Default::default()
    };
    let other = match result {
        Ok(v) => v,
        Err(stop) => {
            metric.outcome = stopped(stop);
            row.metric = Some(metric);
            return Err(stop);
        }
    };
    annotate_metric(&other, &mut metric);
    let mut progress = ChartProgress::with_policy(LatticePolicy::Adaptive);
    progress.pattern_refinement = true;
    let GraphCheckpoint {
        state,
        mut progress,
    } = use_metric(other, progress, metric, "phase", true, row);
    describe(&state, row);
    let mut policy = History::new(pose, size.0, size.1);
    progress.plan = policy.addresses(view, budget.remaining_us(), &state, row);
    progress.record = core::mem::take(row);
    crate::chart_atlas::prepare_probe(&state, &mut progress, view);
    Ok(GraphCheckpoint { state, progress })
}

fn annotate_metric(branch: &crate::lattice_transport::MetricBranch, metric: &mut MetricDecision) {
    metric.measured_edges = branch.graph.edges.len() as u32;
    metric.measured_conflicts = branch.graph.tree_conflicts as u32;
    metric.peaks = branch.peaks;
}

/// Commit exactly the metric that generated the current graph. A restored
/// detector has the same provenance as its fit, not that of the fresh read.
fn use_metric(
    branch: crate::lattice_transport::MetricBranch,
    mut progress: ChartProgress,
    mut trial: MetricDecision,
    method: &'static str,
    inherited: bool,
    record: &mut DecisionRecord,
) -> GraphCheckpoint {
    trial.outcome = method;
    trial.used = true;
    record.metric = Some(trial);
    progress.metric = Some(Box::new(MetricGeometry {
        method,
        basis: branch.graph.basis,
        inherited,
        sites: branch.evidence,
    }));
    GraphCheckpoint {
        state: branch.graph,
        progress,
    }
}
