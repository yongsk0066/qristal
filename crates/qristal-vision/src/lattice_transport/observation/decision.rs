//! Evaluate a conditional rollout leaf. The tree consumes only the pose
//! and measured prefix. Its frequencies concern the training continuation
//! and must never be treated as correctness evidence for decoded bytes.
use super::{
    LatticePolicy, LatticeTransportState, Plan, ThreeFinderPose, View, TWO_VIEWS_US, VIEWS,
};
use qristal_trace::{DecisionEstimate, DecisionRecord};

#[path = "trained_decisions.rs"]
mod trained;
#[path = "trained_transport.rs"]
mod transport;

/// Optional refit of one detector output after the first completed
/// failed probe. Both alternatives start with the angular corner fit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Remeasure {
    Angular,
    Reciprocal,
    /// A separate decision on a strong unsuccessful observation. The
    /// forecast remains the estimate for the requested next-view policy.
    Reserved,
}
impl Remeasure {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Angular => "angular",
            Self::Reciprocal => "reciprocal",
            Self::Reserved => "next-view",
        }
    }
}

#[derive(Clone, Copy)]
enum Branch {
    Test(usize, f64, usize, usize),
    Take(Choice),
}
#[derive(Clone, Copy, Debug)]
struct Choice {
    index: usize,
    forecast: DecisionEstimate,
}
impl Choice {
    const fn new(index: usize, correct: u16, complete: u16, cost: u16, parents: u16) -> Self {
        Self {
            index,
            forecast: DecisionEstimate {
                correct_by_deadline_bp: correct,
                complete_by_deadline_bp: complete,
                time_fraction_bp: cost,
                parents,
            },
        }
    }
}
fn infer(tree: &[Branch], x: &[f32]) -> Option<Choice> {
    let mut at = 0;
    for _ in 0..tree.len() {
        match *tree.get(at)? {
            Branch::Take(v) => return Some(v),
            Branch::Test(k, t, a, b) => {
                let val = *x.get(k)?;
                if !val.is_finite() {
                    return None;
                }
                at = if f64::from(val) <= t { a } else { b };
            }
        }
    }
    None
}

fn branch(idx: usize, conflict: bool) -> Option<Plan> {
    use LatticePolicy::{Adaptive as J, Analytic as A, Learned as L};
    let (name, tree, first) = match idx {
        0 => ("A", false, A),
        1 => ("L", false, L),
        2 => ("J", false, J),
        3 => ("TA", true, A),
        4 => ("TL", true, L),
        5 => ("TJ", true, J),
        6 => {
            if conflict {
                ("A", false, A)
            } else {
                ("TA", true, A)
            }
        }
        _ => return None,
    };
    Some(Plan {
        name,
        tree,
        first,
        second: None,
        may_revisit: true,
    })
}

/// Estimate the cost to change the lattice metric, and leave enough
/// estimated time for an independent detector scale. Acquisition endpoints
/// are cumulative. Charge neither site detection nor the original image a
/// second time. The empirical admission floor is shared with training.
/// This is a scheduling estimate. Every stage still checks the live clock.
#[cfg(test)]
fn preserves_next_view(time: u64, floor: u64, r: &DecisionRecord) -> bool {
    next_view_price(floor, r).is_some_and(|v| time >= v)
}
fn next_view_price(floor: u64, r: &DecisionRecord) -> Option<u64> {
    next_price(
        floor,
        r.support.unwrap_or(-2.),
        u32::from(r.reads),
        r.solve_us
            .saturating_add(r.read_us)
            .saturating_add(r.verify_us),
        r.graph_us.saturating_sub(r.sites_us),
    )
}
fn next_price(floor: u64, support: f32, reads: u32, elapsed: u64, fit: u64) -> Option<u64> {
    if reads == 0 || !support.is_finite() || support < 0.70 {
        return None;
    }
    let read = elapsed.div_ceil(u64::from(reads));
    let reserve = VIEWS
        .into_iter()
        .map(View::admission_us)
        .max()
        .unwrap_or_default();
    Some(floor.max(fit.saturating_add(read)).saturating_add(reserve))
}

fn graph_features(view: View, g: &LatticeTransportState, record: &DecisionRecord) -> [f32; 12] {
    let edges = g.edges.len();
    let n = g.rough_n;
    let sites = g.pts.len();
    let conflict = g.tree_conflicts as f64 / edges.max(1) as f64;
    [
        view.index() as f64,
        n as f64,
        g.pitch_px,
        sites as f64,
        edges as f64,
        conflict,
        edges as f64 / sites.max(1) as f64,
        sites as f64 / ((n + 1) * (n + 1)) as f64,
        f64::from(record.components) / sites.max(1) as f64,
        record.graph_us as f64,
        record.prepare_us as f64,
        record.sites_us as f64,
    ]
    .map(|v| v as f32)
}

fn disputed(conflicts: usize, edges: usize) -> bool {
    conflicts.saturating_mul(6) > edges
}

pub(crate) fn metric_supported(g: &LatticeTransportState, r: &DecisionRecord) -> bool {
    disputed(g.tree_conflicts, g.edges.len()) && r.support.unwrap_or(-1.) >= 0.65
}
pub(crate) fn metric_first(g: &LatticeTransportState, r: &DecisionRecord, time: u64) -> bool {
    let reserve = 2400 + 3 * g.pts.len() as u64;
    metric_supported(g, r) && time >= reserve.max(1200 + r.graph_us.saturating_sub(r.sites_us))
}

/// The peer uses a different address law on the same graph. Neither
/// high pattern agreement nor a policy estimate approves decoded bytes.
pub(crate) fn revisit(
    view: View,
    g: &LatticeTransportState,
    first: LatticePolicy,
    time: u64,
    alignable: bool,
    r: &mut DecisionRecord,
) -> Option<LatticePolicy> {
    use LatticePolicy::{Adaptive as J, Analytic as A, Learned as L};
    let (index, peers) = match first {
        A => (0, [L, J]),
        L => (1, [A, J]),
        J => (2, [A, L]),
        _ => return None,
    };
    r.revisit_remaining_us = time;
    if time < 2_000 {
        r.peer = "budget";
        return None;
    }
    let mut x = [0f32; 19];
    x[..12].copy_from_slice(&graph_features(view, g, r));
    x[12..].copy_from_slice(&[
        time.min(39_000) as f32,
        f32::from(r.previous_probes),
        index as f32,
        r.support.unwrap_or(-2.),
        r.origin_gap.unwrap_or(-2.),
        r.observed_fraction,
        (r.solve_us + r.read_us + r.verify_us) as f32,
    ]);
    let prediction = infer(&trained::REVISIT, &x);
    r.revisit = prediction.map(|p| p.forecast);
    let reference = if x[15] >= 0.75 {
        usize::from(first == A)
    } else {
        2
    };
    let choice = if x[15] >= 0.75 {
        reference
    } else {
        match prediction.map(|s| s.index) {
            Some(n @ 0..=2) => n,
            _ => reference,
        }
    };
    if alignable && r.previous_graphs == 0 && metric_first(g, r, time) {
        r.peer = "reciprocal";
        return None;
    }
    let candidate = peers.get(choice).copied();
    r.peer = match candidate {
        Some(A) => "A",
        Some(L) => "L",
        Some(J) => "J",
        _ => "next-view",
    };
    candidate
}

/// Frame-local sufficient statistics of attempted observations. Cleared
/// across exposures. ChartProgress separately owns the geometric cursor.
pub(crate) struct History {
    prefix: [f32; 29],
}

// The existing two-view gate pays for a compact detector and a chance
// to read the original scale. Its split is an estimate, not a WCET.
pub(crate) struct Acquisition {
    pub(crate) view: View,
    original: Option<View>,
}

impl Acquisition {
    fn select(preferred: View, prefix: &[f32; 29], time: u64) -> Self {
        let view = conditioned_view(preferred, prefix, time);
        let original = (prefix[18] == 0. && view == View::Compact && preferred.target().is_none())
            .then_some(preferred);
        Self { view, original }
    }

    /// A capped detector may have discarded entire regions. Give the
    /// independent unscaled sample a turn before any more repair.
    pub(crate) fn backup(
        &self,
        sites: usize,
        conflicts: usize,
        edges: usize,
    ) -> Option<(View, u64)> {
        let original = self.original?;
        (sites >= super::super::MAX_SITES && disputed(conflicts, edges)).then(|| {
            let reserve = TWO_VIEWS_US.saturating_sub(self.view.admission_us());
            (original, reserve.max(original.admission_us()))
        })
    }
}

impl History {
    pub(crate) fn new(pose: &ThreeFinderPose, _width: usize, _height: usize) -> Self {
        let [a, b, c] = [pose.tl, pose.tr, pose.bl];
        let mut spans = [a.size, b.size, c.size];
        spans.sort_by(f64::total_cmp);
        let [small, med, large] = spans;
        let (x, y, z, t) = (b.cx - a.cx, b.cy - a.cy, c.cx - a.cx, c.cy - a.cy);
        let u = x.hypot(y).max(1.);
        let v = z.hypot(t).max(1.);
        let count = |test: fn(&crate::geometry::FinderObs) -> bool| {
            [a, b, c].iter().filter(|f| test(f)).count() as f64
        };
        let pitch = (pose.avg_finder_px / 7.).max(1.);
        let prefix = [
            small,
            med,
            large,
            pose.avg_finder_px,
            small / med,
            med / large,
            small / large,
            a.size / large,
            (x * z + y * t).abs() / (u * v),
            u.min(v) / u.max(v),
            17. + 4. * f64::from(pose.est_version.0),
            a.score.min(b.score).min(c.score),
            count(|f| f.corners.is_some()),
            count(|f| f.run_confirmed),
            (x * t - z * y).abs() / u.max(v) / (10. + 4. * f64::from(pose.est_version.0)),
            u / pitch,
            v / pitch,
            0., // remaining time is set at the decision point
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            -1.,
            -2.,
            -2.,
            0.,
            0.,
        ]
        .map(|v| v as f32);
        Self { prefix }
    }

    pub(crate) fn acquisition(
        &mut self,
        time: u64,
        record: &mut DecisionRecord,
    ) -> Option<Acquisition> {
        self.prefix[17] = time.min(39_000) as f32;
        let v = infer(&trained::OPEN, &self.prefix)?;
        record.acquisition = Some(v.forecast);
        let preferred = VIEWS.get(v.index).copied()?;
        record.requested = preferred.name();
        Some(Acquisition::select(preferred, &self.prefix, time))
    }

    pub(crate) fn addresses(
        &mut self,
        view: View,
        time: u64,
        g: &LatticeTransportState,
        record: &mut DecisionRecord,
    ) -> Option<Plan> {
        let mut x = [0f32; 41];
        x[..29].copy_from_slice(&self.prefix);
        x[17] = time.min(39_000) as f32;
        let graph = graph_features(view, g, record);
        x[29..].copy_from_slice(&graph);
        let choice = infer(&trained::ADDRESS, &x)?;
        let plan = branch(choice.index, g.tree_conflicts > g.edges.len() / 8)?;
        record.addresses = Some(choice.forecast);
        record.selected = plan.name;
        Some(plan)
    }

    pub(crate) fn complete(&mut self, view: View, record: &DecisionRecord) {
        self.prefix[18] += 1.;
        self.prefix[19 + view.index()] = 1.;
        if record.edges == 0 {
            return;
        }
        let conflict = record.disagreements as f32 / record.edges as f32;
        self.prefix[24] = if self.prefix[24] < 0. {
            conflict
        } else {
            self.prefix[24].min(conflict)
        };
        self.prefix[25] = self.prefix[25].max(record.support.unwrap_or(-2.));
        self.prefix[26] = self.prefix[26].max(record.origin_gap.unwrap_or(-2.));
        self.prefix[27] = self.prefix[27].max(record.observed_fraction);
        self.prefix[28] += 1.;
    }
}

/// Project a requested sampling density onto the available camera scales.
/// For local pitch in [l,h] and requested density d, choose the target s
/// minimizing max_p |log(s p / (d p0))|. The continuous minimizer is
/// d p0 / sqrt(l h). Use only for an unopened detail acquisition. Never
/// redirect the next alternate back to the already measured scale.
fn conditioned_view(view: View, x: &[f32; 29], time: u64) -> View {
    if x[18] == 1.
        && x[24] > 1. / 6.
        && x[25] >= 0.
        && x[25] < 0.65
        && time >= TWO_VIEWS_US
        && x[19 + View::Medium.index()] > 0.
    {
        return View::Detail;
    }
    if x[18] != 0. {
        return view;
    }
    let reference =
        super::order_for_widths([x[0], x[1], x[2]].map(f64::from), f64::from(x[3]), time)[0];
    if reference == View::Medium {
        // Single compressed axis. Retain the analytic minimum magnification.
        return if time >= TWO_VIEWS_US && view == View::Detail {
            view
        } else {
            View::Medium
        };
    }
    if time < TWO_VIEWS_US {
        return view;
    }
    let Some(d) = view.target() else {
        // Area of the finder parallelogram in nominal square modules.
        // Large footprints make an unscaled first graph expensive. Reserve
        // a chance for another sample when a smaller phase is available.
        let area = x[15] * x[16] * (1. - x[8] * x[8]).max(0.).sqrt();
        if reference == View::Compact && area * 3. >= super::super::MAX_SITES as f32 {
            return View::Compact;
        }
        return view;
    };
    let product = f64::from(x[0]) * f64::from(x[2]);
    if !product.is_finite() || product <= 0. {
        return view;
    }
    let target_squared = (d * f64::from(x[3])).powi(2) / product;
    if target_squared > 13. * 15. {
        View::Detail
    } else if target_squared > 11. * 13. {
        View::Medium
    } else {
        View::Compact
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn remeasure_reserves_a_fresh_scale_and_uses_only_completed_observations() {
        let mut r = DecisionRecord {
            graph_us: 4800,
            sites_us: 1700,
            solve_us: 2701,
            read_us: 500,
            verify_us: 1000,
            reads: 3,
            support: Some(0.70),
            ..Default::default()
        };
        // One warm action costs max(2400, 3100 + ceil(4201/3)).
        assert!(preserves_next_view(13501, 2400, &r));
        assert!(!preserves_next_view(13500, 2400, &r));
        assert!(!preserves_next_view(17000, 8100, &r));
        assert!(preserves_next_view(17100, 8100, &r));
        r.reads = 0;
        assert!(!preserves_next_view(35000, 2400, &r));
        r.reads = 1;
        for s in [None, Some(0.699), Some(f32::NAN)] {
            r.support = s;
            assert!(!preserves_next_view(35000, 2400, &r));
        }
    }

    #[test]
    fn a_saturated_first_override_needs_address_conflict_to_protect_the_unscaled_view() {
        let mut x = [0f32; 29];
        x[..4].copy_from_slice(&[30., 31., 32., 31.]);
        x[15..17].fill(30.);
        let cap = super::super::super::MAX_SITES;
        for v in [View::Refined, View::Native] {
            let choice = Acquisition::select(v, &x, TWO_VIEWS_US);
            assert_eq!(choice.view, View::Compact);
            assert_eq!(choice.backup(cap - 1, 2, 6), None);
            assert_eq!(choice.backup(cap, 1, 6), None);
            assert_eq!(choice.backup(cap, 0, 0), None);
            let (next, price) = choice.backup(cap, 2, 6).unwrap();
            assert_eq!(next, v);
            assert!(price >= v.admission_us());
            assert_eq!(price + choice.view.admission_us(), TWO_VIEWS_US);
            assert_eq!(
                Acquisition::select(v, &x, TWO_VIEWS_US - 1).backup(cap, 2, 6),
                None
            );
            x[18] = 1.;
            assert_eq!(Acquisition::select(v, &x, 39_000).backup(cap, 2, 6), None);
            x[18] = 0.;
        }
        for v in [View::Compact, View::Medium, View::Detail] {
            assert_eq!(Acquisition::select(v, &x, 39_000).backup(cap, 2, 6), None);
        }
    }

    #[test]
    fn observed_site_pressure_only_changes_the_first_unscaled_action() {
        let mut x = [0f32; 29];
        x[..4].copy_from_slice(&[30., 31., 32., 31.]);
        x[15] = 30.;
        x[16] = 30.;
        for view in [View::Refined, View::Native] {
            assert_eq!(conditioned_view(view, &x, 17000), View::Compact);
            assert_eq!(conditioned_view(view, &x, 16999), view);
            x[8] = 0.8;
            assert_eq!(conditioned_view(view, &x, 25000), view);
            x[8] = 0.;
            x[18] = 1.;
            assert_eq!(conditioned_view(view, &x, 25000), view);
            x[18] = 0.;
        }
        x[..4].copy_from_slice(&[30., 60., 62., 51.]);
        assert_eq!(conditioned_view(View::Refined, &x, 34000), View::Medium);
        assert_eq!(conditioned_view(View::Detail, &x, 34000), View::Detail);
    }

    #[test]
    fn angular_magnification_ranges_and_scale_covariance() {
        let mut x = [0f32; 29];
        for scale in [0.5, 1., 10.] {
            x[..4].copy_from_slice(&[5. * scale, 8. * scale, 8. * scale, 7. * scale]);
            assert_eq!(conditioned_view(View::Compact, &x, 24000), View::Medium);
            assert_eq!(
                conditioned_view(View::Compact, &x, 11000),
                if x[0] < 43. {
                    View::Medium
                } else {
                    View::Compact
                }
            );
            x[18] = 1.;
            assert_eq!(conditioned_view(View::Compact, &x, 24000), View::Compact);
            x[18] = 0.;
            x[..4].fill(scale);
            for view in VIEWS {
                assert_eq!(conditioned_view(view, &x, 24000), view);
            }
        }
    }
}
/// Refit policy inputs are frozen at the end of the first observation.
/// The remaining time is supplied at admission. No pixel, LLR or winner
/// is in this descriptor. A later exposure must acquire its own sites.
pub(crate) struct Refit {
    pub view: View,
    pub scale: u8,
    pub parent: u8,
    pub waiting: bool,
    // One owner per measured parent. Advancing a scheduling window is
    // neither a new exposure nor an interrupted acquisition.
    parent_conflict: f32,
    refresh: RefreshLifetime,
    requested: Option<Remeasure>,
    x: [f32; 34],
    threshold: u64,
    first: bool,
    reads: u32,
    fit_us: u64,
    early_price: u64,
    reserve_price: Option<u64>,
}

/// A held alternative may outlive a short window, not its registration.
/// No more than two actual retries in three matched exposures after the
/// parent was resolved. Deferred work never consumes an attempt.
#[derive(Default)]
struct RefreshLifetime {
    frames: u8,
    attempted: bool,
    attempts: u8,
}

impl Refit {
    pub(crate) fn registered_exposure(&mut self) {
        if !self.waiting {
            self.refresh.frames = self.refresh.frames.saturating_add(1);
        }
        self.refresh.attempted = false;
    }
    pub(crate) fn eligible(&self) -> bool {
        !self.waiting && !self.refresh.attempted && self.refresh.attempts < 2
    }
    pub(crate) fn opened(&mut self) {
        debug_assert!(self.eligible());
        self.refresh.attempted = true;
        self.refresh.attempts = self.refresh.attempts.saturating_add(1);
    }
    pub(crate) fn retain_after_yield(&self) -> bool {
        !self.waiting && self.refresh.attempts < 2 && self.refresh.frames < 3
    }
}

pub(crate) enum Admission {
    Held,
    Declined,
    Open(Remeasure),
}

impl Refit {
    /// The raw conflict fraction is part of the parent measurement.
    /// Without it identical updated graphs can follow different projection
    /// laws depending on whether the two solves shared one exposure.
    pub(crate) fn parent_conflict(&self) -> f32 {
        self.parent_conflict
    }

    pub(crate) fn update(
        &mut self,
        g: &LatticeTransportState,
        r: &DecisionRecord,
        alignable: bool,
    ) {
        self.x[30] = r.support.unwrap_or(self.x[30]);
        self.x[31] = r.origin_gap.unwrap_or(self.x[31]);
        self.x[32] = self.x[32].max(r.observed_fraction);
        self.x[33] += (r.solve_us + r.read_us + r.verify_us) as f32;
        self.reads = self.reads.saturating_add(u32::from(r.reads));
        self.first |= r.peer == "reciprocal"
            || (alignable && g.tree_conflicts * 6 > g.edges.len() && self.x[30] >= 0.65);
        self.reserve_price = next_price(
            self.threshold,
            self.x[30],
            self.reads,
            self.x[33] as u64,
            self.fit_us,
        );
        self.waiting = false;
    }

    pub(crate) fn floor(&self) -> u64 {
        self.threshold
    }
    pub(crate) fn selected(&mut self, mode: Remeasure) {
        self.requested = Some(mode);
        self.waiting = false;
    }

    pub(crate) fn admit(&self, time: u64) -> (Admission, Option<DecisionEstimate>) {
        if self.waiting || time < self.threshold {
            return (Admission::Held, None);
        }
        if let Some(mode) = self.requested {
            return (Admission::Open(mode), None);
        }
        let mut x = self.x;
        x[29] = time.min(39_000) as f32;
        let Some(choice) = infer(&transport::TRANSPORT, &x) else {
            return (Admission::Declined, None);
        };
        let action = if self.first && time >= self.early_price {
            Admission::Open(Remeasure::Reserved)
        } else {
            match choice.index {
                0 => Admission::Open(Remeasure::Angular),
                1 => Admission::Open(Remeasure::Reciprocal),
                2 if self.reserve_price.is_some_and(|v| time >= v) => {
                    Admission::Open(Remeasure::Reserved)
                }
                _ => Admission::Declined,
            }
        };
        (action, Some(choice.forecast))
    }
}

impl History {
    pub(crate) fn refit(
        &self,
        view: View,
        scale: u8,
        parent: u8,
        waiting: bool,
        alignable: bool,
        g: &LatticeTransportState,
        r: &DecisionRecord,
    ) -> Option<Refit> {
        if self.prefix[18] != 0. || r.metric.is_none() {
            return None;
        }
        let threshold = 2400 + 3 * g.pts.len() as u64;
        let mut x = [0f32; 34];
        x[..17].copy_from_slice(&self.prefix[..17]);
        x[17..29].copy_from_slice(&graph_features(view, g, r));
        x[29..].copy_from_slice(&[
            0.,
            r.support.unwrap_or(-2.),
            r.origin_gap.unwrap_or(-2.),
            r.observed_fraction,
            (r.solve_us + r.read_us + r.verify_us) as f32,
        ]);
        let early_price = threshold.max(1200 + r.graph_us.saturating_sub(r.sites_us));
        let first =
            (r.peer == "reciprocal" || (alignable && r.peer == "budget")) && metric_supported(g, r);
        Some(Refit {
            view,
            scale,
            parent,
            waiting,
            parent_conflict: g.tree_conflicts as f32 / g.edges.len().max(1) as f32,
            refresh: Default::default(),
            requested: None,
            x,
            threshold,
            first,
            early_price,
            fit_us: r.graph_us.saturating_sub(r.sites_us),
            reads: u32::from(r.reads),
            reserve_price: next_view_price(threshold, r),
        })
    }
}

#[test]
fn refit_admission_never_conflates_an_expensive_observation_with_a_miss() {
    let mut bid = Refit {
        view: View::Medium,
        scale: 10,
        parent: 1,
        waiting: true,
        parent_conflict: 0.375,
        refresh: Default::default(),
        requested: None,
        x: [0.; 34],
        threshold: 3_327,
        first: true,
        reads: 0,
        fit_us: 0,
        early_price: 3_327,
        reserve_price: None,
    };
    assert!(matches!(bid.admit(u64::MAX).0, Admission::Held));
    bid.waiting = false;
    assert!(matches!(bid.admit(3_326).0, Admission::Held));
    assert!(matches!(
        bid.admit(3_327).0,
        Admission::Open(Remeasure::Reserved)
    ));
    assert_eq!(bid.parent_conflict(), 0.375);
    bid.registered_exposure();
    for _ in 0..3 {
        assert!(matches!(bid.admit(3_326).0, Admission::Held));
        assert!(bid.eligible() && bid.retain_after_yield());
    }
    assert_eq!((bid.refresh.attempts, bid.refresh.frames), (0, 1));
    bid.opened();
    assert!(!bid.eligible() && bid.retain_after_yield());
    assert_eq!(bid.refresh.attempts, 1);
    // An interrupted dispatch can retry in the next registered exposure.
    bid.registered_exposure();
    assert!(bid.eligible());
    bid.opened();
    assert!(!bid.retain_after_yield());
    assert_eq!(bid.refresh.attempts, 2);
    // Independent expiration even when no trial is affordable.
    bid.refresh = Default::default();
    for _ in 0..3 {
        bid.registered_exposure();
    }
    assert_eq!(bid.refresh.attempts, 0);
    assert!(!bid.retain_after_yield());
    bid.refresh = Default::default();
    bid.selected(Remeasure::Angular);
    assert!(matches!(bid.admit(3_326).0, Admission::Held));
    assert!(matches!(
        bid.admit(3_327).0,
        Admission::Open(Remeasure::Angular)
    ));
}
