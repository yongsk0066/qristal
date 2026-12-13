//! Fit a normalized array of full crease lines within the CHART basis.
use super::BudgetTracker as Tracker;
type Point = [f64; 2];
mod fit;
use fit::Map;

mod phase;
mod search;
use alloc::vec::Vec;
#[derive(Clone, Copy)]
struct Raster<'a> {
    gray: &'a [u8],
    w: usize,
    h: usize,
}
impl Raster<'_> {
    #[inline]
    fn value(self, p: Point) -> f32 {
        super::sample_luma(self.gray, self.w, self.h, p)
    }
}

impl Map {
    fn centers(&self, budget: &Tracker<'_>) -> Option<Vec<Point>> {
        let mut xy = Vec::with_capacity(self.n * self.n);
        for j in 0..self.n {
            if j % 8 == 0 && !budget.can_afford_us(220) {
                return None;
            }
            for i in 0..self.n {
                xy.push(self.point([i as f64 + 0.5, j as f64 + 0.5])?.0);
            }
        }
        Some(xy)
    }
}

use super::{
    LabeledLatticeSet, LatticeChartDecodeHit, LatticeRead, LatticeTransportState, SampleGeometry,
};
use alloc::boxed::Box;
use qristal_trace::{DecisionRecord, ProjectionWork};
mod geometry;
mod pin;

struct Branch<'a> {
    labels: &'a LabeledLatticeSet,
    votes: bool,
    pins: Option<qristal_trace::PinComparison>,
    initial: Map,
    model: Map,
    refinements: usize,
    cost: f64,
    corner_steps: usize,
}

/// An accepted continuation owns this exact graph and these exact labels.
/// Only the camera-independent least-squares fit for each label set can
/// cross an exposure boundary. All photometry is remeasured from scratch.
#[derive(Default)]
pub(super) struct Cursor {
    initial: [Option<(Map, usize)>; 2],
}
impl Cursor {
    fn available(&self) -> u8 {
        u8::from(self.initial[0].is_some()) | u8::from(self.initial[1].is_some()) << 1
    }
    fn initial(
        &mut self,
        labels: &LabeledLatticeSet,
        votes: bool,
        b: &Tracker<'_>,
    ) -> Option<(Map, usize)> {
        let slot = &mut self.initial[usize::from(votes)];
        if slot.is_none() {
            *slot = Map::fit(&labels.z_int, &labels.p_px, labels.qr_size, b);
        }
        *slot
    }
}

/// Protect the next independent acquisition only when it can actually
/// start. Its verification still uses the same ledger and evaluation cap.
pub(super) fn reserve_for_peer(
    peer: Option<crate::lattice_transport::observation::Peer>,
    budget: &Tracker<'_>,
) -> u64 {
    peer.map_or(0, |peer| {
        let price = peer.view.admission_us();
        if budget.can_afford_us(price) && budget.verification_ledger().remaining_alpha_q48() > 0 {
            price
        } else {
            0
        }
    })
}

pub(super) enum Outcome {
    Hit(LatticeChartDecodeHit),
    Finished,
    Withheld,
    Interrupted,
}

impl<'a> Branch<'a> {
    fn fit(
        state: &LatticeTransportState,
        inner: bool,
        img: Raster<'_>,
        labels: &'a LabeledLatticeSet,
        votes: bool,
        b: &Tracker<'_>,
        cursor: &mut Cursor,
    ) -> Option<Self> {
        let (model, corner_steps) = cursor.initial(labels, votes, b)?;
        let initial = model;
        let mut model = model;
        let mut pins = None;
        let mut refinements = 0;

        if inner {
            // A local ring can be biased by the contour. Compare both
            // branches after the same two optical steps on this exposure.
            if let Some((anchors, mut variant)) =
                pin::centers(state).and_then(|p| model.pin(&p, 2.).map(|q| (p, q.0)))
            {
                let proposed = variant;
                for _ in 0..2 {
                    let Some(c) = model.align(img, b) else { break };
                    let Some(v) = variant.align(img, b) else {
                        break;
                    };
                    model = c;
                    variant = v;
                    refinements += 1;
                }
                if !b.can_afford_us(350) {
                    return None;
                }
                let original_score = model.contrast(img) + 0.2 * model.finders(img);
                let proposed_score = variant.contrast(img) + 0.2 * variant.finders(img);
                let selected = proposed_score > original_score;
                if selected {
                    model = variant;
                }
                let mut centers = [[0.; 2]; 3];
                for (role, p) in anchors {
                    centers[role as usize] = p;
                }
                pins = Some(qristal_trace::PinComparison {
                    centers,
                    proposed: proposed.evidence(),
                    original_score,
                    proposed_score,
                    compared_steps: refinements,
                    selected,
                });
            }
            while refinements < 6 {
                let Some(c) = model.align(img, b) else { break };
                model = c;
                refinements += 1;
            }
        }
        if !b.can_afford_us(350) {
            return None;
        }
        let cost = if inner {
            model.contrast(img)
        } else {
            let mut cost = 0.;
            for (&pos, &px) in labels.z_int.iter().zip(&labels.p_px) {
                let (v, _) = model.point(pos.map(f64::from))?;
                let d = [v[0] - px[0], v[1] - px[1]];
                let d2 = fit::dot(d, d) * (model.n as f64 / model.scale).powi(2);
                cost += 1. / (1. + d2 / (0.25 * 0.25));
            }
            cost
        };
        Some(Self {
            labels,
            votes,
            pins,
            initial,
            model,
            cost,
            corner_steps,
            refinements,
        })
    }
}

/// A candidate still goes through the same physical read and verification
/// ledger. In particular an alignment or a high-frequency texture score
/// cannot trigger acceptance.
pub(super) struct Trial<'a, 'b> {
    pub gray: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub state: &'a LatticeTransportState,
    pub base: &'a SampleGeometry,
    pub budget: &'a Tracker<'b>,
}
impl Trial<'_, '_> {
    pub fn enabled(&self) -> bool {
        let n = self.base.n;
        let size = self.base.labels.z_int.len();
        alignable(n) && size >= n * 2 && size * 10 >= n * n
    }
    fn snapshot(&self, work: &mut ProjectionWork, i: usize) {
        let ledger = self.budget.verification_ledger();
        work.evaluations[i] = self.budget.evaluations() as u64;
        work.trials[i] = ledger.trials() as u64;
        work.spent_q48[i] = ledger.spent_alpha_q48();
    }
    fn stop_reason(&self) -> &'static str {
        let b = self.budget;
        if b.is_aborted() {
            "cancelled"
        } else if !b.has_time_budget() {
            "deadline"
        } else if !b.has_budget() {
            "evaluations"
        } else {
            "allowance"
        }
    }
    pub fn run(
        &self,
        record: &mut DecisionRecord,
        inner: bool,
        reserve: u64,
        saved: &mut Option<Box<Cursor>>,
    ) -> Outcome {
        self.execute(
            record,
            inner,
            reserve,
            saved,
            |trial, record, cursor, work| trial.attempt(record, inner, cursor, work),
        )
    }

    // The scope owns accounting and interruption. An implementation
    // cannot open a new verification ledger when it yields a cursor.
    fn execute(
        &self,
        record: &mut DecisionRecord,
        inner: bool,
        reserve: u64,
        saved: &mut Option<Box<Cursor>>,
        action: impl FnOnce(
            &Trial<'_, '_>,
            &mut DecisionRecord,
            &mut Cursor,
            &mut ProjectionWork,
        ) -> Option<LatticeChartDecodeHit>,
    ) -> Outcome {
        let b = self.budget.reserving(reserve);
        let trial = Trial {
            budget: &b,
            ..*self
        };
        let mut work = ProjectionWork {
            interior: inner,
            reserve_us: reserve,
            stage: "admission",
            start_us: b.elapsed_us(),
            limit_us: b.limit_elapsed_us(),
            ..Default::default()
        };
        trial.snapshot(&mut work, 0);
        let charged = record.read_us + record.verify_us;
        let outcome = if !b.can_afford_us(4200 + 4 * self.state.pts.len() as u64) {
            Outcome::Withheld
        } else {
            record.attempted |= 256;
            let mut cursor = saved.take().unwrap_or_default();
            work.reused = cursor.available();
            let result = action(&trial, record, &mut cursor, &mut work);
            work.fitted = cursor.available();
            match result {
                Some(hit) => Outcome::Hit(hit),
                // All cancellation checks in the fitting and beam stages
                // use <=850us. A stopped optical read is censored as well.
                None if !b.can_afford_us(850) => {
                    *saved = Some(cursor);
                    Outcome::Interrupted
                }
                None => Outcome::Finished,
            }
        };
        let end = b.elapsed_us();
        work.elapsed_us = end.saturating_sub(work.start_us);
        work.spill_us = end.saturating_sub(work.limit_us.max(work.start_us));
        work.outcome = match outcome {
            Outcome::Withheld => "withheld",
            Outcome::Finished => "bounded-miss",
            Outcome::Interrupted => "interrupted",
            Outcome::Hit(_) => "verified",
        };
        if matches!(outcome, Outcome::Withheld | Outcome::Interrupted) {
            work.reason = trial.stop_reason();
        }
        trial.snapshot(&mut work, 1);
        record.solve_us += work
            .elapsed_us
            .saturating_sub(record.read_us + record.verify_us - charged);
        record.projection = Some(Box::new(work));
        outcome
    }
    fn attempt(
        &self,
        record: &mut DecisionRecord,
        inner: bool,
        cursor: &mut Cursor,
        work: &mut ProjectionWork,
    ) -> Option<LatticeChartDecodeHit> {
        let b = self.budget;
        let img = Raster {
            gray: self.gray,
            w: self.width,
            h: self.height,
        };
        let start = b.elapsed_us();
        let given = &self.base.labels;
        let alt = given.transport_origin(self.state, &self.state.tree_addresses);

        work.stage = "base";
        let a = Branch::fit(self.state, inner, img, given, false, b, cursor);
        b.completed("project", "base", u64::from(inner));
        if !b.can_afford_us(450) {
            return None;
        }
        if alt.is_some() {
            work.stage = "transport";
        }
        let second = alt
            .as_ref()
            .and_then(|l| Branch::fit(self.state, inner, img, l, true, b, cursor));
        b.completed("project", "transport", u64::from(inner));
        let (chosen, sibling_score) = match (a, second) {
            (Some(a), Some(c)) => {
                if a.cost >= c.cost {
                    (a, Some(c.cost))
                } else {
                    (c, Some(a.cost))
                }
            }
            (a, b) => (a.or(b)?, None),
        };
        let fit_end = b.elapsed_us();
        // No optical code data, expected payload or version-specific
        // lookup is used to choose the geometric parameters.
        if !b.can_afford_us(450) {
            return None;
        }
        work.stage = "beam";
        let candidates = search::propose(&chosen.model, img, b);
        b.completed("project", "beam", u64::from(inner));
        let candidates = candidates?;
        let search_end = b.elapsed_us();
        work.shortlist = candidates.rows.len() as u8;
        work.selected = work.shortlist.min(if inner { 1 } else { 4 });
        let mut refine_us = 0u64;
        for (index, candidate) in candidates
            .rows
            .iter()
            .take(if inner { 1 } else { 4 })
            .enumerate()
        {
            work.stage = "refine";
            if !b.can_afford_us(850) {
                return None;
            }
            let at = b.elapsed_us();
            let proposal = candidate.map(&chosen.model);
            let mut model = proposal;
            let mut steps = 0;
            for _ in 0..2 {
                if let Some(m) = model.align(img, b) {
                    model = m;
                    steps += 1;
                } else {
                    break;
                }
            }
            b.completed("project", "align", index as u64);
            refine_us += b.elapsed_us().saturating_sub(at);
            if let Some((mut hit, edges)) =
                self.read(model, &chosen, steps + chosen.refinements, record, work)
            {
                let fit = hit.chart.as_mut()?.surface.as_mut()?;
                fit.crease = Some(Box::new(qristal_trace::CreaseFit {
                    transferred: chosen.votes,
                    interior: inner,
                    initial: chosen.initial.evidence(),
                    pins: chosen.pins,
                    seed: chosen.model.evidence(),
                    proposal: proposal.evidence(),
                    fitted: model.evidence(),
                    edges,
                    taps: candidates.taps(&chosen.model, candidate),
                    seed_score: chosen.cost,
                    sibling_score,
                    target_score: candidate.target,
                    rank_score: candidate.rank,
                    trials: candidates.trials,
                    shortlist: candidates.rows.len(),
                    selected_index: index,
                    interior_steps: chosen.refinements,
                    final_steps: steps,
                    fit_us: fit_end.saturating_sub(start),
                    search_us: search_end.saturating_sub(fit_end),
                    refine_us,
                }));
                return Some(hit);
            }
        }
        None
    }
    fn read(
        &self,
        m: Map,
        source: &Branch<'_>,
        steps: usize,
        record: &mut DecisionRecord,
        work: &mut ProjectionWork,
    ) -> Option<(LatticeChartDecodeHit, Vec<[usize; 3]>)> {
        let b = self.budget;
        let n = m.n;
        if !b.can_afford_us(450) {
            return None;
        }
        work.stage = "sample";
        let shape = geometry::Shape::new(&m)?;
        let xy = m.centers(b)?;
        let start = b.elapsed_us();
        if !b.can_afford_us(350) {
            return None;
        }
        let read = LatticeRead::sample(self.gray, self.width, self.height, &xy, n);
        b.completed("project", "sample", n as u64);
        let at = b.elapsed_us();
        let read_us = at.saturating_sub(start);
        record.read_us += read_us;
        record.reads = record.reads.saturating_add(1);
        if b.can_afford_us(2400) {
            record.deep = record.deep.saturating_add(1);
        }
        if !b.can_afford_us(250) {
            return None;
        }
        work.stage = "verify";
        work.tried += 1;
        let hit = read.verify(b, true);
        b.completed("project", "verify", n as u64);
        let verify_us = b.elapsed_us().saturating_sub(at);
        record.verify_us += verify_us;
        let (payload, soft_grid, sampling) = hit?;
        work.stage = "evidence";
        let (control_grid_33x33, corners_px) = super::build_control_grid_33x33(&xy, n);
        let facet_count = shape.count();
        let chart = Some(shape.evidence(&m, source, steps)?);
        let addresses = Some(super::proposals::receipt(
            self.state,
            source.labels.clone(),
            !source.votes && self.base.anchored,
            !source.votes && self.base.sparse,
            record.resumed,
            super::origin_choice::Comparison::default(),
            read_us,
            verify_us,
            Vec::new(),
        ));
        Some((
            LatticeChartDecodeHit {
                sampling,
                payload,
                soft_grid,
                module_xy: xy,
                addresses,
                stage_tag: if source.votes {
                    "chart-projected-tree"
                } else {
                    "chart-projected"
                },
                corners_px,
                control_grid_33x33,
                facet_count,
                chart,
            },
            shape.edges,
        ))
    }
}

/// Scale the change in normalized closure defects by the number of edges.
/// Edge errors are dependent. This is a scheduling statistic, not a test.
pub(super) fn improved(g: &LatticeTransportState, r: &DecisionRecord) -> bool {
    r.previous_conflict.is_some_and(|p| {
        let n = g.edges.len().max(1) as f32;
        let q = g.tree_conflicts as f32 / n;
        p > q && (p - q).powi(2) * n > 4. * (p * (1. - p) + q * (1. - q))
    })
}

pub(super) fn alignable(n: usize) -> bool {
    qristal_codec::Version::from_matrix_size(n).is_some_and(|v| !v.alignment_centers().is_empty())
}

impl Map {
    fn contrast(&self, img: Raster<'_>) -> f64 {
        let mut score = 0.;
        let n = self.n;
        let mut q = 0;
        let stride = (n * n).div_ceil(640);
        for site in (0..n * n).step_by(stride) {
            let u = (site % n) as f64 + 0.5;
            let v = (site / n) as f64 + 0.5;
            if u + v > 1.2 * n as f64 {
                continue;
            }
            for axis in 0..2 {
                let value = |t| {
                    let p = if axis == 0 { [u + t, v] } else { [u, v + t] };
                    self.point(p).map_or(-1., |x| img.value(x.0))
                };
                let (a, b, c) = (value(-0.25), value(0.25), value(0.75));
                if a.min(b).min(c) < 0. {
                    continue;
                }
                score += f64::from((b - c).abs() - (b - a).abs());
                q += 1;
            }
        }

        score / f64::from(q.max(1))
    }
    fn finders(&self, img: Raster<'_>) -> f64 {
        let end = self.n as f64 - 3.5;
        let mut v = 0.;
        for [u, w] in [[3.5, 3.5], [end, 3.5], [3.5, end]] {
            let mut white = 0.;
            let mut black = 0.;
            for y in -3_i32..=3 {
                for x in -3_i32..=3 {
                    let Some((xy, _)) = self.point([u + x as f64, w + y as f64]) else {
                        return -255.;
                    };
                    let a = f64::from(img.value(xy));
                    if a < 0. {
                        return -255.;
                    }
                    if x.abs().max(y.abs()) == 2 {
                        white += a;
                    } else {
                        black += a;
                    }
                }
            }
            v += white / 16. - black / 33.;
        }
        v / 3.
    }
}

impl Map {
    fn evidence(&self) -> qristal_trace::CreaseMap {
        qristal_trace::CreaseMap {
            lines: self.lines[..self.count].to_vec(),
            terms: self.coef[..3 + self.count]
                .iter()
                .map(|&[x, y, w]| {
                    [
                        self.scale * x + self.center[0] * w,
                        self.scale * y + self.center[1] * w,
                        w,
                    ]
                })
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests;
