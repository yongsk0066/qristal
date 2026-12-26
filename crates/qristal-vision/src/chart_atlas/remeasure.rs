//! A revision is tied to a particular read of the sensor and QR layout.
//! Diagnostic sign corrections are never written into the optical grid.
use super::{
    alignment_proposal, build_control_grid_33x33, BudgetTracker, LatticeChartDecodeHit,
    LatticeRead, SamplingSource, SoftGrid, INVALID_LUMA,
};
use alloc::{boxed::Box, vec, vec::Vec};
use qristal_codec::{
    block_evidence::{AddressConflicts, BlockEvidence, UpdateStats},
    DecodedFormat,
};
use qristal_trace::{AlignmentProbe, CheckRow, RereadSite, RevisionEvidence};

pub(super) struct Correction {
    pub xy: Vec<[f64; 2]>,
    pub alignment: Option<AlignmentProbe>,
}
pub(super) struct Repair {
    pub hit: LatticeChartDecodeHit,
    /// Ordering the evidence at unchanged sites does not constitute a move.
    pub revision: Option<Box<RevisionEvidence>>,
    pub verify_us: u64,
}
fn erasures(support: &[u8], grid: &SoftGrid) -> Vec<u8> {
    support
        .iter()
        .zip(&grid.llr)
        .map(|(&s, l)| u8::from(s == 0 || l.abs() < 1.))
        .collect()
}

/// Pull back a dual support through the actual interpolation stencils.
/// An affected corner makes a good followup measurement. It is not an error
/// label. Use the support only to rank competing observation locations.
fn dependencies(
    trace: &AddressConflicts,
    n: usize,
    stencils: &[qristal_trace::InterpolationStencil],
) -> Vec<u8> {
    let mut influence = vec![0u8; n * n];
    let mut active = vec![false; (n + 1) * (n + 1)];
    for p in &trace.support {
        influence[p.module] = 1 + u8::from(trace.evidence[p.module] > 0);
        if let Some(s) = stencils.get(p.module) {
            for &addr in &s.vertices[..usize::from(s.count)] {
                active[usize::from(addr)] = true;
            }
        }
    }
    for (i, s) in stencils.iter().enumerate() {
        if s.vertices[..usize::from(s.count)]
            .iter()
            .any(|&a| active[usize::from(a)])
        {
            influence[i] += 1;
        }
    }
    influence
}

pub(super) struct Reread<'a> {
    #[cfg(feature = "observation-study")]
    pub binding: Option<(u8, &'a crate::study::Study)>,
    pub gray: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub xy: &'a [[f64; 2]],
    pub corners: &'a [[i32; 2]],
    pub stencils: &'a [qristal_trace::InterpolationStencil],
    pub read: &'a LatticeRead,
}

/// Optical priorities over one measured grid. A dual witness is supported
/// on known signs, never on the erased columns that it annihilates. A
/// projection probe is an independent coordinate of a consistent fiber.
/// These sets have different roles and must not be scored as one rank.
#[derive(Clone, Copy)]
pub(super) struct Target {
    pub row: u8,
    pub col: u8,
    pub weight: u8,
    pub witness: Option<usize>,
}

#[derive(Default)]
struct Projection {
    end: Option<usize>,
    dimension: Option<usize>,
    /// In bitstream order. Modules are indices in the measured QR grid.
    probes: Vec<u16>,
}
impl Projection {
    fn measure(b: &BlockEvidence, budget: &BudgetTracker<'_>) -> Self {
        match b.code_nullity() {
            Some(0) => return Self::default(),
            None => return Self::default(),
            _ => {}
        }
        let qristal_codec::syndrome::Feasibility::Feasible(p) =
            b.prefix_projection(|| budget.can_afford_us(1050))
        else {
            return Self::default();
        };
        let probes = p
            .probes(p.data_bits)
            .unwrap_or(&[])
            .iter()
            .map(|q| q.site.module as u16)
            .collect();
        Self {
            end: p.parser_end(),
            dimension: p.parser_dimension(),
            probes,
        }
    }
}

fn targets(n: usize, state: &ProposalState, influence: &[u8], erased: &[u8]) -> Vec<Target> {
    let mut priorities = vec![0u8; n * n];
    let mut groups = vec![None; n * n];
    for (i, &module) in state.projection.probes.iter().enumerate() {
        // A dependent position before the trial terminator is useful to
        // probe even though the terminator can move in a different parse.
        priorities[usize::from(module)] = if state.projection.dimension.is_some_and(|k| i < k) {
            12
        } else {
            8
        };
    }
    for p in &state.trace.support {
        groups[p.module] = Some(p.block);
        priorities[p.module] = if state.trace.evidence[p.module] > 0 {
            14
        } else {
            5
        };
    }
    let mut out = Vec::new();
    for site in state.before.sites() {
        let i = site.module;
        if priorities[i] == 0 && erased[i] == 0 {
            continue;
        }
        out.push(Target {
            row: (i / n) as u8,
            col: (i % n) as u8,
            weight: priorities[i].max(2) + influence[i],
            witness: groups[i],
        });
    }
    out
}

/// A large witness can contain hundreds of sites. Cap the contribution
/// at the best supported site for each block. This is a camera utility,
/// never a probability or a sum of independent bit gains.
pub(super) fn utility(targets: &[Target], row: usize, col: usize, radius: usize) -> usize {
    let mut covered = [0usize; 81];
    let mut sum = 0;
    for t in targets {
        let d = usize::from(t.row)
            .abs_diff(row)
            .max(usize::from(t.col).abs_diff(col));
        if d >= radius {
            continue;
        }
        let score = (radius - d) * usize::from(t.weight);
        if let Some(p) = t.witness {
            if let Some(v) = covered.get_mut(p) {
                *v = (*v).max(score);
            }
        } else {
            sum += score;
        }
    }
    sum + covered.iter().sum::<usize>()
}

#[cfg(feature = "observation-study")]
mod order;

/// Enumerate real alignment sites once in QR row-major order. The old
/// tie rule was a strict improvement on zero with the first site winning.
fn alignment_sites(
    version: qristal_codec::Version,
    demand: &[Target],
) -> impl Iterator<Item = (usize, usize)> + Clone + '_ {
    let n = version.matrix_size();
    let radius = (n / 3).clamp(6, 12);
    let sites = version.alignment_centers();
    sites.iter().flat_map(move |&r| {
        sites.iter().filter_map(move |&c| {
            if qristal_codec::tables::fixed_function_bit(version, r.into(), c.into()) != Some(1)
                || (r == sites[0] && (c == sites[0] || c == *sites.last()?))
                || (r == *sites.last()? && c == sites[0])
            {
                return None;
            }
            let (row, col) = (r as usize, c as usize);
            Some((row * n + col, utility(demand, row, col, radius)))
        })
    })
}

struct ProposalState {
    projection: Projection,
    support: Vec<u8>,
    format: DecodedFormat,
    before: BlockEvidence,
    trace: AddressConflicts,
    start: u64,
}

#[derive(Default)]
pub(super) struct TrialLog {
    pub capture: bool,
    pub no_hit: u16,
    pub first: Option<(Box<RevisionEvidence>, u64, bool)>,
}

impl Reread<'_> {
    #[cfg(test)]
    pub fn attempt(&self, budget: &BudgetTracker<'_>) -> Option<Repair> {
        #[cfg(feature = "observation-study")]
        let placement = self
            .binding
            .map_or(crate::RailOrder::Off, |(_, s)| s.settings.rail);
        #[cfg(all(feature = "observation-policy", not(feature = "observation-study")))]
        let placement = crate::RailOrder::Off;
        self.attempt_logged(
            budget,
            &mut TrialLog::default(),
            #[cfg(feature = "observation-policy")]
            placement,
        )
    }

    pub fn attempt_logged(
        &self,
        budget: &BudgetTracker<'_>,
        log: &mut TrialLog,
        #[cfg(feature = "observation-policy")] placement: crate::RailOrder,
    ) -> Option<Repair> {
        #[cfg(feature = "observation-study")]
        self.event("enter", budget);
        #[cfg(not(feature = "observation-policy"))]
        let result = self.reread(budget, log);
        #[cfg(feature = "observation-policy")]
        let result = match placement {
            crate::RailOrder::Off => self.reread(budget, log),
            crate::RailOrder::BeforeMotion => self
                .verify_order(budget)
                .or_else(|| self.reread(budget, log)),
            crate::RailOrder::AfterMotion => self
                .reread(budget, log)
                .or_else(|| self.verify_order(budget)),
        };
        #[cfg(feature = "observation-study")]
        if self.binding.is_some() {
            self.event(
                if result.is_some() {
                    "verified"
                } else if !budget.can_afford_us(250) {
                    "limited"
                } else {
                    "no-return"
                },
                budget,
            );
        }
        result
    }

    #[cfg(feature = "observation-study")]
    fn event(&self, phase: &'static str, budget: &BudgetTracker<'_>) {
        if let Some((graph, study)) = self.binding {
            study.record(budget, || crate::study::Evidence::Reread { graph, phase });
        }
    }

    /// One optical order derived entirely from the original chart. Even
    /// after a motion trial this cannot inspect its parity feedback or
    /// substitute the patched grid. Both trials charge the same ledger.
    #[cfg(feature = "observation-policy")]
    fn verify_order(&self, budget: &BudgetTracker<'_>) -> Option<Repair> {
        if self.xy.len() != self.read.raw.len() || self.read.adaptive.size > 57 {
            #[cfg(feature = "observation-study")]
            self.event("order-unsupported", budget);
            return None;
        }
        if !budget.can_afford_us(500) {
            #[cfg(feature = "observation-study")]
            self.event("order-held", budget);
            return None;
        }
        let profile = crate::llr_sampler::conditional::illumination::rail_order(
            &self.read.raw,
            &self.read.adaptive,
        );
        budget.completed("observation", "rail-profile", self.read.raw.len() as u64);
        let Some((_dark, costs)) = profile else {
            #[cfg(feature = "observation-study")]
            self.event("no-rail", budget);
            return None;
        };
        if !budget.can_afford_us(350) {
            #[cfg(feature = "observation-study")]
            self.event("order-held", budget);
            return None;
        }
        #[cfg(feature = "observation-study")]
        self.event("verify-order", budget);
        let start = budget.elapsed_us();
        let grid = &self.read.adaptive;
        // Full, identical BCH copies. The existing codec precharges this
        // order before filtration and enforces the block support reserve.
        let result = qristal_codec::decode_ordered_grid_with_budget(grid, &costs, budget);
        budget.record_evaluation();
        budget.completed(
            "observation",
            "rail-verification",
            self.read.raw.len() as u64,
        );
        let verify_us = budget.elapsed_us().saturating_sub(start);
        #[cfg(feature = "observation-study")]
        if let Some((graph, s)) = self.binding {
            use crate::study::{Evidence, OrderedEvidence, Sample};
            s.record(budget, || {
                Evidence::Ordered(Box::new(OrderedEvidence {
                    graph,
                    placement: s.settings.rail,
                    dark: _dark,
                    sample: Sample::measured(
                        self.xy,
                        grid,
                        SamplingSource::Adaptive,
                        result.as_ref().map(|r| &r.payload),
                    )
                    .with_taps(&self.read.raw, &self.read.nearest),
                    costs,
                    verify_us,
                    outcome: if result.is_some() {
                        "verified"
                    } else if !budget.has_time_budget() {
                        "interrupted"
                    } else {
                        "no-return"
                    },
                    thresholds: result
                        .as_ref()
                        .map(|r| r.thresholds.clone())
                        .unwrap_or_default(),
                    admitted: result
                        .as_ref()
                        .map(|r| r.admitted.clone())
                        .unwrap_or_default(),
                    changed: result
                        .as_ref()
                        .map(|r| r.changed.clone())
                        .unwrap_or_default(),
                }))
            });
        }
        let read = result?;
        let (control_grid_33x33, corners_px) = build_control_grid_33x33(self.xy, grid.size);
        Some(Repair {
            hit: LatticeChartDecodeHit {
                addresses: None,
                sampling: SamplingSource::Adaptive,
                payload: read.payload,
                soft_grid: grid.clone(),
                module_xy: self.xy.to_vec(),
                stage_tag: "lattice-ordered",
                control_grid_33x33,
                corners_px,
                facet_count: 1,
                chart: None,
            },
            revision: None,
            verify_us,
        })
    }

    fn reread(&self, budget: &BudgetTracker<'_>, log: &mut TrialLog) -> Option<Repair> {
        let start = budget.elapsed_us();
        let grid = &self.read.adaptive;
        let n = grid.size;
        if n > 57
            || self.xy.len() != n * n
            || (!self.stencils.is_empty() && self.stencils.len() != n * n)
        {
            #[cfg(feature = "observation-study")]
            self.event("unsupported", budget);
            return None;
        }
        if !budget.can_afford_us(2200) {
            #[cfg(feature = "observation-study")]
            self.event("held", budget);
            return None;
        }
        let Some(&format) = qristal_codec::rank_soft_format_candidates(grid).first() else {
            #[cfg(feature = "observation-study")]
            self.event("no-format", budget);
            return None;
        };
        let mut support = vec![0u8; n * n];
        for &[u, v] in self.corners {
            for r in (v - 1).max(0)..=v.min(n as i32 - 1) {
                for c in (u - 1).max(0)..=u.min(n as i32 - 1) {
                    let x = &mut support[r as usize * n + c as usize];
                    *x = x.saturating_add(1);
                }
            }
        }
        let erased = erasures(&support, grid);
        let Some(before) =
            BlockEvidence::measure(grid, format, &erased, || budget.can_afford_us(800))
        else {
            #[cfg(feature = "observation-study")]
            self.event("measure-unresolved", budget);
            return None;
        };
        let risk: Vec<_> = grid
            .llr
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let c = i % n;
                let depth = c.min(n - 1 - c);
                (160. / (1 + depth) as f32 + 80. * (1. - (l.abs() / 6.).min(1.))) as u8
            })
            .collect();
        let Some(trace) = before.conflicts(&risk, || budget.can_afford_us(800)) else {
            #[cfg(feature = "observation-study")]
            self.event("conflict-unresolved", budget);
            return None;
        };
        let projection = Projection::measure(&before, budget);
        let state = ProposalState {
            support,
            format,
            before,
            trace,
            start,
            projection,
        };
        let influence = dependencies(&state.trace, n, self.stencils);
        #[cfg(feature = "observation-study")]
        if let Some((graph, study)) = self.binding {
            study.record(budget, || crate::study::Evidence::Parent {
                graph,
                sample: crate::study::Sample::measured(
                    self.xy,
                    grid,
                    SamplingSource::Adaptive,
                    None,
                )
                .with_taps(&self.read.raw, &self.read.nearest),
                layout: state.before.key(),
                corner_support: state.support.clone(),
                influence: influence.clone(),
                support: state
                    .trace
                    .support
                    .iter()
                    .map(|p| p.module as u16)
                    .collect(),
                blocks: (0..state.before.block_count())
                    .filter_map(|i| state.before.observed_block(i))
                    .collect(),
            });
        }
        // Only blocks with an exact contradiction can have nonzero votes.
        // Require that its candidate error pattern actually hits the dual row.
        if format.hamming_errors <= 3
            && state
                .trace
                .support
                .iter()
                .any(|p| state.trace.evidence[p.module] > 0)
        {
            if let Some(xy) = crate::lattice_transport::repair_address_field(
                self.xy,
                &grid.llr,
                &state.trace.evidence,
                n,
                budget,
            ) {
                if let Some(hit) = self.verify(
                    &state,
                    Correction {
                        xy,
                        alignment: None,
                    },
                    budget,
                    log,
                ) {
                    return Some(hit);
                }
            }
        }
        let demand = targets(n, &state, &influence, &erased);
        let version = qristal_codec::Version::from_matrix_size(n)?;
        if demand.is_empty() || version.alignment_centers().is_empty() {
            #[cfg(feature = "observation-study")]
            self.event(
                if demand.is_empty() {
                    "no-demand"
                } else {
                    "no-pattern"
                },
                budget,
            );
            return None;
        }
        if !budget.can_afford_us(1200) {
            #[cfg(feature = "observation-study")]
            self.event("alignment-held", budget);
            return None;
        }
        let module = {
            let sites = alignment_sites(version, &demand);
            let current = sites
                .clone()
                .filter(|(_, s)| *s != 0)
                .min_by_key(|&(_, s)| core::cmp::Reverse(s))
                .map(|p| p.0);
            #[cfg(feature = "observation-study")]
            let current = match self.binding {
                Some((graph, study)) => {
                    order::choose(study, graph, grid, &state, &erased, sites, current, budget)
                }
                None => current,
            };
            current?
        };
        #[cfg(feature = "observation-study")]
        self.event("search", budget);
        let next = alignment_proposal(
            self.gray,
            self.width,
            self.height,
            self.xy,
            &state.support,
            demand,
            n,
            module,
            budget,
        );
        #[cfg(feature = "observation-study")]
        if self.binding.is_some() && next.is_none() {
            self.event(
                if !budget.can_afford_us(500) {
                    "search-limited"
                } else {
                    "no-displacement"
                },
                budget,
            );
        }
        self.verify(&state, next?, budget, log)
    }
    fn verify(
        &self,
        state: &ProposalState,
        proposal: Correction,
        budget: &BudgetTracker<'_>,
        log: &mut TrialLog,
    ) -> Option<Repair> {
        // A generated candidate is not a failed read when admission is denied.
        #[cfg(feature = "observation-study")]
        if let Some((graph, study)) = self.binding {
            study.record(budget, || crate::study::Evidence::Proposed {
                graph,
                alignment: proposal.alignment.clone(),
            });
        }
        if !budget.can_afford_us(350) {
            #[cfg(feature = "observation-study")]
            self.event("patch-held", budget);
            return None;
        }
        let Some(updated) =
            self.read
                .patch(self.gray, self.width, self.height, self.xy, &proposal.xy)
        else {
            #[cfg(feature = "observation-study")]
            self.event("patch-invalid", budget);
            return None;
        };
        let grid = &updated.adaptive;
        let Some(&format) = qristal_codec::rank_soft_format_candidates(grid).first() else {
            #[cfg(feature = "observation-study")]
            self.event("no-format", budget);
            return None;
        };
        let erased = erasures(&state.support, grid);
        // No geometry/triangulation or frame change can enter this method.
        // The optical patch recalibrates all dependent LLRs before the delta.
        let Some((after, stats)) = state
            .before
            .update(grid, format, &erased, false, || budget.can_afford_us(250))
        else {
            #[cfg(feature = "observation-study")]
            self.event("update-unresolved", budget);
            return None;
        };
        #[cfg(feature = "observation-study")]
        self.event("verify", budget);
        let t = budget.elapsed_us();
        let result = updated.decode(budget);
        let verify_us = budget.elapsed_us().saturating_sub(t);
        #[cfg(feature = "observation-study")]
        if let Some((graph, study)) = self.binding {
            study.record(budget, || {
                let footprint = crate::study::Patch {
                    graph,
                    sample: crate::study::Sample::measured(
                        &proposal.xy,
                        grid,
                        SamplingSource::Adaptive,
                        None,
                    )
                    .with_taps(&updated.raw, &updated.nearest),
                    global_llr: result.as_ref().and_then(|(_, soft, source)| {
                        (*source == SamplingSource::Global)
                            .then(|| soft.llr.iter().map(|z| z.to_bits()).collect())
                    }),
                    cells: (0..self.xy.len())
                        .map(|i| {
                            let before = self.read.adaptive.llr[i];
                            let after = grid.llr[i];
                            crate::study::Cell {
                                moved: self.xy[i] != proposal.xy[i],
                                raw: self.read.raw[i].to_bits() != updated.raw[i].to_bits(),
                                nearest: self.read.nearest[i] != updated.nearest[i],
                                llr: before.to_bits() != after.to_bits(),
                                sign: (before < 0.) != (after < 0.),
                                weak: (before.abs() < 1.) != (after.abs() < 1.),
                            }
                        })
                        .collect(),
                    levels: [self.read.levels, updated.levels],
                    invalidated: updated.affected,
                    layout: after.key(),
                    revisions: (state.before.key() == after.key()).then(|| {
                        (0..after.block_count())
                            .filter_map(|i| state.before.revision(&after, i))
                            .collect()
                    }),
                    verified: result
                        .as_ref()
                        .map(|(payload, _, sampling)| (*sampling, crate::study::layout(payload))),
                    verify_us,
                };
                crate::study::Evidence::Patch(Box::new(footprint))
            });
        }
        let Some((payload, soft_grid, sampling)) = result else {
            log.no_hit = log.no_hit.saturating_add(1);
            if log.capture && log.first.is_none() {
                let limited = !budget.can_afford_us(250);
                let r = self.receipt(
                    state,
                    &proposal,
                    &updated,
                    &after,
                    stats,
                    false,
                    budget.elapsed_us().saturating_sub(state.start),
                );
                log.first = Some((Box::new(r), verify_us, limited));
            }
            return None;
        };
        let same = !payload.transposed
            && sampling == SamplingSource::Adaptive
            && payload.mask == format.mask
            && payload.ec_level == format.ec_level
            && payload.version == after.key().version
            && !stats.full;
        let stage_tag = if proposal.alignment.is_some() {
            "lattice-rank-reobserved"
        } else {
            "lattice-syndrome-address"
        };
        let revision = self.receipt(
            state,
            &proposal,
            &updated,
            &after,
            stats,
            same,
            budget.elapsed_us().saturating_sub(state.start),
        );
        let (control_grid_33x33, corners_px) = build_control_grid_33x33(&proposal.xy, grid.size);
        Some(Repair {
            hit: LatticeChartDecodeHit {
                addresses: None,
                sampling,
                payload,
                soft_grid,
                module_xy: proposal.xy,
                stage_tag,
                control_grid_33x33,
                corners_px,
                facet_count: 1,
                chart: None,
            },
            revision: Some(Box::new(revision)),
            verify_us,
        })
    }
    fn receipt(
        &self,
        state: &ProposalState,
        proposal: &Correction,
        updated: &LatticeRead,
        after: &BlockEvidence,
        stats: UpdateStats,
        same: bool,
        elapsed_us: u64,
    ) -> RevisionEvidence {
        let trace = &state.trace;
        let mut watched = vec![false; self.xy.len()];
        let rows = trace
            .witnesses
            .iter()
            .map(|w| {
                let len = state.before.check_bytes(w.block).unwrap_or(0);
                CheckRow {
                    block: w.block as u16,
                    syndrome: w.syndrome.bytes()[..len].to_vec(),
                    lambda: w.conflict.row.bytes()[..len].to_vec(),
                    support: trace
                        .support
                        .iter()
                        .filter(|p| p.block == w.block)
                        .map(|p| {
                            watched[p.module] = true;
                            (
                                p.symbol as u16,
                                p.mask,
                                p.stream_bit as u16,
                                p.module as u16,
                            )
                        })
                        .collect(),
                }
            })
            .collect();
        let taps = |[x, y]: [f64; 2], v: f32| {
            (v != INVALID_LUMA)
                .then_some([[x.floor(), y.floor()], [x.floor() + 1., y.floor() + 1.]])
        };
        let mut moved = 0;
        let sites = self
            .xy
            .iter()
            .zip(&proposal.xy)
            .enumerate()
            .filter_map(|(i, (&p, &q))| {
                let changed = p != q;
                moved += usize::from(changed);
                if !watched[i] && !changed {
                    return None;
                }
                let a = self.read.raw[i];
                let b = updated.raw[i];
                Some(RereadSite {
                    module: i as u16,
                    moved: changed,
                    before_xy: p,
                    after_xy: q,
                    before_support: taps(p, a),
                    after_support: taps(q, b),
                    before_luma: (a != INVALID_LUMA).then_some(a),
                    after_luma: (b != INVALID_LUMA).then_some(b),
                    before_llr: self.read.adaptive.llr[i],
                    after_llr: updated.adaptive.llr[i],
                    suspected: trace.evidence[i],
                })
            })
            .collect();
        RevisionEvidence {
            mask: state.format.mask,
            ec_level: state.format.ec_level as u8,
            same_as_winner: same,
            before_conflicts: trace.contradictory_blocks,
            after_conflicts: after.contradictory_blocks(),
            parser_end: state.projection.end,
            parser_dimension: state.projection.dimension,
            independent_probes: state.projection.probes.clone(),
            before_nullity: state.before.code_nullity(),
            after_nullity: after.code_nullity(),
            changed_signs: stats.changed_signs,
            changed_symbols: stats.changed_symbols,
            changed_erasures: stats.changed_erasures,
            updated_blocks: stats.dirty_blocks,
            rebuilt_bases: stats.rebuilt_bases,
            moved,
            affected_llr: updated.affected,
            total: self.xy.len(),
            layout_rebuilt: stats.full,
            levels_changed: updated.levels != self.read.levels,
            rows,
            sites,
            alignment: proposal.alignment.clone(),
            elapsed_us,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_codec::{encode_bytes, EcLevel, EncodeOptions, Version};
    use qristal_hal::{BudgetPolicy, FixedClock};

    #[test]
    fn witness_mass_is_capped_by_block_not_by_bit_count() {
        let block = Target {
            row: 4,
            col: 5,
            witness: Some(0),
            weight: 14,
        };
        let other = Target {
            row: 4,
            col: 5,
            witness: Some(1),
            weight: 5,
        };
        let bit = Target {
            row: 3,
            col: 4,
            witness: None,
            weight: 8,
        };
        assert_eq!(
            utility(&[block, block, other, bit], 4, 5, 3),
            3 * (14 + 5) + 16
        );
        assert_eq!(utility(&[block], 4, 2, 3), 0);
    }

    #[test]
    fn exact_conflicts_and_free_bits_are_different_measurements() {
        let mask = 4;
        let ec_level = EcLevel::M;
        let symbol = encode_bytes(
            b"probe",
            EncodeOptions {
                version: Some(Version(4)),
                mask: Some(mask),
                ec_level,
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = symbol.size;
        let mut grid = SoftGrid {
            size: n,
            llr: symbol
                .modules
                .iter()
                .map(|&b| if b == 0 { 4. } else { -4. })
                .collect(),
        };
        let format = DecodedFormat {
            mask,
            ec_level,
            hamming_errors: 0,
            score: 0.,
        };
        let mut erased = vec![0; n * n];
        let a = BlockEvidence::measure(&grid, format, &erased, || true).unwrap();
        let error = a.sites()[0].module;
        erased[a.sites()[13].module] = 1;
        grid.llr[error] *= -1.;
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let measure = |g: &SoftGrid, e: &[u8]| {
            let before = BlockEvidence::measure(g, format, e, || true).unwrap();
            let trace = before.conflicts(e, || true).unwrap();
            let projection = Projection::measure(&before, &budget);
            ProposalState {
                projection,
                support: vec![1; n * n],
                format,
                before,
                trace,
                start: 0,
            }
        };
        let bad = measure(&grid, &erased);
        assert!(bad.projection.probes.is_empty());
        assert!(bad.trace.support.iter().any(|p| p.module == error));
        assert!(bad.trace.support.iter().all(|p| erased[p.module] == 0));
        let d = dependencies(&bad.trace, n, &[]);
        let t = targets(n, &bad, &d, &erased);
        assert!(t
            .iter()
            .any(|p| p.witness.is_some() && usize::from(p.row) * n + usize::from(p.col) == error));
        for s in a.sites().iter().filter(|s| s.block == 0) {
            erased[s.module] = 1;
        }
        let free = measure(&grid, &erased);
        assert!(free.trace.support.is_empty());
        assert_eq!(
            free.before.code_nullity(),
            Some(free.projection.probes.len())
        );
        assert!(!free.projection.probes.is_empty());
        assert!(free
            .projection
            .probes
            .iter()
            .all(|&i| erased[usize::from(i)] != 0));
    }
}
