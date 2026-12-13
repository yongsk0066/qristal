//! A revision is tied to a particular read of the sensor and QR layout.
//! Diagnostic sign corrections are never written into the optical grid.
use super::{
    build_control_grid_33x33, ranked_alignment_proposal, BudgetTracker, LatticeChartDecodeHit,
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
    pub revision: Box<RevisionEvidence>,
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
        self.attempt_logged(budget, &mut TrialLog::default())
    }
    pub fn attempt_logged(&self, budget: &BudgetTracker<'_>, log: &mut TrialLog) -> Option<Repair> {
        let start = budget.elapsed_us();
        let grid = &self.read.adaptive;
        let n = grid.size;
        if n > 57
            || self.xy.len() != n * n
            || (!self.stencils.is_empty() && self.stencils.len() != n * n)
            || !budget.can_afford_us(2200)
        {
            return None;
        }
        let format = *qristal_codec::rank_soft_format_candidates(grid).first()?;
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
        let before = BlockEvidence::measure(grid, format, &erased, || budget.can_afford_us(800))?;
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
        let trace = before.conflicts(&risk, || budget.can_afford_us(800))?;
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
        let next = ranked_alignment_proposal(
            self.gray,
            self.width,
            self.height,
            self.xy,
            &state.support,
            demand,
            n,
            budget,
        )?;
        self.verify(&state, next, budget, log)
    }
    fn verify(
        &self,
        state: &ProposalState,
        proposal: Correction,
        budget: &BudgetTracker<'_>,
        log: &mut TrialLog,
    ) -> Option<Repair> {
        if !budget.can_afford_us(350) {
            return None;
        }
        let updated = self
            .read
            .patch(self.gray, self.width, self.height, self.xy, &proposal.xy)?;
        let grid = &updated.adaptive;
        let format = *qristal_codec::rank_soft_format_candidates(grid).first()?;
        let erased = erasures(&state.support, grid);
        // No geometry/triangulation or frame change can enter this method.
        // The optical patch recalibrates all dependent LLRs before the delta.
        let (after, stats) = state
            .before
            .update(grid, format, &erased, false, || budget.can_afford_us(250))?;
        let t = budget.elapsed_us();
        let result = updated.decode(budget);
        let verify_us = budget.elapsed_us().saturating_sub(t);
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
            revision: Box::new(revision),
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
