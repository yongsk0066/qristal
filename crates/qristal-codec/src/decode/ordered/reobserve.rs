//! Tightening observations and repairing the word are separate actions.
//! A witness w for the wide prefix P annihilates every column in P. Thus
//! merely reversing a measured sign there cannot resolve w·s = 1. Only
//! independent evidence that retires columns can make room in the charged
//! order for a previously excluded column where w·h_j = 1.
use super::{
    exception::{self, Price, Selection},
    RankOrder, SoftGrid,
};
use crate::{
    block_evidence::{BlockEvidence, UpdateStats},
    syndrome::Syndrome,
};
use alloc::{vec, vec::Vec};

#[derive(Clone, Debug)]
pub struct OrderConflict {
    pub block: usize,
    pub checks: usize,
    pub syndrome: Syndrome,
    /// Separates the primary support. The single-exception scan is
    /// excluded by full residual matching, not by this one row.
    pub witness: Syndrome,
    pub prefix: u8,
    /// Known modules in P. An outside measurement cannot be inserted as
    /// a free correction. A new, opposing measurement here can retire a
    /// charged column and let the entire next tied tier enter.
    pub candidates: Vec<u16>,
    /// Unlocked, outside modules on which this row is nonzero.
    pub outside: Vec<u16>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Remeasurement {
    pub module: u16,
    /// Independently measured sign to lock on the revised pass.
    pub llr: f32,
}
#[derive(Clone, Debug)]
pub struct OrderRevision {
    pub conflicts: Vec<OrderConflict>,
    pub changed: Vec<Remeasurement>,
    pub stats: UpdateStats,
}
pub(super) type Observer<'a> = dyn FnMut(&[OrderConflict]) -> Option<Vec<Remeasurement>> + 'a;

pub(super) struct Scans {
    pub plans: Vec<Price>,
    pub tiers: Vec<Selection>,
    pub available: Vec<usize>,
}

fn scan(
    evidence: &BlockEvidence,
    block: usize,
    rows: &[[u8; 8]],
    cap: usize,
    order: RankOrder,
    mut more: impl FnMut() -> bool,
) -> Option<(Price, Selection, usize)> {
    let (q, s) = evidence.quotient(block)?;
    let mut available = cap;
    let mut counts = [0_u16; 256];
    for (charges, &erased) in rows.iter().zip(q.unknown()) {
        available = available.checked_sub(erased.count_ones() as usize)?;
        for (k, &tier) in charges.iter().enumerate() {
            if erased & (1 << k) == 0 {
                counts[tier as usize] += 1;
            }
        }
    }
    let plan = exception::price(&counts, available, order);
    let tier = exception::select(q, s, rows, plan, &mut more)?;
    // With no tail there are no cheaper unlocked columns to exchange.
    if matches!(tier, Selection::Excluded(_)) && plan.tail.is_none() {
        return None;
    }
    Some((plan, tier, available))
}

impl Scans {
    pub fn run(
        evidence: &BlockEvidence,
        costs: &[u8],
        cap: usize,
        order: RankOrder,
        mut more: impl FnMut() -> bool,
    ) -> Option<Self> {
        let charges = evidence.charges(costs, &mut more)?;
        let n = charges.len();
        let mut out = Self {
            plans: Vec::with_capacity(n),
            tiers: Vec::with_capacity(n),
            available: Vec::with_capacity(n),
        };
        for (i, rows) in charges.iter().enumerate() {
            let (plan, tier, left) = scan(evidence, i, rows, cap, order, &mut more)?;
            out.plans.push(plan);
            out.tiers.push(tier);
            out.available.push(left);
        }
        Some(out)
    }
    pub fn blocked(&self) -> bool {
        self.tiers
            .iter()
            .any(|t| matches!(t, Selection::Excluded(_)))
    }

    pub fn requests(
        &self,
        evidence: &BlockEvidence,
        costs: &[u8],
        mut more: impl FnMut() -> bool,
    ) -> Option<Vec<OrderConflict>> {
        let mut indices = vec![None; self.tiers.len()];
        let mut conflicts = Vec::new();
        for (block, tier) in self.tiers.iter().enumerate() {
            if let Selection::Excluded(witness) = tier {
                let (_, syndrome) = evidence.quotient(block)?;
                if !witness.dot(syndrome) {
                    return None;
                }
                indices[block] = Some(conflicts.len());
                conflicts.push(OrderConflict {
                    block,
                    checks: evidence.check_bytes(block)?,
                    syndrome,
                    witness: *witness,
                    prefix: self.plans[block].prefix,
                    candidates: Vec::new(),
                    outside: Vec::new(),
                });
            }
        }
        for p in evidence.sites() {
            if p.stream_bit % 64 == 0 && !more() {
                return None;
            }
            let Some(i) = indices[p.block] else { continue };
            let (q, _) = evidence.quotient(p.block)?;
            if costs[p.module] == 255 || q.unknown()[p.symbol] & p.mask != 0 {
                continue;
            }
            let c = &mut conflicts[i];
            let module = u16::try_from(p.module).ok()?;
            if costs[p.module] <= c.prefix {
                c.candidates.push(module);
            } else if c.witness.dot(q.column(p.symbol, p.mask)?) {
                c.outside.push(module);
            }
        }
        conflicts
            .iter()
            .all(|c| !c.candidates.is_empty() && !c.outside.is_empty())
            .then_some(conflicts)
    }

    /// Only excluded blocks can contain newly measured sites. Unaffected
    /// first-feasible tiers, solutions and prices are retained verbatim.
    pub fn refresh(
        &mut self,
        evidence: &BlockEvidence,
        costs: &[u8],
        cap: usize,
        order: RankOrder,
        mut more: impl FnMut() -> bool,
    ) -> Option<()> {
        let charges = evidence.charges(costs, &mut more)?;
        for (i, tier) in self.tiers.iter_mut().enumerate() {
            if !matches!(tier, Selection::Excluded(_)) {
                continue;
            }
            let (plan, next, left) = scan(evidence, i, &charges[i], cap, order, &mut more)?;
            if left != self.available[i] || !matches!(next, Selection::Solved(_)) {
                return None;
            }
            self.plans[i] = plan;
            *tier = next;
        }
        more().then_some(())
    }
}

/// Apply changes to a private copy only. Never let a callback open a new
/// erasure, a second block, an existing lock, or a different QR layout.
pub(super) fn commit(
    conflicts: &[OrderConflict],
    changes: &[Remeasurement],
    grid: &mut SoftGrid,
    costs: &mut [u8],
) -> Option<()> {
    if changes.is_empty() || changes.len() > grid.llr.len() {
        return None;
    }
    let mut eligible = vec![false; grid.llr.len()];
    for c in conflicts {
        for &module in &c.candidates {
            eligible[usize::from(module)] = true;
        }
    }
    for change in changes {
        let i = usize::from(change.module);
        if !*eligible.get(i)?
            || costs[i] == 255
            || !change.llr.is_finite()
            || change.llr == 0.
            || grid.llr[i] == 0.
            || (change.llr < 0.) == (grid.llr[i] < 0.)
        {
            return None;
        }
        grid.llr[i] = change.llr;
        costs[i] = 255;
    }
    Some(())
}
