//! Reader-local interventions on the *same* first eligible alignment.
//! The detector, interpolation, optical calibration and codec stay shared.
//! Cancellation of pricing never selects the best incomplete prefix.
use super::*;
mod translation;
use crate::study::{AlignmentOrder as Order, Choice, Estimate, Evidence, Offer, Study};

fn estimate(
    order: Order,
    grid: &SoftGrid,
    state: &ProposalState,
    erased: &[u8],
    module: usize,
    budget: &BudgetTracker<'_>,
) -> Option<Estimate> {
    let n = grid.size;
    let (r, c) = (module / n, module % n);
    let radius = (n / 3).clamp(6, 12);
    let distance = |i: usize| (i / n).abs_diff(r).max((i % n).abs_diff(c));
    let mut e = Estimate::default();
    for y in r - 2..=r + 2 {
        for x in c - 2..=c + 2 {
            let i = y * n + x;
            e.pattern_errors += usize::from((grid.llr[i] < 0.) != (distance(i) != 1));
        }
    }
    if order == Order::Optical {
        return Some(e);
    }
    if matches!(order, Order::Translation | Order::Area) {
        e.translation = Some(translation::score(
            grid,
            module,
            state.before.sites().iter().map(|s| s.module),
            order == Order::Area,
        ));
        return Some(e);
    }
    let mut mask = vec![false; n * n];
    for site in state.before.sites() {
        let i = site.module;
        if erased[i] != 0 && distance(i) < radius {
            mask[i] = true;
            e.covered += 1;
            e.unsupported += usize::from(state.support[i] == 0);
        }
    }
    // The optimistic count comparison assumes all covered unknowns can
    // become known. Price the supported rank query separately below.
    let more = || budget.can_afford_us(1200);
    if matches!(
        order,
        Order::Price | Order::Binary | Order::Symbol | Order::Mixed
    ) {
        let b = state.before.burden(&mask, more)?;
        e.binary = Some(b.iter().map(|p| p.binary).sum());
        e.symbol = Some(b.iter().map(|p| p.symbol).sum());
        e.mixed = Some(b.iter().map(|p| p.mixed()).sum());
    }
    if matches!(order, Order::Price | Order::Rank) {
        // The diagnostic erasure model keeps points without geometric
        // support erased even if their likelihood changes. Never count
        // these as eliminating degrees of freedom in this query.
        for (q, &support) in mask.iter_mut().zip(&state.support) {
            *q &= support != 0;
        }
        let blocks = state.before.forecast(&mask, more)?;
        e.rank_gain = Some(
            blocks
                .iter()
                .map(|f| f.parent.shape.nullity() - f.remaining.nullity())
                .sum(),
        );
    }
    Some(e)
}

fn priority(policy: Order, e: &Estimate) -> usize {
    // All ties keep the earlier camera utility, then the first site.
    match policy {
        Order::Coverage => e.covered,
        Order::Rank => e.rank_gain.unwrap_or_default(),
        Order::Binary => usize::MAX - e.binary.unwrap_or(usize::MAX),
        Order::Symbol => usize::MAX - e.symbol.unwrap_or(usize::MAX),
        Order::Mixed => usize::MAX - e.mixed.unwrap_or(usize::MAX),
        Order::Optical => e.pattern_errors,
        _ => 0,
    }
}

fn at(offers: &[Offer], index: usize) -> Option<usize> {
    offers
        .get(index)
        .filter(|o| o.original > 0)
        .map(|o| o.module)
}

pub(super) fn choose(
    study: &Study,
    graph: u8,
    grid: &SoftGrid,
    state: &ProposalState,
    erased: &[u8],
    sites: impl Iterator<Item = (usize, usize)>,
    original: Option<usize>,
    budget: &BudgetTracker<'_>,
) -> Option<usize> {
    let policy = study.alignment_order();
    if policy == Order::Current && !study.settings.record {
        return original;
    }
    let start = budget.elapsed_us();
    let mut offers: Vec<_> = sites
        .map(|(module, original)| Offer {
            module,
            original,
            estimate: None,
        })
        .collect();
    let mut outcome = "selected";
    let selected = match policy {
        Order::Skip => {
            outcome = "skipped";
            None
        }
        Order::Current => original,
        Order::Site(index) => at(&offers, index),
        _ => {
            let mut best = None;
            let mut top = (0u128, 1u64);
            let mut utility = 0;
            for offer in &mut offers {
                if offer.original == 0 {
                    continue;
                }
                offer.estimate = estimate(policy, grid, state, erased, offer.module, budget);
                let Some(e) = offer.estimate.as_ref() else {
                    outcome = "held";
                    break;
                };
                let score = e
                    .translation
                    .unwrap_or_else(|| (priority(policy, e) as u128, 1));
                if translation::compare(score, top)
                    .then(offer.original.cmp(&utility))
                    .is_gt()
                {
                    best = Some(offer.module);
                    top = score;
                    utility = offer.original;
                }
            }
            if outcome == "held" || !budget.can_afford_us(1200) {
                outcome = "held";
                None
            } else if policy == Order::Price {
                original
            } else {
                best
            }
        }
    };
    if outcome == "selected" && selected.is_none() {
        outcome = "no-site";
    }
    let pricing_us = budget.elapsed_us().saturating_sub(start);
    study.record(budget, || {
        Evidence::Choice(Choice {
            graph,
            policy,
            original,
            selected,
            offers,
            outcome,
            pricing_us,
        })
    });
    selected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinal_never_promotes_or_compacts_unsupported_sites() {
        let table = [
            Offer {
                module: 45,
                original: 0,
                estimate: None,
            },
            Offer {
                module: 99,
                original: 1,
                estimate: None,
            },
        ];
        assert_eq!(at(&[], 0), None);
        assert_eq!(at(&table, 0), None);
        assert_eq!(at(&table, 1), Some(99));
        assert_eq!(at(&table, 2), None);
    }
}
