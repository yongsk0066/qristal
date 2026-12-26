//! Direct camera samples do not have the likelihood calibration assumed
//! by the edge fitter. A new observation must earn its own verification.
//! This experiment deliberately has no commit capability.
use super::*;
use crate::study::{Evidence, Sample, Study};

pub(crate) fn audit_direct(
    gray: &[u8],
    width: usize,
    height: usize,
    hit: Input<'_>,
    budget: &BudgetTracker<'_>,
    study: &Study,
) {
    let n = hit.payload.version.matrix_size();
    let count = n * n;
    let skip = |outcome| {
        study.record(budget, || Evidence::Rebound {
            outcome,
            changed: 0,
            sample: None,
        })
    };
    if hit.module_xy.len() != count
        || hit.soft_grid.size != n
        || hit.soft_grid.llr.len() != count
        || hit.module_xy.iter().flatten().any(|x| !x.is_finite())
    {
        return skip("missing-centers");
    }
    let mut review = Review::default();
    if hit.sampling != SamplingSource::Direct {
        skip("native-source");
        measured_fit(gray, width, height, hit, budget, &mut review, Some(study));
        return;
    }
    if budget.evaluations().saturating_add(3) > budget.evaluation_limit()
        || !budget.can_afford_us(retry_cost(count))
    {
        return skip("held");
    }
    let (grid, raw) =
        super::super::sample_adaptive_with_raw(gray, width, height, hit.module_xy, n, None);
    let ctx = ModuleOpticalContext::with_ledger(&grid, Some(budget.verification_ledger()));
    let entered = budget.can_afford_us(140);
    let result = if entered {
        let result = decode_soft_grid_with_budget(&ctx, true, Some(budget));
        budget.record_evaluation();
        result
    } else {
        None
    };
    let same = result.as_ref().is_some_and(|p| same_code(hit.payload, p));
    study.record(budget, || Evidence::Rebound {
        outcome: if same {
            "verified"
        } else if result.is_some() {
            "conflict"
        } else if !entered || !budget.has_budget() {
            "interrupted"
        } else {
            "no-read"
        },
        changed: grid
            .llr
            .iter()
            .zip(&hit.soft_grid.llr)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count(),
        sample: Some(
            Sample::measured(
                hit.module_xy,
                &grid,
                SamplingSource::Adaptive,
                result.as_ref(),
            )
            .with_raw(Some(&raw)),
        ),
    });
    if let Some(payload) = result.as_ref().filter(|_| same) {
        let new = Input {
            payload,
            soft_grid: &grid,
            sampling: SamplingSource::Adaptive,
            ..hit
        };
        measured_fit(gray, width, height, new, budget, &mut review, Some(study));
    }
}
