//! Suspension of the two independent spectral fits on *one* immutable
//! sensor support. A tile owns a disjoint range of point indices. No
//! result is visible to the next fit or the graph before the whole pass
//! has been materialized in index order.
use super::{AcquisitionStop, Batch, BudgetTracker};
use qristal_hal::ParallelPool;
use std::sync::Mutex;

pub(super) const STRIDE: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pass {
    Pilot,
    Phase { record: bool },
    Angular,
}

impl Pass {
    fn stage(self, resume: bool) -> &'static str {
        match (self, resume) {
            (Self::Pilot, false) => "spectrum",
            (Self::Pilot, true) => "spectrum-resume",
            (_, false) => "spectrum-refine",
            (_, true) => "spectrum-refine-resume",
        }
    }
    fn retain(self) -> bool {
        // An angular proposal has a different prior. It must neither publish
        // to the pilot nor invalidate a suspended phase-based measurement.
        cfg!(feature = "learned-lattice") && self != Self::Angular
    }
}

/// Keep at most one unfinished pass on its original support. Each slot
/// holds *all* fits and (if requested) their original priors, or nothing.
struct Staged {
    pass: Pass,
    count: usize,
    slots: Vec<Option<Batch>>,
}

#[derive(Default)]
pub(super) struct Pending(Mutex<Option<Staged>>);

impl Pending {
    pub(super) fn run<R>(
        &self,
        pass: Pass,
        count: usize,
        budget: &BudgetTracker<'_>,
        pool: &impl ParallelPool,
        compute: impl Fn(usize, &BudgetTracker<'_>) -> Option<Batch> + Sync,
        commit: impl FnOnce(&[Option<Batch>]) -> Result<R, AcquisitionStop>,
    ) -> Result<R, AcquisitionStop> {
        use AcquisitionStop::Interrupted;
        if !budget.has_time_budget() {
            return Err(Interrupted);
        }
        // Sole ownership during execution. Never hold a lock across the
        // worker barrier or the graph builder. More detailed receipts may
        // require measured priors absent from a lighter previous attempt.
        let prior = if pass.retain() {
            self.0
                .lock()
                .unwrap()
                .take()
                .filter(|p| p.pass == pass && p.count == count)
        } else {
            None
        };
        let starts = (0..count)
            .step_by(STRIDE)
            .filter(|i| prior.as_ref().is_none_or(|p| p.slots[i / STRIDE].is_none()))
            .collect::<Vec<_>>();
        let units = starts.iter().map(|&i| (count - i).min(STRIDE)).sum();
        let mut pieces = if starts.is_empty() {
            Vec::new()
        } else {
            pool.map_scoped_tiles(
                pass.stage(prior.is_some()),
                units,
                &starts,
                budget,
                |_, &i, window| compute(i, window),
            )
        };
        if let Some(mut p) = prior {
            for (start, part) in starts.into_iter().zip(pieces) {
                let slot = &mut p.slots[start / STRIDE];
                debug_assert!(slot.is_none());
                *slot = part;
            }
            pieces = p.slots;
        }
        let complete = pieces.len() == count.div_ceil(STRIDE) && pieces.iter().all(Option::is_some);
        let result = if complete && budget.has_time_budget() {
            commit(&pieces)
        } else {
            Err(Interrupted)
        };
        if pass.retain() && matches!(result, Err(Interrupted)) && pieces.iter().any(Option::is_some)
        {
            // A worker that returned None progressed only partway. Its
            // tile remains a hole even if a later worker finished first.
            *self.0.lock().unwrap() = Some(Staged {
                pass,
                count,
                slots: pieces,
            });
        }
        result
    }
}

#[cfg(all(test, feature = "learned-lattice"))]
mod tests {
    use super::*;
    use crate::lattice_transport::reciprocal::Fit;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use qristal_hal::{BudgetPolicy, FixedClock, SequentialPool};

    fn tile(start: usize, count: usize) -> Batch {
        let fits = (start..(start + STRIDE).min(count))
            .map(|i| Fit::prior([i as f64, 0., 0., 1.]))
            .collect();
        Batch {
            fits,
            recorded: Vec::new(),
        }
    }
    fn values(parts: &[Option<Batch>]) -> Result<Vec<usize>, AcquisitionStop> {
        Ok(parts
            .iter()
            .flatten()
            .flat_map(|b| b.fits.iter().map(|f| f.frame[0] as usize))
            .collect())
    }

    #[test]
    fn all_nonprefix_masks_are_equivalent_to_one_full_measurement() {
        let n = 4 * STRIDE + 9;
        let d = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let phase = Pass::Phase { record: false };
        for mask in 0..32 {
            let progress = Pending::default();
            let calls: [AtomicUsize; 5] = Default::default();
            let compute = |start: usize| {
                calls[start / STRIDE].fetch_add(1, Ordering::Relaxed);
                tile(start, n)
            };
            let first = progress.run(
                phase,
                n,
                &d,
                &SequentialPool,
                |i, _| (mask & (1 << (i / STRIDE)) != 0).then(|| compute(i)),
                |parts| {
                    assert_eq!(mask, 31);
                    values(parts)?;
                    // Downstream graph construction can still be preempted.
                    Err::<(), _>(AcquisitionStop::Interrupted)
                },
            );
            assert!(matches!(first, Err(AcquisitionStop::Interrupted)));
            // An independent angular fit can neither consume nor replace saved tiles.
            let other = progress.run(Pass::Angular, n, &d, &SequentialPool, |_, _| None, values);
            assert!(matches!(other, Err(AcquisitionStop::Interrupted)));
            let resumed = progress
                .run(
                    phase,
                    n,
                    &d,
                    &SequentialPool,
                    |i, _| Some(compute(i)),
                    values,
                )
                .unwrap();
            assert_eq!(resumed, (0..n).collect::<Vec<_>>());
            assert!(calls.iter().all(|c| c.load(Ordering::Relaxed) == 1));
            assert!(progress.0.lock().unwrap().is_none());
        }
    }

    #[test]
    fn cancellation_and_pass_changes_cannot_fabricate_evidence() {
        let d = BudgetTracker::new(&FixedClock(1), BudgetPolicy::realtime_42ms());
        let stop = core::sync::atomic::AtomicBool::new(true);
        let expired =
            BudgetTracker::with_abort(&FixedClock(1), BudgetPolicy::realtime_42ms(), Some(&stop));
        let light = Pass::Phase { record: false };
        let count = 2 * STRIDE;
        for (pass, n) in [
            (Pass::Pilot, count),
            (Pass::Phase { record: true }, count),
            (light, count - 1),
        ] {
            let progress = Pending::default();
            let first = progress.run(
                light,
                count,
                &d,
                &SequentialPool,
                |i, _| (i == 0).then(|| tile(i, count)),
                values,
            );
            assert!(matches!(first, Err(AcquisitionStop::Interrupted)));
            let never = progress.run(
                light,
                count,
                &expired,
                &SequentialPool,
                |_, _| panic!(),
                values,
            );
            assert!(never.is_err());
            assert!(progress.0.lock().unwrap().is_some());
            let called = AtomicUsize::new(0);
            let result = progress
                .run(
                    pass,
                    n,
                    &d,
                    &SequentialPool,
                    |i, _| {
                        called.fetch_add(1, Ordering::Relaxed);
                        Some(tile(i, n))
                    },
                    values,
                )
                .unwrap();
            assert_eq!(result.len(), n);
            assert_eq!(called.load(Ordering::Relaxed), 2);
        }
    }
}
