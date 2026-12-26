use super::Frontier;
use alloc::boxed::Box;
use qristal_hal::BudgetTracker;
use qristal_trace::{DecisionRecord, GraphStep};

/// The queue supplies the original offer, never the next global work id.
#[derive(Clone, Copy)]
pub(in crate::engine) struct Dispatch {
    pub frame: u64,
    pub offer: crate::scheduler::Offer,
    /// Time before the engine clock started, already debited at admission.
    pub preparation_us: u64,
}

impl Frontier {
    pub(in crate::engine) fn bind(&mut self, current: Option<Dispatch>) {
        if let Some(d) = current {
            self.origin.get_or_insert((d.frame, d.offer.seq));
        }
    }

    pub(in crate::engine) fn start(
        &self,
        current: Option<Dispatch>,
        budget: &BudgetTracker<'_>,
        source: &'static str,
    ) -> Option<Box<GraphStep>> {
        let Dispatch { frame, offer, .. } = current?;
        let (root_frame, root_seq) = self.origin?;
        let ledger = budget.verification_ledger();
        Some(Box::new(GraphStep {
            frame,
            seq: offer.seq,
            root_frame,
            root_seq,
            source,
            admission_us: offer.horizon_us,
            admission_evals: offer.eval_limit,
            waiting: self.paused.len() as u8,
            limit_us: budget.limit_elapsed_us(),
            evaluations: [budget.evaluations() as u64; 2],
            trials: [ledger.trials() as u64; 2],
            spent_q48: [ledger.spent_alpha_q48(); 2],
            ..Default::default()
        }))
    }

    pub(in crate::engine) fn label(
        r: &mut DecisionRecord,
        progress: &crate::chart_atlas::ChartProgress,
    ) {
        if let Some(s) = r.step.as_mut() {
            s.graph = progress.ordinal;
            s.predecessor = progress.predecessor;
            s.scale_eighths = progress.scale_eighths;
        }
    }

    pub(in crate::engine) fn finish(r: &mut DecisionRecord, budget: &BudgetTracker<'_>) {
        if let Some(s) = r.step.as_mut() {
            let ledger = budget.verification_ledger();
            s.evaluations[1] = budget.evaluations() as u64;
            s.trials[1] = ledger.trials() as u64;
            s.spent_q48[1] = ledger.spent_alpha_q48();
        }
    }
}
