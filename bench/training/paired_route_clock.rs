//! Copied only into the private training build. Each intervention starts
//! from the same image, completes the same prefix under the same evaluation
//! and Q48 budgets, and replays its measured action costs. A synthetic wait
//! can REDUCE remaining slack at the branch. From that instant the clock
//! measures real elapsed time. No status or time is copied from a sibling.
use crate::lattice_transport::LatticeTransportState;
use qristal_hal::{BudgetTracker, MonotonicClock};
use std::{
    sync::{
        atomic::{AtomicU64, Ordering::SeqCst},
        Mutex, OnceLock,
    },
    time::Instant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Event {
    stage: &'static str,
    action: &'static str,
    id: u64,
}
#[derive(Debug, PartialEq)]
pub struct Prefix {
    pub features: [f32; 34],
    pub observations: [u64; 7],
    pub resources: [u64; 6],
}

pub struct Replay {
    elapsed: AtomicU64,
    // Zero outside a timed suffix. Only the main thread switches modes,
    // between parallel jobs, before dispatching the next branch.
    suffix: AtomicU64,
    state: Mutex<Option<State>>,
}

struct State {
    start: u64,
    index: usize,
    events: Vec<(Event, u64)>,
    request: Option<(u64, u8)>,
    graph: Option<LatticeTransportState>,
    prefix: Option<Prefix>,
}

pub static RECOMMENDATION: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(255);
pub static CLOCK: Replay = Replay {
    elapsed: AtomicU64::new(0),
    suffix: AtomicU64::new(0),
    state: Mutex::new(None),
};

fn instant() -> u64 {
    static ZERO: OnceLock<Instant> = OnceLock::new();
    1 + ZERO.get_or_init(Instant::now).elapsed().as_micros() as u64
}

impl MonotonicClock for Replay {
    fn now_us(&self) -> u64 {
        let start = self.suffix.load(SeqCst);
        self.elapsed.load(SeqCst) + if start == 0 { 0 } else { instant() - start }
    }
    fn completed(&self, stage: &'static str, action: &'static str, id: u64) {
        if self.suffix.load(SeqCst) != 0 {
            return;
        }
        let mut locked = self.state.lock().unwrap();
        let state = locked.as_mut().unwrap();
        let event = Event { stage, action, id };
        let time = if state.request.is_some() {
            let (expected, time) = state.events[state.index];
            assert_eq!(expected, event, "prefix diverged");
            time
        } else {
            let time = instant() - state.start;
            state.events.push((event, time));
            time
        };
        self.elapsed.store(time, SeqCst);
        state.index += 1;
    }
}

impl Replay {
    pub fn reset(&self, request: Option<(u64, u8)>) {
        let mut locked = self.state.lock().unwrap();
        RECOMMENDATION.store(255, SeqCst);
        self.elapsed.store(0, SeqCst);
        self.suffix.store(0, SeqCst);
        if request.is_none() {
            *locked = Some(State {
                start: instant(),
                index: 0,
                events: Vec::new(),
                request: None,
                graph: None,
                prefix: None,
            });
        } else {
            let state = locked.as_mut().unwrap();
            assert!(state.prefix.is_some() && state.graph.is_some());
            state.request = request;
            state.index = 0;
        }
    }

    pub fn prefix(&self) -> Option<Prefix> {
        let guard = self.state.lock().unwrap();
        let state = guard.as_ref().unwrap();
        if state.request.is_some() {
            assert_eq!(state.index, state.events.len());
            assert_ne!(self.suffix.load(SeqCst), 0, "intervention never reached");
        }
        state.prefix.as_ref().map(|p| Prefix {
            features: p.features,
            observations: p.observations,
            resources: p.resources,
        })
    }

    pub fn entered(&self) -> bool {
        self.suffix.load(SeqCst) != 0
    }

    pub fn arm(
        &self,
        budget: &BudgetTracker<'_>,
        g: &LatticeTransportState,
        features: [f32; 34],
        observations: [u64; 7],
    ) -> Option<(u64, u8)> {
        let ledger = budget.verification_ledger();
        let prefix = Prefix {
            features,
            observations,
            resources: [
                budget.elapsed_us(),
                budget.remaining_us(),
                budget.evaluations() as u64,
                budget.evaluation_limit() as u64,
                ledger.trials() as u64,
                ledger.spent_alpha_q48(),
            ],
        };
        let mut locked = self.state.lock().unwrap();
        let s = locked.as_mut().unwrap();
        let result = if let Some((slack, arm)) = s.request {
            assert_eq!(s.index, s.events.len());
            assert_eq!(s.prefix.as_ref(), Some(&prefix));
            assert_eq!(s.graph.as_ref().unwrap(), g);
            let wait = budget.remaining_us().checked_sub(slack).unwrap();
            self.elapsed.fetch_add(wait, SeqCst);
            Some((slack, arm))
        } else {
            s.graph = Some(g.clone());
            s.prefix = Some(prefix);
            None
        };
        drop(locked);
        self.suffix.store(instant(), SeqCst);
        result
    }
}
