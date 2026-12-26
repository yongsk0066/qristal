//! Optional map profiling. The caller's thread is one of the workers.
//! Timestamps in Y are wall nanoseconds since entering this API call.
//! Remaining times are logical microseconds from the shared tracker, or
//! "-" for an untimed map. An invoked worker that only checks cancellation
//! participates but may complete zero tiles. Empty threads are not counted.
//! No timestamps, labels or metadata are used by the decoder.
use qristal_hal::{BudgetTracker, NativeWorkStealingPool, ParallelPool};
use std::{
    env,
    sync::{Mutex, OnceLock},
    thread::{self, ThreadId},
    time::Instant,
};

pub(super) struct Probe {
    logical: usize,
    executor: NativeWorkStealingPool,
    detailed: bool,
    #[cfg(feature = "observation-study")]
    plan: Option<(bool, bool)>,
    epoch: Instant,
    records: Mutex<Vec<Row>>,
}

struct Tile {
    thread: ThreadId,
    start: Instant,
    stop: Instant,
    finished: bool,
}

struct Request<'a, 'b> {
    stage: &'static str,
    units: usize,
    budget: Option<&'a BudgetTracker<'b>>,
    scoped: Option<qristal_hal::TileDispatch>,
}

struct Detail {
    stage: &'static str,
    units: usize,
    caller: ThreadId,
    dispatch: Instant,
    joined: Instant,
    before_us: Option<u64>,
    after_us: Option<u64>,
    // Retain the raw per-item indices until *after* the timed decode.
    tiles: Vec<OnceLock<Tile>>,
}

struct Row {
    n: usize,
    width: usize,
    us: u128,
    detail: Option<Detail>,
    #[cfg(feature = "observation-study")]
    plan: Option<(usize, u64, Option<u64>)>,
}

impl Detail {
    fn emit(self, key: &str, id: usize, epoch: Instant) {
        let mut participants = Vec::new();
        let mut mask = String::with_capacity(self.tiles.len());
        let mut first = self.joined;
        let mut last = self.dispatch;
        let mut work_ns = 0;
        let mut finished = 0;
        for entry in self.tiles {
            let t = entry.into_inner().expect("unscheduled index");
            if !participants.contains(&t.thread) {
                participants.push(t.thread);
            }
            first = first.min(t.start);
            last = last.max(t.stop);
            work_ns += (t.stop - t.start).as_nanos();
            finished += usize::from(t.finished);
            mask.push(if t.finished { '1' } else { '0' });
        }
        let us = |t: Option<u64>| t.map_or_else(|| "-".to_owned(), |n| n.to_string());
        let ns = |t: Instant| (t - epoch).as_nanos();
        let mut ts = [ns(first).to_string(), ns(last).to_string()];
        if participants.is_empty() {
            ts = ["-".to_owned(), "-".to_owned()];
            mask.push('-');
        }
        eprintln!(
            "Y\t{key}\t{id}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{work_ns}\t{finished}\t{mask}",
            self.stage,
            self.units,
            ns(self.dispatch),
            ts[0],
            ts[1],
            ns(self.joined),
            us(self.before_us),
            us(self.after_us),
            participants.len(),
            u8::from(participants.contains(&self.caller))
        );
    }
}

impl Probe {
    pub(super) fn from_env(default: &NativeWorkStealingPool) -> Option<Self> {
        let detailed = env::var("QRISTAL_DISPATCH").as_deref() == Ok("1");
        let cap = env::var("QRISTAL_WORKERS").ok();
        let experiment = env::var("QRISTAL_TILES").ok();
        #[cfg(not(feature = "observation-study"))]
        assert!(
            experiment.is_none(),
            "QRISTAL_TILES requires observation-study"
        );
        #[cfg(feature = "observation-study")]
        let plan = experiment.as_deref().map(|mode| match mode {
            "both" => (true, true),
            "width" => (true, false),
            "gate" => (false, true),
            "neither" => (false, false),
            _ => panic!("QRISTAL_TILES expects both, width, gate or neither"),
        });
        if cap.is_none() && !detailed && experiment.is_none() {
            return None;
        }
        let n = cap.map_or(0, |v| v.parse::<usize>().expect("worker count"));
        let threads = match n {
            0 => default.threads,
            1..=32 => n,
            _ => panic!("worker count > 32"),
        };
        Some(Self {
            logical: default.threads,
            executor: NativeWorkStealingPool { threads },
            detailed,
            #[cfg(feature = "observation-study")]
            plan,
            epoch: Instant::now(),
            records: Mutex::default(),
        })
    }

    pub(super) fn start(&mut self, epoch: Instant) {
        self.epoch = epoch;
    }

    pub(super) fn emit(&self, key: &str) {
        let mut records = self.records.lock().unwrap();
        if self.detailed {
            #[cfg(feature = "observation-study")]
            let factors = self.plan.map_or_else(String::new, |(bound, gate)| {
                format!("\t{}\t{}", u8::from(bound), u8::from(gate))
            });
            #[cfg(not(feature = "observation-study"))]
            let factors = "";
            eprintln!("Z\t{key}\t{}{factors}", records.len());
        }
        for (i, row) in records.drain(..).enumerate() {
            eprintln!(
                "W\t{key}\t{i}\t{}\t{}\t{}\t{}",
                self.logical, row.width, row.n, row.us
            );
            #[cfg(feature = "observation-study")]
            if let (Some((cap, gate)), Some((wanted, cost, remaining))) = (self.plan, row.plan) {
                let time = remaining.map_or_else(|| "-".to_owned(), |v| v.to_string());
                eprintln!(
                    "L\t{key}\t{i}\t{}\t{}\t{}\t{wanted}\t{cost}\t{time}",
                    u8::from(cap),
                    u8::from(gate),
                    self.executor.threads
                );
            }
            if let Some(detail) = row.detail {
                detail.emit(key, i, self.epoch);
            }
        }
    }

    fn run<T: Sync, R: Send>(
        &self,
        request: Request<'_, '_>,
        items: &[T],
        f: impl Fn(usize, &T) -> R + Sync,
        finished: impl Fn(&R) -> bool + Sync,
    ) -> Vec<R> {
        let dispatch = Instant::now();
        let window = request.budget;
        let default = || match request.scoped {
            Some(plan) => plan.executor,
            None => window.map_or(self.executor, |b| self.executor.for_tiles(items.len(), b)),
        };
        #[cfg(not(feature = "observation-study"))]
        let exec = default();
        #[cfg(feature = "observation-study")]
        let (exec, plan) = match (self.plan, window) {
            (Some((cap, gate)), Some(b)) => {
                if let Some(p) = request.scoped {
                    (p.executor, Some((p.wanted, p.launch_us, p.remaining_us)))
                } else {
                    let (exec, wanted, cost, remaining) =
                        self.executor.study_tiles(items.len(), b, cap, gate);
                    (exec, Some((wanted, cost, remaining)))
                }
            }
            _ => (default(), None),
        };
        #[cfg(feature = "observation-study")]
        let launch = window.filter(|_| self.plan.is_none_or(|(_, gate)| gate));
        #[cfg(not(feature = "observation-study"))]
        let launch = window;
        let remaining = || window.map(BudgetTracker::remaining_us);
        let (rows, detail) = if self.detailed {
            let caller = thread::current().id();
            let tiles = (0..items.len())
                .map(|_| OnceLock::new())
                .collect::<Vec<_>>();
            let before_us = remaining();
            let rows = exec.map_in_window(items, launch, |i, v| {
                let thread = thread::current().id();
                let start = Instant::now();
                let r = f(i, v);
                let stop = Instant::now();
                assert!(tiles[i]
                    .set(Tile {
                        thread,
                        start,
                        stop,
                        finished: finished(&r)
                    })
                    .is_ok());
                r
            });
            let joined = Instant::now();
            (
                rows,
                Some(Detail {
                    stage: request.stage,
                    units: request.units,
                    caller,
                    dispatch,
                    joined,
                    before_us,
                    after_us: remaining(),
                    tiles,
                }),
            )
        } else {
            (exec.map_in_window(items, launch, f), None)
        };
        let us = dispatch.elapsed().as_micros();
        self.records.lock().unwrap().push(Row {
            n: items.len(),
            width: exec.threads.min(items.len()),
            us,
            detail,
            #[cfg(feature = "observation-study")]
            plan,
        });
        rows
    }
}

impl ParallelPool for Probe {
    fn map_scoped_tiles<
        T: Sync,
        R: Send,
        F: Fn(usize, &T, &BudgetTracker<'_>) -> Option<R> + Sync,
    >(
        &self,
        stage: &'static str,
        units: usize,
        items: &[T],
        budget: &BudgetTracker<'_>,
        f: F,
    ) -> Vec<Option<R>> {
        let default = || self.executor.scoped_tiles(items.len(), budget);
        #[cfg(not(feature = "observation-study"))]
        let plan = default();
        #[cfg(feature = "observation-study")]
        let plan = self.plan.map_or_else(default, |(bound, gate)| {
            self.executor
                .study_scoped_tiles(items.len(), budget, bound, gate)
        });
        let child = budget.reserving(plan.drain_us);
        self.run(
            Request {
                stage,
                units,
                budget: Some(&child),
                scoped: Some(plan),
            },
            items,
            |i, item| f(i, item, &child),
            Option::is_some,
        )
    }

    fn thread_count(&self) -> usize {
        self.logical
    }

    fn map_tiles<T: Sync, R: Send, F: Fn(usize, &T) -> Option<R> + Sync>(
        &self,
        stage: &'static str,
        units: usize,
        items: &[T],
        budget: &BudgetTracker<'_>,
        f: F,
    ) -> Vec<Option<R>> {
        self.run(
            Request {
                stage,
                units,
                budget: Some(budget),
                scoped: None,
            },
            items,
            f,
            Option::is_some,
        )
    }

    fn map_indexed<T: Sync, R: Send, F: Fn(usize, &T) -> R + Sync>(
        &self,
        items: &[T],
        f: F,
    ) -> Vec<R> {
        self.run(
            Request {
                stage: "map",
                units: items.len(),
                budget: None,
                scoped: None,
            },
            items,
            f,
            |_| true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_hal::{BudgetPolicy, FixedClock};

    #[test]
    fn telemetry_is_indexed_and_does_not_claim_skipped_tiles() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        for threads in [1, 8] {
            let probe = Probe {
                logical: 8,
                executor: NativeWorkStealingPool { threads },
                detailed: true,
                #[cfg(feature = "observation-study")]
                plan: Some((true, true)),
                epoch: Instant::now(),
                records: Mutex::default(),
            };
            let result = probe.map_tiles("tiles", 320, &[0; 10], &budget, |i, _| {
                (i % 2 == 0).then_some(i)
            });
            assert_eq!(probe.thread_count(), 8);
            let row = probe.records.lock().unwrap().pop().unwrap();
            assert_eq!(row.width, threads.min(4));
            let y = row.detail.unwrap();
            assert_eq!(y.before_us, y.after_us);
            for (i, entry) in y.tiles.iter().enumerate() {
                let tile = entry.get().unwrap();
                assert_eq!(result[i], (i % 2 == 0).then_some(i));
                assert_eq!(tile.finished, result[i].is_some());
                assert!(
                    y.dispatch <= tile.start && tile.start <= tile.stop && tile.stop <= y.joined
                );
                if threads == 1 {
                    assert_eq!(tile.thread, y.caller);
                }
            }
            let empty = probe.map_indexed::<(), (), _>(&[], |_, _| ());
            assert!(empty.is_empty());
            probe.emit("fixture");
        }
    }
}
