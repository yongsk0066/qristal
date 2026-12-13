//! Diagnostic cold and ordered-track replay. In a scripted run every completed action
//! consumes its recorded delta, independent of timer reads. No continuous
//! wall-time guarantee follows from this discrete cost curve. A missing
//! action terminates the modeled interval and invalidates comparison.
use qristal_hal::{MonotonicClock, StdClock};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

type Costs = BTreeMap<String, u64>;

#[derive(Default)]
pub struct Script {
    enabled: bool,
    by_key: Option<BTreeMap<String, Costs>>,
    // The empty predecessor denotes a fresh engine for this track.
    linked: BTreeMap<String, (String, String)>,
}

impl Script {
    pub fn load() -> Self {
        match std::env::var("QRISTAL_ACTIONS") {
            Ok(v) if v == "measure" => Self {
                enabled: true,
                ..Self::default()
            },
            Ok(file) => {
                let mut table = BTreeMap::new();
                let text = std::fs::read_to_string(file).expect("action costs");
                let mut linked = BTreeMap::new();
                for line in text.lines().filter(|l| l.starts_with("T\t")) {
                    let fields: Vec<_> = line.split('\t').collect();
                    assert_eq!(fields.len(), 4);
                    assert!(!fields[2].is_empty(), "tracked script without a track");
                    let old = linked.insert(fields[1].into(), (fields[2].into(), fields[3].into()));
                    assert!(old.is_none(), "duplicate tracked frame");
                }
                for line in text.lines().filter(|l| l.starts_with("C\t")) {
                    let c: Vec<_> = line.split('\t').collect();
                    assert_eq!(c.len(), 6);
                    assert!(matches!(c[5], "measured" | "scripted"), "incomplete script");
                    let row = table.entry(c[1].to_owned()).or_insert_with(Costs::new);
                    let previous = row.insert(c[2].to_owned(), c[3].parse().expect("microseconds"));
                    assert!(previous.is_none(), "non-unique action ID");
                }
                assert!(!table.is_empty(), "empty action script");
                Self {
                    enabled: true,
                    by_key: Some(table),
                    linked,
                }
            }
            Err(_) => Self::default(),
        }
    }
    pub fn start<'a>(
        &'a self,
        key: &'a str,
        wall: StdClock,
        track: &'a str,
        previous: &'a str,
    ) -> Clock<'a> {
        if self.by_key.is_some() {
            assert_eq!(
                self.linked.get(key).map(|(t, p)| (t.as_str(), p.as_str())),
                (!track.is_empty()).then_some((track, previous)),
                "wrong track or predecessor"
            );
        }
        Clock {
            key,
            enabled: self.enabled,
            track,
            previous,
            wall,
            costs: self
                .by_key
                .as_ref()
                .map(|data| data.get(key).expect("missing frame")),
            state: Mutex::new(State::default()),
            elapsed: AtomicU64::new(0),
        }
    }
}

#[derive(Default)]
struct State {
    previous: u64,
    queue: Option<u64>,
    observation: Option<(&'static str, u64)>,
    counts: BTreeMap<String, usize>,
    events: Vec<(String, u64, u64, &'static str)>,
    incomplete: bool,
    missing: Option<(String, u64)>,
    budgets: Vec<[u64; 5]>,
}

pub struct Clock<'a> {
    key: &'a str,
    track: &'a str,
    previous: &'a str,
    enabled: bool,
    costs: Option<&'a Costs>,
    wall: StdClock,
    state: Mutex<State>,
    elapsed: AtomicU64,
}

impl MonotonicClock for Clock<'_> {
    fn now_us(&self) -> u64 {
        if self.costs.is_some() {
            self.elapsed.load(Ordering::Relaxed)
        } else {
            self.wall.now_us()
        }
    }
    fn completed(&self, stage: &'static str, branch: &'static str, key: u64) {
        if !self.enabled {
            return;
        }
        let mut s = self.state.lock().unwrap();
        if s.incomplete {
            return;
        }
        if stage == "dispatch" {
            s.queue = Some(key);
            s.observation = None;
        }
        if matches!(stage, "prepare" | "metric") {
            s.observation = Some((branch, if stage == "metric" { key + 1 } else { 0 }));
        }
        if stage == "finish" {
            s.queue = None;
            s.observation = None;
        }
        let (view, metric) = s.observation.unwrap_or(("-", 0));
        let seq = s.queue.unwrap_or(0);
        let base = format!("{seq}/{view}/{metric}/{stage}/{branch}/{key}");
        let ordinal = s.counts.entry(base.clone()).or_default();
        let id = format!("{base}/{}", *ordinal);
        *ordinal += 1;
        // The wall delta is never a substitute for a missing scripted
        // charge. Emit it separately for a new, frozen calibration pass.
        let t = self.wall.now_us();
        let wall = t.saturating_sub(s.previous);
        s.previous = t;
        let (delta, source) = if let Some(costs) = self.costs {
            match costs.get(&id) {
                Some(&cost) => (cost, "scripted"),
                None => {
                    // Fail closed. This synthetic timestamp cannot count
                    // as a measurement or establish any deadline result.
                    s.incomplete = true;
                    s.missing = Some((id.clone(), wall));
                    (1_000_000_000, "missing")
                }
            }
        } else {
            (wall, "measured")
        };
        let total = self.elapsed.load(Ordering::Relaxed).saturating_add(delta);
        self.elapsed.store(total, Ordering::Relaxed);
        s.events.push((id, delta, total, source));
    }

    fn resources(&self, snapshot: [u64; 5]) {
        if self.enabled {
            let mut s = self.state.lock().unwrap();
            if s.budgets.len() < s.events.len() {
                s.budgets.push(snapshot);
            }
        }
    }
}

impl Clock<'_> {
    pub fn begin(&self) {
        if self.enabled {
            self.state.lock().unwrap().previous = self.wall.now_us();
        }
    }
    pub fn emit(&self) {
        if !self.enabled {
            return;
        }
        let s = self.state.lock().unwrap();
        if !self.track.is_empty() {
            eprintln!("T\t{}\t{}\t{}", self.key, self.track, self.previous);
        }
        for (id, delta, total, source) in &s.events {
            eprintln!("C\t{}\t{id}\t{delta}\t{total}\t{source}", self.key);
        }
        if let Some((missing, wall)) = &s.missing {
            eprintln!("G\t{}\t{missing}\t{wall}", self.key);
        }
        let mut previous = [0_u64; 5];
        for ((id, _, _, _), v) in s.events.iter().zip(&s.budgets) {
            let [end, used, cap, trials, spent] = *v;
            eprintln!(
                "B\t{}\t{id}\t{end}\t{used}\t{cap}\t{trials}\t{spent}\t{}\t{}\t{}",
                self.key,
                used.saturating_sub(previous[1]),
                trials.saturating_sub(previous[3]),
                spent.saturating_sub(previous[4])
            );
            previous = *v;
        }
        let mode = if self.costs.is_none() {
            "measure"
        } else if s.incomplete {
            "incomplete"
        } else {
            "scripted"
        };
        eprintln!(
            "K\t{}\t{mode}\t{}\t{}",
            self.key,
            s.events.len(),
            self.elapsed.load(Ordering::Relaxed)
        );
        // An incomplete predecessor could otherwise pass its altered
        // continuation to a subsequent row labeled "scripted".
        assert!(
            self.track.is_empty() || !s.incomplete,
            "missing action in tracked run, discarding later rows"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn extra_timer_reads_do_not_charge_and_missing_work_is_not_free() {
        let input = Script {
            enabled: true,
            by_key: Some(BTreeMap::from([(
                "a".into(),
                Costs::from([("7/-/0/dispatch/queue/7/0".into(), 213)]),
            )])),
            ..Script::default()
        };
        let clock = input.start("a", StdClock::new(), "", "");
        clock.completed("dispatch", "queue", 7);
        for _ in 0..1000 {
            assert_eq!(clock.now_us(), 213);
        }
        clock.completed("prepare", "medium", 0);
        assert!(clock.state.lock().unwrap().incomplete);
        let state = clock.state.lock().unwrap();
        assert_eq!(
            state.missing.as_ref().unwrap().0,
            "7/medium/0/prepare/medium/0/0"
        );
        drop(state);
        assert!(clock.now_us() > 1_000_000);
    }

    fn sequence() -> Script {
        Script {
            enabled: true,
            by_key: Some(BTreeMap::from([("b".into(), Costs::new())])),
            linked: BTreeMap::from([("b".into(), ("track".into(), "a".into()))]),
        }
    }

    #[test]
    #[should_panic(expected = "wrong track or predecessor")]
    fn tracked_costs_cannot_be_replayed_as_cold() {
        sequence().start("b", StdClock::new(), "", "");
    }

    #[test]
    #[should_panic(expected = "wrong track or predecessor")]
    fn skipping_the_track_prefix_is_invalid() {
        sequence().start("b", StdClock::new(), "track", "");
    }

    #[test]
    #[should_panic(expected = "missing action in tracked run")]
    fn missing_action_cannot_create_a_valid_followup() {
        let s = sequence();
        let t = s.start("b", StdClock::new(), "track", "a");
        t.completed("graph", "medium", 0);
        t.emit();
    }
}
