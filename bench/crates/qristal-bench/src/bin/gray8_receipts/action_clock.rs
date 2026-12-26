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
    transitions: bool,
    by_key: Option<BTreeMap<String, Costs>>,
    // The empty predecessor denotes a fresh engine for this track.
    linked: BTreeMap<String, (String, String)>,
}

impl Script {
    pub fn load() -> Self {
        match std::env::var("QRISTAL_ACTIONS") {
            Ok(v) if v == "measure" || v == "measure-transitions" => Self {
                enabled: true,
                transitions: v == "measure-transitions",
                ..Self::default()
            },
            Ok(file) => Self::from_table(&std::fs::read_to_string(file).expect("action costs")),
            Err(_) => Self::default(),
        }
    }

    fn from_table(text: &str) -> Self {
        let mut linked = BTreeMap::new();
        for line in text.lines().filter(|l| l.starts_with("T\t")) {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!(fields.len(), 4);
            assert!(!fields[2].is_empty(), "tracked script without a track");
            let old = linked.insert(fields[1].into(), (fields[2].into(), fields[3].into()));
            assert!(old.is_none(), "duplicate tracked frame");
        }
        let mut table = BTreeMap::new();
        let mut transitions = None;
        for line in text.lines().filter(|l| l.starts_with("C\t")) {
            let c: Vec<_> = line.split('\t').collect();
            assert_eq!(c.len(), 6);
            assert!(matches!(c[5], "measured" | "scripted"), "incomplete script");
            let mut parts = c[2].split('|');
            let action = parts.next().unwrap();
            let paired = parts.next().is_some();
            assert!(
                !action.is_empty() && parts.next().is_none(),
                "invalid action key"
            );
            assert_eq!(
                *transitions.get_or_insert(paired),
                paired,
                "mixed action key formats"
            );
            let row = table.entry(c[1].to_owned()).or_insert_with(Costs::new);
            let previous = row.insert(c[2].to_owned(), c[3].parse().expect("microseconds"));
            assert!(previous.is_none(), "non-unique action ID");
        }
        Self {
            enabled: true,
            transitions: transitions.expect("empty action script"),
            by_key: Some(table),
            linked,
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
            transitions: self.transitions,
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
    transitions: bool,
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
        // The optical checkpoints split existing intervals. An endpoint
        // table only knows the price of the entire outer interval.
        if !self.enabled || (stage == "optics" && !self.transitions) {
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
        let mut id = format!("{base}/{}", *ordinal);
        *ordinal += 1;
        // A nested action can change the start of a previously timed
        // interval. Charge its suffix only from the actual predecessor.
        // Keep the previous *endpoint*, never its incoming path.
        if self.transitions {
            id.push('|');
            if let Some((last, ..)) = s.events.last() {
                id.push_str(last.split_once('|').unwrap().0);
            }
        }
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
    pub fn emit(&self) -> Result<(), &'static str> {
        if !self.enabled {
            return Ok(());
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
        if !self.track.is_empty() && s.incomplete {
            return Err("missing action in tracked run, discarding later rows");
        }
        Ok(())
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
        // An independent row can still supply the next gap for calibration.
        assert_eq!(clock.emit(), Ok(()));
    }

    #[test]
    fn optical_checkpoints_only_split_transition_prices() {
        let legacy = Script::from_table("C\ta\t0/-/0/finish/frame/0/0\t9\t9\tmeasured\n");
        let split = Script::from_table(
            "C\ta\t0/-/0/optics/ring-candidates/1/0|\t4\t4\tmeasured\n\
             C\ta\t0/-/0/optics/projection/21/0|0/-/0/optics/ring-candidates/1/0\t3\t7\tmeasured\n\
             C\ta\t0/-/0/finish/frame/0/0|0/-/0/optics/projection/21/0\t2\t9\tmeasured\n",
        );
        for (script, t, expected) in [(&legacy, 0, 1), (&split, 7, 3)] {
            let clock = script.start("a", StdClock::new(), "", "");
            clock.completed("optics", "ring-candidates", 1);
            clock.resources([4; 5]);
            clock.completed("optics", "projection", 21);
            clock.resources([7; 5]);
            assert_eq!(clock.now_us(), t);
            clock.completed("finish", "frame", 0);
            clock.resources([9; 5]);
            assert_eq!(clock.now_us(), 9);
            let state = clock.state.lock().unwrap();
            assert_eq!(state.events.len(), expected);
            assert_eq!(state.budgets.len(), expected);
            assert_eq!(state.budgets.last(), Some(&[9; 5]));
            assert!(!state.incomplete);
        }
    }

    #[test]
    fn nested_work_does_not_pay_the_original_interval_twice() {
        let root = "7/-/0/dispatch/queue/7/0";
        let inner = "7/-/0/fit/inner/0/0";
        let end = "7/-/0/fit/done/0/0";
        let tail = "0/-/0/finish/frame/0/0";
        let seed = format!(
            "C\ta\t{root}|\t3\t3\tmeasured\nC\ta\t{end}|{root}\t10\t13\tmeasured\n\
             C\ta\t{tail}|{end}\t2\t15\tmeasured\nC\ta\t{inner}|{root}\t9\t0\tmeasured\n"
        );
        let script = Script::from_table(&seed);
        let direct = script.start("a", StdClock::new(), "", "");
        direct.completed("dispatch", "queue", 7);
        direct.completed("fit", "done", 0);
        direct.completed("finish", "frame", 0);
        assert_eq!(direct.now_us(), 15);

        let nested = |clock: &Clock<'_>| {
            clock.completed("dispatch", "queue", 7);
            clock.completed("fit", "inner", 0);
            clock.completed("fit", "done", 0);
        };
        let gap = script.start("a", StdClock::new(), "", "");
        nested(&gap);
        let state = gap.state.lock().unwrap();
        assert_eq!(state.missing.as_ref().unwrap().0, format!("{end}|{inner}"));
        drop(state);

        let extended = Script::from_table(&format!("{seed}C\ta\t{end}|{inner}\t1\t0\tmeasured\n"));
        let covered = extended.start("a", StdClock::new(), "", "");
        nested(&covered);
        covered.completed("finish", "frame", 0);
        assert_eq!(covered.now_us(), 15);
    }

    #[test]
    #[should_panic(expected = "mixed action key formats")]
    fn mixed_endpoint_and_transition_tables_are_ambiguous() {
        Script::from_table("C\ta\tx|\t3\t3\tmeasured\nC\tb\ty\t1\t1\tmeasured");
    }

    #[test]
    #[should_panic(expected = "invalid action key")]
    fn a_transition_start_is_not_another_transition() {
        Script::from_table("C\ta\tx|prev|prior\t3\t3\tmeasured");
    }

    fn sequence() -> Script {
        Script {
            enabled: true,
            by_key: Some(BTreeMap::from([("b".into(), Costs::new())])),
            linked: BTreeMap::from([("b".into(), ("track".into(), "a".into()))]),
            ..Script::default()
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
    fn missing_action_cannot_create_a_valid_followup() {
        let s = sequence();
        let t = s.start("b", StdClock::new(), "track", "a");
        t.completed("graph", "medium", 0);
        assert_eq!(
            t.emit(),
            Err("missing action in tracked run, discarding later rows")
        );
    }
}
