//! Driver for a private, disposable instrumentation build. The harness
//! holds the engine clock until the first lattice callback. Times in
//! the callback are from Instant and are never passed to recognition.
use qristal_hal::{BudgetPolicy, ImageView, MonotonicClock, NativeWorkStealingPool};
use qristal_trace::WinningTraceSink;
use qristal_vision::{DecodeConfig, LatticePolicy, VisionEngine, SAMPLED};
use std::{
    env, fs,
    sync::atomic::{AtomicBool, Ordering::Relaxed},
};

struct Clock;
impl MonotonicClock for Clock {
    fn now_us(&self) -> u64 {
        if SAMPLED.load(Relaxed) {
            1_000_000_000
        } else {
            0
        }
    }
}

fn main() {
    let base = env::args_os()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap()
        .join("fixtures");
    let cfg = DecodeConfig {
        max_symbols: 1,
        allow_landmark_fast_path: true,
        budget: BudgetPolicy::from_deadline_ms(42, 1),
    };
    for line in fs::read_to_string(base.join("scenes.tsv")).unwrap().lines() {
        let key = line.split('\t').next().unwrap();
        assert!(key.starts_with("ablation-") && !key.contains('/'));
        let file = fs::read(base.join(format!("{key}.pgm"))).unwrap();
        let mut parts = file.splitn(4, |x| *x == b'\n');
        assert_eq!(parts.next().unwrap(), b"P5");
        let wh = std::str::from_utf8(parts.next().unwrap())
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(parts.next().unwrap(), b"255");
        let data = parts.next().unwrap();
        assert_eq!(data.len(), wh[0] * wh[1]);
        let view = ImageView::gray8(data, wh[0], wh[1]).unwrap();
        eprintln!("CASE {key} 0 42");
        SAMPLED.store(false, Relaxed);
        let mut engine = VisionEngine::with_lattice_policy(LatticePolicy::Adaptive);
        let mut sink = WinningTraceSink::default();
        let _ = engine.decode_with_pool_trace_and_abort(
            view,
            &cfg,
            &Clock,
            &NativeWorkStealingPool::default(),
            &mut sink,
            Some(&AtomicBool::new(false)),
        );
    }
}
