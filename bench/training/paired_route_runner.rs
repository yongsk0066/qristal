//! Training-only intervention on the FIRST completed failed phase probe.
//! Input is a list of PGM paths without labels. Truth is checked in Python.
use qristal_hal::{BudgetPolicy, ImageView, MonotonicClock, NativeWorkStealingPool};
use qristal_trace::WinningTraceSink;
use qristal_vision::{
    paired_route_clock::{Prefix, CLOCK, RECOMMENDATION},
    DecodeConfig, LatticePolicy, VisionEngine,
};
use std::{
    env, fs,
    io::{self, BufRead},
    sync::atomic::Ordering::SeqCst,
};

fn run(
    view: ImageView<'_>,
    ms: u64,
    request: Option<(u64, u8)>,
    row: usize,
    pool: &NativeWorkStealingPool,
) -> Option<Prefix> {
    let cfg = DecodeConfig {
        max_symbols: 1,
        allow_landmark_fast_path: true,
        budget: BudgetPolicy::from_deadline_ms(ms, 1),
    };
    let mut engine = VisionEngine::with_lattice_policy(LatticePolicy::Adaptive);
    let mut sink = WinningTraceSink::default();
    CLOCK.reset(request);
    let out = engine.decode_with_pool_trace_and_abort(view, &cfg, &CLOCK, pool, &mut sink, None);
    let elapsed = CLOCK.now_us();
    let prefix = CLOCK.prefix();
    let path = &sink.0;
    assert_eq!(path.omitted_decisions, 0);
    assert!(out.symbols.len() <= 1);
    let code = out.symbols.first().map_or("-".to_string(), |s| {
        let mut hex = String::from("x");
        for byte in &s.payload.raw_bytes {
            use std::fmt::Write;
            write!(hex, "{byte:02x}").unwrap();
        }
        hex
    });
    let decisions = path
        .decisions
        .iter()
        .map(|r| {
            format!(
                "{}:{}:{}:{:?}:{}:{}",
                r.phase, r.view, r.selected, r.status, r.elapsed_us, r.reads
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    let (time, arm) = request.unwrap_or_default();
    let chosen = RECOMMENDATION.load(SeqCst);
    let kind = if request.is_none() {
        "control"
    } else {
        ["angular", "reciprocal", "next"][arm as usize]
    };
    let status = out.status;
    let (start, x, obs, resources) = if let Some(p) = &prefix {
        let held = if request.is_none() {
            0
        } else {
            p.resources[1] - time
        };
        (
            p.resources[0] + held,
            format!("{:?}", p.features),
            format!("{:?}", p.observations),
            format!("{:?}", p.resources),
        )
    } else {
        assert!(request.is_none());
        (
            0,
            String::from("[]"),
            String::from("[]"),
            String::from("[]"),
        )
    };
    let suffix = elapsed.checked_sub(start).unwrap();
    println!("{row}\t{ms}\t{time}\t{kind}\t{chosen}\t{start}\t{suffix}\t{status:?}\t{code}\t{decisions}\t{x}\t{obs}\t{resources}");
    prefix
}

fn main() {
    let ms = env::args().nth(1).unwrap().parse::<u64>().unwrap();
    assert!(matches!(ms, 16 | 42 | 60));
    let pool = NativeWorkStealingPool::default();
    println!("row\tdeadline_ms\tremaining_us\tarm\tpolicy\tstart_us\tsuffix_us\tstatus\tbytes\tdecisions\tx\tobservation\tresources");
    let mut pairs = 0;
    for (row, line) in io::stdin().lock().lines().enumerate() {
        let input = fs::read(line.unwrap()).unwrap();
        let mut chunks = input.splitn(4, |b| *b == b'\n');
        assert_eq!(chunks.next().unwrap(), b"P5");
        let dims = std::str::from_utf8(chunks.next().unwrap())
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect::<Vec<usize>>();
        assert_eq!(chunks.next().unwrap(), b"255");
        let image = chunks.next().unwrap();
        assert_eq!(image.len(), dims[0] * dims[1]);
        let view = ImageView::gray8(image, dims[0], dims[1]).unwrap();
        let Some(prefix) = run(view, ms, None, row, &pool) else {
            continue;
        };
        // All three arms are feasible by the same admission test.
        // The natural remaining time is included exactly once.
        let available = prefix.resources[1];
        let floor = prefix.observations[0];
        let mut times = vec![available];
        times.extend(
            [4_500, 6_000, 8_000, 12_000, 18_000, 27_000]
                .into_iter()
                .filter(|&t| t >= floor && t + 1_000 < available),
        );
        if row % 2 == 1 {
            times.reverse();
        }
        for time in times {
            // All six permutations. No fixed privileged run position.
            let order = [
                [0, 1, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
                [1, 0, 2],
                [0, 2, 1],
            ][pairs % 6];
            for arm in order {
                run(view, ms, Some((time, arm)), row, &pool).unwrap();
            }
            pairs += 1;
        }
    }
}
