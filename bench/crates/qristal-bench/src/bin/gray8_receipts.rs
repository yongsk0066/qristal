//! Compare identical Gray8 and actual winning samples across native host,
//! Android command line, and AAR/JNI (RecoverySmoke.java). Tab-separated:
//! key, path, offset, width, height, expected hex ("-" for a scored negative, "?" for unscored
//! context), optional track, optional start-to-start interval in microseconds.
//! QRISTAL_WORKERS=N caps execution threads only. Keep the default
//! decomposition and reduction order, and report per-map costs on stderr.
//! QRISTAL_DISPATCH=1 adds Y rows for parallel dispatches and one-worker
//! tile paths, including actual participants and timestamps within the API.
//! This opt-in diagnostic perturbs runtime. W rows still report worker caps.
//! QRISTAL_PACE=1 restores the recorded cadence outside the timed decode.
//! QRISTAL_SAMPLES_DIR creates a new, private output directory. After timing,
//! export the winning centers and LLRs as little-endian f32 arrays named by
//! zero-based input row. The optional initial centers are in detector order.
//! These files contain recoverable QR data. Keep them out of version control.
//! Only target and negative rows enter accuracy or deadline denominators.
//! A missing/empty track runs cold. No reference reaches the reader.
//! With --features action-clock, QRISTAL_ACTIONS=measure writes C rows
//! on stderr. Pass their file as QRISTAL_ACTIONS to replay cold frames.
//! A tracked sequence must also reproduce T rows (key, track, predecessor).
//! The first incomplete tracked frame ends that run. Times in the script
//! are per-call offsets. Tracks do not model camera or scheduler latency.
//! In this mode engine_us is logical. Never pool such rows with wall runs.
#[cfg(feature = "action-clock")]
#[path = "gray8_receipts/action_clock.rs"]
mod action_clock;

use qristal_hal::{BudgetPolicy, ImageView, NativeWorkStealingPool, StdClock};
use qristal_trace::WinningTraceSink;
use qristal_vision::{DecodeConfig, LatticePolicy, VisionEngine};
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;
use std::{env, fs};

fn crc(a: &[f32]) -> u32 {
    let mut c = u32::MAX;
    for byte in a.iter().flat_map(|v| v.to_le_bytes()) {
        c ^= u32::from(byte);
        for _ in 0..8 {
            c = (c >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(c & 1));
        }
    }
    !c
}

#[path = "gray8_receipts/workers.rs"]
mod workers;

fn main() {
    let args: Vec<_> = env::args().collect();
    assert!(
        args.len() == 4,
        "gray8_receipts manifest.tsv deadline_ms ANALYTIC|LEARNED|ADAPTIVE"
    );
    let policy = match args[3].as_str() {
        "ANALYTIC" => LatticePolicy::Analytic,
        #[cfg(feature = "learned-lattice")]
        "LEARNED" => LatticePolicy::Learned,
        #[cfg(feature = "learned-lattice")]
        "ADAPTIVE" => LatticePolicy::Adaptive,
        _ => panic!("unsupported policy for this build"),
    };
    let budget = args[2].parse::<u64>().unwrap();
    let text = fs::read_to_string(&args[1]).unwrap();
    let detailed = env::var_os("QRISTAL_DECISIONS").is_some();
    let samples = env::var_os("QRISTAL_SAMPLES_DIR").map(std::path::PathBuf::from);
    if let Some(dir) = &samples {
        fs::create_dir(dir).expect("QRISTAL_SAMPLES_DIR must be a new directory");
    }
    let mut last = "";
    let mut engine = None;
    let pool = NativeWorkStealingPool::default();
    let mut workers = workers::Probe::from_env(&pool);
    #[cfg(feature = "action-clock")]
    let script = action_clock::Script::load();
    let mut previous = "";
    let clock = StdClock::new();
    println!("key\thit\twrong\tchannel\telapsed_us\tqr\tllr_crc\tcenter_crc\tengine_us\tstatus\tintervals\tdecisions\tseeds\trings\tcorners\trevised\tsurface\ttemporal\tjoins\tpopulation\tpace_delta_us");
    let paced = env::var("QRISTAL_PACE").as_deref() == Ok("1");
    let mut due = None;
    assert!(text
        .lines()
        .any(|x| x.split('\t').nth(5).is_some_and(|v| v != "?")));
    for (index, row) in text.lines().enumerate() {
        let fields: Vec<_> = row.split('\t').collect();
        assert!((6..=8).contains(&fields.len()));
        let offset = fields[2].parse().unwrap();
        let w = fields[3].parse::<usize>().unwrap();
        let h = fields[4].parse::<usize>().unwrap();
        let mut input = fs::File::open(fields[1]).unwrap();
        input.seek(SeekFrom::Start(offset)).unwrap();
        let mut gray = vec![0; w.checked_mul(h).unwrap()];
        input.read_exact(&mut gray).unwrap();
        let frame = ImageView::gray8(&gray, w, h).unwrap();
        let track = fields.get(6).copied().unwrap_or("");
        if track.is_empty() || last != track {
            engine = Some(VisionEngine::with_lattice_policy(policy));
        }
        if track.is_empty() || last != track {
            previous = "";
        }
        last = track;
        let cfg = DecodeConfig {
            max_symbols: 1,
            allow_landmark_fast_path: true,
            budget: BudgetPolicy::from_deadline_ms(budget, 1),
        };
        let mut sink = WinningTraceSink::default();
        sink.0.include_admissions = detailed;
        let mut skew = 0;
        if paced {
            let dt = fields[7].parse::<u64>().unwrap();
            assert!(dt <= 2_000_000 && (due.is_some() || dt == 0));
            let t = due.unwrap_or_else(Instant::now) + std::time::Duration::from_micros(dt);
            if let Some(delay) = t.checked_duration_since(Instant::now()) {
                std::thread::sleep(delay);
            }
            due = Some(t);
            skew = Instant::now().saturating_duration_since(t).as_micros();
        }
        #[cfg(feature = "action-clock")]
        let clock = script.start(fields[0], clock, track, previous);
        #[cfg(feature = "action-clock")]
        clock.begin();
        let start = Instant::now();
        if let Some(w) = &mut workers {
            w.start(start);
        }
        let result = if let Some(ref w) = workers {
            engine
                .as_mut()
                .unwrap()
                .decode_with_pool_trace_and_abort(frame, &cfg, &clock, w, &mut sink, None)
        } else {
            engine
                .as_mut()
                .unwrap()
                .decode_with_pool_trace_and_abort(frame, &cfg, &clock, &pool, &mut sink, None)
        };
        let elapsed = start.elapsed().as_nanos().div_ceil(1000);
        #[cfg(feature = "action-clock")]
        clock.emit();
        if let Some(ref w) = workers {
            w.emit(fields[0]);
        }
        let target = fields[5];
        let population = match target {
            "?" => {
                assert!(!track.is_empty());
                "context"
            }
            "-" => "negative",
            _ => "target",
        };
        let expected = (population == "target").then(|| {
            assert_eq!(target.len() % 2, 0);
            (0..target.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&target[i..i + 2], 16).unwrap())
                .collect::<Vec<_>>()
        });
        let bad = result
            .symbols
            .iter()
            .filter(|s| {
                population != "context"
                    && expected.as_deref() != Some(s.payload.raw_bytes.as_slice())
            })
            .count();
        let s = sink.0;
        let m = s.manifold.as_ref();
        if let (Some(dir), Some(mesh)) = (&samples, m) {
            let export = |label: &str, v: &[f32]| {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                fs::write(dir.join(format!("{index:06}.{label}")), bytes).unwrap();
            };
            if !mesh.module_centers.is_empty() {
                export("centers", &mesh.module_centers);
            }
            export("llr", &s.soft_llr);
            if let Some(fit) = &mesh.edge_fit {
                export("initial", &fit.initial_centers);
                export("initial-llr", &fit.initial_llr);
                eprintln!(
                    "E\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    fields[0],
                    fit.channel,
                    fit.support,
                    fit.edges,
                    fit.steps,
                    fit.before,
                    fit.after,
                    u8::from(mesh.transposed)
                );
            }
        }
        if detailed {
            // Engine lifetime is independent of the action-clock feature.
            eprintln!("N\t{}\t{track}\t{previous}", fields[0]);
            // Per-call extent, including empty calls. A clipped route must not
            // count as evidence that two scheduling prefixes were identical.
            eprintln!(
                "X\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                fields[0],
                s.admissions.len(),
                s.intervals.len(),
                s.decisions.len(),
                s.handoffs.len(),
                s.omitted_admissions,
                s.omitted_intervals,
                s.omitted_decisions,
                s.omitted_handoffs
            );
            for a in &s.admissions {
                eprintln!(
                    "A\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    fields[0],
                    a.seq,
                    a.work,
                    a.channel,
                    a.reason,
                    a.start_us,
                    a.gate_us,
                    a.remaining_us,
                    a.frame_remaining_us,
                    a.evaluations,
                    a.eval_limit,
                    a.trials,
                    a.spent_q48
                );
            }
            if s.omitted_admissions > 0 {
                eprintln!("O\t{}\t{}", fields[0], s.omitted_admissions);
            }
            for (i, h) in s.intervals.iter().enumerate() {
                eprintln!(
                    "I\t{}\t{i}\t{}\t{}\t{}\t{}",
                    fields[0], h.work, h.channel, h.start_us, h.duration_us
                );
            }
            for (i, d) in s.decisions.iter().enumerate() {
                eprintln!("D\t{}\t{i}\t{}\t{}\t{}\t{}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    fields[0], d.phase,d.view,d.requested,d.conditioned,d.selected,d.status,
                    d.start_us,d.remaining_us,d.prepare_us,d.sites_us,d.graph_us,d.solve_us,d.read_us,d.verify_us,d.elapsed_us,
                    d.graph_size,d.edges,d.disagreements,d.components,d.attempted,d.reads,d.deep,d.aliases,d.support.unwrap_or(-1.0),
                    d.origin_gap.unwrap_or(-1.0),d.no_hit_reads,d.registration_us,d.peer);
                if let Some(r) = &d.route {
                    eprintln!(
                        "R\t{}\t{i}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        fields[0],
                        r.offer,
                        r.scale_eighths,
                        r.projection,
                        r.transfer,
                        r.continuation,
                        r.refit,
                        r.reserve_us,
                        r.handoff_remaining_us,
                        r.handoff_evaluations,
                        r.handoff_trials,
                        r.handoff_spent_q48,
                        r.restored_steps,
                        r.computed_steps,
                        r.suspended_pass,
                        r.suspended_step
                    );
                }
                if let Some(s) = &d.step {
                    eprintln!("J\t{}\t{i}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        fields[0],s.frame,s.seq,s.root_frame,s.root_seq,s.graph,s.predecessor,
                        s.scale_eighths,s.waiting,s.source,s.admission_us,s.admission_evals,s.limit_us,
                        s.evaluations[0],s.evaluations[1],s.trials[0],s.trials[1],s.spent_q48[0],s.spent_q48[1]);
                }
                if let Some(p) = &d.projection {
                    eprintln!("P\t{}\t{i}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        fields[0],p.stage,p.outcome,p.reason,u8::from(p.interior),p.reused,p.fitted,
                        p.reserve_us,p.start_us,p.limit_us,p.elapsed_us,p.spill_us,p.shortlist,p.selected,p.tried,
                        p.evaluations[0],p.evaluations[1],p.trials[0],p.trials[1],p.spent_q48[0],p.spent_q48[1]);
                }
            }
            for (i, x) in s.handoffs.iter().enumerate() {
                eprintln!(
                    "H\t{}\t{i}\t{}\t{}\t{}\t{}\t{}\t{}",
                    fields[0], x.start_us, x.duration_us, x.before, x.identity, x.after, x.result
                );
            }
        }
        let a = m.and_then(|v| v.addresses.as_ref());
        previous = fields[0];
        println!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{population}\t{skew}",
            fields[0], result.symbols.len(),bad,result.symbols.first().map_or("",|v|v.channel),elapsed,s.qr_size,crc(&s.soft_llr),
            m.map_or(0,|v|crc(&v.module_centers)),result.timings.total_us,result.status,
            s.intervals.len(),s.decisions.len(),m.map_or(0,|v|v.pose_finders.len()),m.map_or(0,|v|v.rings.len()),
            a.map_or(0,|v|v.corners.len()),usize::from(a.is_some_and(|v|v.revision.is_some())),
            usize::from(m.and_then(|v|v.chart.as_ref()?.surface.as_ref()).is_some()),usize::from(m.is_some_and(|v|v.temporal.is_some())),
            s.decisions.iter().filter(|r|r.join.is_some()).count());
    }
}
