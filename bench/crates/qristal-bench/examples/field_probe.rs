//! Reproduce field captures through the SDK sampler and single-symbol scheduler on host or Android.
//! Input is packed P5 without PGM comments. Oracle labels are compared after computing the LLRs.
use qristal_vision::chart_atlas::sample_adaptive_soft_grid;
use qristal_vision::{
    BudgetPolicy, DecodeConfig, FinderPatternTrace, ImageView, SequentialPool, StdClock, TraceSink,
    VisionEngine,
};
use std::{env, fs};

#[derive(Default)]
struct Profile {
    finders: bool,
    steps: Vec<(&'static str, &'static str, u64, u64)>,
    points: Vec<(&'static str, Vec<FinderPatternTrace>)>,
}
impl TraceSink for Profile {
    fn wants_finders(&self) -> bool {
        self.finders
    }
    fn on_finders(&mut self, channel: &'static str, f: &[FinderPatternTrace]) {
        self.points.push((channel, f.to_vec()));
    }
    fn on_scheduler_step(&mut self, work: &'static str, ch: &'static str, start: u64, us: u64) {
        self.steps.push((work, ch, start, us));
    }
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let raw = fs::read(&args[2]).unwrap();
    let mut lines = raw.splitn(4, |&c| c == b'\n');
    assert_eq!(lines.next(), Some(&b"P5"[..]));
    let mut wh = std::str::from_utf8(lines.next().unwrap())
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse::<usize>().unwrap());
    let (w, h) = (wh.next().unwrap(), wh.next().unwrap());
    assert_eq!(lines.next(), Some(&b"255"[..]));
    let gray = lines.next().unwrap();
    assert_eq!(gray.len(), w * h);
    let view = ImageView::gray8(gray, w, h).unwrap();
    match args[1].as_str() {
        // The two exported arrays must belong to the same direct ADAPTIVE
        // run on this Gray8 crop. Re-read the intensity at each f32 center.
        "check-adaptive" => {
            let floats = |path: &str| {
                let bytes = fs::read(path).unwrap();
                assert_eq!(bytes.len() % 4, 0);
                bytes
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect::<Vec<_>>()
            };
            let centers = floats(&args[3]);
            let stored = floats(&args[4]);
            let n = (stored.len() as f64).sqrt() as usize;
            assert!((21..=177).contains(&n) && n * n == stored.len());
            assert_eq!(centers.len(), 2 * stored.len());
            assert!(centers.iter().chain(&stored).all(|x| x.is_finite()));
            let xy = centers
                .chunks_exact(2)
                .map(|p| [f64::from(p[0]), f64::from(p[1])])
                .collect::<Vec<_>>();
            let observed = sample_adaptive_soft_grid(gray, w, h, &xy, n, None);
            let mut err = observed
                .llr
                .iter()
                .zip(&stored)
                .map(|(x, y)| (x - y).abs())
                .collect::<Vec<_>>();
            err.sort_by(f32::total_cmp);
            let flips = observed
                .llr
                .iter()
                .zip(&stored)
                .filter(|(x, y)| x.total_cmp(&0.0) != y.total_cmp(&0.0))
                .count();
            let decoded = qristal_codec::decode_soft_grid(&observed, true);
            println!(
                "n={n} cells={} sign_changes={flips} abs_llr_p95={} max={} decoded={} rs={:?}",
                err.len(),
                err[err.len() * 95 / 100],
                err[err.len() - 1],
                decoded.is_some(),
                decoded.as_ref().map(|d| d.total_rs_errors_corrected)
            );
        }
        "grid" => {
            let txt = fs::read_to_string(&args[3]).unwrap();
            let mut xy = Vec::new();
            let mut bits = Vec::new();
            for row in txt.lines() {
                let mut v = row.split(',');
                xy.push([
                    v.next().unwrap().parse().unwrap(),
                    v.next().unwrap().parse().unwrap(),
                ]);
                bits.push(v.next().unwrap().parse::<i8>().unwrap());
            }
            let n = (xy.len() as f64).sqrt() as usize;
            assert_eq!(n * n, xy.len());
            let grid = sample_adaptive_soft_grid(gray, w, h, &xy, n, None);
            let wrong = grid
                .llr
                .iter()
                .zip(&bits)
                .filter(|(l, b)| i8::from(**l < 0.0) != **b)
                .count();
            let out = qristal_codec::decode_soft_grid(&grid, true);
            println!(
                "grid\t{n}\t{wrong}\t{}\t{}\t{}",
                grid.llr.iter().filter(|v| v.abs() <= 0.15).count(),
                out.as_ref().map(|s| s.text.as_str()).unwrap_or("-"),
                out.as_ref().map_or(0, |s| s.total_rs_errors_corrected)
            );
        }
        "lattice" => {
            use qristal_vision::{
                chart_atlas::{execute_lattice_chart_atlas, LatticeChartOutcome},
                geometry::{rank_three_finder_poses, FinderObs},
                lattice_transport::build_lattice_transport,
            };
            let text = fs::read_to_string(&args[3]).unwrap();
            let mut anchors = Vec::new();
            for row in text.lines() {
                let v: Vec<f64> = row.split(',').map(|v| v.parse().unwrap()).collect();
                let corners = (v.len() == 12)
                    .then(|| [(v[4], v[5]), (v[6], v[7]), (v[8], v[9]), (v[10], v[11])]);
                anchors.push((
                    v[0] as u8,
                    FinderObs {
                        cx: v[1],
                        cy: v[2],
                        size: v[3],
                        score: 1.,
                        polarity: 0,
                        corners,
                        run_confirmed: true,
                    },
                ));
            }
            let clock = StdClock::new();
            let budget =
                qristal_hal::BudgetTracker::new(&clock, BudgetPolicy::with_deadline_ms(5000));
            if anchors.len() == 3 {
                let roles = rank_three_finder_poses(
                    &[anchors[0].1, anchors[1].1, anchors[2].1],
                    Some((gray, w, h)),
                );
                for (s, p) in roles {
                    println!(
                        "rank\t{s:.2}\t{:.2}\t{:.2}\t{}",
                        p.tl.cx, p.tl.cy, p.est_version.0
                    );
                }
            }
            if let Some(mut state) = build_lattice_transport(gray, w, h, &anchors, &budget) {
                let mut gray = gray;
                let mut w = w;
                let mut h = h;
                let original;
                if let Some(path) = args.get(4) {
                    original = fs::read(path).unwrap();
                    let mut lines = original.splitn(4, |&c| c == b'\n');
                    lines.next();
                    let dims: Vec<usize> = std::str::from_utf8(lines.next().unwrap())
                        .unwrap()
                        .split_whitespace()
                        .map(|s| s.parse().unwrap())
                        .collect();
                    w = dims[0];
                    h = dims[1];
                    lines.next();
                    gray = lines.next().unwrap();
                    assert_eq!(gray.len(), w * h);
                    let x: f64 = args[5].parse().unwrap();
                    let y: f64 = args[6].parse().unwrap();
                    let scale: f64 = args[7].parse().unwrap();
                    let lift = |p: [f64; 2]| [x + p[0] / scale, y + p[1] / scale];
                    state.pts.iter_mut().for_each(|p| *p = lift(*p));
                    for f in &mut state.finder_rings {
                        for r in &mut f.rings {
                            for p in r {
                                *p = lift(*p);
                            }
                        }
                    }
                    state.pitch_px /= scale;
                    state.basis = state.basis.map(|c| c / scale);
                    state.tl_center = lift(state.tl_center);
                }
                if let Ok(file) = env::var("QRISTAL_PROBE_GRAPH") {
                    use std::io::{BufWriter, Write};
                    let mut f = BufWriter::new(fs::File::create(file).unwrap());
                    for (i, p) in state.pts.iter().enumerate() {
                        writeln!(
                            f,
                            "v {i} {} {} {} {}",
                            p[0], p[1], state.tree_addresses[i][0], state.tree_addresses[i][1]
                        )
                        .unwrap();
                    }
                    for &(i, j, u, v, w) in &state.edges {
                        writeln!(f, "e {i} {j} {u} {v} {w}").unwrap();
                    }
                    for r in &state.finder_rings {
                        for (k, ring) in r.rings.iter().enumerate() {
                            for (j, v) in ring.iter().enumerate() {
                                writeln!(f, "a {} {k} {j} {} {}", r.role, v[0], v[1]).unwrap();
                            }
                        }
                    }
                }
                println!(
                    "lattice\t{}\t{:.2}\t{}\t{}\t{}",
                    state.rough_n,
                    state.pitch_px,
                    state.pts.len(),
                    state.edges.len(),
                    state.tree_conflicts
                );
                match execute_lattice_chart_atlas(gray, w, h, &state, &budget) {
                    LatticeChartOutcome::Decoded(hit) => {
                        println!("decoded\t{}\t{}", hit.stage_tag, hit.payload.text)
                    }
                    LatticeChartOutcome::SeedPde(seed) => {
                        println!("pde\t{}\t{:.3}", seed.qr_size, seed.rms_residual_mod)
                    }
                    LatticeChartOutcome::Exhausted => println!("exhausted"),
                }
            } else {
                println!("no-lattice");
            }
        }
        "profile" => {
            let budget_ms = args[3].parse().unwrap();
            let repeats: usize = args[4].parse().unwrap();
            let clock = StdClock::new();
            let mut engine = VisionEngine::new();
            for run in 0..repeats {
                let mut trace = Profile {
                    finders: args.get(5).is_some_and(|s| s == "finders"),
                    ..Profile::default()
                };
                let cfg = DecodeConfig {
                    budget: BudgetPolicy::from_deadline_ms(budget_ms, 1),
                    ..Default::default()
                };
                let r = engine.decode_with_pool_and_trace(
                    view,
                    &cfg,
                    &clock,
                    &SequentialPool,
                    &mut trace,
                );
                println!(
                    "run\t{run}\t{}\t{}\t{}\t{}",
                    r.timings.total_us,
                    r.hypothesis_evaluations,
                    r.symbols.first().map(|s| s.channel).unwrap_or("-"),
                    r.symbols
                        .first()
                        .map(|s| s.payload.text.as_str())
                        .unwrap_or("-")
                );
                for (op, ch, start, us) in trace.steps {
                    println!("step\t{run}\t{op}\t{ch}\t{start}\t{us}");
                }
                for (channel, fs) in trace.points {
                    for f in fs {
                        println!(
                            "finder\t{run}\t{channel}\t{}\t{}\t{}\t{}\t{:?}",
                            f.center.x, f.center.y, f.size, f.polarity, f.corners
                        );
                    }
                }
            }
        }
        _ => panic!("expected grid or profile"),
    }
}
