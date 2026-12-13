//! Fixed multi-fold cohorts. Rendering and scoring are outside the timed call.
//! Run in release mode. The simulator never supplies hints to the decoder.
//! Pass `--fixtures DIR` to compare the two current policies on the same
//! saved input bytes from `DIR/fixtures/scenes.tsv` in both execution orders.
#[path = "lattice_transfer/fixtures.rs"]
mod fixtures;
use qristal_codec::{encode_str, EcLevel, EncodeOptions, Version};
use qristal_sim::{axis22_multifold_cases, render_scene};
use qristal_trace::WinningTraceSink;
use qristal_vision::{
    DecodeConfig, ImageView, LatticePolicy, NativeWorkStealingPool, StdClock, VisionEngine,
};
use std::{sync::atomic::AtomicBool, time::Instant};

struct Frame {
    name: String,
    width: usize,
    height: usize,
    gray: Vec<u8>,
    expected: Vec<u8>,
}

fn render(kind: &str) -> Vec<Frame> {
    let templates = axis22_multifold_cases();
    let mut frames = Vec::new();
    let (mut seed, versions, levels) = match kind {
        "train" => (93373521u32, vec![2, 3, 4, 5, 6, 7], vec![1, 2, 3, 4, 5, 6]),
        "holdout" => (33587429u32, vec![2, 3, 4, 5, 6, 7], vec![2, 4, 5, 6]),
        "blind" => (80852613u32, vec![2, 4, 5, 7], vec![1, 3, 6]),
        "inspect" => (47263013u32, vec![2, 3, 4, 6], vec![2, 5, 6]),
        _ => panic!("choose train, inspect, holdout or blind"),
    };
    for version in versions {
        for mask in 0..8u8 {
            for rep in 0..levels.len() as u32 {
                let mut rng = || {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed as f64 / 4294967296.0
                };
                let payload = format!(
                    "v{version}-m{mask}-{rep}-{:08x}",
                    (rng() * 4294967296.) as u32
                );
                let qr = encode_str(
                    &payload,
                    EncodeOptions {
                        version: Version::new(version),
                        mask: Some(mask),
                        ec_level: if kind == "blind" {
                            EcLevel::Q
                        } else {
                            EcLevel::M
                        },
                        emit_utf8_eci: false,
                    },
                )
                .unwrap();
                let mut req = templates[levels[rep as usize]].0.clone();
                req.matrix_n = qr.size;
                req.matrix = qr.modules;
                req.width = [480, 640, 720][(mask as usize + rep as usize) % 3];
                req.height = req.width;
                req.fill_ratio = 0.55 + 0.23 * rng();
                req.pitch_deg = 4. + 19. * rng();
                req.yaw_deg = -19. + 17. * rng();
                req.roll_deg = -26. + 52. * rng();
                req.lambertian_strength = 0.32 + 0.34 * rng();
                req.blur_sigma = 0.25 + 0.65 * rng();
                req.noise_sigma = 1. + 3. * rng();
                for c in &mut req.extra_creases {
                    c.hinge += 0.14 * (rng() - 0.5);
                    c.angle_deg += 22. * (rng() - 0.5);
                    c.fold_deg += 7. * (rng() - 0.5);
                }
                req.seed = (rng() * 4294967296.) as u32;
                let name = format!("ablation-fresh-v{version}-m{mask}-{rep}");

                frames.push(Frame {
                    name,
                    width: req.width,
                    height: req.height,
                    gray: render_scene(&req).gray,
                    expected: payload.into_bytes(),
                });
            }
        }
    }
    frames
}

fn main() -> std::io::Result<()> {
    let cohort = std::env::args().nth(1).unwrap_or_else(|| "inspect".into());
    let saved = cohort == "--fixtures";
    let frames = if saved {
        let dir = std::env::args()
            .nth(2)
            .expect("--fixtures needs a directory");
        fixtures::read(std::path::Path::new(&dir))?
    } else {
        render(&cohort)
    };
    let policies = [
        LatticePolicy::Legacy,
        LatticePolicy::Native,
        LatticePolicy::Analytic,
        #[cfg(feature = "learned-lattice")]
        LatticePolicy::Learned,
    ];
    let policies = if saved { &policies[2..] } else { &policies[..] };
    let cfg = DecodeConfig::realtime_42ms();
    println!("trial\tpolicy\tcase\tus\texact_42\twrong\tchannel\tcount");
    for trial in 1..=2 {
        for i in 0..policies.len() {
            let policy = policies[if trial == 1 {
                i
            } else {
                policies.len() - 1 - i
            }];
            let mut times = Vec::with_capacity(frames.len());
            let mut hits = 0;
            let mut errors = 0;
            for f in &frames {
                let mut engine = VisionEngine::with_lattice_policy(policy);
                let view = ImageView::gray8(&f.gray, f.width, f.height).unwrap();
                let mut trace = WinningTraceSink::default();
                let stop = AtomicBool::new(false);
                let pool = NativeWorkStealingPool::default();
                let clock = StdClock::new();
                let start = Instant::now();
                let result = engine.decode_with_pool_trace_and_abort(
                    view,
                    &cfg,
                    &clock,
                    &pool,
                    &mut trace,
                    Some(&stop),
                );
                let us = start.elapsed().as_nanos().div_ceil(1_000) as u64;
                let wrong = result
                    .symbols
                    .iter()
                    .filter(|s| s.payload.raw_bytes != f.expected)
                    .count();
                let hit = usize::from(wrong == 0 && result.symbols.len() == 1 && us <= 42000);
                let channel = result.symbols.first().map_or("-", |s| s.channel);
                println!(
                    "{trial}\t{policy:?}\t{}\t{us}\t{hit}\t{wrong}\t{channel}\t{}",
                    f.name,
                    result.symbols.len()
                );
                times.push(us);
                hits += hit;
                errors += wrong;
            }
            times.sort_unstable();
            let n = times.len();
            let mean = times.iter().sum::<u64>() as f64 / n as f64 / 1000.;
            let p95 = times[(95 * n).div_ceil(100) - 1] as f64 / 1000.;
            eprintln!("{cohort} {trial} {policy:?} {hits}/{n} wrong={errors} mean={mean:.3}ms p95={p95:.3}ms");
        }
    }
    Ok(())
}
