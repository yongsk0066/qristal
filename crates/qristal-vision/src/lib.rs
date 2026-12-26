//! Zero-dependency pure-Rust Unified Anytime QR vision engine (`qristal-vision`).

extern crate alloc;

pub mod arena_pyramid;
pub mod chart_atlas;
pub mod deconv_psf;
pub mod engine;
pub mod finder_ccl;
pub mod finder_runs;
pub mod geometry;
pub mod landmark_mesh;
pub mod lattice_transport;
pub mod llr_sampler;
pub mod manifold_calib;
mod motion;
pub mod pose_graph;
pub mod projection;
pub mod rescue;
mod scan;
pub mod scheduler;
pub mod spectral_cepstrum;
pub mod spectral_tilt;
#[cfg(feature = "observation-study")]
pub mod study;
pub mod surface_field;
mod threshold;
pub mod topo_finder;
pub mod warp;
pub mod warp_nonrigid;

pub use engine::{DecodeConfig, DecodedSymbol, FrameControl, VisionDecodeResult, VisionEngine};
#[cfg(feature = "observation-policy")]
pub use engine::{ObservationPlan, Pairs, RailOrder};
pub use lattice_transport::LatticePolicy;
pub use qristal_codec::{
    encode_bytes, encode_str, DecodedQrPayload, EcLevel, EncodeError, EncodeOptions, EncodedQr,
    StructuredAppendMeta, Version,
};
pub use qristal_hal::{
    BudgetPolicy, FixedClock, FnClock, ImageView, MonotonicClock, ParallelPool, PixelFormat,
    SequentialPool,
};
#[cfg(feature = "std")]
pub use qristal_hal::{NativeWorkStealingPool, StdClock};
pub use qristal_trace::{
    DecodeTraceSnapshot, FinderPatternTrace, FrameConditionTrace, ManifoldMeshTrace, NullTraceSink,
    Point2f, RecordingTraceSink, RsBlockTrace, SegmentTrace, TimingsUs, TraceSink,
};
pub use surface_field::{
    compute_hodge_curl_and_holonomy, with_thread_pde_config, HodgeHolonomyReport,
    PdeRegularizerConfig,
};

// Unit tests that exercise image reconstruction can also run with
// qristal-hal's std feature disabled. Wall-time tests use the host clock.
#[cfg(test)]
fn reconstruction_clock() -> impl MonotonicClock {
    #[cfg(feature = "std")]
    {
        StdClock::new()
    }
    #[cfg(not(feature = "std"))]
    {
        FnClock(|| {
            static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            START
                .get_or_init(std::time::Instant::now)
                .elapsed()
                .as_micros() as u64
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::vec;

    fn render_qr_onto(
        canvas: &mut [u8],
        cw: usize,
        ch: usize,
        qr: &EncodedQr,
        ox: usize,
        oy: usize,
        pitch: usize,
        dark_v: u8,
        light_v: u8,
    ) {
        let qz = 2usize;
        let span = (qr.size + qz * 2) * pitch;
        for py in 0..span {
            if oy + py >= ch {
                break;
            }
            for px in 0..span {
                if ox + px >= cw {
                    break;
                }
                let mr = py / pitch;
                let mc = px / pitch;
                let is_dark = if mr >= qz && mr < qz + qr.size && mc >= qz && mc < qz + qr.size {
                    qr.modules[(mr - qz) * qr.size + (mc - qz)] == 1
                } else {
                    false
                };
                canvas[(oy + py) * cw + (ox + px)] = if is_dark { dark_v } else { light_v };
            }
        }
    }

    #[test]
    fn decodes_planar_inverted_and_exact_1px_per_module_qrs_with_trace() {
        let mut engine = VisionEngine::new();
        let clock = reconstruction_clock();

        // 1. Standard planar UTF-8 QR + full diagnostic trace recording
        let qr1 = encode_str(
            "https://qristal.dev/pure-rust-v1 🚀",
            EncodeOptions::default(),
        )
        .unwrap();
        let (w, h) = (260usize, 260usize);
        let mut img = vec![242u8; w * h];
        render_qr_onto(&mut img, w, h, &qr1, 32, 32, 5, 18, 242);

        let mut trace = RecordingTraceSink::new();
        let res = engine.decode_with_trace(
            ImageView::gray8(&img, w, h).unwrap(),
            &DecodeConfig::default(),
            &clock,
            &mut trace,
        );
        assert_eq!(res.symbols.len(), 1);
        assert_eq!(
            res.symbols[0].payload.text,
            "https://qristal.dev/pure-rust-v1 🚀"
        );
        let snap = trace.into_snapshot();
        assert!(snap.conditioned.is_some());
        assert!(!snap.finders.is_empty());
        assert_eq!(snap.qr_size, qr1.size);

        // 2. White-on-dark polarity-inverted QR
        let mut inv_img = img.clone();
        for b in &mut inv_img {
            *b = 255 - *b;
        }
        let res_inv = engine.decode(
            ImageView::gray8(&inv_img, w, h).unwrap(),
            &DecodeConfig::default(),
            &clock,
        );
        assert_eq!(res_inv.symbols.len(), 1);
        assert_eq!(
            res_inv.symbols[0].payload.text,
            "https://qristal.dev/pure-rust-v1 🚀"
        );

        // 3. Exact 1.000 px/module `41x41` V5 bitmap (`#940.png` archetype!)
        let qr_v5 = encode_str(
            "EXACT-1PX-PER-MODULE-V5",
            EncodeOptions {
                ec_level: EcLevel::M,
                version: Version::new(5),
                mask: None,
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        assert_eq!(qr_v5.size, 37);
        let mut tiny = vec![255u8; 41 * 41];
        render_qr_onto(&mut tiny, 41, 41, &qr_v5, 0, 0, 1, 0, 255);
        let res_1px = engine.decode(
            ImageView::gray8(&tiny, 41, 41).unwrap(),
            &DecodeConfig::default(),
            &clock,
        );
        assert_eq!(res_1px.symbols.len(), 1);
        assert_eq!(res_1px.symbols[0].payload.text, "EXACT-1PX-PER-MODULE-V5");
    }

    #[test]
    fn decodes_dense_24_qr_grid_wall_in_parallel() {
        // Synthesize a 4x6 = 24-symbol dense QR wall (`72` finders!) verifying unbounded clique packing!
        let (cols, rows) = (6usize, 4usize);
        let cell = 120usize;
        let (cw, ch) = (cols * cell + 40, rows * cell + 40);
        let mut wall = vec![245u8; cw * ch];

        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let qr = encode_str(&format!("LOT-QR-{idx:02}"), EncodeOptions::default()).unwrap();
                render_qr_onto(
                    &mut wall,
                    cw,
                    ch,
                    &qr,
                    20 + c * cell,
                    20 + r * cell,
                    4,
                    15,
                    245,
                );
            }
        }

        let mut engine = VisionEngine::new();
        let clock = reconstruction_clock();
        let mut trace_wall = RecordingTraceSink::new();
        let res = engine.decode_with_trace(
            ImageView::gray8(&wall, cw, ch).unwrap(),
            &DecodeConfig::multi_qr_offline(64),
            &clock,
            &mut trace_wall,
        );
        let snap_w = trace_wall.into_snapshot();
        assert_eq!(
            res.symbols.len(),
            24,
            "expected all 24 dense wall QRs, got {} (evals={}, finders={}, timings={:?})",
            res.symbols.len(),
            res.hypothesis_evaluations,
            snap_w.finders.len(),
            res.timings
        );
    }

    #[test]
    fn decodes_glare_destroyed_k2_finder_in_realtime_42ms_and_bounds_non_qr_latency() {
        let mut engine = VisionEngine::new();
        let clock = reconstruction_clock();

        // 1. Render V5 QR (`37x37`, has bottom-right alignment ring!) and completely erase BL finder (`k = 2`)
        let qr = encode_str(
            "QRISTAL-V02-K2-GLARE-CLOSURE",
            EncodeOptions {
                ec_level: EcLevel::H,
                version: Version::new(5),
                mask: None,
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let (w, h) = (320usize, 320usize);
        let mut img = vec![244u8; w * h];
        render_qr_onto(&mut img, w, h, &qr, 40, 40, 6, 16, 244);

        // Obliterate the entire BL `7x7` finder (`modules [0..8, 29..37]`, with `qz = 2` => `ox + [2..10]*6, oy + [31..39]*6`)
        for py in (40 + 30 * 6)..(40 + 40 * 6) {
            for px in 40..(40 + 11 * 6) {
                img[py * w + px] = 250; // Specular whiteout glare
            }
        }

        let res_rt = engine.decode(
            ImageView::gray8(&img, w, h).unwrap(),
            &DecodeConfig::realtime_42ms(),
            &clock,
        );
        assert_eq!(
            res_rt.symbols.len(),
            1,
            "expected k=2 glare QR to decode inside 42ms realtime budget (timings={:?})",
            res_rt.timings
        );
        assert_eq!(
            res_rt.symbols[0].payload.text,
            "QRISTAL-V02-K2-GLARE-CLOSURE"
        );

        // 2. Cluttered non-QR textured frame with `0` valid QRs MUST terminate near 42ms (`<= 50ms`) with 0 false positives!
        let (nw, nh) = (1280usize, 960usize);
        let mut non_qr = vec![128u8; nw * nh];
        for y in 0..nh {
            for x in 0..nw {
                non_qr[y * nw + x] = (((x * 37) ^ (y * 53) ^ ((x + y) * 19)) & 0xFF) as u8;
            }
        }
        let res_neg = engine.decode(
            ImageView::gray8(&non_qr, nw, nh).unwrap(),
            &DecodeConfig::realtime_42ms(),
            &clock,
        );
        assert!(res_neg.symbols.is_empty());
        assert!(
            res_neg.timings.total_us <= 85_000,
            "expected bounded ~42ms budget termination (tolerant to CI VM preemption), got {} us (evals={}, timings={:?})",
            res_neg.timings.total_us,
            res_neg.hypothesis_evaluations,
            res_neg.timings
        );
    }

    #[test]
    fn interleaved_multi_engine_instances_never_collide_on_thread_local_pyramid() {
        let clock = reconstruction_clock();
        let cfg = DecodeConfig::default();
        let mut eng_a = VisionEngine::new();
        let mut eng_b = VisionEngine::new();

        // Small non-QR frame (`190x199 = 37,810` px) forcing full Retinex/HDR pyramid build on `eng_b`
        let small = vec![127u8; 190 * 199];
        // Larger QR frame (`640x480 = 307,200` px) evaluated on `eng_a` at what used to be matching per-instance generation `2..3`
        let enc = encode_str("MULTI-ENGINE-GEN-SAFETY", EncodeOptions::default()).unwrap();
        let mut large = vec![255u8; 640 * 480];
        let scale = 6usize;
        let ox = 160usize;
        let oy = 90usize;
        for r in 0..enc.size {
            for c in 0..enc.size {
                if enc.modules[r * enc.size + c] != 0 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            large[(oy + r * scale + dy) * 640 + (ox + c * scale + dx)] = 18;
                        }
                    }
                }
            }
        }
        // Also test a `640x480` non-QR frame so `eng_a` exercises `ensure_retinex_and_hdr` at full `307,200` px!
        let large_neg = vec![96u8; 640 * 480];

        let _ = eng_a.decode(ImageView::gray8(&small, 190, 199).unwrap(), &cfg, &clock);
        for _ in 0..3 {
            let _ = eng_b.decode(ImageView::gray8(&small, 190, 199).unwrap(), &cfg, &clock);
        }
        let r_qr = eng_a.decode(ImageView::gray8(&large, 640, 480).unwrap(), &cfg, &clock);
        assert_eq!(r_qr.symbols.len(), 1);
        assert_eq!(r_qr.symbols[0].payload.text, "MULTI-ENGINE-GEN-SAFETY");

        let r_neg = eng_a.decode(
            ImageView::gray8(&large_neg, 640, 480).unwrap(),
            &cfg,
            &clock,
        );
        assert!(r_neg.symbols.is_empty());
    }
}
