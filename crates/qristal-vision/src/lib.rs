#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod arena_pyramid;
pub mod deconv_psf;
pub mod engine;
pub mod finder_ccl;
pub mod finder_runs;
pub mod geometry;
pub mod llr_sampler;
pub mod manifold_calib;
pub mod pose_graph;
pub mod projection;
pub mod rescue;
pub mod spectral_cepstrum;
pub mod spectral_tilt;
pub mod surface_field;
mod threshold;
pub mod topo_finder;
pub mod warp;
pub mod warp_nonrigid;

pub use engine::{DecodeConfig, DecodedSymbol, VisionDecodeResult, VisionEngine};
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
        let clock = StdClock::new();

        // 1. Standard planar UTF-8 QR + full diagnostic trace recording
        let qr1 = encode_str("https://qristal.dev/pure-rust-v1 🚀", EncodeOptions::default()).unwrap();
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
        assert_eq!(res.symbols[0].payload.text, "https://qristal.dev/pure-rust-v1 🚀");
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
        assert_eq!(res_inv.symbols[0].payload.text, "https://qristal.dev/pure-rust-v1 🚀");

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
        let clock = StdClock::new();
        let res = engine.decode(
            ImageView::gray8(&wall, cw, ch).unwrap(),
            &DecodeConfig::multi_qr_offline(64),
            &clock,
        );
        assert_eq!(
            res.symbols.len(),
            24,
            "expected all 24 dense wall QRs, got {}",
            res.symbols.len()
        );
    }
}
