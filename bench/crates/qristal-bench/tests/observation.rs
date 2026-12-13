//! Check actual successful routes and their evidence, independently of host speed.
//! Wall-clock behavior is measured separately in release mode.
use qristal_codec::{decode_soft_grid, SoftGrid};
use qristal_hal::{FixedClock, ImageView, SequentialPool};
use qristal_trace::{SamplingSource, WinningTraceSink};
use qristal_vision::{DecodeConfig, LatticePolicy, VisionEngine};

#[test]
fn folded_and_clipped_symbols_keep_the_soft_samples_that_decoded() {
    let mut seen = 0;
    for scene in qristal_sim::build_theoretical_ablation_suite() {
        let channel = match scene.id.as_str() {
            "ablation-axis22-L3" | "ablation-axis22-L6" => "lattice-refined-tree",
            "ablation-axis25-L6" | "ablation-axis25-L7" => "finder-ring-projective",
            id if id.starts_with("ablation-axis24-") => "finder-ring-phase",
            _ => continue,
        };
        seen += 1;
        let pixels: Vec<_> = scene.rgba.chunks_exact(4).map(|p| p[0]).collect();
        let image = ImageView::gray8(&pixels, scene.width, scene.height).unwrap();
        let verify = |policy| {
            let mut trace = WinningTraceSink::default();
            let result = VisionEngine::with_lattice_policy(policy).decode_with_pool_and_trace(
                image,
                &DecodeConfig::realtime_42ms(),
                &FixedClock(0),
                &SequentialPool,
                &mut trace,
            );
            assert_eq!(result.symbols.len(), 1, "{} {policy:?}", scene.id);
            let symbol = &result.symbols[0];
            assert_eq!(symbol.payload.raw_bytes, scene.expected_payload.as_bytes());
            assert_eq!(symbol.channel, channel, "{} {policy:?}", scene.id);
            let snapshot = trace.0;
            let geometry = snapshot.manifold.unwrap();
            let n = symbol.payload.version.matrix_size();
            assert_eq!(snapshot.qr_size, n);
            if channel == "finder-ring-phase" {
                assert_eq!(geometry.sampling, SamplingSource::Joined);
            } else {
                assert!(matches!(
                    geometry.sampling,
                    SamplingSource::Adaptive | SamplingSource::Global
                ));
            }
            assert_eq!(geometry.module_centers.len(), 2 * n * n);
            assert!(geometry.module_centers.iter().all(|x| x.is_finite()));
            assert_eq!(snapshot.soft_llr.len(), n * n);
            assert!(snapshot.rectified_gray.is_empty());
            assert_eq!(snapshot.rectified_size, 0);
            let grid = SoftGrid::new(n, snapshot.soft_llr).unwrap();
            assert_eq!(
                decode_soft_grid(&grid, true).unwrap().raw_bytes,
                symbol.payload.raw_bytes
            );
        };
        verify(LatticePolicy::Analytic);
        #[cfg(feature = "learned-lattice")]
        verify(LatticePolicy::Learned);
    }
    assert_eq!(seen, 11);
}
