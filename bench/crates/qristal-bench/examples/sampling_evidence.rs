//! Compare the compact winning trace and the full recorder on the same test inputs.
//! Each call uses a fresh engine. Different winning paths are reported separately.
use qristal_trace::{RecordingTraceSink, SamplingSource, WinningTraceSink};
use qristal_vision::{DecodeConfig, ImageView, StdClock, VisionEngine};

fn main() {
    let mut totals = [0usize; 4];
    let cfg = DecodeConfig::default();
    let clock = StdClock::new();
    for scene in qristal_sim::build_theoretical_ablation_suite() {
        let pixels = scene.rgba.chunks_exact(4).map(|p| p[0]).collect::<Vec<_>>();
        let view = ImageView::gray8(&pixels, scene.width, scene.height).unwrap();
        let mut compact = WinningTraceSink::default();
        let a = VisionEngine::new().decode_with_trace(view, &cfg, &clock, &mut compact);
        let mut full = RecordingTraceSink::new();
        let b = VisionEngine::new().decode_with_trace(view, &cfg, &clock, &mut full);
        let (x, y) = (compact.0, full.into_snapshot());
        let (Some(s), Some(t)) = (a.symbols.first(), b.symbols.first()) else {
            println!("{} miss {} {}", scene.id, a.symbols.len(), b.symbols.len());
            totals[2] += 1;
            continue;
        };
        let u = x.manifold.as_ref().unwrap();
        let v = y.manifold.as_ref().unwrap();
        if s.channel != t.channel || u.sampling != v.sampling {
            println!("{} changed {} {}", scene.id, s.channel, t.channel);
            totals[3] += 1;
            continue;
        }
        let warp = u.sampling == SamplingSource::Rectified;
        assert_eq!(s.payload, t.payload, "{}", scene.id);
        assert_eq!(u.transposed, v.transposed);
        assert!(x.qr_size >= 21 && x.qr_size == y.qr_size);
        assert_eq!(x.soft_llr.len(), x.qr_size * x.qr_size);
        assert!(x.soft_llr == y.soft_llr && x.tri_state == y.tri_state);
        assert!(u.module_centers == v.module_centers);
        assert_eq!(x.rectified_size > 0, warp);
        assert_eq!(x.rectified_gray.len(), x.rectified_size * x.rectified_size);
        assert!(x.rectified_gray == y.rectified_gray);
        totals[warp as usize] += 1;
        println!(
            "{} {} {:?} centers={} llr={} raster={}",
            scene.id,
            s.channel,
            u.sampling,
            u.module_centers.len() / 2,
            x.soft_llr.len(),
            x.rectified_gray.len()
        );
    }
    println!(
        "direct={} raster={} miss={} changed={}",
        totals[0], totals[1], totals[2], totals[3]
    );
    assert!(totals[0] > 0 && totals[1] > 0);
}
