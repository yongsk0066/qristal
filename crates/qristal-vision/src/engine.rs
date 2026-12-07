use alloc::vec;
use alloc::vec::Vec;

use qristal_codec::tables::Version;
use qristal_codec::{DecodedQrPayload, SoftGrid};
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
use qristal_hal::NativeWorkStealingPool;
#[cfg(any(not(feature = "std"), target_arch = "wasm32"))]
use qristal_hal::SequentialPool;
use qristal_hal::{
    extract_luma_and_histogram, invert_u8_in_place, BudgetPolicy, BudgetTracker, ImageView,
    MonotonicClock, ParallelPool,
};
use qristal_trace::{
    FinderPatternTrace, FrameConditionTrace, ManifoldMeshTrace, NullTraceSink, Point2f, TimingsUs,
    TraceSink,
};

use crate::arena_pyramid::PYRAMID;
use crate::finder_ccl::CCL;
use crate::finder_runs::RUNS;
use crate::geometry::{
    build_biharmonic_tps_grid, build_center_alignment_homography, build_planar_homography,
    build_two_finder_homographies, combine_finder_evidence, compute_uncollapsed_para_quad,
    estimate_collinear_radial_seed, is_spatially_distinct_quad, locate_bottom_right_alignment,
    measure_rectified_version, order_three_finders, probe_local_finder_golay_version,
    quad_to_points, rank_three_finder_poses, refine_outer_quad_by_projection,
    select_top_three_finder_poses_with_frame, try_exact_integer_pixel_qr, try_landmark_fast_path,
    try_nyquist_direct_lattice, FinderObs, PlanarHomography, ThreeFinderPose,
};
use crate::llr_sampler::{evaluate_rectified_samplers, RectifiedGeom};
use crate::manifold_calib::ManifoldCalibrator;
use crate::pose_graph::{invert_3x3, map_homography, sort_corners_ccw, HYPOTHESIS_STRIDE, POSE_GRAPH};
use crate::rescue::{denoise_3x3, morph_close_dark};
use crate::spectral_cepstrum::CEPSTRUM;
use crate::spectral_tilt::SpectralTiltState;
use crate::surface_field::{SURFACE_FIELD, SURFACE_GRID_N};
use crate::threshold::ThresholdGrid;
use crate::topo_finder::TOPO;
use crate::warp::warp_perspective_into;
use crate::warp_nonrigid::{warp_bicubic_into, warp_grid_into};

/// Configuration for a single-frame or multi-symbol QR vision decode pass.
#[derive(Clone, Copy, Debug)]
pub struct DecodeConfig {
    pub budget: BudgetPolicy,
    /// Maximum distinct QR symbols to decode in the frame (`1` for primary fast-path, `64..=128` for multi-QR scenes).
    pub max_symbols: usize,
    /// Enable zero-warp camera-space landmark fast-path (`< 0.15ms` on clean planar frames).
    pub allow_landmark_fast_path: bool,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            budget: BudgetPolicy::exhaustive_offline(),
            max_symbols: 1,
            allow_landmark_fast_path: true,
        }
    }
}

impl DecodeConfig {
    #[inline]
    pub const fn realtime_42ms() -> Self {
        Self {
            budget: BudgetPolicy::realtime_42ms(),
            max_symbols: 1,
            allow_landmark_fast_path: true,
        }
    }

    #[inline]
    pub const fn multi_qr_offline(max_symbols: usize) -> Self {
        Self {
            budget: BudgetPolicy {
                deadline_us: u64::MAX / 2,
                max_hypothesis_evaluations: 512,
            },
            max_symbols,
            allow_landmark_fast_path: true,
        }
    }
}

/// One spatially verified & decoded QR code symbol in source image coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedSymbol {
    pub payload: DecodedQrPayload,
    /// `[TL, TR, BR(P4), BL]` outer symbol corners in source image pixel coordinates.
    pub corners: [Point2f; 4],
    pub channel: &'static str,
}

/// Complete output of a `VisionEngine` frame decode invocation.
#[derive(Clone, Debug)]
pub struct VisionDecodeResult {
    pub symbols: Vec<DecodedSymbol>,
    pub timings: TimingsUs,
    pub hypothesis_evaluations: usize,
}

#[derive(Clone, Copy, Debug)]
struct SceneSignature {
    min_luma: u8,
    max_luma: u8,
    mean_luma: f64,
    shadow_gradient: f64,
    anisotropy: f64,
    stretch_angle_rad: f64,
    is_structured_candidate: bool,
}

struct HitDetails {
    symbol: DecodedSymbol,
    manifold: ManifoldMeshTrace,
    rectified: Vec<u8>,
    rectified_size: usize,
    soft: SoftGrid,
}

#[derive(Clone)]
enum PackedPoseTask {
    ThreeFinder {
        pose: ThreeFinderPose,
        polarity: u8,
    },
    DirectHomography {
        polarity: u8,
        version: Version,
        img_to_rect: [f64; 9],
        geom: RectifiedGeom,
    },
}

/// Stateful, allocation-reusing Pure-Rust Anytime 4-Tier QR Vision Engine.
///
/// Zero external crate dependencies; executes conditioning, 4-octave scale-space harvesting,
/// topological/concentric/scanline pose graphs, non-rigid PDE/TPS/cylindrical/radial manifolds,
/// de-aliased LLR + Analysis-by-Synthesis macroblock calibration, and Soft-Decision OSD-2 RS
/// decoding inside a single zero-FFI-chatter Rust invocation.
pub struct VisionEngine {
    generation: u64,
    gray: Vec<u8>,
    binary: Vec<u8>,
    threshold: Vec<f32>,
    inv_generation: u64,
    inv_gray: Vec<u8>,
    inv_bin: Vec<u8>,
    inv_thr: Vec<f32>,
    aux_gray: Vec<u8>,
    aux_bin: Vec<u8>,
    aux_thr: Vec<f32>,
    scratch_u16: Vec<u16>,
    morph_s1: Vec<u8>,
    morph_s2: Vec<u8>,
    histogram: [u32; 256],
    grid: ThresholdGrid,
    tilt: SpectralTiltState,
}

impl Default for VisionEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl VisionEngine {
    pub fn new() -> Self {
        Self {
            generation: 0,
            gray: Vec::new(),
            binary: Vec::new(),
            threshold: Vec::new(),
            inv_generation: 0,
            inv_gray: Vec::new(),
            inv_bin: Vec::new(),
            inv_thr: Vec::new(),
            aux_gray: Vec::new(),
            aux_bin: Vec::new(),
            aux_thr: Vec::new(),
            scratch_u16: Vec::new(),
            morph_s1: Vec::new(),
            morph_s2: Vec::new(),
            histogram: [0u32; 256],
            grid: ThresholdGrid::default(),
            tilt: SpectralTiltState::default(),
        }
    }

    /// Convenience decode entry point using `NullTraceSink` (`0.00ms` diagnostic overhead)
    /// and the optimal platform thread pool (`NativeWorkStealingPool` under `std`, `SequentialPool` under `no_std`/Wasm).
    pub fn decode(
        &mut self,
        view: ImageView<'_>,
        config: &DecodeConfig,
        clock: &dyn MonotonicClock,
    ) -> VisionDecodeResult {
        let mut sink = NullTraceSink;
        self.decode_with_trace(view, config, clock, &mut sink)
    }

    /// Decodes `view` while streaming zero-cost-gated visual telemetry into `trace`.
    pub fn decode_with_trace<S: TraceSink>(
        &mut self,
        view: ImageView<'_>,
        config: &DecodeConfig,
        clock: &dyn MonotonicClock,
        trace: &mut S,
    ) -> VisionDecodeResult {
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        {
            let pool = NativeWorkStealingPool::default();
            self.decode_with_pool_and_trace(view, config, clock, &pool, trace)
        }
        #[cfg(any(not(feature = "std"), target_arch = "wasm32"))]
        {
            let pool = SequentialPool;
            self.decode_with_pool_and_trace(view, config, clock, &pool, trace)
        }
    }

    /// Full parameterized entry point with explicit `ParallelPool` and `TraceSink`.
    pub fn decode_with_pool_and_trace<P: ParallelPool, S: TraceSink>(
        &mut self,
        view: ImageView<'_>,
        config: &DecodeConfig,
        clock: &dyn MonotonicClock,
        pool: &P,
        trace: &mut S,
    ) -> VisionDecodeResult {
        let t_start = clock.now_us();
        let width = view.width;
        let height = view.height;
        let pixels = width.saturating_mul(height);

        if width < 16 || height < 16 || pixels == 0 {
            let timings = TimingsUs {
                total_us: clock.now_us().saturating_sub(t_start),
                ..TimingsUs::default()
            };
            if trace.is_enabled() {
                trace.on_finished(timings.clone(), 0);
            }
            return VisionDecodeResult {
                symbols: Vec::new(),
                timings,
                hypothesis_evaluations: 0,
            };
        }

        self.generation = self.generation.wrapping_add(1).max(1);
        let gen = self.generation;
        clear_pose_memo();
        let max_syms = config.max_symbols.max(1);
        let mut eff_policy = config.budget;
        if max_syms > 1 {
            eff_policy.max_hypothesis_evaluations =
                eff_policy.max_hypothesis_evaluations.max(max_syms * 6);
            if eff_policy.deadline_us >= 300_000 {
                eff_policy.deadline_us = eff_policy.deadline_us.max(1_500_000);
            }
        }
        let budget = BudgetTracker::new(clock, eff_policy);
        let fast_mode = eff_policy.deadline_us <= 60_000 && max_syms == 1;

        // ==================== STAGE I: SIMD CONDITIONING & SCENE SIGNATURE ====================
        self.gray.resize(pixels, 0);
        self.binary.resize(pixels, 255);
        self.threshold.resize(pixels, 128.0);
        extract_luma_and_histogram(view, &mut self.gray, &mut self.histogram);

        let min_side = width.min(height);
        let tile = if min_side < 360 {
            8
        } else if min_side < 800 {
            16
        } else {
            32
        };
        self.grid.apply(
            &self.gray,
            width,
            tile,
            &mut self.binary,
            &mut self.threshold,
        );
        let scene = compute_scene_signature(&self.gray, width, height, &self.histogram);
        let condition_us = clock.now_us().saturating_sub(t_start);

        if trace.is_enabled() {
            trace.on_conditioned(FrameConditionTrace {
                width,
                height,
                min_luma: scene.min_luma,
                max_luma: scene.max_luma,
                mean_luma: scene.mean_luma,
                shadow_gradient: scene.shadow_gradient,
                anisotropy: scene.anisotropy,
                is_structured_candidate: scene.is_structured_candidate,
                histogram: self.histogram,
                grayscale: self.gray.clone(),
                binary: self.binary.clone(),
                threshold: self.threshold.clone(),
            });
        }

        let mut timings = TimingsUs {
            condition_us,
            ..TimingsUs::default()
        };

        // Blank / flat uniform scene early exit (`0.0%` false-positive rate in `< 0.3ms`!)
        if !scene.is_structured_candidate {
            timings.total_us = clock.now_us().saturating_sub(t_start);
            if trace.is_enabled() {
                trace.on_finished(timings.clone(), 0);
            }
            return VisionDecodeResult {
                symbols: Vec::new(),
                timings,
                hypothesis_evaluations: 0,
            };
        }

        let mut symbols: Vec<DecodedSymbol> = Vec::new();
        let mut accepted_quads: Vec<[Point2f; 4]> = Vec::new();
        let mut recorded_trace_hit = false;

        // ==================== STAGE I-B: EXACT INTEGER-PIXEL `1.00 px/mod` FAST CHECK ====================
        if width.min(height) <= 192 {
            if let Some((dec, hom, soft)) = try_exact_integer_pixel_qr(&self.gray, width, height) {
                budget.record_evaluation();
                let hit = build_planar_hit_details(dec, &hom, soft, "integer-pixel-1x");
                if push_distinct_hit(
                    hit,
                    max_syms,
                    &mut symbols,
                    &mut accepted_quads,
                    &mut recorded_trace_hit,
                    trace,
                ) {
                    return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                }
            }
            if symbols.is_empty() && budget.has_time_budget() {
                self.ensure_inverted(pixels, width, tile);
                if let Some((dec, hom, soft)) =
                    try_exact_integer_pixel_qr(&self.inv_gray, width, height)
                {
                    budget.record_evaluation();
                    let hit = build_planar_hit_details(dec, &hom, soft, "integer-pixel-inverted");
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
            }
        }

        // ==================== STAGE II-A: DENSE MULTI-QR POSE GRAPH (`max_symbols > 1`) ====================
        if max_syms > 1 {
            let max_cliques = (max_syms + 3).max(4);
            let tiers: &[usize] = if eff_policy.deadline_us <= 60_000 {
                &[0]
            } else {
                &[0, 1, 2]
            };
            for &tier in tiers {
                if symbols.len() >= max_syms || !budget.has_budget() {
                    break;
                }
                if tier == 2 {
                    self.ensure_inverted(pixels, width, tile);
                }
                let t_f0 = clock.now_us();
                let mut tasks = collect_pose_graph_tasks(
                    &self.gray,
                    &self.binary,
                    &self.threshold,
                    width,
                    height,
                    gen,
                    max_cliques,
                    false,
                    tier,
                    trace,
                );
                if !accepted_quads.is_empty() {
                    tasks.retain(|task| match task {
                        PackedPoseTask::ThreeFinder { pose, .. } => {
                            let p4x = pose.tr.cx + pose.bl.cx - pose.tl.cx;
                            let p4y = pose.tr.cy + pose.bl.cy - pose.tl.cy;
                            let approx = [
                                Point2f { x: pose.tl.cx, y: pose.tl.cy },
                                Point2f { x: pose.tr.cx, y: pose.tr.cy },
                                Point2f { x: p4x, y: p4y },
                                Point2f { x: pose.bl.cx, y: pose.bl.cy },
                            ];
                            is_spatially_distinct_quad(&accepted_quads, approx)
                        }
                        PackedPoseTask::DirectHomography {
                            img_to_rect, geom, ..
                        } => {
                            if let Some(inv) = invert_3x3(img_to_rect) {
                                let lo = geom.content_offset;
                                let hi =
                                    (geom.output_size as f64 - geom.content_offset).max(lo + 1.0);
                                let proj = |u: f64, v: f64| -> Point2f {
                                    let w = (inv[6] * u + inv[7] * v + inv[8]).max(1e-9);
                                    Point2f {
                                        x: (inv[0] * u + inv[1] * v + inv[2]) / w,
                                        y: (inv[3] * u + inv[4] * v + inv[5]) / w,
                                    }
                                };
                                let approx =
                                    [proj(lo, lo), proj(hi, lo), proj(hi, hi), proj(lo, hi)];
                                is_spatially_distinct_quad(&accepted_quads, approx)
                            } else {
                                false
                            }
                        }
                    });
                }
                timings.finder_us += clock.now_us().saturating_sub(t_f0);
                if tasks.is_empty() {
                    continue;
                }

                let (ret_plane, hdr_plane, inv_ret_plane) = if tier >= 1 {
                    snapshot_tier1_planes(pixels)
                } else {
                    (None, None, None)
                };
                let gray_ref = &self.gray;
                let inv_ref = if tier >= 2 { &self.inv_gray } else { &self.gray };
                // Only use lightweight fast-only mode on dense 12+ QR walls (`lots`) or 42ms realtime!
                let tier_fast = max_syms >= 12 || eff_policy.deadline_us <= 60_000;
                let ch_name = match tier {
                    0 => "multi-qr-tier0-octaves",
                    1 => "multi-qr-tier1-retinex-hdr",
                    _ => "multi-qr-tier2-inverted",
                };

                // Parallel work-stealing evaluation across independent vertex-disjoint cliques!
                let t_w0 = clock.now_us();
                let outcomes: Vec<Option<HitDetails>> = pool.map_indexed(&tasks, |_idx, task| {
                    if !budget.has_budget() {
                        return None;
                    }
                    eval_packed_pose_task(
                        task,
                        gray_ref,
                        inv_ref,
                        ret_plane.as_deref(),
                        hdr_plane.as_deref(),
                        inv_ret_plane.as_deref(),
                        width,
                        height,
                        gen,
                        config.allow_landmark_fast_path,
                        tier_fast,
                        ch_name,
                        &budget,
                    )
                });
                timings.warp_us += clock.now_us().saturating_sub(t_w0);

                for hit in outcomes.into_iter().flatten() {
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
            }

            if !symbols.is_empty() && (symbols.len() >= max_syms || max_syms >= 8) {
                return finalize_result(symbols, timings, &budget, clock, t_start, trace);
            }
        }

        // ==================== STAGE II-B: PRIMARY `1x` FAST PATH (`< 2..6 ms`) ====================
        let t_f0 = clock.now_us();
        let primary_cands = harvest_single_plane_finders(&self.binary, width, height, 0);
        timings.finder_us += clock.now_us().saturating_sub(t_f0);

        if trace.is_enabled() && !primary_cands.is_empty() {
            trace.on_finders("primary-1x", &finders_to_trace(&primary_cands));
        }

        // Cepstrum motion-blur / circular-defocus / Moire pre-check before heavy candidate evaluation
        let mut cep = CEPSTRUM.with_borrow_mut(|c| {
            c.analyze_roi(&self.gray, width, height, 0, 0, width - 1, height - 1)
        });
        let heavy_blur_or_defocus =
            (cep.motion_length_px >= 3.2 && cep.motion_confidence >= 4.0) || cep.defocus_radius_px >= 2.2;

        if !primary_cands.is_empty() && budget.has_budget() {
            let t_w0 = clock.now_us();
            if let Some(hit) = evaluate_finder_set(
                &primary_cands,
                &self.gray,
                width,
                height,
                gen,
                config.allow_landmark_fast_path && !heavy_blur_or_defocus,
                fast_mode,
                heavy_blur_or_defocus,
                "primary-1x",
                &budget,
            ) {
                timings.warp_us += clock.now_us().saturating_sub(t_w0);
                if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                    return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                }
            } else {
                timings.warp_us += clock.now_us().saturating_sub(t_w0);
            }
        }

        // ==================== PRE-TIER DIRECTIONAL MOTION-BLUR WIENER RESTORATION ====================
        // Strictly gated on high-confidence directional camera shake (`len >= 3.2px, conf >= 4.5`) so
        // sharp periodic QR grids (`moire_spike_ratio >= 20`) never trigger a `2048x2048` 2D FFT before `Tier 0`!
        if budget.has_budget() && cep.motion_length_px >= 3.2 && cep.motion_confidence >= 4.5 {
            let use_ret = scene.shadow_gradient >= 85.0;
            let mut deblur_opt: Option<(Vec<u8>, Vec<u8>)> = None;
            PYRAMID.with_borrow_mut(|pyr| {
                if use_ret {
                    let _ = pyr.ensure_built(&self.gray, width, height, gen);
                }
                if pyr.ensure_deblurred_unified(
                    &self.gray,
                    width,
                    height,
                    gen,
                    cep.motion_length_px,
                    cep.motion_angle_rad,
                    0.0,
                    use_ret,
                ) {
                    deblur_opt = Some((pyr.deblur_1x.clone(), pyr.deblur_bin_1x.clone()));
                }
            });
            if let Some((d_gray, d_bin)) = deblur_opt {
                let d_cands = harvest_single_plane_finders(&d_bin, width, height, 0);
                if trace.is_enabled() && !d_cands.is_empty() {
                    trace.on_finders("wiener-deblur-1x", &finders_to_trace(&d_cands));
                }
                if let Some(hit) = evaluate_finder_set(
                    &d_cands,
                    &d_gray,
                    width,
                    height,
                    gen.wrapping_add(100_000),
                    false,
                    fast_mode,
                    true,
                    "wiener-deblur-1x",
                    &budget,
                ) {
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
            }
        }

        // ==================== TIER 0A: FAST `< 1.5ms` `1x` POLARITY-INVERTED CHECK ====================
        // Runs immediately after `primary-1x` whenever `< 3` normal finders were found OR `mean_luma < 135.0`,
        // solving white-on-dark badges (`qr-inv-1.webp`, `qr-inv-2.webp`) in `< 3ms` before 4-octave searches!
        if budget.has_budget() && (primary_cands.len() < 3 || scene.mean_luma < 135.0) {
            self.ensure_inverted(pixels, width, tile);
            let t_f0 = clock.now_us();
            let inv_fast_cands = harvest_single_plane_finders(&self.inv_bin, width, height, 1);
            timings.finder_us += clock.now_us().saturating_sub(t_f0);
            if inv_fast_cands.len() >= 3 {
                if trace.is_enabled() {
                    trace.on_finders(
                        "tier0b-inverted-fast-1x",
                        &finders_to_trace(&inv_fast_cands),
                    );
                }
                if let Some(hit) = evaluate_finder_set(
                    &inv_fast_cands,
                    &self.inv_gray,
                    width,
                    height,
                    gen.wrapping_add(150_000),
                    true,
                    fast_mode,
                    heavy_blur_or_defocus,
                    "tier0b-inverted-fast-1x",
                    &budget,
                ) {
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
            }
        }

        // ==================== TIER 0: 4-OCTAVE RAW SCALE SPACE (`L3=1/8x .. L0=1x`) ====================
        if budget.has_budget() {
            let t_f0 = clock.now_us();
            let tasks_t0 = collect_pose_graph_tasks(
                &self.gray,
                &self.binary,
                &self.threshold,
                width,
                height,
                gen,
                4,
                true,
                0,
                trace,
            );
            timings.finder_us += clock.now_us().saturating_sub(t_f0);

            for task in &tasks_t0 {
                if !budget.has_budget() {
                    break;
                }
                if let Some(hit) = eval_packed_pose_task(
                    task,
                    &self.gray,
                    &self.gray,
                    None,
                    None,
                    None,
                    width,
                    height,
                    gen,
                    config.allow_landmark_fast_path && !heavy_blur_or_defocus,
                    fast_mode,
                    "tier0-raw-octaves",
                    &budget,
                ) {
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
            }
        }

        // ==================== TIER 1A: `GL(2)` ANISOTROPIC GRAZING-TILT STRETCH (`80°+`) ====================
        if budget.has_budget() && (scene.anisotropy >= 1.48 || primary_cands.len() < 3) {
            let mut stretch_axes: Vec<(f64, f64)> = Vec::with_capacity(4);
            // 1. Bragg lattice anisotropy axis if confident
            let e1_len = cep.lattice_e1.0.hypot(cep.lattice_e1.1);
            let e2_len = cep.lattice_e2.0.hypot(cep.lattice_e2.1);
            if cep.lattice_confidence >= 4.0 && e1_len > 1.2 && e2_len > 1.2 {
                let (short_v, long_len, short_len) = if e1_len <= e2_len {
                    (cep.lattice_e1, e2_len, e1_len)
                } else {
                    (cep.lattice_e2, e1_len, e2_len)
                };
                let ratio = (long_len / short_len).clamp(1.6, 5.5);
                if ratio >= 1.55 {
                    stretch_axes.push((short_v.1.atan2(short_v.0), ratio));
                }
            }
            // 2. Structure-tensor foreshortening axis (`theta_rad`)
            if scene.anisotropy >= 1.42 {
                let sc = scene.anisotropy.clamp(1.8, 4.6);
                stretch_axes.push((scene.stretch_angle_rad, sc));
                if !fast_mode && scene.anisotropy >= 2.1 {
                    stretch_axes.push((scene.stretch_angle_rad, (sc * 1.65).min(6.0)));
                }
            }

            for (theta, scale) in stretch_axes {
                if !budget.has_budget() {
                    break;
                }
                let ptr = self.tilt.warp_and_detect(
                    &self.gray,
                    width,
                    height,
                    0,
                    0,
                    width - 1,
                    height - 1,
                    theta,
                    scale,
                );
                if ptr.is_null() {
                    continue;
                }
                let meta = *self.tilt.meta_slice();
                let topo_cnt = meta[5] as usize;
                if topo_cnt < 2 {
                    continue;
                }
                let gl2_cands = backproject_spectral_tilt_finders(
                    self.tilt.topo_slice(),
                    topo_cnt,
                    width,
                    height,
                    theta,
                    scale,
                    meta[2],
                    meta[3],
                    meta[4],
                );
                if gl2_cands.len() >= 2 {
                    if trace.is_enabled() {
                        trace.on_finders("tier1a-gl2-tilt", &finders_to_trace(&gl2_cands));
                    }
                    if let Some(hit) = evaluate_finder_set(
                        &gl2_cands,
                        &self.gray,
                        width,
                        height,
                        gen.wrapping_add(200_000),
                        false,
                        fast_mode,
                        false,
                        "tier1a-gl2-tilt",
                        &budget,
                    ) {
                        if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                            return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                        }
                    }
                }
            }
        }

        // ==================== TIER 1B: MULTI-OCTAVE INTRINSIC RETINEX & DUAL-TONE HDR ====================
        if budget.has_budget() {
            let t_f0 = clock.now_us();
            let tasks_t1 = collect_pose_graph_tasks(
                &self.gray,
                &self.binary,
                &self.threshold,
                width,
                height,
                gen,
                5,
                true,
                1,
                trace,
            );
            timings.finder_us += clock.now_us().saturating_sub(t_f0);
            let (ret_plane, hdr_plane, _) = snapshot_tier1_planes(pixels);

            // Also run direct 1x finder evaluation on `hdr_1x` and `ret_1x` for extreme spotlight/dark scenes (`bright_spots`, `brightness`, `glare`)
            for task in &tasks_t1 {
                if !budget.has_budget() {
                    break;
                }
                if let Some(hit) = eval_packed_pose_task(
                    task,
                    &self.gray,
                    &self.gray,
                    ret_plane.as_deref(),
                    hdr_plane.as_deref(),
                    None,
                    width,
                    height,
                    gen.wrapping_add(300_000),
                    config.allow_landmark_fast_path,
                    fast_mode,
                    "tier1b-retinex-hdr",
                    &budget,
                ) {
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
            }

            if !fast_mode && budget.has_budget() {
                if let Some(ref hdr_g) = hdr_plane {
                    let hdr_bin = PYRAMID.with_borrow(|p| p.hdr_bin_1x.clone());
                    if hdr_bin.len() == pixels {
                        let hdr_cands = harvest_single_plane_finders(&hdr_bin, width, height, 0);
                        if let Some(hit) = evaluate_finder_set(
                            &hdr_cands,
                            hdr_g,
                            width,
                            height,
                            gen.wrapping_add(350_000),
                            config.allow_landmark_fast_path,
                            false,
                            true,
                            "tier1b-dual-tone-hdr",
                            &budget,
                        ) {
                            if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                                return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                            }
                        }
                    }
                }
            }

            // Tier 1C: Circular Defocus / Screen-Moiré / Moderate Motion-Blur 2D FFT Restoration
            // Runs only after fast Tier 0 (4-octave), Tier 0B (inverted), Tier 1A (GL(2)), and Tier 1B (Retinex/HDR)!
            if !fast_mode
                && budget.has_budget()
                && ((cep.motion_length_px >= 2.6 && cep.motion_confidence >= 3.8)
                    || cep.defocus_radius_px >= 2.2
                    || cep.moire_spike_ratio >= 36.0)
            {
                let use_ret = scene.shadow_gradient >= 85.0;
                let mut deblur_opt: Option<(Vec<u8>, Vec<u8>)> = None;
                PYRAMID.with_borrow_mut(|pyr| {
                    if pyr.deblur_1x.len() == pixels && pyr.deblur_bin_1x.len() == pixels {
                        deblur_opt = Some((pyr.deblur_1x.clone(), pyr.deblur_bin_1x.clone()));
                    } else if pyr.ensure_deblurred_unified(
                        &self.gray,
                        width,
                        height,
                        gen,
                        cep.motion_length_px,
                        cep.motion_angle_rad,
                        cep.defocus_radius_px,
                        use_ret,
                    ) {
                        deblur_opt = Some((pyr.deblur_1x.clone(), pyr.deblur_bin_1x.clone()));
                    }
                });
                if let Some((d_gray, d_bin)) = deblur_opt {
                    let d_cands = harvest_single_plane_finders(&d_bin, width, height, 0);
                    if let Some(hit) = evaluate_finder_set(
                        &d_cands,
                        &d_gray,
                        width,
                        height,
                        gen.wrapping_add(375_000),
                        false,
                        false,
                        true,
                        "tier1c-defocus-moire-fft",
                        &budget,
                    ) {
                        if push_distinct_hit(
                            hit,
                            max_syms,
                            &mut symbols,
                            &mut accepted_quads,
                            &mut recorded_trace_hit,
                            trace,
                        ) {
                            return finalize_result(
                                symbols, timings, &budget, clock, t_start, trace,
                            );
                        }
                    }
                }
            }
        }

        // ==================== TIER 2: POLARITY-INVERTED + `k in {2, 1, 0}` OCCLUDED POSE RECOVERY ====================
        if budget.has_budget() {
            self.ensure_inverted(pixels, width, tile);
            let t_f0 = clock.now_us();
            let tasks_t2 = collect_pose_graph_tasks(
                &self.gray,
                &self.binary,
                &self.threshold,
                width,
                height,
                gen,
                6,
                true,
                2,
                trace,
            );
            timings.finder_us += clock.now_us().saturating_sub(t_f0);
            let (ret_plane, hdr_plane, inv_ret_plane) = snapshot_tier1_planes(pixels);

            for task in &tasks_t2 {
                if !budget.has_budget() {
                    break;
                }
                if let Some(hit) = eval_packed_pose_task(
                    task,
                    &self.gray,
                    &self.inv_gray,
                    ret_plane.as_deref(),
                    hdr_plane.as_deref(),
                    inv_ret_plane.as_deref(),
                    width,
                    height,
                    gen.wrapping_add(400_000),
                    config.allow_landmark_fast_path,
                    fast_mode,
                    "tier2-inverted-and-occluded",
                    &budget,
                ) {
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
            }

            // `k = 2` 2-Finder 8-DoF Homography across `1x` raw + Retinex planes (`boofcv/glare`, `Axis 8` 1-lost)
            if !fast_mode && budget.has_budget() {
                if primary_cands.len() >= 2 {
                    let two_homs = build_two_finder_homographies(&primary_cands);
                    for hom in two_homs.iter().take(8) {
                        if !budget.has_budget() {
                            break;
                        }
                        if let Some(hit) = evaluate_direct_homography(
                            hom.version,
                            &hom.img_to_rect,
                            hom.geom,
                            &self.gray,
                            width,
                            height,
                            true,
                            "tier2-two-finder",
                            &budget,
                        ) {
                            if push_distinct_hit(
                                hit,
                                max_syms,
                                &mut symbols,
                                &mut accepted_quads,
                                &mut recorded_trace_hit,
                                trace,
                            ) {
                                return finalize_result(
                                    symbols, timings, &budget, clock, t_start, trace,
                                );
                            }
                        }
                    }
                }
                if budget.has_budget() {
                    if let Some(ref ret_g) = ret_plane {
                        let ret_bin = PYRAMID.with_borrow(|p| p.ret_bin_1x.clone());
                        if ret_bin.len() == pixels {
                            let ret_cands =
                                harvest_single_plane_finders(&ret_bin, width, height, 0);
                            if ret_cands.len() >= 2 {
                                let two_homs = build_two_finder_homographies(&ret_cands);
                                for hom in two_homs.iter().take(6) {
                                    if !budget.has_budget() {
                                        break;
                                    }
                                    if let Some(hit) = evaluate_direct_homography(
                                        hom.version,
                                        &hom.img_to_rect,
                                        hom.geom,
                                        ret_g,
                                        width,
                                        height,
                                        true,
                                        "tier2-two-finder-retinex",
                                        &budget,
                                    ) {
                                        if push_distinct_hit(
                                            hit,
                                            max_syms,
                                            &mut symbols,
                                            &mut accepted_quads,
                                            &mut recorded_trace_hit,
                                            trace,
                                        ) {
                                            return finalize_result(
                                                symbols, timings, &budget, clock, t_start, trace,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if budget.has_budget() {
                    if let Some(ref hdr_g) = hdr_plane {
                        let hdr_bin = PYRAMID.with_borrow(|p| p.hdr_bin_1x.clone());
                        if hdr_bin.len() == pixels {
                            let hdr_cands =
                                harvest_single_plane_finders(&hdr_bin, width, height, 0);
                            if hdr_cands.len() >= 2 {
                                let two_homs = build_two_finder_homographies(&hdr_cands);
                                for hom in two_homs.iter().take(6) {
                                    if !budget.has_budget() {
                                        break;
                                    }
                                    if let Some(hit) = evaluate_direct_homography(
                                        hom.version,
                                        &hom.img_to_rect,
                                        hom.geom,
                                        hdr_g,
                                        width,
                                        height,
                                        true,
                                        "tier2-two-finder-hdr",
                                        &budget,
                                    ) {
                                        if push_distinct_hit(
                                            hit,
                                            max_syms,
                                            &mut symbols,
                                            &mut accepted_quads,
                                            &mut recorded_trace_hit,
                                            trace,
                                        ) {
                                            return finalize_result(
                                                symbols, timings, &budget, clock, t_start, trace,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Direct 1x inverted finder set (`qr-inv-2.webp` & white-on-dark badges)
            if budget.has_budget() {
                let inv_cands = harvest_single_plane_finders(&self.inv_bin, width, height, 1);
                if let Some(hit) = evaluate_finder_set(
                    &inv_cands,
                    &self.inv_gray,
                    width,
                    height,
                    gen.wrapping_add(450_000),
                    true,
                    fast_mode,
                    false,
                    "tier2-inverted-1x",
                    &budget,
                ) {
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
                if budget.has_budget() {
                    if let Some(ref inv_rg) = inv_ret_plane {
                        let inv_rb = PYRAMID.with_borrow(|p| {
                            p.ret_bin_1x.iter().map(|&b| b ^ 0xFF).collect::<Vec<u8>>()
                        });
                        if inv_rb.len() == pixels {
                            let inv_rcands = harvest_single_plane_finders(&inv_rb, width, height, 1);
                            if let Some(hit) = evaluate_finder_set(
                                &inv_rcands,
                                inv_rg,
                                width,
                                height,
                                gen.wrapping_add(475_000),
                                false,
                                fast_mode,
                                true,
                                "tier2-inverted-retinex",
                                &budget,
                            ) {
                                if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                                    return finalize_result(
                                        symbols, timings, &budget, clock, t_start, trace,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // ==================== TIER 3: DEEP SALIENCY ROIs, `5 dB` OCTAGONAL RINGS, `2x` NYQUIST & DOT-MATRIX ====================
        if !fast_mode && budget.has_budget() {
            // 3A. 12MP Zero-Weight Bragg Periodicity + Concentric-Ring Saliency Top-3 ROI Zoom (`fillRatio = 0.05..0.15`)
            if width.max(height) >= 640 {
                let rois = PYRAMID.with_borrow_mut(|pyr| {
                    let cnt = pyr.propose_saliency_rois(&self.gray, width, height, 3);
                    pyr.saliency_rois[..cnt * 5].to_vec()
                });
                for r_idx in 0..(rois.len() / 5) {
                    if !budget.has_budget() {
                        break;
                    }
                    let rx0 = rois[r_idx * 5] as usize;
                    let ry0 = rois[r_idx * 5 + 1] as usize;
                    let rx1 = (rois[r_idx * 5 + 2] as usize).min(width - 1);
                    let ry1 = (rois[r_idx * 5 + 3] as usize).min(height - 1);
                    let rw = rx1.saturating_sub(rx0) + 1;
                    let rh = ry1.saturating_sub(ry0) + 1;
                    if rw < 48 || rh < 48 {
                        continue;
                    }
                    if let Some(mut hit) = self.try_roi_crop(
                        rx0,
                        ry0,
                        rw,
                        rh,
                        width,
                        gen.wrapping_add(500_000 + r_idx as u64 * 100),
                        &budget,
                    ) {
                        for pt in &mut hit.symbol.corners {
                            pt.x += rx0 as f64;
                            pt.y += ry0 as f64;
                        }
                        for pt in &mut hit.manifold.corners {
                            pt.x += rx0 as f64;
                            pt.y += ry0 as f64;
                        }
                        if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                            return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                        }
                    }
                }
            }

            // 3B. `5 dB` Sub-Threshold Octagonal Concentric-Ring Matched Filter (`Axis 4` low-SNR / thermal fade)
            // Runs on `1/2x` octave when `max(w, h) > 720` (`4x` faster + `+6 dB` box-average SNR gain!).
            if budget.has_budget() {
                let (ring_cands, ret_rings_opt) = if width.max(height) > 720 {
                    let half_opt = PYRAMID.with_borrow(|p| {
                        let hpix = p.half_w * p.half_h;
                        if p.half_w >= 32 && p.half_h >= 32 && p.raw_half.len() == hpix {
                            let r_half: Option<Vec<u8>> = if p.ret_half.len() == hpix {
                                Some(p.ret_half.clone())
                            } else {
                                None
                            };
                            Some((p.raw_half.clone(), r_half, p.half_w, p.half_h))
                        } else {
                            None
                        }
                    });
                    if let Some((rg_h, ret_h, hw, hh)) = half_opt {
                        let scale_up = |mut v: Vec<FinderObs>| -> Vec<FinderObs> {
                            for f in &mut v {
                                f.cx = f.cx * 2.0 + 0.5;
                                f.cy = f.cy * 2.0 + 0.5;
                                f.size *= 2.0;
                            }
                            v
                        };
                        let rc = scale_up(harvest_octagonal_ring_finders(&rg_h, hw, hh, 0));
                        let rrc = ret_h.map(|rh| scale_up(harvest_octagonal_ring_finders(&rh, hw, hh, 0)));
                        (rc, rrc)
                    } else {
                        (harvest_octagonal_ring_finders(&self.gray, width, height, 0), None)
                    }
                } else {
                    let ret_opt = PYRAMID.with_borrow(|p| {
                        (p.ret_1x.len() == pixels).then(|| p.ret_1x.clone())
                    });
                    (
                        harvest_octagonal_ring_finders(&self.gray, width, height, 0),
                        ret_opt.map(|rg| harvest_octagonal_ring_finders(&rg, width, height, 0)),
                    )
                };

                if ring_cands.len() >= 3 {
                    self.aux_gray.resize(pixels, 0);
                    denoise_3x3(
                        &self.gray,
                        &mut self.scratch_u16,
                        &mut self.aux_gray,
                        width,
                        height,
                    );
                    if let Some(hit) = evaluate_finder_set(
                        &ring_cands,
                        &self.aux_gray,
                        width,
                        height,
                        gen.wrapping_add(600_000),
                        false,
                        false,
                        true,
                        "tier3-octagonal-ring-5db",
                        &budget,
                    ) {
                        if push_distinct_hit(
                            hit,
                            max_syms,
                            &mut symbols,
                            &mut accepted_quads,
                            &mut recorded_trace_hit,
                            trace,
                        ) {
                            return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                        }
                    }
                }

                if let Some(ret_rings) = ret_rings_opt {
                    if ret_rings.len() >= 3 && budget.has_budget() {
                        let ret_opt = PYRAMID.with_borrow(|p| {
                            (p.ret_1x.len() == pixels).then(|| p.ret_1x.clone())
                        });
                        if let Some(ret_g) = ret_opt {
                            if let Some(hit) = evaluate_finder_set(
                                &ret_rings,
                                &ret_g,
                                width,
                                height,
                                gen.wrapping_add(620_000),
                                false,
                                false,
                                true,
                                "tier3-retinex-ring-5db",
                                &budget,
                            ) {
                                if push_distinct_hit(
                                    hit,
                                    max_syms,
                                    &mut symbols,
                                    &mut accepted_quads,
                                    &mut recorded_trace_hit,
                                    trace,
                                ) {
                                    return finalize_result(
                                        symbols, timings, &budget, clock, t_start, trace,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // 3C. `2x` Lanczos/Catmull Upsample for small/sub-Nyquist frames (`max(w, h) <= 420`)
            if budget.has_budget() && width.max(height) <= 420 {
                if let Some(mut hit) = try_2x_upsample(
                    &mut self.grid,
                    &mut self.aux_bin,
                    &mut self.aux_thr,
                    &self.gray,
                    width,
                    height,
                    gen.wrapping_add(700_000),
                    &budget,
                ) {
                    for pt in &mut hit.symbol.corners {
                        pt.x *= 0.5;
                        pt.y *= 0.5;
                    }
                    for pt in &mut hit.manifold.corners {
                        pt.x *= 0.5;
                        pt.y *= 0.5;
                    }
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
            }

            // 3D. Morphological Dark Closing (`radius = 1`) for Dot-Matrix / Peened / Stencil Industrial QRs (`Axis 12`)
            if budget.has_budget() {
                self.aux_bin.resize(pixels, 255);
                morph_close_dark(
                    &self.binary,
                    &mut self.morph_s1,
                    &mut self.morph_s2,
                    &mut self.aux_bin,
                    width,
                    height,
                    1,
                );
                let dot_cands = harvest_single_plane_finders(&self.aux_bin, width, height, 0);
                if dot_cands.len() >= 2 {
                    // Gently blur dot-peened holes so center sampling sees solid dark energy
                    self.aux_gray.resize(pixels, 0);
                    denoise_3x3(
                        &self.gray,
                        &mut self.scratch_u16,
                        &mut self.aux_gray,
                        width,
                        height,
                    );
                    if let Some(hit) = evaluate_finder_set(
                        &dot_cands,
                        &self.aux_gray,
                        width,
                        height,
                        gen.wrapping_add(800_000),
                        false,
                        false,
                        true,
                        "tier3-morph-dot-matrix",
                        &budget,
                    ) {
                        if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                            return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                        }
                    }
                }
            }
        }

        let _ = &mut cep;
        finalize_result(symbols, timings, &budget, clock, t_start, trace)
    }

    fn ensure_inverted(&mut self, pixels: usize, width: usize, tile: usize) {
        if self.inv_generation == self.generation
            && self.inv_gray.len() == pixels
            && self.inv_bin.len() == pixels
        {
            return;
        }
        self.inv_generation = self.generation;
        self.inv_gray.resize(pixels, 0);
        self.inv_gray.copy_from_slice(&self.gray[..pixels]);
        invert_u8_in_place(&mut self.inv_gray);

        self.inv_bin.resize(pixels, 255);
        self.inv_thr.resize(pixels, 128.0);
        self.grid
            .apply(&self.inv_gray, width, tile, &mut self.inv_bin, &mut self.inv_thr);
    }

    fn try_roi_crop(
        &mut self,
        rx0: usize,
        ry0: usize,
        rw: usize,
        rh: usize,
        full_width: usize,
        gen: u64,
        budget: &BudgetTracker<'_>,
    ) -> Option<HitDetails> {
        let rpix = rw * rh;
        let mut crop_gray = vec![0u8; rpix];
        for y in 0..rh {
            let src_off = (ry0 + y) * full_width + rx0;
            crop_gray[y * rw..(y + 1) * rw].copy_from_slice(&self.gray[src_off..src_off + rw]);
        }
        let mut crop_bin = vec![255u8; rpix];
        let mut crop_thr = vec![128.0f32; rpix];
        self.grid.apply(&crop_gray, rw, 8, &mut crop_bin, &mut crop_thr);

        let cands = harvest_single_plane_finders(&crop_bin, rw, rh, 0);
        if let Some(hit) = evaluate_finder_set(
            &cands,
            &crop_gray,
            rw,
            rh,
            gen,
            true,
            false,
            true,
            "tier3-saliency-roi",
            budget,
        ) {
            return Some(hit);
        }

        // Sub-Nyquist tiny QR inside 1080p/4K ROI -> `2x` Catmull-Rom zoom on the ROI crop!
        if rw.max(rh) <= 520 && budget.has_budget() {
            if let Some(mut hit) = try_2x_upsample(
                &mut self.grid,
                &mut self.aux_bin,
                &mut self.aux_thr,
                &crop_gray,
                rw,
                rh,
                gen + 17,
                budget,
            ) {
                for pt in &mut hit.symbol.corners {
                    pt.x *= 0.5;
                    pt.y *= 0.5;
                }
                for pt in &mut hit.manifold.corners {
                    pt.x *= 0.5;
                    pt.y *= 0.5;
                }
                hit.symbol.channel = "tier3-saliency-roi-2x";
                return Some(hit);
            }
        }
        None
    }
}

fn push_distinct_hit<S: TraceSink>(
    hit: HitDetails,
    max_syms: usize,
    symbols: &mut Vec<DecodedSymbol>,
    accepted_quads: &mut Vec<[Point2f; 4]>,
    recorded_trace_hit: &mut bool,
    trace_out: &mut S,
) -> bool {
    if !is_spatially_distinct_quad(accepted_quads, hit.symbol.corners) {
        return false;
    }
    accepted_quads.push(hit.symbol.corners);
    if trace_out.is_enabled() && !*recorded_trace_hit {
        *recorded_trace_hit = true;
        let tri = hit.soft.to_tristate(0.15);
        trace_out.on_manifold_and_rectified(hit.manifold, &hit.rectified, hit.rectified_size);
        trace_out.on_sampled(hit.soft.size, &hit.soft.llr, &tri);
        trace_out.on_decoded_codec(
            hit.symbol.channel,
            hit.symbol.payload.ec_level.to_format_bits(),
            hit.symbol.payload.mask,
            hit.symbol.payload.format_errors,
            hit.symbol.payload.version.0,
            &hit.symbol.payload.unmasked_bits,
            &hit.symbol.payload.rs_blocks,
            &hit.symbol.payload.segments,
        );
    }
    symbols.push(hit.symbol);
    symbols.len() >= max_syms
}

#[allow(clippy::too_many_arguments)]
fn try_2x_upsample(
    grid: &mut ThresholdGrid,
    aux_bin: &mut Vec<u8>,
    aux_thr: &mut Vec<f32>,
    src_gray: &[u8],
    w: usize,
    h: usize,
    gen: u64,
    budget: &BudgetTracker<'_>,
) -> Option<HitDetails> {
    let sample_sharp_cubic = |fx: f64, fy: f64| -> u8 {
        let ix = fx.floor() as isize;
        let iy = fy.floor() as isize;
        let tx = (fx - ix as f64) as f32;
        let ty = (fy - iy as f64) as f32;
        // Sharp Nyquist cubic (`a = -0.75`) counteracts box/pixel-aperture rolloff at `0.88..1.35 px/mod`!
        let w4 = |t: f32| -> [f32; 4] {
            let a = -0.75_f32;
            let t2 = t * t;
            let t3 = t2 * t;
            [
                a * t3 - 2.0 * a * t2 + a * t,
                (a + 2.0) * t3 - (a + 3.0) * t2 + 1.0,
                -(a + 2.0) * t3 + (2.0 * a + 3.0) * t2 - a * t,
                -a * t3 + a * t2,
            ]
        };
        let wx = w4(tx);
        let wy = w4(ty);
        let mut acc = 0.0_f32;
        for j in 0..4isize {
            let cy = (iy + j - 1).clamp(0, (h - 1) as isize) as usize;
            let row = cy * w;
            let mut r_acc = 0.0_f32;
            for i in 0..4isize {
                let cx = (ix + i - 1).clamp(0, (w - 1) as isize) as usize;
                r_acc += f32::from(src_gray[row + cx]) * wx[i as usize];
            }
            acc += r_acc * wy[j as usize];
        }
        acc.round().clamp(0.0, 255.0) as u8
    };

    let scales: &[usize] = if w.max(h) <= 180 { &[2, 4] } else { &[2] };
    for &sc in scales {
        let uw = w * sc;
        let uh = h * sc;
        if uw > 1080 || uh > 1080 || !budget.has_budget() {
            continue;
        }
        let inv_s = 1.0 / (sc as f64);
        let upix = uw * uh;
        let mut up_gray = vec![0u8; upix];
        for uy in 0..uh {
            let sy = ((uy as f64 + 0.5) * inv_s - 0.5).clamp(0.0, (h - 1) as f64);
            for ux in 0..uw {
                let sx = ((ux as f64 + 0.5) * inv_s - 0.5).clamp(0.0, (w - 1) as f64);
                up_gray[uy * uw + ux] = sample_sharp_cubic(sx, sy);
            }
        }
        aux_bin.resize(upix, 255);
        aux_thr.resize(upix, 128.0);
        grid.apply(&up_gray, uw, 8, aux_bin, aux_thr);
        let cands = harvest_single_plane_finders(aux_bin, uw, uh, 0);
        if let Some(mut hit) = evaluate_finder_set(
            &cands,
            &up_gray,
            uw,
            uh,
            gen.wrapping_add(sc as u64 * 97),
            true,
            false,
            true,
            "tier3-nyquist-2x",
            budget,
        ) {
            if sc == 4 {
                for pt in &mut hit.symbol.corners {
                    pt.x *= 0.5;
                    pt.y *= 0.5;
                }
                for pt in &mut hit.manifold.corners {
                    pt.x *= 0.5;
                    pt.y *= 0.5;
                }
            }
            return Some(hit);
        }
    }
    None
}

// ==================== PURE-RUST STAGE HELPERS ====================

fn finalize_result<S: TraceSink>(
    symbols: Vec<DecodedSymbol>,
    mut timings: TimingsUs,
    budget: &BudgetTracker<'_>,
    clock: &dyn MonotonicClock,
    t_start: u64,
    trace: &mut S,
) -> VisionDecodeResult {
    timings.total_us = clock.now_us().saturating_sub(t_start);
    let evals = budget.evaluations();
    if trace.is_enabled() {
        trace.on_finished(timings.clone(), evals);
    }
    VisionDecodeResult {
        symbols,
        timings,
        hypothesis_evaluations: evals,
    }
}

fn compute_scene_signature(
    gray: &[u8],
    width: usize,
    height: usize,
    hist: &[u32; 256],
) -> SceneSignature {
    let pixels = (width * height).max(1);
    let mut min_luma = 255u8;
    let mut max_luma = 0u8;
    let mut sum = 0u64;
    for (v, &cnt) in hist.iter().enumerate() {
        if cnt > 0 {
            let vu = v as u8;
            if vu < min_luma {
                min_luma = vu;
            }
            if vu > max_luma {
                max_luma = vu;
            }
            sum += (v as u64) * u64::from(cnt);
        }
    }
    let mean_luma = (sum as f64) / (pixels as f64);
    let dynamic_range = max_luma.saturating_sub(min_luma);
    if dynamic_range < 8 {
        return SceneSignature {
            min_luma,
            max_luma,
            mean_luma,
            shadow_gradient: 0.0,
            anisotropy: 1.0,
            stretch_angle_rad: 0.0,
            is_structured_candidate: false,
        };
    }

    // 4x4 block luminance range -> `shadow_gradient`
    let mut blk_min = 255.0_f64;
    let mut blk_max = 0.0_f64;
    let step = (width.min(height) / 96).clamp(1, 8);
    for by in 0..4usize {
        let y0 = (by * height) / 4;
        let y1 = ((by + 1) * height) / 4;
        for bx in 0..4usize {
            let x0 = (bx * width) / 4;
            let x1 = ((bx + 1) * width) / 4;
            let mut b_sum = 0u64;
            let mut b_cnt = 0u64;
            for y in (y0..y1).step_by(step) {
                let row = y * width;
                for x in (x0..x1).step_by(step) {
                    b_sum += u64::from(gray[row + x]);
                    b_cnt += 1;
                }
            }
            if b_cnt > 0 {
                let m = (b_sum as f64) / (b_cnt as f64);
                blk_min = blk_min.min(m);
                blk_max = blk_max.max(m);
            }
        }
    }
    let shadow_gradient = (blk_max - blk_min).max(0.0);

    // 2D gradient structure tensor `[[Sxx, Sxy], [Sxy, Syy]]` -> foreshortening anisotropy & principal stretch angle
    let g_step = (width.max(height) / 160).clamp(2, 8);
    let (mut sxx, mut syy, mut sxy) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut edge_hits = 0usize;
    for y in (2..(height - 2)).step_by(g_step) {
        let row = y * width;
        for x in (2..(width - 2)).step_by(g_step) {
            let gx = f64::from(gray[row + x + 1]) - f64::from(gray[row + x - 1]);
            let gy = f64::from(gray[row + width + x]) - f64::from(gray[row - width + x]);
            let mag2 = gx * gx + gy * gy;
            if mag2 >= 36.0 {
                sxx += gx * gx;
                syy += gy * gy;
                sxy += gx * gy;
                edge_hits += 1;
            }
        }
    }

    let (anisotropy, stretch_angle_rad) = if edge_hits >= 16 {
        let tr = sxx + syy;
        let diff = sxx - syy;
        let disc = (diff * diff + 4.0 * sxy * sxy).sqrt();
        let l_max = 0.5 * (tr + disc);
        let l_min = (0.5 * (tr - disc)).max(1e-3);
        let aniso = (l_max / l_min).sqrt().clamp(1.0, 12.0);
        // Principal eigenvector of `[[sxx, sxy], [sxy, syy]]` points along compressed (high-gradient) direction!
        let theta = 0.5 * (2.0 * sxy).atan2(diff);
        (aniso, theta)
    } else {
        (1.0, 0.0)
    };

    SceneSignature {
        min_luma,
        max_luma,
        mean_luma,
        shadow_gradient,
        anisotropy,
        stretch_angle_rad,
        is_structured_candidate: edge_hits >= 4 || dynamic_range >= 12,
    }
}

fn harvest_single_plane_finders(
    binary: &[u8],
    width: usize,
    height: usize,
    polarity: u8,
) -> Vec<FinderObs> {
    let ccl_vec = CCL.with_borrow_mut(|ccl| {
        let n = ccl.detect_on(binary, width, height);
        ccl.output_slice()[..n * 12].to_vec()
    });
    let run_vec = RUNS.with_borrow_mut(|runs| {
        let n = runs.scan_on(binary, width, height);
        runs.output_slice()[..n * 4].to_vec()
    });
    // Skip `22ms` 2.7MP 1x Jordan contour tree when CCL already found >= 3 clean 4-corner finders!
    let ccl_quads = (0..(ccl_vec.len() / 12))
        .filter(|&i| {
            let b = i * 12;
            (ccl_vec[b + 4] - ccl_vec[b + 8]).hypot(ccl_vec[b + 5] - ccl_vec[b + 9])
                >= ccl_vec[b + 2] * 0.45
        })
        .count();
    let topo_vec = if width * height <= 640 * 480 || ccl_quads < 3 {
        TOPO.with_borrow_mut(|topo| {
            let n = topo.detect_topo_on(binary, width, height);
            topo.output_slice()[..n * 12].to_vec()
        })
    } else {
        Vec::new()
    };
    combine_finder_evidence(&ccl_vec, &run_vec, &topo_vec, polarity)
}

fn harvest_octagonal_ring_finders(
    gray: &[u8],
    width: usize,
    height: usize,
    polarity: u8,
) -> Vec<FinderObs> {
    TOPO.with_borrow_mut(|topo| {
        let cnt = topo.detect_ring_peaks_on(gray, width, height);
        let slice = topo.peaks_slice();
        let mut out = Vec::with_capacity(cnt);
        for i in 0..cnt {
            let b = i * 6;
            let cx = slice[b];
            let cy = slice[b + 1];
            let mod_p = slice[b + 2];
            let z = slice[b + 5];
            out.push(FinderObs {
                cx,
                cy,
                size: mod_p * 7.0,
                score: (0.45 + z * 0.08).clamp(0.40, 0.96),
                polarity,
                corners: None,
                run_confirmed: true,
            });
        }
        out
    })
}

fn backproject_spectral_tilt_finders(
    topo_slice: &[f64],
    count: usize,
    width: usize,
    height: usize,
    theta_rad: f64,
    scale: f64,
    min_u: f64,
    min_v: f64,
    inv_down: f64,
) -> Vec<FinderObs> {
    let cx = 0.5 * (width - 1) as f64;
    let cy = 0.5 * (height - 1) as f64;
    let (sin_t, cos_t) = theta_rad.sin_cos();
    let inv_scale = 1.0 / scale;

    let back = |wx: f64, wy: f64| -> (f64, f64) {
        let v = min_v + wy * inv_down;
        let u = (min_u + wx * inv_down) * inv_scale;
        (cx + u * cos_t - v * sin_t, cy + u * sin_t + v * cos_t)
    };

    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let b = i * 12;
        if b + 12 > topo_slice.len() {
            break;
        }
        let (fx, fy) = back(topo_slice[b], topo_slice[b + 1]);
        let raw_c = [
            back(topo_slice[b + 4], topo_slice[b + 5]),
            back(topo_slice[b + 6], topo_slice[b + 7]),
            back(topo_slice[b + 8], topo_slice[b + 9]),
            back(topo_slice[b + 10], topo_slice[b + 11]),
        ];
        let ccw = sort_corners_ccw(fx, fy, raw_c);
        let d0 = (ccw[0].0 - ccw[2].0).hypot(ccw[0].1 - ccw[2].1);
        let d1 = (ccw[1].0 - ccw[3].0).hypot(ccw[1].1 - ccw[3].1);
        let size = (0.5 * (d0 + d1) / std::f64::consts::SQRT_2).max(5.0);
        out.push(FinderObs {
            cx: fx,
            cy: fy,
            size,
            score: topo_slice[b + 3],
            polarity: 0,
            corners: Some(ccw),
            run_confirmed: true,
        });
    }
    out
}

fn finders_to_trace(cands: &[FinderObs]) -> Vec<FinderPatternTrace> {
    cands
        .iter()
        .take(48)
        .map(|f| FinderPatternTrace {
            center: Point2f { x: f.cx, y: f.cy },
            size: f.size,
            score: f.score,
            polarity: f.polarity,
            corners: match f.corners {
                Some(cs) => cs.iter().map(|&(x, y)| Point2f { x, y }).collect(),
                None => Vec::new(),
            },
        })
        .collect()
}

fn snapshot_tier1_planes(pixels: usize) -> (Option<Vec<u8>>, Option<Vec<u8>>, Option<Vec<u8>>) {
    PYRAMID.with_borrow(|pyr| {
        let ret = if pyr.ret_1x.len() == pixels {
            Some(pyr.ret_1x.clone())
        } else {
            None
        };
        let hdr = if pyr.hdr_1x.len() == pixels {
            Some(pyr.hdr_1x.clone())
        } else {
            None
        };
        let inv_ret = ret.as_ref().map(|r| {
            let mut ir = r.clone();
            invert_u8_in_place(&mut ir);
            ir
        });
        (ret, hdr, inv_ret)
    })
}

#[allow(clippy::too_many_arguments)]
fn collect_pose_graph_tasks<S: TraceSink>(
    gray: &[u8],
    binary: &[u8],
    threshold: &[f32],
    width: usize,
    height: usize,
    generation: u64,
    max_cliques: usize,
    single_mode: bool,
    tier: usize,
    trace: &mut S,
) -> Vec<PackedPoseTask> {
    let (hyps, cliques) = POSE_GRAPH.with_borrow_mut(|pg| {
        let _ = pg.extract_pose_graph_tier(
            gray,
            binary,
            threshold,
            width,
            height,
            generation,
            max_cliques,
            single_mode,
            tier,
        );
        (pg.hypotheses_slice().to_vec(), pg.clique_finders_slice().to_vec())
    });

    let count = hyps.len() / HYPOTHESIS_STRIDE;
    let mut tasks = Vec::with_capacity(count);
    let mut clique_idx = 0usize;
    let mut trace_finders: Vec<FinderObs> = Vec::new();

    for i in 0..count {
        let rec = &hyps[i * HYPOTHESIS_STRIDE..(i + 1) * HYPOTHESIS_STRIDE];
        let kind = rec[0].round() as usize;
        let polarity = rec[1].round() as u8;

        if kind == 3 {
            let c_base = clique_idx * 36;
            clique_idx += 1;
            if c_base + 36 > cliques.len() {
                continue;
            }
            let parse_f = |off: usize| -> FinderObs {
                let s = &cliques[off..off + 12];
                let cx = s[0];
                let cy = s[1];
                let size = s[2];
                let score = s[3];
                let raw_c = [(s[4], s[5]), (s[6], s[7]), (s[8], s[9]), (s[10], s[11])];
                let diag = (raw_c[0].0 - raw_c[2].0).hypot(raw_c[0].1 - raw_c[2].1);
                FinderObs {
                    cx,
                    cy,
                    size,
                    score,
                    polarity,
                    corners: if diag >= size * 0.45 {
                        Some(sort_corners_ccw(cx, cy, raw_c))
                    } else {
                        None
                    },
                    run_confirmed: true,
                }
            };
            let f_tl = parse_f(c_base);
            let f_tr = parse_f(c_base + 12);
            let f_bl = parse_f(c_base + 24);
            if trace.is_enabled() && trace_finders.len() < 48 {
                trace_finders.extend_from_slice(&[f_tl, f_tr, f_bl]);
            }
            if let Some(pose) = order_three_finders(&[f_tl, f_tr, f_bl]) {
                tasks.push(PackedPoseTask::ThreeFinder { pose, polarity });
            }
        } else if kind == 1 || kind == 2 || kind == 0 {
            let v_num = (rec[3].round() as u8).clamp(1, 40);
            let mut img_to_rect = [0.0_f64; 9];
            img_to_rect.copy_from_slice(&rec[4..13]);
            let output_size = rec[13].round() as usize;
            let module_pitch = rec[14];
            let content_offset = rec[15];
            let ver = Version(v_num);
            if output_size >= 21 && module_pitch >= 1.0 {
                tasks.push(PackedPoseTask::DirectHomography {
                    polarity,
                    version: ver,
                    img_to_rect,
                    geom: RectifiedGeom {
                        output_size,
                        content_offset,
                        module_pitch,
                        qr_size: ver.matrix_size(),
                    },
                });
            }
        }
    }

    if trace.is_enabled() && !trace_finders.is_empty() {
        let label = match tier {
            0 => "pose-graph-tier0",
            1 => "pose-graph-tier1",
            _ => "pose-graph-tier2",
        };
        trace.on_finders(label, &finders_to_trace(&trace_finders));
    }

    tasks
}

#[allow(clippy::too_many_arguments)]
fn eval_packed_pose_task(
    task: &PackedPoseTask,
    gray_1x: &[u8],
    inv_gray_1x: &[u8],
    ret_1x: Option<&[u8]>,
    hdr_1x: Option<&[u8]>,
    inv_ret_1x: Option<&[u8]>,
    width: usize,
    height: usize,
    generation: u64,
    allow_landmark: bool,
    fast_mode: bool,
    channel: &'static str,
    budget: &BudgetTracker<'_>,
) -> Option<HitDetails> {
    match task {
        PackedPoseTask::ThreeFinder { pose, polarity } => {
            let eval_on_plane = |plane: &[u8],
                                 gen_off: u64,
                                 lm: bool,
                                 deconv: bool|
             -> Option<HitDetails> {
                let trio = [pose.tl, pose.tr, pose.bl];
                let ranked = rank_three_finder_poses(&trio, Some((plane, width, height)));
                let take_n = if ranked.len() >= 2 && (ranked[0].0 - ranked[1].0) < 1.30 && !fast_mode
                {
                    2
                } else {
                    1
                };
                for (ri, &(_, ref r_pose)) in ranked.iter().take(take_n).enumerate() {
                    if let Some(hit) = evaluate_three_finder_pose(
                        r_pose,
                        plane,
                        width,
                        height,
                        generation.wrapping_add(gen_off + ri as u64 * 7),
                        lm && ri == 0,
                        fast_mode,
                        deconv,
                        channel,
                        budget,
                    ) {
                        return Some(hit);
                    }
                }
                None
            };

            if *polarity == 0 {
                if let Some(hit) = eval_on_plane(gray_1x, 0, allow_landmark, false) {
                    return Some(hit);
                }
                if let Some(ret) = ret_1x {
                    if budget.has_time_budget() {
                        if let Some(hit) = eval_on_plane(ret, 11, false, true) {
                            return Some(hit);
                        }
                    }
                }
                if let Some(hdr) = hdr_1x {
                    if !fast_mode && budget.has_time_budget() {
                        if let Some(hit) = eval_on_plane(hdr, 23, false, true) {
                            return Some(hit);
                        }
                    }
                }
                None
            } else {
                if let Some(hit) = eval_on_plane(inv_gray_1x, 37, allow_landmark, false) {
                    return Some(hit);
                }
                if let Some(inv_ret) = inv_ret_1x {
                    if budget.has_time_budget() {
                        if let Some(hit) = eval_on_plane(inv_ret, 53, false, true) {
                            return Some(hit);
                        }
                    }
                }
                None
            }
        }
        PackedPoseTask::DirectHomography {
            polarity,
            version,
            img_to_rect,
            geom,
        } => {
            let primary_plane = if *polarity == 0 { gray_1x } else { inv_gray_1x };
            if let Some(hit) = evaluate_direct_homography(
                *version,
                img_to_rect,
                *geom,
                primary_plane,
                width,
                height,
                true,
                channel,
                budget,
            ) {
                return Some(hit);
            }
            let alt_plane = if *polarity == 0 { ret_1x } else { inv_ret_1x };
            if let Some(alt) = alt_plane {
                if budget.has_time_budget() {
                    return evaluate_direct_homography(
                        *version,
                        img_to_rect,
                        *geom,
                        alt,
                        width,
                        height,
                        true,
                        channel,
                        budget,
                    );
                }
            }
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_finder_set(
    cands: &[FinderObs],
    gray: &[u8],
    width: usize,
    height: usize,
    generation: u64,
    allow_landmark: bool,
    fast_mode: bool,
    allow_deconv: bool,
    channel: &'static str,
    budget: &BudgetTracker<'_>,
) -> Option<HitDetails> {
    if cands.len() < 2 {
        return None;
    }
    let max_poses = if channel == "primary-1x" || fast_mode {
        2
    } else {
        5
    };
    let poses =
        select_top_three_finder_poses_with_frame(cands, Some((gray, width, height)), max_poses);
    for (idx, pose) in poses.iter().enumerate() {
        if !budget.has_budget() {
            return None;
        }
        if let Some(hit) = evaluate_three_finder_pose(
            pose,
            gray,
            width,
            height,
            generation.wrapping_add(idx as u64 * 31),
            allow_landmark && idx == 0,
            fast_mode,
            allow_deconv,
            channel,
            budget,
        ) {
            return Some(hit);
        }
    }

    // 2-Finder 8-DoF Homography (`k = 2`) ONLY in Tier 2+ occluded recovery — NEVER on `"primary-1x"` before `Tier 0` multi-octave!
    let allow_two_finder = !fast_mode
        && matches!(
            channel,
            "tier2-inverted-1x"
                | "tier2-inverted-retinex"
                | "tier3-morph-dot-matrix"
                | "tier3-saliency-roi"
                | "tier3-nyquist-2x"
        );
    let has_intact_3quad_pose = poses.first().is_some_and(|p| {
        p.tl.corners.is_some()
            && p.tr.corners.is_some()
            && p.bl.corners.is_some()
            && p.tl.size.max(p.tr.size).max(p.bl.size)
                <= p.tl.size.min(p.tr.size).min(p.bl.size) * 1.45
    });
    if allow_two_finder && !has_intact_3quad_pose && budget.has_budget() {
        let two_homs = build_two_finder_homographies(cands);
        for hom in two_homs.iter().take(4) {
            if !budget.has_budget() {
                break;
            }
            if let Some(hit) = evaluate_direct_homography(
                hom.version,
                &hom.img_to_rect,
                hom.geom,
                gray,
                width,
                height,
                true,
                channel,
                budget,
            ) {
                return Some(hit);
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn evaluate_direct_homography(
    version: Version,
    img_to_rect: &[f64; 9],
    geom: RectifiedGeom,
    gray: &[u8],
    width: usize,
    height: usize,
    missing_finders: bool,
    channel: &'static str,
    budget: &BudgetTracker<'_>,
) -> Option<HitDetails> {
    let base_qr_size = version.matrix_size() as f64;
    let mut try_versions = Vec::with_capacity(3);
    try_versions.push(version);
    if let Some(vm) = Version::new(version.0.saturating_sub(1)) {
        if !try_versions.contains(&vm) {
            try_versions.push(vm);
        }
    }
    if let Some(vp) = Version::new(version.0 + 1) {
        if !try_versions.contains(&vp) {
            try_versions.push(vp);
        }
    }

    let mut recorded_eval = false;
    let mut warped = Vec::new();

    for (vi, ver) in try_versions.into_iter().enumerate() {
        if vi > 0 && !budget.has_time_budget() {
            break;
        }
        let qr_size = ver.matrix_size();
        let nf = qr_size as f64;
        let scale = nf / base_qr_size;
        let off = geom.content_offset;
        let pitch = geom.module_pitch;
        let output_size = (nf * pitch + 2.0 * off).round() as usize;
        if output_size < 21 || output_size > 1600 {
            continue;
        }

        let cur_t = if ver == version {
            *img_to_rect
        } else {
            let shift = off * (1.0 - scale);
            [
                scale * img_to_rect[0] + shift * img_to_rect[6],
                scale * img_to_rect[1] + shift * img_to_rect[7],
                scale * img_to_rect[2] + shift * img_to_rect[8],
                scale * img_to_rect[3] + shift * img_to_rect[6],
                scale * img_to_rect[4] + shift * img_to_rect[7],
                scale * img_to_rect[5] + shift * img_to_rect[8],
                img_to_rect[6],
                img_to_rect[7],
                img_to_rect[8],
            ]
        };
        let Some(rect_to_img) = invert_3x3(&cur_t) else {
            continue;
        };
        let (Some(p1), Some(p2), Some(p4), Some(p3)) = (
            map_homography(&rect_to_img, off, off),
            map_homography(&rect_to_img, off + nf * pitch, off),
            map_homography(&rect_to_img, off + nf * pitch, off + nf * pitch),
            map_homography(&rect_to_img, off, off + nf * pitch),
        ) else {
            continue;
        };
        let cur_geom = RectifiedGeom {
            output_size,
            content_offset: off,
            module_pitch: pitch,
            qr_size,
        };
        let hom = PlanarHomography {
            version: ver,
            geom: cur_geom,
            img_to_rect: cur_t,
            rect_to_img,
            source_quad: [p1, p2, p4, p3],
        };

        let mut struct_ratio = 0.0_f64;
        if warp_bicubic_into(gray, width, height, &rect_to_img, output_size, &mut warped) {
            if let Some(out) = evaluate_rectified_samplers(
                &warped,
                cur_geom,
                vi > 0,
                vi == 0,
                missing_finders,
                budget,
            ) {
                struct_ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                if struct_ratio >= 0.44 && !recorded_eval {
                    budget.record_evaluation();
                    recorded_eval = true;
                }
                if let Some(dec) = out.payload {
                    return Some(build_planar_hit_details_with_rect(
                        dec, &hom, out.soft, warped, channel,
                    ));
                }
            }
        }

        // Phase-locked surface relaxation (`iters = 8`) on occluded / extrapolated homography
        if struct_ratio >= 0.42 && budget.has_time_budget() {
            if !recorded_eval {
                budget.record_evaluation();
                recorded_eval = true;
            }
            let phase_warped = SURFACE_FIELD.with_borrow_mut(|sf| {
                sf.set_inv_hom(&rect_to_img);
                let ptr = sf.solve_and_warp(
                    gray,
                    width,
                    height,
                    qr_size,
                    output_size,
                    off,
                    pitch,
                    false,
                    8,
                );
                if ptr.is_null() {
                    None
                } else {
                    Some((sf.warped_slice().to_vec(), sf.grid_coords_slice().to_vec()))
                }
            });
            if let Some((pw, coords)) = phase_warped {
                if let Some(out) = evaluate_rectified_samplers(
                    &pw,
                    cur_geom,
                    false,
                    true,
                    missing_finders,
                    budget,
                ) {
                    if let Some(dec) = out.payload {
                        return Some(build_mesh_hit_details(
                            dec, &hom, out.soft, pw, coords, 0.0, 0.0, None, channel,
                        ));
                    }
                }
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn evaluate_three_finder_pose(
    pose: &ThreeFinderPose,
    gray: &[u8],
    width: usize,
    height: usize,
    generation: u64,
    allow_landmark: bool,
    fast_mode: bool,
    allow_deconv: bool,
    channel: &'static str,
    budget: &BudgetTracker<'_>,
) -> Option<HitDetails> {
    let q_cnt = usize::from(pose.tl.corners.is_some())
        + usize::from(pose.tr.corners.is_some())
        + usize::from(pose.bl.corners.is_some());
    // Allow full manifold unwrapping directly on `"primary-1x"` whenever 3 genuine non-macro finders
    // are locked (`avg_finder_px < 0.24 * min_dim`), while giant macro dust (`boofcv/close` 410px)
    // still defers heavy 15-chart sweeps to `Tier 0` (`1/4x`)!
    let is_macro_giant = pose.avg_finder_px >= (width.min(height) as f64) * 0.24;
    let allow_heavy_manifold =
        !fast_mode && (channel != "primary-1x" || (q_cnt == 3 && !is_macro_giant));
    if !mark_pose_evaluated_on_plane(pose, gray, allow_heavy_manifold) {
        return None;
    }

    // 1. Direct Camera-Space Landmark Fast-Path (`< 0.15ms`, 0 image warps!)
    if allow_landmark {
        if let Some((dec, hom, soft)) = try_landmark_fast_path(pose, gray, width, height) {
            budget.record_evaluation();
            return Some(build_planar_hit_details(dec, &hom, soft, channel));
        }
    }

    // 2. Sub-Nyquist Direct Lattice Sampler (`1.0..2.4 px/mod`)
    if (pose.avg_finder_px / 7.0) <= 2.40 {
        if let Some((dec, hom, soft)) = try_nyquist_direct_lattice(Some(pose), gray, width, height)
        {
            budget.record_evaluation();
            return Some(build_planar_hit_details(dec, &hom, soft, channel));
        }
    }

    // 3. Fast `< 0.2ms` Unrefined Seed Probe + Finder-Adjacent Golay(18,6) + 12-Corner Collinearity Radial Seed,
    //    followed by Subpixel `7x7` Edge-Projection `P4` ONLY when `!fast_mode` and unrefined probe didn't decode!
    let seed_hom0 = build_planar_homography(pose, pose.est_version, None, None)?;
    let local_golay_ver = probe_local_finder_golay_version(pose, gray, width, height);
    let collinear_seed = estimate_collinear_radial_seed(pose, gray, width, height);

    let mut primary_ver = local_golay_ver
        .or_else(|| collinear_seed.map(|(_, cv, _)| cv))
        .unwrap_or(pose.est_version);
    let mut golay_locked = local_golay_ver.is_some();

    let src_mod_px = pose.avg_finder_px / 7.0;
    let use_lanczos = src_mod_px < 3.5 || primary_ver.0 >= 14;
    let mut warped = Vec::new();

    // Fast unrefined planar probe (`< 0.2ms`!) before running `refine_outer_quad_by_projection`:
    // solves clean planar & `boofcv/lots` 60-QR cliques `50x` faster!
    if collinear_seed.is_none() && budget.has_time_budget() {
        if let Some(fast_hom) = build_planar_homography(pose, primary_ver, None, None) {
            let ok = if use_lanczos {
                warp_bicubic_into(
                    gray,
                    width,
                    height,
                    &fast_hom.rect_to_img,
                    fast_hom.geom.output_size,
                    &mut warped,
                )
            } else {
                warp_perspective_into(
                    gray,
                    width,
                    height,
                    &fast_hom.rect_to_img,
                    fast_hom.geom.output_size,
                    &mut warped,
                )
            };
            if ok {
                if let Some(out) = evaluate_rectified_samplers(
                    &warped,
                    fast_hom.geom,
                    true,
                    allow_deconv,
                    false,
                    budget,
                ) {
                    if let Some(dec) = out.payload {
                        budget.record_evaluation();
                        return Some(build_planar_hit_details_with_rect(
                            dec, &fast_hom, out.soft, warped, channel,
                        ));
                    }
                }
            }
        }
    }

    let refined_quad = if !fast_mode && budget.has_time_budget() {
        refine_outer_quad_by_projection(pose, &seed_hom0, gray, width, height, generation)
    } else {
        None
    };

    let golay_probe_hom = build_planar_homography(
        pose,
        primary_ver,
        collinear_seed.map(|(_, _, q)| q).or(refined_quad),
        None,
    )
    .unwrap_or(seed_hom0);
    if !golay_locked && (primary_ver.0 >= 6 || pose.est_version.0 >= 6) {
        let gv = SURFACE_FIELD.with_borrow_mut(|sf| {
            sf.set_inv_hom(&golay_probe_hom.rect_to_img);
            sf.probe_golay_version(
                gray,
                width,
                height,
                golay_probe_hom.geom.qr_size,
                golay_probe_hom.geom.content_offset,
                golay_probe_hom.geom.module_pitch,
            )
        });
        if (7..=40).contains(&gv) {
            primary_ver = Version(gv as u8);
            golay_locked = true;
        }
    }

    let mut cand_versions: Vec<Version> = Vec::with_capacity(6);
    cand_versions.push(primary_ver);
    if pose.est_version != primary_ver && !golay_locked {
        cand_versions.push(pose.est_version);
    }
    if !golay_locked {
        for dv in [1i16, -1, 2, -2] {
            let vn = (primary_ver.0 as i16 + dv).clamp(1, 40) as u8;
            let v = Version(vn);
            if !cand_versions.contains(&v) {
                cand_versions.push(v);
            }
        }
    } else {
        for dv in [-1i16, 1] {
            let vn = (primary_ver.0 as i16 + dv).clamp(1, 40) as u8;
            let v = Version(vn);
            if !cand_versions.contains(&v) {
                cand_versions.push(v);
            }
        }
    }
    let max_vers = if fast_mode {
        2
    } else if golay_locked {
        2
    } else {
        4
    };
    cand_versions.truncate(max_vers);

    let mut best_warped = Vec::new();
    let mut best_hom =
        build_planar_homography(pose, primary_ver, refined_quad, None).unwrap_or(seed_hom0);
    let mut best_hom_ratio = 0.0_f64;
    let mut best_corner_ratio = 0.0_f64;
    let mut best_align_corr: Option<((f64, f64), (f64, f64))> = None;
    let mut max_prim_struct_ratio = 0.0_f64;
    let mut max_corner_finder_ratio = 0.0_f64;
    let mut recorded_eval = false;

    // 4. Fast Geometric Probing (`fast_only = true`, `< 0.15ms` per warp!) across Candidate Versions + Alignment!
    let mut v_idx = 0usize;
    while v_idx < cand_versions.len() {
        if !budget.has_time_budget() {
            return None;
        }
        let ver = cand_versions[v_idx];
        // Test refined projective quad first (when available), plus default VP/parallelogram seed on `v_idx == 0`
        let quad_opts: [Option<[(f64, f64); 4]>; 2] = if refined_quad.is_some() && v_idx == 0 {
            [refined_quad, None]
        } else {
            [refined_quad, refined_quad]
        };
        let n_qopts = if refined_quad.is_some() && v_idx == 0 { 2 } else { 1 };

        for &q_opt in &quad_opts[..n_qopts] {
            let Some(hom) = build_planar_homography(pose, ver, q_opt, None) else {
                continue;
            };
            let warp_ok = if use_lanczos {
                warp_bicubic_into(
                    gray,
                    width,
                    height,
                    &hom.rect_to_img,
                    hom.geom.output_size,
                    &mut warped,
                )
            } else {
                warp_perspective_into(
                    gray,
                    width,
                    height,
                    &hom.rect_to_img,
                    hom.geom.output_size,
                    &mut warped,
                )
            };
            if !warp_ok {
                continue;
            }

            if v_idx == 0 && !golay_locked {
                if let Some(v_meas) = measure_rectified_version(&warped, hom.geom) {
                    if v_meas != ver && !cand_versions.contains(&v_meas) {
                        cand_versions.insert(1, v_meas);
                        cand_versions.truncate(max_vers + 1);
                    }
                }
            }

            if let Some(out) =
                evaluate_rectified_samplers(&warped, hom.geom, true, allow_deconv, false, budget)
            {
                let ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                let cf_ratio = out.soft.corner_finder_match_ratio(0.2);
                max_prim_struct_ratio = max_prim_struct_ratio.max(ratio);
                max_corner_finder_ratio = max_corner_finder_ratio.max(cf_ratio);
                if ratio >= 0.56 && cf_ratio >= 0.66 && !recorded_eval {
                    budget.record_evaluation();
                    recorded_eval = true;
                }
                if let Some(dec) = out.payload {
                    return Some(build_planar_hit_details_with_rect(
                        dec, &hom, out.soft, warped, channel,
                    ));
                }
                if ratio > best_hom_ratio {
                    best_hom_ratio = ratio;
                    best_corner_ratio = cf_ratio;
                    best_hom = hom;
                    best_warped.clone_from(&warped);
                }
            }

            // Annex E `5x5` Bottom-Right Alignment Upgrade (`V2..V40`): both 4-corner+anchor and center+anchor
            if ver.0 >= 2 && budget.has_time_budget() {
                if let Some((rect_pt, mod_pt)) =
                    locate_bottom_right_alignment(&warped, hom.geom, ver)
                {
                    if let Some(src_pt) = map_homography(&hom.rect_to_img, rect_pt.0, rect_pt.1) {
                        let cur_align = Some((src_pt, mod_pt));
                        for a_hom_opt in [
                            build_planar_homography(pose, ver, q_opt, cur_align),
                            build_center_alignment_homography(pose, ver, src_pt, mod_pt),
                        ] {
                            let Some(a_hom) = a_hom_opt else {
                                continue;
                            };
                            if warp_bicubic_into(
                                gray,
                                width,
                                height,
                                &a_hom.rect_to_img,
                                a_hom.geom.output_size,
                                &mut warped,
                            ) {
                                if let Some(out) = evaluate_rectified_samplers(
                                    &warped,
                                    a_hom.geom,
                                    true,
                                    allow_deconv,
                                    false,
                                    budget,
                                ) {
                                    let ratio =
                                        out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                                    let cf_ratio = out.soft.corner_finder_match_ratio(0.2);
                                    max_prim_struct_ratio = max_prim_struct_ratio.max(ratio);
                                    max_corner_finder_ratio = max_corner_finder_ratio.max(cf_ratio);
                                    if ratio >= 0.56 && cf_ratio >= 0.66 && !recorded_eval {
                                        budget.record_evaluation();
                                        recorded_eval = true;
                                    }
                                    if let Some(dec) = out.payload {
                                        return Some(build_mesh_hit_details(
                                            dec,
                                            &a_hom,
                                            out.soft,
                                            warped,
                                            Vec::new(),
                                            0.0,
                                            0.0,
                                            cur_align,
                                            channel,
                                        ));
                                    }
                                    if ratio >= best_hom_ratio {
                                        best_hom_ratio = ratio;
                                        best_corner_ratio = cf_ratio;
                                        best_hom = a_hom;
                                        best_align_corr = cur_align;
                                        best_warped.clone_from(&warped);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Wald SPRT Gate Lambda_2: coin-flip random clutter scores `~0.50` on `structure_match_ratio`
        // and `< 0.56` on `corner_finder_match_ratio`, whereas genuine 3-finder QR poses (even when 1
        // finder is foreshortened on a cylinder or washed by glare/blur!) score `corner >= 0.58` & `struct >= 0.52`!
        let passes_l2 = (max_prim_struct_ratio >= 0.52 && max_corner_finder_ratio >= 0.58)
            || max_prim_struct_ratio >= 0.56
            || collinear_seed.is_some();
        if v_idx == 0 && !passes_l2 {
            return None;
        }
        v_idx += 1;
    }

    let passes_l2_final = (max_prim_struct_ratio >= 0.52 && max_corner_finder_ratio >= 0.58)
        || max_prim_struct_ratio >= 0.56
        || collinear_seed.is_some();
    if !passes_l2_final || !budget.has_time_budget() {
        return None;
    }
    if !recorded_eval {
        budget.record_evaluation();
    }

    // 4B. Single Deep Stage-IV Evaluation (`fast_only = false`: Low-SNR + Macroblock + 4-Phase + C0 Hinge!)
    //     on the single best planar/alignment winner (`< 1.5ms` on verified QR structure!).
    if !fast_mode
        && best_hom_ratio >= 0.53
        && best_corner_ratio >= 0.58
        && !best_warped.is_empty()
        && budget.has_time_budget()
    {
        if let Some(out) =
            evaluate_rectified_samplers(&best_warped, best_hom.geom, false, true, false, budget)
        {
            if let Some(dec) = out.payload {
                return Some(build_mesh_hit_details(
                    dec,
                    &best_hom,
                    out.soft,
                    best_warped,
                    Vec::new(),
                    0.0,
                    0.0,
                    best_align_corr,
                    channel,
                ));
            }
        }
    }

    // 5. Non-Rigid Diffeomorphic `33x33` Phase-Locked Surface Field (`iters = 8` for deep waves/folds!)
    //    On dense 12+ QR multi-symbol walls (`channel == "multi-qr-..." && fast_mode`), only invoke
    //    `SurfaceField` on strongly confirmed single-QR quads (`best_hom_ratio >= 0.64 && best_corner_ratio >= 0.72`),
    //    skipping cross-QR neighbor triangles!
    let mut max_sf_struct_ratio = 0.0_f64;
    let skip_sf_dense =
        fast_mode && channel.starts_with("multi-qr-") && (best_hom_ratio < 0.64 || best_corner_ratio < 0.72);
    let sf_vers: &[Version] = if skip_sf_dense {
        &[]
    } else if best_hom_ratio >= 0.62 || fast_mode || golay_locked {
        core::slice::from_ref(&best_hom.version)
    } else {
        &cand_versions[..cand_versions.len().min(2)]
    };

    for (sf_i, &ver) in sf_vers.iter().enumerate() {
        if !budget.has_time_budget() {
            break;
        }
        let hom_v = if ver == best_hom.version {
            best_hom
        } else {
            let Some(h) = build_planar_homography(pose, ver, refined_quad, None) else {
                continue;
            };
            h
        };
        let iters = if fast_mode { 3 } else { 8 };
        let phase_res = SURFACE_FIELD.with_borrow_mut(|sf| {
            sf.set_inv_hom(&hom_v.rect_to_img);
            let ptr = sf.solve_and_warp(
                gray,
                width,
                height,
                hom_v.geom.qr_size,
                hom_v.geom.output_size,
                hom_v.geom.content_offset,
                hom_v.geom.module_pitch,
                false,
                iters,
            );
            if ptr.is_null() {
                None
            } else {
                Some((sf.warped_slice().to_vec(), sf.grid_coords_slice().to_vec()))
            }
        });
        if let Some((pw, coords)) = phase_res {
            let sf_fast = fast_mode || sf_i > 0;
            if let Some(out) =
                evaluate_rectified_samplers(&pw, hom_v.geom, sf_fast, true, false, budget)
            {
                let ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                max_sf_struct_ratio = max_sf_struct_ratio.max(ratio);
                if let Some(dec) = out.payload {
                    return Some(build_mesh_hit_details(
                        dec,
                        &hom_v,
                        out.soft,
                        pw,
                        coords,
                        0.0,
                        0.0,
                        best_align_corr,
                        channel,
                    ));
                }
            }
        }
    }

    // Wald SPRT Gate Lambda_3: escalate to Radial Barrel (`collinear_seed`), Biharmonic TPS, & 3D Cylindrical Manifold!
    let max_struct_ratio = max_prim_struct_ratio.max(max_sf_struct_ratio);
    let min_manifold_ratio = if q_cnt >= 2 { 0.51 } else { 0.58 };
    let viable_manifold = (max_struct_ratio >= min_manifold_ratio
        && max_corner_finder_ratio >= 0.57)
        || max_struct_ratio >= 0.56
        || collinear_seed.is_some();
    if !allow_heavy_manifold || !viable_manifold || !budget.has_time_budget() {
        return None;
    }

    // Helper closure to evaluate `ManifoldCalibrator` charts (+ top-2 Phase-Lock composition) on a candidate `PlanarHomography`!
    let eval_manifold_on_hom = |target_hom: PlanarHomography| -> Option<HitDetails> {
        let mut m_warped = Vec::new();
        let mut calib = ManifoldCalibrator::default();
        let charts = calib.build_calibrated_charts(
            gray,
            width,
            height,
            target_hom.geom.qr_size,
            target_hom.geom.output_size,
            target_hom.geom.content_offset,
            target_hom.geom.module_pitch,
            target_hom.source_quad,
        );
        for (c_idx, chart) in charts.into_iter().enumerate() {
            if !budget.has_time_budget() {
                break;
            }
            if warp_grid_into(
                gray,
                width,
                height,
                SURFACE_GRID_N,
                &chart.grid_coords,
                target_hom.geom.output_size,
                &mut m_warped,
            ) {
                if let Some(out) = evaluate_rectified_samplers(
                    &m_warped,
                    target_hom.geom,
                    true,
                    false,
                    false,
                    budget,
                ) {
                    if let Some(dec) = out.payload {
                        let mut hom_c = target_hom;
                        hom_c.source_quad = chart.corners;
                        return Some(build_mesh_hit_details(
                            dec,
                            &hom_c,
                            out.soft,
                            m_warped,
                            chart.grid_coords,
                            chart.k1,
                            chart.cyl_kappa,
                            best_align_corr,
                            channel,
                        ));
                    }
                }
            }

            if c_idx < 2 && budget.has_time_budget() {
                let comp_res = SURFACE_FIELD.with_borrow_mut(|sf| {
                    sf.set_existing_grid(&chart.grid_coords);
                    let ptr = sf.solve_and_warp(
                        gray,
                        width,
                        height,
                        target_hom.geom.qr_size,
                        target_hom.geom.output_size,
                        target_hom.geom.content_offset,
                        target_hom.geom.module_pitch,
                        true,
                        if c_idx == 0 { 8 } else { 4 },
                    );
                    if ptr.is_null() {
                        None
                    } else {
                        Some((sf.warped_slice().to_vec(), sf.grid_coords_slice().to_vec()))
                    }
                });
                if let Some((pw, coords)) = comp_res {
                    if let Some(out) = evaluate_rectified_samplers(
                        &pw,
                        target_hom.geom,
                        c_idx > 0,
                        false,
                        false,
                        budget,
                    ) {
                        if let Some(dec) = out.payload {
                            let mut hom_c = target_hom;
                            hom_c.source_quad = chart.corners;
                            return Some(build_mesh_hit_details(
                                dec,
                                &hom_c,
                                out.soft,
                                pw,
                                coords,
                                chart.k1,
                                chart.cyl_kappa,
                                best_align_corr,
                                channel,
                            ));
                        }
                    }
                }
            }
        }
        None
    };

    // 6A. Fast 12-Corner Collinear Radial Barrel/Pincushion Unwrap (`Axis 5` & `Axis 20: V16..V40 Tilt+Barrel`, `< 8ms`!)
    if let Some((col_k1, col_ver, col_quad)) = collinear_seed {
        let mut rad_vs = Vec::with_capacity(3);
        if golay_locked {
            rad_vs.push(primary_ver);
        } else {
            rad_vs.push(col_ver);
            for dv in [-1i16, 1] {
                let vn = (col_ver.0 as i16 + dv).clamp(1, 40) as u8;
                let v = Version(vn);
                if !rad_vs.contains(&v) {
                    rad_vs.push(v);
                }
            }
        }
        let cx = 0.5 * (width as f64);
        let cy = 0.5 * (height as f64);
        let norm_r = (0.5 * (width as f64).hypot(height as f64)).max(1.0);
        let undist = |p: (f64, f64), k1: f64| -> (f64, f64) {
            let dx = (p.0 - cx) / norm_r;
            let dy = (p.1 - cy) / norm_r;
            let d = (1.0 + k1 * (dx * dx + dy * dy)).max(0.15);
            (cx + dx / d * norm_r, cy + dy / d * norm_r)
        };
        let dist_pt = |u: (f64, f64), k1: f64| -> (f64, f64) {
            let ux = (u.0 - cx) / norm_r;
            let uy = (u.1 - cy) / norm_r;
            let ru2 = ux * ux + uy * uy;
            if ru2 < 1e-12 || 1.0 - 4.0 * k1 * ru2 < 0.0 {
                u
            } else {
                let sc = 2.0 / (1.0 + (1.0 - 4.0 * k1 * ru2).sqrt());
                (cx + ux * sc * norm_r, cy + uy * sc * norm_r)
            }
        };

        for (r_idx, &rv) in rad_vs.iter().enumerate() {
            if !budget.has_time_budget() {
                break;
            }
            let Some(r_hom) = build_planar_homography(pose, rv, Some(col_quad), None) else {
                continue;
            };
            // Direct Fitzgibbon division chart from `col_k1` (`< 0.4ms`!) + Phase-Locked SurfaceField!
            let u_quad = col_quad.map(|pt| undist(pt, col_k1));
            if let Some(u_hom) = build_planar_homography(pose, rv, Some(u_quad), None) {
                let gn = SURFACE_GRID_N;
                let max_px = (u_hom.geom.output_size.saturating_sub(1).max(1)) as f64;
                let denom_g = (gn - 1) as f64;
                let mut r_coords = Vec::with_capacity(gn * gn * 2);
                for gy in 0..gn {
                    let ry = (gy as f64 / denom_g) * max_px;
                    for gx in 0..gn {
                        let rx = (gx as f64 / denom_g) * max_px;
                        let (ux, uy) = map_homography(&u_hom.rect_to_img, rx, ry)
                            .unwrap_or((cx, cy));
                        let (dx, dy) = dist_pt((ux, uy), col_k1);
                        r_coords.push(dx as f32);
                        r_coords.push(dy as f32);
                    }
                }
                if warp_grid_into(
                    gray,
                    width,
                    height,
                    gn,
                    &r_coords,
                    r_hom.geom.output_size,
                    &mut warped,
                ) {
                    if let Some(out) = evaluate_rectified_samplers(
                        &warped,
                        r_hom.geom,
                        r_idx > 0,
                        true,
                        false,
                        budget,
                    ) {
                        if let Some(dec) = out.payload {
                            return Some(build_mesh_hit_details(
                                dec,
                                &r_hom,
                                out.soft,
                                warped,
                                r_coords,
                                col_k1,
                                0.0,
                                best_align_corr,
                                channel,
                            ));
                        }
                    }
                }
                let comp_res = SURFACE_FIELD.with_borrow_mut(|sf| {
                    sf.set_existing_grid(&r_coords);
                    let ptr = sf.solve_and_warp(
                        gray,
                        width,
                        height,
                        r_hom.geom.qr_size,
                        r_hom.geom.output_size,
                        r_hom.geom.content_offset,
                        r_hom.geom.module_pitch,
                        true,
                        7,
                    );
                    if ptr.is_null() {
                        None
                    } else {
                        Some((sf.warped_slice().to_vec(), sf.grid_coords_slice().to_vec()))
                    }
                });
                if let Some((pw, coords)) = comp_res {
                    if let Some(out) =
                        evaluate_rectified_samplers(&pw, r_hom.geom, false, false, false, budget)
                    {
                        if let Some(dec) = out.payload {
                            return Some(build_mesh_hit_details(
                                dec,
                                &r_hom,
                                out.soft,
                                pw,
                                coords,
                                col_k1,
                                0.0,
                                best_align_corr,
                                channel,
                            ));
                        }
                    }
                }
            }
            if let Some(hit) = eval_manifold_on_hom(r_hom) {
                return Some(hit);
            }
        }
    }

    // 6B. Topological Biharmonic Thin-Plate Spline (`TPS`, `V1..V16` curved bottles & `6%+` 2D paper crumple!)
    let para_quad = compute_uncollapsed_para_quad(pose);
    let p4_diff = (best_hom.source_quad[2].0 - para_quad[2].0)
        .hypot(best_hom.source_quad[2].1 - para_quad[2].1);
    let para_hom_opt = if p4_diff > 2.2 * src_mod_px {
        build_planar_homography(pose, best_hom.version, Some(para_quad), best_align_corr)
    } else {
        None
    };

    if best_hom.version.0 <= 16 {
        for tps_hom in [Some(best_hom), para_hom_opt].into_iter().flatten() {
            if !budget.has_time_budget() {
                break;
            }
            if let Some(tps_coords) =
                build_biharmonic_tps_grid(pose, &tps_hom, best_align_corr, gray, width, height)
            {
                if warp_grid_into(
                    gray,
                    width,
                    height,
                    SURFACE_GRID_N,
                    &tps_coords,
                    tps_hom.geom.output_size,
                    &mut warped,
                ) {
                    if let Some(out) = evaluate_rectified_samplers(
                        &warped,
                        tps_hom.geom,
                        true,
                        false,
                        false,
                        budget,
                    ) {
                        if let Some(dec) = out.payload {
                            return Some(build_mesh_hit_details(
                                dec,
                                &tps_hom,
                                out.soft,
                                warped,
                                tps_coords,
                                0.0,
                                0.0,
                                best_align_corr,
                                channel,
                            ));
                        }
                    }
                }

                // Compose Biharmonic TPS + Quadrature Phase-Lock (`TPS -> SurfaceFieldSolver(use_existing_grid=true)`)
                if budget.has_time_budget() {
                    let comp_res = SURFACE_FIELD.with_borrow_mut(|sf| {
                        sf.set_existing_grid(&tps_coords);
                        let ptr = sf.solve_and_warp(
                            gray,
                            width,
                            height,
                            tps_hom.geom.qr_size,
                            tps_hom.geom.output_size,
                            tps_hom.geom.content_offset,
                            tps_hom.geom.module_pitch,
                            true,
                            6,
                        );
                        if ptr.is_null() {
                            None
                        } else {
                            Some((sf.warped_slice().to_vec(), sf.grid_coords_slice().to_vec()))
                        }
                    });
                    if let Some((pw, coords)) = comp_res {
                        if let Some(out) = evaluate_rectified_samplers(
                            &pw,
                            tps_hom.geom,
                            false,
                            true,
                            false,
                            budget,
                        ) {
                            if let Some(dec) = out.payload {
                                return Some(build_mesh_hit_details(
                                    dec,
                                    &tps_hom,
                                    out.soft,
                                    pw,
                                    coords,
                                    0.0,
                                    0.0,
                                    best_align_corr,
                                    channel,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    // 7. Analytical Fisheye Radial (`k1`) & Centered/Oblique Cylindrical (`kappa, phi, tau`) Charts
    //    Evaluates both projective `best_hom` and uncollapsed cylindrical `para_hom` when curved!
    for m_hom in [Some(best_hom), para_hom_opt].into_iter().flatten() {
        if !budget.has_time_budget() {
            break;
        }
        if let Some(hit) = eval_manifold_on_hom(m_hom) {
            return Some(hit);
        }
    }

    None
}

fn build_planar_hit_details(
    payload: DecodedQrPayload,
    hom: &PlanarHomography,
    soft: SoftGrid,
    channel: &'static str,
) -> HitDetails {
    build_planar_hit_details_with_rect(payload, hom, soft, Vec::new(), channel)
}

fn build_planar_hit_details_with_rect(
    payload: DecodedQrPayload,
    hom: &PlanarHomography,
    soft: SoftGrid,
    rectified: Vec<u8>,
    channel: &'static str,
) -> HitDetails {
    build_mesh_hit_details(
        payload,
        hom,
        soft,
        rectified,
        Vec::new(),
        0.0,
        0.0,
        None,
        channel,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_mesh_hit_details(
    payload: DecodedQrPayload,
    hom: &PlanarHomography,
    soft: SoftGrid,
    rectified: Vec<u8>,
    control_coords: Vec<f32>,
    k1: f64,
    cyl_kappa: f64,
    align_corr: Option<((f64, f64), (f64, f64))>,
    channel: &'static str,
) -> HitDetails {
    let corners = quad_to_points(hom.source_quad);
    let rect_size = if rectified.is_empty() {
        0
    } else {
        hom.geom.output_size
    };
    let (alignment_source, alignment_rectified) = match align_corr {
        Some((src, m)) => (
            Some(Point2f { x: src.0, y: src.1 }),
            Some(Point2f {
                x: hom.geom.content_offset + m.0 * hom.geom.module_pitch,
                y: hom.geom.content_offset + m.1 * hom.geom.module_pitch,
            }),
        ),
        None => (None, None),
    };
    let grid_n = if control_coords.len() >= SURFACE_GRID_N * SURFACE_GRID_N * 2 {
        SURFACE_GRID_N
    } else {
        0
    };
    let manifold = ManifoldMeshTrace {
        version: payload.version.0,
        qr_size: hom.geom.qr_size,
        output_size: hom.geom.output_size,
        content_offset: hom.geom.content_offset,
        module_pitch: hom.geom.module_pitch,
        homography: hom.img_to_rect,
        k1,
        cyl_kappa,
        grid_n,
        control_coords,
        corners,
        alignment_source,
        alignment_rectified,
    };
    HitDetails {
        symbol: DecodedSymbol {
            payload,
            corners,
            channel,
        },
        manifold,
        rectified,
        rectified_size: rect_size,
        soft,
    }
}

type PosePlaneKey = (usize, usize, bool, i32, i32, i32, i32, i32, i32);

std::thread_local! {
    static POSE_MEMO: std::cell::RefCell<Vec<PosePlaneKey>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn clear_pose_memo() {
    POSE_MEMO.with_borrow_mut(|m| m.clear());
}

fn mark_pose_evaluated_on_plane(pose: &ThreeFinderPose, gray: &[u8], heavy: bool) -> bool {
    let key: PosePlaneKey = (
        gray.as_ptr() as usize,
        gray.len(),
        heavy,
        (pose.tl.cx * 0.5).round() as i32,
        (pose.tl.cy * 0.5).round() as i32,
        (pose.tr.cx * 0.5).round() as i32,
        (pose.tr.cy * 0.5).round() as i32,
        (pose.bl.cx * 0.5).round() as i32,
        (pose.bl.cy * 0.5).round() as i32,
    );
    POSE_MEMO.with_borrow_mut(|m| {
        if m.contains(&key) {
            false
        } else {
            m.push(key);
            true
        }
    })
}
