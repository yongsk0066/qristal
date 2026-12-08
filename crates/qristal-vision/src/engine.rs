//! Unified Anytime Best-First Vision Engine (`qristal v0.2`).
//!
//! Zero `fast_mode` branches: unifies `16ms`/`42ms` realtime, `650ms` offline, single-QR, and
//! 60+ multi-QR wall decoding onto `SensorPyramid` (Pillar I), `AnytimeScheduler` (Pillar II),
//! `LandmarkCorrespondenceGraph` (Pillar III), and Closed-Form $C^0$ Hinge Homology (Pillar IV).

use alloc::vec;
use alloc::vec::Vec;

use qristal_codec::tables::Version;
use qristal_codec::{DecodedQrPayload, SoftGrid};
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
use qristal_hal::NativeWorkStealingPool;
#[cfg(any(not(feature = "std"), target_arch = "wasm32"))]
use qristal_hal::SequentialPool;
use qristal_hal::{
    extract_luma_roi, extract_luma_scaled_and_histogram, invert_u8_in_place, BudgetPolicy,
    BudgetTracker, ImageView, MonotonicClock, ParallelPool,
};
use qristal_trace::{
    FinderPatternTrace, FrameConditionTrace, ManifoldMeshTrace, NullTraceSink, Point2f, TimingsUs,
    TraceSink,
};

use crate::arena_pyramid::{
    extract_native_sensor_quad_roi, refine_coarse_finder_on_l0, translate_and_scale_grid_to_roi,
    translate_and_scale_rect_to_roi, SensorScale, PYRAMID,
};
use crate::finder_ccl::CCL;
use crate::finder_runs::RUNS;
use crate::geometry::{
    build_biharmonic_tps_grid, build_center_alignment_homography, build_planar_homography,
    combine_finder_evidence, compute_uncollapsed_para_quad, estimate_collinear_radial_seed,
    is_spatially_distinct_quad, locate_bottom_right_alignment, measure_rectified_version,
    order_three_finders, probe_local_finder_golay_version, quad_to_points, rank_three_finder_poses,
    refine_outer_quad_by_projection_with_budget, select_top_three_finder_poses_with_frame,
    try_exact_integer_pixel_qr, try_landmark_fast_path, try_nyquist_direct_lattice, FinderObs,
    PlanarHomography, ThreeFinderPose,
};
use crate::landmark_mesh::{
    build_pure_radial_barrel_grid, build_unified_landmark_mesh, detect_camera_space_alignments,
    propose_two_finder_poses, refine_two_finder_pose_in_camera_space,
};
use crate::llr_sampler::{
    evaluate_rectified_samplers, evaluate_rectified_samplers_with_basins_and_code, RectifiedGeom,
};
use crate::manifold_calib::ManifoldCalibrator;
use crate::pose_graph::{
    invert_3x3, map_homography, sort_corners_ccw, HYPOTHESIS_STRIDE, POSE_GRAPH,
};
use crate::rescue::{denoise_3x3, morph_close_dark};
use crate::scheduler::{
    compute_posterior_hit_prob, AnytimeScheduler, HypothesisKind, HypothesisRung, HypothesisTask,
    SamplePlane, ScheduledAction, SensorChannel,
};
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
    /// Maximum distinct QR symbols to decode in the frame (`1` for single-QR, `64..=128` for dense multi-QR).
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
                deadline_us: 1_500_000,
                max_hypothesis_evaluations: 640,
            },
            max_symbols,
            allow_landmark_fast_path: true,
        }
    }
}

/// One spatially verified & decoded QR code symbol in native `ImageView` pixel coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodedSymbol {
    pub payload: DecodedQrPayload,
    /// `[TL, TR, BR(P4), BL]` outer symbol corners in source `ImageView` pixel coordinates.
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
    /// Outer quad in `L0` working coordinates for spatial polygon-IoU deduplication.
    l0_corners: [Point2f; 4],
    manifold: ManifoldMeshTrace,
    rectified: Vec<u8>,
    rectified_size: usize,
    soft: SoftGrid,
}

enum RungStepOutcome {
    Decoded(HitDetails),
    Promote(HypothesisTask),
    SpawnAndPromote {
        extra: HypothesisTask,
        next: Option<HypothesisTask>,
    },
    Pruned,
}

/// Stateful, allocation-reusing Pure-Rust Unified Anytime QR Vision Engine (`qristal v0.2`).
pub struct VisionEngine {
    generation: u64,
    gray: Vec<u8>,
    l0_bin_generation: u64,
    binary: Vec<u8>,
    threshold: Vec<f32>,
    inv_generation: u64,
    inv_gray: Vec<u8>,
    inv_bin: Vec<u8>,
    inv_thr: Vec<f32>,
    ret_generation: u64,
    ret_gray: Vec<u8>,
    hdr_gray: Vec<u8>,
    inv_ret_gray: Vec<u8>,
    aux_denoised_generation: u64,
    aux_gray: Vec<u8>,
    aux_bin: Vec<u8>,
    aux_thr: Vec<f32>,
    scratch_u16: Vec<u16>,
    morph_s1: Vec<u8>,
    morph_s2: Vec<u8>,
    histogram: [u32; 256],
    grid: ThresholdGrid,
    tilt: SpectralTiltState,
    scheduler: AnytimeScheduler,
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
            l0_bin_generation: 0,
            binary: Vec::new(),
            threshold: Vec::new(),
            inv_generation: 0,
            inv_gray: Vec::new(),
            inv_bin: Vec::new(),
            inv_thr: Vec::new(),
            ret_generation: 0,
            ret_gray: Vec::new(),
            hdr_gray: Vec::new(),
            inv_ret_gray: Vec::new(),
            aux_denoised_generation: 0,
            aux_gray: Vec::new(),
            aux_bin: Vec::new(),
            aux_thr: Vec::new(),
            scratch_u16: Vec::new(),
            morph_s1: Vec::new(),
            morph_s2: Vec::new(),
            histogram: [0u32; 256],
            grid: ThresholdGrid::default(),
            tilt: SpectralTiltState::default(),
            scheduler: AnytimeScheduler::new(),
        }
    }

    pub fn decode(
        &mut self,
        view: ImageView<'_>,
        config: &DecodeConfig,
        clock: &dyn MonotonicClock,
    ) -> VisionDecodeResult {
        let mut sink = NullTraceSink;
        self.decode_with_trace(view, config, clock, &mut sink)
    }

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

    pub fn decode_with_pool_and_trace<P: ParallelPool, S: TraceSink>(
        &mut self,
        view: ImageView<'_>,
        config: &DecodeConfig,
        clock: &dyn MonotonicClock,
        pool: &P,
        trace: &mut S,
    ) -> VisionDecodeResult {
        self.decode_with_pool_trace_and_abort(view, config, clock, pool, trace, None)
    }

    pub fn decode_with_pool_trace_and_abort<P: ParallelPool, S: TraceSink>(
        &mut self,
        view: ImageView<'_>,
        config: &DecodeConfig,
        clock: &dyn MonotonicClock,
        pool: &P,
        trace: &mut S,
        abort_flag: Option<&core::sync::atomic::AtomicBool>,
    ) -> VisionDecodeResult {
        let t_start = clock.now_us();
        if view.width < 16 || view.height < 16 {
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

        let sensor_scale = SensorScale::from_view(view);
        let width = sensor_scale.l0_w;
        let height = sensor_scale.l0_h;
        let pixels = width * height;

        static NEXT_FRAME_GENERATION: core::sync::atomic::AtomicU64 =
            core::sync::atomic::AtomicU64::new(2_000_000);
        self.generation = NEXT_FRAME_GENERATION
            .fetch_add(2_000_000, core::sync::atomic::Ordering::Relaxed)
            .max(2_000_000);
        let gen = self.generation;
        clear_pose_memo();
        self.scheduler.clear();

        let max_syms = config.max_symbols.max(1);
        let mut eff_policy = config.budget;
        if max_syms > 1 {
            eff_policy.max_hypothesis_evaluations =
                eff_policy.max_hypothesis_evaluations.max(max_syms * 10);
            if eff_policy.deadline_us >= 300_000 {
                eff_policy.deadline_us = eff_policy.deadline_us.max(1_500_000);
            }
        }
        let budget = BudgetTracker::with_abort(clock, eff_policy, abort_flag);

        // ==================== STAGE I: ZERO-COPY `L0` LUMA INGEST & SCENE SIGNATURE (`~1.2 ms`) ====================
        // `L0` (`2.76MP`) binarization & CCL/Jordan trees are LAZILY deferred until `FineL0Raw`
        // unless `trace.is_enabled()` explicitly requests Stage-I binary telemetry!
        self.gray.resize(pixels, 0);
        extract_luma_scaled_and_histogram(view, &mut self.gray, width, height, &mut self.histogram);
        let scene = compute_scene_signature(&self.gray, width, height, &self.histogram);
        let tile = l0_tile_size(width, height);

        if trace.is_enabled() {
            self.ensure_l0_binary(width, height, tile);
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
            condition_us: clock.now_us().saturating_sub(t_start),
            ..TimingsUs::default()
        };

        if !scene.is_structured_candidate {
            return finalize_result(Vec::new(), timings, &budget, clock, t_start, trace);
        }

        let mut symbols: Vec<DecodedSymbol> = Vec::new();
        let mut accepted_l0_quads: Vec<[Point2f; 4]> = Vec::new();
        let mut recorded_trace_hit = false;

        // ==================== STAGE I-B: EXACT INTEGER-PIXEL `1.00..2.00 px/mod` FAST CHECK ====================
        if width.min(height) <= 192 && budget.can_afford_us(150) {
            if let Some((dec, hom, soft)) = try_exact_integer_pixel_qr(&self.gray, width, height) {
                budget.record_evaluation();
                let hit =
                    build_planar_hit_details(dec, &hom, soft, sensor_scale, "integer-pixel-1x");
                if push_distinct_hit(
                    hit,
                    max_syms,
                    &mut symbols,
                    &mut accepted_l0_quads,
                    &mut recorded_trace_hit,
                    trace,
                ) {
                    return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                }
            }
            if symbols.is_empty() && budget.can_afford_us(150) {
                self.ensure_inverted(width, height, tile);
                if let Some((dec, hom, soft)) =
                    try_exact_integer_pixel_qr(&self.inv_gray, width, height)
                {
                    budget.record_evaluation();
                    let hit = build_planar_hit_details(
                        dec,
                        &hom,
                        soft,
                        sensor_scale,
                        "integer-pixel-inverted",
                    );
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_l0_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
            }
        }

        // ==================== SEED UNIFIED ANYTIME UTILITY SCHEDULER ====================
        // Coarse-first `L3/L2/L1` proposal (`~2.2 ms`, with `L1` cross-symbol gap guard!) runs FIRST on ALL
        // `>= 640px` frames (both Single-QR and Multi-QR!), decoding `rotations`, `close`, `monitor`, `shadows`,
        // and large multi-QR symbols in `< 6ms` inside `42ms` realtime before `L0` binarization even runs!
        if width.max(height) >= 384 {
            self.scheduler.push_channel_for_pixels(
                SensorChannel::CoarseOctavesL3L2L1,
                0.96,
                pixels,
            );
            self.scheduler
                .push_channel_for_pixels(SensorChannel::FineL0Raw, 0.84, pixels);
        } else {
            self.scheduler
                .push_channel_for_pixels(SensorChannel::FineL0Raw, 0.96, pixels);
        }
        self.scheduler.push_channel_for_pixels(
            SensorChannel::InvertedFast,
            if scene.mean_luma < 135.0 { 0.58 } else { 0.23 },
            pixels,
        );
        self.scheduler.push_channel_for_pixels(
            SensorChannel::Gl2AnisotropicTilt,
            if scene.anisotropy >= 1.55 { 0.66 } else { 0.30 },
            pixels,
        );
        self.scheduler.push_channel_for_pixels(
            SensorChannel::RetinexAndDualToneHdr,
            if scene.shadow_gradient >= 75.0 || scene.min_luma < 20 || scene.max_luma > 250 {
                0.70
            } else {
                0.44
            },
            pixels,
        );
        if width.max(height) >= 320 {
            self.scheduler.push_channel_for_pixels(
                SensorChannel::CoarseL2BlindDeblurAndTopo,
                if scene.anisotropy >= 1.45 || scene.shadow_gradient >= 70.0 {
                    0.42
                } else {
                    0.27
                },
                pixels,
            );
        }
        self.scheduler.push_channel_for_pixels(
            SensorChannel::OccludedPoseGraphK2K1K0,
            0.43,
            pixels,
        );

        if width.max(height) >= 640 || sensor_scale.has_higher_res_sensor() {
            let sal_prior = if sensor_scale.has_higher_res_sensor() && max_syms > 1 {
                0.50
            } else {
                0.33
            };
            self.scheduler.push_channel_for_pixels(
                SensorChannel::SensorHighResAndSaliency,
                sal_prior,
                pixels,
            );
        }
        self.scheduler
            .push_channel_for_pixels(SensorChannel::SubThresholdRing5dB, 0.28, pixels);
        self.scheduler
            .push_channel_for_pixels(SensorChannel::MorphDotMatrix, 0.30, pixels);
        if width.max(height) <= 420 {
            self.scheduler.push_channel_for_pixels(
                SensorChannel::SubNyquist2xUpsample,
                0.38,
                pixels,
            );
        }

        let mut raw_l0_finders: Vec<FinderObs> = Vec::new();
        let mut coarse_finders: Vec<FinderObs> = Vec::new();

        // ==================== UNIFIED ANYTIME BEST-FIRST EXECUTION LOOP ====================
        while symbols.len() < max_syms {
            // Parallel work-stealing batch drain when multiple Rung-0 seeds sit at the top on multi-QR scenes
            if max_syms > 1 && pool.thread_count() > 1 {
                let batch = self.scheduler.pop_rung0_parallel_batch(48, &budget);
                if batch.len() > 1 {
                    let t_w0 = clock.now_us();
                    for t in &batch {
                        self.ensure_plane_ready(t.plane, width, height, tile, gen, &budget);
                    }
                    let outcomes: Vec<RungStepOutcome> = pool.map_indexed(&batch, |_i, task| {
                        if !budget.can_afford_us(120) {
                            return RungStepOutcome::Pruned;
                        }
                        let Some(plane_slice) = self.plane_slice(task.plane, pixels) else {
                            return RungStepOutcome::Pruned;
                        };
                        evaluate_hypothesis_rung(
                            task.clone(),
                            plane_slice,
                            view,
                            sensor_scale,
                            width,
                            height,
                            &budget,
                        )
                    });
                    timings.warp_us += clock.now_us().saturating_sub(t_w0);

                    for outcome in outcomes {
                        if self.ingest_rung_outcome(
                            outcome,
                            max_syms,
                            &mut symbols,
                            &mut accepted_l0_quads,
                            &mut recorded_trace_hit,
                            trace,
                        ) {
                            return finalize_result(
                                symbols, timings, &budget, clock, t_start, trace,
                            );
                        }
                    }
                    continue;
                } else if let Some(single_task) = batch.into_iter().next() {
                    let t_w0 = clock.now_us();
                    self.ensure_plane_ready(single_task.plane, width, height, tile, gen, &budget);
                    let outcome =
                        if let Some(plane_slice) = self.plane_slice(single_task.plane, pixels) {
                            evaluate_hypothesis_rung(
                                single_task,
                                plane_slice,
                                view,
                                sensor_scale,
                                width,
                                height,
                                &budget,
                            )
                        } else {
                            RungStepOutcome::Pruned
                        };
                    timings.warp_us += clock.now_us().saturating_sub(t_w0);
                    if self.ingest_rung_outcome(
                        outcome,
                        max_syms,
                        &mut symbols,
                        &mut accepted_l0_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                    continue;
                }
            }

            let Some(action) = self.scheduler.pop_next_affordable(&budget) else {
                break;
            };

            match action {
                ScheduledAction::EvaluateHypothesis(task) => {
                    if !is_task_spatially_distinct(&task, &accepted_l0_quads) {
                        continue;
                    }
                    let t_w0 = clock.now_us();
                    self.ensure_plane_ready(task.plane, width, height, tile, gen, &budget);
                    let outcome = if let Some(plane_slice) = self.plane_slice(task.plane, pixels) {
                        evaluate_hypothesis_rung(
                            task,
                            plane_slice,
                            view,
                            sensor_scale,
                            width,
                            height,
                            &budget,
                        )
                    } else {
                        RungStepOutcome::Pruned
                    };
                    timings.warp_us += clock.now_us().saturating_sub(t_w0);

                    if self.ingest_rung_outcome(
                        outcome,
                        max_syms,
                        &mut symbols,
                        &mut accepted_l0_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
                ScheduledAction::ExpandChannel(ch) => {
                    let t_f0 = clock.now_us();
                    let direct_hit = self.expand_sensor_channel(
                        ch,
                        view,
                        sensor_scale,
                        width,
                        height,
                        tile,
                        gen,
                        max_syms,
                        config.allow_landmark_fast_path,
                        &scene,
                        &accepted_l0_quads,
                        &mut coarse_finders,
                        &mut raw_l0_finders,
                        pool,
                        &budget,
                        trace,
                    );
                    timings.finder_us += clock.now_us().saturating_sub(t_f0);

                    if let Some(hit) = direct_hit {
                        if push_distinct_hit(
                            hit,
                            max_syms,
                            &mut symbols,
                            &mut accepted_l0_quads,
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

        finalize_result(symbols, timings, &budget, clock, t_start, trace)
    }

    fn ingest_rung_outcome<S: TraceSink>(
        &mut self,
        outcome: RungStepOutcome,
        max_syms: usize,
        symbols: &mut Vec<DecodedSymbol>,
        accepted_l0_quads: &mut Vec<[Point2f; 4]>,
        recorded_trace_hit: &mut bool,
        trace: &mut S,
    ) -> bool {
        match outcome {
            RungStepOutcome::Decoded(hit) => push_distinct_hit(
                hit,
                max_syms,
                symbols,
                accepted_l0_quads,
                recorded_trace_hit,
                trace,
            ),
            RungStepOutcome::Promote(next_task) => {
                self.scheduler.push_hypothesis(next_task);
                false
            }
            RungStepOutcome::SpawnAndPromote { extra, next } => {
                self.scheduler.push_hypothesis(extra);
                if let Some(n) = next {
                    self.scheduler.push_hypothesis(n);
                }
                false
            }
            RungStepOutcome::Pruned => false,
        }
    }

    #[inline]
    fn plane_slice(&self, plane: SamplePlane, pixels: usize) -> Option<&[u8]> {
        let s: &[u8] = match plane {
            SamplePlane::RawL0 => &self.gray,
            SamplePlane::InvertedL0 => &self.inv_gray,
            SamplePlane::RetinexL0 => &self.ret_gray,
            SamplePlane::HdrL0 => &self.hdr_gray,
            SamplePlane::InvertedRetinexL0 => &self.inv_ret_gray,
            SamplePlane::AuxDenoisedL0 => &self.aux_gray,
        };
        (s.len() >= pixels).then(|| &s[..pixels])
    }

    fn ensure_l0_binary(&mut self, width: usize, height: usize, tile: usize) {
        let pixels = width * height;
        if self.l0_bin_generation == self.generation
            && self.binary.len() == pixels
            && self.threshold.len() == pixels
        {
            return;
        }
        self.l0_bin_generation = self.generation;
        self.binary.resize(pixels, 255);
        self.threshold.resize(pixels, 128.0);
        self.grid.apply(
            &self.gray,
            width,
            tile,
            &mut self.binary,
            &mut self.threshold,
        );
    }

    fn ensure_inverted_gray_only(&mut self, width: usize, height: usize) {
        let pixels = width * height;
        if self.inv_generation == self.generation && self.inv_gray.len() == pixels {
            return;
        }
        self.inv_generation = self.generation;
        self.inv_gray.resize(pixels, 0);
        self.inv_gray.copy_from_slice(&self.gray[..pixels]);
        invert_u8_in_place(&mut self.inv_gray);
    }

    fn ensure_inverted(&mut self, width: usize, height: usize, tile: usize) {
        let pixels = width * height;
        if self.inv_generation == self.generation
            && self.inv_gray.len() == pixels
            && self.inv_bin.len() == pixels
        {
            return;
        }
        self.ensure_inverted_gray_only(width, height);

        self.inv_bin.resize(pixels, 255);
        self.inv_thr.resize(pixels, 128.0);
        self.grid.apply(
            &self.inv_gray,
            width,
            tile,
            &mut self.inv_bin,
            &mut self.inv_thr,
        );
    }

    fn ensure_retinex_and_hdr_from_l1(&mut self, width: usize, height: usize, gen: u64) {
        let pixels = width * height;
        if self.ret_generation == gen
            && self.ret_gray.len() == pixels
            && self.hdr_gray.len() == pixels
        {
            return;
        }
        PYRAMID.with_borrow_mut(|pyr| {
            if pyr.ensure_built_l1(&self.gray, width, height, gen) {
                let hw = pyr.half_w;
                let hh = pyr.half_h;
                let upsample_2x = |src: &[u8], dst: &mut Vec<u8>| {
                    dst.resize(pixels, 0);
                    for y in 0..height {
                        let sy = (y >> 1).min(hh - 1);
                        let srow = &src[sy * hw..(sy + 1) * hw];
                        let drow = &mut dst[y * width..(y + 1) * width];
                        for (x, slot) in drow.iter_mut().enumerate() {
                            *slot = srow[(x >> 1).min(hw - 1)];
                        }
                    }
                };
                upsample_2x(&pyr.ret_half, &mut self.ret_gray);
                upsample_2x(&pyr.hdr_half, &mut self.hdr_gray);
                self.inv_ret_gray.resize(pixels, 0);
                self.inv_ret_gray.copy_from_slice(&self.ret_gray);
                invert_u8_in_place(&mut self.inv_ret_gray);
            }
        });
    }

    fn ensure_plane_ready(
        &mut self,
        plane: SamplePlane,
        width: usize,
        height: usize,
        _tile: usize,
        gen: u64,
        budget: &BudgetTracker<'_>,
    ) {
        let pixels = width * height;
        if self.plane_slice(plane, pixels).is_some() {
            return;
        }
        match plane {
            SamplePlane::RawL0 => {}
            SamplePlane::InvertedL0 => {
                self.ensure_inverted_gray_only(width, height);
            }
            SamplePlane::RetinexL0 | SamplePlane::HdrL0 | SamplePlane::InvertedRetinexL0 => {
                let full_l0_cost = 2_400 + (18_500 * pixels as u64) / 1_000_000;
                if pixels <= 800_000 || budget.can_afford_us(full_l0_cost + 6_000) {
                    self.ensure_retinex_and_hdr(width, height, gen);
                } else {
                    self.ensure_retinex_and_hdr_from_l1(width, height, gen);
                }
            }
            SamplePlane::AuxDenoisedL0 => {
                let aux_cost = 600 + (4_500 * pixels as u64) / 1_000_000;
                if pixels <= 800_000 || budget.can_afford_us(aux_cost + 2_000) {
                    self.ensure_aux_denoised(width, height, gen);
                } else {
                    self.aux_denoised_generation = gen;
                    self.aux_gray.resize(pixels, 0);
                    self.aux_gray.copy_from_slice(&self.gray[..pixels]);
                }
            }
        }
    }

    fn ensure_retinex_and_hdr(&mut self, width: usize, height: usize, gen: u64) {
        let pixels = width * height;
        if self.ret_generation == gen
            && self.ret_gray.len() == pixels
            && self.hdr_gray.len() == pixels
        {
            return;
        }
        self.ret_generation = gen;
        PYRAMID.with_borrow_mut(|pyr| {
            if pyr.ensure_built(&self.gray, width, height, gen) {
                self.ret_gray.resize(pixels, 0);
                self.ret_gray.copy_from_slice(&pyr.ret_1x[..pixels]);
                self.hdr_gray.resize(pixels, 0);
                self.hdr_gray.copy_from_slice(&pyr.hdr_1x[..pixels]);
                self.inv_ret_gray.resize(pixels, 0);
                self.inv_ret_gray.copy_from_slice(&pyr.ret_1x[..pixels]);
                invert_u8_in_place(&mut self.inv_ret_gray);
            }
        });
    }

    fn ensure_aux_denoised(&mut self, width: usize, height: usize, gen: u64) {
        let pixels = width * height;
        if self.aux_denoised_generation == gen && self.aux_gray.len() == pixels {
            return;
        }
        self.aux_denoised_generation = gen;
        self.aux_gray.resize(pixels, 0);
        denoise_3x3(
            &self.gray,
            &mut self.scratch_u16,
            &mut self.aux_gray,
            width,
            height,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_sensor_channel<P: ParallelPool, S: TraceSink>(
        &mut self,
        ch: SensorChannel,
        view: ImageView<'_>,
        sensor_scale: SensorScale,
        width: usize,
        height: usize,
        tile: usize,
        gen: u64,
        max_syms: usize,
        allow_landmark: bool,
        scene: &SceneSignature,
        accepted_l0_quads: &[[Point2f; 4]],
        coarse_finders: &mut Vec<FinderObs>,
        raw_l0_finders: &mut Vec<FinderObs>,
        pool: &P,
        budget: &BudgetTracker<'_>,
        trace: &mut S,
    ) -> Option<HitDetails> {
        let pixels = width * height;
        let single_mode = max_syms == 1;
        let max_cliques = if single_mode {
            5
        } else {
            (max_syms + 8).max(8)
        };

        match ch {
            SensorChannel::CoarseOctavesL3L2L1 => {
                let (tasks, f_obs) = collect_pose_graph_tasks(
                    &self.gray,
                    &[],
                    &[],
                    width,
                    height,
                    gen,
                    max_cliques,
                    single_mode,
                    -1,
                    sensor_scale,
                    trace,
                );
                *coarse_finders = f_obs;
                for (idx, task) in tasks.into_iter().enumerate() {
                    enqueue_pose_graph_task(
                        &mut self.scheduler,
                        task,
                        SamplePlane::RawL0,
                        "coarse-octaves-l3l2l1",
                        gen.wrapping_add(idx as u64 * 13),
                        allow_landmark,
                        0.82 - (idx as f64 * 0.04).min(0.30),
                        accepted_l0_quads,
                    );
                }
                if single_mode && coarse_finders.len() >= 2 {
                    let two_coarse =
                        propose_two_finder_poses(coarse_finders, &self.gray, width, height, 3);
                    for (idx, tp) in two_coarse.into_iter().enumerate() {
                        let ht = HypothesisTask::new(
                            HypothesisKind::TwoFinder(tp),
                            SamplePlane::RawL0,
                            "coarse-two-finder",
                            gen.wrapping_add(5_000 + idx as u64 * 13),
                            false,
                            0.71 - (idx as f64 * 0.06),
                        );
                        if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                            self.scheduler.push_hypothesis(ht);
                        }
                    }
                }
                None
            }

            SensorChannel::FineL0Raw => {
                self.ensure_l0_binary(width, height, tile);
                // 1. Incremental `L0` pose-graph cliques (`L3..L0` fused!)
                let (tasks, pg_obs) = collect_pose_graph_tasks(
                    &self.gray,
                    &self.binary,
                    &self.threshold,
                    width,
                    height,
                    gen,
                    max_cliques,
                    single_mode,
                    0,
                    sensor_scale,
                    trace,
                );
                let had_no_tasks = tasks.is_empty();
                for (idx, task) in tasks.into_iter().enumerate() {
                    enqueue_pose_graph_task(
                        &mut self.scheduler,
                        task,
                        SamplePlane::RawL0,
                        "fine-l0-raw",
                        gen.wrapping_add(10_000 + idx as u64 * 17),
                        allow_landmark,
                        0.76 - (idx as f64 * 0.04).min(0.30),
                        accepted_l0_quads,
                    );
                }

                // 2. Direct single-plane `L0` top-ranked poses (`primary-1x` parity + `k = 2` glare seeds),
                //    reusing `pg_obs` (`pg.nodes_slice()`) so we NEVER run a duplicate `L0` `CCL + RUNS + TOPO` pass!
                if single_mode || had_no_tasks {
                    let mut cands: Vec<FinderObs> =
                        pg_obs.into_iter().filter(|f| f.polarity == 0).collect();
                    if cands.is_empty() && pixels <= 640 * 480 && budget.can_afford_us(1_200) {
                        cands = harvest_single_plane_finders(&self.binary, width, height, 0);
                    }
                    if trace.is_enabled() && !cands.is_empty() {
                        trace.on_finders("primary-1x", &finders_to_trace(&cands, sensor_scale));
                    }
                    let poses = select_top_three_finder_poses_with_frame(
                        &cands,
                        Some((&self.gray, width, height)),
                        4,
                    );
                    for (idx, pose) in poses.into_iter().enumerate() {
                        let ht = HypothesisTask::new(
                            HypothesisKind::ThreeFinder(pose),
                            SamplePlane::RawL0,
                            "primary-1x",
                            gen.wrapping_add(20_000 + idx as u64 * 19),
                            allow_landmark,
                            0.78 - (idx as f64 * 0.06),
                        );
                        if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                            self.scheduler.push_hypothesis(ht);
                        }
                    }
                    // Always seed top-4 radiometrically-ranked `k = 2` two-finder poses (`prior = 0.56`):
                    // On intact 3-finder QRs, `ThreeFinder` Rung 0 (`prior = 0.78`) pops first and exits in 0.15ms;
                    // when 1 finder is blown out by glare (`boofcv/glare`, `Axis 8`) and the 5x5 alignment ring
                    // mimics a 3rd candidate, `TwoFinder` Rung 0 (`0.56 / 180us`) runs BEFORE bogus Rung 1 warps!
                    if single_mode && cands.len() >= 2 {
                        let two_fast =
                            propose_two_finder_poses(&cands, &self.gray, width, height, 4);
                        for (idx, tp) in two_fast.into_iter().enumerate() {
                            let ht = HypothesisTask::new(
                                HypothesisKind::TwoFinder(tp),
                                SamplePlane::RawL0,
                                "primary-two-finder",
                                gen.wrapping_add(25_000 + idx as u64 * 13),
                                false,
                                0.73 - (idx as f64 * 0.06),
                            );
                            if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                                self.scheduler.push_hypothesis(ht);
                            }
                        }
                    }
                    *raw_l0_finders = cands;
                }
                None
            }

            SensorChannel::InvertedFast => {
                let full_l0_inv_cost = 1_000 + (9_800 * pixels as u64) / 1_000_000;
                let run_full_l0 =
                    pixels <= 800_000 || budget.can_afford_us(full_l0_inv_cost + 4_000);
                if run_full_l0 {
                    self.ensure_inverted(width, height, tile);
                } else {
                    self.ensure_inverted_gray_only(width, height);
                }
                let mut inv_cands = if run_full_l0 {
                    harvest_single_plane_finders(&self.inv_bin, width, height, 1)
                } else {
                    Vec::new()
                };
                let inv_half_cands = PYRAMID.with_borrow_mut(|pyr| {
                    if pyr.ensure_raw_octaves(&self.gray, width, height, gen)
                        && pyr.half_w >= 16
                        && pyr.half_h >= 16
                    {
                        let hpix = pyr.half_w * pyr.half_h;
                        if pyr.raw_bin_half.len() == hpix {
                            let inv_h: Vec<u8> =
                                pyr.raw_bin_half.iter().map(|&b| b ^ 0xFF).collect();
                            let mut hc =
                                harvest_single_plane_finders(&inv_h, pyr.half_w, pyr.half_h, 1);
                            for f in &mut hc {
                                f.cx = f.cx * 2.0 + 0.5;
                                f.cy = f.cy * 2.0 + 0.5;
                                f.size *= 2.0;
                                if let Some(ref mut cs) = f.corners {
                                    for pt in cs.iter_mut() {
                                        pt.0 = pt.0 * 2.0 + 0.5;
                                        pt.1 = pt.1 * 2.0 + 0.5;
                                    }
                                }
                                if !run_full_l0 {
                                    *f = refine_coarse_finder_on_l0(
                                        *f,
                                        &self.inv_gray,
                                        width,
                                        height,
                                    );
                                }
                            }
                            return hc;
                        }
                    }
                    Vec::new()
                });
                for hf in inv_half_cands {
                    if !inv_cands
                        .iter()
                        .any(|e| (e.cx - hf.cx).hypot(e.cy - hf.cy) < e.size.max(hf.size) * 0.35)
                    {
                        inv_cands.push(hf);
                    }
                }
                if trace.is_enabled() && !inv_cands.is_empty() {
                    trace.on_finders("inverted-l0l1", &finders_to_trace(&inv_cands, sensor_scale));
                }
                // On multi-QR scenes (`!single_mode`), avoid combinatorial `O(M^3)` inter-QR white-gap
                // inverted triangles; `POSE_GRAPH` Tier 2 handles multi-QR inverted packing with gap guards!
                if !single_mode {
                    return None;
                }
                let poses = select_top_three_finder_poses_with_frame(
                    &inv_cands,
                    Some((&self.inv_gray, width, height)),
                    4,
                );
                for (idx, pose) in poses.into_iter().enumerate() {
                    let ht = HypothesisTask::new(
                        HypothesisKind::ThreeFinder(pose),
                        SamplePlane::InvertedL0,
                        "inverted-l0l1",
                        gen.wrapping_add(150_000 + idx as u64 * 23),
                        allow_landmark,
                        0.74 - (idx as f64 * 0.06),
                    );
                    if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                        self.scheduler.push_hypothesis(ht);
                    }
                }
                None
            }

            SensorChannel::Gl2AnisotropicTilt => {
                let mut stretch_axes: Vec<(f64, f64)> = Vec::with_capacity(4);
                let cep = CEPSTRUM.with_borrow_mut(|c| {
                    c.analyze_roi(&self.gray, width, height, 0, 0, width - 1, height - 1)
                });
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
                if scene.anisotropy >= 1.40 {
                    let sc = scene.anisotropy.clamp(1.8, 4.6);
                    stretch_axes.push((scene.stretch_angle_rad, sc));
                    if scene.anisotropy >= 2.0 {
                        stretch_axes.push((scene.stretch_angle_rad, (sc * 1.65).min(6.0)));
                    }
                }

                for (ax_i, (theta, scale)) in stretch_axes.into_iter().enumerate() {
                    if !budget.can_afford_us(700) {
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
                    if gl2_cands.len() >= 3 {
                        if trace.is_enabled() {
                            trace.on_finders(
                                "tier1a-gl2-tilt",
                                &finders_to_trace(&gl2_cands, sensor_scale),
                            );
                        }
                        let poses = select_top_three_finder_poses_with_frame(
                            &gl2_cands,
                            Some((&self.gray, width, height)),
                            4,
                        );
                        for (idx, pose) in poses.into_iter().enumerate() {
                            let ht = HypothesisTask::new(
                                HypothesisKind::ThreeFinder(pose),
                                SamplePlane::RawL0,
                                "tier1a-gl2-tilt",
                                gen.wrapping_add(200_000 + (ax_i * 40 + idx) as u64),
                                false,
                                0.75 - (idx as f64 * 0.05),
                            );
                            if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                                self.scheduler.push_hypothesis(ht);
                            }
                        }
                    } else if gl2_cands.len() == 2 {
                        let two_poses =
                            propose_two_finder_poses(&gl2_cands, &self.gray, width, height, 3);
                        for (idx, tp) in two_poses.into_iter().enumerate() {
                            let ht = HypothesisTask::new(
                                HypothesisKind::TwoFinder(tp),
                                SamplePlane::RawL0,
                                "tier1a-gl2-two-finder",
                                gen.wrapping_add(210_000 + (ax_i * 40 + idx) as u64),
                                false,
                                0.62 - (idx as f64 * 0.06),
                            );
                            if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                                self.scheduler.push_hypothesis(ht);
                            }
                        }
                    }
                }
                None
            }

            SensorChannel::RetinexAndDualToneHdr => {
                let full_l0_ret_cost = 2_400 + (18_500 * pixels as u64) / 1_000_000;
                let use_l1_fast =
                    pixels > 800_000 && !budget.can_afford_us(full_l0_ret_cost + 6_000);

                if use_l1_fast {
                    // `L1` (`1/2x`, `<= 1024px`) Decoupled Retinex + Dual-Tone HDR (`~3.1 ms` on `12.2 MP`!):
                    // Proposes finders at `L1`, refines subpixel corners on `L0`, and enqueues across `RawL0`,
                    // `RetinexL0`, and `HdrL0` inside `42ms` (and `16ms`) realtime budgets!
                    let (ret_h_bin, hdr_h_bin, hw, hh) = PYRAMID.with_borrow_mut(|pyr| {
                        if pyr.ensure_built_l1(&self.gray, width, height, gen) {
                            (
                                pyr.ret_bin_half.clone(),
                                pyr.hdr_bin_half.clone(),
                                pyr.half_w,
                                pyr.half_h,
                            )
                        } else {
                            (Vec::new(), Vec::new(), 0, 0)
                        }
                    });
                    if hw >= 24 && hh >= 24 {
                        let scale_and_refine = |mut list: Vec<FinderObs>| -> Vec<FinderObs> {
                            for f in &mut list {
                                f.cx = f.cx * 2.0 + 0.5;
                                f.cy = f.cy * 2.0 + 0.5;
                                f.size *= 2.0;
                                if let Some(ref mut cs) = f.corners {
                                    for pt in cs.iter_mut() {
                                        pt.0 = pt.0 * 2.0 + 0.5;
                                        pt.1 = pt.1 * 2.0 + 0.5;
                                    }
                                }
                                *f = refine_coarse_finder_on_l0(*f, &self.gray, width, height);
                            }
                            list
                        };

                        let ret_cands =
                            scale_and_refine(harvest_single_plane_finders(&ret_h_bin, hw, hh, 0));
                        let hdr_cands =
                            scale_and_refine(harvest_single_plane_finders(&hdr_h_bin, hw, hh, 0));

                        for (cands, planes, base_off) in [
                            (
                                &ret_cands,
                                &[
                                    (SamplePlane::RawL0, "tier1b-l1-retinex-raw", 0.74_f64),
                                    (SamplePlane::RetinexL0, "tier1b-l1-retinex", 0.71_f64),
                                ][..],
                                310_000u64,
                            ),
                            (
                                &hdr_cands,
                                &[
                                    (SamplePlane::RawL0, "tier1b-l1-hdr-raw", 0.73_f64),
                                    (SamplePlane::HdrL0, "tier1b-l1-dual-tone-hdr", 0.71_f64),
                                ][..],
                                330_000u64,
                            ),
                        ] {
                            let poses = select_top_three_finder_poses_with_frame(
                                cands,
                                Some((&self.gray, width, height)),
                                if single_mode { 4 } else { max_cliques },
                            );
                            for (idx, pose) in poses.into_iter().enumerate() {
                                for (p_i, &(pl, label, base_p)) in planes.iter().enumerate() {
                                    let ht = HypothesisTask::new(
                                        HypothesisKind::ThreeFinder(pose),
                                        pl,
                                        label,
                                        gen.wrapping_add(base_off + (p_i * 500 + idx * 17) as u64),
                                        allow_landmark && pl == SamplePlane::RawL0 && idx == 0,
                                        base_p - (idx as f64 * 0.05).min(0.25),
                                    );
                                    if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                                        self.scheduler.push_hypothesis(ht);
                                    }
                                }
                            }
                            if single_mode && cands.len() >= 2 {
                                let two_p =
                                    propose_two_finder_poses(cands, &self.gray, width, height, 3);
                                for (idx, tp) in two_p.into_iter().enumerate() {
                                    let ht = HypothesisTask::new(
                                        HypothesisKind::TwoFinder(tp),
                                        planes[1].0,
                                        planes[1].1,
                                        gen.wrapping_add(base_off + 4_000 + idx as u64 * 13),
                                        false,
                                        0.66 - (idx as f64 * 0.05),
                                    );
                                    if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                                        self.scheduler.push_hypothesis(ht);
                                    }
                                }
                            }
                        }
                    }
                    return None;
                }

                self.ensure_l0_binary(width, height, tile);
                self.ensure_retinex_and_hdr(width, height, gen);
                let (tasks, _) = collect_pose_graph_tasks(
                    &self.gray,
                    &self.binary,
                    &self.threshold,
                    width,
                    height,
                    gen,
                    max_cliques,
                    single_mode,
                    1,
                    sensor_scale,
                    trace,
                );
                for (idx, task) in tasks.iter().cloned().enumerate() {
                    // Enqueue across RawL0, RetinexL0, and HdrL0 so uneven shadow & spotlight halation are covered!
                    for (pl, ch_label, p_mul, g_off) in [
                        (SamplePlane::RawL0, "tier1b-retinex-raw", 1.0, 0u64),
                        (SamplePlane::RetinexL0, "tier1b-retinex", 0.96, 3_000u64),
                        (SamplePlane::HdrL0, "tier1b-dual-tone-hdr", 0.94, 6_000u64),
                    ] {
                        enqueue_pose_graph_task(
                            &mut self.scheduler,
                            task.clone(),
                            pl,
                            ch_label,
                            gen.wrapping_add(300_000 + g_off + idx as u64 * 17),
                            allow_landmark && pl == SamplePlane::RawL0,
                            (0.74 - (idx as f64 * 0.04).min(0.28)) * p_mul,
                            accepted_l0_quads,
                        );
                    }
                }

                // Direct `hdr_bin_1x` + `hdr_bin_half` finder harvest (`bright_spots`, `brightness`, `glare` halation)
                let (hdr_bin, hdr_h_bin, hw, hh) = PYRAMID.with_borrow(|p| {
                    (
                        p.hdr_bin_1x.clone(),
                        p.hdr_bin_half.clone(),
                        p.half_w,
                        p.half_h,
                    )
                });
                if hdr_bin.len() == pixels
                    && self.hdr_gray.len() == pixels
                    && budget.can_afford_us((2_200 * pixels as u64) / 1_000_000 + 600)
                {
                    let mut hdr_cands = harvest_single_plane_finders(&hdr_bin, width, height, 0);
                    if hw >= 24 && hh >= 24 && hdr_h_bin.len() == hw * hh {
                        for mut hf in harvest_single_plane_finders(&hdr_h_bin, hw, hh, 0) {
                            hf.cx = hf.cx * 2.0 + 0.5;
                            hf.cy = hf.cy * 2.0 + 0.5;
                            hf.size *= 2.0;
                            if let Some(ref mut cs) = hf.corners {
                                for pt in cs.iter_mut() {
                                    pt.0 = pt.0 * 2.0 + 0.5;
                                    pt.1 = pt.1 * 2.0 + 0.5;
                                }
                            }
                            hf = refine_coarse_finder_on_l0(hf, &self.hdr_gray, width, height);
                            if !hdr_cands.iter().any(|e| {
                                (e.cx - hf.cx).hypot(e.cy - hf.cy) < e.size.max(hf.size) * 0.35
                            }) {
                                hdr_cands.push(hf);
                            }
                        }
                    }
                    let hdr_poses = select_top_three_finder_poses_with_frame(
                        &hdr_cands,
                        Some((&self.hdr_gray, width, height)),
                        4,
                    );
                    for (idx, pose) in hdr_poses.into_iter().enumerate() {
                        let ht = HypothesisTask::new(
                            HypothesisKind::ThreeFinder(pose),
                            SamplePlane::HdrL0,
                            "tier1b-dual-tone-hdr",
                            gen.wrapping_add(350_000 + idx as u64 * 19),
                            allow_landmark && idx == 0,
                            0.72 - (idx as f64 * 0.05),
                        );
                        if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                            self.scheduler.push_hypothesis(ht);
                        }
                    }
                }
                None
            }

            SensorChannel::CoarseL2BlindDeblurAndTopo => {
                // 1) `L2` (`1/4x`, `<= 512px`) Cepstral Blind PSF Pre-Deblur (`< 1.4 ms`)
                // 2) `L2` 256-Bucket Flash-Cubical Persistent Homology Concentric Finder (`< 1.1 ms`)
                let (deb_bin, raw_q, ret_q, qw, qh) = PYRAMID.with_borrow_mut(|pyr| {
                    let _ = pyr.ensure_raw_octaves(&self.gray, width, height, gen);
                    let has_deb = pyr.ensure_deblurred_l2(&self.gray, width, height, gen);
                    (
                        has_deb.then(|| pyr.l2_deblur_bin.clone()),
                        pyr.raw_quart.clone(),
                        (pyr.ret_quart.len() == pyr.quart_w * pyr.quart_h)
                            .then(|| pyr.ret_quart.clone()),
                        pyr.quart_w,
                        pyr.quart_h,
                    )
                });
                if qw < 28 || qh < 28 || raw_q.len() < qw * qh {
                    return None;
                }
                let scale_l2_to_l0 = |mut f: FinderObs| -> FinderObs {
                    f.cx = f.cx * 4.0 + 1.5;
                    f.cy = f.cy * 4.0 + 1.5;
                    f.size *= 4.0;
                    if let Some(ref mut cs) = f.corners {
                        for pt in cs.iter_mut() {
                            pt.0 = pt.0 * 4.0 + 1.5;
                            pt.1 = pt.1 * 4.0 + 1.5;
                        }
                    }
                    refine_coarse_finder_on_l0(f, &self.gray, width, height)
                };

                let mut l2_cands: Vec<FinderObs> = Vec::new();
                if let Some(db) = deb_bin {
                    for f in harvest_single_plane_finders(&db, qw, qh, 0) {
                        l2_cands.push(scale_l2_to_l0(f));
                    }
                }

                // Flash-Cubical 256-bucket grayscale sublevel-set persistent homology on `L2`
                let persist_records = TOPO.with_borrow_mut(|topo| {
                    let n = topo.detect_flash_cubical_persistence_on(&raw_q, qw, qh);
                    topo.output_slice()[..n * 12].to_vec()
                });
                for rec in persist_records.chunks_exact(12) {
                    let f = scale_l2_to_l0(FinderObs {
                        cx: rec[0],
                        cy: rec[1],
                        size: rec[2],
                        score: rec[3],
                        polarity: 0,
                        corners: None,
                        run_confirmed: true,
                    });
                    if !l2_cands
                        .iter()
                        .any(|e| (e.cx - f.cx).hypot(e.cy - f.cy) < e.size.max(f.size) * 0.35)
                    {
                        l2_cands.push(f);
                    }
                }

                if let Some(rq) = ret_q {
                    if budget.can_afford_us(900) {
                        let ret_persist = TOPO.with_borrow_mut(|topo| {
                            let n = topo.detect_flash_cubical_persistence_on(&rq, qw, qh);
                            topo.output_slice()[..n * 12].to_vec()
                        });
                        for rec in ret_persist.chunks_exact(12) {
                            let f = scale_l2_to_l0(FinderObs {
                                cx: rec[0],
                                cy: rec[1],
                                size: rec[2],
                                score: rec[3],
                                polarity: 0,
                                corners: None,
                                run_confirmed: true,
                            });
                            if !l2_cands.iter().any(|e| {
                                (e.cx - f.cx).hypot(e.cy - f.cy) < e.size.max(f.size) * 0.35
                            }) {
                                l2_cands.push(f);
                            }
                        }
                    }
                }

                if l2_cands.len() >= 3 {
                    let poses = select_top_three_finder_poses_with_frame(
                        &l2_cands,
                        Some((&self.gray, width, height)),
                        if single_mode { 4 } else { max_cliques },
                    );
                    for (idx, pose) in poses.into_iter().enumerate() {
                        let ht = HypothesisTask::new(
                            HypothesisKind::ThreeFinder(pose),
                            SamplePlane::RawL0,
                            "tier1c-l2-deblur-cubical-ph",
                            gen.wrapping_add(370_000 + idx as u64 * 17),
                            false,
                            0.72 - (idx as f64 * 0.05).min(0.25),
                        );
                        if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                            self.scheduler.push_hypothesis(ht);
                        }
                    }
                } else if single_mode && l2_cands.len() == 2 {
                    let two_p = propose_two_finder_poses(&l2_cands, &self.gray, width, height, 3);
                    for (idx, tp) in two_p.into_iter().enumerate() {
                        let ht = HypothesisTask::new(
                            HypothesisKind::TwoFinder(tp),
                            SamplePlane::RawL0,
                            "tier1c-l2-two-finder-ph",
                            gen.wrapping_add(375_000 + idx as u64 * 13),
                            false,
                            0.64 - (idx as f64 * 0.05),
                        );
                        if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                            self.scheduler.push_hypothesis(ht);
                        }
                    }
                }
                None
            }

            SensorChannel::OccludedPoseGraphK2K1K0 => {
                self.ensure_l0_binary(width, height, tile);
                let sweep_gate_us = (2_400 * pixels as u64) / 1_000_000 + 700;
                if budget.can_afford_us(sweep_gate_us) {
                    self.ensure_inverted(width, height, tile);
                }
                if budget.can_afford_us(
                    SensorChannel::RetinexAndDualToneHdr.estimated_cost_us_for_pixels(pixels),
                ) {
                    self.ensure_retinex_and_hdr(width, height, gen);
                }

                // 1. Unified `k = 2` radiometrically-ranked TwoFinderPose across Raw, Retinex, HDR, & Inverted!
                if raw_l0_finders.is_empty() && budget.can_afford_us(sweep_gate_us) {
                    *raw_l0_finders = harvest_single_plane_finders(&self.binary, width, height, 0);
                }
                let mut combined_norm = raw_l0_finders.clone();
                for cf in coarse_finders.iter().copied() {
                    if !combined_norm
                        .iter()
                        .any(|e| (e.cx - cf.cx).hypot(e.cy - cf.cy) < e.size.max(cf.size) * 0.35)
                    {
                        combined_norm.push(cf);
                    }
                }
                if combined_norm.len() >= 2 {
                    let two_raw =
                        propose_two_finder_poses(&combined_norm, &self.gray, width, height, 6);
                    for (idx, tp) in two_raw.into_iter().enumerate() {
                        let ht = HypothesisTask::new(
                            HypothesisKind::TwoFinder(tp),
                            SamplePlane::RawL0,
                            "tier2-two-finder",
                            gen.wrapping_add(400_000 + idx as u64 * 13),
                            false,
                            0.66 - (idx as f64 * 0.04),
                        );
                        if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                            self.scheduler.push_hypothesis(ht);
                        }
                    }
                }

                let (ret_bin, hdr_bin) =
                    PYRAMID.with_borrow(|p| (p.ret_bin_1x.clone(), p.hdr_bin_1x.clone()));
                if ret_bin.len() == pixels
                    && self.ret_gray.len() == pixels
                    && budget.can_afford_us(sweep_gate_us)
                {
                    let ret_cands = harvest_single_plane_finders(&ret_bin, width, height, 0);
                    let two_ret =
                        propose_two_finder_poses(&ret_cands, &self.ret_gray, width, height, 5);
                    for (idx, tp) in two_ret.into_iter().enumerate() {
                        let ht = HypothesisTask::new(
                            HypothesisKind::TwoFinder(tp),
                            SamplePlane::RetinexL0,
                            "tier2-two-finder-retinex",
                            gen.wrapping_add(410_000 + idx as u64 * 13),
                            false,
                            0.64 - (idx as f64 * 0.04),
                        );
                        if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                            self.scheduler.push_hypothesis(ht);
                        }
                    }

                    // Inverted Retinex (`qr-inv` under deep shadow/glare)
                    if self.inv_ret_gray.len() == pixels && budget.can_afford_us(sweep_gate_us) {
                        let inv_rb: Vec<u8> = ret_bin.iter().map(|&b| b ^ 0xFF).collect();
                        let inv_rcands = harvest_single_plane_finders(&inv_rb, width, height, 1);
                        let inv_rposes = select_top_three_finder_poses_with_frame(
                            &inv_rcands,
                            Some((&self.inv_ret_gray, width, height)),
                            4,
                        );
                        for (idx, pose) in inv_rposes.into_iter().enumerate() {
                            let ht = HypothesisTask::new(
                                HypothesisKind::ThreeFinder(pose),
                                SamplePlane::InvertedRetinexL0,
                                "tier2-inverted-retinex",
                                gen.wrapping_add(415_000 + idx as u64 * 17),
                                false,
                                0.66 - (idx as f64 * 0.05),
                            );
                            if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                                self.scheduler.push_hypothesis(ht);
                            }
                        }
                    }
                }
                if hdr_bin.len() == pixels
                    && self.hdr_gray.len() == pixels
                    && budget.can_afford_us(sweep_gate_us)
                {
                    let hdr_cands = harvest_single_plane_finders(&hdr_bin, width, height, 0);
                    let two_hdr =
                        propose_two_finder_poses(&hdr_cands, &self.hdr_gray, width, height, 5);
                    for (idx, tp) in two_hdr.into_iter().enumerate() {
                        let ht = HypothesisTask::new(
                            HypothesisKind::TwoFinder(tp),
                            SamplePlane::HdrL0,
                            "tier2-two-finder-hdr",
                            gen.wrapping_add(420_000 + idx as u64 * 13),
                            false,
                            0.63 - (idx as f64 * 0.04),
                        );
                        if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                            self.scheduler.push_hypothesis(ht);
                        }
                    }
                }

                // 2. PoseGraph Tier 2 (`k in {2, 1, 0}` + multi-octave inverted cliques)
                let tier2_gate_us = (10_500 * pixels as u64) / 1_000_000 + 3_500;
                if budget.can_afford_us(tier2_gate_us) {
                    let (tasks_t2, _) = collect_pose_graph_tasks(
                        &self.gray,
                        &self.binary,
                        &self.threshold,
                        width,
                        height,
                        gen,
                        max_cliques,
                        single_mode,
                        2,
                        sensor_scale,
                        trace,
                    );
                    for (idx, task) in tasks_t2.into_iter().enumerate() {
                        let pol = task_polarity(&task);
                        let pl = if pol == 0 {
                            SamplePlane::RawL0
                        } else {
                            SamplePlane::InvertedL0
                        };
                        enqueue_pose_graph_task(
                            &mut self.scheduler,
                            task,
                            pl,
                            "tier2-occluded-pose-graph",
                            gen.wrapping_add(430_000 + idx as u64 * 19),
                            allow_landmark && idx == 0,
                            0.60 - (idx as f64 * 0.03).min(0.24),
                            accepted_l0_quads,
                        );
                    }
                }
                None
            }

            SensorChannel::SensorHighResAndSaliency => {
                // Path A: Native `12.2MP` `L_sensor` overlapping `3x2` tile harvest (`boofcv/lots` tiny QRs!)
                if sensor_scale.has_higher_res_sensor() && max_syms > 1 {
                    let sw = view.width;
                    let sh = view.height;
                    let overlap = 240usize;
                    let mut tile_specs: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(6);
                    for ty in 0..2usize {
                        let y0 = ((ty * sh) / 2).saturating_sub(overlap / 2);
                        let y1 = ((((ty + 1) * sh) / 2) + overlap / 2).min(sh);
                        for tx in 0..3usize {
                            let x0 = ((tx * sw) / 3).saturating_sub(overlap / 2);
                            let x1 = ((((tx + 1) * sw) / 3) + overlap / 2).min(sw);
                            if x1 > x0 + 32 && y1 > y0 + 32 {
                                tile_specs.push((x0, y0, x1 - x0, y1 - y0));
                            }
                        }
                    }

                    let inv_sx = 1.0 / sensor_scale.l0_to_sensor_x;
                    let inv_sy = 1.0 / sensor_scale.l0_to_sensor_y;
                    let inv_s_avg = 0.5 * (inv_sx + inv_sy);

                    let tile_poses: Vec<Vec<ThreeFinderPose>> =
                        pool.map_indexed(&tile_specs, |t_idx, &(tx0, ty0, tw, th)| {
                            if !budget.can_afford_us(1_000) {
                                return Vec::new();
                            }
                            let tpix = tw * th;
                            let mut t_gray = vec![0u8; tpix];
                            if !extract_luma_roi(view, tx0, ty0, tw, th, &mut t_gray) {
                                return Vec::new();
                            }
                            let mut t_bin = vec![255u8; tpix];
                            let mut t_thr = vec![128.0f32; tpix];
                            let mut t_grid = ThresholdGrid::default();
                            t_grid.apply(&t_gray, tw, 16, &mut t_bin, &mut t_thr);

                            let (tasks, _) = collect_pose_graph_tasks_silent(
                                &t_gray,
                                &t_bin,
                                &t_thr,
                                tw,
                                th,
                                gen.wrapping_add(520_000 + t_idx as u64 * 97),
                                max_cliques,
                                false,
                                0,
                            );
                            let map_f = |mut f: FinderObs| -> FinderObs {
                                f.cx = (tx0 as f64 + f.cx + 0.5) * inv_sx - 0.5;
                                f.cy = (ty0 as f64 + f.cy + 0.5) * inv_sy - 0.5;
                                f.size *= inv_s_avg;
                                if let Some(ref mut cs) = f.corners {
                                    for pt in cs.iter_mut() {
                                        pt.0 = (tx0 as f64 + pt.0 + 0.5) * inv_sx - 0.5;
                                        pt.1 = (ty0 as f64 + pt.1 + 0.5) * inv_sy - 0.5;
                                    }
                                }
                                f
                            };
                            let mut out = Vec::new();
                            for tk in tasks {
                                if let PackedPoseTask::ThreeFinder { mut pose, polarity } = tk {
                                    if polarity == 0 {
                                        pose.tl = map_f(pose.tl);
                                        pose.tr = map_f(pose.tr);
                                        pose.bl = map_f(pose.bl);
                                        pose.avg_finder_px *= inv_s_avg;
                                        out.push(pose);
                                    }
                                }
                            }
                            out
                        });

                    let mut pushed = 0usize;
                    for t_list in tile_poses {
                        for pose in t_list {
                            let ht = HypothesisTask::new(
                                HypothesisKind::ThreeFinder(pose),
                                SamplePlane::RawL0,
                                "sensor-12mp-tile",
                                gen.wrapping_add(530_000 + pushed as u64 * 11),
                                allow_landmark,
                                0.80,
                            );
                            if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                                self.scheduler.push_hypothesis(ht);
                                pushed += 1;
                            }
                        }
                    }
                }

                // Path B: Bragg Periodicity + Concentric-Ring Saliency Top-3 ROI Zoom (`fillRatio = 0.05..0.15`)
                if single_mode && width.max(height) >= 640 && budget.can_afford_us(1_800) {
                    let rois = PYRAMID.with_borrow_mut(|pyr| {
                        let cnt = pyr.propose_saliency_rois(&self.gray, width, height, 3);
                        pyr.saliency_rois[..cnt * 5].to_vec()
                    });
                    for r_idx in 0..(rois.len() / 5) {
                        if !budget.can_afford_us(1_200) {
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
                        if let Some(hit) = self.try_saliency_roi_crop(
                            view,
                            sensor_scale,
                            rx0,
                            ry0,
                            rw,
                            rh,
                            width,
                            gen.wrapping_add(550_000 + r_idx as u64 * 101),
                            budget,
                        ) {
                            return Some(hit);
                        }
                    }
                }
                None
            }

            SensorChannel::SubThresholdRing5dB => {
                self.ensure_aux_denoised(width, height, gen);
                let (ring_cands, ret_rings_opt) = if width.max(height) > 720 {
                    let half_opt = PYRAMID.with_borrow_mut(|p| {
                        let _ = p.ensure_raw_octaves(&self.gray, width, height, gen);
                        let hpix = p.half_w * p.half_h;
                        if p.half_w >= 32 && p.half_h >= 32 && p.raw_half.len() == hpix {
                            let r_half = (p.ret_half.len() == hpix).then(|| p.ret_half.clone());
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
                        let rrc = ret_h
                            .map(|rh| scale_up(harvest_octagonal_ring_finders(&rh, hw, hh, 0)));
                        (rc, rrc)
                    } else {
                        (
                            harvest_octagonal_ring_finders(&self.gray, width, height, 0),
                            None,
                        )
                    }
                } else {
                    let r_opt = (self.ret_gray.len() == pixels)
                        .then(|| harvest_octagonal_ring_finders(&self.ret_gray, width, height, 0));
                    (
                        harvest_octagonal_ring_finders(&self.gray, width, height, 0),
                        r_opt,
                    )
                };

                if ring_cands.len() >= 3 {
                    let poses = select_top_three_finder_poses_with_frame(
                        &ring_cands,
                        Some((&self.aux_gray, width, height)),
                        4,
                    );
                    for (idx, pose) in poses.into_iter().enumerate() {
                        let low_ppm_ring = pose.avg_finder_px / 7.0 <= 3.1;
                        if low_ppm_ring {
                            let ht_raw = HypothesisTask::new(
                                HypothesisKind::ThreeFinder(pose),
                                SamplePlane::RawL0,
                                "tier3-subnyquist-ring-raw",
                                gen.wrapping_add(602_000 + idx as u64 * 17),
                                true,
                                0.67 - (idx as f64 * 0.05),
                            );
                            if is_task_spatially_distinct(&ht_raw, accepted_l0_quads) {
                                self.scheduler.push_hypothesis(ht_raw);
                            }
                        }
                        if !low_ppm_ring || pose.avg_finder_px / 7.0 >= 2.1 {
                            let ht = HypothesisTask::new(
                                HypothesisKind::ThreeFinder(pose),
                                SamplePlane::AuxDenoisedL0,
                                "tier3-octagonal-ring-5db",
                                gen.wrapping_add(600_000 + idx as u64 * 17),
                                false,
                                0.68 - (idx as f64 * 0.05),
                            );
                            if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                                self.scheduler.push_hypothesis(ht);
                            }
                        }
                    }
                }
                if let Some(ret_rings) = ret_rings_opt {
                    if ret_rings.len() >= 3 && self.ret_gray.len() == pixels {
                        let poses = select_top_three_finder_poses_with_frame(
                            &ret_rings,
                            Some((&self.ret_gray, width, height)),
                            3,
                        );
                        for (idx, pose) in poses.into_iter().enumerate() {
                            let ht = HypothesisTask::new(
                                HypothesisKind::ThreeFinder(pose),
                                SamplePlane::RetinexL0,
                                "tier3-retinex-ring-5db",
                                gen.wrapping_add(620_000 + idx as u64 * 17),
                                false,
                                0.65 - (idx as f64 * 0.05),
                            );
                            if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                                self.scheduler.push_hypothesis(ht);
                            }
                        }
                    }
                }
                None
            }

            SensorChannel::MorphDotMatrix => {
                let full_morph_cost = 1_800 + (17_500 * pixels as u64) / 1_000_000;
                let dot_cands =
                    if pixels > 800_000 && !budget.can_afford_us(full_morph_cost + 4_000) {
                        let half_bin = PYRAMID.with_borrow_mut(|p| {
                            if p.ensure_raw_octaves(&self.gray, width, height, gen)
                                && p.half_w >= 24
                                && p.half_h >= 24
                            {
                                Some((p.raw_bin_half.clone(), p.half_w, p.half_h))
                            } else {
                                None
                            }
                        });
                        if let Some((hb, hw, hh)) = half_bin {
                            self.aux_bin.resize(hw * hh, 255);
                            morph_close_dark(
                                &hb,
                                &mut self.morph_s1,
                                &mut self.morph_s2,
                                &mut self.aux_bin,
                                hw,
                                hh,
                                1,
                            );
                            let mut hc = harvest_single_plane_finders(&self.aux_bin, hw, hh, 0);
                            for f in &mut hc {
                                f.cx = f.cx * 2.0 + 0.5;
                                f.cy = f.cy * 2.0 + 0.5;
                                f.size *= 2.0;
                                if let Some(ref mut cs) = f.corners {
                                    for pt in cs.iter_mut() {
                                        pt.0 = pt.0 * 2.0 + 0.5;
                                        pt.1 = pt.1 * 2.0 + 0.5;
                                    }
                                }
                                *f = refine_coarse_finder_on_l0(*f, &self.gray, width, height);
                            }
                            hc
                        } else {
                            Vec::new()
                        }
                    } else {
                        self.ensure_l0_binary(width, height, tile);
                        self.ensure_aux_denoised(width, height, gen);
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
                        harvest_single_plane_finders(&self.aux_bin, width, height, 0)
                    };
                let ref_gray: &[u8] =
                    if self.aux_denoised_generation == gen && self.aux_gray.len() == pixels {
                        &self.aux_gray
                    } else {
                        &self.gray
                    };
                if dot_cands.len() >= 3 {
                    let poses = select_top_three_finder_poses_with_frame(
                        &dot_cands,
                        Some((ref_gray, width, height)),
                        5,
                    );
                    for (idx, pose) in poses.into_iter().enumerate() {
                        let ht = HypothesisTask::new(
                            HypothesisKind::ThreeFinder(pose),
                            SamplePlane::AuxDenoisedL0,
                            "tier3-morph-dot-matrix",
                            gen.wrapping_add(800_000 + idx as u64 * 19),
                            false,
                            0.72 - (idx as f64 * 0.05),
                        );
                        if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                            self.scheduler.push_hypothesis(ht);
                        }
                    }
                } else if dot_cands.len() == 2 {
                    let two_dot = propose_two_finder_poses(&dot_cands, ref_gray, width, height, 3);
                    for (idx, tp) in two_dot.into_iter().enumerate() {
                        let ht = HypothesisTask::new(
                            HypothesisKind::TwoFinder(tp),
                            SamplePlane::AuxDenoisedL0,
                            "tier3-morph-dot-two-finder",
                            gen.wrapping_add(810_000 + idx as u64 * 19),
                            false,
                            0.60 - (idx as f64 * 0.05),
                        );
                        if is_task_spatially_distinct(&ht, accepted_l0_quads) {
                            self.scheduler.push_hypothesis(ht);
                        }
                    }
                }
                None
            }

            SensorChannel::SubNyquist2xUpsample => {
                if width.max(height) <= 420 {
                    try_2x_upsample(
                        &mut self.grid,
                        &mut self.aux_bin,
                        &mut self.aux_thr,
                        &self.gray,
                        width,
                        height,
                        sensor_scale,
                        gen.wrapping_add(700_000),
                        budget,
                    )
                } else {
                    None
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_saliency_roi_crop(
        &mut self,
        view: ImageView<'_>,
        sensor_scale: SensorScale,
        rx0_l0: usize,
        ry0_l0: usize,
        rw_l0: usize,
        rh_l0: usize,
        full_l0_w: usize,
        gen: u64,
        budget: &BudgetTracker<'_>,
    ) -> Option<HitDetails> {
        // When `L_sensor` is higher resolution than `L0`, crop directly from native `L_sensor`!
        let (crop_gray, cw, ch, ox_sensor, oy_sensor, to_l0_x, to_l0_y) =
            if sensor_scale.has_higher_res_sensor() {
                let (sx0_f, sy0_f) = sensor_scale.map_l0_to_sensor(rx0_l0 as f64, ry0_l0 as f64);
                let (sx1_f, sy1_f) =
                    sensor_scale.map_l0_to_sensor((rx0_l0 + rw_l0) as f64, (ry0_l0 + rh_l0) as f64);
                let sx0 = (sx0_f.floor().max(0.0) as usize).min(view.width - 2);
                let sy0 = (sy0_f.floor().max(0.0) as usize).min(view.height - 2);
                let sx1 = (sx1_f.ceil().max(0.0) as usize).clamp(sx0 + 16, view.width);
                let sy1 = (sy1_f.ceil().max(0.0) as usize).clamp(sy0 + 16, view.height);
                let sw = sx1 - sx0;
                let sh = sy1 - sy0;
                let mut buf = vec![0u8; sw * sh];
                if sw <= 1200 && sh <= 1200 && extract_luma_roi(view, sx0, sy0, sw, sh, &mut buf) {
                    (
                        buf,
                        sw,
                        sh,
                        sx0 as f64,
                        sy0 as f64,
                        1.0 / sensor_scale.l0_to_sensor_x,
                        1.0 / sensor_scale.l0_to_sensor_y,
                    )
                } else {
                    let mut c = vec![0u8; rw_l0 * rh_l0];
                    for y in 0..rh_l0 {
                        let off = (ry0_l0 + y) * full_l0_w + rx0_l0;
                        c[y * rw_l0..(y + 1) * rw_l0].copy_from_slice(&self.gray[off..off + rw_l0]);
                    }
                    (
                        c,
                        rw_l0,
                        rh_l0,
                        rx0_l0 as f64 * sensor_scale.l0_to_sensor_x,
                        ry0_l0 as f64 * sensor_scale.l0_to_sensor_y,
                        1.0,
                        1.0,
                    )
                }
            } else {
                let mut c = vec![0u8; rw_l0 * rh_l0];
                for y in 0..rh_l0 {
                    let off = (ry0_l0 + y) * full_l0_w + rx0_l0;
                    c[y * rw_l0..(y + 1) * rw_l0].copy_from_slice(&self.gray[off..off + rw_l0]);
                }
                (c, rw_l0, rh_l0, rx0_l0 as f64, ry0_l0 as f64, 1.0, 1.0)
            };

        let id_scale = SensorScale {
            sensor_w: cw,
            sensor_h: ch,
            l0_w: cw,
            l0_h: ch,
            l0_to_sensor_x: 1.0,
            l0_to_sensor_y: 1.0,
        };
        let crop_view = ImageView::gray8(&crop_gray, cw, ch)?;
        let mut crop_bin = vec![255u8; cw * ch];
        let mut crop_thr = vec![128.0f32; cw * ch];
        self.grid
            .apply(&crop_gray, cw, 8, &mut crop_bin, &mut crop_thr);
        let cands = harvest_single_plane_finders(&crop_bin, cw, ch, 0);
        let poses = select_top_three_finder_poses_with_frame(&cands, Some((&crop_gray, cw, ch)), 3);

        // `crop_gray` lives in ROI-local `(0..cw, 0..ch)` coordinates, so isolate `POSE_MEMO`
        // from full-frame `(0..width, 0..height)` keys and restore full-frame memo on return!
        struct RoiPoseMemoGuard(Vec<PosePlaneKey>);
        impl Drop for RoiPoseMemoGuard {
            fn drop(&mut self) {
                POSE_MEMO.with_borrow_mut(|m| *m = core::mem::take(&mut self.0));
            }
        }
        let saved_memo = POSE_MEMO.with_borrow_mut(core::mem::take);
        let _memo_guard = RoiPoseMemoGuard(saved_memo);

        for (idx, pose) in poses.into_iter().enumerate() {
            if !budget.can_afford_us(400) {
                break;
            }
            let mut task = HypothesisTask::new(
                HypothesisKind::ThreeFinder(pose),
                SamplePlane::RawL0,
                "tier3-saliency-roi",
                gen.wrapping_add(idx as u64 * 17),
                true,
                0.78,
            );
            loop {
                match evaluate_hypothesis_rung(
                    task, &crop_gray, crop_view, id_scale, cw, ch, budget,
                ) {
                    RungStepOutcome::Decoded(mut hit) => {
                        remap_crop_hit_coordinates(
                            &mut hit,
                            sensor_scale,
                            ox_sensor,
                            oy_sensor,
                            to_l0_x,
                            to_l0_y,
                        );
                        return Some(hit);
                    }
                    RungStepOutcome::Promote(next)
                    | RungStepOutcome::SpawnAndPromote {
                        next: Some(next), ..
                    } if budget.can_afford_us(next.rung.estimated_cost_us() / 2) => {
                        task = next;
                    }
                    _ => break,
                }
            }
        }

        if cw.max(ch) <= 520 && budget.can_afford_us(1_500) {
            if let Some(mut hit) = try_2x_upsample(
                &mut self.grid,
                &mut self.aux_bin,
                &mut self.aux_thr,
                &crop_gray,
                cw,
                ch,
                id_scale,
                gen.wrapping_add(77),
                budget,
            ) {
                hit.symbol.channel = "tier3-saliency-roi-2x";
                remap_crop_hit_coordinates(
                    &mut hit,
                    sensor_scale,
                    ox_sensor,
                    oy_sensor,
                    to_l0_x,
                    to_l0_y,
                );
                return Some(hit);
            }
        }
        None
    }
}

fn remap_crop_hit_coordinates(
    hit: &mut HitDetails,
    sensor_scale: SensorScale,
    ox_sensor: f64,
    oy_sensor: f64,
    crop_to_l0_x: f64,
    crop_to_l0_y: f64,
) {
    for i in 0..4 {
        let cx = hit.l0_corners[i].x;
        let cy = hit.l0_corners[i].y;
        if sensor_scale.has_higher_res_sensor() && crop_to_l0_x < 0.99 {
            let sx = ox_sensor + cx;
            let sy = oy_sensor + cy;
            hit.symbol.corners[i] = Point2f { x: sx, y: sy };
            hit.manifold.corners[i] = Point2f { x: sx, y: sy };
            hit.l0_corners[i] = Point2f {
                x: sx * crop_to_l0_x,
                y: sy * crop_to_l0_y,
            };
        } else {
            let lx = ox_sensor / sensor_scale.l0_to_sensor_x + cx;
            let ly = oy_sensor / sensor_scale.l0_to_sensor_y + cy;
            let (sx, sy) = sensor_scale.map_l0_to_sensor(lx, ly);
            hit.l0_corners[i] = Point2f { x: lx, y: ly };
            hit.symbol.corners[i] = Point2f { x: sx, y: sy };
            hit.manifold.corners[i] = Point2f { x: sx, y: sy };
        }
    }
}

// ==================== UNIFIED 4-RUNG HYPOTHESIS EVALUATOR (`ZERO fast_mode`!) ====================

fn evaluate_hypothesis_rung(
    mut task: HypothesisTask,
    gray: &[u8],
    sensor_view: ImageView<'_>,
    sensor_scale: SensorScale,
    width: usize,
    height: usize,
    budget: &BudgetTracker<'_>,
) -> RungStepOutcome {
    match task.rung {
        HypothesisRung::Rung0SeedProbe => {
            eval_rung0_seed_probe(task, gray, sensor_view, sensor_scale, width, height, budget)
        }
        HypothesisRung::Rung1ProjectiveAndAlign => eval_rung1_projective_and_align(
            task,
            gray,
            sensor_view,
            sensor_scale,
            width,
            height,
            budget,
        ),
        HypothesisRung::Rung2UnifiedMeshHingeDeblur => eval_rung2_unified_mesh_hinge_deblur(
            task,
            gray,
            sensor_view,
            sensor_scale,
            width,
            height,
            budget,
        ),
        HypothesisRung::Rung3PhaseFieldAndCylinder => {
            let out = eval_rung3_phase_field_and_cylinder(
                &mut task,
                gray,
                sensor_view,
                sensor_scale,
                width,
                height,
                budget,
            );
            match out {
                Some(hit) => RungStepOutcome::Decoded(hit),
                None => RungStepOutcome::Pruned,
            }
        }
        HypothesisRung::Rung4LatticeChartAtlas => {
            task.tried_lattice_chart = true;
            match eval_rung4_lattice_chart_atlas(
                &mut task,
                gray,
                sensor_scale,
                width,
                height,
                budget,
            ) {
                Some(hit) => RungStepOutcome::Decoded(hit),
                None => {
                    // If promoted early from Rung 1 (`best_mesh_coords.is_empty()`), continue cleanly into Rung 2;
                    // otherwise promote into Rung 3 (`SurfaceField` + `ManifoldCalibrator`).
                    if task.best_mesh_coords.is_empty() && budget.can_afford_us(3_800) {
                        task.rung = HypothesisRung::Rung2UnifiedMeshHingeDeblur;
                        task.hit_prob = compute_posterior_hit_prob(
                            task.best_struct_ratio,
                            task.best_corner_ratio,
                            task.collinear_seed.is_some(),
                            task.best_align_corr.is_some(),
                        );
                        RungStepOutcome::Promote(task)
                    } else if budget.can_afford_us(3_600) {
                        task.rung = HypothesisRung::Rung3PhaseFieldAndCylinder;
                        task.hit_prob = compute_posterior_hit_prob(
                            task.best_struct_ratio,
                            task.best_corner_ratio,
                            task.collinear_seed.is_some(),
                            task.best_align_corr.is_some(),
                        )
                        .max(0.86);
                        RungStepOutcome::Promote(task)
                    } else {
                        RungStepOutcome::Pruned
                    }
                }
            }
        }
    }
}

/// Warps `hom` into `warped` — automatically upgrading to native `12.2MP` `L_sensor` pixels
/// whenever `plane == RawL0`, `sensor_scale.has_higher_res_sensor()`, and `src_mod_px < 4.5`!
#[allow(clippy::too_many_arguments)]
fn warp_homography_with_sensor_upgrade(
    hom: &PlanarHomography,
    plane: SamplePlane,
    gray_l0: &[u8],
    sensor_view: ImageView<'_>,
    sensor_scale: SensorScale,
    width: usize,
    height: usize,
    src_mod_px_l0: f64,
    use_bicubic: bool,
    roi_scratch: &mut Vec<u8>,
    warped: &mut Vec<u8>,
) -> bool {
    if plane == SamplePlane::RawL0 && sensor_scale.has_higher_res_sensor() && src_mod_px_l0 < 4.6 {
        if let Some((rx0, ry0, rw, rh)) = extract_native_sensor_quad_roi(
            sensor_view,
            sensor_scale,
            &hom.source_quad,
            12,
            roi_scratch,
        ) {
            let roi_r2i = translate_and_scale_rect_to_roi(
                &hom.rect_to_img,
                sensor_scale.l0_to_sensor_x,
                sensor_scale.l0_to_sensor_y,
                rx0 as f64,
                ry0 as f64,
            );
            if warp_bicubic_into(roi_scratch, rw, rh, &roi_r2i, hom.geom.output_size, warped) {
                return true;
            }
        }
    }

    if use_bicubic || src_mod_px_l0 < 3.2 {
        warp_bicubic_into(
            gray_l0,
            width,
            height,
            &hom.rect_to_img,
            hom.geom.output_size,
            warped,
        )
    } else {
        warp_perspective_into(
            gray_l0,
            width,
            height,
            &hom.rect_to_img,
            hom.geom.output_size,
            warped,
        )
    }
}

/// Warps a `33x33` control grid `coords` into `warped`, upgrading to native `L_sensor` when sub-Nyquist.
#[allow(clippy::too_many_arguments)]
fn warp_mesh_with_sensor_upgrade(
    hom: &PlanarHomography,
    coords_l0: &[f32],
    plane: SamplePlane,
    gray_l0: &[u8],
    sensor_view: ImageView<'_>,
    sensor_scale: SensorScale,
    width: usize,
    height: usize,
    src_mod_px_l0: f64,
    roi_scratch: &mut Vec<u8>,
    grid_scratch: &mut Vec<f32>,
    warped: &mut Vec<u8>,
) -> bool {
    if plane == SamplePlane::RawL0 && sensor_scale.has_higher_res_sensor() && src_mod_px_l0 < 4.6 {
        if let Some((rx0, ry0, rw, rh)) = extract_native_sensor_quad_roi(
            sensor_view,
            sensor_scale,
            &hom.source_quad,
            16,
            roi_scratch,
        ) {
            translate_and_scale_grid_to_roi(
                coords_l0,
                sensor_scale.l0_to_sensor_x,
                sensor_scale.l0_to_sensor_y,
                rx0 as f64,
                ry0 as f64,
                grid_scratch,
            );
            if warp_grid_into(
                roi_scratch,
                rw,
                rh,
                SURFACE_GRID_N,
                grid_scratch,
                hom.geom.output_size,
                warped,
            ) {
                return true;
            }
        }
    }

    warp_grid_into(
        gray_l0,
        width,
        height,
        SURFACE_GRID_N,
        coords_l0,
        hom.geom.output_size,
        warped,
    )
}

fn eval_rung0_seed_probe(
    mut task: HypothesisTask,
    gray: &[u8],
    sensor_view: ImageView<'_>,
    sensor_scale: SensorScale,
    width: usize,
    height: usize,
    budget: &BudgetTracker<'_>,
) -> RungStepOutcome {
    match task.kind.clone() {
        HypothesisKind::ThreeFinder(raw_pose) => {
            // Subpixel-refine coarse L1..L3 finder quads against L0 grayscale edges (`< 4.5 us`)
            let is_coarse = task.channel == "coarse-octaves-l3l2l1";
            let (f_tl, f_tr, f_bl) = if is_coarse {
                (
                    refine_coarse_finder_on_l0(raw_pose.tl, gray, width, height),
                    refine_coarse_finder_on_l0(raw_pose.tr, gray, width, height),
                    refine_coarse_finder_on_l0(raw_pose.bl, gray, width, height),
                )
            } else {
                (raw_pose.tl, raw_pose.tr, raw_pose.bl)
            };
            let ranked = rank_three_finder_poses(&[f_tl, f_tr, f_bl], Some((gray, width, height)));
            let (pose, runner_up_opt) = if let Some(&(s0, p0)) = ranked.first() {
                let alt = ranked
                    .get(1)
                    .and_then(|&(s1, p1)| (s0 - s1 < 1.30).then_some(p1));
                (p0, alt)
            } else {
                (raw_pose, None)
            };
            task.kind = HypothesisKind::ThreeFinder(pose);

            if !mark_pose_started_on_plane(&pose, task.plane) {
                return RungStepOutcome::Pruned;
            }

            let mut spawned_runner_up: Option<HypothesisTask> = runner_up_opt.map(|alt_p| {
                HypothesisTask::new(
                    HypothesisKind::ThreeFinder(alt_p),
                    task.plane,
                    task.channel,
                    task.generation_tag.wrapping_add(7),
                    false,
                    (task.hit_prob * 0.72).max(0.18),
                )
            });

            let src_mod_px = pose.avg_finder_px / 7.0;
            let need_sensor_upgrade = task.plane == SamplePlane::RawL0
                && sensor_scale.has_higher_res_sensor()
                && src_mod_px < 4.2;

            // 1. Zero-warp Camera-Space Landmark Fast-Path (`< 0.15ms`)
            if task.allow_landmark_fast_path && !need_sensor_upgrade {
                if let Some((dec, hom, soft)) = try_landmark_fast_path(&pose, gray, width, height) {
                    budget.record_evaluation();
                    return RungStepOutcome::Decoded(build_planar_hit_details(
                        dec,
                        &hom,
                        soft,
                        sensor_scale,
                        task.channel,
                    ));
                }
            }

            // 2. Sub-Nyquist Direct Lattice Sampler (`1.0..2.4 px/mod`) when no higher-res sensor exists
            if src_mod_px <= 2.40 && !need_sensor_upgrade {
                if let Some((dec, hom, soft)) =
                    try_nyquist_direct_lattice(Some(&pose), gray, width, height)
                {
                    budget.record_evaluation();
                    return RungStepOutcome::Decoded(build_planar_hit_details(
                        dec,
                        &hom,
                        soft,
                        sensor_scale,
                        task.channel,
                    ));
                }
            }

            // 3. Local Finder Golay(18,6) (`< 2 us`) + 12-Corner Collinear Radial Seed (`< 15 us`)
            let local_golay = probe_local_finder_golay_version(&pose, gray, width, height);
            let collinear_seed = estimate_collinear_radial_seed(&pose, gray, width, height);
            let primary_ver = local_golay
                .or_else(|| collinear_seed.map(|(_, cv, _)| cv))
                .unwrap_or(pose.est_version);
            task.locked_version = Some(primary_ver);
            task.golay_locked = local_golay.is_some();
            task.collinear_seed = collinear_seed;

            let q_override = collinear_seed.map(|(_, _, q)| q);
            let Some(fast_hom) = build_planar_homography(&pose, primary_ver, q_override, None)
            else {
                return RungStepOutcome::Pruned;
            };

            let mut warped = Vec::new();
            let mut roi_scratch = Vec::new();
            let mut struct_r = 0.0_f64;
            let mut corner_r = 0.0_f64;

            if warp_homography_with_sensor_upgrade(
                &fast_hom,
                task.plane,
                gray,
                sensor_view,
                sensor_scale,
                width,
                height,
                src_mod_px,
                false,
                &mut roi_scratch,
                &mut warped,
            ) {
                if let Some(out) =
                    evaluate_rectified_samplers(&warped, fast_hom.geom, true, false, false, budget)
                {
                    struct_r = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                    corner_r = out.soft.corner_finder_match_ratio(0.2);
                    if let Some(dec) = out.payload {
                        budget.record_evaluation();
                        return RungStepOutcome::Decoded(build_planar_hit_details_with_rect(
                            dec,
                            &fast_hom,
                            out.soft,
                            warped,
                            sensor_scale,
                            task.channel,
                        ));
                    }
                }
            }

            let q_cnt = usize::from(pose.tl.corners.is_some())
                + usize::from(pose.tr.corners.is_some())
                + usize::from(pose.bl.corners.is_some());
            // Wald SPRT Gate Lambda_1 (`0.18ms`): random 50/50 background texture averages `0.50 +- 0.036`!
            // Reject `q_cnt < 2` 1D-run noise triangles unless they beat coin-flip by `>= 2 sigma` (`0.57`),
            // while allowing `q_cnt >= 2` verified concentric quads down to `0.50` for curved/creased rescue!
            let min_c = if q_cnt >= 2 { 0.50 } else { 0.57 };
            let min_s = if q_cnt >= 2 { 0.48 } else { 0.56 };
            if corner_r < min_c && struct_r < min_s && collinear_seed.is_none() {
                return match spawned_runner_up.take() {
                    Some(extra) => RungStepOutcome::Promote(extra),
                    None => RungStepOutcome::Pruned,
                };
            }

            let is_macro_dust = pose.avg_finder_px >= (width.min(height) as f64) * 0.24
                && q_cnt < 3
                && struct_r < 0.50;
            if is_macro_dust {
                return RungStepOutcome::Pruned;
            }

            task.best_hom = Some(fast_hom);
            task.best_struct_ratio = struct_r;
            task.best_corner_ratio = corner_r;
            task.rung = HypothesisRung::Rung1ProjectiveAndAlign;
            let mut post =
                compute_posterior_hit_prob(struct_r, corner_r, collinear_seed.is_some(), false);
            // Boost quad-confirmed poses ONLY when 3-corner finder match confirms genuine QR anchors (`corner_r >= 0.58`)
            if q_cnt >= 2 && corner_r >= 0.58 {
                post = post.max(0.42 + 0.12 * (q_cnt as f64));
            }
            task.hit_prob = post.min(0.95);

            if let Some(extra) = spawned_runner_up.take() {
                RungStepOutcome::SpawnAndPromote {
                    extra,
                    next: Some(task),
                }
            } else {
                RungStepOutcome::Promote(task)
            }
        }

        HypothesisKind::TwoFinder(tp) => {
            let src_mod_px = tp.avg_finder_px / 7.0;
            let mut warped = Vec::new();
            let mut roi_scratch = Vec::new();
            let mut struct_r = 0.0_f64;
            let mut corner_r = 0.0_f64;

            if warp_homography_with_sensor_upgrade(
                &tp.seed_hom,
                task.plane,
                gray,
                sensor_view,
                sensor_scale,
                width,
                height,
                src_mod_px,
                false,
                &mut roi_scratch,
                &mut warped,
            ) {
                if let Some(out) = evaluate_rectified_samplers(
                    &warped,
                    tp.seed_hom.geom,
                    true,
                    false,
                    true,
                    budget,
                ) {
                    struct_r = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                    corner_r = out.soft.corner_finder_match_ratio(0.2);
                    if let Some(dec) = out.payload {
                        budget.record_evaluation();
                        return RungStepOutcome::Decoded(build_planar_hit_details_with_rect(
                            dec,
                            &tp.seed_hom,
                            out.soft,
                            warped,
                            sensor_scale,
                            task.channel,
                        ));
                    }
                }
            }

            let both_quads = tp.first.corners.is_some() && tp.second.corners.is_some();
            // Random 50/50 clutter averages `struct_r = 0.50`; genuine `k = 2` pins 2 of 3 finders (`>= 0.56`)!
            if !(both_quads && (corner_r >= 0.52 || struct_r >= 0.52))
                && corner_r < 0.57
                && struct_r < 0.56
            {
                return RungStepOutcome::Pruned;
            }
            task.best_hom = Some(tp.seed_hom);
            task.best_struct_ratio = struct_r;
            task.best_corner_ratio = corner_r;
            task.rung = HypothesisRung::Rung1ProjectiveAndAlign;
            let k2_boost = if both_quads && corner_r >= 0.56 {
                (0.45 + 0.48 * corner_r).clamp(0.50, 0.82)
            } else {
                0.42
            };
            task.hit_prob =
                compute_posterior_hit_prob(struct_r, corner_r, false, false).max(k2_boost);
            RungStepOutcome::Promote(task)
        }

        HypothesisKind::DirectChart {
            version,
            img_to_rect,
            geom,
        } => {
            let Some(rect_to_img) = invert_3x3(&img_to_rect) else {
                return RungStepOutcome::Pruned;
            };
            let Some(hom) = direct_chart_to_homography(version, img_to_rect, rect_to_img, geom)
            else {
                return RungStepOutcome::Pruned;
            };
            let mut warped = Vec::new();
            let mut struct_r = 0.0_f64;
            if warp_bicubic_into(
                gray,
                width,
                height,
                &rect_to_img,
                geom.output_size,
                &mut warped,
            ) {
                if let Some(out) =
                    evaluate_rectified_samplers(&warped, geom, true, false, true, budget)
                {
                    struct_r = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                    if let Some(dec) = out.payload {
                        budget.record_evaluation();
                        return RungStepOutcome::Decoded(build_planar_hit_details_with_rect(
                            dec,
                            &hom,
                            out.soft,
                            warped,
                            sensor_scale,
                            task.channel,
                        ));
                    }
                }
            }
            if struct_r < 0.54 {
                return RungStepOutcome::Pruned;
            }
            task.best_hom = Some(hom);
            task.best_struct_ratio = struct_r;
            task.rung = HypothesisRung::Rung1ProjectiveAndAlign;
            task.hit_prob = (struct_r * 1.1).clamp(0.32, 0.78);
            RungStepOutcome::Promote(task)
        }
    }
}

fn eval_rung1_projective_and_align(
    mut task: HypothesisTask,
    gray: &[u8],
    sensor_view: ImageView<'_>,
    sensor_scale: SensorScale,
    width: usize,
    height: usize,
    budget: &BudgetTracker<'_>,
) -> RungStepOutcome {
    match task.kind.clone() {
        HypothesisKind::ThreeFinder(pose) => {
            let mut primary_ver = task.locked_version.unwrap_or(pose.est_version);
            let mut golay_locked = task.golay_locked;
            let src_mod_px = pose.avg_finder_px / 7.0;

            let Some(seed_hom0) = build_planar_homography(&pose, primary_ver, None, None) else {
                return RungStepOutcome::Pruned;
            };
            let refined_quad = refine_outer_quad_by_projection_with_budget(
                &pose,
                &seed_hom0,
                gray,
                width,
                height,
                task.generation_tag,
                Some(budget),
            );
            task.refined_quad = refined_quad;

            let golay_probe_hom = build_planar_homography(
                &pose,
                primary_ver,
                task.collinear_seed.map(|(_, _, q)| q).or(refined_quad),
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
                    task.locked_version = Some(primary_ver);
                    task.golay_locked = true;
                }
            }

            let mut cand_versions: Vec<Version> = Vec::with_capacity(5);
            cand_versions.push(primary_ver);
            if pose.est_version != primary_ver && !golay_locked {
                cand_versions.push(pose.est_version);
            }
            let deltas: &[i16] = if golay_locked {
                &[-1, 1]
            } else {
                &[1, -1, 2, -2]
            };
            for &dv in deltas {
                let vn = (primary_ver.0 as i16 + dv).clamp(1, 40) as u8;
                let v = Version(vn);
                if !cand_versions.contains(&v) {
                    cand_versions.push(v);
                }
            }
            let max_vers = if golay_locked { 2 } else { 4 };
            cand_versions.truncate(max_vers);

            let mut warped = Vec::new();
            let mut roi_scratch = Vec::new();
            let mut best_hom = task.best_hom.unwrap_or(golay_probe_hom);
            let mut best_struct = task.best_struct_ratio;
            let mut best_corner = task.best_corner_ratio;
            let mut best_align = task.best_align_corr;

            let mut v_idx = 0usize;
            while v_idx < cand_versions.len() {
                if !budget.has_time_budget() {
                    break;
                }
                let ver = cand_versions[v_idx];
                let quad_opts: [Option<[(f64, f64); 4]>; 2] =
                    if refined_quad.is_some() && v_idx == 0 {
                        [refined_quad, None]
                    } else {
                        [refined_quad, refined_quad]
                    };
                let n_qopts = if refined_quad.is_some() && v_idx == 0 {
                    2
                } else {
                    1
                };

                for &q_opt in &quad_opts[..n_qopts] {
                    let Some(hom) = build_planar_homography(&pose, ver, q_opt, None) else {
                        continue;
                    };
                    if !warp_homography_with_sensor_upgrade(
                        &hom,
                        task.plane,
                        gray,
                        sensor_view,
                        sensor_scale,
                        width,
                        height,
                        src_mod_px,
                        false,
                        &mut roi_scratch,
                        &mut warped,
                    ) {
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
                        evaluate_rectified_samplers(&warped, hom.geom, true, false, false, budget)
                    {
                        let ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                        let cf_ratio = out.soft.corner_finder_match_ratio(0.2);
                        if ratio >= 0.56 && cf_ratio >= 0.66 && !task.recorded_eval {
                            budget.record_evaluation();
                            task.recorded_eval = true;
                        }
                        if let Some(dec) = out.payload {
                            if !task.recorded_eval {
                                budget.record_evaluation();
                            }
                            return RungStepOutcome::Decoded(build_planar_hit_details_with_rect(
                                dec,
                                &hom,
                                out.soft,
                                warped,
                                sensor_scale,
                                task.channel,
                            ));
                        }
                        if ratio > best_struct {
                            best_struct = ratio;
                            best_corner = cf_ratio;
                            best_hom = hom;
                        } else if (ratio - best_struct).abs() < 0.02 && cf_ratio > best_corner {
                            best_corner = cf_ratio;
                        }
                    }

                    // Camera-space + Rectified-space Annex E `5x5` Bottom-Right Alignment Lock (`V2..V40`)
                    if ver.0 >= 2 && budget.has_time_budget() {
                        let mut align_cand: Option<((f64, f64), (f64, f64))> = None;
                        if let Some((rect_pt, mod_pt)) =
                            locate_bottom_right_alignment(&warped, hom.geom, ver)
                        {
                            if let Some(src_pt) =
                                map_homography(&hom.rect_to_img, rect_pt.0, rect_pt.1)
                            {
                                align_cand = Some((src_pt, mod_pt));
                            }
                        }
                        // Wide `+-8.5`-module camera-space concentric ring fallback when crease/curve threw alignment off rectified window!
                        if align_cand.is_none() {
                            if let Some(&last_c) = ver.alignment_centers().last() {
                                let target_m = (f64::from(last_c) + 0.5, f64::from(last_c) + 0.5);
                                let off = hom.geom.content_offset;
                                let pitch = hom.geom.module_pitch;
                                let cam_found = detect_camera_space_alignments(
                                    ver,
                                    |mu, mv| {
                                        if (mu - target_m.0).abs() > 2.0
                                            || (mv - target_m.1).abs() > 2.0
                                        {
                                            // Still supply local Jacobian `(mu+1, mv)` / `(mu, mv+1)` around `target_m`!
                                            if (mu - target_m.0).abs() <= 2.5
                                                && (mv - target_m.1).abs() <= 2.5
                                            {
                                                map_homography(
                                                    &hom.rect_to_img,
                                                    off + mu * pitch,
                                                    off + mv * pitch,
                                                )
                                            } else {
                                                None
                                            }
                                        } else {
                                            map_homography(
                                                &hom.rect_to_img,
                                                off + mu * pitch,
                                                off + mv * pitch,
                                            )
                                        }
                                    },
                                    gray,
                                    width,
                                    height,
                                    8.5,
                                );
                                if let Some(&(m_pt, s_pt, _)) = cam_found.first() {
                                    align_cand = Some((s_pt, m_pt));
                                }
                            }
                        }

                        if let Some((src_pt, mod_pt)) = align_cand {
                            let cur_align = Some((src_pt, mod_pt));
                            for a_hom_opt in [
                                build_planar_homography(&pose, ver, q_opt, cur_align),
                                build_center_alignment_homography(&pose, ver, src_pt, mod_pt),
                            ] {
                                let Some(a_hom) = a_hom_opt else {
                                    continue;
                                };
                                if warp_homography_with_sensor_upgrade(
                                    &a_hom,
                                    task.plane,
                                    gray,
                                    sensor_view,
                                    sensor_scale,
                                    width,
                                    height,
                                    src_mod_px,
                                    true,
                                    &mut roi_scratch,
                                    &mut warped,
                                ) {
                                    if let Some(out) = evaluate_rectified_samplers(
                                        &warped, a_hom.geom, true, false, false, budget,
                                    ) {
                                        let ratio = out.struct_matches as f64
                                            / (out.struct_max.max(1) as f64);
                                        let cf_ratio = out.soft.corner_finder_match_ratio(0.2);
                                        if let Some(dec) = out.payload {
                                            if !task.recorded_eval {
                                                budget.record_evaluation();
                                            }
                                            return RungStepOutcome::Decoded(
                                                build_mesh_hit_details(
                                                    dec,
                                                    &a_hom,
                                                    out.soft,
                                                    warped,
                                                    Vec::new(),
                                                    0.0,
                                                    0.0,
                                                    cur_align,
                                                    sensor_scale,
                                                    task.channel,
                                                ),
                                            );
                                        }
                                        if ratio >= best_struct {
                                            best_struct = ratio;
                                            best_corner = best_corner.max(cf_ratio);
                                            best_hom = a_hom;
                                            best_align = cur_align;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                v_idx += 1;
            }

            // Wald SPRT Gate Lambda_2: prune non-QR 1D-run clutter (`E[H0] = 0.50`) while allowing
            // `q_cnt >= 2` verified concentric 4-corner quad poses (curved bottles, sharp creases, barrel distortion)
            // into `Rung 2` & `Rung 3`!
            let q_cnt = usize::from(pose.tl.corners.is_some())
                + usize::from(pose.tr.corners.is_some())
                + usize::from(pose.bl.corners.is_some());
            let passes_l2 = (q_cnt >= 2 && (best_corner >= 0.52 || best_struct >= 0.44))
                || (best_struct >= 0.57 && best_corner >= 0.58)
                || best_struct >= 0.59
                || task.collinear_seed.is_some();
            if !passes_l2 {
                return RungStepOutcome::Pruned;
            }
            if !task.recorded_eval {
                budget.record_evaluation();
                task.recorded_eval = true;
            }

            task.best_hom = Some(best_hom);
            task.best_struct_ratio = best_struct;
            task.best_corner_ratio = best_corner;
            task.best_align_corr = best_align;
            // Smith's Rule fast escalation: when ALL 3 finders have verified concentric quads
            // (`q_cnt == 3`) at sharp module pitch (`>= 4.0 px/mod`) yet flat interior structure is
            // disrupted (`best_struct < 0.72`), try fast `Rung4LatticeChartAtlas` (`~6 ms`) BEFORE
            // `Rung2`'s `80 ms` 256^2 OTF blind deblur!
            if q_cnt == 3
                && !task.tried_lattice_chart
                && src_mod_px >= 4.0
                && best_struct < 0.72
                && budget.can_afford_us(2_200)
            {
                task.rung = HypothesisRung::Rung4LatticeChartAtlas;
                task.hit_prob = 0.96;
            } else {
                task.rung = HypothesisRung::Rung2UnifiedMeshHingeDeblur;
                task.hit_prob = compute_posterior_hit_prob(
                    best_struct,
                    best_corner,
                    task.collinear_seed.is_some(),
                    best_align.is_some(),
                );
            }
            RungStepOutcome::Promote(task)
        }

        HypothesisKind::TwoFinder(tp) => {
            let src_mod_px = tp.avg_finder_px / 7.0;
            let mut try_vers = Vec::with_capacity(3);
            try_vers.push(tp.est_version);
            if let Some(vm) = Version::new(tp.est_version.0.saturating_sub(1)) {
                if !try_vers.contains(&vm) {
                    try_vers.push(vm);
                }
            }
            if let Some(vp) = Version::new(tp.est_version.0 + 1) {
                if !try_vers.contains(&vp) {
                    try_vers.push(vp);
                }
            }

            let mut warped = Vec::new();
            let mut roi_scratch = Vec::new();
            let mut best_hom = task.best_hom.unwrap_or(tp.seed_hom);
            let mut best_struct = task.best_struct_ratio;
            let mut best_corner = task.best_corner_ratio;
            let mut best_align = None;

            for (vi, ver) in try_vers.into_iter().enumerate() {
                if !budget.can_afford_us(350) {
                    break;
                }
                let Some((closed_hom, br_al)) = refine_two_finder_pose_in_camera_space(
                    &tp,
                    ver,
                    gray,
                    width,
                    height,
                    task.generation_tag.wrapping_add(vi as u64 * 13),
                    Some(budget),
                ) else {
                    continue;
                };
                if warp_homography_with_sensor_upgrade(
                    &closed_hom,
                    task.plane,
                    gray,
                    sensor_view,
                    sensor_scale,
                    width,
                    height,
                    src_mod_px,
                    true,
                    &mut roi_scratch,
                    &mut warped,
                ) {
                    if let Some(out) = evaluate_rectified_samplers(
                        &warped,
                        closed_hom.geom,
                        true,
                        false,
                        true,
                        budget,
                    ) {
                        let ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                        let cf_ratio = out.soft.corner_finder_match_ratio(0.2);
                        if ratio >= 0.44 && !task.recorded_eval {
                            budget.record_evaluation();
                            task.recorded_eval = true;
                        }
                        if let Some(dec) = out.payload {
                            if !task.recorded_eval {
                                budget.record_evaluation();
                            }
                            return RungStepOutcome::Decoded(build_mesh_hit_details(
                                dec,
                                &closed_hom,
                                out.soft,
                                warped,
                                Vec::new(),
                                0.0,
                                0.0,
                                br_al,
                                sensor_scale,
                                task.channel,
                            ));
                        }
                        if ratio >= best_struct {
                            best_struct = ratio;
                            best_corner = best_corner.max(cf_ratio);
                            best_hom = closed_hom;
                            best_align = br_al;
                        }
                    }
                }
            }

            let both_quads = tp.first.corners.is_some() && tp.second.corners.is_some();
            if !(both_quads && best_struct >= 0.52 && best_corner >= 0.55) && best_struct < 0.57 {
                return RungStepOutcome::Pruned;
            }
            if !task.recorded_eval {
                budget.record_evaluation();
                task.recorded_eval = true;
            }
            task.best_hom = Some(best_hom);
            task.best_struct_ratio = best_struct;
            task.best_corner_ratio = best_corner;
            task.best_align_corr = best_align;
            task.rung = HypothesisRung::Rung2UnifiedMeshHingeDeblur;
            task.hit_prob =
                compute_posterior_hit_prob(best_struct, best_corner, false, best_align.is_some());
            RungStepOutcome::Promote(task)
        }

        HypothesisKind::DirectChart {
            version,
            img_to_rect,
            geom,
        } => {
            let base_qr_size = version.matrix_size() as f64;
            let mut try_vers = vec![version];
            if let Some(vm) = Version::new(version.0.saturating_sub(1)) {
                if !try_vers.contains(&vm) {
                    try_vers.push(vm);
                }
            }
            if let Some(vp) = Version::new(version.0 + 1) {
                if !try_vers.contains(&vp) {
                    try_vers.push(vp);
                }
            }

            let mut warped = Vec::new();
            let mut best_hom = task.best_hom;
            let mut best_struct = task.best_struct_ratio;

            for (vi, ver) in try_vers.into_iter().enumerate() {
                if vi > 0 && !budget.has_time_budget() {
                    break;
                }
                let qr_size = ver.matrix_size();
                let nf = qr_size as f64;
                let scale = nf / base_qr_size;
                let off = geom.content_offset;
                let pitch = geom.module_pitch;
                let output_size = (nf * pitch + 2.0 * off).round() as usize;
                if !(21..=1600).contains(&output_size) {
                    continue;
                }
                let cur_t = if ver == version {
                    img_to_rect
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
                let cur_geom = RectifiedGeom {
                    output_size,
                    content_offset: off,
                    module_pitch: pitch,
                    qr_size,
                };
                let Some(hom) = direct_chart_to_homography(ver, cur_t, rect_to_img, cur_geom)
                else {
                    continue;
                };
                if warp_bicubic_into(gray, width, height, &rect_to_img, output_size, &mut warped) {
                    if let Some(out) =
                        evaluate_rectified_samplers(&warped, cur_geom, false, vi == 0, true, budget)
                    {
                        let ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                        if ratio >= 0.44 && !task.recorded_eval {
                            budget.record_evaluation();
                            task.recorded_eval = true;
                        }
                        if let Some(dec) = out.payload {
                            if !task.recorded_eval {
                                budget.record_evaluation();
                            }
                            return RungStepOutcome::Decoded(build_planar_hit_details_with_rect(
                                dec,
                                &hom,
                                out.soft,
                                warped,
                                sensor_scale,
                                task.channel,
                            ));
                        }
                        if ratio >= best_struct {
                            best_struct = ratio;
                            best_hom = Some(hom);
                        }
                    }
                }
            }

            if best_struct < 0.56 || best_hom.is_none() {
                return RungStepOutcome::Pruned;
            }
            task.best_hom = best_hom;
            task.best_struct_ratio = best_struct;
            // DirectChart has no finder quads for LandmarkMesh, so jump straight to Rung 3 SurfaceField!
            task.rung = HypothesisRung::Rung3PhaseFieldAndCylinder;
            task.hit_prob = (best_struct * 1.15).clamp(0.35, 0.85);
            RungStepOutcome::Promote(task)
        }
    }
}

fn eval_rung2_unified_mesh_hinge_deblur(
    mut task: HypothesisTask,
    gray: &[u8],
    sensor_view: ImageView<'_>,
    sensor_scale: SensorScale,
    width: usize,
    height: usize,
    budget: &BudgetTracker<'_>,
) -> RungStepOutcome {
    let Some(best_hom) = task.best_hom else {
        return RungStepOutcome::Pruned;
    };
    let missing_finders = !matches!(task.kind, HypothesisKind::ThreeFinder(_));
    let src_mod_px = match &task.kind {
        HypothesisKind::ThreeFinder(p) => p.avg_finder_px / 7.0,
        HypothesisKind::TwoFinder(tp) => tp.avg_finder_px / 7.0,
        HypothesisKind::DirectChart { geom, .. } => geom.module_pitch,
    };

    let mut warped = Vec::new();
    let mut roi_scratch = Vec::new();
    let mut grid_scratch = Vec::new();

    // 2A. Full Deep Stage-IV Evaluation (`Low-SNR` + `Dynamic Timing` + `Macroblock` + `4-Phase` + `Tent-Hinge` + `OSD-2`)
    if warp_homography_with_sensor_upgrade(
        &best_hom,
        task.plane,
        gray,
        sensor_view,
        sensor_scale,
        width,
        height,
        src_mod_px,
        true,
        &mut roi_scratch,
        &mut warped,
    ) {
        if let Some(out) = evaluate_rectified_samplers(
            &warped,
            best_hom.geom,
            false,
            true,
            missing_finders,
            budget,
        ) {
            let ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
            task.best_struct_ratio = task.best_struct_ratio.max(ratio);
            if let Some(dec) = out.payload {
                return RungStepOutcome::Decoded(build_mesh_hit_details(
                    dec,
                    &best_hom,
                    out.soft,
                    warped,
                    Vec::new(),
                    0.0,
                    0.0,
                    task.best_align_corr,
                    sensor_scale,
                    task.channel,
                ));
            }
        }
    }

    if !budget.can_afford_us(1_100) {
        return RungStepOutcome::Pruned;
    }

    // 2B. Unified Landmark Mesh (`V1..V40` Camera-Space Multi-Alignment Multigrid + 2D Viterbi + Closed-Form C^0 Hinge Homology!)
    let (three_opt, two_opt, para_hom_opt) = match &task.kind {
        HypothesisKind::ThreeFinder(p) => {
            let pq = compute_uncollapsed_para_quad(p);
            let p4_diff =
                (best_hom.source_quad[2].0 - pq[2].0).hypot(best_hom.source_quad[2].1 - pq[2].1);
            let ph = if p4_diff > 2.2 * src_mod_px {
                build_planar_homography(p, best_hom.version, Some(pq), task.best_align_corr)
            } else {
                None
            };
            (Some(p), None, ph)
        }
        HypothesisKind::TwoFinder(tp) => (None, Some(tp), None),
        HypothesisKind::DirectChart { .. } => (None, None, None),
    };

    // Build candidate homographies for unified mesh (`best_hom`, optional radial-collinear `r_hom`, optional uncollapsed `para_hom`)
    let mut mesh_homs: Vec<(PlanarHomography, Option<(f64, [(f64, f64); 4])>)> =
        Vec::with_capacity(3);
    if let (Some(p), Some((col_k1, col_ver, col_quad))) = (three_opt, task.collinear_seed) {
        let ver_r = if task.golay_locked {
            best_hom.version
        } else {
            col_ver
        };
        if let Some(r_hom) = build_planar_homography(p, ver_r, Some(col_quad), None) {
            mesh_homs.push((r_hom, Some((col_k1, col_quad))));
        }
    }
    mesh_homs.push((best_hom, None));
    if let Some(ph) = para_hom_opt {
        mesh_homs.push((ph, None));
    }

    let mut best_mesh_coords = Vec::new();
    let mut best_mesh_k1 = 0.0_f64;

    // 2B-0. Analytic 12-Corner Fitzgibbon Radial Barrel Chart (`< 0.01ms`, exact for `Axis 5` & `Axis 20: V16..V40`!)
    if let (Some(p), Some((col_k1, col_ver, col_quad))) = (three_opt, task.collinear_seed) {
        let ver_r = if task.golay_locked {
            best_hom.version
        } else {
            col_ver
        };
        if let Some(r_hom) = build_planar_homography(p, ver_r, Some(col_quad), None) {
            if let Some(rad_coords) = build_pure_radial_barrel_grid(
                p,
                &r_hom,
                col_k1,
                task.best_align_corr,
                width,
                height,
            ) {
                if warp_mesh_with_sensor_upgrade(
                    &r_hom,
                    &rad_coords,
                    task.plane,
                    gray,
                    sensor_view,
                    sensor_scale,
                    width,
                    height,
                    src_mod_px,
                    &mut roi_scratch,
                    &mut grid_scratch,
                    &mut warped,
                ) {
                    if let Some(out) =
                        evaluate_rectified_samplers(&warped, r_hom.geom, false, true, false, budget)
                    {
                        let ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                        if let Some(dec) = out.payload {
                            return RungStepOutcome::Decoded(build_mesh_hit_details(
                                dec,
                                &r_hom,
                                out.soft,
                                warped,
                                rad_coords,
                                col_k1,
                                0.0,
                                task.best_align_corr,
                                sensor_scale,
                                task.channel,
                            ));
                        }
                        if ratio >= task.best_struct_ratio {
                            task.best_struct_ratio = ratio;
                            task.best_hom = Some(r_hom);
                            best_mesh_coords = rad_coords;
                            best_mesh_k1 = col_k1;
                        }
                    }
                }
            }
        }
    }

    for (m_idx, (m_hom, rad_seed)) in mesh_homs.into_iter().enumerate() {
        if m_idx > 0 && !budget.has_time_budget() {
            break;
        }
        if let Some(umesh) =
            build_unified_landmark_mesh(three_opt, two_opt, &m_hom, rad_seed, gray, width, height)
        {
            if umesh.br_alignment.is_some() && task.best_align_corr.is_none() {
                task.best_align_corr = umesh.br_alignment;
            }
            if warp_mesh_with_sensor_upgrade(
                &m_hom,
                &umesh.grid_coords,
                task.plane,
                gray,
                sensor_view,
                sensor_scale,
                width,
                height,
                src_mod_px,
                &mut roi_scratch,
                &mut grid_scratch,
                &mut warped,
            ) {
                if let Some(out) = evaluate_rectified_samplers(
                    &warped,
                    m_hom.geom,
                    false,
                    true,
                    missing_finders,
                    budget,
                ) {
                    let ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                    if let Some(dec) = out.payload {
                        return RungStepOutcome::Decoded(build_mesh_hit_details(
                            dec,
                            &m_hom,
                            out.soft,
                            warped,
                            umesh.grid_coords,
                            umesh.radial_k1,
                            0.0,
                            task.best_align_corr,
                            sensor_scale,
                            task.channel,
                        ));
                    }
                    if best_mesh_coords.is_empty() || ratio >= task.best_struct_ratio {
                        task.best_struct_ratio = task.best_struct_ratio.max(ratio);
                        task.best_hom = Some(m_hom);
                        best_mesh_coords = umesh.grid_coords;
                        best_mesh_k1 = umesh.radial_k1;
                    }
                }
            }
        }
    }

    // 2B-2. Exact Biharmonic Thin-Plate Spline (`\nabla^4 u = 0`) + 2D Viterbi Timing Bridge + Gauss `K = 0`
    //       Developable Ruling Propagation (`V1..V16`, `< 0.45ms` — unwraps `Axis 14` sharp C0 creases & `Axis 9b` V1 crumples!)
    if let Some(p) = three_opt {
        if best_hom.version.0 <= 16 && budget.can_afford_us(800) {
            let mut tps_homs = Vec::with_capacity(2);
            tps_homs.push(task.best_hom.unwrap_or(best_hom));
            if let Some(ph) = para_hom_opt {
                tps_homs.push(ph);
            }
            for t_hom in tps_homs {
                if !budget.has_time_budget() {
                    break;
                }
                if let Some(tps_coords) =
                    build_biharmonic_tps_grid(p, &t_hom, task.best_align_corr, gray, width, height)
                {
                    if warp_mesh_with_sensor_upgrade(
                        &t_hom,
                        &tps_coords,
                        task.plane,
                        gray,
                        sensor_view,
                        sensor_scale,
                        width,
                        height,
                        src_mod_px,
                        &mut roi_scratch,
                        &mut grid_scratch,
                        &mut warped,
                    ) {
                        if let Some(out) = evaluate_rectified_samplers(
                            &warped, t_hom.geom, false, true, false, budget,
                        ) {
                            let ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                            if let Some(dec) = out.payload {
                                return RungStepOutcome::Decoded(build_mesh_hit_details(
                                    dec,
                                    &t_hom,
                                    out.soft,
                                    warped,
                                    tps_coords,
                                    0.0,
                                    0.0,
                                    task.best_align_corr,
                                    sensor_scale,
                                    task.channel,
                                ));
                            }
                            if best_mesh_coords.is_empty() || ratio > task.best_struct_ratio {
                                task.best_struct_ratio = task.best_struct_ratio.max(ratio);
                                task.best_hom = Some(t_hom);
                                best_mesh_coords = tps_coords;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2C. Pose-Local `<= 256x256` `(Motion sinc * Defocus J1)` OTF Wiener + Moire-Notch Deblur (`< 0.85 ms`!)
    if budget.can_afford_us(900) {
        let active_hom = task.best_hom.unwrap_or(best_hom);
        let q = active_hom.source_quad;
        let min_x = q[0].0.min(q[1].0).min(q[2].0).min(q[3].0);
        let min_y = q[0].1.min(q[1].1).min(q[2].1).min(q[3].1);
        let max_x = q[0].0.max(q[1].0).max(q[2].0).max(q[3].0);
        let max_y = q[0].1.max(q[1].1).max(q[2].1).max(q[3].1);
        let pad = (src_mod_px * 3.0).ceil().clamp(8.0, 28.0) as usize;

        if min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite() {
            let rx0 = (min_x.floor().max(0.0) as usize).saturating_sub(pad);
            let ry0 = (min_y.floor().max(0.0) as usize).saturating_sub(pad);
            let rx1 = ((max_x.ceil().max(0.0) as usize) + pad).min(width - 1);
            let ry1 = ((max_y.ceil().max(0.0) as usize) + pad).min(height - 1);

            if rx1 > rx0 + 24 && ry1 > ry0 + 24 {
                let deblur_roi = CEPSTRUM.with_borrow_mut(|cep| {
                    cep.analyze_and_deblur_pose_roi(gray, width, height, rx0, ry0, rx1, ry1)
                        .map(|(d, rw, rh, _)| (d.to_vec(), rw, rh))
                });
                if let Some((d_roi, rw, rh)) = deblur_roi {
                    // Warp either the non-rigid landmark mesh or planar homography from the locally deblurred ROI!
                    let ok = if !best_mesh_coords.is_empty() {
                        translate_and_scale_grid_to_roi(
                            &best_mesh_coords,
                            1.0,
                            1.0,
                            rx0 as f64,
                            ry0 as f64,
                            &mut grid_scratch,
                        );
                        warp_grid_into(
                            &d_roi,
                            rw,
                            rh,
                            SURFACE_GRID_N,
                            &grid_scratch,
                            active_hom.geom.output_size,
                            &mut warped,
                        )
                    } else {
                        let roi_r2i = translate_and_scale_rect_to_roi(
                            &active_hom.rect_to_img,
                            1.0,
                            1.0,
                            rx0 as f64,
                            ry0 as f64,
                        );
                        warp_bicubic_into(
                            &d_roi,
                            rw,
                            rh,
                            &roi_r2i,
                            active_hom.geom.output_size,
                            &mut warped,
                        )
                    };
                    if ok {
                        if let Some(out) = evaluate_rectified_samplers(
                            &warped,
                            active_hom.geom,
                            false,
                            true,
                            missing_finders,
                            budget,
                        ) {
                            if let Some(dec) = out.payload {
                                return RungStepOutcome::Decoded(build_mesh_hit_details(
                                    dec,
                                    &active_hom,
                                    out.soft,
                                    warped,
                                    best_mesh_coords,
                                    best_mesh_k1,
                                    0.0,
                                    task.best_align_corr,
                                    sensor_scale,
                                    task.channel,
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    let has_verified_quads = match &task.kind {
        HypothesisKind::ThreeFinder(p) => {
            usize::from(p.tl.corners.is_some())
                + usize::from(p.tr.corners.is_some())
                + usize::from(p.bl.corners.is_some())
                >= 2
        }
        HypothesisKind::TwoFinder(tp) => tp.first.corners.is_some() && tp.second.corners.is_some(),
        HypothesisKind::DirectChart { .. } => false,
    };
    let rung3_gate = if has_verified_quads { 0.44 } else { 0.56 };
    if task.best_struct_ratio < rung3_gate
        && task.collinear_seed.is_none()
        && !(has_verified_quads && task.best_corner_ratio >= 0.56)
    {
        return RungStepOutcome::Pruned;
    }

    task.best_mesh_coords = best_mesh_coords;
    let avg_f_px = match &task.kind {
        HypothesisKind::ThreeFinder(p) => p.avg_finder_px,
        HypothesisKind::TwoFinder(tp) => tp.avg_finder_px,
        HypothesisKind::DirectChart { .. } => 0.0,
    };
    if !task.tried_lattice_chart && avg_f_px / 7.0 >= 2.6 && budget.can_afford_us(2_200) {
        task.rung = HypothesisRung::Rung4LatticeChartAtlas;
        task.hit_prob = if has_verified_quads { 0.95 } else { 0.78 };
    } else {
        task.rung = HypothesisRung::Rung3PhaseFieldAndCylinder;
        task.hit_prob = compute_posterior_hit_prob(
            task.best_struct_ratio,
            task.best_corner_ratio,
            task.collinear_seed.is_some(),
            task.best_align_corr.is_some(),
        )
        .max(0.86);
    }
    RungStepOutcome::Promote(task)
}

fn eval_rung3_phase_field_and_cylinder(
    task: &mut HypothesisTask,
    gray: &[u8],
    _sensor_view: ImageView<'_>,
    sensor_scale: SensorScale,
    width: usize,
    height: usize,
    budget: &BudgetTracker<'_>,
) -> Option<HitDetails> {
    let best_hom = task.best_hom?;
    let missing_finders = !matches!(task.kind, HypothesisKind::ThreeFinder(_));

    // 3A. Quadrature Itoh Phase-Locked `SurfaceField` PDE:
    //     1) Composed on top of Rung-2's `C^0` hinge / `V1..V40` multi-alignment / radial mesh (`use_existing_grid = true`),
    //     2) Direct homography phase-lock (`use_existing_grid = false, iters = 8`).
    if !task.best_mesh_coords.is_empty() && budget.can_afford_us(3_200) {
        let comp_res = SURFACE_FIELD.with_borrow_mut(|sf| {
            sf.set_existing_grid(&task.best_mesh_coords);
            let ptr = sf.solve_and_warp(
                gray,
                width,
                height,
                best_hom.geom.qr_size,
                best_hom.geom.output_size,
                best_hom.geom.content_offset,
                best_hom.geom.module_pitch,
                true,
                7,
            );
            if ptr.is_null() {
                None
            } else {
                let (basins, topo_code) =
                    sf.extract_topological_basins_and_code(best_hom.geom.qr_size);
                Some((
                    sf.warped_slice().to_vec(),
                    sf.grid_coords_slice().to_vec(),
                    basins,
                    topo_code,
                ))
            }
        });
        if let Some((pw, coords, basins, topo_code)) = comp_res {
            if let Some(out) = evaluate_rectified_samplers_with_basins_and_code(
                &pw,
                best_hom.geom,
                false,
                true,
                missing_finders,
                budget,
                &basins,
                topo_code,
            ) {
                if let Some(dec) = out.payload {
                    return Some(build_mesh_hit_details(
                        dec,
                        &best_hom,
                        out.soft,
                        pw,
                        coords,
                        task.collinear_seed.map_or(0.0, |(k1, _, _)| k1),
                        0.0,
                        task.best_align_corr,
                        sensor_scale,
                        task.channel,
                    ));
                }
            }
        }
    }

    if budget.can_afford_us(3_200) {
        let phase_res = SURFACE_FIELD.with_borrow_mut(|sf| {
            sf.set_inv_hom(&best_hom.rect_to_img);
            let ptr = sf.solve_and_warp(
                gray,
                width,
                height,
                best_hom.geom.qr_size,
                best_hom.geom.output_size,
                best_hom.geom.content_offset,
                best_hom.geom.module_pitch,
                false,
                10,
            );
            if ptr.is_null() {
                None
            } else {
                let (basins, topo_code) =
                    sf.extract_topological_basins_and_code(best_hom.geom.qr_size);
                Some((
                    sf.warped_slice().to_vec(),
                    sf.grid_coords_slice().to_vec(),
                    basins,
                    topo_code,
                ))
            }
        });
        if let Some((pw, coords, basins, topo_code)) = phase_res {
            if let Some(out) = evaluate_rectified_samplers_with_basins_and_code(
                &pw,
                best_hom.geom,
                false,
                true,
                missing_finders,
                budget,
                &basins,
                topo_code,
            ) {
                if let Some(dec) = out.payload {
                    return Some(build_mesh_hit_details(
                        dec,
                        &best_hom,
                        out.soft,
                        pw,
                        coords,
                        0.0,
                        0.0,
                        task.best_align_corr,
                        sensor_scale,
                        task.channel,
                    ));
                }
            }
        }
    }

    // 3B. `SO(2)` Oblique/Centered Cylindrical & Fisheye Radial `ManifoldCalibrator` (`ThreeFinder`)
    //     Requires >= 12ms remaining budget so `calibrate_on` never overshoots a strict realtime deadline!
    let HypothesisKind::ThreeFinder(ref pose) = task.kind else {
        return None;
    };
    if !budget.can_afford_us(12_000) {
        return None;
    }

    let src_mod_px = pose.avg_finder_px / 7.0;
    let para_quad = compute_uncollapsed_para_quad(pose);
    let p4_diff = (best_hom.source_quad[2].0 - para_quad[2].0)
        .hypot(best_hom.source_quad[2].1 - para_quad[2].1);
    let para_hom_opt = if p4_diff > 2.2 * src_mod_px {
        build_planar_homography(
            pose,
            best_hom.version,
            Some(para_quad),
            task.best_align_corr,
        )
    } else {
        None
    };

    let mut m_warped = Vec::new();
    let mut calib = ManifoldCalibrator::default();

    for target_hom in [Some(best_hom), para_hom_opt].into_iter().flatten() {
        if !budget.has_time_budget() {
            break;
        }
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
                            task.best_align_corr,
                            sensor_scale,
                            task.channel,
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
                        let (basins, topo_code) =
                            sf.extract_topological_basins_and_code(target_hom.geom.qr_size);
                        Some((
                            sf.warped_slice().to_vec(),
                            sf.grid_coords_slice().to_vec(),
                            basins,
                            topo_code,
                        ))
                    }
                });
                if let Some((pw, coords, basins, topo_code)) = comp_res {
                    if let Some(out) = evaluate_rectified_samplers_with_basins_and_code(
                        &pw,
                        target_hom.geom,
                        c_idx > 0,
                        false,
                        false,
                        budget,
                        &basins,
                        topo_code,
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
                                task.best_align_corr,
                                sensor_scale,
                                task.channel,
                            ));
                        }
                    }
                }
            }
        }
    }

    None
}

/// Rung 4: Unified `Lattice–CHART–GICT` Bottom-Up Integer Lattice Transport + Exact Min-Cut Dual
/// Persistency + CHART Rank-1 Crease Atlas + Sub-Module `SurfaceFieldSolver` PDE Handoff.
fn eval_rung4_lattice_chart_atlas(
    task: &mut HypothesisTask,
    gray: &[u8],
    sensor_scale: SensorScale,
    width: usize,
    height: usize,
    budget: &BudgetTracker<'_>,
) -> Option<HitDetails> {
    let finders: Vec<(u8, FinderObs)> = match &task.kind {
        HypothesisKind::ThreeFinder(pose) => vec![(0, pose.tl), (1, pose.tr), (2, pose.bl)],
        HypothesisKind::TwoFinder(tp) => {
            crate::lattice_transport::two_finder_pairs(tp.first, tp.second, tp.role).to_vec()
        }
        HypothesisKind::DirectChart { .. } => return None,
    };

    let state =
        crate::lattice_transport::build_lattice_transport(gray, width, height, &finders, budget)?;

    let make_geom = |qr_size: usize| -> RectifiedGeom {
        let qz = 2usize;
        let mp = crate::pose_graph::resolve_rectified_pitch(qr_size, qz);
        let out_sz = (((qr_size + qz * 2) as f64) * mp).round() as usize;
        RectifiedGeom {
            qr_size,
            output_size: out_sz,
            content_offset: (qz as f64) * mp,
            module_pitch: mp,
        }
    };

    match crate::chart_atlas::execute_lattice_chart_atlas(gray, width, height, &state, budget) {
        crate::chart_atlas::LatticeChartOutcome::Decoded(hit) => {
            let qr_size = hit.payload.version.matrix_size();
            let geom = make_geom(qr_size);
            let mut hom = task.best_hom.unwrap_or(PlanarHomography {
                version: hit.payload.version,
                geom,
                img_to_rect: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                rect_to_img: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                source_quad: hit.corners_px,
            });
            hom.version = hit.payload.version;
            hom.geom = geom;
            hom.source_quad = hit.corners_px;
            let mut rectified = Vec::new();
            let _ = warp_grid_into(
                gray,
                width,
                height,
                SURFACE_GRID_N,
                &hit.control_grid_33x33,
                geom.output_size,
                &mut rectified,
            );
            Some(build_mesh_hit_details(
                hit.payload,
                &hom,
                hit.soft_grid,
                rectified,
                hit.control_grid_33x33,
                0.0,
                0.0,
                task.best_align_corr,
                sensor_scale,
                hit.stage_tag,
            ))
        }
        crate::chart_atlas::LatticeChartOutcome::SeedPde(seed) => {
            if !budget.can_afford_us(3_200) {
                return None;
            }
            let ver = Version::from_matrix_size(seed.qr_size)?;
            let geom = make_geom(seed.qr_size);
            let missing_finders = !matches!(task.kind, HypothesisKind::ThreeFinder(_));
            let pde_res = SURFACE_FIELD.with_borrow_mut(|sf| {
                sf.set_existing_grid(&seed.control_grid_33x33);
                let ptr = sf.solve_and_warp(
                    gray,
                    width,
                    height,
                    geom.qr_size,
                    geom.output_size,
                    geom.content_offset,
                    geom.module_pitch,
                    true,
                    6,
                );
                if ptr.is_null() {
                    None
                } else {
                    let (basins, topo_code) = sf.extract_topological_basins_and_code(geom.qr_size);
                    Some((
                        sf.warped_slice().to_vec(),
                        sf.grid_coords_slice().to_vec(),
                        basins,
                        topo_code,
                    ))
                }
            });
            if let Some((pw, coords, basins, topo_code)) = pde_res {
                if let Some(out) = evaluate_rectified_samplers_with_basins_and_code(
                    &pw,
                    geom,
                    false,
                    true,
                    missing_finders,
                    budget,
                    &basins,
                    topo_code,
                ) {
                    if let Some(dec) = out.payload {
                        let mut hom = task.best_hom.unwrap_or(PlanarHomography {
                            version: ver,
                            geom,
                            img_to_rect: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                            rect_to_img: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                            source_quad: seed.corners_px,
                        });
                        hom.version = dec.version;
                        hom.geom = geom;
                        hom.source_quad = seed.corners_px;
                        return Some(build_mesh_hit_details(
                            dec,
                            &hom,
                            out.soft,
                            pw,
                            coords,
                            0.0,
                            0.0,
                            task.best_align_corr,
                            sensor_scale,
                            "chart-pde-handoff",
                        ));
                    }
                }
            }
            None
        }
        crate::chart_atlas::LatticeChartOutcome::Exhausted => None,
    }
}

// ==================== POSE GRAPH & CHANNEL HELPERS ====================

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

#[inline]
fn task_polarity(t: &PackedPoseTask) -> u8 {
    match t {
        PackedPoseTask::ThreeFinder { polarity, .. }
        | PackedPoseTask::DirectHomography { polarity, .. } => *polarity,
    }
}

#[allow(clippy::too_many_arguments)]
fn enqueue_pose_graph_task(
    scheduler: &mut AnytimeScheduler,
    task: PackedPoseTask,
    plane: SamplePlane,
    channel: &'static str,
    gen_tag: u64,
    allow_landmark: bool,
    prior_prob: f64,
    accepted_l0_quads: &[[Point2f; 4]],
) {
    let kind = match task {
        PackedPoseTask::ThreeFinder { pose, .. } => HypothesisKind::ThreeFinder(pose),
        PackedPoseTask::DirectHomography {
            version,
            img_to_rect,
            geom,
            ..
        } => HypothesisKind::DirectChart {
            version,
            img_to_rect,
            geom,
        },
    };
    let ht = HypothesisTask::new(kind, plane, channel, gen_tag, allow_landmark, prior_prob);
    if is_task_spatially_distinct(&ht, accepted_l0_quads) {
        scheduler.push_hypothesis(ht);
    }
}

fn is_task_spatially_distinct(task: &HypothesisTask, accepted_l0_quads: &[[Point2f; 4]]) -> bool {
    if accepted_l0_quads.is_empty() {
        return true;
    }
    let approx = match &task.kind {
        HypothesisKind::ThreeFinder(pose) => {
            if let Some(ref h) = task.best_hom {
                quad_to_points(h.source_quad)
            } else {
                let p4x = pose.tr.cx + pose.bl.cx - pose.tl.cx;
                let p4y = pose.tr.cy + pose.bl.cy - pose.tl.cy;
                [
                    Point2f {
                        x: pose.tl.cx,
                        y: pose.tl.cy,
                    },
                    Point2f {
                        x: pose.tr.cx,
                        y: pose.tr.cy,
                    },
                    Point2f { x: p4x, y: p4y },
                    Point2f {
                        x: pose.bl.cx,
                        y: pose.bl.cy,
                    },
                ]
            }
        }
        HypothesisKind::TwoFinder(tp) => {
            let h = task.best_hom.as_ref().unwrap_or(&tp.seed_hom);
            quad_to_points(h.source_quad)
        }
        HypothesisKind::DirectChart {
            img_to_rect, geom, ..
        } => {
            let Some(inv) = invert_3x3(img_to_rect) else {
                return false;
            };
            let lo = geom.content_offset;
            let hi = (geom.output_size as f64 - geom.content_offset).max(lo + 1.0);
            let proj = |u: f64, v: f64| -> Point2f {
                let w = (inv[6] * u + inv[7] * v + inv[8]).max(1e-9);
                Point2f {
                    x: (inv[0] * u + inv[1] * v + inv[2]) / w,
                    y: (inv[3] * u + inv[4] * v + inv[5]) / w,
                }
            };
            [proj(lo, lo), proj(hi, lo), proj(hi, hi), proj(lo, hi)]
        }
    };
    is_spatially_distinct_quad(accepted_l0_quads, approx)
}

fn direct_chart_to_homography(
    version: Version,
    img_to_rect: [f64; 9],
    rect_to_img: [f64; 9],
    geom: RectifiedGeom,
) -> Option<PlanarHomography> {
    let nf = geom.qr_size as f64;
    let off = geom.content_offset;
    let pitch = geom.module_pitch;
    let p1 = map_homography(&rect_to_img, off, off)?;
    let p2 = map_homography(&rect_to_img, off + nf * pitch, off)?;
    let p4 = map_homography(&rect_to_img, off + nf * pitch, off + nf * pitch)?;
    let p3 = map_homography(&rect_to_img, off, off + nf * pitch)?;
    Some(PlanarHomography {
        version,
        geom,
        img_to_rect,
        rect_to_img,
        source_quad: [p1, p2, p4, p3],
    })
}

#[allow(clippy::too_many_arguments)]
fn collect_pose_graph_tasks_silent(
    gray: &[u8],
    binary: &[u8],
    threshold: &[f32],
    width: usize,
    height: usize,
    generation: u64,
    max_cliques: usize,
    single_mode: bool,
    tier: i32,
) -> (Vec<PackedPoseTask>, Vec<FinderObs>) {
    let (hyps, cliques, pg_nodes) = POSE_GRAPH.with_borrow_mut(|pg| {
        if tier < 0 {
            let _ = pg.extract_pose_graph_coarse(
                gray,
                width,
                height,
                generation,
                max_cliques,
                single_mode,
            );
        } else {
            let _ = pg.extract_pose_graph_tier(
                gray,
                binary,
                threshold,
                width,
                height,
                generation,
                max_cliques,
                single_mode,
                tier as usize,
            );
        }
        (
            pg.hypotheses_slice().to_vec(),
            pg.clique_finders_slice().to_vec(),
            pg.nodes_slice().to_vec(),
        )
    });

    let count = hyps.len() / HYPOTHESIS_STRIDE;
    let mut tasks = Vec::with_capacity(count);
    let mut clique_idx = 0usize;
    let all_finders: Vec<FinderObs> = pg_nodes
        .into_iter()
        .take(64)
        .map(|n| FinderObs {
            cx: n.cx,
            cy: n.cy,
            size: n.size,
            score: n.score,
            polarity: n.polarity,
            corners: n.has_quad.then(|| sort_corners_ccw(n.cx, n.cy, n.corners)),
            run_confirmed: true,
        })
        .collect();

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
                    corners: (diag >= size * 0.45).then(|| sort_corners_ccw(cx, cy, raw_c)),
                    run_confirmed: true,
                }
            };
            let f_tl = parse_f(c_base);
            let f_tr = parse_f(c_base + 12);
            let f_bl = parse_f(c_base + 24);
            if let Some(pose) = order_three_finders(&[f_tl, f_tr, f_bl]) {
                tasks.push(PackedPoseTask::ThreeFinder { pose, polarity });
            }
        } else if matches!(kind, 0..=2) {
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
    (tasks, all_finders)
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
    tier: i32,
    sensor_scale: SensorScale,
    trace: &mut S,
) -> (Vec<PackedPoseTask>, Vec<FinderObs>) {
    let (tasks, finders) = collect_pose_graph_tasks_silent(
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
    if trace.is_enabled() && !finders.is_empty() {
        let label = match tier {
            -1 => "pose-graph-coarse-l3l2l1",
            0 => "pose-graph-tier0",
            1 => "pose-graph-tier1",
            _ => "pose-graph-tier2",
        };
        trace.on_finders(label, &finders_to_trace(&finders, sensor_scale));
    }
    (tasks, finders)
}

#[allow(clippy::too_many_arguments)]
fn try_2x_upsample(
    grid: &mut ThresholdGrid,
    aux_bin: &mut Vec<u8>,
    aux_thr: &mut Vec<f32>,
    src_gray: &[u8],
    w: usize,
    h: usize,
    sensor_scale: SensorScale,
    gen: u64,
    budget: &BudgetTracker<'_>,
) -> Option<HitDetails> {
    let sample_sharp_cubic = |fx: f64, fy: f64| -> u8 {
        let ix = fx.floor() as isize;
        let iy = fy.floor() as isize;
        let tx = (fx - ix as f64) as f32;
        let ty = (fy - iy as f64) as f32;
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
        if uw > 1080 || uh > 1080 || !budget.can_afford_us(1_000) {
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
        let Some(up_view) = ImageView::gray8(&up_gray, uw, uh) else {
            continue;
        };
        let up_scale = SensorScale {
            sensor_w: uw,
            sensor_h: uh,
            l0_w: uw,
            l0_h: uh,
            l0_to_sensor_x: 1.0,
            l0_to_sensor_y: 1.0,
        };
        aux_bin.resize(upix, 255);
        aux_thr.resize(upix, 128.0);
        grid.apply(&up_gray, uw, 8, aux_bin, aux_thr);
        let cands = harvest_single_plane_finders(aux_bin, uw, uh, 0);
        let poses = select_top_three_finder_poses_with_frame(&cands, Some((&up_gray, uw, uh)), 3);

        for (idx, pose) in poses.into_iter().enumerate() {
            let mut task = HypothesisTask::new(
                HypothesisKind::ThreeFinder(pose),
                SamplePlane::RawL0,
                "tier3-nyquist-2x",
                gen.wrapping_add((sc * 100 + idx) as u64),
                true,
                0.76,
            );
            loop {
                match evaluate_hypothesis_rung(task, &up_gray, up_view, up_scale, uw, uh, budget) {
                    RungStepOutcome::Decoded(mut hit) => {
                        for i in 0..4 {
                            let lx = hit.l0_corners[i].x * inv_s;
                            let ly = hit.l0_corners[i].y * inv_s;
                            let (sx, sy) = sensor_scale.map_l0_to_sensor(lx, ly);
                            hit.l0_corners[i] = Point2f { x: lx, y: ly };
                            hit.symbol.corners[i] = Point2f { x: sx, y: sy };
                            hit.manifold.corners[i] = Point2f { x: sx, y: sy };
                        }
                        return Some(hit);
                    }
                    RungStepOutcome::Promote(next)
                    | RungStepOutcome::SpawnAndPromote {
                        next: Some(next), ..
                    } if budget.can_afford_us(next.rung.estimated_cost_us() / 2) => {
                        task = next;
                    }
                    _ => break,
                }
            }
        }
    }
    None
}

// ==================== PURE-RUST STAGE HELPERS ====================

#[inline]
fn l0_tile_size(width: usize, height: usize) -> usize {
    let min_side = width.min(height);
    if min_side < 360 {
        8
    } else if min_side < 800 {
        16
    } else {
        32
    }
}

fn push_distinct_hit<S: TraceSink>(
    hit: HitDetails,
    max_syms: usize,
    symbols: &mut Vec<DecodedSymbol>,
    accepted_l0_quads: &mut Vec<[Point2f; 4]>,
    recorded_trace_hit: &mut bool,
    trace_out: &mut S,
) -> bool {
    if !is_spatially_distinct_quad(accepted_l0_quads, hit.l0_corners) {
        return false;
    }
    accepted_l0_quads.push(hit.l0_corners);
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
    let ccl_quads = (0..(ccl_vec.len() / 12))
        .filter(|&i| {
            let b = i * 12;
            (ccl_vec[b + 4] - ccl_vec[b + 8]).hypot(ccl_vec[b + 5] - ccl_vec[b + 9])
                >= ccl_vec[b + 2] * 0.45
        })
        .count();
    let topo_vec = if width * height <= 640 * 480
        || (ccl_quads < 3 && (!ccl_vec.is_empty() || !run_vec.is_empty()))
    {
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

#[allow(clippy::too_many_arguments)]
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
        let size = (0.5 * (d0 + d1) / core::f64::consts::SQRT_2).max(5.0);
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

fn finders_to_trace(cands: &[FinderObs], sensor_scale: SensorScale) -> Vec<FinderPatternTrace> {
    let sc_avg = 0.5 * (sensor_scale.l0_to_sensor_x + sensor_scale.l0_to_sensor_y);
    cands
        .iter()
        .take(48)
        .map(|f| {
            let (cx, cy) = sensor_scale.map_l0_to_sensor(f.cx, f.cy);
            FinderPatternTrace {
                center: Point2f { x: cx, y: cy },
                size: f.size * sc_avg,
                score: f.score,
                polarity: f.polarity,
                corners: match f.corners {
                    Some(cs) => cs
                        .iter()
                        .map(|&(x, y)| {
                            let (sx, sy) = sensor_scale.map_l0_to_sensor(x, y);
                            Point2f { x: sx, y: sy }
                        })
                        .collect(),
                    None => Vec::new(),
                },
            }
        })
        .collect()
}

fn build_planar_hit_details(
    payload: DecodedQrPayload,
    hom: &PlanarHomography,
    soft: SoftGrid,
    sensor_scale: SensorScale,
    channel: &'static str,
) -> HitDetails {
    build_planar_hit_details_with_rect(payload, hom, soft, Vec::new(), sensor_scale, channel)
}

fn build_planar_hit_details_with_rect(
    payload: DecodedQrPayload,
    hom: &PlanarHomography,
    soft: SoftGrid,
    rectified: Vec<u8>,
    sensor_scale: SensorScale,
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
        sensor_scale,
        channel,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_mesh_hit_details(
    payload: DecodedQrPayload,
    hom: &PlanarHomography,
    soft: SoftGrid,
    rectified: Vec<u8>,
    mut control_coords: Vec<f32>,
    k1: f64,
    cyl_kappa: f64,
    align_corr: Option<((f64, f64), (f64, f64))>,
    sensor_scale: SensorScale,
    channel: &'static str,
) -> HitDetails {
    let l0_corners = quad_to_points(hom.source_quad);
    let sensor_corners = l0_corners.map(|pt| {
        let (sx, sy) = sensor_scale.map_l0_to_sensor(pt.x, pt.y);
        Point2f { x: sx, y: sy }
    });
    if sensor_scale.has_higher_res_sensor() && !control_coords.is_empty() {
        for pair in control_coords.chunks_exact_mut(2) {
            let (sx, sy) = sensor_scale.map_l0_to_sensor(f64::from(pair[0]), f64::from(pair[1]));
            pair[0] = sx as f32;
            pair[1] = sy as f32;
        }
    }
    let rect_size = if rectified.is_empty() {
        0
    } else {
        hom.geom.output_size
    };
    let (alignment_source, alignment_rectified) = match align_corr {
        Some((src, m)) => {
            let (sx, sy) = sensor_scale.map_l0_to_sensor(src.0, src.1);
            (
                Some(Point2f { x: sx, y: sy }),
                Some(Point2f {
                    x: hom.geom.content_offset + m.0 * hom.geom.module_pitch,
                    y: hom.geom.content_offset + m.1 * hom.geom.module_pitch,
                }),
            )
        }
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
        corners: sensor_corners,
        alignment_source,
        alignment_rectified,
    };
    HitDetails {
        symbol: DecodedSymbol {
            payload,
            corners: sensor_corners,
            channel,
        },
        l0_corners,
        manifold,
        rectified,
        rectified_size: rect_size,
        soft,
    }
}

type PosePlaneKey = (SamplePlane, bool, i32, i32, i32, i32, i32, i32);

std::thread_local! {
    static POSE_MEMO: std::cell::RefCell<Vec<PosePlaneKey>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn clear_pose_memo() {
    POSE_MEMO.with_borrow_mut(|m| m.clear());
}

fn mark_pose_started_on_plane(pose: &ThreeFinderPose, plane: SamplePlane) -> bool {
    let quant = (pose.avg_finder_px * 0.25).max(2.0);
    let q = |v: f64| (v / quant).round() as i32;
    let has_quads = (usize::from(pose.tl.corners.is_some())
        + usize::from(pose.tr.corners.is_some())
        + usize::from(pose.bl.corners.is_some()))
        >= 2;
    let (qx0, qy0, qx1, qy1, qx2, qy2) = (
        q(pose.tl.cx),
        q(pose.tl.cy),
        q(pose.tr.cx),
        q(pose.tr.cy),
        q(pose.bl.cx),
        q(pose.bl.cy),
    );
    let key: PosePlaneKey = (plane, has_quads, qx0, qy0, qx1, qy1, qx2, qy2);
    let quad_key: PosePlaneKey = (plane, true, qx0, qy0, qx1, qy1, qx2, qy2);
    POSE_MEMO.with_borrow_mut(|m| {
        // Never allow a cornerless (`has_quads = false`) coarse probe to block a subsequent
        // 4-corner quad-confirmed (`has_quads = true`) pose, while a quad-confirmed pose
        // suppresses later cornerless duplicates!
        if m.contains(&key) || (!has_quads && m.contains(&quad_key)) {
            false
        } else {
            m.push(key);
            true
        }
    })
}
