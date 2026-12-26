//! Anytime QR reader. A single scheduler orders discovery, geometry,
//! sampling and verification for single and multiple symbols.

mod focus;
mod lattice;
mod observations;
mod projective;
use projective::Rectification;
mod surface;
mod temporal;
mod transport;
mod upsample;
use crate::lattice_transport::observation::{self, View};
use crate::LatticePolicy;
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use lattice::{eval_rung4_lattice_chart_atlas, native_tree_probe};

use qristal_codec::tables::Version;
use qristal_codec::{DecodedQrPayload, SoftGrid};
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
use qristal_hal::NativeWorkStealingPool;
#[cfg(any(not(feature = "std"), target_arch = "wasm32"))]
use qristal_hal::SequentialPool;
use qristal_hal::{
    extract_luma_roi, extract_luma_with_budget, invert_u8_in_place, BudgetPolicy, BudgetTracker,
    ImageView, MonotonicClock, ParallelPool,
};
use qristal_trace::{
    FinderPatternTrace, FrameConditionTrace, ManifoldMeshTrace, NullTraceSink, Point2f,
    SearchStatus, TimingsUs, TraceSink,
};

use crate::arena_pyramid::{
    extract_native_sensor_quad_roi, refine_coarse_finder_on_l0, translate_and_scale_grid_to_roi,
    translate_and_scale_rect_to_roi, SensorScale, PYRAMID,
};
use crate::finder_ccl::CCL;
use crate::finder_runs::RUNS;
use crate::geometry::{
    build_biharmonic_tps_grid_until, build_center_alignment_homography, build_planar_homography,
    combine_finder_evidence, compute_uncollapsed_para_quad, estimate_collinear_radial_seed,
    is_spatially_distinct_quad, order_three_finders, probe_local_finder_golay_version,
    quad_to_points, rank_three_finder_poses, refine_outer_quad_by_projection_with_budget,
    select_top_three_finder_poses_with_frame_until, try_exact_integer_pixel_qr_with_budget,
    try_landmark_fast_path_with_budget, try_nyquist_direct_lattice_with_budget, FinderObs,
    PlanarHomography, ThreeFinderPose,
};
use crate::landmark_mesh::{
    build_pure_radial_barrel_grid, build_unified_landmark_mesh_until,
    detect_camera_space_alignments, propose_two_finder_poses,
    refine_two_finder_pose_in_camera_space,
};
use crate::llr_sampler::{
    evaluate_rectified_samplers, evaluate_rectified_samplers_with_basins_and_code, RectifiedGeom,
};
use crate::manifold_calib::ManifoldCalibrator;
use crate::pose_graph::{
    invert_3x3, map_homography, sort_corners_ccw, HYPOTHESIS_STRIDE, POSE_GRAPH,
};
use crate::rescue::{denoise_3x3_until, morph_close_dark};
use crate::scheduler::{
    compute_posterior_hit_prob, AnytimeScheduler, HypothesisKind, HypothesisRung, HypothesisTask,
    ProbeScope, SamplePlane, ScheduledAction, SensorChannel,
};
use crate::spectral_cepstrum::CEPSTRUM;
use crate::spectral_tilt::SpectralTiltState;
use crate::surface_field::{SURFACE_FIELD, SURFACE_GRID_N};
use crate::threshold::ThresholdGrid;
use crate::topo_finder::TOPO;
use crate::warp::warp_perspective_into;
use crate::warp_nonrigid::{warp_bicubic_into_budgeted, warp_grid_into};

/// Resources already committed to this call by a host adapter.
/// They affect available execution time, never the nominal observation
/// policy, verification allowance, symbol limit, or engine-only timings.
#[derive(Clone, Copy, Default)]
pub struct FrameControl<'a> {
    pub abort_flag: Option<&'a core::sync::atomic::AtomicBool>,
    /// Elapsed time from the start of staging through the host pixel copy.
    pub preparation_us: u64,
}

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
    pub status: SearchStatus,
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
    weak_slope: f64,
    is_structured_candidate: bool,
}

impl SceneSignature {
    fn prefers_tilt(&self) -> bool {
        self.anisotropy >= 1.55
    }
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

fn full_retinex_cost_us(pixels: usize) -> u64 {
    2_400 + (18_500 * pixels as u64) / 1_000_000
}

/// The final short codec invocation and the trace transfer cannot be
/// preempted. Reserve time independently of the streaming-track policy.
/// Keep the established offline search allowance.
pub(crate) fn search_window_us(requested: u64) -> u64 {
    if requested >= BudgetPolicy::exhaustive_offline().deadline_us {
        requested
    } else {
        requested - (requested / 12).min(3_000)
    }
}

/// A recent optical proposal can advance by one completed stage per camera call.
/// Each continuation checks the original image key and reads fresh module evidence.
struct LatticeContinuation {
    seed: HypothesisKind,
    checkpoint: LatticeCheckpoint,
    identity: LatticeImageKey,
}

// Keep the cursor, residual flow and the exact graph under one ownership key.
struct GraphCheckpoint {
    state: crate::lattice_transport::LatticeTransportState,
    progress: crate::chart_atlas::ChartProgress,
}

enum LatticeCheckpoint {
    Pose,
    Filtered(
        crate::lattice_transport::PreparedLatticeSites,
        Option<View>,
        observation::Coverage,
    ),
    Sites(
        crate::lattice_transport::LatticeSites,
        // Measured acquisition scale survives a deferred fit.
        u8,
        Option<View>,
        observation::Coverage,
    ),
    Graph(transport::Frontier, observation::Coverage),
    Observe(observation::Coverage),
    // Transient proposal from the current frame. Never persisted after failure.
    Motion {
        n: usize,
        xy: Vec<[f64; 2]>,
        delta: [isize; 2],
    },
    // Geometry only. Never carry payload, confidence or samples across frames.
    Measured {
        n: usize,
        xy: Vec<[f64; 2]>,
        review: crate::chart_atlas::edge_fit::Review,
        // Optional projective sampling chart. A previously accepted
        // aperture is an observation proposal, never frame evidence.
        plane: Option<Box<crate::geometry::rings::AperturePlan>>,
    },
}

/// An admitted root borrows two different places. Only its own registered
/// input can be consumed. Its result competes with independent roots that
/// already offered work for the next exposure, never with its input.
struct LatticeSlots<'a> {
    input: &'a mut Option<LatticeContinuation>,
    output: &'a mut Option<LatticeContinuation>,
}

struct LatticeImageKey {
    pitch: f64,
    dimensions: (usize, usize),
    anchors: [(f64, f64); 3],
    measured: u8,
    checks: Vec<(usize, u8)>,
    finder_checks: [Vec<(usize, u8)>; 3],
}

impl LatticeImageKey {
    fn matches_support(
        &self,
        gray: &[u8],
        dims: (usize, usize),
        s: lattice::anchors::Support,
    ) -> bool {
        self.measured == s.mask && self.matches(gray, dims, &s.points)
    }

    fn matches(&self, gray: &[u8], dims: (usize, usize), anchors: &[(f64, f64); 3]) -> bool {
        if self.dimensions != dims
            || self
                .anchors
                .iter()
                .zip(anchors)
                .any(|(a, b)| (a.0 - b.0).hypot(a.1 - b.1) > 0.6 * self.pitch)
            || self.checks.len() < 24
        {
            return false;
        }
        let error: u32 = self
            .checks
            .iter()
            .map(|&(i, y)| u32::from(gray[i].abs_diff(y)))
            .sum();
        error <= 18 * self.checks.len() as u32
    }

    // Checking every finder patch separately prevents a large static background
    // from hiding a moving or replaced symbol in the frame-wide score.
    fn stationary(&self, gray: &[u8], dims: (usize, usize)) -> bool {
        self.matches(gray, dims, &self.anchors)
            && self.finder_checks.iter().enumerate().all(|(index, patch)| {
                if self.measured & (1 << index) == 0 {
                    return true;
                }
                if patch.len() < 25 {
                    return false;
                }
                let mut lo = u8::MAX;
                let mut hi = u8::MIN;
                let mut error = 0u32;
                for &(i, old) in patch {
                    lo = lo.min(old);
                    hi = hi.max(old);
                    error += u32::from(gray[i].abs_diff(old));
                }
                hi - lo >= 40 && error <= 15 * patch.len() as u32
            })
    }

    fn capture(
        pitch: f64,
        gray: &[u8],
        dimensions: (usize, usize),
        anchors: [(f64, f64); 3],
    ) -> Self {
        Self::capture_support(
            pitch,
            gray,
            dimensions,
            lattice::anchors::Support {
                points: anchors,
                mask: 7,
            },
        )
    }

    fn capture_support(
        pitch: f64,
        gray: &[u8],
        dimensions: (usize, usize),
        support: lattice::anchors::Support,
    ) -> Self {
        let anchors = support.points;
        let (w, h) = dimensions;
        let mut checks = Vec::with_capacity(64);
        for r in 0..8 {
            for c in 0..8 {
                let u = c as f64 / 7.;
                let v = r as f64 / 7.;
                let [(tx, ty), (rx, ry), (bx, by)] = anchors;
                let x = (tx + (rx - tx) * u + (bx - tx) * v).round();
                let y = (ty + (ry - ty) * u + (by - ty) * v).round();
                if x >= 0. && y >= 0. && x < w as f64 && y < h as f64 {
                    let i = y as usize * w + x as usize;
                    checks.push((i, gray[i]));
                }
            }
        }
        let finder_checks = core::array::from_fn(|index| {
            if support.mask & (1 << index) == 0 {
                return Vec::new();
            }
            let (cx, cy) = anchors[index];
            let mut patch = Vec::with_capacity(49);
            for dy in -3..=3 {
                for dx in -3..=3 {
                    let x = (cx + f64::from(dx) * pitch).round();
                    let y = (cy + f64::from(dy) * pitch).round();
                    if x >= 0. && y >= 0. && x < w as f64 && y < h as f64 {
                        let i = y as usize * w + x as usize;
                        patch.push((i, gray[i]));
                    }
                }
            }
            patch
        });
        Self {
            pitch,
            finder_checks,
            dimensions,
            anchors,
            measured: support.mask,
            checks,
        }
    }
}

impl LatticeContinuation {
    fn can_reobserve(&self, task: &HypothesisTask, gray: &[u8], dims: (usize, usize)) -> bool {
        let Some(support) =
            lattice::anchors::Anchors::from_seed(&task.kind).and_then(|a| a.support())
        else {
            return false;
        };
        matches!(self.checkpoint, LatticeCheckpoint::Observe(_))
            && task.detail_lattice
            && task.rung == HypothesisRung::Rung4LatticeChartAtlas
            && task.plane == SamplePlane::RawL0
            && task.best_hom.is_none()
            && self.identity.matches_support(gray, dims, support)
            && self.identity.stationary(gray, dims)
    }

    fn accepts_grid(task: &HypothesisTask) -> bool {
        task.plane == SamplePlane::RawL0
            && (matches!(task.kind, HypothesisKind::ThreeFinder(_))
                || (task.detail_lattice && matches!(task.kind, HypothesisKind::TwoFinder(_))))
            && matches!(
                task.rung,
                HypothesisRung::Rung0SeedProbe | HypothesisRung::Rung4LatticeChartAtlas
            )
    }

    // Use the size proved by the successful read. Direct proposals have
    // a small retention budget. Dedicated atlas jobs keep their full range.
    fn tracking_version(n: usize, xy: &[[f64; 2]], dedicated: bool) -> Option<Version> {
        let version = Version::from_matrix_size(n)?;
        ((dedicated || n <= 57) && xy.len() == n * n && xy.iter().flatten().all(|x| x.is_finite()))
            .then_some(version)
    }

    fn recover_motion(
        &mut self,
        gray: &[u8],
        dims: (usize, usize),
        budget: &BudgetTracker<'_>,
    ) -> bool {
        // This motion estimator requires all three measured finder patches.
        if self.identity.dimensions != dims || self.identity.measured != 7 {
            return false;
        }
        let LatticeCheckpoint::Measured { n, xy, .. } = &mut self.checkpoint else {
            return false;
        };
        let Some(delta) =
            crate::motion::register_finders(gray, dims, xy, *n, self.identity.pitch, budget)
        else {
            return false;
        };
        let [x, y] = delta.map(|v| v as f64);
        for [u, v] in &mut *xy {
            *u += x;
            *v += y;
        }
        self.checkpoint = LatticeCheckpoint::Motion {
            n: *n,
            xy: core::mem::take(xy),
            delta,
        };
        self.translate_pose(x, y);
        let key = &self.identity;
        self.identity = LatticeImageKey::capture(key.pitch, gray, dims, key.anchors);
        true
    }

    /// Only a previously decoded grid can propose a translation. The filtered
    /// image and graph checkpoints remain tied to the original pixel frame.
    /// Keep the original reference intensities to prevent template drift.
    fn register(&mut self, gray: &[u8], dims: (usize, usize), budget: &BudgetTracker<'_>) -> bool {
        if self.identity.stationary(gray, dims) {
            return true;
        }
        let LatticeCheckpoint::Measured {
            xy, plane, review, ..
        } = &mut self.checkpoint
        else {
            return false;
        };
        let key = &mut self.identity;
        let (w, h) = dims;
        if dims != key.dimensions
            || key.checks.len() < 36
            || key.pitch < 3.
            || !budget.can_afford_us(1500)
        {
            return false;
        }
        // A sparse, bounded translation search. Use sampled pixels from the
        // interior as well as a final independent check on all three finders.
        let stride = (key.pitch * 0.35).round().clamp(3., 6.) as isize;
        let radius = (w.min(h) / 6).min(120) as isize;
        let limits = key
            .checks
            .iter()
            .chain(key.finder_checks.iter().flatten())
            .fold([radius; 4], |[l, r, t, b], &(i, _)| {
                let (x, y) = (i % w, i / w);
                [
                    l.min(x as isize),
                    r.min((w - x - 1) as isize),
                    t.min(y as isize),
                    b.min((h - y - 1) as isize),
                ]
            });
        let [left, right, top, bottom] = limits;
        let mut best = (i32::MAX, 0, 0);
        for step in [stride, 1] {
            let (_, cx, cy) = best;
            let span = if step == 1 { stride } else { radius };
            let samples = if step == 1 { 1 } else { 3 };
            best.0 = i32::MAX;
            let y0 = (-(top / step) * step).max(cy - span);
            let x0 = (-(left / step) * step).max(cx - span);
            for dy in (y0..=bottom.min(cy + span)).step_by(step as usize) {
                if !budget.can_afford_us(800) {
                    return false;
                }
                for dx in (x0..=right.min(cx + span)).step_by(step as usize) {
                    let offset = dy * w as isize + dx;
                    let mut error = 0;
                    for &(i, v) in key.checks.iter().step_by(samples) {
                        error += i32::from(gray[(i as isize + offset) as usize].abs_diff(v));
                        if error >= best.0 {
                            break;
                        }
                    }
                    if error < best.0 {
                        best = (error, dx, dy);
                    }
                }
            }
        }
        let (cost, dx, dy) = best;
        if (dx == 0 && dy == 0) || cost > 18 * key.checks.len() as i32 {
            return false;
        }
        let offset = dy * w as isize + dx;
        let shift = |p: &mut (usize, u8), d: isize| p.0 = (p.0 as isize + d) as usize;
        for pos in key
            .checks
            .iter_mut()
            .chain(key.finder_checks.iter_mut().flatten())
        {
            shift(pos, offset);
        }
        if !key.stationary(gray, dims) {
            for pos in key
                .checks
                .iter_mut()
                .chain(key.finder_checks.iter_mut().flatten())
            {
                shift(pos, -offset);
            }
            return false;
        }
        let (x, y) = (dx as f64, dy as f64);
        for [u, v] in xy {
            *u += x;
            *v += y;
        }
        // A translated grid has different optical support.
        *review = Default::default();
        if let Some(plan) = plane {
            plan.chart.translate_image(x, y);
        }
        self.translate_pose(x, y);
        true
    }

    fn translate_pose(&mut self, x: f64, y: f64) {
        for (u, v) in &mut self.identity.anchors {
            *u += x;
            *v += y;
        }
        let shift = |p: &mut FinderObs| {
            p.cx += x;
            p.cy += y;
            if let Some(quad) = p.corners.as_mut() {
                for (a, b) in quad {
                    *a += x;
                    *b += y;
                }
            }
        };
        match &mut self.seed {
            HypothesisKind::ThreeFinder(p) => {
                shift(&mut p.tl);
                shift(&mut p.tr);
                shift(&mut p.bl);
            }
            HypothesisKind::TwoFinder(p) => {
                shift(&mut p.first);
                shift(&mut p.second);
                p.seed_hom.translate_image(x, y);
            }
            HypothesisKind::DirectChart { .. } => unreachable!("no finder support"),
        }
    }
}

#[cfg(feature = "observation-policy")]
/// The order is a fixed optical hypothesis. Placement varies its admission
/// relative to the existing address and alignment attempts, never the ledger.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RailOrder {
    #[default]
    Off,
    BeforeMotion,
    AfterMotion,
}

/// Reader-local intervention points on the existing lattice graph. A plan
/// cannot replace the verifier or authorize reusing last frame's signs.
#[cfg(feature = "observation-policy")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ObservationPlan {
    pub pairs: Pairs,
    pub rail: RailOrder,
}

#[cfg(feature = "observation-policy")]
impl ObservationPlan {
    /// One ordering on the original taps after the existing motion hypotheses.
    /// Keep role generation identical to the control.
    pub const AFTER_MOTION: Self = Self {
        pairs: Pairs::Disabled,
        rail: RailOrder::AfterMotion,
    };
}

#[cfg(feature = "observation-policy")]
/// Timing of a new pair proposal. This affects readiness only. A pose,
/// its samples and its verifier always retain independent ownership.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pairs {
    #[default]
    Disabled,
    Compete,
    AfterNative,
    NativeOnly,
    /// Preserve the ordinary cost and utility of an R4 probe.
    Marginal,
}

/// Stateful QR reader that reuses image buffers and tracks a symbol across calls.
pub struct VisionEngine {
    #[cfg(feature = "observation-study")]
    study: Option<Box<crate::study::Study>>,
    #[cfg(feature = "observation-policy")]
    observation_plan: ObservationPlan,
    generation: u64,
    gray: Vec<u8>,
    l0_bin_generation: u64,
    binary: Vec<u8>,
    threshold: Vec<f32>,
    inv_generation: u64,
    inv_gray: Vec<u8>,
    inv_bin: Vec<u8>,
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
    lattice_policy: LatticePolicy,
    pending_lattice: Option<LatticeContinuation>,
    temporal: temporal::Tracker,
}

impl Default for VisionEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl VisionEngine {
    /// Fixed at construction, including across partial work and new frames.
    #[cfg(feature = "observation-policy")]
    pub fn with_observation_plan(policy: LatticePolicy, plan: ObservationPlan) -> Self {
        let mut reader = Self::with_lattice_policy(policy);
        reader.observation_plan = plan;
        reader
    }

    /// The study policy is fixed for the lifetime of the reader. A paired
    /// run uses another reader, never a new ledger inside a frame.
    #[cfg(feature = "observation-study")]
    pub fn with_study(policy: LatticePolicy, settings: crate::study::Settings) -> Self {
        let mut reader = Self::with_observation_plan(
            policy,
            ObservationPlan {
                pairs: settings.pairs,
                rail: settings.rail,
            },
        );
        reader.study = Some(Box::new(crate::study::Study::new(settings)));
        reader
    }

    #[cfg(feature = "observation-study")]
    pub fn take_observations(&mut self) -> Option<crate::study::Frame> {
        self.study.as_deref_mut().map(|study| study.take())
    }

    pub fn new() -> Self {
        Self::with_lattice_policy(LatticePolicy::default())
    }

    /// Select once, so a pending frame cannot resume under different geometry evidence.
    pub fn with_lattice_policy(lattice_policy: LatticePolicy) -> Self {
        Self {
            lattice_policy,
            #[cfg(feature = "observation-study")]
            study: None,
            #[cfg(feature = "observation-policy")]
            observation_plan: ObservationPlan::default(),
            generation: 0,
            gray: Vec::new(),
            l0_bin_generation: 0,
            binary: Vec::new(),
            threshold: Vec::new(),
            inv_generation: 0,
            inv_gray: Vec::new(),
            inv_bin: Vec::new(),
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
            pending_lattice: None,
            temporal: temporal::Tracker::default(),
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
        self.decode_with_control(
            view,
            config,
            clock,
            pool,
            trace,
            FrameControl {
                abort_flag,
                preparation_us: 0,
            },
        )
    }

    /// Decode in the time remaining after staging. Each protected horizon
    /// is relative to the same caller deadline. An exhausted window returns
    /// without opening a new search or promoting the frame to offline.
    pub fn decode_with_control<P: ParallelPool, S: TraceSink>(
        &mut self,
        view: ImageView<'_>,
        config: &DecodeConfig,
        clock: &dyn MonotonicClock,
        pool: &P,
        trace: &mut S,
        control: FrameControl<'_>,
    ) -> VisionDecodeResult {
        let FrameControl {
            abort_flag,
            preparation_us,
        } = control;
        let max_syms = config.max_symbols.max(1);
        let mut eff_policy = config.budget;
        if max_syms > 1 {
            eff_policy.max_hypothesis_evaluations =
                eff_policy.max_hypothesis_evaluations.max(max_syms * 10);
            if eff_policy.deadline_us >= 300_000 {
                eff_policy.deadline_us = eff_policy.deadline_us.max(1_500_000);
            }
        }
        let allow_continuation =
            max_syms == 1 && eff_policy.deadline_us <= BudgetPolicy::realtime_42ms().deadline_us;
        // Everything on the exposure, including clearing inherited observations,
        // consumes time on the same axis as the enclosing scheduler intervals.
        let requested = eff_policy;
        eff_policy.deadline_us =
            search_window_us(requested.deadline_us).saturating_sub(preparation_us);
        let mut budget = BudgetTracker::with_abort(clock, eff_policy, abort_flag);
        let t_start = budget.start_us();
        #[cfg(feature = "observation-study")]
        if let Some(study) = self.study.as_deref_mut() {
            // Invalid frames have no acquired frame id or inherited records.
            study.begin(0);
        }
        self.temporal
            .begin(config.max_symbols == 1 && allow_continuation);
        // A retained cursor has no scheduling authority outside a streaming call.
        let mut previous_lattice = self.pending_lattice.take().filter(|_| allow_continuation);
        if view.width < 16
            || view.height < 16
            || ImageView::with_stride(
                view.data,
                view.width,
                view.height,
                view.row_stride,
                view.format,
            )
            .is_none()
        {
            let timings = TimingsUs {
                total_us: clock.now_us().saturating_sub(t_start),
                ..TimingsUs::default()
            };
            if trace.is_enabled() {
                trace.on_finished(timings.clone(), 0);
            }
            return VisionDecodeResult {
                status: SearchStatus::Complete,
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
        #[cfg(feature = "observation-study")]
        if let Some(study) = self.study.as_deref_mut() {
            study.begin(gen);
        }
        let mut visits = observations::roles::Visits::default();
        self.scheduler.clear();
        // A Vec's capacity can be reused across frames. Its contents and
        // the inverted threshold image are only valid for this generation.
        self.inv_gray.clear();
        self.inv_bin.clear();
        self.ret_gray.clear();
        self.inv_ret_gray.clear();
        self.hdr_gray.clear();
        self.aux_gray.clear();

        if max_syms == 1 && self.lattice_policy.adaptive() {
            self.scheduler.protect(requested, preparation_us);
        }

        if !budget.has_time_budget() {
            return self.finalize_result(
                Vec::new(),
                TimingsUs::default(),
                &budget,
                clock,
                t_start,
                trace,
            );
        }

        // ==================== STAGE I: ZERO-COPY `L0` LUMA INGEST & SCENE SIGNATURE (`~1.2 ms`) ====================
        // `L0` (`2.76MP`) binarization & CCL/Jordan trees are LAZILY deferred until `FineL0Raw`
        // unless `trace.is_enabled()` explicitly requests Stage-I binary telemetry!
        self.gray.resize(pixels, 0);
        if !extract_luma_with_budget(
            view,
            &mut self.gray,
            width,
            height,
            &mut self.histogram,
            &budget,
        ) {
            self.gray.clear();
            self.histogram.fill(0);
            let timings = TimingsUs {
                condition_us: clock.now_us().saturating_sub(t_start),
                ..TimingsUs::default()
            };
            return self.finalize_result(Vec::new(), timings, &budget, clock, t_start, trace);
        }
        let scene = compute_scene_signature(&self.gray, width, height, &self.histogram);
        let tile = l0_tile_size(width, height);

        if trace.is_enabled() {
            if !self.ensure_l0_binary(width, height, tile, &budget) {
                return self.finalize_result(
                    Vec::new(),
                    TimingsUs::default(),
                    &budget,
                    clock,
                    t_start,
                    trace,
                );
            }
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
            return self.finalize_result(Vec::new(), timings, &budget, clock, t_start, trace);
        }

        let mut symbols: Vec<DecodedSymbol> = Vec::new();
        let mut accepted_l0_quads: Vec<[Point2f; 4]> = Vec::new();
        let mut recorded_trace_hit = false;

        if self.temporal.has_pending() {
            let t = clock.now_us();
            let hit =
                self.temporal
                    .resample(&self.gray, sensor_scale, &budget, trace.wants_geometry());
            let dt = clock.now_us().saturating_sub(t);
            timings.warp_us += dt;
            trace.on_scheduler_step(
                "Rung0SeedProbe",
                "remeasure-track",
                t.saturating_sub(t_start),
                dt,
            );
            if let Some(hit) = hit {
                if push_distinct_hit(
                    hit,
                    max_syms,
                    &mut symbols,
                    &mut accepted_l0_quads,
                    &mut recorded_trace_hit,
                    trace,
                ) {
                    return self.finalize_result(symbols, timings, &budget, clock, t_start, trace);
                }
            }
        }
        // ==================== STAGE I-B: EXACT INTEGER-PIXEL `1.00..2.00 px/mod` FAST CHECK ====================
        if width.min(height) <= 192 && budget.can_afford_us(150) {
            if let Some((dec, hom, soft, centers)) = try_exact_integer_pixel_qr_with_budget(
                &self.gray,
                width,
                height,
                Some(&budget),
                trace.wants_geometry(),
            ) {
                budget.record_evaluation();
                let hit = build_planar_hit_details(
                    dec,
                    &hom,
                    soft,
                    sensor_scale,
                    "integer-pixel-1x",
                    centers,
                );
                if push_distinct_hit(
                    hit,
                    max_syms,
                    &mut symbols,
                    &mut accepted_l0_quads,
                    &mut recorded_trace_hit,
                    trace,
                ) {
                    return self.finalize_result(symbols, timings, &budget, clock, t_start, trace);
                }
            }
            if symbols.is_empty() && budget.can_afford_us(150) {
                self.ensure_inverted_gray_only(width, height);
                if let Some((dec, hom, soft, centers)) = try_exact_integer_pixel_qr_with_budget(
                    &self.inv_gray,
                    width,
                    height,
                    Some(&budget),
                    trace.wants_geometry(),
                ) {
                    budget.record_evaluation();
                    let hit = build_planar_hit_details(
                        dec,
                        &hom,
                        soft,
                        sensor_scale,
                        "integer-pixel-inverted",
                        centers,
                    );
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_l0_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return self
                            .finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
            }
        }

        // Validate the previous exposure before it can suppress any fresh probe.
        // Take the cursor once. A rejected identity must not displace a new
        // observation later in this frame, even if the source sizes match.
        if let Some(prior) = previous_lattice.as_mut() {
            let began = clock.now_us();
            if !prior.register(&self.gray, (width, height), &budget)
                && !prior.recover_motion(&self.gray, (width, height), &budget)
            {
                previous_lattice = None;
            }
            let duration = clock.now_us().saturating_sub(began);
            timings.warp_us += duration;
            trace.on_scheduler_step(
                "Rung0SeedProbe",
                "register-lattice",
                began.saturating_sub(t_start),
                duration,
            );
        }

        if max_syms == 1
            && config.allow_landmark_fast_path
            && previous_lattice.is_none()
            && budget.can_afford_us(2_500)
            && u64::from(
                self.histogram[..40].iter().sum::<u32>()
                    + self.histogram[216..].iter().sum::<u32>(),
            ) * 3
                >= 2 * pixels as u64
        {
            let t = clock.now_us();
            let mut measured = Vec::new();
            // A strong Fourier response can come from a screen or text.
            // Leave room for the primary detector and a projective check.
            let reserve =
                if budget.limit_elapsed_us() < BudgetPolicy::exhaustive_offline().deadline_us {
                    (SensorChannel::CoarseOctavesL3L2L1.estimated_cost_us_for_pixels(pixels)
                        + HypothesisRung::Rung1ProjectiveAndAlign.estimated_cost_us())
                    .min(budget.limit_elapsed_us() / 8)
                } else {
                    0
                };
            let probe_budget = budget.reserving(reserve);
            let early = crate::geometry::periodic::probe_with_observations(
                &self.gray,
                width,
                height,
                &probe_budget,
                trace.wants_geometry() || allow_continuation,
                trace.wants_metric_detail(),
                allow_continuation.then_some(&mut measured),
            );
            let duration = clock.now_us().saturating_sub(t);
            timings.warp_us += duration;
            let channel = early.as_ref().map_or("periodic-grid", |hit| hit.channel);
            trace.on_scheduler_step(
                "Rung0SeedProbe",
                channel,
                t.saturating_sub(t_start),
                duration,
            );
            if early.is_none() && !measured.is_empty() {
                let start = clock.now_us();
                let hit = self.temporal.offer(
                    &self.gray,
                    sensor_scale,
                    &measured,
                    &budget,
                    trace.wants_geometry(),
                );
                let dt = clock.now_us().saturating_sub(start);
                timings.warp_us += dt;
                trace.on_scheduler_step(
                    "Rung0SeedProbe",
                    "periodic-constraints",
                    start.saturating_sub(t_start),
                    dt,
                );
                if let Some(hit) = hit {
                    if push_distinct_hit(
                        hit,
                        max_syms,
                        &mut symbols,
                        &mut accepted_l0_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return self
                            .finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
            }
            if let Some(registered) = early {
                if let Some(cells) = registered.cells {
                    trace.on_cells(cells);
                }
                let read = registered.read;
                let finders = registered.finders;
                let (dec, hom, soft, mut centers) = read.hit;
                if trace.wants_finders() {
                    trace.on_finders(channel, &finders_to_trace(&finders, sensor_scale));
                }
                if let [tl, tr, bl] = finders.as_slice() {
                    let pose = ThreeFinderPose {
                        tl: *tl,
                        tr: *tr,
                        bl: *bl,
                        est_version: hom.version,
                        avg_finder_px: tl.size,
                    };
                    observations::remember_direct(
                        allow_continuation.then_some(&mut self.pending_lattice),
                        pose,
                        &self.gray,
                        (width, height),
                        soft.size,
                        &mut centers,
                        trace.wants_geometry(),
                        Default::default(),
                        None,
                    );
                }
                budget.record_evaluation();
                let mut hit =
                    build_planar_hit_details(dec, &hom, soft, sensor_scale, channel, centers);
                hit.manifold.sampling = read.sampling;
                if trace.wants_geometry() && finders.len() == 3 {
                    hit.manifold.pose_finders = finders_to_trace(&finders, sensor_scale)
                        .into_iter()
                        .enumerate()
                        .map(|(role, observation)| qristal_trace::PoseFinder {
                            role: role as u8,
                            observation,
                        })
                        .collect();
                }
                if push_distinct_hit(
                    hit,
                    max_syms,
                    &mut symbols,
                    &mut accepted_l0_quads,
                    &mut recorded_trace_hit,
                    trace,
                ) {
                    return self.finalize_result(symbols, timings, &budget, clock, t_start, trace);
                }
            }
        }
        // ==================== SEED UNIFIED ANYTIME UTILITY SCHEDULER ====================
        // Large single-symbol views often have far more background than ink.
        // Offer a local proposal without suppressing the full-field pyramid.
        if max_syms == 1
            && self.lattice_policy.calibrated()
            && config.allow_landmark_fast_path
            && width.max(height) >= 384
        {
            self.scheduler.offer_focus(pixels);
        }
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
            if scene.prefers_tilt() { 0.66 } else { 0.30 },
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

        if let Some(prior) = previous_lattice.as_ref() {
            let mut task = HypothesisTask::new(
                prior.seed.clone(),
                SamplePlane::RawL0,
                "continued-lattice",
                gen,
                false,
                0.97,
            );
            task.rung = HypothesisRung::Rung4LatticeChartAtlas;
            task.detail_lattice = true;
            self.scheduler.push_continued_lattice(task);
        }

        let mut inverted = observations::inverted::Inverted::default();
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
                    let detail = RungContext::for_sink(trace);
                    let outcomes: Vec<RungStepOutcome> = pool.map_indexed(&batch, |_i, task| {
                        if !budget.can_afford_us(120) {
                            return RungStepOutcome::Pruned;
                        }
                        let Some(plane_slice) = self.plane_slice(task.plane, pixels) else {
                            return RungStepOutcome::Pruned;
                        };
                        evaluate_hypothesis_rung(
                            self.lattice_policy,
                            task.clone(),
                            plane_slice,
                            view,
                            sensor_scale,
                            width,
                            height,
                            &budget,
                            &qristal_hal::SequentialPool,
                            detail,
                            None,
                            ProbeScope::Independent,
                            None,
                            None,
                        )
                    });
                    let duration = clock.now_us().saturating_sub(t_w0);
                    timings.warp_us += duration;
                    trace.on_scheduler_step(
                        "Rung0SeedProbe",
                        "parallel-batch",
                        t_w0.saturating_sub(t_start),
                        duration,
                    );

                    for outcome in outcomes {
                        if self.ingest_rung_outcome(
                            outcome,
                            max_syms,
                            &mut symbols,
                            &mut accepted_l0_quads,
                            &mut recorded_trace_hit,
                            trace,
                        ) {
                            return self
                                .finalize_result(symbols, timings, &budget, clock, t_start, trace);
                        }
                    }
                    continue;
                } else if let Some(single_task) = batch.into_iter().next() {
                    let t_w0 = clock.now_us();
                    let channel = single_task.channel;
                    self.ensure_plane_ready(single_task.plane, width, height, tile, gen, &budget);
                    let outcome =
                        if let Some(plane_slice) = self.plane_slice(single_task.plane, pixels) {
                            evaluate_hypothesis_rung(
                                self.lattice_policy,
                                single_task,
                                plane_slice,
                                view,
                                sensor_scale,
                                width,
                                height,
                                &budget,
                                pool,
                                RungContext::for_sink(trace),
                                None,
                                ProbeScope::Independent,
                                None,
                                None,
                            )
                        } else {
                            RungStepOutcome::Pruned
                        };
                    let duration = clock.now_us().saturating_sub(t_w0);
                    timings.warp_us += duration;
                    trace.on_scheduler_step(
                        "Rung0SeedProbe",
                        channel,
                        t_w0.saturating_sub(t_start),
                        duration,
                    );
                    if self.ingest_rung_outcome(
                        outcome,
                        max_syms,
                        &mut symbols,
                        &mut accepted_l0_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return self
                            .finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                    continue;
                }
            }

            let Some(action) = self.scheduler.pop_traced(&budget, trace) else {
                break;
            };

            #[cfg(feature = "observation-study")]
            if let Some(study) = self.study.as_deref() {
                study.start(self.scheduler.admitted.seq, &action, &budget);
            }
            match action {
                ScheduledAction::EvaluateHypothesis(task) => {
                    if !is_task_spatially_distinct(&task, &accepted_l0_quads) {
                        #[cfg(feature = "observation-study")]
                        if let Some(study) = self.study.as_deref() {
                            study.end("spatial-duplicate", "none", &budget);
                        }
                        continue;
                    }
                    let t_w0 = clock.now_us();
                    let label = task.rung.trace_name();
                    let channel = task.channel;
                    self.ensure_plane_ready(task.plane, width, height, tile, gen, &budget);
                    // Resuming unfinished graph work requires a dedicated
                    // task. A verified optical address grid can be proposed on
                    // the next frame even when discovered by a promoted job.
                    let remember_grid =
                        allow_continuation && LatticeContinuation::accepts_grid(&task);
                    let resume_work = remember_grid
                        && task.detail_lattice
                        && task.rung == HypothesisRung::Rung4LatticeChartAtlas;
                    let mut slot = if resume_work {
                        previous_lattice.take().or_else(|| {
                            // A new finder proposal in this frame can follow the
                            // completed graph only when the identity and raw
                            // plane match. Never consume another symbol's cursor.
                            if self.pending_lattice.as_ref().is_some_and(|p| {
                                p.can_reobserve(&task, &self.gray, (width, height))
                            }) {
                                self.pending_lattice.take()
                            } else {
                                None
                            }
                        })
                    } else {
                        None
                    };
                    // The plane borrows the engine. Keep the next exposure's
                    // owner local until the trial has released that borrow.
                    let mut staged = if remember_grid {
                        self.pending_lattice.take()
                    } else {
                        None
                    };
                    let outcome = if let Some(plane_slice) = self.plane_slice(task.plane, pixels) {
                        let scope = if task.rung == HypothesisRung::Rung0SeedProbe
                            && max_syms == 1
                            && self.lattice_policy.calibrated()
                            && budget.remaining_us() > 8000
                        {
                            self.scheduler.probe_scope(&task)
                        } else {
                            ProbeScope::Independent
                        };
                        let run = |window: &BudgetTracker<'_>| {
                            evaluate_hypothesis_rung(
                                self.lattice_policy,
                                task,
                                plane_slice,
                                view,
                                sensor_scale,
                                width,
                                height,
                                window,
                                pool,
                                RungContext {
                                    #[cfg(feature = "observation-policy")]
                                    rail: self.observation_plan.rail,
                                    #[cfg(feature = "observation-study")]
                                    study: self.study.as_deref(),
                                    dispatch: Some(&transport::Dispatch {
                                        frame: gen,
                                        offer: self.scheduler.admitted,
                                        preparation_us,
                                    }),
                                    ..RungContext::for_sink(trace)
                                },
                                remember_grid.then_some(LatticeSlots {
                                    input: &mut slot,
                                    output: &mut staged,
                                }),
                                scope,
                                if trace.wants_geometry() {
                                    Some(trace)
                                } else {
                                    None
                                },
                                Some(&mut visits),
                            )
                        };
                        if scope != ProbeScope::Independent {
                            let allowance = budget.remaining_us().saturating_sub(6_000).min(6_000);
                            budget.within_us(allowance, run)
                        } else {
                            run(&budget)
                        }
                    } else {
                        RungStepOutcome::Pruned
                    };
                    let outcome = self.temporal.after_rung(
                        outcome,
                        &self.gray,
                        sensor_scale,
                        &budget,
                        trace.wants_geometry(),
                    );
                    if remember_grid {
                        self.pending_lattice = staged.or(slot);
                    }
                    budget.completed(label, channel, 0);
                    let duration = clock.now_us().saturating_sub(t_w0);
                    timings.warp_us += duration;
                    trace.on_scheduler_step(label, channel, t_w0.saturating_sub(t_start), duration);
                    #[cfg(feature = "observation-study")]
                    if let Some(study) = self.study.as_deref() {
                        let reason = match &outcome {
                            RungStepOutcome::Decoded(_) => "verified",
                            RungStepOutcome::Promote(_) => "promoted",
                            RungStepOutcome::SpawnAndPromote { .. } => "branched",
                            RungStepOutcome::Pruned if !budget.has_time_budget() => "stopped",
                            RungStepOutcome::Pruned => "pruned",
                        };
                        study.end(
                            reason,
                            self.pending_lattice
                                .as_ref()
                                .map_or("none", |p| p.checkpoint.label()),
                            &budget,
                        );
                    }

                    if self.ingest_rung_outcome(
                        outcome,
                        max_syms,
                        &mut symbols,
                        &mut accepted_l0_quads,
                        &mut recorded_trace_hit,
                        trace,
                    ) {
                        return self
                            .finalize_result(symbols, timings, &budget, clock, t_start, trace);
                    }
                }
                ScheduledAction::ExpandChannel(ch) => {
                    let t_f0 = clock.now_us();
                    let discovery = budget.reserving(ch.follow_up_us(&budget));
                    let mut direct_hit = self.expand_sensor_channel(
                        ch,
                        view,
                        sensor_scale,
                        width,
                        height,
                        tile,
                        gen,
                        max_syms,
                        config.allow_landmark_fast_path,
                        allow_continuation,
                        &scene,
                        &accepted_l0_quads,
                        &mut coarse_finders,
                        &mut raw_l0_finders,
                        &mut inverted,
                        pool,
                        &discovery,
                        trace,
                    );
                    budget.completed("channel", ch.trace_name(), 0);
                    let duration = clock.now_us().saturating_sub(t_f0);
                    if ch == SensorChannel::CoarseOctavesL3L2L1 {
                        self.scheduler.observe_coarse_cost(pixels, duration);
                    }
                    timings.finder_us += duration;
                    trace.on_scheduler_step(
                        "channel",
                        ch.trace_name(),
                        t_f0.saturating_sub(t_start),
                        duration,
                    );

                    if ch == SensorChannel::CoarseOctavesL3L2L1
                        && max_syms == 1
                        && self.lattice_policy.calibrated()
                        && direct_hit.is_none()
                        && config.allow_landmark_fast_path
                        && budget.can_afford_us(1150)
                    {
                        let started = clock.now_us();
                        direct_hit = observations::read_coarse_rings(
                            #[cfg(feature = "observation-study")]
                            self.study.as_deref(),
                            None,
                            &self.gray,
                            allow_continuation.then_some(&mut self.pending_lattice),
                            &coarse_finders,
                            (width, height),
                            sensor_scale,
                            &budget,
                            trace.wants_geometry(),
                        );
                        budget.completed("Rung0SeedProbe", "finder-rings", 0);
                        let elapsed = clock.now_us().saturating_sub(started);
                        timings.warp_us += elapsed;
                        trace.on_scheduler_step(
                            "Rung0SeedProbe",
                            "finder-rings",
                            started.saturating_sub(t_start),
                            elapsed,
                        );
                        if direct_hit.is_none() && width.min(height) >= 128 {
                            self.scheduler.offer_exposure(
                                pixels,
                                scene.weak_slope,
                                scene.max_luma.saturating_sub(scene.min_luma),
                            );
                        }
                    }
                    #[cfg(feature = "observation-study")]
                    if let Some(study) = self.study.as_deref() {
                        study.end(
                            if direct_hit.is_some() {
                                "verified"
                            } else if !discovery.has_time_budget() {
                                "stopped"
                            } else {
                                "expanded"
                            },
                            "none",
                            &budget,
                        );
                    }
                    if let Some(hit) = direct_hit {
                        if push_distinct_hit(
                            hit,
                            max_syms,
                            &mut symbols,
                            &mut accepted_l0_quads,
                            &mut recorded_trace_hit,
                            trace,
                        ) {
                            return self
                                .finalize_result(symbols, timings, &budget, clock, t_start, trace);
                        }
                    }
                }
            }
        }

        let mut result = self.finalize_result(symbols, timings, &budget, clock, t_start, trace);
        if self.scheduler.skipped_for_budget && result.status == SearchStatus::Complete {
            result.status = SearchStatus::BudgetLimited;
        }
        result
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

    fn ensure_l0_binary(
        &mut self,
        width: usize,
        height: usize,
        tile: usize,
        budget: &BudgetTracker<'_>,
    ) -> bool {
        let pixels = width * height;
        if self.l0_bin_generation == self.generation
            && self.binary.len() == pixels
            && self.threshold.len() == pixels
        {
            return true;
        }
        self.binary.resize(pixels, 255);
        self.threshold.resize(pixels, 128.0);
        if !self.grid.apply_until(
            &self.gray,
            width,
            tile,
            &mut self.binary,
            &mut self.threshold,
            Some(budget),
        ) {
            self.binary.clear();
            self.threshold.clear();
            return false;
        }
        self.l0_bin_generation = self.generation;
        true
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

    fn ensure_inverted(
        &mut self,
        width: usize,
        height: usize,
        tile: usize,
        budget: &BudgetTracker<'_>,
    ) -> bool {
        let pixels = width * height;
        if self.inv_generation == self.generation
            && self.inv_gray.len() == pixels
            && self.inv_bin.len() == pixels
        {
            return true;
        }
        self.ensure_inverted_gray_only(width, height);
        self.inv_bin.resize(pixels, 255);
        if !self
            .grid
            .binary_until(&self.inv_gray, width, tile, &mut self.inv_bin, Some(budget))
        {
            self.inv_bin.clear();
            return false;
        }
        true
    }

    fn ensure_retinex_and_hdr_from_l1(
        &mut self,
        width: usize,
        height: usize,
        gen: u64,
        budget: &BudgetTracker<'_>,
    ) {
        let pixels = width * height;
        if self.ret_generation == gen
            && self.ret_gray.len() == pixels
            && self.hdr_gray.len() == pixels
        {
            return;
        }
        PYRAMID.with_borrow_mut(|pyr| {
            if pyr.ensure_built_l1_until(&self.gray, width, height, gen, Some(budget)) {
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
                let full_l0_cost = full_retinex_cost_us(pixels);
                if budget.can_afford_us(self.scheduler.frame_cost_us(full_l0_cost + 6_000)) {
                    self.ensure_retinex_and_hdr(width, height, gen, budget);
                } else {
                    self.ensure_retinex_and_hdr_from_l1(width, height, gen, budget);
                }
            }
            SamplePlane::AuxDenoisedL0 => {
                // Never substitute raw evidence under a different plane key.
                self.ensure_aux_denoised(width, height, gen, budget);
            }
        }
    }

    fn ensure_retinex_and_hdr(
        &mut self,
        width: usize,
        height: usize,
        gen: u64,
        budget: &BudgetTracker<'_>,
    ) {
        let pixels = width * height;
        if self.ret_generation == gen
            && self.ret_gray.len() == pixels
            && self.hdr_gray.len() == pixels
        {
            return;
        }
        PYRAMID.with_borrow_mut(|pyr| {
            if pyr.ensure_built_until(&self.gray, width, height, gen, Some(budget)) {
                self.ret_gray.resize(pixels, 0);
                self.ret_gray.copy_from_slice(&pyr.ret_1x[..pixels]);
                self.hdr_gray.resize(pixels, 0);
                self.hdr_gray.copy_from_slice(&pyr.hdr_1x[..pixels]);
                self.inv_ret_gray.resize(pixels, 0);
                self.inv_ret_gray.copy_from_slice(&pyr.ret_1x[..pixels]);
                self.ret_generation = gen;
                invert_u8_in_place(&mut self.inv_ret_gray);
            }
        });
    }

    fn ensure_aux_denoised(
        &mut self,
        width: usize,
        height: usize,
        gen: u64,
        budget: &BudgetTracker<'_>,
    ) -> bool {
        let pixels = width * height;
        if self.aux_denoised_generation == gen && self.aux_gray.len() == pixels {
            return true;
        }
        self.aux_gray.resize(pixels, 0);
        if !denoise_3x3_until(
            &self.gray,
            &mut self.scratch_u16,
            &mut self.aux_gray,
            width,
            height,
            Some(budget),
        ) {
            self.aux_gray.clear();
            return false;
        }
        self.aux_denoised_generation = gen;
        true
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
        allow_continuation: bool,
        scene: &SceneSignature,
        accepted_l0_quads: &[[Point2f; 4]],
        coarse_finders: &mut Vec<FinderObs>,
        raw_l0_finders: &mut Vec<FinderObs>,
        inverted: &mut observations::inverted::Inverted,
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
            SensorChannel::FocusedOctave => self.focus(
                (width, height),
                sensor_scale,
                gen,
                allow_landmark,
                allow_continuation,
                single_mode,
                scene,
                accepted_l0_quads,
                budget,
                trace,
            ),
            SensorChannel::SignedBoundary(rect) => focus::boundary(
                &self.gray,
                (width, height),
                rect,
                sensor_scale,
                budget,
                trace.wants_geometry(),
            ),
            SensorChannel::CarrierPhase(rect) => focus::carrier(
                &self.gray,
                (width, height),
                rect,
                sensor_scale,
                budget,
                trace.wants_geometry(),
            ),
            SensorChannel::ExposureRings => observations::read_exposure(
                #[cfg(feature = "observation-study")]
                self.study.as_deref(),
                &self.gray,
                (width, height),
                sensor_scale,
                budget,
                &self.scheduler,
                trace,
                tile,
            ),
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
                    budget,
                    sensor_scale,
                    trace,
                );
                *coarse_finders = f_obs;
                if !single_mode {
                    let triples = tasks
                        .iter()
                        .filter(|task| matches!(task, PackedPoseTask::ThreeFinder { .. }))
                        .count();
                    self.scheduler.observe_field_support(
                        triples,
                        max_syms.saturating_sub(accepted_l0_quads.len()),
                    );
                }
                for (idx, task) in tasks.iter().copied().enumerate() {
                    enqueue_pose_graph_task(
                        &mut self.scheduler,
                        task,
                        SamplePlane::RawL0,
                        "coarse-octaves-l3l2l1",
                        gen.wrapping_add(idx as u64 * 13),
                        allow_landmark,
                        observations::coarse_prior(idx),
                        accepted_l0_quads,
                    );
                }
                // The initial pair can support an independent projective
                // probe. Extending it for the integer lattice must not erase
                // that cheaper observation or rewrite its provenance.
                let extra = single_mode
                    .then(|| {
                        POSE_GRAPH.with_borrow_mut(|pg| {
                            pg.propose_completion(&self.gray, gen, Some(budget))
                                .map(|(level, nodes)| (level, pose_observations(&nodes)))
                        })
                    })
                    .flatten();
                if let Some((level, expanded)) = extra.as_ref().filter(|_| trace.wants_finders()) {
                    trace.on_finders(level.label(), &finders_to_trace(expanded, sensor_scale));
                }
                let lattice_finders = extra
                    .as_ref()
                    .map(|(_, expanded)| expanded.as_slice())
                    .unwrap_or(coarse_finders);
                // A compressed finder may survive as a run observation without a quad.
                // Reuse the pose ranker on the strongest observations of each polarity;
                // the native planar candidates retain their normal fast path.
                let select = |finders: &[FinderObs], polarity| {
                    let evidence: Vec<_> = finders
                        .iter()
                        .copied()
                        .filter(|f| f.polarity == polarity)
                        .take(6)
                        .collect();
                    if evidence.len() < 3
                        || evidence.iter().filter(|f| f.corners.is_some()).count() < 2
                    {
                        return None;
                    }
                    select_top_three_finder_poses_with_frame_until(
                        &evidence,
                        Some((&self.gray, width, height)),
                        1,
                        Some(budget),
                    )
                    .into_iter()
                    .next()
                };
                let mut leaders = [select(lattice_finders, 0), select(lattice_finders, 1)];
                // A second threshold may add support but cannot take ownership
                // of the untouched observation. Rank each in its own frame.
                let mut supplement = None;
                if let (Some((cut, _)), Some(proposal)) = (&extra, leaders[0]) {
                    if self.lattice_policy.calibrated() {
                        if let Some(order) =
                            observations::corroborate(*cut, coarse_finders, &proposal, || {
                                select(coarse_finders, 0)
                            })
                        {
                            leaders[0] = order.first;
                            supplement = Some((proposal, 0, observations::Detector::Supplement));
                        }
                    }
                }
                // The ranker's alternatives can share finders. The multi-symbol pose
                // graph has already packed disjoint triples. Reuse its other measured
                // supports without opening a new detector pass or widening any budget.
                let primary = leaders.iter().enumerate().filter_map(|(p, pose)| {
                    pose.map(|pose| (pose, p as u8, observations::Detector::Coarse))
                });
                let slots = max_syms.saturating_sub(accepted_l0_quads.len());
                let peers = tasks
                    .iter()
                    .enumerate()
                    .filter_map(|(rank, task)| {
                        let PackedPoseTask::ThreeFinder { pose, polarity } = task else {
                            return None;
                        };
                        observations::independent_support(pose, &leaders, lattice_finders)
                            .then_some((*pose, *polarity, observations::Detector::Packed(rank)))
                    })
                    .take(if slots > 1 { slots } else { 0 });
                for (pose, polarity, detector) in primary.chain(peers).chain(supplement) {
                    // A second threshold can now supply all three real quads.
                    // Give that new evidence the same direct read as a packed
                    // triple before offering a full integer reconstruction.
                    if let Some((level, _)) = extra.as_ref().filter(|_| {
                        polarity == 0
                            && (matches!(detector, observations::Detector::Supplement)
                                || (supplement.is_none()
                                    && matches!(detector, observations::Detector::Coarse)))
                            && [pose.tl, pose.tr, pose.bl]
                                .iter()
                                .all(|f| f.corners.is_some())
                            && observations::shape(&pose).balanced
                    }) {
                        enqueue_pose_graph_task(
                            &mut self.scheduler,
                            PackedPoseTask::ThreeFinder { pose, polarity },
                            SamplePlane::RawL0,
                            level.label(),
                            gen,
                            allow_landmark,
                            observations::coarse_prior(0),
                            accepted_l0_quads,
                        );
                    }
                    self.offer_lattice(
                        pose,
                        polarity,
                        gen,
                        (width, height),
                        single_mode,
                        allow_continuation,
                        scene,
                        accepted_l0_quads,
                        budget,
                        detector,
                    );
                }
                if single_mode && coarse_finders.len() >= 2 && budget.has_time_budget() {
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
                            #[cfg(feature = "observation-policy")]
                            self.offer_pair(&ht, budget, true);
                            self.scheduler.push_hypothesis(ht);
                        }
                    }
                }
                if single_mode && self.lattice_policy.calibrated() {
                    // Apply the bid once, after ALL hypotheses from the coarse
                    // exposure have been quoted, including two-finder probes.
                    let disputed = supplement.is_some()
                        && leaders[0].is_none()
                        && self.scheduler.ready_triples().next().is_some();
                    self.scheduler.observe_findings(
                        observations::polarity(coarse_finders),
                        disputed
                            || observations::needs_native_pair(coarse_finders, &self.scheduler),
                    );
                }
                None
            }

            SensorChannel::FineL0Raw => {
                if !self.ensure_l0_binary(width, height, tile, budget) {
                    return None;
                }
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
                    budget,
                    sensor_scale,
                    trace,
                );
                let had_no_tasks = tasks.is_empty();
                for (idx, task) in tasks.into_iter().enumerate() {
                    // Packing claims three vertices, but two measured
                    // anchors can still support a different assignment.
                    // Keep both proposals before expanding another plane.
                    if !single_mode {
                        if let PackedPoseTask::ThreeFinder { pose, .. } = &task {
                            if let Some(pair) = observations::measured_subset(pose, &pg_obs) {
                                self.offer_primary_pairs(
                                    &pair,
                                    (width, height),
                                    gen,
                                    Some(idx),
                                    accepted_l0_quads,
                                    budget,
                                );
                            }
                        }
                    }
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
                        cands =
                            harvest_single_plane_finders(&self.binary, width, height, 0, budget);
                    }
                    if trace.wants_finders() && !cands.is_empty() {
                        trace.on_finders("primary-1x", &finders_to_trace(&cands, sensor_scale));
                    }
                    let poses = select_top_three_finder_poses_with_frame_until(
                        &cands,
                        Some((&self.gray, width, height)),
                        4,
                        Some(budget),
                    );
                    let lead = poses.first().copied();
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
                    if let Some(pose) = lead {
                        self.offer_lattice(
                            pose,
                            0,
                            gen,
                            (width, height),
                            single_mode,
                            allow_continuation,
                            scene,
                            accepted_l0_quads,
                            budget,
                            observations::Detector::Native {
                                completed_pair: observations::completes_pair(coarse_finders, &pose),
                            },
                        );
                    }
                    if single_mode {
                        self.offer_primary_pairs(
                            &cands,
                            (width, height),
                            gen,
                            None,
                            accepted_l0_quads,
                            budget,
                        );
                    }
                    *raw_l0_finders = cands;
                }
                None
            }

            SensorChannel::InvertedFast | SensorChannel::InvertedComplement => {
                // Multi-symbol discovery already runs the cross-symbol gap tests
                // in the pose graph. Single-symbol jobs may stop after any hit.
                if single_mode {
                    inverted.enqueue(
                        self,
                        ch == SensorChannel::InvertedComplement,
                        (width, height),
                        tile,
                        gen,
                        allow_landmark,
                        sensor_scale,
                        budget,
                        trace,
                    );
                }
                None
            }

            SensorChannel::Gl2AnisotropicTilt => {
                let mut stretch_axes: Vec<(f64, f64)> = Vec::with_capacity(4);
                let cep = CEPSTRUM.with_borrow_mut(|c| {
                    c.analyze_until(
                        &self.gray,
                        width,
                        height,
                        0,
                        0,
                        width - 1,
                        height - 1,
                        Some(budget),
                    )
                })?;
                let e1_len = cep.lattice_e1.0.hypot(cep.lattice_e1.1);
                let e2_len = cep.lattice_e2.0.hypot(cep.lattice_e2.1);
                if cep.lattice_confidence >= 4.0 && e1_len > 1.2 && e2_len > 1.2 {
                    let (short_v, long_len, short_len) = if e1_len <= e2_len {
                        (cep.lattice_e1, e2_len, e1_len)
                    } else {
                        (cep.lattice_e2, e1_len, e2_len)
                    };
                    let ratio = (long_len / short_len).min(5.5);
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
                    let ptr = self.tilt.warp_and_detect_with_budget(
                        &self.gray,
                        width,
                        height,
                        0,
                        0,
                        width - 1,
                        height - 1,
                        theta,
                        scale,
                        Some(budget),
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
                        let poses = select_top_three_finder_poses_with_frame_until(
                            &gl2_cands,
                            Some((&self.gray, width, height)),
                            4,
                            Some(budget),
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
                // Price the pyramid and the raw and HDR sweeps at
                // their actual resolution before preferring L0 to L1.
                let full_l0_ret_cost = full_retinex_cost_us(pixels)
                    + SensorChannel::FineL0Raw.estimated_cost_us_for_pixels(pixels);
                let use_l1_fast =
                    !budget.can_afford_us(self.scheduler.frame_cost_us(full_l0_ret_cost + 6_000));

                if use_l1_fast {
                    if !budget
                        .can_afford_us(self.scheduler.frame_cost_us(1000 + pixels as u64 / 100))
                    {
                        return None;
                    }
                    // `L1` (`1/2x`, `<= 1024px`) Decoupled Retinex + Dual-Tone HDR (`~3.1 ms` on `12.2 MP`!):
                    // Proposes finders at `L1`, refines subpixel corners on `L0`, and enqueues across `RawL0`,
                    // `RetinexL0`, and `HdrL0` inside `42ms` (and `16ms`) realtime budgets!
                    let (ret_h_bin, hdr_h_bin, hw, hh) = PYRAMID.with_borrow_mut(|pyr| {
                        if pyr.ensure_built_l1_until(&self.gray, width, height, gen, Some(budget)) {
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

                        let ret_cands = scale_and_refine(harvest_single_plane_finders(
                            &ret_h_bin, hw, hh, 0, budget,
                        ));
                        let hdr_cands = if budget.can_afford_us(
                            self.scheduler.frame_cost_us(400 + (hw * hh) as u64 / 90),
                        ) {
                            scale_and_refine(harvest_single_plane_finders(
                                &hdr_h_bin, hw, hh, 0, budget,
                            ))
                        } else {
                            Vec::new()
                        };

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
                            let poses = select_top_three_finder_poses_with_frame_until(
                                cands,
                                Some((&self.gray, width, height)),
                                if single_mode { 4 } else { max_cliques },
                                Some(budget),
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

                if !self.ensure_l0_binary(width, height, tile, budget) {
                    return None;
                }
                self.ensure_retinex_and_hdr(width, height, gen, budget);
                if self.ret_generation != gen || !budget.has_time_budget() {
                    return None;
                }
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
                    budget,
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
                            task,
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
                    let mut hdr_cands =
                        harvest_single_plane_finders(&hdr_bin, width, height, 0, budget);
                    if hw >= 24
                        && hh >= 24
                        && hdr_h_bin.len() == hw * hh
                        && budget.can_afford_us(600)
                    {
                        for mut hf in harvest_single_plane_finders(&hdr_h_bin, hw, hh, 0, budget) {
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
                    if !budget.can_afford_us(350) {
                        return None;
                    }
                    let hdr_poses = select_top_three_finder_poses_with_frame_until(
                        &hdr_cands,
                        Some((&self.hdr_gray, width, height)),
                        4,
                        Some(budget),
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
                // Price the padded spectral transform and the two optional
                // grayscale persistence passes separately.
                let (deb_bin, raw_q, ret_q, qw, qh) = PYRAMID.with_borrow_mut(|pyr| {
                    if !pyr.ensure_raw_octaves_until(&self.gray, width, height, gen, Some(budget)) {
                        return None;
                    }
                    let has_deb = pyr.ensure_deblurred_l2_with_budget(
                        &self.gray,
                        width,
                        height,
                        gen,
                        Some(budget),
                    );
                    Some((
                        has_deb.then(|| pyr.l2_deblur_bin.clone()),
                        pyr.raw_quart.clone(),
                        pyr.current_ret_quart(gen).map(<[u8]>::to_vec),
                        pyr.quart_w,
                        pyr.quart_h,
                    ))
                })?;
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
                    for f in harvest_single_plane_finders(&db, qw, qh, 0, budget) {
                        l2_cands.push(scale_l2_to_l0(f));
                    }
                }

                // Flash-Cubical 256-bucket grayscale sublevel-set persistent homology on `L2`
                let ph_price = 400 + (qw * qh) as u64 / 32;
                let persist_records = if budget.can_afford_us(ph_price) {
                    TOPO.with_borrow_mut(|topo| {
                        let n = topo.detect_flash_until(&raw_q, qw, qh, Some(budget));
                        topo.output_slice()[..n * 12].to_vec()
                    })
                } else {
                    Vec::new()
                };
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
                    if budget.can_afford_us(ph_price) {
                        let ret_persist = TOPO.with_borrow_mut(|topo| {
                            let n = topo.detect_flash_until(&rq, qw, qh, Some(budget));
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
                    let poses = select_top_three_finder_poses_with_frame_until(
                        &l2_cands,
                        Some((&self.gray, width, height)),
                        if single_mode { 4 } else { max_cliques },
                        Some(budget),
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
                if !self.ensure_l0_binary(width, height, tile, budget) {
                    return None;
                }
                let sweep_gate_us = SensorChannel::sweep_us(pixels) + 700;
                // The pose graph supplies polarity. An actual inverted read
                // prepares its gray plane lazily in ensure_plane_ready().
                // This call builds the entire L0 pyramid. The retinex
                // channel's L1 estimate undercharges it by up to 4x.
                if budget.can_afford_us(
                    self.scheduler
                        .frame_cost_us(full_retinex_cost_us(pixels) + sweep_gate_us),
                ) {
                    self.ensure_retinex_and_hdr(width, height, gen, budget);
                }

                // 1. Unified `k = 2` radiometrically-ranked TwoFinderPose across Raw, Retinex, HDR, & Inverted!
                if raw_l0_finders.is_empty() && budget.can_afford_us(sweep_gate_us) {
                    *raw_l0_finders =
                        harvest_single_plane_finders(&self.binary, width, height, 0, budget);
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

                let (ret_bin, hdr_bin) = if self.ret_generation == gen {
                    PYRAMID.with_borrow(|p| (p.ret_bin_1x.clone(), p.hdr_bin_1x.clone()))
                } else {
                    (Vec::new(), Vec::new())
                };
                if ret_bin.len() == pixels
                    && self.ret_gray.len() == pixels
                    && budget.can_afford_us(sweep_gate_us)
                {
                    let ret_cands =
                        harvest_single_plane_finders(&ret_bin, width, height, 0, budget);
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
                        let inv_rcands =
                            harvest_single_plane_finders(&inv_rb, width, height, 1, budget);
                        let inv_rposes = select_top_three_finder_poses_with_frame_until(
                            &inv_rcands,
                            Some((&self.ret_gray, width, height)),
                            4,
                            Some(budget),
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
                    let hdr_cands =
                        harvest_single_plane_finders(&hdr_bin, width, height, 0, budget);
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
                        budget,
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
                            if !t_grid.apply_until(
                                &t_gray,
                                tw,
                                16,
                                &mut t_bin,
                                &mut t_thr,
                                Some(budget),
                            ) {
                                return Vec::new();
                            }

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
                                budget,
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
                        let cnt = pyr.propose_saliency_rois_until(
                            &self.gray,
                            width,
                            height,
                            3,
                            Some(budget),
                        );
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
                // The scheduler prices the reduced detector above VGA.
                // Keep the full image for offline and small scenes.
                let full = 1_500 + 11_500 * pixels as u64 / 1_000_000;
                let half = width.max(height) > 720
                    || (pixels > 307_200
                        && !budget.can_afford_us(self.scheduler.frame_cost_us(full)));
                let (ring_cands, ret_rings_opt) = if half {
                    let half_opt = PYRAMID.with_borrow_mut(|p| {
                        if !p.ensure_raw_octaves_until(&self.gray, width, height, gen, Some(budget))
                        {
                            return None;
                        }
                        let hpix = p.half_w * p.half_h;
                        if p.half_w >= 32 && p.half_h >= 32 && p.raw_half.len() == hpix {
                            let r_half = (p.ret_ready(gen, false) && p.ret_half.len() == hpix)
                                .then(|| p.ret_half.clone());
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
                        let rc = scale_up(harvest_octagonal_ring_finders(&rg_h, hw, hh, 0, budget));
                        let rrc = ret_h.map(|rh| {
                            scale_up(harvest_octagonal_ring_finders(&rh, hw, hh, 0, budget))
                        });
                        (rc, rrc)
                    } else {
                        (
                            harvest_octagonal_ring_finders(&self.gray, width, height, 0, budget),
                            None,
                        )
                    }
                } else {
                    let r_opt = (self.ret_gray.len() == pixels).then(|| {
                        harvest_octagonal_ring_finders(&self.ret_gray, width, height, 0, budget)
                    });
                    (
                        harvest_octagonal_ring_finders(&self.gray, width, height, 0, budget),
                        r_opt,
                    )
                };
                budget.completed("optics", "ring-candidates", u64::from(half));
                if ring_cands.len() >= 3
                    && budget.can_afford_us(350)
                    && self.ensure_aux_denoised(width, height, gen, budget)
                {
                    let poses = select_top_three_finder_poses_with_frame_until(
                        &ring_cands,
                        Some((&self.aux_gray, width, height)),
                        4,
                        Some(budget),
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
                        let poses = select_top_three_finder_poses_with_frame_until(
                            &ret_rings,
                            Some((&self.ret_gray, width, height)),
                            3,
                            Some(budget),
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
                let dot_cands = if !budget
                    .can_afford_us(self.scheduler.frame_cost_us(full_morph_cost + 4_000))
                {
                    let half_bin = PYRAMID.with_borrow_mut(|p| {
                        if p.ensure_raw_octaves_until(&self.gray, width, height, gen, Some(budget))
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
                        let mut hc = harvest_single_plane_finders(&self.aux_bin, hw, hh, 0, budget);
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
                    if !self.ensure_l0_binary(width, height, tile, budget) {
                        return None;
                    }
                    if !self.ensure_aux_denoised(width, height, gen, budget) {
                        return None;
                    }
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
                    harvest_single_plane_finders(&self.aux_bin, width, height, 0, budget)
                };
                let ref_gray: &[u8] =
                    if self.aux_denoised_generation == gen && self.aux_gray.len() == pixels {
                        &self.aux_gray
                    } else {
                        &self.gray
                    };
                if dot_cands.len() >= 3 {
                    let poses = select_top_three_finder_poses_with_frame_until(
                        &dot_cands,
                        Some((ref_gray, width, height)),
                        5,
                        Some(budget),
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
                        self.lattice_policy,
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
        if !self.grid.apply_until(
            &crop_gray,
            cw,
            8,
            &mut crop_bin,
            &mut crop_thr,
            Some(budget),
        ) {
            return None;
        }
        if let Some(mut hit) = read_local_plane(
            self.lattice_policy,
            crop_view,
            &crop_bin,
            id_scale,
            LocalPlane::Crop,
            gen,
            budget,
        ) {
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

        if cw.max(ch) <= 520 && budget.can_afford_us(1_500) {
            if let Some(mut hit) = try_2x_upsample(
                self.lattice_policy,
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

/// All callers apply axis-aligned sensor/ROI pixel maps. Compose the
/// sampled facet (QR -> image) exactly. Never fit a display homography.
fn map_facets(
    chart: &mut Option<qristal_trace::ChartEvidence>,
    map: impl Fn(f64, f64) -> (f64, f64),
) {
    let Some(c) = chart else { return };
    let (x, y) = map(0., 0.);
    let (dx, dy) = map(1., 1.);
    if let Some(fit) = c.surface.as_mut().and_then(|v| v.crease.as_mut()) {
        fit.remap([x, y], [dx - x, dy - y]);
    }
    let Some(f) = c.facets.as_mut() else { return };
    for h in &mut f.transforms {
        for j in 0..3 {
            h[j] = (dx - x) * h[j] + x * h[j + 6];
            h[3 + j] = (dy - y) * h[3 + j] + y * h[j + 6];
        }
    }
}

fn remap_trace_points(mesh: &mut ManifoldMeshTrace, map: impl Fn(f64, f64) -> (f64, f64)) {
    map_facets(&mut mesh.chart, &map);
    for seed in &mut mesh.pose_finders {
        let f = &mut seed.observation;
        let (x, y) = map(0., 0.);
        let (x1, y1) = map(1., 1.);
        f.size *= 0.5 * ((x1 - x).abs() + (y1 - y).abs());
        for p in core::iter::once(&mut f.center).chain(&mut f.corners) {
            (p.x, p.y) = map(p.x, p.y);
        }
    }
    for (_, r) in &mut mesh.rings {
        for p in r.iter_mut().flatten() {
            (p[0], p[1]) = map(p[0], p[1]);
        }
    }
    for pts in [&mut mesh.module_centers, &mut mesh.control_coords]
        .into_iter()
        .chain(mesh.edge_fit.as_mut().map(|fit| &mut fit.initial_centers))
    {
        for xy in pts.chunks_exact_mut(2) {
            let (x, y) = map(f64::from(xy[0]), f64::from(xy[1]));
            xy.copy_from_slice(&[x as f32, y as f32]);
        }
    }
    if let Some(temporal) = &mut mesh.temporal {
        for frame in &mut temporal.frames {
            for xy in frame.centers.chunks_exact_mut(2) {
                let (x, y) = map(f64::from(xy[0]), f64::from(xy[1]));
                xy.copy_from_slice(&[x as f32, y as f32]);
            }
        }
    }
    if let Some(evidence) = &mut mesh.addresses {
        evidence.map_points(&map);
    }
    if let Some(pt) = &mut mesh.alignment_source {
        (pt.x, pt.y) = map(pt.x, pt.y);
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
    remap_trace_points(&mut hit.manifold, |x, y| {
        if sensor_scale.has_higher_res_sensor() && crop_to_l0_x < 0.99 {
            (ox_sensor + x, oy_sensor + y)
        } else {
            sensor_scale.map_l0_to_sensor(
                ox_sensor / sensor_scale.l0_to_sensor_x + x,
                oy_sensor / sensor_scale.l0_to_sensor_y + y,
            )
        }
    });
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

// ==================== HYPOTHESIS EVALUATOR (R0 THROUGH R4) ====================

#[derive(Clone, Copy)]
struct RungContext<'a> {
    #[cfg(feature = "observation-policy")]
    rail: RailOrder,
    geometry: bool,
    // Geometry-only sinks keep the measured transform without asking a
    // sparse read to synthesize the rest of the accepted sampling plane.
    raster: bool,
    dispatch: Option<&'a transport::Dispatch>,
    #[cfg(feature = "observation-study")]
    study: Option<&'a crate::study::Study>,
}

impl RungContext<'_> {
    const FULL: Self = Self {
        #[cfg(feature = "observation-policy")]
        rail: RailOrder::Off,
        geometry: true,
        raster: true,
        dispatch: None,
        #[cfg(feature = "observation-study")]
        study: None,
    };
    fn for_sink(sink: &impl TraceSink) -> Self {
        let geometry = sink.wants_geometry();
        Self {
            #[cfg(feature = "observation-policy")]
            rail: RailOrder::Off,
            geometry,
            raster: geometry && sink.wants_samples(),
            dispatch: None,
            #[cfg(feature = "observation-study")]
            study: None,
        }
    }
}

fn evaluate_hypothesis_rung<P: ParallelPool>(
    lattice_policy: LatticePolicy,
    mut task: HypothesisTask,
    gray: &[u8],
    sensor_view: ImageView<'_>,
    sensor_scale: SensorScale,
    width: usize,
    height: usize,
    budget: &BudgetTracker<'_>,
    pool: &P,
    detail: RungContext<'_>,
    pending: Option<LatticeSlots<'_>>,
    scope: ProbeScope,
    trace: Option<&mut dyn TraceSink>,
    mut visits: Option<&mut observations::roles::Visits>,
) -> RungStepOutcome {
    let alternative = if task.rung == HypothesisRung::Rung0SeedProbe && task.best_hom.is_none() {
        let alt = observations::roles::resolve(&mut task, gray, width, height);
        if visits
            .as_deref_mut()
            .is_some_and(|v| !v.first(&task, scope))
        {
            return RungStepOutcome::Pruned;
        }
        alt
    } else {
        None
    };
    // Detector lists can include rejected poses. Retain the seed separately
    // and bind it only to a decoded result actually admitted by push_distinct_hit.
    let seed = detail.geometry.then(|| task.kind.clone());
    let window = task.window.as_deref().copied();
    let mut result = match task.rung {
        HypothesisRung::Rung0SeedProbe => eval_rung0_seed_probe(
            task,
            gray,
            sensor_view,
            sensor_scale,
            width,
            height,
            budget,
            detail,
            pending.map(|p| p.output),
            scope == ProbeScope::Competing,
            alternative,
        ),
        HypothesisRung::Rung1ProjectiveAndAlign => eval_rung1_projective_and_align(
            task,
            gray,
            sensor_view,
            sensor_scale,
            width,
            height,
            budget,
            detail,
        ),
        HypothesisRung::Rung2UnifiedMeshHingeDeblur => {
            let run = |t| {
                eval_rung2_unified_mesh_hinge_deblur(
                    t,
                    gray,
                    sensor_view,
                    sensor_scale,
                    width,
                    height,
                    budget,
                )
            };
            match visits {
                Some(v) => v.mesh(task, run),
                None => run(task),
            }
        }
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
            let result = eval_rung4_lattice_chart_atlas(
                lattice_policy,
                &mut task,
                gray,
                sensor_scale,
                width,
                height,
                budget,
                pool,
                detail,
                pending,
                trace,
            );
            if task.detail_lattice && !task.recorded_eval {
                budget.record_evaluation();
            }
            match result {
                Some(hit) => RungStepOutcome::Decoded(hit),
                None => {
                    if task.detail_lattice {
                        return RungStepOutcome::Pruned;
                    }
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
    };
    if let (RungStepOutcome::Decoded(hit), Some(seed)) = (&mut result, seed) {
        hit.manifold.window = window;
        let anchors: &[(u8, FinderObs)] = match seed {
            HypothesisKind::ThreeFinder(p) => &[(0, p.tl), (1, p.tr), (2, p.bl)],
            HypothesisKind::TwoFinder(p) => {
                &crate::lattice_transport::two_finder_pairs(p.first, p.second, p.role)
            }
            HypothesisKind::DirectChart { .. } => &[],
        };
        hit.manifold.pose_finders = anchors
            .iter()
            .map(|&(role, f)| {
                let observation = finders_to_trace(&[f], sensor_scale).pop().unwrap();
                qristal_trace::PoseFinder { role, observation }
            })
            .collect();
    }
    result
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
    budget: &BudgetTracker<'_>,
) -> bool {
    if !budget.has_time_budget() {
        return false;
    }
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
                budget,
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
        budget,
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
    detail: RungContext<'_>,
    pending: Option<&mut Option<LatticeContinuation>>,
    competing: bool,
    runner_up: Option<ThreeFinderPose>,
) -> RungStepOutcome {
    let retain_centers = detail.geometry;
    #[cfg(feature = "observation-study")]
    let study = detail.study;
    match task.kind.clone() {
        HypothesisKind::ThreeFinder(pose) => {
            let src_mod_px = pose.avg_finder_px / 7.0;
            // A measured optical seed and its rectified raster have
            // different costs. Schedule them separately with one role
            // assignment. best_hom is the same R0 cursor as the pair case.
            let Some(fast_hom) = task.best_hom else {
                let need_sensor_upgrade = task.plane == SamplePlane::RawL0
                    && sensor_scale.has_higher_res_sensor()
                    && src_mod_px < 4.2;

                // A seed with measured optical centers can use the same R4
                // remeasurement as a folded grid. Never cache rectified estimates.
                let collect_centers = retain_centers || pending.is_some();
                #[cfg(feature = "observation-study")]
                let collect_centers =
                    collect_centers || study.is_some_and(|s| s.settings.audit_direct);
                let direct_hit = |(dec, hom, soft, mut centers): crate::geometry::DirectHit,
                                  channel,
                                  sampling,
                                  #[cfg(feature = "observation-study")] raw: Option<Vec<f32>>| {
                    // Account for the accepted measurement exactly once before
                    // any optional comparison consumes more verification capacity.
                    budget.record_evaluation();
                    #[cfg(feature = "observation-study")]
                    if let Some(s) = study {
                        s.record(budget, || crate::study::Evidence::Read {
                            channel,
                            sample: crate::study::Sample::measured(
                                &centers,
                                &soft,
                                sampling,
                                Some(&dec),
                            ).with_raw(raw.as_deref()),
                        });
                        if s.settings.audit_direct {
                            use crate::chart_atlas::edge_fit::{audit_direct, Input};
                            audit_direct(
                                gray,
                                width,
                                height,
                                Input {
                                    payload: &dec,
                                    soft_grid: &soft,
                                    module_xy: &centers,
                                    sampling,
                                    projective: true,
                                },
                                budget,
                                s,
                            );
                        }
                    }
                    observations::remember_direct(
                        pending,
                        pose,
                        gray,
                        (width, height),
                        soft.size,
                        &mut centers,
                        retain_centers,
                        Default::default(),
                        None,
                    );
                    let mut hit =
                        build_planar_hit_details(dec, &hom, soft, sensor_scale, channel, centers);
                    hit.manifold.sampling = sampling;
                    RungStepOutcome::Decoded(hit)
                };
                // 1. Zero-warp Camera-Space Landmark Fast-Path (`< 0.15ms`)
                if task.allow_landmark_fast_path && !need_sensor_upgrade {
                    #[cfg(feature = "observation-study")]
                    let mut raw = None;
                    if let Some(hit) = try_landmark_fast_path_with_budget(
                        &pose,
                        gray,
                        width,
                        height,
                        Some(budget),
                        collect_centers,
                        competing,
                        #[cfg(feature = "observation-study")]
                        study.filter(|s| s.settings.record).map(|_| &mut raw),
                    ) {
                        let channel = if hit.sampling == qristal_trace::SamplingSource::Joined {
                            "landmark-phase"
                        } else {
                            task.channel
                        };
                        return direct_hit(
                            hit.hit,
                            channel,
                            hit.sampling,
                            #[cfg(feature = "observation-study")]
                            raw,
                        );
                    }
                }

                // 2. Sub-Nyquist Direct Lattice Sampler (`1.0..2.4 px/mod`) when no higher-res sensor exists
                if src_mod_px <= 2.40 && !need_sensor_upgrade {
                    if let Some(hit) = try_nyquist_direct_lattice_with_budget(
                        Some(&pose),
                        gray,
                        width,
                        height,
                        Some(budget),
                        collect_centers,
                    ) {
                        return direct_hit(
                            hit,
                            task.channel,
                            qristal_trace::SamplingSource::Direct,
                            #[cfg(feature = "observation-study")]
                            None,
                        );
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

                task.best_hom = Some(fast_hom);
                return match runner_up {
                    Some(p) => RungStepOutcome::SpawnAndPromote {
                        extra: observations::roles::alternative(&task, p),
                        next: Some(task),
                    },
                    None => RungStepOutcome::Promote(task),
                };
            };
            let collinear_seed = task.collinear_seed;
            let mut warped = Vec::new();
            let mut roi_scratch = Vec::new();
            let mut struct_r = 0.0_f64;
            let mut corner_r = 0.0_f64;

            if let Some(out) = Rectification::select(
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
                budget,
            )
            .and_then(|view| view.probe(false, detail.raster, &mut warped, budget))
            {
                struct_r = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                corner_r = out.soft.corner_finder_match_ratio(0.2);
                if let Some(dec) = out.payload {
                    budget.record_evaluation();
                    return RungStepOutcome::Decoded(projective::hit(
                        dec,
                        &fast_hom,
                        (out.soft, out.aperture),
                        warped,
                        None,
                        sensor_scale,
                        task.channel,
                    ));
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
                return RungStepOutcome::Pruned;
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

            RungStepOutcome::Promote(task)
        }

        HypothesisKind::TwoFinder(tp) => {
            // The two measured finders already define a projective seed.
            // Its module centers are cheap to test. Only a failed seed pays
            // for a second scheduler turn at the full raster cost.
            if task.best_hom.is_none() {
                let hom = tp.seed_hom;
                // The inexpensive projection and similarity come first.
                // A single interior alignment ring (V2–V6) can close a
                // measured pair before paying for a full raster. Reuse
                // the R1 fit and the very same verifier as the other seeds.
                let seeds = [
                    Some((hom, "two-finder-projective", None)),
                    crate::landmark_mesh::two_center_similarity(&tp)
                        .map(|h| (h, "two-finder-similarity", None)),
                ];
                let aligned = core::iter::once_with(|| {
                    if task.window.is_some()
                        || tp.first.corners.is_none()
                        || tp.second.corners.is_none()
                        || tp.est_version.alignment_centers().len() != 2
                        || !budget.can_afford_us(700)
                    {
                        return None;
                    }
                    let (h, observation) = crate::landmark_mesh::align_two_finders(
                        &tp,
                        &hom,
                        gray,
                        width,
                        height,
                        Some(budget),
                    )?;
                    Some((h, "two-finder-aligned", Some(observation?)))
                });
                for (seed, name, alignment) in seeds.into_iter().chain(aligned).flatten() {
                    if let Some((dec, soft, xy)) = crate::geometry::sample_projective_seed(
                        &seed,
                        gray,
                        width,
                        height,
                        budget,
                        retain_centers,
                    ) {
                        budget.record_evaluation();
                        let mut hit = build_mesh_hit_details(
                            dec,
                            &seed,
                            (soft, None),
                            Vec::new(),
                            Vec::new(),
                            0.,
                            0.,
                            alignment,
                            sensor_scale,
                            name,
                        );
                        hit.manifold.module_centers = sensor_centers(&xy, sensor_scale);
                        hit.manifold.sampling = qristal_trace::SamplingSource::Adaptive;
                        return RungStepOutcome::Decoded(hit);
                    }
                }
                if task.window.is_some() {
                    if let Some(read) = crate::geometry::rings::measured_pair(
                        &tp,
                        gray,
                        (width, height),
                        budget,
                        retain_centers,
                    ) {
                        return RungStepOutcome::Decoded(observations::projection(
                            read,
                            sensor_scale,
                            "two-ring-refined",
                            budget,
                        ));
                    }
                    // Only the most plausible roles pay for full rectification.
                    if task.hit_prob < 0.60 {
                        return RungStepOutcome::Pruned;
                    }
                    task.hit_prob = 0.15;
                }
                task.best_hom = Some(hom);
                return RungStepOutcome::Promote(task);
            }
            let src_mod_px = tp.avg_finder_px / 7.0;
            let mut warped = Vec::new();
            let mut roi_scratch = Vec::new();
            let mut struct_r = 0.0_f64;
            let mut corner_r = 0.0_f64;

            if let Some(out) = Rectification::select(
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
                budget,
            )
            .and_then(|view| view.probe(true, detail.raster, &mut warped, budget))
            {
                struct_r = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                corner_r = out.soft.corner_finder_match_ratio(0.2);
                if let Some(dec) = out.payload {
                    budget.record_evaluation();
                    return RungStepOutcome::Decoded(projective::hit(
                        dec,
                        &tp.seed_hom,
                        (out.soft, out.aperture),
                        warped,
                        None,
                        sensor_scale,
                        task.channel,
                    ));
                }
            }

            // Longer geometric jobs are already offered by the full pyramid.
            if task.window.is_some() {
                return RungStepOutcome::Pruned;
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
            let mut raster = Vec::new();
            let Some(out) = Rectification::direct(gray, width, height, &hom).probe(
                true,
                detail.raster,
                &mut raster,
                budget,
            ) else {
                return RungStepOutcome::Pruned;
            };
            let struct_r = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
            if let Some(dec) = out.payload {
                budget.record_evaluation();
                return RungStepOutcome::Decoded(projective::hit(
                    dec,
                    &hom,
                    (out.soft, out.aperture),
                    raster,
                    None,
                    sensor_scale,
                    task.channel,
                ));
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

#[allow(clippy::too_many_arguments)]
fn eval_rung1_projective_and_align(
    mut task: HypothesisTask,
    gray: &[u8],
    sensor_view: ImageView<'_>,
    sensor_scale: SensorScale,
    width: usize,
    height: usize,
    budget: &BudgetTracker<'_>,
    detail: RungContext<'_>,
) -> RungStepOutcome {
    let raster = detail.raster;
    // The raw plane is immutable for a whole exposure. An offer id
    // identifies a geometric hypothesis, not its underlying pixels.
    let generation = match (task.plane, detail.dispatch) {
        (SamplePlane::RawL0, Some(dispatch)) => dispatch.frame,
        _ => task.generation_tag,
    };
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
                generation,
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
            let max_vers = HypothesisTask::initial_version_limit(golay_locked);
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
                    let Some(obs) = Rectification::select(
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
                        budget,
                    )
                    .and_then(|view| {
                        view.observe(
                            projective::Query::Survey {
                                version: ver,
                                measure: v_idx == 0 && !golay_locked,
                            },
                            raster,
                            &mut warped,
                            budget,
                        )
                    }) else {
                        continue;
                    };
                    if let Some(v_meas) = obs.version {
                        if v_meas != ver && !cand_versions.contains(&v_meas) {
                            cand_versions.insert(1, v_meas);
                            cand_versions.truncate(max_vers + 1);
                        }
                    }
                    if let Some(out) = obs.read {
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
                            return RungStepOutcome::Decoded(projective::hit(
                                dec,
                                &hom,
                                (out.soft, out.aperture),
                                warped,
                                None,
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
                        if let Some((rect_pt, mod_pt)) = obs.alignment {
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
                                if let Some(out) = Rectification::select(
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
                                    budget,
                                )
                                .and_then(|view| view.probe(false, raster, &mut warped, budget))
                                {
                                    let ratio =
                                        out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                                    let cf_ratio = out.soft.corner_finder_match_ratio(0.2);
                                    if let Some(dec) = out.payload {
                                        if !task.recorded_eval {
                                            budget.record_evaluation();
                                        }
                                        return RungStepOutcome::Decoded(projective::hit(
                                            dec,
                                            &a_hom,
                                            (out.soft, out.aperture),
                                            warped,
                                            cur_align,
                                            sensor_scale,
                                            task.channel,
                                        ));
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
                if let Some(out) = Rectification::select(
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
                    budget,
                )
                .and_then(|view| view.probe(true, raster, &mut warped, budget))
                {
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
                        return RungStepOutcome::Decoded(projective::hit(
                            dec,
                            &closed_hom,
                            (out.soft, out.aperture),
                            warped,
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
                if budget.can_afford_us(crate::scheduler::rectification_cost_us(cur_geom, true))
                    && warp_bicubic_into_budgeted(
                        gray,
                        width,
                        height,
                        &rect_to_img,
                        output_size,
                        &mut warped,
                        Some(budget),
                    )
                {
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
                                (out.soft, out.aperture),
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
    if Rectification::select(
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
        budget,
    )
    .is_some_and(|view| view.render(&mut warped, budget))
    {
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
                    (out.soft, out.aperture),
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
                    budget,
                ) {
                    if let Some(out) =
                        evaluate_rectified_samplers(&warped, r_hom.geom, false, true, false, budget)
                    {
                        let ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                        if let Some(dec) = out.payload {
                            return RungStepOutcome::Decoded(build_mesh_hit_details(
                                dec,
                                &r_hom,
                                (out.soft, out.aperture),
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
        if let Some(umesh) = build_unified_landmark_mesh_until(
            three_opt,
            two_opt,
            &m_hom,
            rad_seed,
            gray,
            width,
            height,
            Some(budget),
        ) {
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
                budget,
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
                            (out.soft, out.aperture),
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
                if let Some(tps_coords) = build_biharmonic_tps_grid_until(
                    p,
                    &t_hom,
                    task.best_align_corr,
                    gray,
                    width,
                    height,
                    Some(budget),
                ) {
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
                        budget,
                    ) {
                        if let Some(out) = evaluate_rectified_samplers(
                            &warped, t_hom.geom, false, true, false, budget,
                        ) {
                            let ratio = out.struct_matches as f64 / (out.struct_max.max(1) as f64);
                            if let Some(dec) = out.payload {
                                return RungStepOutcome::Decoded(build_mesh_hit_details(
                                    dec,
                                    &t_hom,
                                    (out.soft, out.aperture),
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

            if rx1 > rx0 + 24
                && ry1 > ry0 + 24
                && budget.can_afford_us(crate::spectral_cepstrum::roi_deblur_us(
                    rx1 - rx0 + 1,
                    ry1 - ry0 + 1,
                ))
            {
                let deblur_roi = CEPSTRUM.with_borrow_mut(|cep| {
                    cep.pose_until(gray, width, height, rx0, ry0, rx1, ry1, Some(budget))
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
                            budget,
                        )
                    } else {
                        let roi_r2i = translate_and_scale_rect_to_roi(
                            &active_hom.rect_to_img,
                            1.0,
                            1.0,
                            rx0 as f64,
                            ry0 as f64,
                        );
                        warp_bicubic_into_budgeted(
                            &d_roi,
                            rw,
                            rh,
                            &roi_r2i,
                            active_hom.geom.output_size,
                            &mut warped,
                            Some(budget),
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
                                    (out.soft, out.aperture),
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

    // Refine the existing mesh first, then the independent planar seed.
    // Both use the same frame deadline and verification ledger as R4.
    for (seed, iterations, radial) in [
        (
            (!task.best_mesh_coords.is_empty())
                .then_some(surface::Seed::Mesh(&task.best_mesh_coords)),
            7,
            task.collinear_seed.map_or(0.0, |(k1, _, _)| k1),
        ),
        (
            Some(surface::Seed::Projective(&best_hom.rect_to_img)),
            10,
            0.0,
        ),
    ] {
        let Some(seed) = seed else { continue };
        if !budget.can_afford_us(3_200) {
            return None;
        }
        if let Some(hit) = surface::read(
            gray,
            width,
            height,
            best_hom.geom,
            seed,
            iterations,
            missing_finders,
            crate::surface_field::coupled::Context::phase_only(budget),
        ) {
            return Some(build_mesh_hit_details(
                hit.payload,
                &best_hom,
                hit.samples,
                hit.pixels,
                hit.coords,
                radial,
                0.0,
                task.best_align_corr,
                sensor_scale,
                task.channel,
            ));
        }
    }

    // Oblique cylindrical and radial calibration requires a three-finder pose.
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
        let charts = calib.build_charts_until(
            gray,
            width,
            height,
            target_hom.geom.qr_size,
            target_hom.geom.output_size,
            target_hom.geom.content_offset,
            target_hom.geom.module_pitch,
            target_hom.source_quad,
            Some(budget),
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
                budget,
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
                            (out.soft, out.aperture),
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

            if c_idx < 2 {
                if let Some(hit) = surface::read(
                    gray,
                    width,
                    height,
                    target_hom.geom,
                    surface::Seed::Calibrated {
                        grid: &chart.grid_coords,
                        fast: c_idx > 0,
                    },
                    if c_idx == 0 { 8 } else { 4 },
                    false,
                    crate::surface_field::coupled::Context::phase_only(budget),
                ) {
                    let mut hom_c = target_hom;
                    hom_c.source_quad = chart.corners;
                    return Some(build_mesh_hit_details(
                        hit.payload,
                        &hom_c,
                        hit.samples,
                        hit.pixels,
                        hit.coords,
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

    None
}

// ==================== POSE GRAPH & CHANNEL HELPERS ====================

#[derive(Clone, Copy)]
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

fn pose_observations(nodes: &[crate::pose_graph::FinderNode]) -> Vec<FinderObs> {
    nodes
        .iter()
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
        .collect()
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
    budget: &BudgetTracker<'_>,
) -> (Vec<PackedPoseTask>, Vec<FinderObs>) {
    let (hyps, cliques, pg_nodes) = POSE_GRAPH.with_borrow_mut(|pg| {
        pg.extract_pose_graph_internal(
            gray,
            binary,
            threshold,
            width,
            height,
            generation,
            max_cliques,
            single_mode,
            tier,
            Some(budget),
        );
        (
            pg.hypotheses_slice().to_vec(),
            pg.clique_finders_slice().to_vec(),
            pg.nodes_slice().to_vec(),
        )
    });

    let count = hyps.len() / HYPOTHESIS_STRIDE;
    let mut tasks = Vec::with_capacity(count);
    let mut clique_idx = 0usize;
    let all_finders = pose_observations(&pg_nodes);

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
    budget: &BudgetTracker<'_>,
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
        budget,
    );
    if trace.wants_finders() && !finders.is_empty() {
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

#[derive(Clone, Copy)]
enum LocalPlane {
    Crop,
    Upsampled(usize),
}

/// The cropped and enlarged planes have their own coordinates. Resolve
/// roles first, as on the primary image, so equivalent permutations do
/// not start the same verification chain twice. Visits are local to this
/// plane. Time and verification charges still belong to the parent frame.
fn read_local_plane(
    lattice_policy: LatticePolicy,
    view: ImageView<'_>,
    binary: &[u8],
    scale: SensorScale,
    source: LocalPlane,
    gen: u64,
    budget: &BudgetTracker<'_>,
) -> Option<HitDetails> {
    let (gray, w, h) = (view.data, view.width, view.height);
    let cands = harvest_single_plane_finders(binary, w, h, 0, budget);
    let poses =
        select_top_three_finder_poses_with_frame_until(&cands, Some((gray, w, h)), 3, Some(budget));
    let mut visits = observations::roles::Visits::default();
    for (idx, pose) in poses.into_iter().enumerate() {
        let (channel, offset, prior) = match source {
            LocalPlane::Crop => {
                if !budget.can_afford_us(400) {
                    break;
                }
                ("tier3-saliency-roi", idx as u64 * 17, 0.78)
            }
            LocalPlane::Upsampled(sc) => ("tier3-nyquist-2x", (sc * 100 + idx) as u64, 0.76),
        };
        let mut task = HypothesisTask::new(
            HypothesisKind::ThreeFinder(pose),
            SamplePlane::RawL0,
            channel,
            gen.wrapping_add(offset),
            true,
            prior,
        );
        loop {
            match evaluate_hypothesis_rung(
                lattice_policy,
                task,
                gray,
                view,
                scale,
                w,
                h,
                budget,
                &qristal_hal::SequentialPool,
                RungContext::FULL,
                None,
                ProbeScope::Independent,
                None,
                Some(&mut visits),
            ) {
                RungStepOutcome::Decoded(hit) => return Some(hit),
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
    None
}

#[allow(clippy::too_many_arguments)]
fn try_2x_upsample(
    lattice_policy: LatticePolicy,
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
    let scales: &[usize] = if w.max(h) <= 180 { &[2, 4] } else { &[2] };
    for &sc in scales {
        let uw = w * sc;
        let uh = h * sc;
        if uw > 1080 || uh > 1080 || !budget.can_afford_us(1_000) {
            continue;
        }
        let inv_s = 1.0 / (sc as f64);
        let upix = uw * uh;
        let up_gray = upsample::cubic(src_gray, w, h, sc, budget)?;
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
        if !grid.apply_until(&up_gray, uw, 8, aux_bin, aux_thr, Some(budget)) {
            return None;
        }
        if let Some(mut hit) = read_local_plane(
            lattice_policy,
            up_view,
            aux_bin,
            up_scale,
            LocalPlane::Upsampled(sc),
            gen,
            budget,
        ) {
            remap_trace_points(&mut hit.manifold, |x, y| {
                sensor_scale.map_l0_to_sensor((x + 0.5) * inv_s - 0.5, (y + 0.5) * inv_s - 0.5)
            });
            for i in 0..4 {
                let lx = (hit.l0_corners[i].x + 0.5) * inv_s - 0.5;
                let ly = (hit.l0_corners[i].y + 0.5) * inv_s - 0.5;
                let (sx, sy) = sensor_scale.map_l0_to_sensor(lx, ly);
                hit.l0_corners[i] = Point2f { x: lx, y: ly };
                hit.symbol.corners[i] = Point2f { x: sx, y: sy };
                hit.manifold.corners[i] = Point2f { x: sx, y: sy };
            }
            return Some(hit);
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
    mut hit: HitDetails,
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
    if trace_out.wants_geometry() && !*recorded_trace_hit {
        *recorded_trace_hit = true;
        if hit.symbol.payload.transposed {
            let n = hit.soft.size;
            let centers = &mut hit.manifold.module_centers;
            for r in 0..n {
                for c in 0..r {
                    let (a, b) = (r * n + c, c * n + r);
                    hit.soft.llr.swap(a, b);
                    if !centers.is_empty() {
                        centers.swap(2 * a, 2 * b);
                        centers.swap(2 * a + 1, 2 * b + 1);
                    }
                }
            }
        }
        trace_out.on_manifold_and_rectified(hit.manifold, &hit.rectified, hit.rectified_size);
        if trace_out.wants_samples() {
            let tri = hit.soft.to_tristate(0.15);
            trace_out.on_sampled(hit.soft.size, &hit.soft.llr, &tri);
        }
        if trace_out.is_enabled() || trace_out.wants_samples() {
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
    }
    symbols.push(hit.symbol);
    symbols.len() >= max_syms
}

impl VisionEngine {
    fn finalize_result<S: TraceSink>(
        &self,
        symbols: Vec<DecodedSymbol>,
        mut timings: TimingsUs,
        budget: &BudgetTracker<'_>,
        clock: &dyn MonotonicClock,
        t_start: u64,
        trace: &mut S,
    ) -> VisionDecodeResult {
        budget.completed("finish", "frame", 0);
        #[cfg(feature = "observation-study")]
        if let Some(study) = self.study.as_deref() {
            study.finish(budget);
        }
        timings.total_us = clock.now_us().saturating_sub(t_start);
        let evals = budget.evaluations();
        if trace.is_enabled() {
            trace.on_finished(timings.clone(), evals);
        }
        VisionDecodeResult {
            status: if budget.is_aborted() {
                SearchStatus::Cancelled
            } else if !budget.has_time_budget() {
                SearchStatus::DeadlineReached
            } else {
                SearchStatus::Complete
            },
            symbols,
            timings,
            hypothesis_evaluations: evals,
        }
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
            weak_slope: f64::INFINITY,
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

    let (anisotropy, stretch_angle_rad, weak_slope) = if edge_hits >= 16 {
        let tr = sxx + syy;
        let diff = sxx - syy;
        let disc = (diff * diff + 4.0 * sxy * sxy).sqrt();
        let l_max = 0.5 * (tr + disc);
        let l_min = (0.5 * (tr - disc)).max(1e-3);
        let aniso = (l_max / l_min).sqrt().clamp(1.0, 12.0);
        let theta = 0.5 * (2.0 * sxy).atan2(diff);
        (aniso, theta, (l_min / edge_hits as f64).sqrt())
    } else {
        (1.0, 0.0, f64::INFINITY)
    };

    SceneSignature {
        min_luma,
        max_luma,
        mean_luma,
        shadow_gradient,
        anisotropy,
        stretch_angle_rad,
        weak_slope,
        is_structured_candidate: edge_hits >= 4 || dynamic_range >= 12,
    }
}

fn harvest_single_plane_finders(
    binary: &[u8],
    width: usize,
    height: usize,
    polarity: u8,
    budget: &BudgetTracker<'_>,
) -> Vec<FinderObs> {
    if !budget.has_time_budget() {
        return Vec::new();
    }
    CCL.with_borrow_mut(|ccl| {
        let n = ccl.detect_partition(binary, width, height, true, Some(budget));
        if ccl.partition.regions.is_empty() {
            return Vec::new();
        }
        let dark = &ccl.output_slice()[..n * 12];
        RUNS.with_borrow_mut(|runs| {
            let m = runs.scan_on_until(binary, width, height, Some(budget));
            if !budget.has_time_budget() {
                return Vec::new();
            }
            let run = &runs.output_slice()[..m * 4];
            let quads = dark
                .chunks_exact(12)
                .filter(|q| (q[4] - q[8]).hypot(q[5] - q[9]) >= q[2] * 0.45)
                .take(3)
                .count();
            if width * height <= 640 * 480 || (quads < 3 && (n != 0 || m != 0)) {
                TOPO.with_borrow_mut(|topo| {
                    let k = topo.detect_partition(&ccl.partition, width, height, Some(budget));
                    combine_finder_evidence(dark, run, &topo.output_slice()[..k * 12], polarity)
                })
            } else {
                combine_finder_evidence(dark, run, &[], polarity)
            }
        })
    })
}

fn harvest_octagonal_ring_finders(
    gray: &[u8],
    width: usize,
    height: usize,
    polarity: u8,
    budget: &BudgetTracker<'_>,
) -> Vec<FinderObs> {
    if !budget.can_afford_us(320) {
        return Vec::new();
    }
    TOPO.with_borrow_mut(|topo| {
        let cnt = topo.detect_ring_peaks_until(gray, width, height, Some(budget));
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

fn sensor_centers(centers: &[[f64; 2]], scale: SensorScale) -> Vec<f32> {
    centers
        .iter()
        .flat_map(|&[x, y]| {
            let (sx, sy) = scale.map_l0_to_sensor(x, y);
            [sx as f32, sy as f32]
        })
        .collect()
}

fn build_planar_hit_details(
    payload: DecodedQrPayload,
    hom: &PlanarHomography,
    soft: SoftGrid,
    sensor_scale: SensorScale,
    channel: &'static str,
    centers: Vec<[f64; 2]>,
) -> HitDetails {
    let mut hit = build_planar_hit_details_with_rect(
        payload,
        hom,
        (soft, None),
        Vec::new(),
        sensor_scale,
        channel,
    );
    hit.manifold.module_centers = sensor_centers(&centers, sensor_scale);
    hit
}

type ReadSamples = (
    SoftGrid,
    Option<alloc::boxed::Box<qristal_trace::ApertureEvidence>>,
);

fn build_planar_hit_details_with_rect(
    payload: DecodedQrPayload,
    hom: &PlanarHomography,
    soft: ReadSamples,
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
    (soft, aperture): ReadSamples,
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
        edge_fit: None,
        window: None,
        carrier: None,
        boundary: None,
        aperture,
        pose_finders: Vec::new(),
        rings: Vec::new(),
        sampling: if rectified.is_empty() {
            qristal_trace::SamplingSource::Direct
        } else {
            qristal_trace::SamplingSource::Rectified
        },
        transposed: payload.transposed,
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
        module_centers: Vec::new(),
        chart: None,
        addresses: None,
        temporal: None,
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

#[cfg(test)]
mod continuation_tests {
    use super::{HypothesisKind, LatticeImageKey};

    #[test]
    fn a_stale_grid_cannot_hide_a_fresh_periodic_symbol() {
        use super::{
            DecodeConfig, LatticeCheckpoint, LatticeContinuation, ThreeFinderPose, Version,
            VisionEngine,
        };
        use crate::geometry::FinderObs;
        use qristal_codec::{encode_str, EcLevel, EncodeOptions};
        use qristal_hal::{FixedClock, ImageView};
        let (w, h) = (396, 420);
        let v = Version::new(3).unwrap();
        let qr = encode_str(
            "pitch",
            EncodeOptions {
                version: Some(v),
                ec_level: EcLevel::H,
                mask: Some(2),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let mut image = vec![246; w * h];
        for (i, &b) in qr.modules.iter().enumerate() {
            if b == 0 {
                continue;
            }
            let x = 77 + 9 * (i % qr.size);
            let y = 46 + 9 * (i / qr.size);
            for r in y..y + 9 {
                image[r * w + x..r * w + x + 9].fill(9);
            }
        }
        let anchors = [(108., 77.), (306., 77.), (108., 275.)];
        let [tl, tr, bl] = anchors.map(|(cx, cy)| FinderObs {
            cx,
            cy,
            size: 63.,
            score: 1.,
            polarity: 0,
            corners: Some([(cx, cy); 4]),
            run_confirmed: true,
        });
        let pose = ThreeFinderPose {
            tl,
            tr,
            bl,
            avg_finder_px: 63.,
            est_version: v,
        };
        let view = ImageView::gray8(&image, w, h).unwrap();
        let bad_image = vec![120; w * h];
        for config in [DecodeConfig::default(), DecodeConfig::realtime_42ms()] {
            let baseline = VisionEngine::new().decode(view, &config, &FixedClock(0));
            assert_eq!(baseline.symbols[0].channel, "periodic-grid");
            for (prior, dims) in [(&bad_image, (w, h)), (&bad_image, (h, w)), (&image, (w, h))] {
                let identity = LatticeImageKey::capture(9., prior, dims, anchors);
                if config.budget.deadline_us == 42_000 && identity.stationary(&image, (w, h)) {
                    continue;
                }
                let mut reused = VisionEngine::new();
                reused.pending_lattice = Some(LatticeContinuation {
                    seed: HypothesisKind::ThreeFinder(pose),
                    identity,
                    checkpoint: LatticeCheckpoint::Pose,
                });
                let decoded = reused.decode(view, &config, &FixedClock(0));
                assert_eq!(decoded.symbols.len(), 1);
                assert_eq!(decoded.symbols[0].channel, baseline.symbols[0].channel);
                assert_eq!(decoded.symbols[0].payload.raw_bytes, b"pitch");
                assert_eq!(
                    decoded.hypothesis_evaluations,
                    baseline.hypothesis_evaluations
                );
            }
        }
    }

    #[test]
    fn translation_requires_three_matches_and_commits_atomically() {
        use super::{LatticeCheckpoint, LatticeContinuation, ThreeFinderPose, Version};
        use crate::geometry::FinderObs;
        use qristal_hal::{BudgetPolicy, BudgetTracker, FixedClock};
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        let dims = (180, 180);
        let anchors = [(40., 40.), (124., 40.), (40., 124.)];
        let [tl, tr, bl] = anchors.map(|(cx, cy)| FinderObs {
            cx,
            cy,
            size: 42.,
            score: 1.,
            polarity: 0,
            corners: Some([(cx, cy); 4]),
            run_confirmed: true,
        });
        let pose = ThreeFinderPose {
            tl,
            tr,
            bl,
            avg_finder_px: 42.,
            est_version: Version::new(1).unwrap(),
        };
        let mut seed = 1u32;
        let pixels: Vec<_> = (0..180 * 180)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            })
            .collect();
        let mut current = vec![0; pixels.len()];
        for y in 6..180 {
            current[(y - 6) * 180 + 9..(y - 5) * 180]
                .copy_from_slice(&pixels[y * 180..y * 180 + 171]);
        }
        let mut state = LatticeContinuation {
            seed: HypothesisKind::ThreeFinder(pose),
            identity: LatticeImageKey::capture(6., &pixels, dims, anchors),
            checkpoint: LatticeCheckpoint::Pose,
        };
        assert!(!state.register(&current, dims, &budget));
        state.checkpoint = LatticeCheckpoint::Measured {
            n: 21,
            xy: vec![[40., 124.]; 441],
            review: crate::chart_atlas::edge_fit::Review::Assessed,
            plane: None,
        };
        let mut damaged = current.clone();
        for y in 98..139 {
            damaged[y * 180 + 29..y * 180 + 70].fill(100);
        }
        assert!(!state.register(&damaged, dims, &budget));
        assert!(state.identity.stationary(&pixels, dims));
        assert!(state.register(&current, dims, &budget));
        assert_eq!(state.identity.anchors[2], (49., 118.));
        let HypothesisKind::ThreeFinder(pose) = state.seed else {
            panic!()
        };
        assert_eq!(pose.bl.corners.unwrap()[0], (49., 118.));
        let LatticeCheckpoint::Measured { xy, review, .. } = state.checkpoint else {
            panic!()
        };
        assert_eq!(review, crate::chart_atlas::edge_fit::Review::Pending);
        assert_eq!(xy[0], [49., 118.]);
    }
    #[test]
    fn continuation_checks_current_scene_and_three_finders() {
        let dims = (160, 160);
        let bright = vec![212; 160 * 160];
        let anchors = [(20., 20.), (124., 20.), (20., 124.)];
        let seed = LatticeImageKey::capture(4., &bright, dims, anchors);
        assert!(seed.matches(&bright, dims, &anchors));
        assert!(!seed.matches(&vec![12; 160 * 160], dims, &anchors));
        assert!(!seed.matches(&bright, (80, 320), &anchors));
        assert!(!seed.stationary(&bright, dims));
        let mut textured: Vec<_> = (0..160 * 160)
            .map(|i| {
                if ((i % 160) / 4 + (i / 160) / 4) % 2 == 0 {
                    40
                } else {
                    180
                }
            })
            .collect();
        let key = LatticeImageKey::capture(4., &textured, dims, anchors);
        assert!(key.stationary(&textured, dims));
        for y in 110..139 {
            for x in 7..34 {
                textured[y * 160 + x] = 100;
            }
        }
        assert!(!key.stationary(&textured, dims));
        let mut changed = anchors;
        changed[2].0 += 5.;
        assert!(!seed.matches(&bright, dims, &changed));
    }

    #[test]
    fn same_size_next_frame_invalidates_derived_planes_even_if_aborted() {
        use super::{DecodeConfig, ImageView, VisionEngine};
        use core::sync::atomic::AtomicBool;
        use qristal_hal::{FixedClock, SequentialPool};
        use qristal_trace::NullTraceSink;
        let mut engine = VisionEngine::new();
        let image = vec![80; 128 * 128];
        let view = ImageView::gray8(&image, 128, 128).unwrap();
        for plane in [
            &mut engine.ret_gray,
            &mut engine.hdr_gray,
            &mut engine.inv_gray,
            &mut engine.inv_bin,
            &mut engine.inv_ret_gray,
            &mut engine.aux_gray,
        ] {
            plane.resize(image.len(), 27);
        }
        let abort = AtomicBool::new(true);
        let r = engine.decode_with_pool_trace_and_abort(
            view,
            &DecodeConfig::realtime_42ms(),
            &FixedClock(0),
            &SequentialPool,
            &mut NullTraceSink,
            Some(&abort),
        );
        assert!(r.symbols.is_empty());
        for plane in [
            &engine.ret_gray,
            &engine.hdr_gray,
            &engine.inv_gray,
            &engine.inv_bin,
            &engine.inv_ret_gray,
            &engine.aux_gray,
        ] {
            assert!(plane.is_empty());
        }
    }
}
