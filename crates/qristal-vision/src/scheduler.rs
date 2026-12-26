//! One queue ranks sensor observations and five hypothesis rungs (0 through 4).
//! The base score approximates expected symbol yield per microsecond. A shared
//! observation can support several spatially distinct symbols. Admission checks
//! the predicted work separately, even when a competing observation gets priority.

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Ordering;

use qristal_codec::tables::Version;
use qristal_hal::{BudgetPolicy, BudgetTracker};
use qristal_trace::{Admission, TraceSink};

use crate::geometry::{FinderObs, PlanarHomography, ThreeFinderPose};
use crate::llr_sampler::RectifiedGeom;

/// Which conditioned grayscale plane a hypothesis samples from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplePlane {
    RawL0,
    InvertedL0,
    RetinexL0,
    HdrL0,
    InvertedRetinexL0,
    AuxDenoisedL0,
}

/// Role assignment of 2 surviving finders (`k = 2`) when 1 finder is occluded or blown out by glare.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwoFinderRole {
    /// `(first, second) = (TL, TR)` — missing `BL(0, N-7)` and `BR(N, N)`.
    TlTr,
    /// `(first, second) = (TL, BL)` — missing `TR(N-7, 0)` and `BR(N, N)`.
    TlBl,
    /// `(first, second) = (TR, BL)` — missing `TL(0, 0)` and `BR(N, N)`.
    TrBl,
}

/// First-class `k = 2` pose hypothesis retaining both surviving `7x7` finder observations.
#[derive(Clone, Copy, Debug)]
pub struct TwoFinderPose {
    pub first: FinderObs,
    pub second: FinderObs,
    pub role: TwoFinderRole,
    pub avg_finder_px: f64,
    pub est_version: Version,
    pub seed_hom: PlanarHomography,
}

/// Unified geometric pose seed across `k in {3, 2, 1, 0}` surviving finders.
#[derive(Clone, Debug)]
pub enum HypothesisKind {
    ThreeFinder(ThreeFinderPose),
    TwoFinder(TwoFinderPose),
    DirectChart {
        version: Version,
        img_to_rect: [f64; 9],
        geom: RectifiedGeom,
    },
}

/// Quantized execution rungs (`0.18ms -> 1.8ms -> 3.8ms -> 7.5ms -> 8.5ms`) preventing single-pose starvation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HypothesisRung {
    /// `~0.18 ms`: Camera-space landmark / sub-Nyquist lattice / local Golay(18,6) + unrefined warp + 5-tap LLR + fast RS.
    Rung0SeedProbe = 0,
    /// `~1.80 ms`: Camera-space topological alignment lock + subpixel outer-edge / missing-corner projection + `GrayChaseII`.
    Rung1ProjectiveAndAlign = 1,
    /// `~3.80 ms`: Unified `V1..V40` multi-alignment multigrid mesh + 2D Viterbi + `C0` Hinge Homology + pose-local `256^2` OTF deblur + Stage-IV + `OSD-2`.
    Rung2UnifiedMeshHingeDeblur = 2,
    /// `~7.50 ms`: `65x65` Quadrature Itoh Phase-Locked `SurfaceField` PDE (seeded from Rung 2 mesh) + `SO(2)` Cylindrical / Radial `ManifoldCalibrator`.
    Rung3PhaseFieldAndCylinder = 3,
    /// `~8.50 ms`: Bottom-Up Integer Lattice Transport (`Tree -> Exact Graph-TV Min-Cut + KKT Dual Persistency`) + CHART Rank-1 Crease Atlas + Disconnected-Island Quotient Syndrome Join.
    Rung4LatticeChartAtlas = 4,
}

impl HypothesisRung {
    pub(crate) fn trace_name(self) -> &'static str {
        match self {
            Self::Rung0SeedProbe => "Rung0SeedProbe",
            Self::Rung1ProjectiveAndAlign => "Rung1ProjectiveAndAlign",
            Self::Rung2UnifiedMeshHingeDeblur => "Rung2UnifiedMeshHingeDeblur",
            Self::Rung3PhaseFieldAndCylinder => "Rung3PhaseFieldAndCylinder",
            Self::Rung4LatticeChartAtlas => "Rung4LatticeChartAtlas",
        }
    }

    #[inline]
    pub const fn estimated_cost_us(self) -> u64 {
        match self {
            Self::Rung0SeedProbe => 180,
            Self::Rung1ProjectiveAndAlign => 1_800,
            Self::Rung2UnifiedMeshHingeDeblur => 3_800,
            Self::Rung3PhaseFieldAndCylinder => 3_600,
            Self::Rung4LatticeChartAtlas => 2_200,
        }
    }
}

/// Lazy `Rung 4` sensor-pyramid / feature-channel expansion actions interleaved in the same priority queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorChannel {
    /// Local half-resolution finder proposals, still sampled at L0.
    FocusedOctave,
    SignedBoundary([usize; 4]),
    /// Lattice orientation and period hypothesis within the proposed window.
    CarrierPhase([usize; 4]),
    /// Bottom-up `L3(1/8x) + L2(1/4x) + L1(1/2x)` raw pyramid proposal (`~1.6 ms`).
    CoarseOctavesL3L2L1,
    /// `L0(<=2048px)` raw binary CCL + Runs (+ Jordan contour tree only if `< 3` quads found).
    FineL0Raw,
    /// Fast `L1 + L0` polarity-inverted scan (`qr-inv-1.webp`, `qr-inv-2.webp`).
    InvertedFast,
    /// Optional native-resolution observations after inverted L1 seed evaluation.
    InvertedComplement,
    /// `GL(2)` anisotropic grazing-tilt stretch (`80°+`).
    Gl2AnisotropicTilt,
    /// Multi-octave Intrinsic Retinex + Dual-Tone Sigmoidal HDR (`bright_spots`, `brightness`, `glare`).
    RetinexAndDualToneHdr,
    /// `L2` (`<= 512px`) Cepstral Blind Pre-Deblur + 256-Bucket Flash-Cubical Persistent Homology (`blurred`, `bright_spots`, `Axis 25`).
    CoarseL2BlindDeblurAndTopo,
    /// Unified `k = 2` two-finder poses (across Raw / Retinex / HDR / Inverted) + `k in {1, 0}` occluded pose graph.
    OccludedPoseGraphK2K1K0,
    /// Native `L_sensor` (`12.2 MP`) high-res tile scan (`boofcv/lots`) & Bragg Saliency Top-3 ROI zoom.
    SensorHighResAndSaliency,
    /// `5 dB` sub-threshold octagonal concentric-ring matched filter (`1/2x` Raw + Retinex).
    SubThresholdRing5dB,
    /// Morphological dark closing (`radius = 1`) + `3x3` denoise (`qr-circles-1.webp` / dot-matrix).
    MorphDotMatrix,
    /// Sharp Nyquist cubic `2x/4x` upsampling (`max(w, h) <= 420`).
    SubNyquist2xUpsample,
    /// Test for a photographic displacement and remeasure finder rings.
    ExposureRings,
}

impl SensorChannel {
    /// A late proposal is useful only if a verifier can still run.
    /// Reserve one projective check and one graph probe when a secondary
    /// search has not yet produced a single evaluation. Direct readers
    /// and the primary detector retain their whole search window.
    pub(crate) fn follow_up_us(self, budget: &BudgetTracker<'_>) -> u64 {
        let window = budget.limit_elapsed_us();
        if budget.evaluations() != 0
            || window >= BudgetPolicy::exhaustive_offline().deadline_us
            || !matches!(
                self,
                Self::RetinexAndDualToneHdr
                    | Self::OccludedPoseGraphK2K1K0
                    | Self::SubThresholdRing5dB
                    | Self::CoarseL2BlindDeblurAndTopo
                    | Self::SensorHighResAndSaliency
                    | Self::InvertedFast
                    | Self::MorphDotMatrix
                    | Self::Gl2AnisotropicTilt
                    | Self::SubNyquist2xUpsample
                    | Self::InvertedComplement
            )
        {
            return 0;
        }
        let check = HypothesisRung::Rung1ProjectiveAndAlign.estimated_cost_us()
            + HypothesisRung::Rung4LatticeChartAtlas.estimated_cost_us();
        check.min(window / 8)
    }

    pub(crate) fn trace_name(self) -> &'static str {
        match self {
            Self::FocusedOctave => "FocusedOctave",
            Self::SignedBoundary(_) => "SignedBoundary",
            Self::CarrierPhase(_) => "CarrierPhase",
            Self::CoarseOctavesL3L2L1 => "CoarseOctavesL3L2L1",
            Self::FineL0Raw => "FineL0Raw",
            Self::InvertedComplement => "InvertedComplement",
            Self::InvertedFast => "InvertedFast",
            Self::Gl2AnisotropicTilt => "Gl2AnisotropicTilt",
            Self::RetinexAndDualToneHdr => "RetinexAndDualToneHdr",
            Self::CoarseL2BlindDeblurAndTopo => "CoarseL2BlindDeblurAndTopo",
            Self::OccludedPoseGraphK2K1K0 => "OccludedPoseGraphK2K1K0",
            Self::SensorHighResAndSaliency => "SensorHighResAndSaliency",
            Self::SubThresholdRing5dB => "SubThresholdRing5dB",
            Self::MorphDotMatrix => "MorphDotMatrix",
            Self::SubNyquist2xUpsample => "SubNyquist2xUpsample",
            Self::ExposureRings => "ExposureRings",
        }
    }

    #[inline]
    pub const fn estimated_cost_us(self) -> u64 {
        self.estimated_cost_us_for_pixels(307_200)
    }

    /// Variable cost of an image-wide L0 sweep. The raw binary plane
    /// and its finder nodes survive for the rest of this generation.
    pub(crate) const fn sweep_us(pixels: usize) -> u64 {
        (2_400 * pixels as u64) / 1_000_000
    }

    /// Area-dependent estimate for ordering and admission. Full-resolution
    /// paths also check their own cost and the current clock before work.
    #[inline]
    pub const fn estimated_cost_us_for_pixels(self, pixels: usize) -> u64 {
        let px = pixels as u64;
        // Auxiliary radiometric/morphological channels decouple finder proposal onto `L1` (`1/2x`, `px / 4`)
        // when `pixels > 307_200`, and `CoarseL2BlindDeblurAndTopo` runs on `L2` (`px / 16`).
        let l1_px = if px > 307_200 { px / 4 } else { px };
        let l2_px = if px > 120_000 { px / 16 } else { px / 4 };
        match self {
            Self::SignedBoundary(_) => 3_400,
            Self::FocusedOctave => 600 + (1_150 * px) / 1_000_000,
            Self::CarrierPhase(_) => 2_200 + px / 2_500,
            Self::CoarseOctavesL3L2L1 => 800 + (2_200 * px) / 1_000_000,
            Self::FineL0Raw => 1_000 + (8_200 * px) / 1_000_000,
            Self::InvertedComplement => 1_000 + 9_800 * px / 1_000_000,
            Self::InvertedFast => 900 + (9_500 * l1_px) / 1_000_000,
            Self::Gl2AnisotropicTilt => 1_100 + (14_500 * px) / 1_000_000,
            Self::RetinexAndDualToneHdr => 1_800 + (16_500 * l1_px) / 1_000_000,
            Self::CoarseL2BlindDeblurAndTopo => 1_900 + (14_000 * l2_px) / 1_000_000,
            // This channel always requests L0 binary and raw finder support.
            Self::OccludedPoseGraphK2K1K0 => 1_400 + (9_500 * px) / 1_000_000,
            Self::SensorHighResAndSaliency => 1_600 + (10_500 * px) / 1_000_000,
            Self::SubThresholdRing5dB => 1_500 + (11_500 * l1_px) / 1_000_000,
            Self::MorphDotMatrix => 1_500 + (16_000 * l1_px) / 1_000_000,
            Self::SubNyquist2xUpsample => 1_800 + (6_000 * px) / 1_000_000,
            Self::ExposureRings => 2_700 + (6_400 * px) / 1_000_000,
        }
    }
}

/// Carried geometric & radiometric posterior state of a single candidate pose across Rungs `0..=3`.
#[derive(Clone, Debug)]
pub struct HypothesisTask {
    pub kind: HypothesisKind,
    pub plane: SamplePlane,
    pub rung: HypothesisRung,
    pub channel: &'static str,
    pub generation_tag: u64,
    pub allow_landmark_fast_path: bool,
    pub hit_prob: f64,
    pub locked_version: Option<Version>,
    pub golay_locked: bool,
    pub collinear_seed: Option<(f64, Version, [(f64, f64); 4])>,
    pub refined_quad: Option<[(f64, f64); 4]>,
    pub best_hom: Option<PlanarHomography>,
    pub best_struct_ratio: f64,
    pub best_corner_ratio: f64,
    pub best_align_corr: Option<((f64, f64), (f64, f64))>,
    pub best_mesh_coords: Vec<f32>,
    pub recorded_eval: bool,
    pub tried_lattice_chart: bool,
    /// Dedicated resumable lattice task. Localize corners at native or enlarged scale.
    pub detail_lattice: bool,
    /// Roles have been chosen, including a queued runner-up.
    pub roles_fixed: bool,
    /// L1 observation window, present on seeds and their descendants.
    pub window: Option<alloc::boxed::Box<qristal_trace::SearchWindow>>,
}

/// The interpolator visits the raster. Calibration visits the modules.
/// Reserve both before rendering, even when the version estimate is wrong.
pub(crate) fn sampling_cost_us(geom: RectifiedGeom) -> u64 {
    let n = geom.qr_size as u64;
    100 + n.saturating_mul(n) / 15
}

pub(crate) fn rectification_cost_us(geom: RectifiedGeom, bicubic: bool) -> u64 {
    let px = geom.output_size as u64;
    150 + px.saturating_mul(px) / if bicubic { 50 } else { 120 } + sampling_cost_us(geom)
}

/// A related probe shares a time slice with its own geometric continuation.
/// Its depth of verification differs from a competing, unrelated seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProbeScope {
    Independent,
    Precursor,
    Competing,
}

impl HypothesisTask {
    /// Initial R1 fan-out. A new measurement may insert one additional version.
    pub(crate) const fn initial_version_limit(locked: bool) -> usize {
        if locked {
            2
        } else {
            4
        }
    }

    /// Estimate work to rank a chain, independently of the cost to admit
    /// its first probe. A run-only pose has weak support for the version.
    /// Interpolate between one raster and the initial search list using
    /// the current miss score. This is a priority heuristic, not a charge
    /// against the evaluation count, deadline, or verification ledger.
    fn ranking_cost_us(&self, first: u64) -> f64 {
        let first = first as f64;
        if self.rung != HypothesisRung::Rung1ProjectiveAndAlign
            || self.golay_locked
            || self.collinear_seed.is_some()
            || self.window.is_some()
        {
            return first;
        }
        let (HypothesisKind::ThreeFinder(pose), Some(h)) = (&self.kind, self.best_hom) else {
            return first;
        };
        if [&pose.tl, &pose.tr, &pose.bl]
            .iter()
            .filter(|f| f.corners.is_some())
            .count()
            >= 2
        {
            return first;
        }
        let extra = (Self::initial_version_limit(false) - 1) as f64;
        let rasters = 1.0 + extra * (1.0 - self.hit_prob.clamp(0.0, 1.0));
        first.max(rasters * rectification_cost_us(h.geom, false) as f64)
    }

    fn direct_probe_of(&self, graph: &Self) -> bool {
        self.rung == HypothesisRung::Rung0SeedProbe
            && graph.rung == HypothesisRung::Rung4LatticeChartAtlas
            && self.window.is_none()
            && graph.window.is_none()
            && self.best_hom.is_none()
            && self.plane == graph.plane
            && matches!((&self.kind, &graph.kind),
                (HypothesisKind::ThreeFinder(a), HypothesisKind::ThreeFinder(b)) if a == b)
    }

    /// A two-finder job first reads n² physical samples. Only the queued
    /// raster fallback and direct chart pay for the whole output area.
    fn estimated_cost_us(&self) -> u64 {
        let simple = self.rung.estimated_cost_us();
        // A resolved window usually pays for both the primary warp and
        // its alignment correction. Price this using the average pitch
        // used by the rasterizer. An unresolved window or a version
        // without an alignment ring retains the single-warp estimate.
        if self.rung == HypothesisRung::Rung1ProjectiveAndAlign {
            if let Some(h) = self.best_hom {
                let corrected = self.window.is_some()
                    && h.geom.qr_size > 21
                    && matches!(&self.kind,HypothesisKind::ThreeFinder(p) if p.avg_finder_px >= ThreeFinderPose::NATIVE_SPAN);
                let raster = rectification_cost_us(h.geom, false);
                return if corrected {
                    // The alignment search and version checks consume time
                    // in addition to both projected reads.
                    simple.saturating_add(raster.saturating_mul(2))
                } else {
                    simple.max(raster)
                };
            }
        }
        // A detailed graph on a clipped detection still spans the entire
        // symbol. Charge its module cost before competing with the raster.
        if self.rung == HypothesisRung::Rung4LatticeChartAtlas && self.window.is_some() {
            if let HypothesisKind::ThreeFinder(p) = self.kind {
                let n = p.est_version.matrix_size() as u64;
                return simple.max(2 * n * n);
            }
        }
        if self.rung != HypothesisRung::Rung0SeedProbe {
            return simple;
        }
        let (geom, bicubic) = match &self.kind {
            HypothesisKind::TwoFinder(t) if self.best_hom.is_none() => {
                let n = t.seed_hom.geom.qr_size as u64;
                return if self.window.is_some() {
                    simple.max(460 + n * n / 8)
                } else {
                    simple.max(75 + n * n / 6)
                };
            }
            HypothesisKind::TwoFinder(t) => (t.seed_hom.geom, t.avg_finder_px / 7.0 < 3.2),
            HypothesisKind::DirectChart { geom, .. } => (*geom, true),
            HypothesisKind::ThreeFinder(p) => {
                let Some(h) = self.best_hom else {
                    let n = p.est_version.matrix_size() as u64;
                    return simple.max(n * n / 6);
                };
                (h.geom, false)
            }
        };
        simple.max(rectification_cost_us(geom, bicubic))
    }

    #[inline]
    pub fn new(
        kind: HypothesisKind,
        plane: SamplePlane,
        channel: &'static str,
        generation_tag: u64,
        allow_landmark_fast_path: bool,
        prior_prob: f64,
    ) -> Self {
        Self {
            kind,
            plane,
            rung: HypothesisRung::Rung0SeedProbe,
            channel,
            generation_tag,
            allow_landmark_fast_path,
            hit_prob: prior_prob.clamp(0.02, 0.99),
            locked_version: None,
            golay_locked: false,
            collinear_seed: None,
            refined_quad: None,
            best_hom: None,
            best_struct_ratio: 0.0,
            best_corner_ratio: 0.0,
            best_align_corr: None,
            best_mesh_coords: Vec::new(),
            recorded_eval: false,
            tried_lattice_chart: false,
            detail_lattice: false,
            roles_fixed: false,
            window: None,
        }
    }
}

/// Action popped from the unified Anytime priority queue.
#[derive(Clone, Debug)]
pub enum ScheduledAction {
    ExpandChannel(SensorChannel),
    EvaluateHypothesis(HypothesisTask),
}

impl ScheduledAction {
    #[inline]
    pub fn estimated_cost_us(&self) -> u64 {
        match self {
            Self::ExpandChannel(ch) => ch.estimated_cost_us(),
            Self::EvaluateHypothesis(h) => h.estimated_cost_us(),
        }
    }
}

#[derive(Clone, Debug)]
struct QueueEntry {
    utility: f64,
    est_cost_us: u64,
    seq: u64,
    action: ScheduledAction,
}

impl PartialEq for QueueEntry {
    fn eq(&self, other: &Self) -> bool {
        self.utility.to_bits() == other.utility.to_bits() && self.seq == other.seq
    }
}

impl Eq for QueueEntry {}

impl PartialOrd for QueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueueEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by `utility`, deterministic FIFO tie-breaker (`smaller seq` wins).
        self.utility
            .total_cmp(&other.utility)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// FIFO identity and logical admission limit of the last successful pop.
#[derive(Default, Clone, Copy)]
pub(crate) struct Offer {
    pub seq: u64,
    pub horizon_us: u64,
    pub eval_limit: u64,
}

impl Offer {
    /// Price a second full observation inside the reader's calibrated
    /// acquisition window. The short queue prefix admits a seed, not a
    /// complete portfolio. After the window expires, unlock the extension.
    pub(crate) fn choice_us(self, elapsed: u64, remaining: u64, preparation_us: u64) -> u64 {
        // Both the offer and elapsed time use engine-relative microseconds.
        // Translate the reference boundary too. The physical remainder was
        // already shortened by the caller and must not be debited again.
        let realtime = crate::engine::search_window_us(BudgetPolicy::realtime_42ms().deadline_us)
            .saturating_sub(preparation_us);
        if self.horizon_us != 0 && self.horizon_us <= realtime && elapsed < realtime {
            remaining.min(realtime - elapsed)
        } else {
            remaining
        }
    }
}

/// Deterministic Max-Utility Anytime Scheduler shared across single-QR, multi-QR, realtime, and offline modes.
pub struct AnytimeScheduler {
    frame_cost_scale: f64,
    pub(crate) skipped_for_budget: bool,
    heap: BinaryHeap<QueueEntry>,
    // These entries are owned by the same frame and retain their FIFO id.
    deferred: Vec<QueueEntry>,
    horizons: [Option<BudgetPolicy>; 2],
    next_seq: u64,
    pub(crate) admitted: Offer,
}

impl Default for AnytimeScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl AnytimeScheduler {
    #[inline]
    pub fn new() -> Self {
        Self {
            heap: BinaryHeap::with_capacity(128),
            deferred: Vec::new(),
            horizons: [None; 2],
            frame_cost_scale: 1.0,
            skipped_for_budget: false,
            next_seq: 0,
            admitted: Offer::default(),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.heap.clear();
        self.deferred.clear();
        self.horizons = [None; 2];
        self.next_seq = 0;
        self.admitted = Offer::default();
        self.frame_cost_scale = 1.0;
        self.skipped_for_budget = false;
    }

    /// Calibrate admission to this frame's measured pyramid throughput. Keep
    /// candidate ranking independent of thermal state and past frames.
    pub(crate) fn observe_coarse_cost(&mut self, pixels: usize, elapsed_us: u64) {
        let expected = SensorChannel::CoarseOctavesL3L2L1.estimated_cost_us_for_pixels(pixels);
        self.frame_cost_scale = (elapsed_us as f64 / expected as f64).clamp(1.0, 16.0);
    }

    /// One L0 pass refines the entire coarse field. Independent triples give
    /// an estimate of its reach, capped by the caller's remaining output slots.
    /// The pose graph claims finder nodes once in multi-symbol mode. Apply
    /// this credit once when that graph is first observed, before allocating
    /// the rest of the budget to expensive refinements of individual symbols.
    pub(crate) fn observe_field_support(&mut self, triples: usize, slots: usize) {
        let reach = triples.min(slots);
        if reach < 2 {
            return;
        }
        let mut queue = core::mem::take(&mut self.heap).into_vec();
        for entry in queue.iter_mut().chain(&mut self.deferred) {
            if matches!(
                entry.action,
                ScheduledAction::ExpandChannel(SensorChannel::FineL0Raw)
            ) {
                entry.utility *= reach as f64;
            }
        }
        self.heap = queue.into();
    }

    /// For a small view, a complete pyramid and its measured seed probes
    /// cost little. Give them precedence. Larger views have more to gain
    /// by localizing the ink before running connected components.
    pub(crate) fn offer_focus(&mut self, pixels: usize) {
        let large = (pixels as f64 / 307_200.0 - 1.0).clamp(0.0, 2.0);
        self.push_channel_for_pixels(SensorChannel::FocusedOctave, 0.26 + 0.28 * large, pixels);
    }

    /// Reweight raw and inverted discovery after observing a ring on a
    /// coarse plane. This bounded scheduling preference does not eliminate
    /// either polarity or discount its actual admission cost.
    pub(crate) fn observe_findings(&mut self, evidence: f64, needs_native: bool) {
        let delta = evidence.clamp(-0.9, 0.9);
        if delta == 0. || !delta.is_finite() {
            return;
        }
        // Re-price the one existing raw observation against refinements
        // of the same partially measured axes. Grant no new evaluation or time.
        // A deferred job stays deferred until its original horizon expands.
        let discovery = if needs_native && delta > 0. {
            self.heap
                .iter()
                .chain(&self.deferred)
                .filter_map(|q| {
                    matches!(q.action, ScheduledAction::EvaluateHypothesis(_)).then_some(q.utility)
                })
                .fold(0., f64::max)
                * (1. + f64::EPSILON)
        } else {
            0.
        };
        // A confirmed polarity distinguishes the two alternatives but
        // need not outperform independent evidence on the same exposure.
        // Keep the same raw:inverted odds without increasing either offer.
        let normalizer = 1. + delta.abs();
        let mut queue = core::mem::take(&mut self.heap).into_vec();
        for entry in queue.iter_mut().chain(&mut self.deferred) {
            match entry.action {
                ScheduledAction::ExpandChannel(SensorChannel::FineL0Raw) => {
                    entry.utility = (entry.utility * ((1. + delta) / normalizer)).max(discovery)
                }
                ScheduledAction::ExpandChannel(SensorChannel::InvertedFast) => {
                    entry.utility *= (1. - delta) / normalizer
                }
                _ => {}
            }
        }
        self.heap = queue.into();
    }

    pub(crate) fn frame_cost_us(&self, estimate: u64) -> u64 {
        (estimate as f64 * self.frame_cost_scale).ceil() as u64
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.heap.len() + self.deferred.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty() && self.deferred.is_empty()
    }

    /// Enqueues a lazy `SensorChannel` expansion with prior probability `prior_prob` (default `640x480` scale).
    #[inline]
    pub fn push_channel(&mut self, channel: SensorChannel, prior_prob: f64) {
        self.push_channel_for_pixels(channel, prior_prob, 307_200);
    }

    /// Enqueues a lazy `SensorChannel` expansion calibrated to `pixels = l0_w * l0_h`.
    #[inline]
    pub fn push_channel_for_pixels(
        &mut self,
        channel: SensorChannel,
        prior_prob: f64,
        pixels: usize,
    ) {
        let cost = channel.estimated_cost_us_for_pixels(pixels).max(1);
        // Rank the raw pass by its marginal cost. Subsequent radiometric
        // and occlusion proposals can share its binary plane and pose graph.
        // Admission still charges the full pass, even if they never run.
        let marginal = if channel == SensorChannel::FineL0Raw {
            cost.saturating_sub(SensorChannel::sweep_us(pixels)).max(1)
        } else {
            cost
        };
        let utility = prior_prob.clamp(1e-4, 1.0) / (marginal as f64);
        let seq = self.next_seq;
        self.next_seq += 1;
        self.heap.push(QueueEntry {
            utility,
            est_cost_us: cost,
            seq,
            action: ScheduledAction::ExpandChannel(channel),
        });
    }

    /// A uniform displacement of five pixels obeys |u.grad B| <= range/5
    /// in the continuous model. The measured two-pixel differences and
    /// background make the following *proposal* gate empirical. It can
    /// never exclude the other optical channels or authorize a decode.
    pub(crate) fn offer_exposure(&mut self, pixels: usize, weak_slope: f64, range: u8) {
        if range < 36 || !weak_slope.is_finite() || weak_slope > 0.12 * f64::from(range) {
            return;
        }
        let channel = SensorChannel::ExposureRings;
        let seq = self.next_seq;
        self.next_seq += 1;
        // Rank by the cheap spectral test, admit at the higher cost of a
        // positive observation including a complete second coarse pyramid.
        let test_utility: f64 = 0.55 / 300.;
        // As with the competing lattice, reserve one turn before costly
        // promotion when even the best raw pair probe has failed. A strong
        // blur proposal can cause many aliases on the same failed view.
        let utility = if weak_slope <= 0.10 * f64::from(range) {
            self.heap.peek().map_or(test_utility, |head| {
                test_utility.max(head.utility * (1. + f64::EPSILON))
            })
        } else {
            test_utility
        };
        self.heap.push(QueueEntry {
            utility,
            seq,
            est_cost_us: channel.estimated_cost_us_for_pixels(pixels),
            action: ScheduledAction::ExpandChannel(channel),
        });
    }

    /// Enqueues or promotes a `HypothesisTask` at its current `rung` using `task.hit_prob / E[cost_us]`.
    #[inline]
    pub fn push_hypothesis(&mut self, task: HypothesisTask) {
        self.enqueue_hypothesis(task, None);
    }

    /// Rank the direct read and its lattice as one observation. Keeping
    /// the read first must not demote both behind unrelated refinements.
    /// Multiple similar planar seeds otherwise consume the time needed
    /// by the geometric alternative. A large, poorly resolved window may need
    /// several octaves, so keep its original cost-based priority. When the
    /// native plane already resolves the lattice, charge the full module count
    /// on admission without demoting it behind every projective refinement.
    pub(crate) fn push_competing_lattice(&mut self, task: HypothesisTask, compressed: bool) {
        if task.window.is_some()
            && task.estimated_cost_us() > task.rung.estimated_cost_us()
            && !matches!(&task.kind, HypothesisKind::ThreeFinder(p) if p.resolves_native_lattice())
        {
            self.enqueue_hypothesis(task, None);
            return;
        }
        let mut top_seed: Option<f64> = None;
        let mut precursor: Option<&QueueEntry> = None;
        for entry in &self.heap {
            let ScheduledAction::EvaluateHypothesis(h) = &entry.action else {
                continue;
            };
            if h.rung != HypothesisRung::Rung0SeedProbe {
                continue;
            }
            top_seed = Some(top_seed.map_or(entry.utility, |u| u.max(entry.utility)));
            if !compressed && h.direct_probe_of(&task) && precursor.is_none_or(|prev| entry > prev)
            {
                precursor = Some(entry);
            }
        }
        if let (Some(seed), Some(top)) = (precursor, top_seed) {
            if seed.utility < top {
                // Reuse the backing storage. Only change the rank. Keep
                // FIFO sequence, admission estimate and verification cost.
                let seq = seed.seq;
                let mut entries = core::mem::take(&mut self.heap).into_vec();
                if let Some(e) = entries.iter_mut().find(|e| e.seq == seq) {
                    e.utility = top;
                }
                self.heap = entries.into();
            }
        }
        self.enqueue_hypothesis(
            task,
            top_seed.map(|utility| {
                if compressed {
                    utility * (1.0 + f64::EPSILON)
                } else {
                    utility
                }
            }),
        );
    }

    pub(crate) fn probe_scope(&self, seed: &HypothesisTask) -> ProbeScope {
        let mut scope = ProbeScope::Independent;
        for (graph, pose) in self.ready_graphs() {
            // Native sampling supports shifted phase verification. Preserve
            // the cheap probe for under-resolved triples to fund the lattice.
            if pose.resolves_native_lattice() && seed.direct_probe_of(graph) {
                return ProbeScope::Precursor;
            }
            scope = ProbeScope::Competing;
        }
        scope
    }

    /// The native observation may still provide a third real finder.
    /// Preserve its place. Equal utility retains FIFO priority for the
    /// existing raw sweep and leaves admission and the actual cost intact.
    pub(crate) fn push_after_native(&mut self, task: HypothesisTask) {
        let utility = self.heap.iter().chain(&self.deferred).find_map(|q| {
            matches!(
                q.action,
                ScheduledAction::ExpandChannel(SensorChannel::FineL0Raw)
            )
            .then_some(q.utility)
        });
        self.enqueue_hypothesis(task, utility);
    }

    /// A run-only two-finder guess cannot justify taking time away
    /// from a three-finder seed.
    /// Only an executable observation can replace missing evidence.
    /// A held lattice must not block a cheaper way to acquire it now.
    fn ready_graphs(&self) -> impl Iterator<Item = (&HypothesisTask, &ThreeFinderPose)> {
        self.heap.iter().filter_map(|entry| match &entry.action {
            ScheduledAction::EvaluateHypothesis(task)
                if task.rung == HypothesisRung::Rung4LatticeChartAtlas =>
            {
                match &task.kind {
                    HypothesisKind::ThreeFinder(pose) => Some((task, pose)),
                    _ => None,
                }
            }
            _ => None,
        })
    }

    pub(crate) fn ready_triples(&self) -> impl Iterator<Item = &ThreeFinderPose> {
        self.ready_graphs().map(|(_, pose)| pose)
    }

    /// A stationary, locally rechecked proposal can resume ahead of full-frame discovery.
    pub(crate) fn push_continued_lattice(&mut self, task: HypothesisTask) {
        self.enqueue_hypothesis(task, Some(1.0));
    }

    fn enqueue_hypothesis(&mut self, task: HypothesisTask, priority: Option<f64>) {
        let cost = task.estimated_cost_us();
        let utility =
            priority.unwrap_or_else(|| task.hit_prob.clamp(1e-4, 1.0) / task.ranking_cost_us(cost));
        let seq = self.next_seq;
        self.next_seq += 1;
        self.heap.push(QueueEntry {
            utility,
            est_cost_us: cost,
            seq,
            action: ScheduledAction::EvaluateHypothesis(task),
        });
    }

    /// Preserve priority for actions affordable at the shorter contracts.
    /// These are absolute admission windows. An admitted observation uses
    /// the frame clock through verification and is not cancelled at the
    /// intermediate boundary. This is not wall-clock monotonicity.
    pub(crate) fn protect(&mut self, contract: BudgetPolicy, preparation_us: u64) {
        let mut active = [BudgetPolicy::realtime_16ms(), BudgetPolicy::realtime_42ms()]
            .into_iter()
            .filter(|p| p.deadline_us < contract.deadline_us)
            .map(|p| BudgetPolicy {
                deadline_us: crate::engine::search_window_us(p.deadline_us)
                    .saturating_sub(preparation_us),
                ..p
            });
        self.horizons = [active.next(), active.next()];
    }

    pub fn pop_next_affordable(&mut self, budget: &BudgetTracker<'_>) -> Option<ScheduledAction> {
        self.pop_traced(budget, &mut qristal_trace::NullTraceSink)
    }

    pub(crate) fn pop_traced<S: TraceSink>(
        &mut self,
        budget: &BudgetTracker<'_>,
        trace: &mut S,
    ) -> Option<ScheduledAction> {
        // Only the priority queue advances. All windows share one epoch,
        // evaluation count, verification ledger and cancellation flag.
        while let Some(policy) = self.horizons[0] {
            let gate = budget.horizon(policy);
            if let Some(action) = self.select(&gate, Some(budget.limit_elapsed_us()), trace) {
                return Some(action);
            }
            self.heap.extend(self.deferred.drain(..));
            self.horizons = [self.horizons[1], None];
        }
        self.select(budget, None, trace)
    }

    fn select<S: TraceSink>(
        &mut self,
        budget: &BudgetTracker<'_>,
        extension: Option<u64>,
        trace: &mut S,
    ) -> Option<ScheduledAction> {
        while !self.heap.is_empty() {
            let start = budget.elapsed_us();
            let captured = budget.evaluations();
            let limit = budget.evaluation_limit();
            let remaining = budget.limit_elapsed_us().saturating_sub(start);
            let aborted = budget.is_aborted();
            let stopped = aborted || remaining == 0 || captured >= limit;
            let entry = self.heap.peek()?;
            let gate = match entry.action {
                ScheduledAction::ExpandChannel(ch) => self
                    .frame_cost_us(entry.est_cost_us)
                    .max(250)
                    .saturating_add(ch.follow_up_us(budget)),
                ScheduledAction::EvaluateHypothesis(_) => {
                    self.frame_cost_us(entry.est_cost_us * 13 / 20).max(120)
                }
            };
            let fits = !stopped && remaining >= gate;
            if trace.wants_admissions() {
                let (work, channel) = match &entry.action {
                    ScheduledAction::ExpandChannel(ch) => ("channel", ch.trace_name()),
                    ScheduledAction::EvaluateHypothesis(h) => (h.rung.trace_name(), h.channel),
                };
                let reason = if aborted {
                    "cancelled"
                } else if remaining == 0 {
                    "deadline"
                } else if captured >= limit {
                    "evaluations"
                } else if fits {
                    "admit"
                } else if extension.is_some() {
                    "hold"
                } else {
                    "drop"
                };
                trace.on_admission(Admission {
                    seq: entry.seq,
                    work,
                    channel,
                    reason,
                    start_us: start,
                    gate_us: gate,
                    remaining_us: remaining,
                    frame_remaining_us: extension.map_or(remaining, |d| d.saturating_sub(start)),
                    evaluations: captured as u64,
                    eval_limit: limit as u64,
                    trials: budget.verification_ledger().trials() as u64,
                    spent_q48: budget.verification_ledger().spent_alpha_q48(),
                });
            }
            if stopped {
                if extension.is_none() {
                    self.skipped_for_budget = true;
                    self.heap.clear();
                }
                return None;
            }
            let entry = self.heap.pop()?;
            if fits {
                self.admitted = Offer {
                    seq: entry.seq,
                    horizon_us: budget.limit_elapsed_us(),
                    eval_limit: limit as u64,
                };
                budget.completed("dispatch", "queue", entry.seq);
                return Some(entry.action);
            }
            if extension.is_some() {
                self.deferred.push(entry);
            } else {
                self.skipped_for_budget = true;
            }
        }
        None
    }

    /// Drains a batch of up to `max_batch` ready `Rung 0` hypotheses sitting near the top of the queue
    /// for multi-core work-stealing evaluation on dense multi-QR walls (`boofcv/lots`).
    pub fn pop_rung0_parallel_batch(
        &mut self,
        max_batch: usize,
        budget: &BudgetTracker<'_>,
    ) -> Vec<HypothesisTask> {
        let mut batch = Vec::new();
        let mut deferred = Vec::new();
        while batch.len() < max_batch && budget.can_afford_us(150) {
            let Some(entry) = self.heap.pop() else {
                break;
            };
            match entry.action {
                ScheduledAction::EvaluateHypothesis(h)
                    if h.rung == HypothesisRung::Rung0SeedProbe =>
                {
                    batch.push(h);
                }
                other => {
                    deferred.push(QueueEntry {
                        action: other,
                        ..entry
                    });
                    // Stop batching if the top of the heap is no longer Rung 0
                    if batch.is_empty() {
                        break;
                    }
                }
            }
        }
        for d in deferred {
            self.heap.push(d);
        }
        batch
    }
}

/// Computes the updated decode posterior $\hat{P}_{\text{hit}} \in [0, 0.98]$ from observed function-pattern
/// structure correlation (`struct_ratio`), corner finder match (`corner_ratio`), and radial collinearity evidence.
#[inline]
pub fn compute_posterior_hit_prob(
    struct_ratio: f64,
    corner_ratio: f64,
    has_collinear_barrel: bool,
    has_alignment_lock: bool,
) -> f64 {
    let base = 0.55 * struct_ratio + 0.45 * corner_ratio;
    let mut prob = ((base - 0.44) * 2.55).clamp(0.02, 0.96);
    if has_collinear_barrel {
        prob = prob.max(0.68);
    }
    if has_alignment_lock {
        prob = (prob + 0.10).min(0.97);
    }
    prob
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
    use qristal_hal::{BudgetPolicy, MonotonicClock};

    struct TestClock(AtomicU64);
    impl MonotonicClock for TestClock {
        fn now_us(&self) -> u64 {
            self.0.load(AtomicOrdering::Relaxed)
        }
    }

    fn dummy_task(prob: f64, rung: HypothesisRung) -> HypothesisTask {
        let mut t = HypothesisTask::new(
            HypothesisKind::DirectChart {
                version: Version(1),
                img_to_rect: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                geom: RectifiedGeom {
                    output_size: 250,
                    content_offset: 20.0,
                    module_pitch: 10.0,
                    qr_size: 21,
                },
            },
            SamplePlane::RawL0,
            "test",
            1,
            false,
            prob,
        );
        t.rung = rung;
        t
    }

    /// This is an action clock. Querying it is free. Only the completion
    /// of a selected job advances it, by the same charge on every budget.
    fn replay_jobs(
        deadline: u64,
        protect: bool,
        jobs: &[(u64, u64)],
    ) -> (Vec<u64>, Vec<Admission>) {
        struct Log(Vec<Admission>);
        impl TraceSink for Log {
            fn wants_admissions(&self) -> bool {
                true
            }
            fn on_admission(&mut self, a: Admission) {
                self.0.push(a);
            }
        }
        let mut queue = AnytimeScheduler::new();
        for (i, &(gate, _)) in jobs.iter().enumerate() {
            queue.heap.push(QueueEntry {
                utility: 1. / (i + 1) as f64,
                est_cost_us: gate,
                seq: i as u64,
                action: ScheduledAction::ExpandChannel(SensorChannel::InvertedFast),
            });
        }
        let clock = TestClock(AtomicU64::new(0));
        let policy = BudgetPolicy::from_deadline_ms(deadline, 1);
        if protect {
            queue.protect(policy, 0);
        }
        let b = BudgetTracker::new(
            &clock,
            BudgetPolicy {
                deadline_us: crate::engine::search_window_us(policy.deadline_us),
                ..policy
            },
        );
        let mut log = Log(vec![]);
        let mut sequence = Vec::new();
        while queue.pop_traced(&b, &mut log).is_some() {
            let a = *log.0.last().unwrap();
            assert_eq!(a.reason, "admit");
            assert!(a.remaining_us >= a.gate_us && a.remaining_us <= a.frame_remaining_us);
            assert_eq!(a.evaluations, sequence.len() as u64);
            assert_eq!(a.trials, sequence.len() as u64);
            assert_eq!(a.spent_q48, a.trials);
            assert!(!sequence.contains(&a.seq));
            sequence.push(a.seq);
            b.record_evaluation();
            b.verification_ledger().try_admit_trial(48, 0).unwrap();
            clock
                .0
                .fetch_add(jobs[a.seq as usize].1, AtomicOrdering::Relaxed);
        }
        assert!(queue.deferred.is_empty());
        (sequence, log.0)
    }

    #[test]
    fn changing_the_input_clock_origin_preserves_nested_prices() {
        for paid in [1_u64, 2_500, 12_000, 20_000, 38_999] {
            for high in [14_667_u64, 39_000, 40_000, 57_000] {
                if paid >= high {
                    continue;
                }
                let original = Offer {
                    horizon_us: high,
                    ..Default::default()
                };
                let shifted = Offer {
                    horizon_us: high - paid,
                    ..original
                };
                for at in [
                    29_099, 29_100, 29_101, 32_999, 33_000, 33_001, 38_999, 39_000, 39_001,
                ] {
                    if at >= paid {
                        for left in [57_000 - at, 21, 0] {
                            assert_eq!(
                                shifted.choice_us(at - paid, left, paid),
                                original.choice_us(at, left, 0)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_nested_view_price_cannot_preempt_an_admitted_repair() {
        let realtime = crate::engine::search_window_us(BudgetPolicy::realtime_42ms().deadline_us);
        let short = crate::engine::search_window_us(BudgetPolicy::realtime_16ms().deadline_us);
        assert_eq!(realtime, 39_000);
        for horizon_us in [short, realtime] {
            let offer = Offer {
                horizon_us,
                ..Default::default()
            };
            // A larger physical clock cannot buy the competing action
            // before the current portfolio has had a chance to finish.
            for entry in [6_000, 9_900] {
                for d in [0, 1, 2] {
                    let slack = entry - 1 + d;
                    let at = realtime - slack;
                    assert_eq!(offer.choice_us(at, 57_000 - at, 0), slack);
                    assert_eq!(offer.choice_us(at, slack / 2, 0), slack / 2);
                }
            }
            assert_eq!(offer.choice_us(realtime, 18_000, 0), 18_000);
            assert_eq!(offer.choice_us(realtime + 1, 17_999, 0), 17_999);
        }
        // No active short offer, or a new action in an extended window.
        for horizon_us in [0, 57_000] {
            let offer = Offer {
                horizon_us,
                ..Default::default()
            };
            assert_eq!(offer.choice_us(33_001, 23_999, 0), 23_999);
        }
    }

    #[test]
    fn unproductive_proposals_yield_in_time_for_an_actual_read() {
        let clock = TestClock(AtomicU64::new(0));
        let b = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        let ch = SensorChannel::SubThresholdRing5dB;
        assert_eq!(ch.follow_up_us(&b), 4_000);
        assert_eq!(SensorChannel::CoarseOctavesL3L2L1.follow_up_us(&b), 0);
        assert_eq!(SensorChannel::ExposureRings.follow_up_us(&b), 0);
        let discovery = b.reserving(ch.follow_up_us(&b));
        clock.0.store(38_000, AtomicOrdering::Relaxed);
        assert!(!discovery.has_time_budget());
        assert!(b.can_afford_us(4_000));
        b.record_evaluation();
        assert_eq!(ch.follow_up_us(&b), 0);
        let offline = BudgetTracker::new(&clock, BudgetPolicy::exhaustive_offline());
        assert_eq!(ch.follow_up_us(&offline), 0);
    }

    #[test]
    fn a_larger_budget_cannot_displace_a_cheaper_selected_job_on_the_same_cost_trace() {
        // Action 1 is the only successful observation. The first job's 50ms
        // cost would make action 1 unaffordable even under the 60ms contract.
        let adverse = [(50_000, 50_000), (10_000, 10_000)];
        assert_eq!(replay_jobs(42, false, &adverse).0, [1]);
        assert_eq!(replay_jobs(60, false, &adverse).0, [0]);
        for ms in [16, 42, 43, 45, 46, 60] {
            assert_eq!(replay_jobs(ms, true, &adverse).0, [1]);
        }
        let (jobs, records) = replay_jobs(
            60,
            true,
            &[(45_000, 12_000), (30_000, 6_000), (3_000, 1_000)],
        );
        assert_eq!(jobs, [2, 1, 0]);
        assert_eq!(
            records
                .iter()
                .filter(|r| r.reason == "hold" && r.seq == 0)
                .count(),
            2
        );
        assert!(records
            .iter()
            .any(|r| r.reason == "admit" && r.seq == 0 && r.evaluations == 2));
    }

    #[test]
    fn priority_at_contract_boundaries_is_nested_for_fixed_costs_including_quota_changes() {
        let mut rng = 15u64;
        let mut next = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            rng >> 32
        };
        for batch in 0..256 {
            let jobs: Vec<_> = (0..80)
                .map(|_| {
                    if batch == 0 {
                        (300, 1)
                    } else {
                        (250 + next() % 52_000, 100 + next() % 3750)
                    }
                })
                .collect();
            let a = replay_jobs(16, true, &jobs).0;
            let b = replay_jobs(42, true, &jobs).0;
            assert!(b.starts_with(&a));
            for d in [43, 45, 46, 60] {
                let c = replay_jobs(d, true, &jobs).0;
                assert!(c.starts_with(&b));
                if batch == 0 {
                    assert_eq!(
                        (a.len(), b.len(), c.len()),
                        (18, 36, if d <= 45 { 36 } else { 64 })
                    );
                }
            }
        }
    }

    #[test]
    fn hidden_work_cannot_escape_the_frame_or_survive_an_abort() {
        use core::sync::atomic::AtomicBool;
        let mut queue = AnytimeScheduler::new();
        let policy = BudgetPolicy::from_deadline_ms(60, 1);
        let stop = AtomicBool::new(false);
        let clock = TestClock(AtomicU64::new(0));
        let budget = BudgetTracker::with_abort(&clock, policy, Some(&stop));
        queue.protect(policy, 0);
        queue.push_channel_for_pixels(SensorChannel::FineL0Raw, 0.95, 9_000_000);
        queue.push_channel(SensorChannel::InvertedFast, 0.01);
        queue.pop_next_affordable(&budget).unwrap();
        assert!(!queue.deferred.is_empty());
        assert!(!queue.is_empty());
        assert_eq!(queue.len(), 1);
        let held = queue.deferred[0].utility;
        queue.observe_findings(0.25, false);
        assert_eq!(queue.deferred[0].utility, held);
        queue.observe_findings(-0.25, false);
        assert_eq!(queue.deferred[0].utility, held * (0.75 / 1.25));
        stop.store(true, AtomicOrdering::Relaxed);
        assert!(queue.pop_next_affordable(&budget).is_none());
        assert!(queue.skipped_for_budget);
        queue.clear();
        assert!(queue.deferred.is_empty() && queue.horizons[0].is_none());
        assert!(!queue.skipped_for_budget && queue.is_empty());
    }

    #[test]
    fn localization_competes_by_field_size_under_both_deadlines() {
        for policy in [BudgetPolicy::realtime_42ms(), BudgetPolicy::realtime_16ms()] {
            let clock = TestClock(AtomicU64::new(0));
            let budget = BudgetTracker::new(&clock, policy);
            let coarse = SensorChannel::CoarseOctavesL3L2L1;
            let focus = SensorChannel::FocusedOctave;
            for (px, order) in [(512 * 512, [coarse, focus]), (1920 * 1440, [focus, coarse])] {
                let mut queue = AnytimeScheduler::new();
                queue.offer_focus(px);
                queue.push_channel_for_pixels(coarse, 0.96, px);
                for expected in order {
                    assert!(matches!(queue.pop_next_affordable(&budget),
                        Some(ScheduledAction::ExpandChannel(ch)) if ch==expected));
                }
            }
        }
    }

    #[test]
    fn scheduler_interleaves_rungs_and_channels_by_utility_per_microsecond() {
        let clock = TestClock(AtomicU64::new(0));
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        let mut sched = AnytimeScheduler::new();

        // Low-posterior Rung 2 (`0.20 / 3800 = 5.26e-5`) vs InvertedFast channel (`0.42 / 1500 = 2.80e-4`)
        // vs Rung 0 seed (`0.65 / 180 = 3.61e-3`)
        sched.push_hypothesis(dummy_task(
            0.20,
            HypothesisRung::Rung2UnifiedMeshHingeDeblur,
        ));
        sched.push_channel(SensorChannel::InvertedFast, 0.42);
        sched.push_hypothesis(dummy_task(0.65, HypothesisRung::Rung0SeedProbe));

        match sched.pop_next_affordable(&budget).unwrap() {
            ScheduledAction::EvaluateHypothesis(h) => {
                assert_eq!(h.rung, HypothesisRung::Rung0SeedProbe);
            }
            _ => panic!("expected Rung 0 seed first"),
        }
        match sched.pop_next_affordable(&budget).unwrap() {
            ScheduledAction::ExpandChannel(ch) => {
                assert_eq!(ch, SensorChannel::InvertedFast);
            }
            _ => panic!("expected InvertedFast before weak Rung 2"),
        }
        match sched.pop_next_affordable(&budget).unwrap() {
            ScheduledAction::EvaluateHypothesis(h) => {
                assert_eq!(h.rung, HypothesisRung::Rung2UnifiedMeshHingeDeblur);
            }
            _ => panic!("expected Rung 2 third"),
        }
    }

    #[test]
    fn unresolved_normal_pair_reorders_one_existing_raw_sweep() {
        for (delta, pair, raw_first) in [
            (0.8, true, true),
            (0.8, false, false),
            (-0.8, true, false),
            (0., true, false),
        ] {
            let clock = TestClock(AtomicU64::new(0));
            let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
            let mut q = AnytimeScheduler::new();
            q.push_channel_for_pixels(SensorChannel::FineL0Raw, 0.42, 720 * 720);
            q.push_hypothesis(dummy_task(0.9, HypothesisRung::Rung0SeedProbe));
            q.observe_findings(delta, pair);
            let raw = |action| {
                matches!(
                    action,
                    Some(ScheduledAction::ExpandChannel(SensorChannel::FineL0Raw))
                )
            };
            assert_eq!(raw(q.pop_next_affordable(&budget)), raw_first);
            assert_eq!(raw(q.pop_next_affordable(&budget)), !raw_first);
            assert!(q.pop_next_affordable(&budget).is_none());
        }
    }

    #[test]
    fn shared_field_credit_requires_observed_triples_and_available_slots() {
        let first = |triples, slots, us| {
            let clock = TestClock(AtomicU64::new(0));
            let budget = BudgetTracker::new(
                &clock,
                BudgetPolicy {
                    deadline_us: us,
                    max_hypothesis_evaluations: 64,
                },
            );
            let mut q = AnytimeScheduler::new();
            q.push_channel_for_pixels(SensorChannel::FineL0Raw, 0.84, 3_000_000);
            q.push_hypothesis(dummy_task(0.9, HypothesisRung::Rung1ProjectiveAndAlign));
            q.observe_field_support(triples, slots);
            matches!(
                q.pop_next_affordable(&budget),
                Some(ScheduledAction::ExpandChannel(SensorChannel::FineL0Raw))
            )
        };
        assert!(first(32, 64, 40_000));
        assert!(!first(1, 64, 40_000));
        assert!(!first(32, 1, 40_000));
        assert!(!first(32, 64, 20_000));
    }

    fn chart_task() -> HypothesisTask {
        let finder = |cx, cy| FinderObs {
            cx,
            cy,
            size: 84.,
            score: 1.,
            polarity: 0,
            corners: None,
            run_confirmed: true,
        };
        let mut chart = dummy_task(0.97, HypothesisRung::Rung4LatticeChartAtlas);
        chart.kind = HypothesisKind::ThreeFinder(ThreeFinderPose {
            tl: finder(100., 100.),
            tr: finder(556., 100.),
            bl: finder(100., 556.),
            avg_finder_px: 84.,
            est_version: Version(7),
        });
        chart
    }

    #[test]
    fn a_direct_probe_lifts_with_its_graph_without_repricing_or_changing_fifo() {
        let mut queue = AnytimeScheduler::new();
        let mut own = chart_task();
        own.rung = HypothesisRung::Rung0SeedProbe;
        own.channel = "own";
        let mut rival = own.clone();
        rival.channel = "rival";
        let HypothesisKind::ThreeFinder(ref mut p) = rival.kind else {
            unreachable!()
        };
        p.est_version = Version(1);
        let cost = own.estimated_cost_us();
        assert!(rival.estimated_cost_us() < cost);
        queue.push_hypothesis(own.clone());
        queue.push_hypothesis(rival.clone());
        assert_eq!(queue.probe_scope(&own), ProbeScope::Independent);
        let mut graph = chart_task();
        graph.channel = "graph";
        queue.push_competing_lattice(graph, false);
        let first = queue.heap.peek().unwrap();
        assert_eq!((first.seq, first.est_cost_us), (0, cost));
        assert_eq!(queue.probe_scope(&own), ProbeScope::Precursor);
        assert_eq!(queue.probe_scope(&rival), ProbeScope::Competing);
        own.plane = SamplePlane::InvertedL0;
        assert_eq!(queue.probe_scope(&own), ProbeScope::Competing);
        own.plane = SamplePlane::RawL0;
        let budget = BudgetTracker::new(&qristal_hal::FixedClock(0), BudgetPolicy::realtime_42ms());
        for name in ["own", "rival", "graph"] {
            let Some(ScheduledAction::EvaluateHypothesis(task)) =
                queue.pop_next_affordable(&budget)
            else {
                panic!("missing task")
            };
            assert_eq!(task.channel, name);
        }
        assert_eq!(queue.probe_scope(&own), ProbeScope::Independent);
    }

    #[test]
    fn staging_time_is_charged_once_to_each_protected_horizon() {
        let mut queue = AnytimeScheduler::new();
        for paid in [0, 4001, 20000, u64::MAX] {
            queue.protect(BudgetPolicy::from_deadline_ms(60, 1), paid);
            let [Some(first), Some(second)] = queue.horizons else {
                panic!("missing prefix")
            };
            assert_eq!(first.deadline_us, 14667u64.saturating_sub(paid));
            assert_eq!(second.deadline_us, 39000u64.saturating_sub(paid));
            assert_eq!(
                (
                    first.max_hypothesis_evaluations,
                    second.max_hypothesis_evaluations
                ),
                (18, 36)
            );
        }
    }

    #[test]
    fn a_graph_follows_its_own_untried_optical_seed() {
        let budget = BudgetTracker::new(&qristal_hal::FixedClock(0), BudgetPolicy::realtime_42ms());
        for (same_plane, compressed, expected) in [
            (true, false, ["small", "own", "graph"]),
            (false, false, ["small", "graph", "own"]),
            (true, true, ["graph", "small", "own"]),
        ] {
            let mut queue = AnytimeScheduler::new();
            let mut small = chart_task();
            small.channel = "small";
            small.rung = HypothesisRung::Rung0SeedProbe;
            let HypothesisKind::ThreeFinder(ref mut pose) = small.kind else {
                unreachable!()
            };
            pose.est_version = Version(1);
            queue.push_hypothesis(small);
            let mut own = chart_task();
            own.channel = "own";
            own.rung = HypothesisRung::Rung0SeedProbe;
            if !same_plane {
                own.plane = SamplePlane::InvertedL0;
            }
            queue.push_hypothesis(own);
            let mut graph = chart_task();
            graph.channel = "graph";
            queue.push_competing_lattice(graph, compressed);
            for label in expected {
                let Some(ScheduledAction::EvaluateHypothesis(t)) =
                    queue.pop_next_affordable(&budget)
                else {
                    panic!("lost hypothesis");
                };
                assert_eq!(t.channel, label);
            }
        }
    }

    #[test]
    fn large_window_competes_before_refinement_but_still_pays_for_every_module() {
        let clock = TestClock(AtomicU64::new(0));
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        let mut queue = AnytimeScheduler::new();
        let mut chart = chart_task();
        chart.window = Some(alloc::boxed::Box::new(qristal_trace::SearchWindow {
            plane: [2000, 1500],
            rect: [0, 0, 720, 720],
            stride: 2,
            closed: false,
            inverted: false,
        }));
        let cost = 2 * 45 * 45;
        assert_eq!(chart.estimated_cost_us(), cost);
        queue.push_hypothesis(dummy_task(0.9, HypothesisRung::Rung0SeedProbe));
        queue.push_competing_lattice(chart.clone(), false);
        queue.push_hypothesis(dummy_task(0.95, HypothesisRung::Rung1ProjectiveAndAlign));
        for expected in [
            HypothesisRung::Rung0SeedProbe,
            HypothesisRung::Rung4LatticeChartAtlas,
            HypothesisRung::Rung1ProjectiveAndAlign,
        ] {
            let Some(ScheduledAction::EvaluateHypothesis(t)) = queue.pop_next_affordable(&budget)
            else {
                panic!("missing scheduled hypothesis");
            };
            assert_eq!(t.rung, expected);
        }
        let mut unresolved = chart.clone();
        if let HypothesisKind::ThreeFinder(p) = &mut unresolved.kind {
            p.tr.size = 35.;
        }
        queue.push_hypothesis(dummy_task(0.9, HypothesisRung::Rung0SeedProbe));
        queue.push_competing_lattice(unresolved, false);
        queue.push_hypothesis(dummy_task(0.95, HypothesisRung::Rung1ProjectiveAndAlign));
        for expected in [
            HypothesisRung::Rung0SeedProbe,
            HypothesisRung::Rung1ProjectiveAndAlign,
            HypothesisRung::Rung4LatticeChartAtlas,
        ] {
            let Some(ScheduledAction::EvaluateHypothesis(t)) = queue.pop_next_affordable(&budget)
            else {
                panic!("missing scheduled hypothesis");
            };
            assert_eq!(t.rung, expected);
        }
        queue.push_competing_lattice(chart, false);
        clock
            .0
            .store(42_000 - cost * 13 / 20 + 1, AtomicOrdering::Relaxed);
        assert!(queue.pop_next_affordable(&budget).is_none());
    }

    #[test]
    fn independent_lattice_evidence_competes_after_one_planar_seed() {
        let clock = TestClock(AtomicU64::new(0));
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        let mut queue = AnytimeScheduler::new();
        queue.push_hypothesis(dummy_task(0.9, HypothesisRung::Rung0SeedProbe));
        queue.push_hypothesis(dummy_task(0.7, HypothesisRung::Rung0SeedProbe));
        queue.push_competing_lattice(
            dummy_task(0.9, HypothesisRung::Rung4LatticeChartAtlas),
            false,
        );
        for expected in [
            HypothesisRung::Rung0SeedProbe,
            HypothesisRung::Rung4LatticeChartAtlas,
            HypothesisRung::Rung0SeedProbe,
        ] {
            let Some(ScheduledAction::EvaluateHypothesis(h)) = queue.pop_next_affordable(&budget)
            else {
                panic!("missing hypothesis")
            };
            assert_eq!(h.rung, expected);
        }
    }

    #[test]
    fn scheduler_skips_heavy_rungs_near_deadline_while_draining_fast_rung0() {
        let clock = TestClock(AtomicU64::new(0));
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        let mut sched = AnytimeScheduler::new();

        sched.push_hypothesis(dummy_task(0.95, HypothesisRung::Rung3PhaseFieldAndCylinder)); // 7500us
        sched.push_hypothesis(dummy_task(0.99, HypothesisRung::Rung0SeedProbe)); // 250² bicubic
        let mut small = dummy_task(0.50, HypothesisRung::Rung0SeedProbe);
        if let HypothesisKind::DirectChart { geom, .. } = &mut small.kind {
            geom.output_size = 160;
            geom.module_pitch = 6.4;
            geom.content_offset = 12.8;
        }
        sched.push_hypothesis(small);
        // Only 800us remaining. The small 160² raster fits, Rung 3 does not.
        clock.0.store(41_200, AtomicOrdering::Relaxed);
        match sched.pop_next_affordable(&budget).unwrap() {
            ScheduledAction::EvaluateHypothesis(h) => {
                assert_eq!(h.rung, HypothesisRung::Rung0SeedProbe);
            }
            _ => panic!("expected affordable Rung 0"),
        }
        assert!(sched.pop_next_affordable(&budget).is_none());
    }

    fn planar_task() -> HypothesisTask {
        let mut task = dummy_task(0.9, HypothesisRung::Rung1ProjectiveAndAlign);
        let finder = crate::geometry::FinderObs {
            cx: 64.,
            cy: 64.,
            size: 56.,
            score: 1.,
            polarity: 0,
            corners: None,
            run_confirmed: true,
        };
        task.kind = HypothesisKind::ThreeFinder(ThreeFinderPose {
            tl: finder,
            tr: crate::geometry::FinderObs { cx: 240., ..finder },
            bl: crate::geometry::FinderObs { cy: 240., ..finder },
            avg_finder_px: 56.,
            est_version: Version(3),
        });
        let geom = RectifiedGeom {
            output_size: 296,
            content_offset: 32.,
            module_pitch: 8.,
            qr_size: 29,
        };
        let identity = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        task.best_hom = Some(PlanarHomography {
            version: Version(3),
            geom,
            img_to_rect: identity,
            rect_to_img: identity,
            source_quad: [(0., 0.), (296., 0.), (296., 296.), (0., 296.)],
        });
        task
    }

    #[test]
    fn version_fanout_changes_priority_but_preserves_first_probe_admission() {
        let mut task = planar_task();
        task.hit_prob = 0.5;
        let h = task.best_hom.as_mut().unwrap();
        h.geom.qr_size = 137;
        h.geom.output_size = 1160;
        h.version = Version(30);
        let HypothesisKind::ThreeFinder(p) = &mut task.kind else {
            unreachable!()
        };
        p.est_version = h.version;
        let cost = task.estimated_cost_us();
        let price = task.ranking_cost_us(cost);
        assert_eq!(price, 2.5 * cost as f64);
        let mut anchored = task.clone();
        anchored.golay_locked = true;
        assert_eq!(anchored.ranking_cost_us(cost), cost as f64);
        anchored.golay_locked = false;
        let HypothesisKind::ThreeFinder(p) = &mut anchored.kind else {
            unreachable!()
        };
        p.tl.corners = Some([(0., 0.); 4]);
        p.tr.corners = p.tl.corners;
        anchored.hit_prob = 0.3;
        assert_eq!(anchored.ranking_cost_us(cost), cost as f64);
        assert_eq!(anchored.estimated_cost_us(), cost);
        let clock = TestClock(AtomicU64::new(0));
        let budget = BudgetTracker::new(&clock, BudgetPolicy::from_deadline_ms(16, 1));
        // The short window admits the first read, not the entire version list.
        assert!(price * 0.65 > budget.remaining_us() as f64);
        let mut queue = AnytimeScheduler::new();
        queue.push_hypothesis(task);
        queue.push_hypothesis(anchored);
        for score in [0.3, 0.5] {
            let Some(ScheduledAction::EvaluateHypothesis(h)) = queue.pop_next_affordable(&budget)
            else {
                panic!("lost an admissible read")
            };
            assert_eq!(h.hit_prob, score);
        }
        assert_eq!(budget.evaluations(), 0);
    }

    #[test]
    fn a_resolved_window_budgets_alignment_in_addition_to_both_reads() {
        let mut task = planar_task();
        let geom = task.best_hom.unwrap().geom;
        let base = task.rung.estimated_cost_us();
        let warp = rectification_cost_us(geom, false);
        assert_eq!(task.estimated_cost_us(), base.max(warp));
        task.window = Some(alloc::boxed::Box::new(qristal_trace::SearchWindow {
            plane: [480, 480],
            rect: [0, 0, 320, 320],
            stride: 1,
            closed: true,
            inverted: false,
        }));
        assert_eq!(task.estimated_cost_us(), base + 2 * warp);
        assert_eq!(
            task.ranking_cost_us(task.estimated_cost_us()),
            (base + 2 * warp) as f64
        );
    }

    #[test]
    fn price_a_full_warp_by_output_area() {
        let small = dummy_task(0.9, HypothesisRung::Rung0SeedProbe);
        let mut large = small.clone();
        if let HypothesisKind::DirectChart { geom, .. } = &mut large.kind {
            geom.output_size *= 3;
        }
        assert!(large.estimated_cost_us() > 7 * small.estimated_cost_us());
    }
}
