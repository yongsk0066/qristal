//! Pillar II: Unified Anytime Max-Utility Scheduler (`AnytimeScheduler`).
//!
//! Replaces all `fast_mode` branches and separate Offline vs Realtime vs Multi-QR control loops
//! with a single monotonic wall-clock utility priority queue:
//!
//! $$\text{Utility}(a) = \frac{\hat{P}_{\text{decode}}(a)}{\mathbb{E}[\text{Cost}_{\mu s}(a)]}$$
//!
//! Every candidate pose progresses through 4 bounded execution quanta (`Rung 0 .. Rung 3`)
//! interleaved in the same max-heap with lazy sensor channel expansions (`Rung 4: SensorChannel`).

use alloc::collections::BinaryHeap;
use alloc::vec::Vec;
use core::cmp::Ordering;

use qristal_codec::tables::Version;
use qristal_hal::BudgetTracker;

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
    /// Bottom-up `L3(1/8x) + L2(1/4x) + L1(1/2x)` raw pyramid proposal (`~1.6 ms`).
    CoarseOctavesL3L2L1,
    /// `L0(<=2048px)` raw binary CCL + Runs (+ Jordan contour tree only if `< 3` quads found).
    FineL0Raw,
    /// Fast `L1 + L0` polarity-inverted scan (`qr-inv-1.webp`, `qr-inv-2.webp`).
    InvertedFast,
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
}

impl SensorChannel {
    #[inline]
    pub const fn estimated_cost_us(self) -> u64 {
        self.estimated_cost_us_for_pixels(307_200)
    }

    /// Megapixel-calibrated wall-clock estimate (`base_us + per_mpix_us * pixels / 1_000_000`)
    /// so `AnytimeScheduler` never launches an unpreemptable `L0` sweep that would overshoot `deadline_us`.
    #[inline]
    pub const fn estimated_cost_us_for_pixels(self, pixels: usize) -> u64 {
        let px = pixels as u64;
        // Auxiliary radiometric/morphological channels decouple finder proposal onto `L1` (`1/2x`, `px / 4`)
        // when `pixels > 307_200`, and `CoarseL2BlindDeblurAndTopo` runs on `L2` (`px / 16`).
        let l1_px = if px > 307_200 { px / 4 } else { px };
        let l2_px = if px > 120_000 { px / 16 } else { px / 4 };
        match self {
            Self::CoarseOctavesL3L2L1 => 800 + (2_200 * px) / 1_000_000,
            Self::FineL0Raw => 1_000 + (8_200 * px) / 1_000_000,
            Self::InvertedFast => 900 + (9_500 * l1_px) / 1_000_000,
            Self::Gl2AnisotropicTilt => 1_100 + (7_500 * l1_px) / 1_000_000,
            Self::RetinexAndDualToneHdr => 1_800 + (16_500 * l1_px) / 1_000_000,
            Self::CoarseL2BlindDeblurAndTopo => 1_900 + (14_000 * l2_px) / 1_000_000,
            Self::OccludedPoseGraphK2K1K0 => 1_400 + (9_500 * l1_px) / 1_000_000,
            Self::SensorHighResAndSaliency => 1_600 + (10_500 * px) / 1_000_000,
            Self::SubThresholdRing5dB => 1_500 + (11_500 * l1_px) / 1_000_000,
            Self::MorphDotMatrix => 1_500 + (16_000 * l1_px) / 1_000_000,
            Self::SubNyquist2xUpsample => 1_800 + (6_000 * px) / 1_000_000,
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
}

impl HypothesisTask {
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
            Self::EvaluateHypothesis(h) => h.rung.estimated_cost_us(),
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

/// Deterministic Max-Utility Anytime Scheduler shared across single-QR, multi-QR, realtime, and offline modes.
pub struct AnytimeScheduler {
    heap: BinaryHeap<QueueEntry>,
    next_seq: u64,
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
            next_seq: 0,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.heap.clear();
        self.next_seq = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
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
        let utility = prior_prob.clamp(1e-4, 1.0) / (cost as f64);
        let seq = self.next_seq;
        self.next_seq += 1;
        self.heap.push(QueueEntry {
            utility,
            est_cost_us: cost,
            seq,
            action: ScheduledAction::ExpandChannel(channel),
        });
    }

    /// Enqueues or promotes a `HypothesisTask` at its current `rung` using `task.hit_prob / E[cost_us]`.
    #[inline]
    pub fn push_hypothesis(&mut self, task: HypothesisTask) {
        let cost = task.rung.estimated_cost_us().max(1);
        let utility = task.hit_prob.clamp(1e-4, 1.0) / (cost as f64);
        let seq = self.next_seq;
        self.next_seq += 1;
        self.heap.push(QueueEntry {
            utility,
            est_cost_us: cost,
            seq,
            action: ScheduledAction::EvaluateHypothesis(task),
        });
    }

    /// Pops the highest-utility action that fits inside `budget.can_afford_us(...)`.
    ///
    /// Actions whose estimated cost exceeds `budget.remaining_us()` are discarded cleanly so
    /// lighter actions (such as `0.18ms` `Rung 0` probes) can still drain up to the exact deadline
    /// without overshooting!
    pub fn pop_next_affordable(&mut self, budget: &BudgetTracker<'_>) -> Option<ScheduledAction> {
        if !budget.has_budget() {
            self.heap.clear();
            return None;
        }
        while let Some(entry) = self.heap.pop() {
            // Channel sweeps run across full `L0`/`L1` buffers so require 100% of their estimated cost;
            // individual hypothesis rungs check `budget` internally between versions/samplers so allow >= 65%.
            let gate_us = match entry.action {
                ScheduledAction::ExpandChannel(_) => entry.est_cost_us.max(250),
                ScheduledAction::EvaluateHypothesis(_) => ((entry.est_cost_us * 13) / 20).max(120),
            };
            if budget.can_afford_us(gate_us) {
                return Some(entry.action);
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
    fn scheduler_skips_heavy_rungs_near_deadline_while_draining_fast_rung0() {
        let clock = TestClock(AtomicU64::new(0));
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        let mut sched = AnytimeScheduler::new();

        sched.push_hypothesis(dummy_task(0.95, HypothesisRung::Rung3PhaseFieldAndCylinder)); // 7500us
        sched.push_hypothesis(dummy_task(0.50, HypothesisRung::Rung0SeedProbe)); // 180us

        // Only 800us remaining (< 65% of 7500us = 4875us, >= 180us): skips Rung 3 and runs Rung 0!
        clock.0.store(41_200, AtomicOrdering::Relaxed);
        match sched.pop_next_affordable(&budget).unwrap() {
            ScheduledAction::EvaluateHypothesis(h) => {
                assert_eq!(h.rung, HypothesisRung::Rung0SeedProbe);
            }
            _ => panic!("expected affordable Rung 0"),
        }
        assert!(sched.pop_next_affordable(&budget).is_none());
    }
}
