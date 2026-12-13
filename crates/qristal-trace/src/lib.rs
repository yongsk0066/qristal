#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

mod crease;
mod recovery;
pub mod wire;
pub use crease::*;
pub use recovery::*;

/// Scope for a detector graph and its re-entries. The queue sequence
/// identifies one admission within a frame. The stable graph key is
/// (root_frame, root_seq, graph) within this reader session. A missing
/// graph or predecessor is zero. No image digest or payload is an id.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphStep {
    pub frame: u64,
    pub seq: u64,
    pub root_frame: u64,
    pub root_seq: u64,
    pub graph: u8,
    /// Proposal that caused a second measurement or a prior to be tried.
    pub predecessor: u8,
    /// Actual registered scale. Zero if no detector was constructed.
    pub scale_eighths: u8,
    /// Suspended probes waiting before dispatch (including the one
    /// selected, if it was already suspended).
    pub waiting: u8,
    pub source: &'static str,
    /// Horizon that admitted the outer job, distinct from execution end.
    pub admission_us: u64,
    pub admission_evals: u64,
    pub limit_us: u64,
    /// Only charges inside this decision. A scheduler evaluation may be
    /// recorded separately on leaving the enclosing rung.
    pub evaluations: [u64; 2],
    pub trials: [u64; 2],
    pub spent_q48: [u64; 2],
}

/// Counterfactual frequency at an offline policy leaf, in basis points.
/// This describes a single action followed by a reference continuation,
/// never a confidence in an accepted payload or a certificate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecisionEstimate {
    pub correct_by_deadline_bp: u16,
    pub complete_by_deadline_bp: u16,
    pub time_fraction_bp: u16,
    pub parents: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum DecisionStatus {
    /// An issued measurement was interrupted. No negative label is implied.
    #[default]
    Interrupted,
    Unavailable,
    NoSites,
    NoGraph,
    NoResult,
    Accepted,
    /// Re-acquisition was suppressed at the same optical scale.
    Duplicate,
}

/// A decision to offer, hold or drop a queued job. Its FIFO number is
/// stable across all admission rounds of this frame. The shorter window
/// controls priority only. Execution is subject to the enclosing budget.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Admission {
    pub seq: u64,
    pub work: &'static str,
    pub channel: &'static str,
    pub reason: &'static str,
    pub start_us: u64,
    pub gate_us: u64,
    pub remaining_us: u64,
    pub frame_remaining_us: u64,
    pub evaluations: u64,
    pub eval_limit: u64,
    pub trials: u64,
    pub spent_q48: u64,
}

/// A scheduling receipt per observation. A target octave is measured
/// in eighths on the raw finder basis. A zero means no scale was offered.
/// An actual transfer has two records, the offer and the next dispatch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ObservationRoute {
    pub offer: &'static str,
    pub scale_eighths: u8,
    pub projection: &'static str,
    pub transfer: &'static str,
    pub continuation: &'static str,
    pub refit: &'static str,
    pub reserve_us: u64,
    pub handoff_remaining_us: u64,
    pub handoff_evaluations: u64,
    pub handoff_trials: u64,
    pub handoff_spent_q48: u64,
    /// Completed PCG steps restored and newly computed during this decision.
    pub restored_steps: u32,
    pub computed_steps: u32,
    /// 0 if there is no suspended potential, otherwise the one-based pass.
    pub suspended_pass: u8,
    pub suspended_step: u8,
}

/// Data observed at a single R4 decision. A new record starts at each
/// acquisition, including failures. No prediction field is a ground truth.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecisionRecord {
    pub step: Option<alloc::boxed::Box<GraphStep>>,
    pub route: Option<alloc::boxed::Box<ObservationRoute>>,
    /// A bounded projected attempt, including withheld and interrupted work.
    pub projection: Option<alloc::boxed::Box<ProjectionWork>>,
    pub metric: Option<MetricDecision>,
    pub chords: Option<alloc::boxed::Box<ChordTrial>>,
    /// Number of updated grids that reached a verification call with no hit.
    pub no_hit_reads: u16,
    /// At most the first such read, in its own sampler frame. It must never
    /// be associated with the eventual symbol or a different QR dimension.
    pub failed_read: Option<alloc::boxed::Box<FailedRead>>,
    /// All stage boundaries are relative to this measured frame offset.
    pub start_us: u64,
    pub phase: &'static str,
    pub entered: Option<ChartCursor>,
    pub exited: Option<ChartCursor>,
    pub join: Option<alloc::boxed::Box<JoinEvidence>>,
    pub view: &'static str,
    /// Unmodified ranking output, followed by the minimax scale prior.
    pub requested: &'static str,
    pub conditioned: &'static str,
    /// A peer may be suggested after a measured failure. The attempted
    /// field below records actual execution, including interruptions.
    pub peer: &'static str,
    pub revisit_remaining_us: u64,
    pub revisit: Option<DecisionEstimate>,
    pub selected: &'static str,
    pub acquisition: Option<DecisionEstimate>,
    pub addresses: Option<DecisionEstimate>,
    pub previous_views: u8,
    pub previous_probes: u8,
    pub previous_graphs: u8,
    pub previous_support: Option<f32>,
    pub previous_conflict: Option<f32>,
    pub previous_origin_gap: Option<f32>,
    pub remaining_us: u64,
    pub prepare_us: u64,
    pub sites_us: u64,
    pub graph_us: u64,
    pub solve_us: u64,
    pub read_us: u64,
    pub verify_us: u64,
    pub elapsed_us: u64,
    pub graph_size: u32,
    pub edges: u32,
    pub disagreements: u32,
    pub components: u32,
    pub pitch: f32,
    pub support: Option<f32>,
    pub origin_gap: Option<f32>,
    pub observed_fraction: f32,
    /// Search time is included in solve_us, independent of admission.
    pub registration_us: u64,
    pub registration: Option<FrameRegistration>,
    pub attempted: u16,
    pub reads: u16,
    pub deep: u16,
    pub aliases: u16,
    pub status: DecisionStatus,
    pub resumed: bool,
}

use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point2f {
    pub x: f64,
    pub y: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FinderPatternTrace {
    pub center: Point2f,
    pub size: f64,
    pub score: f64,
    pub polarity: u8,
    pub corners: Vec<Point2f>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrameConditionTrace {
    pub width: usize,
    pub height: usize,
    pub min_luma: u8,
    pub max_luma: u8,
    pub mean_luma: f64,
    pub shadow_gradient: f64,
    pub anisotropy: f64,
    pub is_structured_candidate: bool,
    pub histogram: [u32; 256],
    pub grayscale: Vec<u8>,
    pub binary: Vec<u8>,
    pub threshold: Vec<f32>,
}

/// Statistics of an accepted fit, conditional on topology and visible
/// correspondences. The condition estimate is for normalized columns.
/// None is distinct from a measured zero.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SurfaceFitEvidence {
    pub crease: Option<alloc::boxed::Box<CreaseFit>>,
    pub incidence: Vec<[f64; 2]>,
    pub incidence_edges: Vec<Vec<usize>>,
    pub max_incidence_change: f64,
    pub log_scale_defect: Option<f64>,
    pub closure_defect: Option<f64>,
    pub max_condition: Option<f64>,
    pub max_relative_defect: Option<f64>,
    pub inner_iterations: usize,
    pub corner_steps: usize,
    pub phase_steps: usize,
    /// Centers with multiple chart preimages. Their visibility is unknown.
    pub invisible: usize,
    pub overlap_erased: bool,
    pub invalid_cells: usize,
    pub supported_contacts: usize,
    pub untested_contacts: usize,
    pub initial_rms: f64,
    pub fitted_rms: f64,
}
impl SurfaceFitEvidence {
    pub fn record(&mut self, condition: f64, defect: f64, iters: usize) {
        self.max_condition = Some(condition.max(self.max_condition.unwrap_or_default()));
        self.max_relative_defect = Some(defect.max(self.max_relative_defect.unwrap_or_default()));
        self.inner_iterations += iters;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChartEvidence {
    pub facets: Option<alloc::boxed::Box<FacetEvidence>>,
    pub surface: Option<SurfaceFitEvidence>,
    pub cycle_rank: usize,
    pub geometry_dof: usize,
    pub observation_rank: usize,
    pub coupled_fit: bool,
    pub shifts: Vec<[i8; 2]>,
    pub key_bits: usize,
    pub retained_joins: usize,
    pub verified_joins: usize,
}

/// Corner data in the detector's original orientation. The winning transpose
/// flag belongs to the enclosing mesh. Do not reinterpret these as samples
/// from an alternative geometry or a later frame.
#[derive(Clone, Debug, PartialEq)]
pub struct AssignedCorner {
    pub vertex: usize,
    pub component: usize,
    pub physical: [i32; 2],
    pub source: [f64; 2],
}

/// Physical corner addresses in row-major order, stride N+1. Triangles
/// and affine neighborhoods describe the selected interpolation, not a
/// fitted 3-D face. Missing entries are distinct from a zero address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InterpolationStencil {
    pub vertices: [u16; 8],
    pub count: u8,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CheckRow {
    pub block: u16,
    pub syndrome: Vec<u8>,
    pub lambda: Vec<u8>,
    /// (block symbol, bit mask, interleaved bit, row-major module).
    pub support: Vec<(u16, u8, u16, u16)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RereadSite {
    pub after_xy: [f64; 2],
    pub module: u16,
    pub moved: bool,
    pub before_xy: [f64; 2],
    /// Centers of the top-left and bottom-right taps of the input plane.
    /// No claim of four independent raw pixels after downsampling.
    pub before_support: Option<[[f64; 2]; 2]>,
    pub after_support: Option<[[f64; 2]; 2]>,
    pub before_luma: Option<f32>,
    pub after_luma: Option<f32>,
    pub before_llr: f32,
    pub after_llr: f32,
    pub suspected: i8,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AlignmentProbe {
    pub module: u16,
    pub xy: [f64; 2],
    pub response: f64,
    pub span: u16,
}

/// A conditional diagnostic of the adaptive proposal only. A global
/// nearest-pixel verifier or another format can win independently.
#[derive(Clone, Debug, PartialEq)]
pub struct RevisionEvidence {
    pub mask: u8,
    pub ec_level: u8,
    pub same_as_winner: bool,
    pub before_conflicts: usize,
    pub after_conflicts: usize,
    /// Optional rank profile of the pre-revision erasure model.
    pub parser_end: Option<usize>,
    pub parser_dimension: Option<usize>,
    /// One basis of free probes in parser order. A variable prefix
    /// does not imply that two valid byte strings exist.
    pub independent_probes: Vec<u16>,
    pub before_nullity: Option<usize>,
    pub after_nullity: Option<usize>,
    pub changed_signs: usize,
    pub changed_symbols: usize,
    pub changed_erasures: usize,
    pub updated_blocks: usize,
    pub rebuilt_bases: usize,
    pub moved: usize,
    pub affected_llr: usize,
    pub total: usize,
    pub layout_rebuilt: bool,
    pub levels_changed: bool,
    pub rows: Vec<CheckRow>,
    pub sites: Vec<RereadSite>,
    pub alignment: Option<AlignmentProbe>,
    pub elapsed_us: u64,
}

/// One tentative change of integer frame. The old source corner z
/// is transformed as x = R(z - start) + b_n. For a quarter turn b_n
/// is (n,0), for two (n,n), and for three (0,n). No point is smoothed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameRegistration {
    pub from_size: u16,
    pub size: u16,
    pub turns: u8,
    pub start: [i32; 2],
    pub from_score: f32,
    /// Fixed-pattern agreement scaled by sqrt(covered / total).
    pub predicted: f32,
    pub coverage: f32,
    pub measured: Option<f32>,
    pub reused: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AddressEvidence {
    pub metric: Option<alloc::boxed::Box<MetricGeometry>>,
    /// When set, physical corners and shifts are in the registered frame.
    pub registration: Option<FrameRegistration>,
    pub stencils: Vec<InterpolationStencil>,
    pub revision: Option<alloc::boxed::Box<RevisionEvidence>>,
    pub anchor_frame: bool,
    pub sparse: bool,
    pub resumed: bool,
    pub shifts: Vec<(usize, [i32; 2], usize)>,
    pub corners: Vec<AssignedCorner>,
    /// Anchor and re-vote, normalized on the same physical tests.
    pub comparison: [Option<f32>; 2],
    pub common_tests: u32,
    pub comparison_us: u64,
    pub interrupted: bool,
    pub read_us: u64,
    pub verify_us: u64,
}

impl AddressEvidence {
    pub fn map_points(&mut self, map: impl Fn(f64, f64) -> (f64, f64)) {
        let convert = |p: &mut [f64; 2]| {
            let (x, y) = map(p[0], p[1]);
            *p = [x, y];
        };
        for c in &mut self.corners {
            convert(&mut c.source);
        }
        if let Some(metric) = self.metric.as_mut() {
            // All callers are coordinate changes between raster levels,
            // crops and the sensor. Push the two columns through the linear part.
            let (x, y) = map(0., 0.);
            let [a, b, c, d] = metric.basis;
            let (u, v) = map(a, c);
            let (s, t) = map(b, d);
            metric.basis = [u - x, s - x, v - y, t - y];
            for site in &mut metric.sites {
                convert(&mut site.before);
                convert(&mut site.after);
            }
        }
        if let Some(r) = self.revision.as_mut() {
            if let Some(a) = &mut r.alignment {
                convert(&mut a.xy);
            }
            for s in &mut r.sites {
                convert(&mut s.before_xy);
                convert(&mut s.after_xy);
                for taps in [&mut s.before_support, &mut s.after_support]
                    .into_iter()
                    .flatten()
                {
                    for p in taps {
                        convert(p);
                    }
                }
            }
        }
    }
}

/// Optical input of the accepted sampler, independent of scheduler labels.
/// Discriminants are part of QRS1 revision 1.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplingSource {
    Direct = 1,
    Adaptive = 2,
    Rectified = 3,
    Exposure = 4,
    Global = 5,
    AdaptiveSeam = 6,
    GlobalSeam = 7,
    Weighted = 8,
    Joined = 9,
    Temporal = 10,
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpticalFrame {
    pub id: u64,
    pub geometry: u16,
    pub centers: Vec<f32>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalEvidence {
    pub frames: Vec<OpticalFrame>,
    /// Index of the measured source per data module. 255 denotes an
    /// erasure or a non-codeword position. Function patterns are current.
    pub source: Vec<u8>,
    pub conditional_gain: usize,
    pub remaining: usize,
    pub overlap: usize,
    pub paths: usize,
    pub elapsed_us: u64,
}

/// The first verified measurements in detector order. The enclosing mesh and
/// returned LLRs describe the fresh, separately checked optical read.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeFitEvidence {
    pub channel: &'static str,
    pub sampling: SamplingSource,
    pub support: usize,
    pub edges: usize,
    pub steps: usize,
    pub before: usize,
    pub after: usize,
    pub initial_centers: Vec<f32>,
    pub initial_llr: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ManifoldMeshTrace {
    pub edge_fit: Option<alloc::boxed::Box<EdgeFitEvidence>>,
    pub boundary: Option<alloc::boxed::Box<BoundaryEvidence>>,
    pub window: Option<SearchWindow>,
    pub carrier: Option<alloc::boxed::Box<CarrierEvidence>>,
    pub aperture: Option<alloc::boxed::Box<ApertureEvidence>>,
    pub pose_finders: Vec<PoseFinder>,
    /// Finder ring observations used by the integer graph (role, outer/middle/inner).
    pub rings: Vec<(u8, [[[f64; 2]; 4]; 3])>,
    pub temporal: Option<alloc::boxed::Box<TemporalEvidence>>,
    pub sampling: SamplingSource,
    pub transposed: bool,
    pub version: u8,
    pub qr_size: usize,
    pub output_size: usize,
    pub content_offset: f64,
    pub module_pitch: f64,
    pub homography: [f64; 9],
    pub k1: f64,
    pub cyl_kappa: f64,
    pub grid_n: usize,
    pub control_coords: Vec<f32>,
    /// Actual centers in input pixels, in the same module order as the returned soft LLRs.
    /// Empty for sampling paths which do not retain a unique center.
    pub module_centers: Vec<f32>,
    pub chart: Option<ChartEvidence>,
    pub addresses: Option<alloc::boxed::Box<AddressEvidence>>,
    pub corners: [Point2f; 4],
    pub alignment_source: Option<Point2f>,
    pub alignment_rectified: Option<Point2f>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RsBlockTrace {
    pub block_index: usize,
    pub total_codewords: usize,
    pub data_codewords: usize,
    pub ec_codewords: usize,
    pub corrected_errors: usize,
    pub method: &'static str,
    pub success: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SegmentTrace {
    pub mode: &'static str,
    pub character_count: usize,
    pub bit_offset: usize,
    pub bit_length: usize,
    pub eci_designator: Option<u32>,
    pub resolved_charset: Option<String>,
    pub raw_bytes: Vec<u8>,
    pub text: String,
}

/// Reason the frame search returned. Symbols, when present, remain independently usable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum SearchStatus {
    #[default]
    Complete = 0,
    BudgetLimited = 1,
    DeadlineReached = 2,
    Cancelled = 3,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct TimingsUs {
    pub condition_us: u64,
    pub finder_us: u64,
    pub manifold_us: u64,
    pub warp_us: u64,
    pub sample_us: u64,
    pub decode_us: u64,
    pub total_us: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DecodeTraceSnapshot {
    pub include_failed_reads: bool,
    pub include_admissions: bool,
    pub admissions: Vec<Admission>,
    pub omitted_admissions: u32,
    pub cells: Option<CellEvidence>,
    pub exposure: Option<ExposureEvidence>,
    pub intervals: Vec<WorkInterval>,
    pub omitted_intervals: u32,
    pub handoffs: Vec<Handoff>,
    pub omitted_handoffs: u32,
    pub decisions: Vec<DecisionRecord>,
    pub omitted_decisions: u32,
    pub conditioned: Option<FrameConditionTrace>,
    pub finders: Vec<FinderPatternTrace>,
    pub winning_channel: &'static str,
    pub manifold: Option<ManifoldMeshTrace>,
    pub rectified_gray: Vec<u8>,
    pub rectified_size: usize,
    pub qr_size: usize,
    pub soft_llr: Vec<f32>,
    pub tri_state: Vec<i8>,
    pub unmasked_bits: Vec<u8>,
    pub format_ec_level: Option<u8>,
    pub format_mask: Option<u8>,
    pub format_errors: Option<u8>,
    pub version_decoded: Option<u8>,
    pub rs_blocks: Vec<RsBlockTrace>,
    pub segments: Vec<SegmentTrace>,
    pub timings: TimingsUs,
    pub hypothesis_evaluations: usize,
}

impl DecodeTraceSnapshot {
    fn admission(&mut self, event: Admission) {
        if self.admissions.len() < 128 {
            self.admissions.push(event);
        } else {
            self.omitted_admissions = self.omitted_admissions.saturating_add(1);
        }
    }

    fn record(&mut self, decision: &DecisionRecord) {
        if self.decisions.len() < 64 {
            self.decisions.push(decision.clone());
        } else {
            self.omitted_decisions = self.omitted_decisions.saturating_add(1);
        }
    }
}

/// Zero-cost diagnostic trace sink trait.
///
/// When instantiated with [`NullTraceSink`], `is_enabled()` is a compile-time `false`
/// constant and every hook compiles down to zero machine instructions.
pub trait TraceSink {
    fn wants_admissions(&self) -> bool {
        false
    }
    fn on_admission(&mut self, _event: Admission) {}
    /// Retain the three per-corner 2x2 matrices only for an opted-in
    /// recovery receipt. A geometry-only HUD never serializes this data.
    fn wants_metric_detail(&self) -> bool {
        false
    }
    fn wants_failed_read(&self) -> bool {
        false
    }
    fn on_handoff(&mut self, _h: &Handoff) {}
    fn on_cells(&mut self, _e: CellEvidence) {}
    fn on_exposure(&mut self, _e: ExposureEvidence) {}
    fn on_lattice_decision(&mut self, _decision: &DecisionRecord) {}

    #[inline(always)]
    fn is_enabled(&self) -> bool {
        false
    }

    /// Request winning geometry without requiring frame-sized optical telemetry.
    #[inline(always)]
    fn wants_geometry(&self) -> bool {
        self.is_enabled()
    }

    fn wants_samples(&self) -> bool {
        self.is_enabled()
    }

    /// Receive elapsed scheduler work without enabling pixel snapshots or changing the live path.
    #[inline(always)]
    fn on_scheduler_step(
        &mut self,
        _work: &'static str,
        _channel: &'static str,
        _start_us: u64,
        _duration_us: u64,
    ) {
    }

    #[inline(always)]
    fn wants_finders(&self) -> bool {
        self.is_enabled()
    }

    #[inline(always)]
    fn on_conditioned(&mut self, _cond: FrameConditionTrace) {}

    #[inline(always)]
    fn on_finders(&mut self, _channel: &'static str, _finders: &[FinderPatternTrace]) {}

    #[inline(always)]
    fn on_manifold_and_rectified(
        &mut self,
        _manifold: ManifoldMeshTrace,
        _rectified_gray: &[u8],
        _rectified_size: usize,
    ) {
    }

    #[inline(always)]
    fn on_sampled(&mut self, _qr_size: usize, _soft_llr: &[f32], _tri_state: &[i8]) {}

    #[inline(always)]
    fn on_decoded_codec(
        &mut self,
        _winning_channel: &'static str,
        _ec_level: u8,
        _mask: u8,
        _format_errors: u8,
        _version: u8,
        _unmasked_bits: &[u8],
        _rs_blocks: &[RsBlockTrace],
        _segments: &[SegmentTrace],
    ) {
    }

    #[inline(always)]
    fn on_finished(&mut self, _timings: TimingsUs, _evaluations: usize) {}
}

/// Compile-time no-op trace sink.
#[derive(Clone, Copy, Debug, Default)]
pub struct NullTraceSink;

impl TraceSink for NullTraceSink {}

/// Collect only the first accepted symbol's spatial evidence. No frame images,
/// candidate lists, sampler arrays, or extra rectification on the real-time path.
#[derive(Default)]
pub struct GeometryTraceSink(pub Option<ManifoldMeshTrace>);

impl TraceSink for GeometryTraceSink {
    fn wants_geometry(&self) -> bool {
        true
    }
    fn on_manifold_and_rectified(&mut self, mesh: ManifoldMeshTrace, _: &[u8], _: usize) {
        self.0 = Some(mesh);
    }
}

/// The first accepted sampler only. No condition frames, failed hypotheses,
/// synthetic warps or finder snapshots. Capture the actual input if rasterized.
#[derive(Default)]
pub struct WinningTraceSink(pub DecodeTraceSnapshot);

impl WinningTraceSink {
    pub fn with_recovery() -> Self {
        Self(DecodeTraceSnapshot {
            include_failed_reads: true,
            ..Default::default()
        })
    }
}

impl TraceSink for WinningTraceSink {
    fn wants_admissions(&self) -> bool {
        self.0.include_failed_reads || self.0.include_admissions
    }
    fn on_admission(&mut self, event: Admission) {
        self.0.admission(event);
    }
    fn wants_metric_detail(&self) -> bool {
        self.0.include_failed_reads
    }
    fn on_cells(&mut self, e: CellEvidence) {
        self.0.cells = Some(e);
    }
    fn on_exposure(&mut self, e: ExposureEvidence) {
        self.0.exposure = Some(e);
    }
    fn wants_failed_read(&self) -> bool {
        let s = &self.0;
        s.include_failed_reads
            && s.decisions.len() < 64
            && s.decisions
                .iter()
                .filter(|d| d.failed_read.is_some())
                .count()
                < 2
    }
    fn on_scheduler_step(
        &mut self,
        work: &'static str,
        channel: &'static str,
        start: u64,
        duration: u64,
    ) {
        self.0.interval(work, channel, start, duration);
    }
    fn on_handoff(&mut self, h: &Handoff) {
        self.0.handoff(h);
    }
    fn on_lattice_decision(&mut self, decision: &DecisionRecord) {
        self.0.record(decision);
    }

    fn wants_geometry(&self) -> bool {
        true
    }
    fn wants_samples(&self) -> bool {
        true
    }
    fn on_manifold_and_rectified(&mut self, mesh: ManifoldMeshTrace, pixels: &[u8], size: usize) {
        self.0.manifold = Some(mesh);
        self.0.rectified_gray = pixels.to_vec();
        self.0.rectified_size = size;
    }
    fn on_sampled(&mut self, n: usize, llr: &[f32], tri: &[i8]) {
        self.0.qr_size = n;
        self.0.soft_llr = llr.to_vec();
        self.0.tri_state = tri.to_vec();
    }
    fn on_decoded_codec(
        &mut self,
        winning_channel: &'static str,
        ec_level: u8,
        mask: u8,
        format_errors: u8,
        version: u8,
        unmasked_bits: &[u8],
        rs_blocks: &[RsBlockTrace],
        segments: &[SegmentTrace],
    ) {
        self.0.winning_channel = winning_channel;
        self.0.format_ec_level = Some(ec_level);
        self.0.format_mask = Some(mask);
        self.0.format_errors = Some(format_errors);
        self.0.version_decoded = Some(version);
        self.0.unmasked_bits = unmasked_bits.to_vec();
        self.0.rs_blocks = rs_blocks.to_vec();
        self.0.segments = segments.to_vec();
    }
}

/// Full snapshot recorder used by `qr-visualizer` and diagnostic CLI inspections.
#[derive(Clone, Debug, Default)]
pub struct RecordingTraceSink {
    pub snapshot: DecodeTraceSnapshot,
}

impl RecordingTraceSink {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn into_snapshot(self) -> DecodeTraceSnapshot {
        self.snapshot
    }
}

impl TraceSink for RecordingTraceSink {
    fn wants_admissions(&self) -> bool {
        self.snapshot.include_failed_reads || self.snapshot.include_admissions
    }
    fn on_admission(&mut self, event: Admission) {
        self.snapshot.admission(event);
    }
    fn wants_metric_detail(&self) -> bool {
        self.snapshot.include_failed_reads
    }
    fn on_cells(&mut self, e: CellEvidence) {
        self.snapshot.cells = Some(e);
    }
    fn on_exposure(&mut self, e: ExposureEvidence) {
        self.snapshot.exposure = Some(e);
    }
    fn wants_failed_read(&self) -> bool {
        let s = &self.snapshot;
        s.include_failed_reads
            && s.decisions.len() < 64
            && s.decisions
                .iter()
                .filter(|d| d.failed_read.is_some())
                .count()
                < 2
    }
    fn on_scheduler_step(
        &mut self,
        work: &'static str,
        channel: &'static str,
        start: u64,
        duration: u64,
    ) {
        self.snapshot.interval(work, channel, start, duration);
    }
    fn on_handoff(&mut self, h: &Handoff) {
        self.snapshot.handoff(h);
    }
    fn on_lattice_decision(&mut self, decision: &DecisionRecord) {
        self.snapshot.record(decision);
    }

    #[inline(always)]
    fn is_enabled(&self) -> bool {
        true
    }

    fn on_conditioned(&mut self, cond: FrameConditionTrace) {
        self.snapshot.conditioned = Some(cond);
    }

    fn on_finders(&mut self, channel: &'static str, finders: &[FinderPatternTrace]) {
        if self.snapshot.finders.is_empty() || !finders.is_empty() {
            self.snapshot.winning_channel = channel;
            self.snapshot.finders = finders.to_vec();
        }
    }

    fn on_manifold_and_rectified(
        &mut self,
        manifold: ManifoldMeshTrace,
        rectified_gray: &[u8],
        rectified_size: usize,
    ) {
        self.snapshot.manifold = Some(manifold);
        self.snapshot.rectified_gray = rectified_gray.to_vec();
        self.snapshot.rectified_size = rectified_size;
    }

    fn on_sampled(&mut self, qr_size: usize, soft_llr: &[f32], tri_state: &[i8]) {
        self.snapshot.qr_size = qr_size;
        self.snapshot.soft_llr = soft_llr.to_vec();
        self.snapshot.tri_state = tri_state.to_vec();
    }

    fn on_decoded_codec(
        &mut self,
        winning_channel: &'static str,
        ec_level: u8,
        mask: u8,
        format_errors: u8,
        version: u8,
        unmasked_bits: &[u8],
        rs_blocks: &[RsBlockTrace],
        segments: &[SegmentTrace],
    ) {
        self.snapshot.winning_channel = winning_channel;
        self.snapshot.format_ec_level = Some(ec_level);
        self.snapshot.format_mask = Some(mask);
        self.snapshot.format_errors = Some(format_errors);
        self.snapshot.version_decoded = Some(version);
        self.snapshot.unmasked_bits = unmasked_bits.to_vec();
        self.snapshot.rs_blocks = rs_blocks.to_vec();
        self.snapshot.segments = segments.to_vec();
    }

    fn on_finished(&mut self, timings: TimingsUs, evaluations: usize) {
        self.snapshot.timings = timings;
        self.snapshot.hypothesis_evaluations = evaluations;
    }
}
