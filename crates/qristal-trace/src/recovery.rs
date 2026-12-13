//! Diagnostic receipts only. The decoder never reads these to choose a result.
use crate::{DecodeTraceSnapshot, FinderPatternTrace};
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkInterval {
    pub work: &'static str,
    pub channel: &'static str,
    pub start_us: u64,
    pub duration_us: u64,
}

/// An observation belonging to the winning pose, as opposed to a detector candidate.
/// 0, 1, 2 are the TL, TR, BL roles in the input (pre-codec transpose) frame.
#[derive(Clone, Debug, PartialEq)]
pub struct PoseFinder {
    pub role: u8,
    pub observation: FinderPatternTrace,
}

/// Consensus over the local pixel bases that matched a fixed QR pattern.
/// Addresses denote module centers. Pixel coordinates are in the captured
/// raster. Basis vectors are columns, stored in row-major order.
/// score is the peak contrast used to weight this observation, not a
/// likelihood of a correct address.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatternObservation {
    pub width: u8,
    pub address: [f64; 2],
    pub center: [f64; 2],
    pub basis: [f64; 4],
    pub score: f64,
    pub votes: u16,
}

/// One local refinement of a failed registration in this decision.
/// Entered stages can be interrupted even when no read was returned.
/// The fitted integer corners, stencils and actual sampler are retained
/// in the corresponding address evidence only when the verifier accepted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChordTrial {
    pub size: usize,
    pub before: f32,
    pub after: Option<f32>,
    /// Last completed step, or the step interrupted during processing.
    pub outcome: &'static str,
    pub deep: bool,
    pub patterns: Vec<PatternObservation>,
    /// Number of distinct sites with non-negligible pattern or pose support.
    /// A weak regularizer at every node is excluded.
    pub constrained: usize,
    pub chords: usize,
    pub groups: usize,
    pub reduced: usize,
    /// Reassigned seed corners before filtering, then retained sites.
    pub moved: usize,
    pub retained: usize,
    /// Observation, graph, potential fit, sample, verify (us).
    /// Included once in the enclosing solve / read / verification counters.
    pub durations_us: [u64; 5],
}

impl ChordTrial {
    /// Apply the affine crop or pyramid-to-sensor map once, including its
    /// linear part on both columns. Integer addresses never move.
    pub fn map_points(&mut self, map: impl Fn(f64, f64) -> (f64, f64)) {
        let (x, y) = map(0., 0.);
        for p in &mut self.patterns {
            let (px, py) = map(p.center[0], p.center[1]);
            p.center = [px, py];
            let [a, b, c, d] = p.basis;
            let (u, v) = map(a, c);
            let (s, t) = map(b, d);
            p.basis = [u - x, s - x, v - y, t - y];
        }
    }
}

/// Exact solver state at an entry/exit boundary. Flow units are integer capacities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChartCursor {
    pub proposal: &'static str,
    pub calls: u8,
    pub queue: u32,
    pub cut_steps: [u32; 2],
    /// 0 for idle, 1 for u, 2 for v, 3 for a completed solver.
    pub cut_axis: u8,
    pub demand: i64,
    pub sent: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JoinEvidence {
    pub elapsed_us: u64,
    pub outcome: &'static str,
    pub verified_payload: bool,
    pub complete: bool,
    pub clipped: bool,
    pub budget_stop: bool,
    pub ledger_stop: bool,
    pub formats: usize,
    pub combinations: usize,
    pub key_bits: usize,
    pub strict: usize,
    pub collisions: usize,
    pub syntax_checked: usize,
    pub syntax_rejected: usize,
    pub legacy_unretained: usize,
    pub legacy_unverified: usize,
    pub supports_tested: usize,
    pub supports_pruned: usize,
    pub probes: usize,
    pub exact: usize,
    pub single: usize,
    pub higher: usize,
    pub checked: usize,
    pub dropped: usize,
    pub unverified: usize,
    pub verified: usize,
    pub work: usize,
}

/// One R4 call. An inherited graph is different from the best graph
/// continuing within the same call. 'after' names the accepted offer.
/// A 'kept-' prefix indicates an independent root retained ownership.
/// 'none' means this trial did not offer state. Neither guarantees that
/// the next frame will register or consume the state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Handoff {
    pub start_us: u64,
    pub duration_us: u64,
    pub before: &'static str,
    pub identity: &'static str,
    pub after: &'static str,
    pub result: &'static str,
}

/// Coordinates refer to the raw sampling frame before transpose. A zero
/// degree facet map is not inferred when the atlas was not consumed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FacetEvidence {
    pub ids: Vec<u8>,
    pub seam: Vec<u8>,
    pub transforms: Vec<[f64; 9]>,
    pub occluded: Vec<u8>,
}

/// A single failed adaptive optical trial. Lack of a hit may also reflect
/// bounded search. No rank or contradiction here certifies a global failure.
#[derive(Clone, Debug, PartialEq)]
pub struct FailedRead {
    pub size: usize,
    pub limited_on_return: bool,
    pub input: alloc::boxed::Box<crate::AddressEvidence>,
}

impl DecodeTraceSnapshot {
    pub(crate) fn interval(
        &mut self,
        work: &'static str,
        channel: &'static str,
        start_us: u64,
        duration_us: u64,
    ) {
        if self.intervals.len() < 256 {
            self.intervals.push(WorkInterval {
                work,
                channel,
                start_us,
                duration_us,
            });
        } else {
            self.omitted_intervals = self.omitted_intervals.saturating_add(1);
        }
    }
    pub(crate) fn handoff(&mut self, h: &Handoff) {
        if self.handoffs.len() < 64 {
            self.handoffs.push(h.clone());
        } else {
            self.omitted_handoffs = self.omitted_handoffs.saturating_add(1);
        }
    }
}

/// A completed remeasurement of the exposure. Successful and rejected
/// planes are distinguished. Every physical coordinate here is in L0
/// pixels. Pixel arrays are row major and were not rectified. The sign
/// of motion is not observable under a symmetric exposure.
#[derive(Clone, Debug, PartialEq)]
pub struct ExposureEvidence {
    pub accepted: bool,
    pub width: usize,
    pub height: usize,
    pub origin: [usize; 2],
    pub window: usize,
    pub motion: [f64; 2],
    pub peak: f32,
    pub correlation: f64,
    pub violations: f64,
    pub margin: [usize; 2],
    pub divisor: i32,
    pub center: i32,
    /// Per symmetric pair (x, y, coefficient). Use the source pixels
    /// at both +offset and -offset. Leave the outer margin unmodified.
    pub taps: Vec<(i32, i32, i32)>,
    pub coarse_rings: usize,
    pub native_rings: Option<usize>,
    /// Fit, inverse filter, coarse marks, native marks, read and verify.
    pub durations_us: [u64; 5],
    /// L0 before the filter, only when different from the sensor image.
    pub reduced: Vec<u8>,
    /// Actual derived plane passed to the ring detector and sampler.
    pub plane: Vec<u8>,
}

/// Map from chart pixels to actual pre-reduction sampling plane coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct OpticalPlane {
    pub chart_to_plane: [f64; 9],
    pub width: usize,
    pub height: usize,
}

/// Detector coordinates before conversion to the original sensor resolution.
/// A closed/inverted component map is only used to propose geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchWindow {
    pub plane: [usize; 2],
    pub rect: [usize; 4],
    pub stride: u8,
    pub closed: bool,
    pub inverted: bool,
}

/// Signed FFT bins refer to a 128 by 128 window at the indicated stride.
/// The map takes pixels relative to the center pixel of the reduced window
/// to module-edge coordinates before applying the discrete address.
#[derive(Clone, Debug, PartialEq)]
pub struct CarrierEvidence {
    pub bins: [i32; 2],
    pub concentration: f64,
    pub patches: usize,
    pub passes: usize,
    pub demodulation: [f64; 9],
    /// First module corner and unit column direction, in lattice coordinates.
    pub address: [i32; 4],
    /// Transform, winning patch demodulation, lift, template scan through
    /// verification. Attempts are alternatives. Only the winner is stored.
    pub durations_us: [u64; 4],
    pub attempts: usize,
}

/// Oriented support used for a projected read, in detector pixels.
/// Corners refer to the measured boundary, which can include a light
/// surround. Controls are (module x,y, measured x,y) in iteration
/// order. Version 1 has no alignment control or fabricated fourth point.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundaryEvidence {
    pub plane: [usize; 2],
    pub initial: [usize; 4],
    pub search: [usize; 4],
    pub participation: f32,
    pub corners: [[f64; 2]; 4],
    pub angle: f64,
    pub strength: f64,
    pub rotation: usize,
    pub quiet: usize,
    pub trials: usize,
    pub address_score: f64,
    pub controls: Vec<[f64; 4]>,
    pub edge_refined: bool,
    pub module_to_plane: [f64; 9],
    /// Boundary, address, controls and validation, including rejected trials.
    pub durations_us: [u64; 4],
}

/// Opposite-polarity support counts, local residual energy ordering and
/// raw nine-tap observation, before any parity test. The signed discrepancy
/// from the estimated visible endpoint is on LocalResponse.residual.
#[derive(Clone, Debug, PartialEq)]
pub struct VisibilityEvidence {
    pub taps: Vec<[f32; 9]>,
    pub support: Vec<u8>,
    pub discrepancy: Vec<f32>,
    pub anchor: u16,
    pub erased: [u16; 2],
    pub exceptions: Vec<OutsideChange>,
    pub exchange: Option<ObservationExchange>,
}

/// A single off-prefix correction in the pre-priced secondary family.
/// The narrow threshold is stored in ApertureEvidence.thresholds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutsideChange {
    pub block: usize,
    pub module: u16,
    pub wide: u8,
    pub alternatives: u16,
    pub reserve_bits: u8,
}

/// The union of the requested positions contains *all* measurements on
/// this second pass, including unchanged ones. Sample offsets are row-major
/// on the outer 3 x 3 stencil, skipping the already sampled center.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservationExchange {
    pub radius: f64,
    pub sampling_us: u64,
    pub conflicts: Vec<PrefixConflict>,
    pub samples: Vec<OuterSample>,
    pub changed_symbols: usize,
    pub changed_signs: usize,
    pub dirty_blocks: usize,
    pub rebuilt_bases: usize,
}

/// On the original checks, witness · syndrome = 1. The row annihilates
/// the erasures and the admitted prefix. The outside list is the row's
/// support on unlocked, excluded columns, not a list of actual errors.
#[derive(Clone, Debug, PartialEq)]
pub struct PrefixConflict {
    pub block: usize,
    pub prefix: u8,
    pub syndrome: Vec<u8>,
    pub witness: Vec<u8>,
    pub candidates: Vec<u16>,
    pub outside: Vec<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OuterSample {
    pub module: u16,
    pub previous: f32,
    pub cost: u8,
    pub taps: [f32; 8],
    /// Independent replacement only, never a parity correction.
    pub replacement: Option<f32>,
}

/// Submodule observations of a one-sided sensor rail. Tap order is x
/// inside y. The local decision compares energy to threshold, with the
/// sign reversed at the bright rail. The two masks denote unread format
/// positions from bit 14 through bit 0. The anchor is the observed,
/// masked BCH word, never the missing copy with imputed bits.
#[derive(Clone, Debug, PartialEq)]
pub struct RailEvidence {
    pub taps: Vec<[f32; 9]>,
    pub scale: f32,
    pub variance: f32,
    pub energy: Vec<f32>,
    pub threshold: Vec<f32>,
    pub anchor: u16,
    pub erased: [u16; 2],
}

/// One local transfer from signed modules to measured Gray8. The kernel
/// is row-major by source displacement, then tap dy and dx. The forward
/// model uses a white extension. The solver never fixes a data sign.
#[derive(Clone, Debug, PartialEq)]
pub struct TransferEvidence {
    pub taps: Vec<[f32; 9]>,
    pub weights: Vec<[f32; 9]>,
    pub pedestal: f32,
    pub sigma: Option<f64>,
    pub pilots: Vec<u16>,
    pub fit_rms: f64,
    pub damping: f32,
    pub iterations: usize,
    /// Relative norm of the recursive CG residual. No rank certificate.
    pub residual: f64,
    /// Pre-LLR estimate, one real value per module in the original order.
    pub restored: Vec<f32>,
}

/// Submodule samples at a fixed chart, without a separate tangent fit.
/// Tails hold the observed second and eighth order statistics when used.
#[derive(Clone, Debug, PartialEq)]
pub struct LocalResponse {
    pub model: &'static str,
    pub levels: [f32; 2],
    pub tails: Vec<[f32; 2]>,
    pub residual: Vec<f32>,
    pub format: Option<([u8; 2], u8)>,
}

/// Format evidence used for ordered repair after a tangent remeasurement.
/// The anchor is masked as printed. Bit 14 is sampled first in each copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OrderedFormat {
    pub distances: [u8; 2],
    pub reserve_bits: u8,
    pub anchor: u16,
    pub erased: [u16; 2],
}

/// Accepted submodule measurement. Positions are in chart pixels, row-major
/// in sampler order, BEFORE any codec transpose. If source is absent the
/// chart is the recorded rectified raster. Otherwise each tap is individually
/// projected into the indicated L0 plane, without a raster intermediate. Each
/// mean comes from the nine bilinear samples with x/y offsets −radius,
/// 0, +radius. Empty costs denote a standard verification after re-reading.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ApertureEvidence {
    pub ordered_format: Option<OrderedFormat>,
    pub visibility: Option<alloc::boxed::Box<VisibilityEvidence>>,
    pub transfer: Option<alloc::boxed::Box<TransferEvidence>>,
    pub rail: Option<alloc::boxed::Box<RailEvidence>>,
    pub response: Option<LocalResponse>,
    pub source: Option<OpticalPlane>,
    pub boundaries: usize,
    pub condition: f64,
    pub phase_rms: [f64; 2],
    pub tangent: [f64; 8],
    pub radius: f64,
    pub centers: Vec<[f64; 2]>,
    pub luma: Vec<f32>,
    pub costs: Vec<u8>,
    pub thresholds: Vec<u8>,
    pub admitted: Vec<u16>,
    pub changed: Vec<u16>,
    /// Censored bits lifted from parity. Values are masked module darkness.
    pub filled: Vec<(u16, bool)>,
    pub phase_us: u64,
    pub sampling_us: u64,
    pub regression_us: u64,
    pub verification_us: u64,
}

/// One view may yield two discrete transports from the same sensor.
/// The per-branch conflicts are contradictory integer edges in its own
/// spanning forest. They are not Reed–Solomon contradictions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetricDecision {
    pub outcome: &'static str,
    pub prior_edges: u32,
    pub prior_conflicts: u32,
    pub measured_edges: u32,
    pub measured_conflicts: u32,
    pub peaks: u32,
    pub cost_us: u64,
    pub used: bool,
    pub alternative: bool,
    pub forecast: Option<crate::DecisionEstimate>,
}

/// Actual corner displacement estimated in finder coordinates. Geometry
/// supplied by an earlier frame is marked on the enclosing receipt.
/// A missing axis has no phase, even though its numeric slot contains 0.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MetricSite {
    pub before: [f64; 2],
    pub after: [f64; 2],
    /// Local (row-major) module frames in finder-normalized coordinates.
    /// The pilot came from either angular fitting or the first phase pass.
    /// The second fit actually used the robust prior, not the pilot itself.
    pub pilot: [f64; 4],
    pub prior: [f64; 4],
    pub fitted: [f64; 4],
    pub phase: [f32; 2],
    pub concentration_sq: [f32; 2],
    pub measured: [bool; 2],
}

/// Site indices match AssignedCorner::vertex, including vertices unused
/// by the final interpolator. An empty list is an unrecorded acquisition.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MetricGeometry {
    /// Active measurement, retained even on a later continuation.
    pub method: &'static str,
    /// Linear part of the finder frame in the space of site.before/after.
    pub basis: [f64; 4],
    pub inherited: bool,
    pub sites: Vec<MetricSite>,
}

/// One spatially disjoint cell measurement contributing to the winning
/// sampling plan. Centers and axes refer to the L0 raster. (0,0) is the
/// center of its first pixel. The footprint contains every in-frame pixel
/// inside the closed square about origin + c*u + r*v at radius r_px.
/// Input order precedes any codec transpose. A translated proposal has
/// no measured finder errors. No decoded bit appears in these samples.
#[derive(Clone, Debug, PartialEq)]
pub struct RegisteredCellGrid {
    pub origin: [f64; 2],
    pub u: [f64; 2],
    pub v: [f64; 2],
    pub finder_errors: Option<[u8; 3]>,
    /// Per-appearance LLR before local coherence weighting or accumulation.
    pub input: Vec<f32>,
    /// For the repeated-symbol hypothesis only. Agreement is measured
    /// separately on every block in the verified word, in block order.
    pub correlation: Option<f32>,
    pub stream_support: Option<f32>,
    pub parity_support: Vec<f32>,
}

/// Winning area integration. For one observation `output[i] = input[i]`,
/// or `(input[i]*coherence[i])*coherence[i]` if coherence is present.
/// For multiple observations the decoder used the ordered sum of inputs.
/// Repeated content is an explicit hypothesis with a veto, never certified
/// identity. Spatial support is distinct from hard temporal intersections.
#[derive(Clone, Debug, PartialEq)]
pub struct CellEvidence {
    pub width: usize,
    pub height: usize,
    pub r_px: f64,
    pub sources: Vec<RegisteredCellGrid>,
    pub coherence: Vec<f32>,
    /// Extraction, association/weighting, decoder, block check. Component
    /// times are charged within the enclosing scheduler interval.
    pub durations_us: [u64; 4],
}
