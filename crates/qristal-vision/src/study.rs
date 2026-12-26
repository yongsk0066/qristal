//! Optional, bounded, reader-local observations for paired native experiments.
//!
//! This layer can observe the ledger but cannot charge it or refund trials.
//! IDs come from the scheduler and graph frontier. A sample digest is never
//! used to identify work, transfer a read, or establish exact equality.
//! Compiled out of ordinary SDKs, including their wire format.

pub use crate::chart_atlas::edge_fit::FitStop;
use crate::geometry::FinderObs;
use crate::scheduler::{HypothesisKind, ScheduledAction};
use qristal_codec::block_evidence::{
    observation::{BlockState, Revision},
    LayoutKey,
};
use qristal_codec::{DecodedQrPayload, SoftGrid};
use qristal_hal::BudgetTracker;
use qristal_trace::AlignmentProbe;
use qristal_trace::SamplingSource;
use std::sync::Mutex;

pub use crate::lattice_transport::observation::Window;

pub use crate::engine::{Pairs, RailOrder};

/// Only the order of the single alignment attempt is variable. No
/// alternative can alter the address repair, erasures or decoder limits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AlignmentOrder {
    #[default]
    Current,
    Skip,
    /// Compute all comparison metrics but keep the original choice.
    Price,
    Coverage,
    Rank,
    Binary,
    Symbol,
    Mixed,
    Optical,
    Translation,
    Area,
    /// Intervene only at the first decision of each exposure. The index
    /// addresses the recorded row-major table, including unavailable rows.
    /// The detector still has to find a displacement in the actual image.
    Site(usize),
}

/// An idealized patch, prior to resolving its physical displacement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Offer {
    pub module: usize,
    pub original: usize,
    pub estimate: Option<Estimate>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Estimate {
    pub covered: usize,
    pub unsupported: usize,
    pub rank_gain: Option<usize>,
    pub binary: Option<usize>,
    pub symbol: Option<usize>,
    pub mixed: Option<usize>,
    pub pattern_errors: usize,
    pub translation: Option<(u128, u64)>,
}

#[derive(Debug, PartialEq)]
pub struct Choice {
    pub graph: u8,
    pub policy: AlignmentOrder,
    pub original: Option<usize>,
    pub selected: Option<usize>,
    pub offers: Vec<Offer>,
    pub outcome: &'static str,
    pub pricing_us: u64,
}

/// Select once at construction. Recording and policy are independent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Settings {
    pub record: bool,
    /// Offer two measured roles to the same multi-scale frontier as triples.
    pub pairs: Pairs,
    /// Applied to the new pair candidate only, never to the control.
    pub pair_window: Window,
    pub share: bool,
    /// Measure a direct camera read again, on the shared ledger, without
    /// replacing the returned geometry, LLR, payload or continuation.
    pub audit_direct: bool,
    pub alignment: AlignmentOrder,
    pub rail: RailOrder,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Account {
    pub elapsed_us: u64,
    pub limit_us: u64,
    pub evaluations: u64,
    pub trials: u64,
    pub spent_q48: u64,
    pub cancelled: bool,
}

impl Account {
    pub(crate) fn read(b: &BudgetTracker<'_>) -> Self {
        let ledger = b.verification_ledger();
        Self {
            elapsed_us: b.elapsed_us(),
            limit_us: b.limit_elapsed_us(),
            evaluations: b.evaluations() as u64,
            trials: ledger.trials() as u64,
            spent_q48: ledger.spent_alpha_q48(),
            cancelled: b.is_aborted(),
        }
    }
}

/// Actual measurements by TL/TR/BL role. Missing roles have no coordinates.
/// A measured finder center need not have a measured outer quadrilateral.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rings {
    pub centers: [Option<[f64; 3]>; 3],
    pub quads: u8,
}

impl Rings {
    pub(crate) fn new(finders: &[(u8, FinderObs)]) -> Self {
        let mut r = Self::default();
        for &(role, f) in finders {
            r.centers[role as usize] = Some([f.cx, f.cy, f.size]);
            if f.corners.is_some() {
                r.quads |= 1 << role;
            }
        }
        r
    }
    pub(crate) fn from_kind(kind: &HypothesisKind) -> Self {
        match kind {
            HypothesisKind::ThreeFinder(p) => Self::new(&[(0, p.tl), (1, p.tr), (2, p.bl)]),
            HypothesisKind::TwoFinder(p) => Self::new(&crate::lattice_transport::two_finder_pairs(
                p.first, p.second, p.role,
            )),
            HypothesisKind::DirectChart { .. } => Self::default(),
        }
    }
}

/// The raw camera order here precedes the transposition to returned module
/// order. Preserve float bits, including signed zeros. No payload contents.
#[derive(Debug, PartialEq)]
pub struct Sample {
    pub source: SamplingSource,
    pub size: usize,
    pub centers: Vec<[u64; 2]>,
    pub llr: Vec<u32>,
    pub layout: Option<[u8; 4]>,
    /// Captured only where the optical sampler retained these operands.
    /// A grid of likelihoods cannot be inverted to recover the operands.
    pub taps: Option<Box<Taps>>,
}

#[derive(Debug, PartialEq)]
pub struct Taps {
    pub raw: Vec<u32>,
    /// Empty when there was no independent nearest-neighbour plane.
    pub nearest: Vec<i16>,
}

impl Sample {
    pub(crate) fn measured(
        xy: &[[f64; 2]],
        grid: &SoftGrid,
        source: SamplingSource,
        payload: Option<&DecodedQrPayload>,
    ) -> Self {
        Self {
            source,
            size: grid.size,
            centers: xy
                .iter()
                .map(|&[x, y]| [x.to_bits(), y.to_bits()])
                .collect(),
            llr: grid.llr.iter().map(|v| v.to_bits()).collect(),
            layout: payload.map(layout),
            taps: None,
        }
    }
    pub(crate) fn with_raw(self, raw: Option<&[f32]>) -> Self {
        match raw {
            Some(v) => self.with_taps(v, &[]),
            None => self,
        }
    }
    pub(crate) fn with_taps(mut self, raw: &[f32], nearest: &[i16]) -> Self {
        debug_assert_eq!(raw.len(), self.llr.len());
        debug_assert!(nearest.is_empty() || nearest.len() == self.llr.len());
        self.taps = Some(Box::new(Taps {
            raw: raw.iter().map(|v| v.to_bits()).collect(),
            nearest: nearest.to_vec(),
        }));
        self
    }
    fn bytes(&self) -> usize {
        self.centers.len() * 16
            + self.llr.len() * 4
            + self.taps.as_ref().map_or(0, |t| {
                std::mem::size_of::<Taps>() + 4 * t.raw.len() + 2 * t.nearest.len()
            })
    }
}

pub(crate) fn layout(p: &DecodedQrPayload) -> [u8; 4] {
    [
        p.version.0,
        p.ec_level.to_format_bits(),
        p.mask,
        u8::from(p.transposed),
    ]
}

/// A resampled coordinate, a changed tap value and a changed calibrated
/// likelihood have distinct causes. These masks are in measured QR order.
#[derive(Debug, PartialEq)]
pub struct Cell {
    pub moved: bool,
    pub raw: bool,
    pub nearest: bool,
    pub llr: bool,
    pub sign: bool,
    pub weak: bool,
}

#[derive(Debug, PartialEq)]
pub struct Patch {
    pub graph: u8,
    pub sample: Sample,
    pub cells: Vec<Cell>,
    pub levels: [(f32, f32); 2],
    pub invalidated: usize,
    pub layout: LayoutKey,
    /// None if the diagnostic mapping changed. Never subtract ranks from
    /// different layouts. The verifier may use yet another layout or plane.
    pub revisions: Option<Vec<Revision>>,
    pub verified: Option<(SamplingSource, [u8; 4])>,
    /// The diagnostic plane is adaptive. If verification used the
    /// nearest-sample global plane, keep its distinct likelihoods.
    pub global_llr: Option<Vec<u32>>,
    pub verify_us: u64,
}

/// The end of a dispatch is not necessarily the end of its search.
/// Completed, abandoned, and interrupted work retain different labels.
#[derive(Debug, PartialEq)]
pub enum Evidence {
    Started {
        work: &'static str,
        channel: &'static str,
        rings: Rings,
    },
    Ended {
        outcome: &'static str,
        continuation: &'static str,
    },
    Bound {
        rings: Rings,
    },
    Detector {
        id: u32,
        source: Option<u32>,
        kept: bool,
        bytes: usize,
        extent: [usize; 4],
        scale: u8,
        sites: usize,
    },
    Parent {
        graph: u8,
        sample: Sample,
        layout: LayoutKey,
        support: Vec<u16>,
        corner_support: Vec<u8>,
        influence: Vec<u8>,
        blocks: Vec<BlockState>,
    },
    Reread {
        graph: u8,
        phase: &'static str,
    },
    Choice(Choice),
    Ordered(Box<OrderedEvidence>),
    Proposed {
        graph: u8,
        alignment: Option<AlignmentProbe>,
    },
    Patch(Box<Patch>),
    /// The exact, already transposed template used in the test. Support is
    /// absent if the residual gate returned before selecting any sites.
    FitInput {
        inverted: bool,
        template: Vec<u8>,
        residual: usize,
        support: Option<usize>,
    },
    /// The primary radius may fail before the alternate is attempted.
    StoppedFit {
        stop: FitStop,
        alternate: bool,
    },
    Registration {
        outcome: &'static str,
        fit: Option<Sample>,
    },
    Rebound {
        outcome: &'static str,
        changed: usize,
        sample: Option<Sample>,
    },
    RejectedFit {
        reason: &'static str,
        sample: Sample,
    },
    Read {
        channel: &'static str,
        sample: Sample,
    },
}

#[derive(Debug, PartialEq)]
pub struct OrderedEvidence {
    pub graph: u8,
    pub placement: RailOrder,
    pub dark: bool,
    pub sample: Sample,
    pub costs: Vec<u8>,
    pub outcome: &'static str,
    pub thresholds: Vec<u8>,
    pub admitted: Vec<u16>,
    pub changed: Vec<u16>,
    pub verify_us: u64,
}

impl Evidence {
    fn bytes(&self) -> usize {
        match self {
            Self::FitInput { template, .. } => template.len(),
            Self::Read { sample, .. }
            | Self::RejectedFit { sample, .. }
            | Self::Rebound {
                sample: Some(sample),
                ..
            }
            | Self::Registration {
                fit: Some(sample), ..
            } => sample.bytes(),
            Self::Ordered(v) => {
                std::mem::size_of::<OrderedEvidence>()
                    + v.sample.bytes()
                    + v.costs.len()
                    + v.thresholds.len()
                    + 2 * (v.admitted.len() + v.changed.len())
            }
            Self::Choice(c) => std::mem::size_of_val(&c.offers[..]),
            Self::Parent {
                sample,
                support,
                corner_support,
                influence,
                blocks,
                ..
            } => {
                sample.bytes()
                    + corner_support.len()
                    + influence.len()
                    + 2 * support.len()
                    + std::mem::size_of_val(&blocks[..])
            }
            Self::Patch(p) => {
                std::mem::size_of::<Patch>()
                    + p.sample.bytes()
                    + p.global_llr.as_ref().map_or(0, |l| l.len() * 4)
                    + std::mem::size_of_val(&p.cells[..])
                    + p.revisions
                        .as_ref()
                        .map_or(0, |v| std::mem::size_of_val(&v[..]))
            }
            _ => 0,
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct Event {
    /// None for the unscheduled fast path. Never borrow the last FIFO
    /// sequence of an unrelated job or frame.
    pub seq: Option<u64>,
    pub account: Account,
    pub evidence: Evidence,
}

#[derive(Debug, Default, PartialEq)]
pub struct Frame {
    pub generation: u64,
    pub events: Vec<Event>,
    pub first_omitted: Option<usize>,
    pub omitted: usize,
    pub end: Option<Account>,
    pub dynamic_bytes: usize,
    active: Option<u64>,
    site_consumed: bool,
}

impl Frame {
    const MAX_EVENTS: usize = 512;
    const MAX_DYNAMIC: usize = 2 * 1024 * 1024;
    fn push(&mut self, account: Account, evidence: Evidence) {
        let extra = evidence.bytes();
        if self.omitted > 0
            || self.events.len() >= Self::MAX_EVENTS
            || extra > Self::MAX_DYNAMIC - self.dynamic_bytes
        {
            self.first_omitted.get_or_insert(self.events.len());
            self.omitted += 1;
            return;
        }
        self.dynamic_bytes += extra;
        self.events.push(Event {
            seq: self.active,
            account,
            evidence,
        });
    }
}

/// A frame never lends results to a subsequent exposure. The mutex is
/// reader-local and there are no locks around vision or verification.
pub(crate) struct Study {
    pub(crate) settings: Settings,
    frame: Mutex<Frame>,
    pub(crate) detectors: Mutex<crate::lattice_transport::reuse::DetectorCache>,
}

impl Study {
    pub(crate) fn new(settings: Settings) -> Self {
        Self {
            settings,
            frame: Mutex::default(),
            detectors: Mutex::default(),
        }
    }
    pub(crate) fn begin(&mut self, generation: u64) {
        *self.detectors.get_mut().unwrap() = Default::default();
        *self.frame.get_mut().unwrap() = Frame {
            generation,
            ..Default::default()
        };
    }
    pub(crate) fn take(&mut self) -> Frame {
        std::mem::take(self.frame.get_mut().unwrap())
    }
    pub(crate) fn alignment_order(&self) -> AlignmentOrder {
        let policy = self.settings.alignment;
        if let AlignmentOrder::Site(_) = policy {
            // Keep this independent of both recording and successful search.
            // A missing entry must not move the intervention to another graph.
            let mut f = self.frame.lock().unwrap();
            if std::mem::replace(&mut f.site_consumed, true) {
                return AlignmentOrder::Current;
            }
        }
        policy
    }
    pub(crate) fn finish(&self, b: &BudgetTracker<'_>) {
        *self.detectors.lock().unwrap() = Default::default();
        if self.settings.record {
            self.frame.lock().unwrap().end = Some(Account::read(b));
        }
    }
    pub(crate) fn start(&self, seq: u64, action: &ScheduledAction, b: &BudgetTracker<'_>) {
        if !self.settings.record {
            return;
        }
        let (work, channel, rings) = match action {
            ScheduledAction::ExpandChannel(c) => ("channel", c.trace_name(), Rings::default()),
            ScheduledAction::EvaluateHypothesis(h) => {
                (h.rung.trace_name(), h.channel, Rings::from_kind(&h.kind))
            }
        };
        let mut f = self.frame.lock().unwrap();
        debug_assert!(f.active.is_none());
        f.active = Some(seq);
        f.push(
            Account::read(b),
            Evidence::Started {
                work,
                channel,
                rings,
            },
        );
    }
    pub(crate) fn end(
        &self,
        outcome: &'static str,
        continuation: &'static str,
        b: &BudgetTracker<'_>,
    ) {
        if !self.settings.record {
            return;
        }
        let mut f = self.frame.lock().unwrap();
        debug_assert!(f.active.is_some());
        f.push(
            Account::read(b),
            Evidence::Ended {
                outcome,
                continuation,
            },
        );
        f.active = None;
    }
    pub(crate) fn record(&self, b: &BudgetTracker<'_>, build: impl FnOnce() -> Evidence) {
        if self.settings.record {
            let account = Account::read(b);
            let evidence = build();
            self.frame.lock().unwrap().push(account, evidence);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        DecodeConfig, FixedClock, ImageView, LatticePolicy, NullTraceSink, SequentialPool,
        VisionEngine,
    };
    use core::sync::atomic::AtomicBool;

    #[test]
    fn one_ordinal_per_exposure_with_or_without_recording() {
        for record in [false, true] {
            let mut study = Study::new(Settings {
                record,
                alignment: AlignmentOrder::Site(3),
                ..Default::default()
            });
            for generation in [1, 2] {
                study.begin(generation);
                assert_eq!(study.alignment_order(), AlignmentOrder::Site(3));
                assert_eq!(study.alignment_order(), AlignmentOrder::Current);
                assert_eq!(study.alignment_order(), AlignmentOrder::Current);
            }
        }
    }

    fn start() -> Settings {
        Settings {
            record: true,
            ..Default::default()
        }
    }

    #[test]
    fn truncation_keeps_the_exact_prefix_and_never_reopens_it() {
        let mut frame = Frame::default();
        let event = || Evidence::Bound {
            rings: Rings::default(),
        };
        for _ in 0..Frame::MAX_EVENTS + 2 {
            frame.push(Account::default(), event());
        }
        assert_eq!(frame.events.len(), Frame::MAX_EVENTS);
        assert_eq!(frame.first_omitted, Some(Frame::MAX_EVENTS));
        assert_eq!(frame.omitted, 2);
        let mut bytes = Frame::default();
        let grid = SoftGrid::new(177, vec![0.; 177 * 177]).unwrap();
        let xy = vec![[-0., 0.]; grid.llr.len()];
        for _ in 0..4 {
            let sample = Sample::measured(&xy, &grid, SamplingSource::Adaptive, None)
                .with_taps(&grid.llr, &vec![-1; grid.llr.len()]);
            assert_ne!(sample.centers[0][0], sample.centers[0][1]);
            bytes.push(
                Account::default(),
                Evidence::Read {
                    channel: "test",
                    sample,
                },
            );
        }
        bytes.push(Account::default(), event());
        assert!(bytes.dynamic_bytes <= Frame::MAX_DYNAMIC);
        assert_eq!((bytes.first_omitted, bytes.omitted), (Some(2), 3));
        assert_eq!(bytes.events.len(), 2);
    }

    #[test]
    fn rejected_and_cancelled_inputs_do_not_inherit_an_exposure() {
        let mut reader = VisionEngine::with_study(LatticePolicy::Analytic, start());
        let cfg = DecodeConfig::realtime_42ms();
        let cancelled = AtomicBool::new(true);
        let px = [165; 96 * 96];
        let mut decode = |side, abort: bool| {
            let input = ImageView::gray8(&px, side, side).unwrap();
            let result = reader.decode_with_pool_trace_and_abort(
                input,
                &cfg,
                &FixedClock(0),
                &SequentialPool,
                &mut NullTraceSink,
                abort.then_some(&cancelled),
            );
            assert!(result.symbols.is_empty());
            let trace = reader.take_observations().unwrap();
            assert_eq!(reader.take_observations(), Some(Frame::default()));
            trace
        };
        let original = decode(96, false);
        assert_ne!(original.generation, 0);
        assert!(!original.end.unwrap().cancelled);
        assert_eq!(decode(5, false), Frame::default());
        let stopped = decode(96, true);
        assert_ne!(stopped.generation, original.generation);
        assert!(stopped.end.unwrap().cancelled);
        assert!(stopped.events.is_empty());
        assert!(!decode(96, false).end.unwrap().cancelled);
    }
}
