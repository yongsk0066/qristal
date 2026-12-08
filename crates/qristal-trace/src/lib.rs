#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod wire;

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

#[derive(Clone, Debug, PartialEq)]
pub struct ManifoldMeshTrace {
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

/// Zero-cost diagnostic trace sink trait.
///
/// When instantiated with [`NullTraceSink`], `is_enabled()` is a compile-time `false`
/// constant and every hook compiles down to zero machine instructions.
pub trait TraceSink {
    #[inline(always)]
    fn is_enabled(&self) -> bool {
        false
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

/// Compile-time no-op trace sink (`0.00ms` overhead, `0 B` heap allocation).
#[derive(Clone, Copy, Debug, Default)]
pub struct NullTraceSink;

impl TraceSink for NullTraceSink {}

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
