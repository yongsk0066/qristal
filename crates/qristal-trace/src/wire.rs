//! Canonical zero-dependency `#![no_std] + alloc` binary wire serializer (`QRS1` decode / `QRE1` encode).
//!
//! Shared identically across WebAssembly (`qristal-wasm` -> `@qristal/web`), Android JNI (`qristal-ffi` ->
//! `dev.qristal:qristal-android`), and C99 FFI hosts so every platform decodes the exact same compact
//! little-endian byte stream with zero JNI reflection and zero schema drift.

mod recovery;
pub use recovery::serialize_recovery_wire;

use alloc::vec::Vec;

use crate::{DecodeTraceSnapshot, Point2f, RsBlockTrace, SearchStatus, SegmentTrace, TimingsUs};

/// Borrowed view of one decoded QR symbol for zero-copy `QRS1` wire serialization.
pub struct WireSymbolView<'a> {
    pub version: u8,
    pub ec_level_code: u8,
    pub mask: u8,
    pub format_errors: u8,
    pub rs_errors_corrected: u32,
    pub fnc1_first_position: bool,
    pub structured_append: Option<(u8, u8, u8)>,
    pub corners: [Point2f; 4],
    pub channel: &'a str,
    pub text: &'a str,
    pub raw_bytes: &'a [u8],
    pub data_codewords: &'a [u8],
    pub fnc1_second_indicator: &'a str,
    pub rs_blocks: &'a [RsBlockTrace],
    pub segments: &'a [SegmentTrace],
}

/// Borrowed view of an encoded QR matrix for `QRE1` wire serialization.
pub struct WireEncodeView<'a> {
    pub version: u8,
    pub ec_level_code: u8,
    pub mask: u8,
    pub size: usize,
    pub modules: &'a [u8],
    pub penalty_score: u32,
}

struct WireWriter<'a> {
    buf: &'a mut Vec<u8>,
}

impl<'a> WireWriter<'a> {
    #[inline]
    fn new(buf: &'a mut Vec<u8>) -> Self {
        buf.clear();
        Self { buf }
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn bytes(&mut self, s: &[u8]) {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s);
    }

    #[inline]
    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    #[inline]
    fn f32_slice(&mut self, s: &[f32]) {
        self.u32(s.len() as u32);
        self.buf.reserve(s.len() * 4);
        for &v in s {
            self.f32(v);
        }
    }

    fn rs_blocks(&mut self, blocks: &[RsBlockTrace]) {
        self.u32(blocks.len() as u32);
        for b in blocks {
            self.u32(b.block_index as u32);
            self.u32(b.total_codewords as u32);
            self.u32(b.data_codewords as u32);
            self.u32(b.ec_codewords as u32);
            self.u32(b.corrected_errors as u32);
            self.u8(u8::from(b.success));
            self.str(b.method);
        }
    }

    fn segments(&mut self, segs: &[SegmentTrace]) {
        self.u32(segs.len() as u32);
        for s in segs {
            self.str(s.mode);
            self.u32(s.character_count as u32);
            self.u32(s.bit_offset as u32);
            self.u32(s.bit_length as u32);
            match s.eci_designator {
                Some(eci) => {
                    self.u8(1);
                    self.u32(eci);
                }
                None => {
                    self.u8(0);
                    self.u32(0);
                }
            }
            self.str(s.resolved_charset.as_deref().unwrap_or(""));
            self.bytes(&s.raw_bytes);
            self.str(&s.text);
        }
    }
}

/// Serializes decoded symbols, timings, and optional `DecodeTraceSnapshot` into canonical `QRS1` format.
pub fn serialize_decode_wire(
    out: &mut Vec<u8>,
    symbols: &[WireSymbolView<'_>],
    hypothesis_evaluations: usize,
    timings: &TimingsUs,
    trace_opt: Option<&DecodeTraceSnapshot>,
) {
    serialize_decode_wire_with_status(
        out,
        symbols,
        hypothesis_evaluations,
        timings,
        trace_opt,
        SearchStatus::Complete,
    );
}

pub fn serialize_decode_wire_with_status(
    out: &mut Vec<u8>,
    symbols: &[WireSymbolView<'_>],
    hypothesis_evaluations: usize,
    timings: &TimingsUs,
    trace_opt: Option<&DecodeTraceSnapshot>,
    status: SearchStatus,
) {
    let mut w = WireWriter::new(out);
    w.buf.extend_from_slice(b"QRS1");
    w.u32(symbols.len() as u32);
    w.u32(hypothesis_evaluations as u32);
    w.f64(timings.condition_us as f64);
    w.f64(timings.finder_us as f64);
    w.f64(timings.manifold_us as f64);
    w.f64(timings.warp_us as f64);
    w.f64(timings.sample_us as f64);
    w.f64(timings.decode_us as f64);
    w.f64(timings.total_us as f64);
    w.u8(u8::from(trace_opt.is_some()));
    w.u8(status as u8);
    // Formerly reserved. Revision 0 cannot establish raster provenance.
    w.u8(1);
    w.u8(trace_opt
        .and_then(|s| s.manifold.as_ref())
        .map_or(0, |m| (m.sampling as u8) | (u8::from(m.transposed) << 7)));

    for sym in symbols {
        w.u8(sym.version);
        w.u8(sym.ec_level_code);
        w.u8(sym.mask);
        w.u8(sym.format_errors);
        w.u32(sym.rs_errors_corrected);
        w.u8(u8::from(sym.fnc1_first_position));
        match sym.structured_append {
            Some((sa_idx, sa_tot, sa_par)) => {
                w.u8(1);
                w.u8(sa_idx);
                w.u8(sa_tot);
                w.u8(sa_par);
            }
            None => {
                w.u8(0);
                w.u8(0);
                w.u8(0);
                w.u8(0);
            }
        }
        for pt in &sym.corners {
            w.f64(pt.x);
            w.f64(pt.y);
        }
        w.str(sym.channel);
        w.str(sym.text);
        w.bytes(sym.raw_bytes);
        w.bytes(sym.data_codewords);
        w.str(sym.fnc1_second_indicator);
        w.rs_blocks(sym.rs_blocks);
        w.segments(sym.segments);
    }

    if let Some(snap) = trace_opt {
        match &snap.conditioned {
            Some(c) => {
                w.u8(1);
                w.u32(c.width as u32);
                w.u32(c.height as u32);
                w.u8(c.min_luma);
                w.u8(c.max_luma);
                w.u8(u8::from(c.is_structured_candidate));
                w.f64(c.mean_luma);
                w.f64(c.shadow_gradient);
                w.f64(c.anisotropy);
                for &bin_cnt in &c.histogram {
                    w.u32(bin_cnt);
                }
                w.bytes(&c.grayscale);
                w.bytes(&c.binary);
                w.f32_slice(&c.threshold);
            }
            None => w.u8(0),
        }

        w.str(snap.winning_channel);
        w.u32(snap.finders.len() as u32);
        for f in &snap.finders {
            w.f64(f.center.x);
            w.f64(f.center.y);
            w.f64(f.size);
            w.f64(f.score);
            w.u8(f.polarity);
            w.u32(f.corners.len() as u32);
            for c in &f.corners {
                w.f64(c.x);
                w.f64(c.y);
            }
        }

        match &snap.manifold {
            Some(m) => {
                w.u8(1);
                w.u8(m.version);
                w.u32(m.qr_size as u32);
                w.u32(m.output_size as u32);
                w.f64(m.content_offset);
                w.f64(m.module_pitch);
                for &h in &m.homography {
                    w.f64(h);
                }
                w.f64(m.k1);
                w.f64(m.cyl_kappa);
                w.u32(m.grid_n as u32);
                w.f32_slice(&m.control_coords);
                for pt in &m.corners {
                    w.f64(pt.x);
                    w.f64(pt.y);
                }
                match (m.alignment_source, m.alignment_rectified) {
                    (Some(asrc), Some(arect)) => {
                        w.u8(1);
                        w.f64(asrc.x);
                        w.f64(asrc.y);
                        w.f64(arect.x);
                        w.f64(arect.y);
                    }
                    _ => w.u8(0),
                }
            }
            None => w.u8(0),
        }

        w.u32(snap.rectified_size as u32);
        w.bytes(&snap.rectified_gray);
        w.u32(snap.qr_size as u32);
        w.f32_slice(&snap.soft_llr);
        let tri_u8: Vec<u8> = snap.tri_state.iter().map(|&v| v as u8).collect();
        w.bytes(&tri_u8);
        w.bytes(&snap.unmasked_bits);
        match (snap.format_ec_level, snap.format_mask, snap.format_errors) {
            (Some(ec), Some(mk), Some(fe)) => {
                w.u8(1);
                w.u8(ec);
                w.u8(mk);
                w.u8(fe);
            }
            _ => {
                w.u8(0);
                w.u8(0);
                w.u8(0);
                w.u8(0);
            }
        }
        match snap.version_decoded {
            Some(vd) => {
                w.u8(1);
                w.u8(vd);
            }
            None => {
                w.u8(0);
                w.u8(0);
            }
        }
        w.rs_blocks(&snap.rs_blocks);
        w.segments(&snap.segments);
        if let Some(mesh) = &snap.manifold {
            if !mesh.module_centers.is_empty() {
                w.buf.extend_from_slice(b"QSM1");
                w.f32_slice(&mesh.module_centers);
                w.u8(u8::from(mesh.chart.is_some()));
                if let Some(chart) = &mesh.chart {
                    for v in [
                        chart.cycle_rank,
                        chart.geometry_dof,
                        chart.observation_rank,
                        chart.key_bits,
                        chart.retained_joins,
                        chart.verified_joins,
                    ] {
                        w.u32(v as u32);
                    }
                    w.u8(u8::from(chart.coupled_fit));
                    w.u32(chart.shifts.len() as u32);
                    for [u, v] in &chart.shifts {
                        w.u8(*u as u8);
                        w.u8(*v as u8);
                    }
                }
            }
        }
    }
}

/// Serializes an encoded QR matrix into canonical `QRE1` binary wire format.
pub fn serialize_encode_wire(out: &mut Vec<u8>, enc: &WireEncodeView<'_>) {
    let mut w = WireWriter::new(out);
    w.buf.extend_from_slice(b"QRE1");
    w.u8(enc.version);
    w.u8(enc.ec_level_code);
    w.u8(enc.mask);
    w.u8(0);
    w.u32(enc.size as u32);
    w.bytes(enc.modules);
    w.u32(enc.penalty_score);
}
