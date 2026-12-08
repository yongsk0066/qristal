use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

use qristal_codec::{encode_bytes, encode_str, EcLevel, EncodeOptions, EncodedQr, Version};
#[cfg(target_arch = "wasm32")]
use qristal_hal::MonotonicClock;
#[cfg(not(target_arch = "wasm32"))]
use qristal_hal::StdClock;
use qristal_hal::{BudgetPolicy, ImageView, SequentialPool};
use qristal_trace::{
    DecodeTraceSnapshot, NullTraceSink, RecordingTraceSink, RsBlockTrace, SegmentTrace,
};
use qristal_vision::{DecodeConfig, VisionDecodeResult, VisionEngine};

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "qristal_env")]
extern "C" {
    fn qristal_host_now_us() -> f64;
}

#[cfg(target_arch = "wasm32")]
struct WasmHostClock;

#[cfg(target_arch = "wasm32")]
impl MonotonicClock for WasmHostClock {
    #[inline]
    fn now_us(&self) -> u64 {
        // SAFETY: host import provided by `@qristal/web` returning `performance.now() * 1000`.
        unsafe { qristal_host_now_us() as u64 }
    }
}

struct WasmArena {
    engine: VisionEngine,
    rgba_buf: Vec<u8>,
    gray_buf: Vec<u8>,
    input_buf: Vec<u8>,
    result_buf: Vec<u8>,
    frame_w: usize,
    frame_h: usize,
    is_gray_input: bool,
}

impl Default for WasmArena {
    fn default() -> Self {
        Self {
            engine: VisionEngine::new(),
            rgba_buf: Vec::new(),
            gray_buf: Vec::new(),
            input_buf: Vec::new(),
            result_buf: Vec::with_capacity(64 * 1024),
            frame_w: 0,
            frame_h: 0,
            is_gray_input: false,
        }
    }
}

thread_local! {
    static ARENA: RefCell<WasmArena> = RefCell::new(WasmArena::default());
}

#[inline]
fn ec_index(ec: EcLevel) -> u8 {
    match ec {
        EcLevel::L => 0,
        EcLevel::M => 1,
        EcLevel::Q => 2,
        EcLevel::H => 3,
    }
}

#[inline]
fn ec_from_u32(v: u32) -> EcLevel {
    match v {
        0 => EcLevel::L,
        2 => EcLevel::Q,
        3 => EcLevel::H,
        _ => EcLevel::M,
    }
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

pub fn serialize_decode_wire(
    out: &mut Vec<u8>,
    res: &VisionDecodeResult,
    trace_opt: Option<&DecodeTraceSnapshot>,
) {
    let mut w = WireWriter::new(out);
    w.buf.extend_from_slice(b"QRS1");
    w.u32(res.symbols.len() as u32);
    w.u32(res.hypothesis_evaluations as u32);
    w.f64(res.timings.condition_us as f64);
    w.f64(res.timings.finder_us as f64);
    w.f64(res.timings.manifold_us as f64);
    w.f64(res.timings.warp_us as f64);
    w.f64(res.timings.sample_us as f64);
    w.f64(res.timings.decode_us as f64);
    w.f64(res.timings.total_us as f64);
    w.u8(u8::from(trace_opt.is_some()));
    w.u8(0);
    w.u8(0);
    w.u8(0);

    for sym in &res.symbols {
        let p = &sym.payload;
        w.u8(p.version.0);
        w.u8(ec_index(p.ec_level));
        w.u8(p.mask);
        w.u8(p.format_errors);
        w.u32(p.total_rs_errors_corrected as u32);
        w.u8(u8::from(p.fnc1_first_position));
        match p.structured_append {
            Some(sa) => {
                w.u8(1);
                w.u8(sa.symbol_index);
                w.u8(sa.total_symbols);
                w.u8(sa.parity);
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
        w.str(&p.text);
        w.bytes(&p.raw_bytes);
        w.bytes(&p.data_codewords);
        w.str(p.fnc1_second_indicator.as_deref().unwrap_or(""));
        w.rs_blocks(&p.rs_blocks);
        w.segments(&p.segments);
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
    }
}

pub fn serialize_encode_wire(out: &mut Vec<u8>, enc: &EncodedQr) {
    let mut w = WireWriter::new(out);
    w.buf.extend_from_slice(b"QRE1");
    w.u8(enc.version.0);
    w.u8(ec_index(enc.ec_level));
    w.u8(enc.mask);
    w.u8(0);
    w.u32(enc.size as u32);
    w.bytes(&enc.modules);
    w.u32(enc.penalty_score);
}

// ==================== ZERO-BLOAT RESIDENT WASM EXPORTS (1 CALL PER FRAME!) ====================

#[no_mangle]
pub extern "C" fn qristal_prepare_rgba(width: usize, height: usize) -> *mut u8 {
    ARENA.with_borrow_mut(|a| {
        let bytes = width.saturating_mul(height).saturating_mul(4);
        if bytes == 0 || width > 8192 || height > 8192 {
            return std::ptr::null_mut();
        }
        a.frame_w = width;
        a.frame_h = height;
        a.is_gray_input = false;
        a.rgba_buf.resize(bytes, 0);
        a.rgba_buf.as_mut_ptr()
    })
}

#[no_mangle]
pub extern "C" fn qristal_prepare_gray(width: usize, height: usize) -> *mut u8 {
    ARENA.with_borrow_mut(|a| {
        let bytes = width.saturating_mul(height);
        if bytes == 0 || width > 8192 || height > 8192 {
            return std::ptr::null_mut();
        }
        a.frame_w = width;
        a.frame_h = height;
        a.is_gray_input = true;
        a.gray_buf.resize(bytes, 0);
        a.gray_buf.as_mut_ptr()
    })
}

/// Executes the complete Stage I..V vision + codec pipeline in ONE Wasm call!
///
/// - `deadline_ms == 0`: exhaustive offline mode
/// - `deadline_ms > 0`: sub-millisecond preempted realtime budget (`e.g. 42` for `42ms` camera budget)
/// - `max_symbols`: `1` for single-symbol fast path, `64..128` for dense multi-QR scenes
/// - `with_trace`: `0` for `NullTraceSink` (`0.00ms` overhead), `1` for full `DecodeTraceSnapshot`
///
/// Returns byte length of serialized `QRS1` wire buffer at `qristal_result_ptr()`.
static WASM_ABORT: AtomicBool = AtomicBool::new(false);

/// Cooperatively preempts any in-flight `qristal_decode` call at the next sub-millisecond rung checkpoint.
#[no_mangle]
pub extern "C" fn qristal_request_abort() {
    WASM_ABORT.store(true, Ordering::Relaxed);
}

#[no_mangle]
pub extern "C" fn qristal_decode(deadline_ms: u32, max_symbols: u32, with_trace: u32) -> usize {
    WASM_ABORT.store(false, Ordering::Relaxed);
    ARENA.with_borrow_mut(|a| {
        let (w, h) = (a.frame_w, a.frame_h);
        let view_opt = if a.is_gray_input {
            ImageView::gray8(&a.gray_buf, w, h)
        } else {
            ImageView::rgba8(&a.rgba_buf, w, h)
        };
        let Some(view) = view_opt else {
            a.result_buf.clear();
            return 0;
        };

        let max_syms = (max_symbols as usize).clamp(1, 256);
        let budget = BudgetPolicy::from_deadline_ms(u64::from(deadline_ms), max_syms);
        let cfg = DecodeConfig {
            budget,
            max_symbols: max_syms,
            allow_landmark_fast_path: true,
        };

        #[cfg(target_arch = "wasm32")]
        let clock = WasmHostClock;
        #[cfg(not(target_arch = "wasm32"))]
        let clock = StdClock::new();
        let pool = SequentialPool;

        if with_trace != 0 {
            let mut sink = RecordingTraceSink::new();
            let res = a.engine.decode_with_pool_trace_and_abort(
                view,
                &cfg,
                &clock,
                &pool,
                &mut sink,
                Some(&WASM_ABORT),
            );
            let snap = sink.into_snapshot();
            serialize_decode_wire(&mut a.result_buf, &res, Some(&snap));
        } else {
            let mut sink = NullTraceSink;
            let res = a.engine.decode_with_pool_trace_and_abort(
                view,
                &cfg,
                &clock,
                &pool,
                &mut sink,
                Some(&WASM_ABORT),
            );
            serialize_decode_wire(&mut a.result_buf, &res, None);
        }
        a.result_buf.len()
    })
}

#[no_mangle]
pub extern "C" fn qristal_prepare_input(len: usize) -> *mut u8 {
    ARENA.with_borrow_mut(|a| {
        if len > 16_384 {
            return std::ptr::null_mut();
        }
        a.input_buf.resize(len, 0);
        a.input_buf.as_mut_ptr()
    })
}

/// Encodes payload in `input_buf[..len]` into a QR matrix serialized as `QRE1` in `result_buf`.
///
/// - `is_raw_bytes`: `0` = UTF-8 text (auto Numeric/Alphanumeric/Byte segmentation), `1` = raw 8-bit byte mode
/// - `ec_level`: `0 = L, 1 = M, 2 = Q, 3 = H`
/// - `version`: `0` = automatic minimal version, `1..=40` = explicit version
/// - `mask`: `-1` = automatic ISO penalty optimization, `0..=7` = explicit mask
#[no_mangle]
pub extern "C" fn qristal_encode(
    len: usize,
    is_raw_bytes: u32,
    ec_level: u32,
    version: u32,
    mask: i32,
    emit_utf8_eci: u32,
) -> usize {
    ARENA.with_borrow_mut(|a| {
        if len > a.input_buf.len() {
            a.result_buf.clear();
            return 0;
        }
        let opts = EncodeOptions {
            ec_level: ec_from_u32(ec_level),
            version: if (1..=40).contains(&version) {
                Version::new(version as u8)
            } else {
                None
            },
            mask: if (0..=7).contains(&mask) {
                Some(mask as u8)
            } else {
                None
            },
            emit_utf8_eci: emit_utf8_eci != 0,
        };

        let enc_res = if is_raw_bytes != 0 {
            encode_bytes(&a.input_buf[..len], opts)
        } else {
            match std::str::from_utf8(&a.input_buf[..len]) {
                Ok(s) => encode_str(s, opts),
                Err(_) => encode_bytes(&a.input_buf[..len], opts),
            }
        };

        match enc_res {
            Ok(enc) => {
                serialize_encode_wire(&mut a.result_buf, &enc);
                a.result_buf.len()
            }
            Err(_) => {
                a.result_buf.clear();
                0
            }
        }
    })
}

#[no_mangle]
pub extern "C" fn qristal_result_ptr() -> *const u8 {
    ARENA.with_borrow(|a| a.result_buf.as_ptr())
}

#[no_mangle]
pub extern "C" fn qristal_result_len() -> usize {
    ARENA.with_borrow(|a| a.result_buf.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_single_call_encode_and_decode_wire_round_trip() {
        let msg = b"QRISTAL-WASM-WIRE-TEST-2026";
        let in_ptr = qristal_prepare_input(msg.len());
        assert!(!in_ptr.is_null());
        unsafe {
            std::ptr::copy_nonoverlapping(msg.as_ptr(), in_ptr, msg.len());
        }
        let enc_len = qristal_encode(msg.len(), 0, 1, 0, -1, 0);
        assert!(enc_len > 16);
        let enc_bytes =
            unsafe { std::slice::from_raw_parts(qristal_result_ptr(), qristal_result_len()) }
                .to_vec();
        assert_eq!(&enc_bytes[..4], b"QRE1");
        let qr_size = u32::from_le_bytes(enc_bytes[8..12].try_into().unwrap()) as usize;
        let mod_len = u32::from_le_bytes(enc_bytes[12..16].try_into().unwrap()) as usize;
        assert_eq!(mod_len, qr_size * qr_size);
        let mods = &enc_bytes[16..16 + mod_len];

        let pitch = 5usize;
        let qz = 4usize;
        let side = (qr_size + qz * 2) * pitch;
        let g_ptr = qristal_prepare_gray(side, side);
        let canvas = unsafe { std::slice::from_raw_parts_mut(g_ptr, side * side) };
        canvas.fill(242);
        for r in 0..qr_size {
            for c in 0..qr_size {
                if mods[r * qr_size + c] == 1 {
                    for dy in 0..pitch {
                        for dx in 0..pitch {
                            canvas[((qz + r) * pitch + dy) * side + ((qz + c) * pitch + dx)] = 16;
                        }
                    }
                }
            }
        }

        let dec_len = qristal_decode(0, 1, 1);
        assert!(dec_len > 64);
        let dec_wire =
            unsafe { std::slice::from_raw_parts(qristal_result_ptr(), qristal_result_len()) };
        assert_eq!(&dec_wire[..4], b"QRS1");
        let sym_count = u32::from_le_bytes(dec_wire[4..8].try_into().unwrap());
        assert_eq!(sym_count, 1);
    }
}
