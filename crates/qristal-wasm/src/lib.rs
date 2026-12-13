use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

use qristal_codec::{encode_bytes, encode_str, EcLevel, EncodeOptions, EncodedQr, Version};
#[cfg(target_arch = "wasm32")]
use qristal_hal::MonotonicClock;
#[cfg(not(target_arch = "wasm32"))]
use qristal_hal::StdClock;
use qristal_hal::{BudgetPolicy, ImageView, SequentialPool};
use qristal_trace::wire::{
    serialize_decode_wire_with_status as trace_serialize_decode_wire,
    serialize_encode_wire as trace_serialize_encode_wire, WireEncodeView, WireSymbolView,
};
use qristal_trace::{DecodeTraceSnapshot, NullTraceSink, RecordingTraceSink};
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

/// Reports the policy actually compiled into this module. Older modules
/// do not have this export. It does not change the decode wire format.
#[no_mangle]
pub extern "C" fn qristal_observation_policy() -> u32 {
    u32::from(cfg!(feature = "adaptive-lattice"))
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
            #[cfg(not(feature = "adaptive-lattice"))]
            engine: VisionEngine::new(),
            #[cfg(feature = "adaptive-lattice")]
            engine: VisionEngine::with_lattice_policy(qristal_vision::LatticePolicy::Adaptive),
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

pub fn serialize_decode_wire(
    out: &mut Vec<u8>,
    res: &VisionDecodeResult,
    trace_opt: Option<&DecodeTraceSnapshot>,
) {
    let views: Vec<WireSymbolView<'_>> = res
        .symbols
        .iter()
        .map(|sym| {
            let p = &sym.payload;
            WireSymbolView {
                version: p.version.0,
                ec_level_code: ec_index(p.ec_level),
                mask: p.mask,
                format_errors: p.format_errors,
                rs_errors_corrected: p.total_rs_errors_corrected as u32,
                fnc1_first_position: p.fnc1_first_position,
                structured_append: p
                    .structured_append
                    .map(|sa| (sa.symbol_index, sa.total_symbols, sa.parity)),
                corners: sym.corners,
                channel: sym.channel,
                text: &p.text,
                raw_bytes: &p.raw_bytes,
                data_codewords: &p.data_codewords,
                fnc1_second_indicator: p.fnc1_second_indicator.as_deref().unwrap_or(""),
                rs_blocks: &p.rs_blocks,
                segments: &p.segments,
            }
        })
        .collect();
    trace_serialize_decode_wire(
        out,
        &views,
        res.hypothesis_evaluations,
        &res.timings,
        trace_opt,
        res.status,
    );
}

pub fn serialize_encode_wire(out: &mut Vec<u8>, enc: &EncodedQr) {
    let view = WireEncodeView {
        version: enc.version.0,
        ec_level_code: ec_index(enc.ec_level),
        mask: enc.mask,
        size: enc.size,
        modules: &enc.modules,
        penalty_score: enc.penalty_score,
    };
    trace_serialize_encode_wire(out, &view);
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

static WASM_ABORT: AtomicBool = AtomicBool::new(false);

/// Signal cancellation at a cooperative checkpoint. A new decode clears the flag.
#[no_mangle]
pub extern "C" fn qristal_request_abort() {
    WASM_ABORT.store(true, Ordering::Relaxed);
}

/// Decode a prepared frame and return the QRS1 length at `qristal_result_ptr()`.
///
/// A zero deadline selects bounded offline search. Positive deadlines are
/// cooperative targets in milliseconds. The symbol limit is clamped to
/// 1..=256. A nonzero trace flag requests a full diagnostic snapshot.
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
