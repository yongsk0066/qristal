use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::sync::atomic::{AtomicBool, Ordering};

use qristal_codec::{encode_str, EcLevel, EncodeOptions, Version};
use qristal_hal::{BudgetPolicy, ImageView, NativeWorkStealingPool, PixelFormat, StdClock};
use qristal_trace::NullTraceSink;
use qristal_vision::{DecodeConfig, VisionEngine};

pub struct QristalEngine {
    inner: VisionEngine,
    clock: StdClock,
    pool: NativeWorkStealingPool,
    abort: AtomicBool,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct QristalPoint2f {
    pub x: f64,
    pub y: f64,
}

#[repr(C)]
pub struct QristalSymbol {
    pub text_utf8: *const c_char,
    pub raw_bytes: *const u8,
    pub raw_bytes_len: usize,
    pub version: u8,
    pub ec_level: u8,
    pub mask: u8,
    pub format_errors: u8,
    pub rs_errors_corrected: u32,
    pub corners: [QristalPoint2f; 4],
    pub channel: *const c_char,
}

struct OwnedFfiSymbol {
    _text: CString,
    _channel: CString,
    _raw_bytes: Box<[u8]>,
}

#[repr(C)]
pub struct QristalDecodeResult {
    pub symbols: *const QristalSymbol,
    pub symbol_count: usize,
    pub total_us: u64,
    pub hypothesis_evaluations: usize,
    _sym_vec: Vec<QristalSymbol>,
    _owned: Vec<OwnedFfiSymbol>,
}

#[repr(C)]
pub struct QristalEncodeResult {
    pub modules: *const u8,
    pub size: usize,
    pub version: u8,
    pub ec_level: u8,
    pub mask: u8,
    _owned_modules: Box<[u8]>,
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

#[no_mangle]
pub extern "C" fn qristal_engine_create() -> *mut QristalEngine {
    Box::into_raw(Box::new(QristalEngine {
        inner: VisionEngine::new(),
        clock: StdClock::new(),
        pool: NativeWorkStealingPool::default(),
        abort: AtomicBool::new(false),
    }))
}

/// Thread-safe cooperative cancellation signal for an in-flight `qristal_decode_image` call.
///
/// # Safety
/// `engine` must be a valid live `QristalEngine*` pointer or null.
#[no_mangle]
pub unsafe extern "C" fn qristal_engine_request_abort(engine: *mut QristalEngine) {
    if !engine.is_null() {
        unsafe { (*engine).abort.store(true, Ordering::Relaxed) };
    }
}

/// # Safety
/// `engine` must be a valid pointer returned by `qristal_engine_create` or null.
#[no_mangle]
pub unsafe extern "C" fn qristal_engine_destroy(engine: *mut QristalEngine) {
    if !engine.is_null() {
        drop(unsafe { Box::from_raw(engine) });
    }
}

/// # Safety
/// `engine` and `pixels` must be valid pointers for `row_stride * (height - 1) + width * bpp` bytes.
#[no_mangle]
pub unsafe extern "C" fn qristal_decode_image(
    engine: *mut QristalEngine,
    pixels: *const u8,
    width: usize,
    height: usize,
    row_stride: usize,
    format: u32,
    deadline_ms: u32,
    max_symbols: u32,
) -> *mut QristalDecodeResult {
    if engine.is_null() || pixels.is_null() || width == 0 || height == 0 {
        return std::ptr::null_mut();
    }
    let eng = unsafe { &mut *engine };
    let fmt = match format {
        0 => PixelFormat::Gray8,
        2 => PixelFormat::Bgra8,
        _ => PixelFormat::Rgba8,
    };
    let min_row = match width.checked_mul(fmt.bytes_per_pixel()) {
        Some(v) => v,
        None => return std::ptr::null_mut(),
    };
    let stride = if row_stride == 0 { min_row } else { row_stride };
    let Some(total_bytes) = stride
        .checked_mul(height.saturating_sub(1))
        .and_then(|v| v.checked_add(min_row))
    else {
        return std::ptr::null_mut();
    };
    let slice = unsafe { std::slice::from_raw_parts(pixels, total_bytes) };
    let Some(view) = ImageView::with_stride(slice, width, height, stride, fmt) else {
        return std::ptr::null_mut();
    };

    let max_syms = (max_symbols as usize).clamp(1, 256);
    let budget = BudgetPolicy::from_deadline_ms(u64::from(deadline_ms), max_syms);
    let cfg = DecodeConfig {
        budget,
        max_symbols: max_syms,
        allow_landmark_fast_path: true,
    };
    eng.abort.store(false, Ordering::Relaxed);
    let mut sink = NullTraceSink;
    let res = eng.inner.decode_with_pool_trace_and_abort(
        view,
        &cfg,
        &eng.clock,
        &eng.pool,
        &mut sink,
        Some(&eng.abort),
    );

    let mut sym_vec = Vec::with_capacity(res.symbols.len());
    let mut owned = Vec::with_capacity(res.symbols.len());
    for s in res.symbols {
        let c_text = CString::new(s.payload.text.replace('\0', "")).unwrap_or_default();
        let c_chan = CString::new(s.channel).unwrap_or_default();
        let raw_box = s.payload.raw_bytes.into_boxed_slice();
        sym_vec.push(QristalSymbol {
            text_utf8: c_text.as_ptr(),
            raw_bytes: raw_box.as_ptr(),
            raw_bytes_len: raw_box.len(),
            version: s.payload.version.0,
            ec_level: ec_index(s.payload.ec_level),
            mask: s.payload.mask,
            format_errors: s.payload.format_errors,
            rs_errors_corrected: s.payload.total_rs_errors_corrected as u32,
            corners: [
                QristalPoint2f {
                    x: s.corners[0].x,
                    y: s.corners[0].y,
                },
                QristalPoint2f {
                    x: s.corners[1].x,
                    y: s.corners[1].y,
                },
                QristalPoint2f {
                    x: s.corners[2].x,
                    y: s.corners[2].y,
                },
                QristalPoint2f {
                    x: s.corners[3].x,
                    y: s.corners[3].y,
                },
            ],
            channel: c_chan.as_ptr(),
        });
        owned.push(OwnedFfiSymbol {
            _text: c_text,
            _channel: c_chan,
            _raw_bytes: raw_box,
        });
    }

    let count = sym_vec.len();
    let ptr = if count > 0 {
        sym_vec.as_ptr()
    } else {
        std::ptr::null()
    };

    Box::into_raw(Box::new(QristalDecodeResult {
        symbols: ptr,
        symbol_count: count,
        total_us: res.timings.total_us,
        hypothesis_evaluations: res.hypothesis_evaluations,
        _sym_vec: sym_vec,
        _owned: owned,
    }))
}

/// # Safety
/// `result` must be a valid pointer returned by `qristal_decode_image` or null.
#[no_mangle]
pub unsafe extern "C" fn qristal_decode_result_free(result: *mut QristalDecodeResult) {
    if !result.is_null() {
        drop(unsafe { Box::from_raw(result) });
    }
}

/// # Safety
/// `text_utf8` must be a valid null-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn qristal_encode_utf8(
    text_utf8: *const c_char,
    ec_level: u32,
    version_or_zero: u8,
    mask_or_neg1: i8,
) -> *mut QristalEncodeResult {
    if text_utf8.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(s) = unsafe { CStr::from_ptr(text_utf8) }.to_str() else {
        return std::ptr::null_mut();
    };
    let ec = match ec_level {
        0 => EcLevel::L,
        2 => EcLevel::Q,
        3 => EcLevel::H,
        _ => EcLevel::M,
    };
    let opts = EncodeOptions {
        ec_level: ec,
        version: Version::new(version_or_zero),
        mask: if (0..=7).contains(&mask_or_neg1) {
            Some(mask_or_neg1 as u8)
        } else {
            None
        },
        emit_utf8_eci: false,
    };
    let Ok(enc) = encode_str(s, opts) else {
        return std::ptr::null_mut();
    };
    let boxed = enc.modules.into_boxed_slice();
    let ptr = boxed.as_ptr();
    Box::into_raw(Box::new(QristalEncodeResult {
        modules: ptr,
        size: enc.size,
        version: enc.version.0,
        ec_level: ec_index(enc.ec_level),
        mask: enc.mask,
        _owned_modules: boxed,
    }))
}

/// # Safety
/// `result` must be a valid pointer returned by `qristal_encode_utf8` or null.
#[no_mangle]
pub unsafe extern "C" fn qristal_encode_result_free(result: *mut QristalEncodeResult) {
    if !result.is_null() {
        drop(unsafe { Box::from_raw(result) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_abi_encode_and_decode_round_trip() {
        let c_msg = CString::new("C-ABI-QRISTAL-HELLO-2026").unwrap();
        let enc_ptr = unsafe { qristal_encode_utf8(c_msg.as_ptr(), 1, 0, -1) };
        assert!(!enc_ptr.is_null());
        let enc = unsafe { &*enc_ptr };
        let mods = unsafe { std::slice::from_raw_parts(enc.modules, enc.size * enc.size) };

        let pitch = 5usize;
        let qz = 4usize;
        let side = (enc.size + qz * 2) * pitch;
        let mut gray = vec![240u8; side * side];
        for r in 0..enc.size {
            for c in 0..enc.size {
                if mods[r * enc.size + c] == 1 {
                    for dy in 0..pitch {
                        for dx in 0..pitch {
                            gray[((qz + r) * pitch + dy) * side + ((qz + c) * pitch + dx)] = 15;
                        }
                    }
                }
            }
        }
        unsafe { qristal_encode_result_free(enc_ptr) };

        let eng = qristal_engine_create();
        let res_ptr = unsafe { qristal_decode_image(eng, gray.as_ptr(), side, side, 0, 0, 0, 1) };
        assert!(!res_ptr.is_null());
        let res = unsafe { &*res_ptr };
        assert_eq!(res.symbol_count, 1);
        let sym0 = unsafe { &*res.symbols };
        let text = unsafe { CStr::from_ptr(sym0.text_utf8) }.to_str().unwrap();
        assert_eq!(text, "C-ABI-QRISTAL-HELLO-2026");

        unsafe {
            qristal_decode_result_free(res_ptr);
            qristal_engine_destroy(eng);
        }
    }
}
