use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::sync::atomic::{AtomicBool, Ordering};

use qristal_codec::{encode_bytes, encode_str, EcLevel, EncodeOptions, Version};
use qristal_hal::{
    extract_luma_planar_strided, BudgetPolicy, ImageView, NativeWorkStealingPool, PixelFormat,
    StdClock,
};
use qristal_trace::wire::{
    serialize_decode_wire, serialize_encode_wire, WireEncodeView, WireSymbolView,
};
use qristal_trace::{NullTraceSink, RecordingTraceSink};
use qristal_vision::{DecodeConfig, VisionEngine};

pub struct QristalEngine {
    inner: VisionEngine,
    clock: StdClock,
    pool: NativeWorkStealingPool,
    abort: AtomicBool,
    wire_buf: Vec<u8>,
    planar_scratch: Vec<u8>,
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
        wire_buf: Vec::with_capacity(64 * 1024),
        planar_scratch: Vec::new(),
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

/// Zero-copy strided planar decode writing canonical `QRS1` binary wire bytes (used by Android JNI
/// CameraX `YUV_420_888` `Y` plane, `AndroidBitmap_lockPixels`, and high-throughput FFI hosts).
///
/// # Safety
/// `engine` and `plane_ptr` must be valid for `row_stride * (height - 1) + ((width - 1) * pixel_stride + bpp)` bytes.
/// If `out_wire_buf` is non-null, it must be valid for `out_wire_cap` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn qristal_decode_planar_wire(
    engine: *mut QristalEngine,
    plane_ptr: *const u8,
    width: usize,
    height: usize,
    row_stride: usize,
    pixel_stride: usize,
    format: u32,
    deadline_ms: u32,
    max_symbols: u32,
    with_trace: u8,
    out_wire_buf: *mut u8,
    out_wire_cap: usize,
) -> usize {
    if engine.is_null() || plane_ptr.is_null() || width == 0 || height == 0 {
        return 0;
    }
    let eng = unsafe { &mut *engine };
    eng.wire_buf.clear();

    let fmt = match format {
        0 => PixelFormat::Gray8,
        2 => PixelFormat::Bgra8,
        _ => PixelFormat::Rgba8,
    };
    let p_stride = if pixel_stride == 0 {
        fmt.bytes_per_pixel()
    } else {
        pixel_stride
    };

    let view = if fmt == PixelFormat::Gray8 && p_stride > 1 {
        let Some(min_row_span) = (width - 1)
            .checked_mul(p_stride)
            .and_then(|v| v.checked_add(1))
        else {
            return 0;
        };
        let r_stride = if row_stride == 0 {
            min_row_span
        } else {
            row_stride
        };
        let Some(total_bytes) = r_stride
            .checked_mul(height - 1)
            .and_then(|v| v.checked_add(min_row_span))
        else {
            return 0;
        };
        let src_slice = unsafe { std::slice::from_raw_parts(plane_ptr, total_bytes) };
        let Some(pixels) = width.checked_mul(height) else {
            return 0;
        };
        eng.planar_scratch.resize(pixels, 0);
        let mut hist = [0u32; 256];
        if !extract_luma_planar_strided(
            src_slice,
            width,
            height,
            r_stride,
            p_stride,
            &mut eng.planar_scratch,
            &mut hist,
        ) {
            return 0;
        }
        let Some(v) = ImageView::gray8(&eng.planar_scratch, width, height) else {
            return 0;
        };
        v
    } else {
        let Some(min_row) = width.checked_mul(fmt.bytes_per_pixel()) else {
            return 0;
        };
        let r_stride = if row_stride == 0 { min_row } else { row_stride };
        let Some(total_bytes) = r_stride
            .checked_mul(height - 1)
            .and_then(|v| v.checked_add(min_row))
        else {
            return 0;
        };
        let slice = unsafe { std::slice::from_raw_parts(plane_ptr, total_bytes) };
        let Some(v) = ImageView::with_stride(slice, width, height, r_stride, fmt) else {
            return 0;
        };
        v
    };

    let max_syms = (max_symbols as usize).clamp(1, 256);
    let budget = BudgetPolicy::from_deadline_ms(u64::from(deadline_ms), max_syms);
    let cfg = DecodeConfig {
        budget,
        max_symbols: max_syms,
        allow_landmark_fast_path: true,
    };
    eng.abort.store(false, Ordering::Relaxed);

    let (res, snap_opt) = if with_trace != 0 {
        let mut sink = RecordingTraceSink::new();
        let r = eng.inner.decode_with_pool_trace_and_abort(
            view,
            &cfg,
            &eng.clock,
            &eng.pool,
            &mut sink,
            Some(&eng.abort),
        );
        (r, Some(sink.into_snapshot()))
    } else {
        let mut sink = NullTraceSink;
        let r = eng.inner.decode_with_pool_trace_and_abort(
            view,
            &cfg,
            &eng.clock,
            &eng.pool,
            &mut sink,
            Some(&eng.abort),
        );
        (r, None)
    };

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

    serialize_decode_wire(
        &mut eng.wire_buf,
        &views,
        res.hypothesis_evaluations,
        &res.timings,
        snap_opt.as_ref(),
    );

    let len = eng.wire_buf.len();
    if !out_wire_buf.is_null() && out_wire_cap >= len {
        unsafe {
            std::ptr::copy_nonoverlapping(eng.wire_buf.as_ptr(), out_wire_buf, len);
        }
    }
    len
}

/// Encodes UTF-8 text or raw bytes into canonical `QRE1` binary wire bytes.
///
/// # Safety
/// `engine` must be a live `QristalEngine*`. `input_ptr` must be valid for `input_len` bytes when `input_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn qristal_encode_wire(
    engine: *mut QristalEngine,
    input_ptr: *const u8,
    input_len: usize,
    is_raw_bytes: u8,
    ec_level: u32,
    version_or_zero: u8,
    mask_or_neg1: i8,
    emit_utf8_eci: u8,
    out_wire_buf: *mut u8,
    out_wire_cap: usize,
) -> usize {
    if engine.is_null() || (input_len > 0 && input_ptr.is_null()) {
        return 0;
    }
    let eng = unsafe { &mut *engine };
    eng.wire_buf.clear();
    let payload = if input_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(input_ptr, input_len) }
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
        emit_utf8_eci: emit_utf8_eci != 0,
    };
    let enc_res = if is_raw_bytes != 0 {
        encode_bytes(payload, opts)
    } else {
        match std::str::from_utf8(payload) {
            Ok(s) => encode_str(s, opts),
            Err(_) => encode_bytes(payload, opts),
        }
    };
    let Ok(enc) = enc_res else {
        return 0;
    };
    let view = WireEncodeView {
        version: enc.version.0,
        ec_level_code: ec_index(enc.ec_level),
        mask: enc.mask,
        size: enc.size,
        modules: &enc.modules,
        penalty_score: enc.penalty_score,
    };
    serialize_encode_wire(&mut eng.wire_buf, &view);
    let len = eng.wire_buf.len();
    if !out_wire_buf.is_null() && out_wire_cap >= len {
        unsafe {
            std::ptr::copy_nonoverlapping(eng.wire_buf.as_ptr(), out_wire_buf, len);
        }
    }
    len
}

/// # Safety
/// `engine` must be a valid `QristalEngine*` or null.
#[no_mangle]
pub unsafe extern "C" fn qristal_engine_wire_ptr(engine: *const QristalEngine) -> *const u8 {
    if engine.is_null() {
        std::ptr::null()
    } else {
        unsafe { (*engine).wire_buf.as_ptr() }
    }
}

/// # Safety
/// `engine` must be a valid `QristalEngine*` or null.
#[no_mangle]
pub unsafe extern "C" fn qristal_engine_wire_len(engine: *const QristalEngine) -> usize {
    if engine.is_null() {
        0
    } else {
        unsafe { (*engine).wire_buf.len() }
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

    #[test]
    fn planar_strided_wire_decodes_camerax_pixel_stride_2_yuv_plane() {
        let eng = qristal_engine_create();
        let msg = "ANDROID-CAMERAX-YUV420-ZERO-COPY-2026";
        let mut enc_wire = vec![0u8; 4096];
        let enc_len = unsafe {
            qristal_encode_wire(
                eng,
                msg.as_ptr(),
                msg.len(),
                0,
                2,
                0,
                -1,
                0,
                enc_wire.as_mut_ptr(),
                enc_wire.len(),
            )
        };
        assert!(enc_len > 16);
        assert_eq!(&enc_wire[0..4], b"QRE1");
        let qr_size = u32::from_le_bytes(enc_wire[8..12].try_into().unwrap()) as usize;
        let mod_len = u32::from_le_bytes(enc_wire[12..16].try_into().unwrap()) as usize;
        assert_eq!(mod_len, qr_size * qr_size);
        let mods = &enc_wire[16..(16 + mod_len)];

        // Simulate strided CameraX Y plane with `pixel_stride = 2` and padded `row_stride`
        let pitch = 5usize;
        let qz = 4usize;
        let side = (qr_size + qz * 2) * pitch;
        let pixel_stride = 2usize;
        let row_stride = side * pixel_stride + 37;
        let mut y_plane = vec![0xAAu8; row_stride * side];
        for y in 0..side {
            for x in 0..side {
                let mr = y / pitch;
                let mc = x / pitch;
                let dark = mr >= qz
                    && mr < qz + qr_size
                    && mc >= qz
                    && mc < qz + qr_size
                    && mods[(mr - qz) * qr_size + (mc - qz)] == 1;
                y_plane[y * row_stride + x * pixel_stride] = if dark { 16 } else { 242 };
            }
        }

        let mut out_wire = vec![0u8; 65_536];
        let wire_len = unsafe {
            qristal_decode_planar_wire(
                eng,
                y_plane.as_ptr(),
                side,
                side,
                row_stride,
                pixel_stride,
                0,
                42,
                1,
                0,
                out_wire.as_mut_ptr(),
                out_wire.len(),
            )
        };
        assert!(wire_len > 64);
        assert_eq!(&out_wire[0..4], b"QRS1");
        let sym_count = u32::from_le_bytes(out_wire[4..8].try_into().unwrap());
        assert_eq!(sym_count, 1);
        let haystack = std::str::from_utf8(&out_wire[..wire_len]).unwrap_or("");
        assert!(
            out_wire[..wire_len]
                .windows(msg.len())
                .any(|w| w == msg.as_bytes()),
            "QRS1 wire payload must contain decoded string (utf8 preview: {haystack:?})"
        );
        unsafe { qristal_engine_destroy(eng) };
    }
}
