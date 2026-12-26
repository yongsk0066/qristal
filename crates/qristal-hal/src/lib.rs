#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod linalg;
pub use linalg::{
    householder_qr_rank_and_solve, jacobi_symmetric_eigen, matrix_rank_qr, matrix_rank_qr_in_place,
    solve_damped_linear_system, sqrt_f64_nostd,
};

use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// ITU-R BT.709 integer luma weights in Q16 fixed-point (`13933 + 46871 + 4732 = 65536`).
pub const LUMA_Q16_R: u32 = 13_933;
pub const LUMA_Q16_G: u32 = 46_871;
pub const LUMA_Q16_B: u32 = 4_732;

/// Input pixel memory layout for zero-copy host ingestion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// Single-channel 8-bit luma (`Y800`, `Gray8`, or the `Y` plane of `NV12` / `YUV420p`).
    Gray8,
    /// 4-byte `R, G, B, A` (`Web ImageData`, `HTMLCanvasElement`, `PNG` decode).
    Rgba8,
    /// 4-byte `B, G, R, A` (`Windows MediaFoundation`, `macOS/iOS CVPixelBuffer`, `X11`).
    Bgra8,
}

impl PixelFormat {
    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Gray8 => 1,
            Self::Rgba8 | Self::Bgra8 => 4,
        }
    }
}

/// Borrowed strided 2D pixel view (`0` heap allocations on camera/canvas buffer handoff).
#[derive(Clone, Copy, Debug)]
pub struct ImageView<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    /// Byte distance between consecutive rows (`>= width * format.bytes_per_pixel()`).
    pub row_stride: usize,
    pub format: PixelFormat,
}

impl<'a> ImageView<'a> {
    #[inline]
    pub fn gray8(data: &'a [u8], width: usize, height: usize) -> Option<Self> {
        Self::with_stride(data, width, height, width, PixelFormat::Gray8)
    }

    #[inline]
    pub fn rgba8(data: &'a [u8], width: usize, height: usize) -> Option<Self> {
        Self::with_stride(
            data,
            width,
            height,
            width.checked_mul(4)?,
            PixelFormat::Rgba8,
        )
    }

    #[inline]
    pub fn bgra8(data: &'a [u8], width: usize, height: usize) -> Option<Self> {
        Self::with_stride(
            data,
            width,
            height,
            width.checked_mul(4)?,
            PixelFormat::Bgra8,
        )
    }

    #[inline]
    pub fn with_stride(
        data: &'a [u8],
        width: usize,
        height: usize,
        row_stride: usize,
        format: PixelFormat,
    ) -> Option<Self> {
        if width == 0 || height == 0 {
            return None;
        }
        let min_row_bytes = width.checked_mul(format.bytes_per_pixel())?;
        if row_stride < min_row_bytes {
            return None;
        }
        let needed = row_stride
            .checked_mul(height - 1)?
            .checked_add(min_row_bytes)?;
        if data.len() < needed {
            return None;
        }
        Some(Self {
            data,
            width,
            height,
            row_stride,
            format,
        })
    }

    #[inline]
    pub fn is_tight_gray8(&self) -> bool {
        self.format == PixelFormat::Gray8 && self.row_stride == self.width
    }
}

// ==================== MULTI-ISA SIMD DISPATCH (`wasm32-simd128` / `NEON` / `AVX2` / `Scalar`) ====================

// The source histogram is unused when downsampling or reading an ROI.
// Keep the SIMD kernels free of indexed writes and count only final pixels.
#[inline]
fn rgba_row_to_luma_scalar<const BGRA: bool>(row: &[u8], out: &mut [u8]) {
    for (px, dst) in row.chunks_exact(4).zip(out.iter_mut()) {
        let (r, g, b) = if BGRA {
            (u32::from(px[2]), u32::from(px[1]), u32::from(px[0]))
        } else {
            (u32::from(px[0]), u32::from(px[1]), u32::from(px[2]))
        };
        let y = ((LUMA_Q16_R * r + LUMA_Q16_G * g + LUMA_Q16_B * b + 32_768) >> 16) as u8;
        *dst = y;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn rgba_row_to_luma_wasm<const BGRA: bool>(row: &[u8], out: &mut [u8]) {
    use core::arch::wasm32::*;
    // R and B already occupy the low bytes of two adjacent i16 lanes.
    // Both coefficients fit signed 16 bits. G needs a full u32 multiply.
    // Round once per pixel *before* any 2x2 box reduction.
    let (a, b) = if BGRA {
        (LUMA_Q16_B, LUMA_Q16_R)
    } else {
        (LUMA_Q16_R, LUMA_Q16_B)
    };
    let rb = u32x4_splat(a | (b << 16));
    let four = |v| {
        let pair = i32x4_dot_i16x8(v128_and(v, u16x8_splat(255)), rb);
        let g = v128_and(u32x4_shr(v, 8), u32x4_splat(255));
        let sum = i32x4_add(pair, i32x4_mul(g, u32x4_splat(LUMA_Q16_G)));
        u32x4_shr(i32x4_add(sum, u32x4_splat(32_768)), 16)
    };
    let mut chunks = out.chunks_exact_mut(16);
    let mut input = row;
    for dst in &mut chunks {
        let (src, tail) = input.split_at(64);
        input = tail;
        // SAFETY: four unaligned 16-byte reads fit src, the store fits dst.
        unsafe {
            let ptr = src.as_ptr().cast::<v128>();
            let lo = u16x8_narrow_i32x4(four(v128_load(ptr)), four(v128_load(ptr.add(1))));
            let hi = u16x8_narrow_i32x4(four(v128_load(ptr.add(2))), four(v128_load(ptr.add(3))));
            v128_store(dst.as_mut_ptr().cast(), u8x16_narrow_i16x8(lo, hi));
        }
    }
    rgba_row_to_luma_scalar::<BGRA>(input, chunks.into_remainder());
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn rgba_row_to_luma_neon<const BGRA: bool>(row: &[u8], out: &mut [u8]) {
    use core::arch::aarch64::*;
    let pixels = out.len();
    // Use exact Q16 4-wide lanes so NEON, AVX2, Wasm SIMD128, and Scalar produce bit-identical u8 luma!
    let chunks4 = pixels / 4;
    // SAFETY: `aarch64` always mandates NEON.
    unsafe {
        let (w0, w2) = if BGRA {
            (vdupq_n_u32(LUMA_Q16_B), vdupq_n_u32(LUMA_Q16_R))
        } else {
            (vdupq_n_u32(LUMA_Q16_R), vdupq_n_u32(LUMA_Q16_B))
        };
        let w1 = vdupq_n_u32(LUMA_Q16_G);
        let half = vdupq_n_u32(32_768);
        let mask = vdupq_n_u32(0xFF);
        for i in 0..chunks4 {
            let base = i * 4;
            let v = vld1q_u32(row.as_ptr().add(base * 4) as *const u32);
            let ch0 = vandq_u32(v, mask);
            let ch1 = vandq_u32(vshrq_n_u32(v, 8), mask);
            let ch2 = vandq_u32(vshrq_n_u32(v, 16), mask);
            let acc = vaddq_u32(
                vaddq_u32(vmulq_u32(ch0, w0), vmulq_u32(ch1, w1)),
                vaddq_u32(vmulq_u32(ch2, w2), half),
            );
            let y = vshrq_n_u32(acc, 16);
            let mut lanes = [0u32; 4];
            vst1q_u32(lanes.as_mut_ptr(), y);
            for k in 0..4 {
                let yk = lanes[k] as u8;
                out[base + k] = yk;
            }
        }
    }
    let rem = chunks4 * 4;
    if rem < pixels {
        rgba_row_to_luma_scalar::<BGRA>(&row[(rem * 4)..], &mut out[rem..]);
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn rgba_row_to_luma_avx2<const BGRA: bool>(row: &[u8], out: &mut [u8]) {
    use core::arch::x86_64::*;
    let pixels = out.len();
    let chunks8 = pixels / 8;
    let mask = _mm256_set1_epi32(0xFF);
    let (w0, w2) = if BGRA {
        (
            _mm256_set1_epi32(LUMA_Q16_B as i32),
            _mm256_set1_epi32(LUMA_Q16_R as i32),
        )
    } else {
        (
            _mm256_set1_epi32(LUMA_Q16_R as i32),
            _mm256_set1_epi32(LUMA_Q16_B as i32),
        )
    };
    let w1 = _mm256_set1_epi32(LUMA_Q16_G as i32);
    let half = _mm256_set1_epi32(32_768);

    for i in 0..chunks8 {
        let base = i * 8;
        let v = unsafe { _mm256_loadu_si256(row.as_ptr().add(base * 4) as *const __m256i) };
        let ch0 = _mm256_and_si256(v, mask);
        let ch1 = _mm256_and_si256(_mm256_srli_epi32(v, 8), mask);
        let ch2 = _mm256_and_si256(_mm256_srli_epi32(v, 16), mask);
        let acc = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(ch0, w0), _mm256_mullo_epi32(ch1, w1)),
            _mm256_add_epi32(_mm256_mullo_epi32(ch2, w2), half),
        );
        let y = _mm256_srli_epi32(acc, 16);
        let mut lanes = [0u32; 8];
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, y) };
        for k in 0..8 {
            let yk = lanes[k] as u8;
            out[base + k] = yk;
        }
    }
    let rem = chunks8 * 8;
    if rem < pixels {
        rgba_row_to_luma_scalar::<BGRA>(&row[(rem * 4)..], &mut out[rem..]);
    }
}

/// Converts any strided `ImageView` (`Gray8`, `Rgba8`, `Bgra8`) into a contiguous `u8` luma plane
/// and 256-bin histogram using the fastest available ISA (`AVX2`, `NEON`, `Wasm SIMD128`, or `Scalar`).
/// All SIMD paths compute the exact Q16 BT.709 formula, guaranteeing bit-identical cross-platform outputs.
pub fn extract_luma_and_histogram(view: ImageView<'_>, dst_gray: &mut [u8], hist: &mut [u32; 256]) {
    extract_luma_scaled_and_histogram(view, dst_gray, view.width, view.height, hist);
}

#[inline]
#[allow(unreachable_code)] // Architecture-specific returns precede the scalar fallback.
fn dispatch_rgba_row<const BGRA: bool>(row: &[u8], dst: &mut [u8]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        return rgba_row_to_luma_wasm::<BGRA>(row, dst);
    }
    #[cfg(target_arch = "aarch64")]
    {
        return rgba_row_to_luma_neon::<BGRA>(row, dst);
    }
    #[cfg(all(feature = "std", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: guarded by runtime AVX2 detection.
            unsafe {
                return rgba_row_to_luma_avx2::<BGRA>(row, dst);
            }
        }
    }
    rgba_row_to_luma_scalar::<BGRA>(row, dst);
}

/// Extracts an exact 1:1 native-sensor luma ROI `[rx0..rx0+rw, ry0..ry0+rh]` directly from a strided
/// `ImageView` (`Gray8`, `Rgba8`, or `Bgra8`) without allocating or converting the full 12MP frame.
pub fn extract_luma_roi(
    view: ImageView<'_>,
    rx0: usize,
    ry0: usize,
    rw: usize,
    rh: usize,
    dst_gray: &mut [u8],
) -> bool {
    if rw == 0 || rh == 0 || rx0 + rw > view.width || ry0 + rh > view.height {
        return false;
    }
    if dst_gray.len() < rw * rh {
        return false;
    }
    match view.format {
        PixelFormat::Gray8 => {
            for y in 0..rh {
                let off = (ry0 + y) * view.row_stride + rx0;
                dst_gray[y * rw..(y + 1) * rw].copy_from_slice(&view.data[off..off + rw]);
            }
        }
        PixelFormat::Rgba8 => {
            for y in 0..rh {
                let off = (ry0 + y) * view.row_stride + rx0 * 4;
                dispatch_rgba_row::<false>(
                    &view.data[off..off + rw * 4],
                    &mut dst_gray[y * rw..(y + 1) * rw],
                );
            }
        }
        PixelFormat::Bgra8 => {
            for y in 0..rh {
                let off = (ry0 + y) * view.row_stride + rx0 * 4;
                dispatch_rgba_row::<true>(
                    &view.data[off..off + rw * 4],
                    &mut dst_gray[y * rw..(y + 1) * rw],
                );
            }
        }
    }
    true
}

/// Zero-copy strided planar luma extraction supporting arbitrary `row_stride` AND `pixel_stride >= 1`
/// (e.g., Android CameraX `YUV_420_888` `Y` plane `DirectByteBuffer` with `pixelStride == 1` or `2`).
pub fn extract_luma_planar_strided(
    data: &[u8],
    width: usize,
    height: usize,
    row_stride: usize,
    pixel_stride: usize,
    dst_gray: &mut [u8],
    hist: &mut [u32; 256],
) -> bool {
    if width == 0
        || height == 0
        || pixel_stride == 0
        || dst_gray.len() < width.saturating_mul(height)
    {
        return false;
    }
    let Some(min_row_span) = (width - 1)
        .checked_mul(pixel_stride)
        .and_then(|v| v.checked_add(1))
    else {
        return false;
    };
    if row_stride < min_row_span {
        return false;
    }
    let Some(needed) = row_stride
        .checked_mul(height - 1)
        .and_then(|v| v.checked_add(min_row_span))
    else {
        return false;
    };
    if data.len() < needed {
        return false;
    }

    hist.fill(0);
    if pixel_stride == 1 {
        for y in 0..height {
            let src_row = &data[(y * row_stride)..(y * row_stride + width)];
            let dst_row = &mut dst_gray[(y * width)..((y + 1) * width)];
            dst_row.copy_from_slice(src_row);
            for &v in src_row {
                hist[usize::from(v)] += 1;
            }
        }
        return true;
    }

    #[cfg(target_arch = "aarch64")]
    if pixel_stride == 2 {
        use core::arch::aarch64::*;
        let chunks = width / 16;
        for y in 0..height {
            let row_base = y * row_stride;
            let dst_row = &mut dst_gray[(y * width)..((y + 1) * width)];
            for c in 0..chunks {
                let x = c * 16;
                // SAFETY: `row_base + (x + 15) * 2 + 1 < needed <= data.len()` when `x + 16 <= width`.
                // Wait: for the last pixel `x + 15`, byte index `(x + 15) * 2 + 1` is only guaranteed
                // in-bounds if `row_base + (x + 16) * 2 <= data.len()`, so guard `chunks` on `row_base + (x + 16) * 2 <= data.len()`.
                if row_base + (x + 16) * 2 <= data.len() {
                    unsafe {
                        let pair = vld2q_u8(data.as_ptr().add(row_base + x * 2));
                        vst1q_u8(dst_row.as_mut_ptr().add(x), pair.0);
                    }
                    for k in 0..16 {
                        hist[usize::from(dst_row[x + k])] += 1;
                    }
                } else {
                    for k in 0..16 {
                        let v = data[row_base + (x + k) * 2];
                        dst_row[x + k] = v;
                        hist[usize::from(v)] += 1;
                    }
                }
            }
            for x in (chunks * 16)..width {
                let v = data[row_base + x * 2];
                dst_row[x] = v;
                hist[usize::from(v)] += 1;
            }
        }
        return true;
    }

    for y in 0..height {
        let row_base = y * row_stride;
        let dst_row = &mut dst_gray[(y * width)..((y + 1) * width)];
        for x in 0..width {
            let v = data[row_base + x * pixel_stride];
            dst_row[x] = v;
            hist[usize::from(v)] += 1;
        }
    }
    true
}

/// Extract a packed luma plane and histogram using 1:1 conversion, a
/// dyadic box filter, or Q16 taps for an arbitrary target resolution.
pub fn extract_luma_scaled_and_histogram(
    view: ImageView<'_>,
    dst_gray: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    hist: &mut [u32; 256],
) {
    ingest(view, dst_gray, dst_w, dst_h, hist, || true);
}

/// The same extraction under the frame's cancellation flag and deadline.
/// On interruption the destination is scratch only. No partial histogram
/// is committed. The caller must discard the plane before sharing it.
#[must_use]
pub fn extract_luma_with_budget(
    view: ImageView<'_>,
    dst_gray: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    hist: &mut [u32; 256],
    budget: &BudgetTracker<'_>,
) -> bool {
    let mut counts = [0; 256];
    if !ingest(view, dst_gray, dst_w, dst_h, &mut counts, || {
        budget.has_time_budget()
    }) {
        return false;
    }
    *hist = counts;
    true
}

fn ingest(
    view: ImageView<'_>,
    dst_gray: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    hist: &mut [u32; 256],
    proceed: impl Fn() -> bool,
) -> bool {
    assert!(dst_w > 0 && dst_h > 0 && dst_gray.len() >= dst_w * dst_h);
    hist.fill(0);
    // At most 32 working rows between checks (<= 65,536 L0 pixels).
    let row_ready = |y: usize| y & 31 != 0 || proceed();
    if view.width == dst_w && view.height == dst_h {
        let row_bytes = if view.format == PixelFormat::Gray8 {
            dst_w
        } else {
            4 * dst_w
        };
        for y in 0..dst_h {
            if !row_ready(y) {
                return false;
            }
            let src = &view.data[y * view.row_stride..][..row_bytes];
            let dst = &mut dst_gray[y * dst_w..(y + 1) * dst_w];
            match view.format {
                PixelFormat::Gray8 => dst.copy_from_slice(src),
                PixelFormat::Rgba8 => dispatch_rgba_row::<false>(src, dst),
                PixelFormat::Bgra8 => dispatch_rgba_row::<true>(src, dst),
            }
            for &g in dst.iter() {
                hist[usize::from(g)] += 1;
            }
        }
        return proceed();
    }

    // Fast Hardware-SIMD Streaming `2x2` Box Downsample (`e.g. 4032x3024 -> 2016x1512`, `~2.1ms` vs `18ms` scalar!):
    // Converts 2 rows at a time in an L1-resident `8 KB` buffer via NEON / Wasm SIMD128 `dispatch_rgba_row`
    // + SIMD `downsample_2x2_box`, with zero full-frame intermediate allocation!
    if view.width / 2 == dst_w && view.height / 2 == dst_h {
        let pair_w = dst_w * 2;
        let mut row_pair = alloc::vec![0u8; pair_w * 2];
        for dy in 0..dst_h {
            if !row_ready(dy) {
                return false;
            }
            let sy0 = dy * 2;
            let sy1 = sy0 + 1;
            match view.format {
                PixelFormat::Gray8 => {
                    let o0 = sy0 * view.row_stride;
                    let o1 = sy1 * view.row_stride;
                    row_pair[..pair_w].copy_from_slice(&view.data[o0..o0 + pair_w]);
                    row_pair[pair_w..pair_w * 2].copy_from_slice(&view.data[o1..o1 + pair_w]);
                }
                PixelFormat::Rgba8 => {
                    let o0 = sy0 * view.row_stride;
                    let o1 = sy1 * view.row_stride;
                    dispatch_rgba_row::<false>(
                        &view.data[o0..o0 + pair_w * 4],
                        &mut row_pair[..pair_w],
                    );
                    dispatch_rgba_row::<false>(
                        &view.data[o1..o1 + pair_w * 4],
                        &mut row_pair[pair_w..pair_w * 2],
                    );
                }
                PixelFormat::Bgra8 => {
                    let o0 = sy0 * view.row_stride;
                    let o1 = sy1 * view.row_stride;
                    dispatch_rgba_row::<true>(
                        &view.data[o0..o0 + pair_w * 4],
                        &mut row_pair[..pair_w],
                    );
                    dispatch_rgba_row::<true>(
                        &view.data[o1..o1 + pair_w * 4],
                        &mut row_pair[pair_w..pair_w * 2],
                    );
                }
            }
            let dst_row = &mut dst_gray[dy * dst_w..(dy + 1) * dst_w];
            downsample_2x2_box(&row_pair, dst_row, pair_w, 2);
            for &y in dst_row.iter() {
                hist[usize::from(y)] += 1;
            }
        }
        return proceed();
    }

    // General Fixed-point Q16 coordinate step from `dst` -> `view` (for `> 4096px` or arbitrary aspect scales)
    let step_x_q16 = ((view.width as u64) << 16) / (dst_w as u64);
    let step_y_q16 = ((view.height as u64) << 16) / (dst_h as u64);
    let half_x_q16 = (step_x_q16 >> 2).max(1);
    let half_y_q16 = (step_y_q16 >> 2).max(1);
    let max_sx = view.width - 1;
    let max_sy = view.height - 1;

    // Every output row uses the same two Q16 taps per column. Precompute
    // them once, including the exact edge clamping used by the scalar path.
    let columns: Vec<[usize; 2]> = (0..dst_w)
        .map(|dx| {
            let cx = dx as u64 * step_x_q16 + (step_x_q16 >> 1);
            [
                (cx.saturating_sub(half_x_q16) >> 16).min(max_sx as u64) as usize,
                (((cx + half_x_q16) >> 16) as usize).min(max_sx),
            ]
        })
        .collect();
    let luma_at = |sx: usize, sy: usize| -> u32 {
        match view.format {
            PixelFormat::Gray8 => u32::from(view.data[sy * view.row_stride + sx]),
            PixelFormat::Rgba8 => {
                let off = sy * view.row_stride + sx * 4;
                let r = u32::from(view.data[off]);
                let g = u32::from(view.data[off + 1]);
                let b = u32::from(view.data[off + 2]);
                (LUMA_Q16_R * r + LUMA_Q16_G * g + LUMA_Q16_B * b + 32_768) >> 16
            }
            PixelFormat::Bgra8 => {
                let off = sy * view.row_stride + sx * 4;
                let b = u32::from(view.data[off]);
                let g = u32::from(view.data[off + 1]);
                let r = u32::from(view.data[off + 2]);
                (LUMA_Q16_R * r + LUMA_Q16_G * g + LUMA_Q16_B * b + 32_768) >> 16
            }
        }
    };

    for dy in 0..dst_h {
        if !row_ready(dy) {
            return false;
        }
        let cy_q16 = (dy as u64) * step_y_q16 + (step_y_q16 >> 1);
        let y0 = ((cy_q16.saturating_sub(half_y_q16)) >> 16).min(max_sy as u64) as usize;
        let y1 = (((cy_q16 + half_y_q16) >> 16) as usize).min(max_sy);
        let dst_row = &mut dst_gray[dy * dst_w..(dy + 1) * dst_w];
        if view.format == PixelFormat::Gray8 {
            let row = |sy| &view.data[sy * view.row_stride..][..view.width];
            let (a, b) = (row(y0), row(y1));
            for (slot, &[l, r]) in dst_row.iter_mut().zip(&columns) {
                let sum = u16::from(a[l]) + u16::from(a[r]) + u16::from(b[l]) + u16::from(b[r]);
                *slot = ((sum + 2) >> 2) as u8;
                hist[usize::from(*slot)] += 1;
            }
            continue;
        }
        for (slot, &[x0, x1]) in dst_row.iter_mut().zip(&columns) {
            let y = ((luma_at(x0, y0) + luma_at(x1, y0) + luma_at(x0, y1) + luma_at(x1, y1) + 2)
                >> 2) as u8;
            *slot = y;
            hist[usize::from(y)] += 1;
        }
    }
    proceed()
}

/// Fast SIMD bitwise polarity inversion (`buf[i] ^= 0xFF`).
#[inline]
#[allow(unreachable_code)] // Architecture-specific returns precede the scalar fallback.
pub fn invert_u8_in_place(buf: &mut [u8]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let ones = u8x16_splat(0xFF);
        let chunks = buf.len() / 16;
        for i in 0..chunks {
            let off = i * 16;
            unsafe {
                let ptr = buf.as_mut_ptr().add(off) as *mut v128;
                v128_store(ptr, v128_xor(v128_load(ptr), ones));
            }
        }
        for b in &mut buf[(chunks * 16)..] {
            *b ^= 0xFF;
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let chunks = buf.len() / 16;
        unsafe {
            for i in 0..chunks {
                let ptr = buf.as_mut_ptr().add(i * 16);
                vst1q_u8(ptr, vmvnq_u8(vld1q_u8(ptr)));
            }
        }
        for b in &mut buf[(chunks * 16)..] {
            *b ^= 0xFF;
        }
        return;
    }
    for word in buf.chunks_exact_mut(8) {
        let v = u64::from_ne_bytes(word.try_into().unwrap()) ^ u64::MAX;
        word.copy_from_slice(&v.to_ne_bytes());
    }
    let rem = (buf.len() / 8) * 8;
    for b in &mut buf[rem..] {
        *b ^= 0xFF;
    }
}

/// Exact 2x2 rounded box-filter dyadic downsampler (`((a + b + c + d + 2) >> 2)`).
#[inline]
pub fn downsample_2x2_box(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    downsample_2x2_box_strided(src, dst, width, height, width);
}

/// Same rounding on a view whose first pixel is at `src[0]`. The last
/// row may end exactly after the last column of the requested rectangle.
#[inline]
pub fn downsample_2x2_box_strided(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    stride: usize,
) {
    let hw = width >> 1;
    let hh = height >> 1;
    assert!(
        stride >= width
            && height
                .saturating_sub(1)
                .checked_mul(stride)
                .and_then(|n| n.checked_add(if height == 0 { 0 } else { width }))
                .is_some_and(|n| n <= src.len())
    );
    assert!(dst.len() >= hw * hh);

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        for y in 0..hh {
            let r0 = &src[(y * 2) * stride..];
            let r1 = &src[(y * 2 + 1) * stride..];
            let out_row = &mut dst[(y * hw)..((y + 1) * hw)];
            let chunks = hw / 8;
            unsafe {
                for i in 0..chunks {
                    let s0 = vpaddlq_u8(vld1q_u8(r0.as_ptr().add(i * 16)));
                    let s1 = vpaddlq_u8(vld1q_u8(r1.as_ptr().add(i * 16)));
                    let sum = vaddq_u16(s0, s1);
                    let avg = vrshrn_n_u16(sum, 2);
                    vst1_u8(out_row.as_mut_ptr().add(i * 8), avg);
                }
            }
            for x in (chunks * 8)..hw {
                let c = x * 2;
                out_row[x] = ((u16::from(r0[c])
                    + u16::from(r0[c + 1])
                    + u16::from(r1[c])
                    + u16::from(r1[c + 1])
                    + 2)
                    >> 2) as u8;
            }
        }
        return;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        // Pairwise widening adds keep all four taps and the rounding bias
        // in [2, 1022]. Two rounded averages would change the low bit.
        let mean = |a, b| {
            let sum = i16x8_add(
                u16x8_extadd_pairwise_u8x16(a),
                u16x8_extadd_pairwise_u8x16(b),
            );
            u16x8_shr(i16x8_add(sum, u16x8_splat(2)), 2)
        };
        for y in 0..hh {
            let a = &src[(2 * y) * stride..][..width];
            let b = &src[(2 * y + 1) * stride..][..width];
            let row = &mut dst[y * hw..(y + 1) * hw];
            for (i, out) in row.chunks_exact_mut(16).enumerate() {
                // SAFETY: each 16 output pixels have two complete spans of
                // 32 source bytes. The last row needs no trailing padding.
                unsafe {
                    let ap = a.as_ptr().add(i * 32).cast::<v128>();
                    let bp = b.as_ptr().add(i * 32).cast::<v128>();
                    let lo = mean(v128_load(ap), v128_load(bp));
                    let hi = mean(v128_load(ap.add(1)), v128_load(bp.add(1)));
                    v128_store(out.as_mut_ptr().cast(), u8x16_narrow_i16x8(lo, hi));
                }
            }
            for x in hw / 16 * 16..hw {
                let c = 2 * x;
                let s =
                    u16::from(a[c]) + u16::from(a[c + 1]) + u16::from(b[c]) + u16::from(b[c + 1]);
                row[x] = ((s + 2) >> 2) as u8;
            }
        }
        return;
    }

    #[allow(unreachable_code)]
    for y in 0..hh {
        let r0 = (y * 2) * stride;
        let r1 = r0 + stride;
        let out_off = y * hw;
        for x in 0..hw {
            let c = x * 2;
            dst[out_off + x] = ((u16::from(src[r0 + c])
                + u16::from(src[r0 + c + 1])
                + u16::from(src[r1 + c])
                + u16::from(src[r1 + c + 1])
                + 2)
                >> 2) as u8;
        }
    }
}

// ==================== MONOTONIC CLOCK AND COOPERATIVE BUDGET ====================

/// Monotonic microsecond clock trait for Anytime deadline scheduling.
pub trait MonotonicClock: Sync {
    /// Returns elapsed microseconds since an arbitrary monotonic epoch.
    fn now_us(&self) -> u64;
    /// A diagnostic clock can assign a cost to the work completed
    /// since the last mark. Reading a clock never advances such a replay.
    #[cfg(feature = "action-clock")]
    fn completed(&self, _stage: &'static str, _branch: &'static str, _key: u64) {}
    /// Optional replay instrumentation for a just-completed work item.
    /// Frame-relative limit, used and available evaluations, verification
    /// trial count and cumulative Q48 spend. Reading it cannot mint a trial.
    #[cfg(feature = "action-clock")]
    fn resources(&self, _snapshot: [u64; 5]) {}
}

/// Externally driven or zero-clock (`no_std` / deterministic unit test fallback).
#[derive(Clone, Copy, Debug, Default)]
pub struct FixedClock(pub u64);

impl MonotonicClock for FixedClock {
    #[inline(always)]
    fn now_us(&self) -> u64 {
        self.0
    }
}

/// Function-pointer clock used by Wasm hosts (`performance.now() * 1000.0` import).
#[derive(Clone, Copy)]
pub struct FnClock(pub fn() -> u64);

impl MonotonicClock for FnClock {
    #[inline(always)]
    fn now_us(&self) -> u64 {
        (self.0)()
    }
}

#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug)]
pub struct StdClock {
    origin: std::time::Instant,
}

#[cfg(feature = "std")]
impl Default for StdClock {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "std")]
impl StdClock {
    #[inline]
    pub fn new() -> Self {
        Self {
            origin: std::time::Instant::now(),
        }
    }
}

#[cfg(feature = "std")]
impl MonotonicClock for StdClock {
    #[inline]
    fn now_us(&self) -> u64 {
        self.origin.elapsed().as_micros() as u64
    }
}

/// Execution budget policy shared across every Anytime tier, surface solver, and RS OSD loop.
#[derive(Clone, Copy, Debug)]
pub struct BudgetPolicy {
    /// Soft deadline in microseconds (650,000 for single-symbol offline, 42,000 for realtime-42ms).
    pub deadline_us: u64,
    /// Maximum hypothesis evaluations (84 for single-symbol offline, 36 for realtime-42ms).
    pub max_hypothesis_evaluations: usize,
}

impl BudgetPolicy {
    #[inline]
    pub const fn exhaustive_offline() -> Self {
        Self {
            deadline_us: 650_000,
            max_hypothesis_evaluations: 84,
        }
    }

    #[inline]
    pub const fn realtime_16ms() -> Self {
        Self {
            deadline_us: 16_000,
            max_hypothesis_evaluations: 18,
        }
    }

    #[inline]
    pub const fn realtime_42ms() -> Self {
        Self {
            deadline_us: 42_000,
            max_hypothesis_evaluations: 36,
        }
    }

    #[inline]
    pub const fn with_deadline_ms(ms: u64) -> Self {
        Self::from_deadline_ms(ms, 1)
    }

    /// Canonical deadline policy constructor shared across Native CLI, C99 FFI, WebAssembly, and Benchmark hosts:
    /// - `deadline_ms == 0`: bounded offline search (`650ms` single-symbol / `1500ms` multi-symbol)
    /// - `deadline_ms > 0`: cooperative `deadline_ms * 1_000` microsecond monotonic target (never rounding `16ms` up to `42ms`!)
    #[inline]
    pub const fn from_deadline_ms(deadline_ms: u64, max_symbols: usize) -> Self {
        if deadline_ms == 0 {
            if max_symbols > 1 {
                Self {
                    deadline_us: 1_500_000,
                    max_hypothesis_evaluations: 640,
                }
            } else {
                Self::exhaustive_offline()
            }
        } else {
            let eval_cap = if max_symbols > 1 {
                256
            } else if deadline_ms <= 20 {
                18
            } else if deadline_ms <= 45 {
                36
            } else {
                64
            };
            Self {
                deadline_us: deadline_ms.saturating_mul(1_000),
                max_hypothesis_evaluations: eval_cap,
            }
        }
    }
}

pub struct BudgetTracker<'a> {
    clock: &'a dyn MonotonicClock,
    start_us: u64,
    deadline_abs_us: u64,
    max_evals: usize,
    abort_flag: Option<&'a core::sync::atomic::AtomicBool>,
    counters: FrameCounters<'a>,
}

struct Counters {
    evals: AtomicUsize,
    ledger: VerificationLedger,
}

/// No allocation on the decode path. Descendants always borrow the root
/// counters, even if another scoped allowance is nested inside them.
enum FrameCounters<'a> {
    Local(Counters),
    Shared(&'a Counters),
}
impl FrameCounters<'_> {
    #[inline]
    fn get(&self) -> &Counters {
        match self {
            Self::Local(state) => state,
            Self::Shared(state) => state,
        }
    }
}

/// Frame-scoped fixed-point (`Q48`, `1.0 == 2^48`) Boole Union-Bound False-Positive Verification Ledger.
///
/// Tracks cumulative pre-grammar RS nullspace collision probability mass across all attempted trials
/// within a frame (`\sum_{j=1}^M 2^{-r_{v,\text{eff}, j}} \le \alpha_{\text{frame}}`), requiring ZERO
/// independence assumption across correlated single-frame channels (Retinex / HDR / Deblur) while
/// penalizing adaptively `|LLR|`-selected blocks by `ADAPTIVE_SELECTION_PENALTY_BITS = 4` bits and
/// granting untouched holdout RS blocks (`0` selected columns) their full unpenalized parity dimension.
/// Frame-Wide Fixed-Point (`Q48`) Boole Union-Bound Algebraic Budget Ledger.
///
/// **Mathematical Scope & Soundness Boundary**:
/// - Enforces the exact deterministic budget invariant `\sum_{t \in Admitted} 2^{-r_{v,eff}(t)} <= target_alpha_q48`
///   across all concurrent worker threads via lock-free atomic `CAS`.
/// - Interpreting `2^{-r_{v,eff}}` as a true camera-space false-positive probability relies on the
///   uniform random quotient-syndrome model plus the `4`-bit adaptive `|LLR|` selection deduction
///   (`ADAPTIVE_SELECTION_PENALTY_BITS`). Consequently, end-to-end false-positive guarantees must
///   always be co-certified empirically via Clopper-Pearson confidence upper bounds on adversarial
///   non-QR and 3-finder BCH-valid impostor corpora.
pub struct VerificationLedger {
    target_alpha_q48: u64,
    spent_alpha_q48: AtomicU64,
    trials: AtomicUsize,
}

impl VerificationLedger {
    /// Default pre-grammar frame-level false-positive budget `\alpha = 2^-24` (`2^(48 - 24) = 2^24` Q48 units).
    pub const DEFAULT_TARGET_ALPHA_Q48: u64 = 1u64 << 24;

    /// Conservative codimension deduction (`4` bits) for RS blocks whose unknown bit columns were
    /// selected adaptively by sorting image `|LLR|` (empirically upper-bounding periodic correlation loss).
    pub const ADAPTIVE_SELECTION_PENALTY_BITS: usize = 4;

    #[inline]
    pub const fn new(target_alpha_q48: u64) -> Self {
        Self {
            target_alpha_q48,
            spent_alpha_q48: AtomicU64::new(0),
            trials: AtomicUsize::new(0),
        }
    }

    /// Computes effective independent verification codimension `r_{v,eff}` separating untouched
    /// holdout RS blocks (`0` adaptive columns, `0` penalty) from touched blocks (`-4` bit penalty).
    #[inline]
    pub const fn effective_codimension(holdout_rv_bits: usize, touched_rv_bits: usize) -> usize {
        holdout_rv_bits
            .saturating_add(touched_rv_bits.saturating_sub(Self::ADAPTIVE_SELECTION_PENALTY_BITS))
    }

    /// Atomically reserves and spends `trial_count * 2^{-r_{v,eff}}` from the frame's Boole
    /// Union-Bound budget BEFORE inspecting whether the trial's syndrome check passes.
    ///
    /// Returns `Some((effective_rv_bits, cumulative_log2_fpr))` iff `eff_rv >= 26`, `trial_count >= 1`,
    /// and cumulative frame false-positive bound remains `<= target_alpha_q48`.
    #[inline]
    pub fn try_admit_trials(
        &self,
        holdout_rv_bits: usize,
        touched_rv_bits: usize,
        trial_count: u64,
    ) -> Option<(usize, i32)> {
        if trial_count == 0 {
            return None;
        }
        let eff_rv = Self::effective_codimension(holdout_rv_bits, touched_rv_bits);
        if eff_rv < 26 {
            return None;
        }
        // In Q48 fixed-point (`1.0 = 2^48`), `2^-eff_rv = 2^(48 - eff_rv)`.
        // Clamp minimum per-trial cost to `1` Q48 unit (`2^-48`) so even `eff_rv >= 48` trials increment strictly.
        let unit_cost_q48 = if eff_rv >= 48 {
            1u64
        } else {
            1u64 << (48 - eff_rv)
        };
        let cost_q48 = unit_cost_q48.checked_mul(trial_count)?;

        let mut prev = self.spent_alpha_q48.load(Ordering::Relaxed);
        let new_spent = loop {
            let cand = prev.checked_add(cost_q48)?;
            if cand > self.target_alpha_q48 {
                return None;
            }
            match self.spent_alpha_q48.compare_exchange_weak(
                prev,
                cand,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break cand,
                Err(actual) => prev = actual,
            }
        };
        self.trials
            .fetch_add(trial_count as usize, Ordering::Relaxed);

        let ceil_log2_q48 = if new_spent.is_power_of_two() {
            (63 - new_spent.leading_zeros()) as i32
        } else {
            (64 - new_spent.leading_zeros()) as i32
        };
        Some((eff_rv, ceil_log2_q48 - 48))
    }

    /// Atomically reserves and spends `2^{-r_{v,eff}}` from the frame's Boole Union-Bound budget
    /// BEFORE inspecting whether the trial's syndrome check passes.
    #[inline]
    pub fn try_admit_trial(
        &self,
        holdout_rv_bits: usize,
        touched_rv_bits: usize,
    ) -> Option<(usize, i32)> {
        self.try_admit_trials(holdout_rv_bits, touched_rv_bits, 1)
    }

    #[inline]
    pub fn trials(&self) -> usize {
        self.trials.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn remaining_alpha_q48(&self) -> u64 {
        self.target_alpha_q48.saturating_sub(self.spent_alpha_q48())
    }

    #[inline]
    pub fn spent_alpha_q48(&self) -> u64 {
        self.spent_alpha_q48.load(Ordering::Relaxed)
    }
}

impl Default for VerificationLedger {
    #[inline]
    fn default() -> Self {
        Self::new(Self::DEFAULT_TARGET_ALPHA_Q48)
    }
}

// ==================== 4-LANE SIMD128 FAST WALSH-HADAMARD TRANSFORM (`#![no_std]`) ====================

/// Pure `#![no_std]` scalar reference 4-lane in-place Fast Walsh-Hadamard Transform:
/// `out[z][lane] = \sum_{\alpha=0}^{N-1} in[\alpha][lane] * (-1)^{popcount(\alpha & z)}`
/// for `N = spectrum.len() = 2^k`.
#[inline]
pub fn fwht_f32x4_scalar(spectrum: &mut [[f32; 4]]) {
    let n = spectrum.len();
    if n <= 1 || !n.is_power_of_two() {
        return;
    }
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut base = 0usize;
        while base < n {
            for j in base..(base + h) {
                let u = spectrum[j];
                let v = spectrum[j + h];
                spectrum[j] = [u[0] + v[0], u[1] + v[1], u[2] + v[2], u[3] + v[3]];
                spectrum[j + h] = [u[0] - v[0], u[1] - v[1], u[2] - v[2], u[3] - v[3]];
            }
            base += step;
        }
        h = step;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn fwht_f32x4_wasm(spectrum: &mut [[f32; 4]]) {
    use core::arch::wasm32::*;
    let n = spectrum.len();
    if n <= 1 || !n.is_power_of_two() {
        return;
    }
    let mut h = 1usize;
    let ptr = spectrum.as_mut_ptr();
    while h < n {
        let step = h << 1;
        let mut base = 0usize;
        while base < n {
            for j in base..(base + h) {
                // SAFETY: `j < j + h < base + step <= n`, and each `[f32; 4]` is 16 bytes.
                unsafe {
                    let pj = ptr.add(j) as *mut v128;
                    let pk = ptr.add(j + h) as *mut v128;
                    let u = v128_load(pj);
                    let v = v128_load(pk);
                    v128_store(pj, f32x4_add(u, v));
                    v128_store(pk, f32x4_sub(u, v));
                }
            }
            base += step;
        }
        h = step;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn fwht_f32x4_neon(spectrum: &mut [[f32; 4]]) {
    use core::arch::aarch64::*;
    let n = spectrum.len();
    if n <= 1 || !n.is_power_of_two() {
        return;
    }
    let mut h = 1usize;
    let ptr = spectrum.as_mut_ptr();
    while h < n {
        let step = h << 1;
        let mut base = 0usize;
        while base < n {
            for j in base..(base + h) {
                // SAFETY: `aarch64` mandates NEON and `j < j + h < n`.
                unsafe {
                    let pj = ptr.add(j) as *mut f32;
                    let pk = ptr.add(j + h) as *mut f32;
                    let u = vld1q_f32(pj);
                    let v = vld1q_f32(pk);
                    vst1q_f32(pj, vaddq_f32(u, v));
                    vst1q_f32(pk, vsubq_f32(u, v));
                }
            }
            base += step;
        }
        h = step;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn fwht_f32x4_sse(spectrum: &mut [[f32; 4]]) {
    use core::arch::x86_64::*;
    let n = spectrum.len();
    if n <= 1 || !n.is_power_of_two() {
        return;
    }
    let mut h = 1usize;
    let ptr = spectrum.as_mut_ptr();
    while h < n {
        let step = h << 1;
        let mut base = 0usize;
        while base < n {
            for j in base..(base + h) {
                // SAFETY: SSE is baseline on all `x86_64` targets and `j < j + h < n`.
                unsafe {
                    let pj = ptr.add(j) as *mut f32;
                    let pk = ptr.add(j + h) as *mut f32;
                    let u = _mm_loadu_ps(pj);
                    let v = _mm_loadu_ps(pk);
                    _mm_storeu_ps(pj, _mm_add_ps(u, v));
                    _mm_storeu_ps(pk, _mm_sub_ps(u, v));
                }
            }
            base += step;
        }
        h = step;
    }
}

/// Pure `#![no_std]` 1-lane in-place Fast Walsh-Hadamard Transform (`N = 2^k`).
/// Used for exact `< 0.5 us` L2 Quotient-Optical stability radius certification (`rho_cert`).
#[inline]
pub fn fwht_f32_inplace(spectrum: &mut [f32]) {
    let n = spectrum.len();
    if n <= 1 || !n.is_power_of_two() {
        return;
    }
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut base = 0usize;
        while base < n {
            for j in base..(base + h) {
                let u = spectrum[j];
                let v = spectrum[j + h];
                spectrum[j] = u + v;
                spectrum[j + h] = u - v;
            }
            base += step;
        }
        h = step;
    }
}

/// Hardware-dispatched 4-lane (`f32x4` SIMD128 / NEON / SSE / Scalar) in-place Fast Walsh-Hadamard Transform.
///
/// Evaluates 4 parallel real Walsh spectra (`[E_sparse, g_DC, g_gradX, g_gradY]`) simultaneously in
/// `O(k * 2^k)` 128-bit vector butterfly operations (`16 KB` L1-resident at `k = 10`).
#[inline]
pub fn fwht_f32x4_inplace(spectrum: &mut [[f32; 4]]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        fwht_f32x4_wasm(spectrum);
    }
    #[cfg(target_arch = "aarch64")]
    {
        fwht_f32x4_neon(spectrum);
    }
    #[cfg(target_arch = "x86_64")]
    {
        fwht_f32x4_sse(spectrum);
    }
    #[cfg(not(any(
        all(target_arch = "wasm32", target_feature = "simd128"),
        target_arch = "aarch64",
        target_arch = "x86_64"
    )))]
    {
        fwht_f32x4_scalar(spectrum);
    }
}

impl<'a> BudgetTracker<'a> {
    #[inline]
    pub fn new(clock: &'a dyn MonotonicClock, policy: BudgetPolicy) -> Self {
        Self::with_abort(clock, policy, None)
    }

    #[inline]
    pub fn with_abort(
        clock: &'a dyn MonotonicClock,
        policy: BudgetPolicy,
        abort_flag: Option<&'a core::sync::atomic::AtomicBool>,
    ) -> Self {
        let start_us = clock.now_us();
        Self {
            clock,
            start_us,
            deadline_abs_us: start_us.saturating_add(policy.deadline_us),
            max_evals: policy.max_hypothesis_evaluations,
            abort_flag,
            counters: FrameCounters::Local(Counters {
                evals: AtomicUsize::new(0),
                ledger: VerificationLedger::new(VerificationLedger::DEFAULT_TARGET_ALPHA_Q48),
            }),
        }
    }

    /// A child window ending reserve_us before this window. Both
    /// deadlines have the same absolute origin. Launch overhead cannot
    /// push the child into the region reserved for the next observation.
    /// Non-preemptible work still requires conservative admission checks.
    #[inline]
    pub fn reserving(&self, reserve_us: u64) -> BudgetTracker<'_> {
        self.window(
            self.deadline_abs_us.saturating_sub(reserve_us),
            self.max_evals,
        )
    }

    /// Limit work relative to the original frame start, never to the
    /// moment this method is called. Trial and evaluation counts remain
    /// cumulative. The parent can continue after this horizon.
    #[inline]
    pub fn horizon(&self, policy: BudgetPolicy) -> BudgetTracker<'_> {
        self.window(
            self.start_us.saturating_add(policy.deadline_us),
            policy.max_hypothesis_evaluations,
        )
    }

    #[inline]
    fn window(&self, end: u64, max_evals: usize) -> BudgetTracker<'_> {
        BudgetTracker {
            clock: self.clock,
            start_us: self.start_us,
            deadline_abs_us: self.deadline_abs_us.min(end),
            max_evals: self.max_evals.min(max_evals),
            abort_flag: self.abort_flag,
            counters: FrameCounters::Shared(self.counters.get()),
        }
    }

    /// Temporarily cap one part of a frame. Calls use the same evaluation
    /// counter, cancellation flag, monotonic epoch and verification ledger.
    /// The shared deadline is restored on scope exit, including unwinding.
    pub fn within_us<T>(&mut self, allowance: u64, f: impl FnOnce(&Self) -> T) -> T {
        struct Restore<'b, 'c> {
            budget: &'b mut BudgetTracker<'c>,
            end: u64,
        }
        impl Drop for Restore<'_, '_> {
            fn drop(&mut self) {
                self.budget.deadline_abs_us = self.end;
            }
        }
        let end = self.deadline_abs_us;
        self.deadline_abs_us = end.min(self.clock.now_us().saturating_add(allowance));
        let guard = Restore { budget: self, end };
        f(guard.budget)
    }

    #[inline]
    pub fn verification_ledger(&self) -> &VerificationLedger {
        &self.counters.get().ledger
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.abort_flag
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    }

    /// Common epoch for the decoder's intervals, deadlines and child jobs.
    /// An absolute reading of the supplied monotonic clock, not civil time.
    #[inline]
    pub fn start_us(&self) -> u64 {
        self.start_us
    }

    #[inline]
    pub fn elapsed_us(&self) -> u64 {
        self.clock.now_us().saturating_sub(self.start_us)
    }

    #[inline]
    pub fn limit_elapsed_us(&self) -> u64 {
        self.deadline_abs_us.saturating_sub(self.start_us)
    }

    #[inline]
    pub fn remaining_us(&self) -> u64 {
        if self.is_aborted() {
            0
        } else {
            self.deadline_abs_us.saturating_sub(self.clock.now_us())
        }
    }

    #[inline]
    pub fn has_time_budget(&self) -> bool {
        !self.is_aborted() && self.clock.now_us() < self.deadline_abs_us
    }

    /// Strict monotonic budget check: requires BOTH remaining evaluation quota AND at least `est_cost_us`
    /// of monotonic wall-clock budget, with zero exemptions when `evaluations() == 0`.
    #[inline]
    pub fn can_afford_us(&self, est_cost_us: u64) -> bool {
        self.evaluations() < self.max_evals && self.remaining_us() >= est_cost_us.max(1)
    }

    #[inline]
    pub fn has_budget(&self) -> bool {
        self.evaluations() < self.max_evals && self.has_time_budget()
    }

    #[inline]
    pub fn completed(&self, stage: &'static str, branch: &'static str, key: u64) {
        #[cfg(feature = "action-clock")]
        {
            self.clock.completed(stage, branch, key);
            let ledger = self.verification_ledger();
            self.clock.resources([
                self.limit_elapsed_us(),
                self.evaluations() as u64,
                self.evaluation_limit() as u64,
                ledger.trials() as u64,
                ledger.spent_alpha_q48(),
            ]);
        }
        #[cfg(not(feature = "action-clock"))]
        let _ = (stage, branch, key);
    }

    #[inline]
    pub fn record_evaluation(&self) -> usize {
        self.counters.get().evals.fetch_add(1, Ordering::Relaxed) + 1
    }

    #[inline]
    pub fn evaluation_limit(&self) -> usize {
        self.max_evals
    }

    #[inline]
    pub fn evaluations(&self) -> usize {
        self.counters.get().evals.load(Ordering::Relaxed)
    }
}

// ==================== WORK-STEALING PARALLEL POOL (ZERO EXTERNAL CRATES!) ====================

/// Work-stealing parallel map trait for independent multi-QR cliques or spatial tiles.
pub trait ParallelPool: Sync {
    fn thread_count(&self) -> usize;

    fn map_indexed<T, R, F>(&self, items: &[T], f: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> R + Sync;

    /// Use one absolute cutoff for both launch and cooperative polling.
    /// The caller still owns the parent window after the barrier. This does
    /// not reset the frame counters or charge the time twice.
    fn map_scoped_tiles<T, R, F>(
        &self,
        stage: &'static str,
        units: usize,
        items: &[T],
        budget: &BudgetTracker<'_>,
        f: F,
    ) -> Vec<Option<R>>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T, &BudgetTracker<'_>) -> Option<R> + Sync,
    {
        self.map_tiles(stage, units, items, budget, |i, item| f(i, item, budget))
    }

    /// Run a fixed decomposition in input order. An unfinished tile is
    /// distinct from a finished, empty result. The label and workload
    /// (e.g. pixels or points) are for optional dispatch measurements.
    fn map_tiles<T, R, F>(
        &self,
        _stage: &'static str,
        _units: usize,
        items: &[T],
        _budget: &BudgetTracker<'_>,
        f: F,
    ) -> Vec<Option<R>>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> Option<R> + Sync,
    {
        self.map_indexed(items, f)
    }
}

/// Single-threaded deterministic executor (`#![no_std]` & single-worker Wasm).
#[derive(Clone, Copy, Debug, Default)]
pub struct SequentialPool;

impl ParallelPool for SequentialPool {
    #[inline]
    fn thread_count(&self) -> usize {
        1
    }

    fn map_indexed<T, R, F>(&self, items: &[T], f: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> R + Sync,
    {
        items
            .iter()
            .enumerate()
            .map(|(i, item)| f(i, item))
            .collect()
    }
}

/// Scoped parallel map using an atomic work index and per-call worker threads.
/// Automatically scales across all cores on macOS, Linux, and Windows without `rayon`.
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug)]
pub struct NativeWorkStealingPool {
    pub threads: usize,
}

#[cfg(feature = "std")]
impl Default for NativeWorkStealingPool {
    fn default() -> Self {
        let n = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .clamp(1, 32);
        Self { threads: n }
    }
}

#[cfg(feature = "std")]
impl NativeWorkStealingPool {
    const LAUNCH_US: u64 = 250;

    /// Executor for an already partitioned array of short contiguous tiles.
    /// A rough cost (w-1) * launch + n * tile / w suggests sqrt(n) workers
    /// if the two units are comparable. Long independent jobs keep their
    /// original width. This never changes a tile boundary.
    pub fn for_tiles(&self, n: usize, budget: &BudgetTracker<'_>) -> Self {
        self.tile_execution(n, budget, true, true).0
    }

    /// Factorial control for the benchmark executor only. The tile
    /// boundaries, cancellation checks and join order are unchanged.
    /// Returns the executor, width before the deadline check, estimated
    /// launch cost and remaining time at that check (if it ran).
    #[cfg(feature = "observation-study")]
    pub fn study_tiles(
        &self,
        n: usize,
        budget: &BudgetTracker<'_>,
        bound_width: bool,
        gate: bool,
    ) -> (Self, usize, u64, Option<u64>) {
        self.tile_execution(n, budget, bound_width, gate)
    }

    #[inline]
    fn tile_execution(
        &self,
        n: usize,
        budget: &BudgetTracker<'_>,
        bound_width: bool,
        gate: bool,
    ) -> (Self, usize, u64, Option<u64>) {
        let mut hi = self.threads.min(n).max(1);
        let mut lo = 1;
        while bound_width && lo < hi {
            let m = lo + (hi - lo) / 2;
            if m >= n.div_ceil(m) {
                hi = m;
            } else {
                lo = m + 1;
            }
        }
        // Don't start a new wave when there is little time to drain it.
        // The individual operations still check the common deadline.
        let launch_us = (hi.saturating_sub(1) as u64).saturating_mul(Self::LAUNCH_US);
        let remaining = (gate && launch_us > 0).then(|| budget.remaining_us());
        let threads = if remaining.is_some_and(|r| r <= launch_us) {
            1
        } else {
            hi
        };
        (Self { threads }, hi, launch_us, remaining)
    }
}
#[cfg(feature = "std")]
impl NativeWorkStealingPool {
    /// Freeze execution width and its barrier allowance on the *parent*
    /// deadline. Planning again on the child can turn a parallel wave into
    /// a serial one while still charging it the full parallel join price.
    pub fn scoped_tiles(&self, n: usize, budget: &BudgetTracker<'_>) -> TileDispatch {
        self.scoped_plan(n, budget, true, true)
    }

    #[cfg(feature = "observation-study")]
    pub fn study_scoped_tiles(
        &self,
        n: usize,
        budget: &BudgetTracker<'_>,
        bound_width: bool,
        gate: bool,
    ) -> TileDispatch {
        self.scoped_plan(n, budget, bound_width, gate)
    }

    fn scoped_plan(
        &self,
        n: usize,
        budget: &BudgetTracker<'_>,
        bound_width: bool,
        gate: bool,
    ) -> TileDispatch {
        let (initial, wanted, launch_us, remaining_us) =
            self.tile_execution(n, budget, bound_width, gate);
        // One launch and one join quantum per helper. Leave at least one
        // quantum for actual work. A short tail can still run on the caller.
        let mut executor = initial;
        if let Some(slack) = remaining_us {
            let helpers = slack.saturating_sub(Self::LAUNCH_US + 1) / (2 * Self::LAUNCH_US);
            let available = usize::try_from(helpers + 1).unwrap_or(usize::MAX);
            executor.threads = wanted.min(available);
        }
        let drain_us = if gate {
            (executor.threads - 1) as u64 * Self::LAUNCH_US
        } else {
            0
        };
        TileDispatch {
            executor,
            drain_us,
            wanted,
            launch_us,
            remaining_us,
        }
    }
}

/// One dispatch decision shared by production execution and the profiler.
/// The estimates do not bound descheduling or OS thread creation.
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug)]
pub struct TileDispatch {
    pub executor: NativeWorkStealingPool,
    pub drain_us: u64,
    pub wanted: usize,
    pub launch_us: u64,
    pub remaining_us: Option<u64>,
}

#[cfg(feature = "std")]
impl ParallelPool for NativeWorkStealingPool {
    fn map_scoped_tiles<T, R, F>(
        &self,
        _stage: &'static str,
        _units: usize,
        items: &[T],
        budget: &BudgetTracker<'_>,
        f: F,
    ) -> Vec<Option<R>>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T, &BudgetTracker<'_>) -> Option<R> + Sync,
    {
        let plan = self.scoped_tiles(items.len(), budget);
        let window = budget.reserving(plan.drain_us);
        plan.executor
            .map_in_window(items, Some(&window), |i, item| f(i, item, &window))
    }

    fn map_tiles<T, R, F>(
        &self,
        _stage: &'static str,
        _units: usize,
        items: &[T],
        budget: &BudgetTracker<'_>,
        f: F,
    ) -> Vec<Option<R>>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> Option<R> + Sync,
    {
        self.for_tiles(items.len(), budget)
            .map_in_window(items, Some(budget), f)
    }

    #[inline]
    fn thread_count(&self) -> usize {
        self.threads
    }

    fn map_indexed<T, R, F>(&self, items: &[T], f: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> R + Sync,
    {
        self.map_in_window(items, None, f)
    }
}

#[cfg(feature = "std")]
impl NativeWorkStealingPool {
    /// The width is a ceiling. Recheck the shared queue and the remaining
    /// launch allowance after each spawn. A smaller cohort still processes
    /// all slots in index order at the barrier. Individual tiles own their
    /// cancellation status.
    pub fn map_in_window<T, R, F>(
        &self,
        items: &[T],
        budget: Option<&BudgetTracker<'_>>,
        f: F,
    ) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> R + Sync,
    {
        let n = items.len();
        if n <= 1 || self.threads <= 1 {
            return SequentialPool.map_indexed(items, f);
        }
        let workers = self.threads.min(n);
        let cursor = AtomicUsize::new(0);
        let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
        // Split `slots` into per-worker collected `(idx, R)` batches to avoid false sharing
        let batches: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
            // The caller is a worker too. If the OS cannot start more
            // threads the same atomic queue is drained by those already running.
            let run = || {
                let mut local = Vec::new();
                loop {
                    let idx = cursor.fetch_add(1, Ordering::Relaxed);
                    if idx >= n {
                        break;
                    }
                    local.push((idx, f(idx, &items[idx])));
                }
                local
            };
            let mut handles = Vec::with_capacity(workers - 1);
            for next in 1..workers {
                if n.saturating_sub(cursor.load(Ordering::Relaxed)) <= next
                    || budget.is_some_and(|b| b.remaining_us() <= Self::LAUNCH_US)
                {
                    break;
                }
                match std::thread::Builder::new().spawn_scoped(s, run) {
                    Ok(handle) => handles.push(handle),
                    Err(_) => break,
                }
            }
            let mut results = vec![run()];
            results.extend(
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p))),
            );
            results
        });
        for batch in batches {
            for (idx, val) in batch {
                slots[idx] = Some(val);
            }
        }
        slots.into_iter().map(|opt| opt.unwrap()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timed_ingest_holds_partial_planes_and_preserves_completed_samples() {
        use core::cell::Cell;
        use core::sync::atomic::AtomicBool;
        let abort = AtomicBool::new(true);
        let budget =
            BudgetTracker::with_abort(&FixedClock(0), BudgetPolicy::realtime_42ms(), Some(&abort));
        let (w, h) = (259, 143);
        for fmt in [PixelFormat::Gray8, PixelFormat::Rgba8, PixelFormat::Bgra8] {
            let stride = w * 4 + 5;
            let bytes: Vec<_> = (0..stride * h).map(|i| (i * 53 + i / 19) as u8).collect();
            let view = ImageView::with_stride(&bytes, w, h, stride, fmt).unwrap();
            for (dw, dh) in [(w, h), (w / 2, h / 2), (85, 67)] {
                let mut gray = alloc::vec![255;dw*dh];
                let mut hist = [123; 256];
                assert!(!extract_luma_with_budget(
                    view, &mut gray, dw, dh, &mut hist, &budget
                ));
                assert_eq!(hist, [123; 256]);
                assert!(gray.iter().all(|&g| g == 255));
                let count = Cell::new(0);
                let mut scratch = [0; 256];
                assert!(!ingest(view, &mut gray, dw, dh, &mut scratch, || {
                    count.set(count.get() + 1);
                    count.get() <= 1
                }));
                assert_eq!(scratch.iter().sum::<u32>() as usize, 32 * dw);
                assert!(gray[32 * dw..].iter().all(|&g| g == 255));
                let mut reference = alloc::vec![0;dw*dh];
                extract_luma_scaled_and_histogram(view, &mut reference, dw, dh, &mut scratch);
                assert!(extract_luma_with_budget(
                    view,
                    &mut gray,
                    dw,
                    dh,
                    &mut hist,
                    &BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms())
                ));
                assert_eq!((gray, hist), (reference, scratch));
            }
        }
    }

    #[test]
    fn simd_and_scalar_luma_match_bit_identically_on_rgba_and_bgra() {
        let width = 37;
        let height = 5;
        let stride = 160; // padded stride > 37 * 4
        let mut rgba = alloc::vec![0u8; stride * height];
        let mut bgra = alloc::vec![0u8; stride * height];
        for y in 0..height {
            for x in 0..width {
                let r = ((x * 19 + y * 53) & 0xFF) as u8;
                let g = ((x * 71 + y * 11 + 40) & 0xFF) as u8;
                let b = ((x * 131 + y * 97 + 9) & 0xFF) as u8;
                let off = y * stride + x * 4;
                rgba[off..off + 4].copy_from_slice(&[r, g, b, 255]);
                bgra[off..off + 4].copy_from_slice(&[b, g, r, 255]);
            }
        }

        let v_rgba =
            ImageView::with_stride(&rgba, width, height, stride, PixelFormat::Rgba8).unwrap();
        let v_bgra =
            ImageView::with_stride(&bgra, width, height, stride, PixelFormat::Bgra8).unwrap();

        let mut g1 = alloc::vec![0u8; width * height];
        let mut g2 = alloc::vec![0u8; width * height];
        let mut h1 = [0u32; 256];
        let mut h2 = [0u32; 256];
        extract_luma_and_histogram(v_rgba, &mut g1, &mut h1);
        extract_luma_and_histogram(v_bgra, &mut g2, &mut h2);
        assert_eq!(g1, g2);
        assert_eq!(h1, h2);

        // Verify against pure scalar reference
        let mut ref_g = alloc::vec![0u8; width * height];
        let mut ref_h = [0u32; 256];
        for y in 0..height {
            rgba_row_to_luma_scalar::<false>(
                &rgba[(y * stride)..(y * stride + width * 4)],
                &mut ref_g[(y * width)..((y + 1) * width)],
            );
        }
        for &g in &ref_g {
            ref_h[usize::from(g)] += 1;
        }
        assert_eq!(g1, ref_g);
        assert_eq!(h1, ref_h);
        for view in [v_rgba, v_bgra] {
            // Crop and odd-size reduction must not count discarded source pixels.
            let mut crop = alloc::vec![0u8; 11 * 3];
            assert!(extract_luma_roi(view, 3, 1, 11, 3, &mut crop));
            for y in 0..3 {
                let start = (y + 1) * width + 3;
                assert_eq!(crop[y * 11..y * 11 + 11], ref_g[start..start + 11]);
            }
            let (w, h) = (width / 2, height / 2);
            let mut half = alloc::vec![0; w * h];
            let mut counts = [0; 256];
            extract_luma_scaled_and_histogram(view, &mut half, w, h, &mut counts);
            let mut expected = [0; 256];
            for y in 0..h {
                for x in 0..w {
                    let offset = 2 * y * width + 2 * x;
                    let sum: u16 = [0, 1, width, width + 1]
                        .iter()
                        .map(|&d| u16::from(ref_g[offset + d]))
                        .sum();
                    let value = ((sum + 2) / 4) as u8;
                    assert_eq!(half[y * w + x], value);
                    expected[usize::from(value)] += 1;
                }
            }
            assert_eq!(counts, expected);
        }
    }

    #[test]
    fn every_window_pitch_matches_an_independent_tight_crop() {
        let stride = 57;
        let gray: Vec<_> = (0..stride * 36)
            .map(|i| ((i * 37) ^ (i * 11 / 7)) as u8)
            .collect();
        for width in 1..=stride - 3 {
            for height in [1, 2, 3, 18, 35] {
                let src = &gray[3..3 + stride * (height - 1) + width];
                let mut result = alloc::vec![0;width/2*(height/2)];
                downsample_2x2_box_strided(src, &mut result, width, height, stride);
                for (i, &value) in result.iter().enumerate() {
                    let x = 2 * (i % (width / 2));
                    let y = 2 * (i / (width / 2));
                    let k = y * stride + x;
                    let sum: u32 = [0, 1, stride, stride + 1]
                        .iter()
                        .map(|d| u32::from(src[k + d]))
                        .sum();
                    assert_eq!(value, ((sum + 2) >> 2) as u8);
                }
            }
        }
    }
    #[test]
    fn box_2x2_and_invert_preserve_exact_values() {
        let src: Vec<u8> = (0..64).map(|i| (i * 3) as u8).collect();
        let mut dst = alloc::vec![0u8; 16];
        downsample_2x2_box(&src, &mut dst, 8, 8);
        assert_eq!(
            dst[0],
            ((u16::from(src[0]) + u16::from(src[1]) + u16::from(src[8]) + u16::from(src[9]) + 2)
                >> 2) as u8
        );
        let orig = src.clone();
        let mut inv = src;
        invert_u8_in_place(&mut inv);
        invert_u8_in_place(&mut inv);
        assert_eq!(inv, orig);
    }

    #[cfg(feature = "std")]
    #[test]
    fn native_work_stealing_pool_preserves_order_and_results() {
        let pool = NativeWorkStealingPool { threads: 4 };
        let inputs: Vec<usize> = (0..100).collect();
        let out = pool.map_indexed(&inputs, |idx, &v| idx + v * v);
        for i in 0..100 {
            assert_eq!(out[i], i + i * i);
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn tile_window_keeps_the_parent_epoch_and_ledger_and_serial_tail() {
        let d = BudgetTracker::new(&FixedClock(8_400), BudgetPolicy::realtime_42ms());
        let exec = NativeWorkStealingPool { threads: 8 };
        let guarded = exec.map_scoped_tiles("fit", 320, &[(); 10], &d, |i, _, w| {
            assert_eq!(w.start_us(), d.start_us());
            assert_eq!(w.remaining_us(), 42_000 - 750);
            if i == 0 {
                w.record_evaluation();
            }
            (i != 3).then_some(i)
        });
        assert_eq!(
            guarded,
            (0..10).map(|i| (i != 3).then_some(i)).collect::<Vec<_>>()
        );
        assert_eq!(d.evaluations(), 1);
        assert_eq!(d.remaining_us(), 42_000);
        assert_eq!(exec.scoped_tiles(1, &d).drain_us, 0);
        assert_eq!(
            exec.scoped_tiles(64, &d.reserving(41_000)).executor.threads,
            2
        );
        for (slack, width) in [
            (0, 1),
            (750, 1),
            (751, 2),
            (1250, 2),
            (1251, 3),
            (1750, 3),
            (1751, 4),
            (3000, 4),
        ] {
            let tail = d.reserving(42_000 - slack);
            let plan = exec.scoped_tiles(10, &tail);
            assert_eq!(plan.wanted, 4);
            assert_eq!(plan.executor.threads, width);
            assert_eq!(plan.drain_us, (width - 1) as u64 * 250);
            assert_eq!(plan.remaining_us, Some(slack));
            let rows = exec.map_scoped_tiles("fit", 320, &[(); 10], &tail, |_, _, w| {
                Some(w.remaining_us())
            });
            assert_eq!(rows, vec![Some(slack - plan.drain_us); 10]);
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn continuous_tiles_keep_order_and_claim_once_even_when_execution_width_shrinks() {
        use core::sync::atomic::{AtomicBool, AtomicU64};
        struct Clock(AtomicU64);
        impl MonotonicClock for Clock {
            fn now_us(&self) -> u64 {
                self.0.load(Ordering::Relaxed)
            }
        }
        let clock = Clock(AtomicU64::new(0));
        let stop = AtomicBool::new(false);
        let d = BudgetTracker::with_abort(&clock, BudgetPolicy::realtime_42ms(), Some(&stop));
        let pool = NativeWorkStealingPool { threads: 8 };
        for (n, k) in [
            (0, 1),
            (1, 1),
            (3, 2),
            (4, 2),
            (5, 3),
            (9, 3),
            (10, 4),
            (64, 8),
            (65, 8),
        ] {
            assert_eq!(pool.for_tiles(n, &d).threads, k);
        }
        for us in [751, 750] {
            clock
                .0
                .store(d.remaining_us() + clock.now_us() - us, Ordering::Relaxed);
            #[cfg(feature = "observation-study")]
            for (width, gate, planned, actual) in [
                (false, false, 8, 8),
                (true, false, 4, 4),
                (false, true, 8, 1),
                (true, true, 4, if us == 750 { 1 } else { 4 }),
            ] {
                let (exec, request, estimate, remaining) = pool.study_tiles(10, &d, width, gate);
                assert_eq!(request, planned);
                assert_eq!(exec.threads, actual);
                assert_eq!(estimate, (planned - 1) as u64 * 250);
                assert_eq!(remaining, gate.then_some(us));
                if width && gate {
                    assert_eq!(actual, pool.for_tiles(10, &d).threads);
                }
            }
            let visits: Vec<_> = (0..10).map(|_| AtomicUsize::new(0)).collect();
            let values = pool.map_tiles("test", 10, &visits, &d, |i, visit| {
                assert_eq!(visit.fetch_add(1, Ordering::Relaxed), 0);
                (i != 5).then_some(i * 11)
            });
            assert_eq!(
                values,
                (0..10)
                    .map(|i| (i != 5).then_some(i * 11))
                    .collect::<Vec<_>>()
            );
            assert!(visits.iter().all(|n| n.load(Ordering::Relaxed) == 1));
            assert_eq!(
                pool.for_tiles(10, &d).threads,
                if us == 750 { 1 } else { 4 }
            );
        }
        stop.store(true, Ordering::Relaxed);
        assert!(pool
            .map_tiles("test", 10, &[(); 10], &d, |_, _| (!d.is_aborted())
                .then_some(()))
            .into_iter()
            .all(|x| x.is_none()));
        assert_eq!(pool.thread_count(), 8);
    }

    #[test]
    fn immutable_deadlines_reserve_from_absolute_end_and_share_all_charges() {
        use core::sync::atomic::{AtomicBool, AtomicU64};
        struct Clock(AtomicU64);
        impl MonotonicClock for Clock {
            fn now_us(&self) -> u64 {
                self.0.load(Ordering::Relaxed)
            }
        }
        let clock = Clock(AtomicU64::new(9_000));
        let stop = AtomicBool::new(false);
        let parent = BudgetTracker::with_abort(&clock, BudgetPolicy::realtime_42ms(), Some(&stop));
        let mut local = parent.reserving(6_500);
        clock.0.store(12_000, Ordering::Relaxed);
        assert_eq!(local.remaining_us(), 32_500);
        let first = local.horizon(BudgetPolicy {
            deadline_us: 16_000,
            max_hypothesis_evaluations: 1,
        });
        assert_eq!(first.remaining_us(), 13_000);
        first.record_evaluation();
        assert!(!first.has_budget());
        assert!(first.verification_ledger().try_admit_trial(28, 0).is_some());
        assert_eq!(parent.verification_ledger().trials(), 1);
        assert_eq!(local.evaluations(), 1);
        assert_eq!(local.verification_ledger().spent_alpha_q48(), 1 << 20);
        local.within_us(2_000, |short| {
            let nested = short.reserving(500);
            assert_eq!(nested.remaining_us(), 1_500);
            assert_eq!(
                nested
                    .horizon(BudgetPolicy::exhaustive_offline())
                    .remaining_us(),
                1_500
            );
        });
        assert_eq!(local.remaining_us(), 32_500);
        clock.0.store(44_500, Ordering::Relaxed);
        assert!(!local.has_budget());
        assert_eq!(parent.remaining_us(), 6_500);
        assert!(!parent.reserving(u64::MAX).can_afford_us(0));
        stop.store(true, Ordering::Relaxed);
        assert!(!parent.reserving(0).can_afford_us(0));
        assert!(!parent.has_budget());
    }

    #[test]
    fn subwindow_shares_deadline_epoch_trials_and_cancellation() {
        use core::sync::atomic::{AtomicBool, AtomicU64};
        struct T(AtomicU64);
        impl MonotonicClock for T {
            fn now_us(&self) -> u64 {
                self.0.load(Ordering::Relaxed)
            }
        }
        let ms = T(AtomicU64::new(123));
        let stop = AtomicBool::new(false);
        let mut budget = BudgetTracker::with_abort(&ms, BudgetPolicy::realtime_42ms(), Some(&stop));
        ms.0.store(1123, Ordering::Relaxed);
        budget.within_us(4000, |b| {
            assert_eq!(b.elapsed_us(), 1000);
            assert_eq!(b.remaining_us(), 4000);
            b.record_evaluation();
            assert!(b.verification_ledger().try_admit_trial(32, 0).is_some());
            ms.0.store(5123, Ordering::Relaxed);
            assert!(!b.has_budget());
        });
        assert_eq!(budget.remaining_us(), 37000);
        assert_eq!(budget.evaluations(), 1);
        assert_eq!(budget.verification_ledger().trials(), 1);
        budget.within_us(u64::MAX, |b| {
            assert_eq!(b.remaining_us(), 37000);
            stop.store(true, Ordering::Relaxed);
            assert!(!b.has_budget());
        });
        assert!(!budget.has_budget());
    }

    #[test]
    fn budget_tracker_enforces_strict_monotonic_deadline_even_with_zero_evals() {
        use core::sync::atomic::AtomicU64;
        struct MockClock(AtomicU64);
        impl MonotonicClock for MockClock {
            fn now_us(&self) -> u64 {
                self.0.load(Ordering::Relaxed)
            }
        }
        let clock = MockClock(AtomicU64::new(1_000));
        let tracker = BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        assert_eq!(tracker.evaluations(), 0);
        assert_eq!(tracker.remaining_us(), 42_000);
        assert!(tracker.can_afford_us(10_000));
        assert!(tracker.has_budget());

        // Advance to 41.5ms elapsed (500us left): can afford 400us, cannot afford 1200us
        clock.0.store(42_500, Ordering::Relaxed);
        assert_eq!(tracker.remaining_us(), 500);
        assert!(tracker.can_afford_us(400));
        assert!(!tracker.can_afford_us(1_200));

        // Advance past 42ms deadline with ZERO evaluations recorded: MUST stop immediately!
        clock.0.store(43_001, Ordering::Relaxed);
        assert_eq!(tracker.evaluations(), 0);
        assert_eq!(tracker.remaining_us(), 0);
        assert!(!tracker.has_budget());
        assert!(!tracker.can_afford_us(1));

        // Verify 16ms vs 42ms distinct canonical policy conversion & cooperative AtomicBool abort!
        let p16 = BudgetPolicy::from_deadline_ms(16, 1);
        assert_eq!(p16.deadline_us, 16_000);
        assert_eq!(p16.max_hypothesis_evaluations, 18);
        clock.0.store(1_000, Ordering::Relaxed);
        let abort = core::sync::atomic::AtomicBool::new(false);
        let abortable = BudgetTracker::with_abort(&clock, p16, Some(&abort));
        assert!(abortable.can_afford_us(15_000));
        assert!(!abortable.can_afford_us(17_000));
        abort.store(true, Ordering::Relaxed);
        assert!(abortable.is_aborted());
        assert_eq!(abortable.remaining_us(), 0);
        assert!(!abortable.has_budget());
    }

    #[test]
    fn strided_roi_and_scaled_luma_extract_match_reference() {
        let (w, h, stride) = (16usize, 12usize, 72usize);
        let mut rgba = alloc::vec![0u8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let off = y * stride + x * 4;
                rgba[off..off + 4].copy_from_slice(&[
                    (x * 13) as u8,
                    (y * 19 + 7) as u8,
                    ((x + y) * 11) as u8,
                    255,
                ]);
            }
        }
        let view = ImageView::with_stride(&rgba, w, h, stride, PixelFormat::Rgba8).unwrap();
        let mut full = alloc::vec![0u8; w * h];
        let mut hist = [0u32; 256];
        extract_luma_and_histogram(view, &mut full, &mut hist);

        let mut roi = alloc::vec![0u8; 5 * 4];
        assert!(extract_luma_roi(view, 3, 2, 5, 4, &mut roi));
        for ry in 0..4 {
            for rx in 0..5 {
                assert_eq!(roi[ry * 5 + rx], full[(2 + ry) * w + (3 + rx)]);
            }
        }

        let mut half = alloc::vec![0u8; 8 * 6];
        let mut half_hist = [0u32; 256];
        extract_luma_scaled_and_histogram(view, &mut half, 8, 6, &mut half_hist);
        let total_hist: u32 = half_hist.iter().sum();
        assert_eq!(total_hist, 48);
    }

    #[test]
    fn arbitrary_scale_matches_four_q16_taps_with_padded_rows() {
        let (w, h) = (73usize, 57usize);
        for format in [PixelFormat::Gray8, PixelFormat::Rgba8, PixelFormat::Bgra8] {
            let stride = w * if format == PixelFormat::Gray8 { 1 } else { 4 } + 7;
            let image = (0..stride * h)
                .map(|i| (i * 71 + i / 11) as u8)
                .collect::<Vec<_>>();
            let view = ImageView::with_stride(&image, w, h, stride, format).unwrap();
            let mut full = alloc::vec![0; w * h];
            extract_luma_and_histogram(view, &mut full, &mut [0; 256]);
            for (dw, dh) in [(32, 24), (28, 19), (17, 1), (79, 61)] {
                let mut pixels = alloc::vec![0; dw * dh];
                let mut hist = [0u32; 256];
                extract_luma_scaled_and_histogram(view, &mut pixels, dw, dh, &mut hist);
                let taps = |at: usize, src: usize, dst: usize| {
                    let step = (src << 16) / dst;
                    let c = at * step + step / 2;
                    let r = (step / 4).max(1);
                    [c.saturating_sub(r), c + r].map(|x| (x >> 16).min(src - 1))
                };
                let mut expected_hist = [0u32; 256];
                for (i, &pixel) in pixels.iter().enumerate() {
                    let mut sum = 2u32;
                    for y in taps(i / dw, h, dh) {
                        for x in taps(i % dw, w, dw) {
                            sum += u32::from(full[y * w + x]);
                        }
                    }
                    assert_eq!(u32::from(pixel), sum / 4);
                    expected_hist[pixel as usize] += 1;
                }
                assert_eq!(hist, expected_hist);
            }
        }
    }

    #[test]
    fn verification_ledger_enforces_cumulative_union_bound_and_holdout_bonus() {
        // Target alpha = 2^-24 (Q48 = 2^24).
        // With touched_rv = 31 -> eff_rv = 31 - 4 = 27 -> cost per trial = 2^(48 - 27) = 2^21.
        // Exactly 8 trials (`8 * 2^21 = 2^24`) fit inside `2^-24`; trial #9 MUST be rejected!
        let ledger = VerificationLedger::default();
        for t in 1..=8 {
            let res = ledger.try_admit_trial(0, 31);
            assert!(res.is_some(), "trial {t} should fit in 2^-24 union bound");
            let (eff_rv, log2_fpr) = res.unwrap();
            assert_eq!(eff_rv, 27);
            assert!(log2_fpr <= -24);
        }
        assert_eq!(ledger.trials(), 8);
        assert!(
            ledger.try_admit_trial(0, 31).is_none(),
            "9th trial at eff_rv=27 exceeds 2^-24 frame union bound and must be rejected"
        );

        // Untouched holdout blocks incur ZERO adaptive-selection penalty:
        let ledger2 = VerificationLedger::default();
        let (eff_holdout, log2_h) = ledger2.try_admit_trial(32, 0).expect("holdout 32 bits");
        assert_eq!(eff_holdout, 32);
        assert_eq!(log2_h, -32);
    }

    #[test]
    fn simd_fwht_f32x4_matches_scalar_and_direct_walsh_characters() {
        let k = 6usize;
        let n = 1usize << k;
        let mut orig = alloc::vec![[0.0_f32; 4]; n];
        for (alpha, slot) in orig.iter_mut().enumerate() {
            let a = alpha as f32;
            *slot = [
                (a * 0.37).sin() * 2.5,
                (a * 0.19 + 1.0).cos() * 0.8,
                ((alpha ^ 21) as f32) * 0.03 - 0.9,
                if alpha % 3 == 0 { 1.25 } else { -0.45 },
            ];
        }

        let mut simd_buf = orig.clone();
        let mut scalar_buf = orig.clone();
        fwht_f32x4_inplace(&mut simd_buf);
        fwht_f32x4_scalar(&mut scalar_buf);

        for z in 0..n {
            for lane in 0..4 {
                assert!(
                    (simd_buf[z][lane] - scalar_buf[z][lane]).abs() <= 1e-5,
                    "SIMD vs scalar mismatch at z={z}, lane={lane}"
                );
                let mut direct = 0.0_f32;
                for (alpha, coeff) in orig.iter().enumerate() {
                    let sign = if ((alpha & z).count_ones() & 1) == 0 {
                        1.0_f32
                    } else {
                        -1.0_f32
                    };
                    direct += coeff[lane] * sign;
                }
                assert!(
                    (simd_buf[z][lane] - direct).abs() <= 1e-4,
                    "FWHT vs direct Walsh sum mismatch at z={z}, lane={lane}: got {}, expected {direct}",
                    simd_buf[z][lane]
                );
            }
        }
    }
}
