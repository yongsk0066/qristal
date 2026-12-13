//! Resident SIMD128 rescue kernels:
//! 1. Variogram + 4x4 Multi-Scale Block Variance Ratio gate (`should_attempt_rescue`)
//! 2. Separable 3x3 [1, 2, 1] binomial Gaussian denoiser (`denoise_3x3`)
//! 3. 3x3 unsharp contrast restorer (`unsharp_3x3`)
//! 4. Overflow-free Q8 Log-Domain Retinex Summed-Area Table binarizer (`log_retinex_threshold`)
//! 5. Separable (2r+1)x(2r+1) dark morphological closing (`morph_close_dark`)

fn valid_integral_input(w: usize, h: usize, input: usize, output: usize) -> bool {
    w > 0
        && h > 0
        && w.checked_mul(h).is_some_and(|n| n <= input && n <= output)
        && w.checked_add(1)
            .zip(h.checked_add(1))
            .and_then(|(a, b)| a.checked_mul(b))
            .is_some_and(|n| n <= isize::MAX as usize / 4)
}

/// `round(256 * ln(g + 8))` for `g in 0..=255`.
///
/// Maximum value is `1422` (`g = 255`), so `1280 * 1280 * 1422 = 2.33e9 < u32::MAX` (100% overflow-free!).
const fn build_log_q8_lut() -> [u16; 256] {
    // Const-compatible natural log via atanh series `ln(x) = 2 * sum_{k=0..} y^(2k+1)/(2k+1)` where `y = (x-1)/(x+1)`
    let mut lut = [0u16; 256];
    let mut g = 0usize;
    while g < 256 {
        let mut x = (g + 8) as f64;
        let mut shift = 0.0;
        // Scale into [0.75, 1.5] by powers of 2 for rapid atanh convergence
        while x > 1.5 {
            x *= 0.5;
            shift += core::f64::consts::LN_2;
        }
        let y = (x - 1.0) / (x + 1.0);
        let y2 = y * y;
        let mut term = y;
        let mut sum = 0.0;
        let mut k = 1u32;
        while k <= 25 {
            sum += term / (k as f64);
            term *= y2;
            k += 2;
        }
        let ln_val = shift + 2.0 * sum;
        lut[g] = (ln_val * 256.0 + 0.5) as u16;
        g += 1;
    }
    lut
}

static LOG_Q8: [u16; 256] = build_log_q8_lut();

/// `round(255.0 * (g / 255.0)^0.45)` via Newton square-root approximation (`x^0.45 ≈ sqrt(x) * x^-0.05`)
/// to de-quantize deep shadows (`g = 8 -> 53`, `g = 16 -> 73`) without floating-point libm in `const fn`.
const fn build_gamma_045_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    let mut g = 1usize;
    while g < 256 {
        let x = (g as f64) / 255.0;
        // Compute ln(x) via atanh series and exp(0.45 * ln(x)) via Taylor series
        let mut t = x;
        let mut sh = 0.0;
        while t < 0.75 {
            t *= 2.0;
            sh -= core::f64::consts::LN_2;
        }
        let y = (t - 1.0) / (t + 1.0);
        let y2 = y * y;
        let mut term = y;
        let mut s = 0.0;
        let mut k = 1u32;
        while k <= 25 {
            s += term / (k as f64);
            term *= y2;
            k += 2;
        }
        let e_arg = 0.45 * (sh + 2.0 * s);
        let mut exp_s = 1.0;
        let mut p = 1.0;
        let mut n = 1u32;
        while n <= 18 {
            p *= e_arg / (n as f64);
            exp_s += p;
            n += 1;
        }
        let v = (exp_s * 255.0 + 0.5) as i32;
        lut[g] = if v < 0 {
            0
        } else if v > 255 {
            255
        } else {
            v as u8
        };
        g += 1;
    }
    lut
}

static GAMMA_045: [u8; 256] = build_gamma_045_lut();

pub fn compute_scene_signature(
    gray: &[u8],
    binary: &[u8],
    width: usize,
    height: usize,
) -> [f64; 14] {
    // Layout of returned [f64; 14]:
    // [0]=min, [1]=max, [2]=mean, [3]=contrast_span, [4]=detrended_std,
    // [5]=shadow_gradient, [6]=anisotropy, [7]=compressed_axis_angle_rad,
    // [8]=roi_x0, [9]=roi_y0, [10]=roi_x1, [11]=roi_y1,
    // [12]=variogram_ratio, [13]=is_structured (1.0 or 0.0)
    let total = width.saturating_mul(height);
    if total < 144 || gray.len() < total || binary.len() < total {
        return [0.0; 14];
    }

    // Coprime odd stride (`| 1`) guarantees samples never alias onto a single column `x = 0`
    // when `width` is a power of two (`512x512 => 262144 / 512 = 512 == width`!).
    let step = (total / 512).max(1) | 1;
    let mut min_g = 255u8;
    let mut max_g = 0u8;
    let mut sum_g = 0u64;
    let mut dark_count = 0u32;
    let mut transitions = 0u32;
    let mut samples = 0u32;
    let mut prev_bin = binary[0];
    let mut lag1_sum = 0u64;
    let mut lag16_sum = 0u64;
    let mut lag_count = 0u32;
    let mut max_step = 0u8;

    // Exact least-squares plane-fit accumulators (two-moment centered covariance)
    let wf = (width.max(2) - 1) as f64;
    let hf = (height.max(2) - 1) as f64;
    let mut sum_nx = 0.0f64;
    let mut sum_ny = 0.0f64;
    let mut sum_nx2 = 0.0f64;
    let mut sum_ny2 = 0.0f64;
    let mut sum_nxg = 0.0f64;
    let mut sum_nyg = 0.0f64;
    let mut sum_gf = 0.0f64;

    let mut i = 0;
    while i < total {
        let g = gray[i];
        let gf = f64::from(g);
        if g < min_g {
            min_g = g;
        }
        if g > max_g {
            max_g = g;
        }
        sum_g += u64::from(g);
        sum_gf += gf;
        let px = (i % width) as f64;
        let py = (i / width) as f64;
        let nx = 2.0 * (px / wf) - 1.0;
        let ny = 2.0 * (py / hf) - 1.0;
        sum_nx += nx;
        sum_ny += ny;
        sum_nx2 += nx * nx;
        sum_ny2 += ny * ny;
        sum_nxg += nx * gf;
        sum_nyg += ny * gf;

        if i + 16 < total {
            let d1 = gray[i + 1].abs_diff(g);
            if d1 > max_step {
                max_step = d1;
            }
            lag1_sum += u64::from(d1);
            lag16_sum += u64::from(gray[i + 16].abs_diff(g));
            lag_count += 1;
        }
        let b = binary[i];
        if b == 0 {
            dark_count += 1;
        }
        if b != prev_bin {
            transitions += 1;
        }
        prev_bin = b;
        samples += 1;
        i += step;
    }

    let n_samp = f64::from(samples.max(1));
    let mean_g = sum_gf / n_samp;
    let mean_nx = sum_nx / n_samp;
    let mean_ny = sum_ny / n_samp;
    let var_nx = sum_nx2 - n_samp * mean_nx * mean_nx;
    let var_ny = sum_ny2 - n_samp * mean_ny * mean_ny;
    let slope_x = if var_nx > 1e-6 {
        (sum_nxg - n_samp * mean_nx * mean_g) / var_nx
    } else {
        0.0
    };
    let slope_y = if var_ny > 1e-6 {
        (sum_nyg - n_samp * mean_ny * mean_g) / var_ny
    } else {
        0.0
    };
    let plane_c = mean_g - slope_x * mean_nx - slope_y * mean_ny;
    let shadow_grad = 2.0 * slope_x.hypot(slope_y);

    // Sparse 2x2 Gradient Structure Tensor + Active ROI
    let g_step = if total > 260_000 { 4 } else { 2 };
    let mut jxx = 0.0f64;
    let mut jxy = 0.0f64;
    let mut jyy = 0.0f64;
    let mut rx0 = width;
    let mut ry0 = height;
    let mut rx1 = 0usize;
    let mut ry1 = 0usize;
    let mut active_cnt = 0u32;
    let mut y = 1usize;
    while y + 1 < height {
        let row = y * width;
        let mut x = 1usize;
        while x + 1 < width {
            let gx = f64::from(gray[row + x + 1]) - f64::from(gray[row + x - 1]);
            let gy = f64::from(gray[row + width + x]) - f64::from(gray[row - width + x]);
            let g2 = gx * gx + gy * gy;
            if g2 >= 196.0 {
                jxx += gx * gx;
                jxy += gx * gy;
                jyy += gy * gy;
                active_cnt += 1;
                rx0 = rx0.min(x);
                rx1 = rx1.max(x);
                ry0 = ry0.min(y);
                ry1 = ry1.max(y);
            }
            x += g_step;
        }
        y += g_step;
    }

    let (anisotropy, angle_rad, fx0, fy0, fx1, fy1) =
        if active_cnt >= 20 && rx1 > rx0 + 6 && ry1 > ry0 + 6 {
            let tr = jxx + jyy;
            let df = jxx - jyy;
            let disc = (df * df + 4.0 * jxy * jxy).sqrt();
            let l1 = 0.5 * (tr + disc);
            let l2 = (0.5 * (tr - disc)).max(1e-6);
            let pad_x = (((rx1 - rx0) as f64) * 0.1).round() as usize + 12;
            let pad_y = (((ry1 - ry0) as f64) * 0.1).round() as usize + 12;
            (
                (l1 / l2).sqrt(),
                0.5 * (2.0 * jxy).atan2(df),
                rx0.saturating_sub(pad_x),
                ry0.saturating_sub(pad_y),
                (rx1 + pad_x).min(width - 1),
                (ry1 + pad_y).min(height - 1),
            )
        } else {
            (
                1.0,
                core::f64::consts::FRAC_PI_2,
                0,
                0,
                width - 1,
                height - 1,
            )
        };

    // Plane-Detrended 4x4 vs 1x1 Multi-Scale Block Variance Ratio!
    let bx_count = width / 4;
    let by_count = height / 4;
    let total_blocks = bx_count * by_count;
    let mut detrended_std = 0.0f64;
    let mut detrended_scale_ratio = 2.0f64;
    if total_blocks >= 16 {
        let b_step = (total_blocks / 128).max(1) | 1;
        let mut sum_b = 0.0f64;
        let mut sum_b2 = 0.0f64;
        let mut sum_p = 0.0f64;
        let mut sum_p2 = 0.0f64;
        let mut n_blocks = 0u32;
        let mut bi = 0;
        while bi < total_blocks {
            let bx = (bi % bx_count) * 4;
            let by = (bi / bx_count) * 4;
            let mut b_acc = 0.0f64;
            for dy in 0..4 {
                let py = (by + dy) as f64;
                let ny = 2.0 * (py / hf) - 1.0;
                let row = (by + dy) * width + bx;
                for dx in 0..4 {
                    let px = (bx + dx) as f64;
                    let nx = 2.0 * (px / wf) - 1.0;
                    // Subtract exact least-squares linear illumination plane P(x,y)
                    let plane = plane_c + slope_x * nx + slope_y * ny;
                    let res = f64::from(gray[row + dx]) - plane;
                    b_acc += res;
                    sum_p += res;
                    sum_p2 += res * res;
                }
            }
            let bm = b_acc * 0.0625;
            sum_b += bm;
            sum_b2 += bm * bm;
            n_blocks += 1;
            bi += b_step;
        }
        let nf = f64::from(n_blocks);
        let np = nf * 16.0;
        let mean_b = sum_b / nf;
        let var_b = (sum_b2 / nf - mean_b * mean_b).max(0.0);
        let mean_p = sum_p / np;
        let var_p = (sum_p2 / np - mean_p * mean_p).max(1e-6);
        detrended_std = var_p.sqrt();
        detrended_scale_ratio = (16.0 * var_b) / var_p;
    }

    let _ = sum_g;
    let span = f64::from(max_g.saturating_sub(min_g));
    let dark_ratio = f64::from(dark_count) / n_samp;
    let variogram_ratio = if lag_count > 0 {
        (lag16_sum as f64) / (lag1_sum.max(1) as f64)
    } else {
        1.5
    };
    let transition_rate = f64::from(transitions) / n_samp;

    let mut is_structured = span >= 14.0
        && max_step >= 8
        && (detrended_std >= 3.2 || (active_cnt >= 35 && span >= 48.0))
        && ((0.002..=0.998).contains(&dark_ratio) || (active_cnt >= 40 && span >= 60.0))
        && (transitions >= 2 || active_cnt >= 40);
    if variogram_ratio < 0.25 && (dark_ratio - 0.5).abs() < 0.05 {
        is_structured = false;
    }
    if transition_rate > 0.36 && variogram_ratio < 1.18 && detrended_scale_ratio < 1.34 {
        is_structured = false;
    }

    [
        f64::from(min_g),
        f64::from(max_g),
        mean_g,
        span,
        detrended_std,
        shadow_grad,
        anisotropy,
        angle_rad,
        fx0 as f64,
        fy0 as f64,
        fx1 as f64,
        fy1 as f64,
        variogram_ratio,
        if is_structured { 1.0 } else { 0.0 },
    ]
}

pub fn denoise_3x3(src: &[u8], tmp: &mut Vec<u16>, dst: &mut [u8], width: usize, height: usize) {
    let _ = denoise_3x3_until(src, tmp, dst, width, height, None);
}
pub(crate) fn denoise_3x3_until(
    src: &[u8],
    tmp: &mut Vec<u16>,
    dst: &mut [u8],
    width: usize,
    height: usize,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> bool {
    let Some(pixels) = width.checked_mul(height) else {
        return false;
    };
    if src.len() < pixels || dst.len() < pixels {
        return false;
    }
    if width < 3 || height < 3 {
        dst[..pixels].copy_from_slice(&src[..pixels]);
        return true;
    }
    tmp.resize(pixels, 0);

    for y in 0..height {
        if y % 16 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
            return false;
        }
        let off = y * width;
        let srow = &src[off..off + width];
        let trow = &mut tmp[off..off + width];
        trow[0] = u16::from(srow[0]) * 3 + u16::from(srow[1]);
        for x in 1..(width - 1) {
            trow[x] = u16::from(srow[x - 1]) + (u16::from(srow[x]) << 1) + u16::from(srow[x + 1]);
        }
        trow[width - 1] = u16::from(srow[width - 2]) + u16::from(srow[width - 1]) * 3;
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let round8 = u16x8_splat(8);
        for y in 0..height {
            if y % 16 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
                return false;
            }
            let r0 = if y > 0 { (y - 1) * width } else { 0 };
            let r1 = y * width;
            let r2 = (y + 1).min(height - 1) * width;
            let mut x = 0;
            while x + 8 <= width {
                unsafe {
                    let v0 = v128_load(tmp.as_ptr().add(r0 + x) as *const v128);
                    let v1 = v128_load(tmp.as_ptr().add(r1 + x) as *const v128);
                    let v2 = v128_load(tmp.as_ptr().add(r2 + x) as *const v128);
                    let sum = u16x8_add(u16x8_add(v0, v2), u16x8_add(u16x8_shl(v1, 1), round8));
                    let res = u16x8_shr(sum, 4);
                    let packed = u8x16_narrow_i16x8(res, res);
                    let lo = u64x2_extract_lane::<0>(packed);
                    core::ptr::write_unaligned(dst.as_mut_ptr().add(r1 + x) as *mut u64, lo);
                }
                x += 8;
            }
            while x < width {
                dst[r1 + x] = ((tmp[r0 + x] + (tmp[r1 + x] << 1) + tmp[r2 + x] + 8) >> 4) as u8;
                x += 1;
            }
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for y in 0..height {
            if y % 16 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
                return false;
            }
            let r0 = if y > 0 { (y - 1) * width } else { 0 };
            let r1 = y * width;
            let r2 = (y + 1).min(height - 1) * width;
            for x in 0..width {
                dst[r1 + x] = ((tmp[r0 + x] + (tmp[r1 + x] << 1) + tmp[r2 + x] + 8) >> 4) as u8;
            }
        }
    }
    true
}

/// Threshold and reflectance share the same log integral. The coarse
/// windows remain distinct. Fusion only shares *identical* samples.
pub fn log_retinex_threshold(
    gray: &[u8],
    integral: &mut Vec<u32>,
    binary: &mut [u8],
    threshold: &mut [f32],
    width: usize,
    height: usize,
    window_radius: usize,
    log_drop_q8: u32,
) {
    let _ = retinex::<false, true>(
        gray,
        integral,
        &mut [],
        binary,
        threshold,
        width,
        height,
        window_radius,
        log_drop_q8,
        None,
    );
}

pub fn intrinsic_retinex_gray(
    gray: &[u8],
    integral: &mut Vec<u32>,
    out: &mut [u8],
    width: usize,
    height: usize,
) {
    let _ = retinex::<true, false>(
        gray,
        integral,
        out,
        &mut [],
        &mut [],
        width,
        height,
        1,
        87,
        None,
    );
}

pub(crate) fn retinex<const REFLECT: bool, const THRESHOLD: bool>(
    gray: &[u8],
    integral: &mut Vec<u32>,
    out: &mut [u8],
    binary: &mut [u8],
    threshold: &mut [f32],
    width: usize,
    height: usize,
    window_radius: usize,
    drop_q8: u32,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> bool {
    if !valid_integral_input(width, height, gray.len(), gray.len())
        || (REFLECT && out.len() < width * height)
        || (THRESHOLD && binary.len().min(threshold.len()) < width * height)
    {
        return false;
    }
    let stride = width + 1;
    integral.resize(stride * (height + 1), 0);
    integral[..stride].fill(0);
    for y in 0..height {
        if y % 16 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
            return false;
        }
        let mut sum = 0u32;
        let prev = y * stride;
        integral[prev + stride] = 0;
        for x in 0..width {
            sum = sum.wrapping_add(u32::from(LOG_Q8[usize::from(gray[y * width + x])]));
            integral[prev + stride + x + 1] = integral[prev + x + 1].wrapping_add(sum);
        }
    }
    static LINEAR: std::sync::OnceLock<[f32; 1536]> = std::sync::OnceLock::new();
    let linear = LINEAR.get_or_init(|| {
        core::array::from_fn(|i| ((i as f32 * (1. / 256.)).exp() - 8.).clamp(0., 255.))
    });
    let rc = (width.min(height) / 9).clamp(14, 64);
    let rt = window_radius.clamp(1, width.max(height));
    let rf = (width.min(height) / 48).clamp(4, 10);
    let tau = drop_q8.min(1536) as i32 + 28;
    for y in 0..height {
        if y % 8 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
            return false;
        }
        let rows = |r: usize| {
            let lo = y.saturating_sub(r);
            let hi = (y + r + 1).min(height);
            (lo * stride, hi * stride, (hi - lo) as u32, r)
        };
        let fine = rows(rf.min(rc));
        let coarse = rows(rc);
        let tight = rows(rf.min(rt));
        let threshold_rows = rows(rt);
        for x in 0..width {
            let mean = |(lo, hi, h, r): (usize, usize, u32, usize)| {
                let a = x.saturating_sub(r);
                let b = (x + r + 1).min(width);
                let sum = integral[hi + b]
                    .wrapping_add(integral[lo + a])
                    .wrapping_sub(integral[lo + b])
                    .wrapping_sub(integral[hi + a]);
                (sum / ((b - a) as u32 * h)) as i32
            };
            let i = y * width + x;
            let pix = i32::from(LOG_Q8[usize::from(gray[i])]);
            let f = mean(fine);
            if REFLECT {
                let local = f + (mean(coarse) - f).clamp(-115, 115);
                out[i] = (185 + (((pix - local) * 180) >> 8)).clamp(0, 255) as u8;
            }
            if THRESHOLD {
                let small = if tight.3 == fine.3 { f } else { mean(tight) };
                let local = small + (mean(threshold_rows) - small).clamp(-tau, tau);
                let cut = (local.max(0) as u32).saturating_sub(drop_q8);
                binary[i] = if pix < cut as i32 { 0 } else { 255 };
                threshold[i] = linear[(cut as usize).min(linear.len() - 1)];
            }
        }
    }
    true
}
/// Dual-Slope Sigmoidal HDR Intrinsic Operator (`bright_spots`, `brightness`, `glare`):
/// Simultaneously stretches spotlight-saturated highlight bloom (`local_mean > 170`, subtracting local
/// halation pedestal) and de-quantizes deep shadow bands (`local_mean < 70` via `GAMMA_045`) in one SAT pass!
pub fn dual_tone_hdr_gray(
    gray: &[u8],
    integral: &mut Vec<u32>,
    out_gray: &mut [u8],
    width: usize,
    height: usize,
) {
    let _ = dual_tone_hdr_gray_until(gray, integral, out_gray, width, height, None);
}
pub(crate) fn dual_tone_hdr_gray_until(
    gray: &[u8],
    integral: &mut Vec<u32>,
    out_gray: &mut [u8],
    width: usize,
    height: usize,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> bool {
    if !valid_integral_input(width, height, gray.len(), out_gray.len()) {
        return false;
    }
    let stride = width + 1;
    integral.resize(stride * (height + 1), 0);
    integral[..stride].fill(0);
    for y in 0..height {
        if y % 16 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
            return false;
        }
        let mut row_sum = 0u32;
        let src_off = y * width;
        let prev_off = y * stride;
        let cur_off = (y + 1) * stride;
        integral[cur_off] = 0;
        for x in 0..width {
            row_sum = row_sum.wrapping_add(u32::from(gray[src_off + x]));
            integral[cur_off + x + 1] = integral[prev_off + x + 1].wrapping_add(row_sum);
        }
    }

    let r_loc = (width.min(height) / 18).clamp(8, 36);
    for y in 0..height {
        if y % 16 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
            return false;
        }
        let y0 = y.saturating_sub(r_loc);
        let y1 = (y + r_loc + 1).min(height);
        let r0 = y0 * stride;
        let r1 = y1 * stride;
        let dy = (y1 - y0) as u32;
        let off = y * width;
        for x in 0..width {
            let x0 = x.saturating_sub(r_loc);
            let x1 = (x + r_loc + 1).min(width);
            let area = ((x1 - x0) as u32) * dy;
            let sum = integral[r1 + x1]
                .wrapping_add(integral[r0 + x0])
                .wrapping_sub(integral[r0 + x1])
                .wrapping_sub(integral[r1 + x0]);
            let mean = (sum / area) as i32;
            let g = gray[off + x];
            let gi = i32::from(g);

            let out_val = if mean >= 172 {
                // Spotlight / glare bloom zone: stretch `[mean - 36 .. 255]` across `[16 .. 250]`
                let span = (258 - mean).max(14);
                176 + ((gi - mean) * 210) / span
            } else if mean <= 68 {
                // Deep under-exposed shadow zone: gamma-lift around local shadow mean
                let g_lift = i32::from(GAMMA_045[usize::from(g)]);
                let m_lift = i32::from(GAMMA_045[mean.clamp(0, 255) as usize]);
                148 + ((g_lift - m_lift) * 220) / 64
            } else {
                148 + ((gi - mean) * 185) / 96
            };
            out_gray[off + x] = out_val.clamp(0, 255) as u8;
        }
    }
    true
}

fn morph_pass_dark(
    src: &[u8],
    horiz: &mut [u8],
    dst: &mut [u8],
    width: usize,
    height: usize,
    radius: usize,
    dilate: bool,
) {
    // Dark foreground = 0, white background = 255:
    // Dilating dark = min over neighborhood; Eroding dark = max over neighborhood!
    for y in 0..height {
        let off = y * width;
        let row = &src[off..off + width];
        let hrow = &mut horiz[off..off + width];
        for x in 0..width {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(width - 1);
            if dilate {
                let mut v = 255u8;
                for &p in &row[x0..=x1] {
                    if p == 0 {
                        v = 0;
                        break;
                    }
                }
                hrow[x] = v;
            } else {
                let mut v = 0u8;
                for &p in &row[x0..=x1] {
                    if p == 255 {
                        v = 255;
                        break;
                    }
                }
                hrow[x] = v;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        for y in 0..height {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(height - 1);
            let out_off = y * width;
            let mut x = 0;
            while x + 16 <= width {
                unsafe {
                    let mut acc = v128_load(horiz.as_ptr().add(y0 * width + x) as *const v128);
                    for sy in (y0 + 1)..=y1 {
                        let v = v128_load(horiz.as_ptr().add(sy * width + x) as *const v128);
                        acc = if dilate {
                            u8x16_min(acc, v)
                        } else {
                            u8x16_max(acc, v)
                        };
                    }
                    v128_store(dst.as_mut_ptr().add(out_off + x) as *mut v128, acc);
                }
                x += 16;
            }
            while x < width {
                let mut acc = horiz[y0 * width + x];
                for sy in (y0 + 1)..=y1 {
                    let v = horiz[sy * width + x];
                    acc = if dilate { acc.min(v) } else { acc.max(v) };
                }
                dst[out_off + x] = acc;
                x += 1;
            }
        }
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for y in 0..height {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(height - 1);
            let out_off = y * width;
            for x in 0..width {
                let mut acc = horiz[y0 * width + x];
                for sy in (y0 + 1)..=y1 {
                    let v = horiz[sy * width + x];
                    acc = if dilate { acc.min(v) } else { acc.max(v) };
                }
                dst[out_off + x] = acc;
            }
        }
    }
}

pub fn morph_close_dark(
    src: &[u8],
    scratch1: &mut Vec<u8>,
    scratch2: &mut Vec<u8>,
    dst: &mut [u8],
    width: usize,
    height: usize,
    radius: usize,
) {
    let Some(pixels) = width.checked_mul(height) else {
        return;
    };
    if src.len() < pixels || dst.len() < pixels || radius > width.max(height) {
        return;
    }
    if radius == 0 || width < 5 || height < 5 {
        dst[..pixels].copy_from_slice(&src[..pixels]);
        return;
    }
    scratch1.resize(pixels, 0);
    scratch2.resize(pixels, 0);
    // Pass 1: dilate dark (src -> scratch2 via scratch1)
    morph_pass_dark(src, scratch1, scratch2, width, height, radius, true);
    // Pass 2: erode dark (scratch2 -> dst via scratch1)
    morph_pass_dark(scratch2, scratch1, dst, width, height, radius, false);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_q8_lut_matches_exact_ln_and_never_overflows() {
        for g in [0usize, 1, 16, 64, 128, 255] {
            let expected = (((g + 8) as f64).ln() * 256.0).round() as u16;
            assert!(
                LOG_Q8[g].abs_diff(expected) <= 1,
                "g={g}: got {}, exp {expected}",
                LOG_Q8[g]
            );
        }
        assert!(u64::from(LOG_Q8[255]) * (1280 * 1280) < u64::from(u32::MAX));
    }

    #[test]
    fn malformed_dimensions_never_copy_partial_frames() {
        for (w, h) in [(0, 3), (1, 4), (8, 8), (usize::MAX, 9)] {
            let mut dst = [22; 4];
            denoise_3x3(&[1; 3], &mut Vec::new(), &mut dst, w, h);
            morph_close_dark(&[1; 3], &mut Vec::new(), &mut Vec::new(), &mut dst, w, h, 1);
            log_retinex_threshold(
                &[1; 3],
                &mut Vec::new(),
                &mut dst,
                &mut [0.; 4],
                w,
                h,
                4,
                15,
            );
            dual_tone_hdr_gray(&[1; 3], &mut Vec::new(), &mut dst, w, h);
            intrinsic_retinex_gray(&[1; 3], &mut Vec::new(), &mut dst, w, h);
            assert_eq!(dst, [22; 4]);
        }
    }

    #[test]
    fn denoise_and_morph_preserve_constants_and_close_gaps() {
        let mut tmp = Vec::new();
        let src = vec![120u8; 64];
        let mut dst = vec![0u8; 64];
        denoise_3x3(&src, &mut tmp, &mut dst, 8, 8);
        assert!(dst.iter().all(|&v| v == 120));

        // 1px white hole inside a dark 5x5 square should be closed by radius=1
        let mut bin = vec![255u8; 9 * 9];
        for y in 2..7 {
            for x in 2..7 {
                bin[y * 9 + x] = 0;
            }
        }
        bin[4 * 9 + 4] = 255;
        let mut s1 = Vec::new();
        let mut s2 = Vec::new();
        let mut closed = vec![0u8; 9 * 9];
        morph_close_dark(&bin, &mut s1, &mut s2, &mut closed, 9, 9, 1);
        assert_eq!(closed[4 * 9 + 4], 0);
        assert_eq!(closed[0], 255);
    }

    #[test]
    fn rescue_gate_rejects_uniform_and_passes_structured() {
        let flat_g = vec![128u8; 32 * 32];
        let flat_b = vec![255u8; 32 * 32];
        assert!(compute_scene_signature(&flat_g, &flat_b, 32, 32)[13] < 0.5);

        let mut g = vec![240u8; 64 * 64];
        let mut b = vec![255u8; 64 * 64];
        for y in 12..52 {
            for x in 12..52 {
                if ((x / 5) + (y / 7)) % 2 == 0 {
                    g[y * 64 + x] = 20;
                    b[y * 64 + x] = 0;
                }
            }
        }
        assert!(compute_scene_signature(&g, &b, 64, 64)[13] > 0.5);

        // Sloped dark-desk illumination ramp + IID pseudo-random noise (`mc-neg-039` physics)
        // must be rejected after 1st-order plane detrending!
        let (nw, nh) = (128, 128);
        let mut ramp_g = vec![0u8; nw * nh];
        let mut ramp_b = vec![0u8; nw * nh];
        let mut seed = 842_924_469u32;
        for y in 0..nh {
            for x in 0..nw {
                seed = seed.wrapping_add(0x6d2b_79f5);
                let mut t = (seed ^ (seed >> 15)).wrapping_mul(1 | seed);
                t = (t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t))) ^ t;
                let u = (f64::from(t ^ (t >> 14)) / 4_294_967_296.0) - 0.5;
                let base = 22.0 + 16.0 * (x as f64 / nw as f64) + 12.0 * (y as f64 / nh as f64);
                let val = (base + u * 36.0).round().clamp(0.0, 255.0) as u8;
                ramp_g[y * nw + x] = val;
                ramp_b[y * nw + x] = if val < base as u8 { 0 } else { 255 };
            }
        }
        assert!(compute_scene_signature(&ramp_g, &ramp_b, nw, nh)[13] < 0.5);
    }
}
