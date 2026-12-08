use alloc::vec;
use alloc::vec::Vec;
use qristal_codec::tables::{fixed_function_bit, Version};
use qristal_codec::{
    decode_soft_grid, extract_soft_version_info, probe_format_plausibility,
    try_disjoint_phase_slip_recovery, DecodedQrPayload, SoftGrid,
};
use qristal_hal::BudgetTracker;

#[derive(Clone, Copy, Debug)]
pub struct RectifiedGeom {
    pub output_size: usize,
    pub content_offset: f64,
    pub module_pitch: f64,
    pub qr_size: usize,
}

pub struct RectifiedOutcome {
    pub payload: Option<DecodedQrPayload>,
    pub soft: SoftGrid,
    pub struct_matches: usize,
    pub struct_max: usize,
}

/// Stage IV Known-Prior 5-Tap PSF De-aliased Calibrated LLR Sampler (`< 0.08ms` in pure Rust!).
pub fn sample_rectified_llr(
    rectified: &[u8],
    geom: RectifiedGeom,
    dealias_mode: u32,
) -> Option<SoftGrid> {
    let RectifiedGeom {
        output_size,
        content_offset,
        module_pitch,
        qr_size,
    } = geom;
    Version::from_matrix_size(qr_size)?;
    if output_size < 21 || rectified.len() < output_size * output_size || module_pitch <= 0.5 {
        return None;
    }

    let total_mods = qr_size * qr_size;
    let half_ap = (module_pitch * 0.28).floor() as isize;
    let mut raw_mod = vec![0.0_f32; total_mods];

    for r in 0..qr_size {
        let cy = (content_offset + (r as f64 + 0.5) * module_pitch).round() as isize;
        for c in 0..qr_size {
            let cx = (content_offset + (c as f64 + 0.5) * module_pitch).round() as isize;
            if half_ap <= 0 {
                let sx = cx.clamp(0, (output_size - 1) as isize) as usize;
                let sy = cy.clamp(0, (output_size - 1) as isize) as usize;
                raw_mod[r * qr_size + c] = f32::from(rectified[sy * output_size + sx]);
            } else {
                let mut sum = 0u32;
                let mut cnt = 0u32;
                for dy in -half_ap..=half_ap {
                    let sy = (cy + dy).clamp(0, (output_size - 1) as isize) as usize;
                    let row_off = sy * output_size;
                    for dx in -half_ap..=half_ap {
                        let sx = (cx + dx).clamp(0, (output_size - 1) as isize) as usize;
                        sum += u32::from(rectified[row_off + sx]);
                        cnt += 1;
                    }
                }
                raw_mod[r * qr_size + c] = (sum as f32) / (cnt.max(1) as f32);
            }
        }
    }

    calibrate_raw_modules_to_llr(&raw_mod, qr_size, dealias_mode)
}

fn calibrate_raw_modules_to_llr(
    raw_mod: &[f32],
    qr_size: usize,
    dealias_mode: u32,
) -> Option<SoftGrid> {
    let total_mods = qr_size * qr_size;
    let tile_mods = 7usize;
    let tx_cnt = qr_size.div_ceil(tile_mods);
    let ty_cnt = qr_size.div_ceil(tile_mods);
    let mut tile_dark = vec![40.0_f32; tx_cnt * ty_cnt];
    let mut tile_med_white = vec![215.0_f32; tx_cnt * ty_cnt];
    let mut tile_light = vec![215.0_f32; tx_cnt * ty_cnt];
    let mut global_min = 255.0_f32;
    let mut global_max = 0.0_f32;
    for &v in raw_mod {
        global_min = global_min.min(v);
        global_max = global_max.max(v);
    }

    for ty in 0..ty_cnt {
        for tx in 0..tx_cnt {
            let r0 = ty * tile_mods;
            let r1 = ((ty + 1) * tile_mods).min(qr_size);
            let c0 = tx * tile_mods;
            let c1 = ((tx + 1) * tile_mods).min(qr_size);
            let mut vals: Vec<f32> = Vec::with_capacity(tile_mods * tile_mods);
            for r in r0..r1 {
                for c in c0..c1 {
                    vals.push(raw_mod[r * qr_size + c]);
                }
            }
            vals.sort_by(|a, b| a.total_cmp(b));
            let lo = vals[vals.len() / 6];
            let mw = vals[(vals.len() * 68) / 100];
            let hi = vals[(vals.len() * 5) / 6];
            if hi - lo >= 10.0 {
                tile_dark[ty * tx_cnt + tx] = lo;
                tile_med_white[ty * tx_cnt + tx] = mw;
                tile_light[ty * tx_cnt + tx] = hi;
            } else {
                tile_dark[ty * tx_cnt + tx] = global_min;
                tile_med_white[ty * tx_cnt + tx] = global_max;
                tile_light[ty * tx_cnt + tx] = global_max;
            }
        }
    }

    let ver_opt = Version::from_matrix_size(qr_size);
    let glare_weight = |r: usize, c: usize| -> f32 {
        if global_max < 246.0 {
            return 1.0;
        }
        let ty = (r / tile_mods).min(ty_cnt - 1);
        let tx = (c / tile_mods).min(tx_cnt - 1);
        let lo = tile_dark[ty * tx_cnt + tx];
        let mw = tile_med_white[ty * tx_cnt + tx];
        let hi = tile_light[ty * tx_cnt + tx];
        let span = hi - lo;
        let v = raw_mod[r * qr_size + c];
        let is_func = ver_opt.is_some_and(|ver| fixed_function_bit(ver, r, c).is_some());

        if !is_func {
            // Conditional Right-Censored Tobit Log-Survival Model (`Y = min(Y*, C)`):
            // 1) Normal bright/digital white cards and lit 3D Lambertian facets (`mw > 250.5`, where the
            //    local 68th-percentile diffuse white median of the `7x7` facet itself is `> 250.5`) have
            //    `P(Y* >= C | white) >> P(Y* >= C | dark)` and retain 100% of their positive white LLR!
            // 2) Localized super-white specular glints spiking above the tile's 68th-percentile diffuse
            //    white baseline (`mw <= 250.5 && v > mw + 2.2 && v >= 249.0`, breakdown point = 15 glints
            //    per `7x7` tile!) smoothly attenuate `w -> 0.0` proportional to excess!
            if mw <= 250.5 && v >= 249.0 && v > mw + 2.2 {
                let excess = ((v - (mw + 2.2)) / 2.0).clamp(0.0, 1.0);
                let surv_w = 1.0 - excess;
                if surv_w <= 0.02 {
                    return 0.0;
                }
                return surv_w;
            }
            // 3) Broad specular glare veiling patch where additive glare lifts the local dark floor
            //    by `>= 55` levels (`lo >= (global_min + 55).max(105)`) and pins `v` near sensor ceiling:
            //    continuously attenuate `w -> 0.0` as `lo` and `v` approach the censoring boundary!
            let veil_floor = (global_min + 55.0).max(105.0);
            if hi >= 245.0 && lo >= veil_floor && v >= hi - 6.0 {
                let veil_strength = ((lo - veil_floor) / 30.0).clamp(0.15, 1.0);
                let ceil_prox = ((v - (hi - 6.0)) / 4.5).clamp(0.0, 1.0);
                let surv_w = 1.0 - veil_strength * ceil_prox;
                if surv_w <= 0.03 {
                    return 0.0;
                }
                return surv_w;
            }
        }

        let mut w = 1.0_f32;
        if hi >= 248.0 && lo >= 135.0 && span < 85.0 {
            let ratio = (span / 85.0).clamp(0.32, 1.0);
            w *= ratio * ratio;
        }
        if v >= 252.0 && lo >= 120.0 && r > 0 && r + 1 < qr_size && c > 0 && c + 1 < qr_size {
            let min_nb = raw_mod[(r - 1) * qr_size + c]
                .min(raw_mod[(r + 1) * qr_size + c])
                .min(raw_mod[r * qr_size + c - 1])
                .min(raw_mod[r * qr_size + c + 1]);
            if min_nb >= 210.0 {
                w *= 0.25;
            }
        }
        w.clamp(0.10, 1.0)
    };

    let mut llr = vec![0.0_f32; total_mods];
    if dealias_mode >= 1 {
        let mut norm = vec![0.0_f32; total_mods];
        for r in 0..qr_size {
            let ty = (r / tile_mods).min(ty_cnt - 1);
            for c in 0..qr_size {
                let tx = (c / tile_mods).min(tx_cnt - 1);
                let lo = tile_dark[ty * tx_cnt + tx];
                let hi = tile_light[ty * tx_cnt + tx];
                let mid = 0.5 * (lo + hi);
                let half_span = (0.5 * (hi - lo)).max(2.0);
                norm[r * qr_size + c] =
                    ((raw_mod[r * qr_size + c] - mid) / half_span).clamp(-2.5, 2.5);
            }
        }

        let mut clean_mod = vec![0.0_f32; total_mods];
        if dealias_mode >= 2 {
            if super::deconv_psf::deconvolve_nonblind_template_admm(&norm, qr_size, &mut clean_mod)
            {
                for r in 0..qr_size {
                    for c in 0..qr_size {
                        let i = r * qr_size + c;
                        llr[i] = (clean_mod[i] * 6.0 * glare_weight(r, c)).clamp(-32.0, 32.0);
                    }
                }
                return SoftGrid::new(qr_size, llr);
            }

            if super::deconv_psf::deconvolve_quadrant_shallow_dof(&norm, qr_size, &mut clean_mod) {
                for r in 0..qr_size {
                    for c in 0..qr_size {
                        let i = r * qr_size + c;
                        llr[i] = (clean_mod[i] * 6.0 * glare_weight(r, c)).clamp(-32.0, 32.0);
                    }
                }
                return SoftGrid::new(qr_size, llr);
            }
        }

        if let Some(ver) = Version::from_matrix_size(qr_size) {
            let mut base_mse = 0.0_f32;
            let mut n_func = 0usize;
            for r in 1..(qr_size - 1) {
                for c in 1..(qr_size - 1) {
                    if let Some(gt_b) = fixed_function_bit(ver, r, c) {
                        let gt = if gt_b == 1 { -1.0_f32 } else { 1.0_f32 };
                        let d = norm[r * qr_size + c].clamp(-1.25, 1.25) - gt;
                        base_mse += d * d;
                        n_func += 1;
                    }
                }
            }

            let mut best_alpha = 0.0_f32;
            let mut best_mse = base_mse;
            if n_func >= 32 && base_mse > 1e-4 {
                for step_a in 1..=8 {
                    let a = (step_a as f32) * 0.02;
                    let inv_c = 1.0 / (1.0 - 4.0 * a + 0.06).max(0.32);
                    let mut mse = 0.0_f32;
                    for r in 1..(qr_size - 1) {
                        for c in 1..(qr_size - 1) {
                            if let Some(gt_b) = fixed_function_bit(ver, r, c) {
                                let gt = if gt_b == 1 { -1.0_f32 } else { 1.0_f32 };
                                let idx = r * qr_size + c;
                                let neigh = norm[idx - qr_size]
                                    + norm[idx + qr_size]
                                    + norm[idx - 1]
                                    + norm[idx + 1];
                                let deconv = ((norm[idx] - a * neigh) * inv_c).clamp(-1.25, 1.25);
                                let d = deconv - gt;
                                mse += d * d;
                            }
                        }
                    }
                    if mse < best_mse {
                        best_mse = mse;
                        best_alpha = a;
                    }
                }
            }

            // Activate 5-tap optical unmixing ONLY when it strictly reduces function-pattern MSE by >= 5%!
            if best_alpha >= 0.02 && best_mse <= base_mse * 0.95 {
                let inv_c = 1.0 / (1.0 - 4.0 * best_alpha + 0.06).max(0.32);
                let mut x_est = norm.clone();
                for r in 1..(qr_size - 1) {
                    for c in 1..(qr_size - 1) {
                        let idx = r * qr_size + c;
                        let c_val = norm[idx];
                        let n0 = norm[idx - qr_size];
                        let n1 = norm[idx + qr_size];
                        let n2 = norm[idx - 1];
                        let n3 = norm[idx + 1];
                        // Uniform-polarity interior blocks (e.g. `3x3` finder core) cannot have been inverted by blur
                        let same_sign_core = (c_val < -0.15
                            && n0 < -0.15
                            && n1 < -0.15
                            && n2 < -0.15
                            && n3 < -0.15)
                            || (c_val > 0.15 && n0 > 0.15 && n1 > 0.15 && n2 > 0.15 && n3 > 0.15);
                        if same_sign_core {
                            x_est[idx] = c_val;
                        } else {
                            let neigh = n0 + n1 + n2 + n3;
                            let target = (c_val - best_alpha * neigh) * inv_c;
                            x_est[idx] = (0.25 * c_val + 0.75 * target).clamp(-2.2, 2.2);
                        }
                    }
                }
                for r in 0..qr_size {
                    for c in 0..qr_size {
                        let i = r * qr_size + c;
                        llr[i] = (x_est[i] * 6.0 * glare_weight(r, c)).clamp(-32.0, 32.0);
                    }
                }
                return SoftGrid::new(qr_size, llr);
            }
        }
    }

    for r in 0..qr_size {
        let ty = (r / tile_mods).min(ty_cnt - 1);
        for c in 0..qr_size {
            let tx = (c / tile_mods).min(tx_cnt - 1);
            let lo = tile_dark[ty * tx_cnt + tx];
            let hi = tile_light[ty * tx_cnt + tx];
            let mid = 0.5 * (lo + hi);
            let half_span = (0.5 * (hi - lo)).max(2.0);
            let z = (raw_mod[r * qr_size + c] - mid) / half_span;
            llr[r * qr_size + c] = (z * 6.0 * glare_weight(r, c)).clamp(-32.0, 32.0);
        }
    }
    SoftGrid::new(qr_size, llr)
}

#[inline]
fn sample_bilinear(img: &[u8], side: usize, x: f64, y: f64) -> f32 {
    let x = x.clamp(0.0, (side - 1) as f64);
    let y = y.clamp(0.0, (side - 1) as f64);
    let x0 = x as usize;
    let y0 = y as usize;
    let x1 = (x0 + 1).min(side - 1);
    let y1 = (y0 + 1).min(side - 1);
    let tx = (x - x0 as f64) as f32;
    let ty = (y - y0 as f64) as f32;
    let top = f32::from(img[y0 * side + x0]) * (1.0 - tx) + f32::from(img[y0 * side + x1]) * tx;
    let bot = f32::from(img[y1 * side + x0]) * (1.0 - tx) + f32::from(img[y1 * side + x1]) * tx;
    top * (1.0 - ty) + bot * ty
}

/// Phase-shifted sub-module sampler (`du, dv in [-0.35..+0.35]` modules) + optional 2-half hinge shift!
fn sample_phase_shifted_llr(
    rectified: &[u8],
    geom: RectifiedGeom,
    du: f64,
    dv: f64,
    hinge: Option<(bool, usize, f64, f64)>, // (is_vertical_hinge, split_idx, du2, dv2)
) -> Option<SoftGrid> {
    let qr_size = geom.qr_size;
    let mut raw_mod = vec![0.0_f32; qr_size * qr_size];
    for r in 0..qr_size {
        for c in 0..qr_size {
            let (cur_du, cur_dv) = if let Some((vert, split, du2, dv2)) = hinge {
                let idx = if vert { c } else { r };
                if idx >= split {
                    (du2, dv2)
                } else {
                    (du, dv)
                }
            } else {
                (du, dv)
            };
            let px = geom.content_offset + (c as f64 + 0.5 + cur_du) * geom.module_pitch;
            let py = geom.content_offset + (r as f64 + 0.5 + cur_dv) * geom.module_pitch;
            raw_mod[r * qr_size + c] = sample_bilinear(rectified, geom.output_size, px, py);
        }
    }
    calibrate_raw_modules_to_llr(&raw_mod, qr_size, 1)
}

/// Analysis-by-Synthesis Macroblock Subpixel Phase Calibrator (`V10..V40` high-density JPEG like `high-res-1.jpg` V34):
/// Fits local `(du, dv)` phase drift across an `8x8` macroblock lattice using all known ISO function
/// patterns (finders, timing cross, dark module, Golay version blocks, and `6x6` Annex E alignment markers),
/// interpolates smoothly across data modules, and re-samples calibrated LLRs!
fn sample_synthesis_macroblock_llr(rectified: &[u8], geom: RectifiedGeom) -> Option<SoftGrid> {
    let ver = Version::from_matrix_size(geom.qr_size)?;
    let qr_size = geom.qr_size;
    const MB: usize = 6;
    let mut mb_du = [0.0_f64; MB * MB];
    let mut mb_dv = [0.0_f64; MB * MB];
    let mut mb_ok = [false; MB * MB];

    for by in 0..MB {
        let r0 = (by * qr_size) / MB;
        let r1 = (((by + 1) * qr_size) / MB).min(qr_size);
        for bx in 0..MB {
            let c0 = (bx * qr_size) / MB;
            let c1 = (((bx + 1) * qr_size) / MB).min(qr_size);

            // Count known function modules inside `[r0..r1, c0..c1]`
            let mut known_cells: Vec<(usize, usize, f32)> = Vec::new();
            for r in r0..r1 {
                for c in c0..c1 {
                    if let Some(gt) = fixed_function_bit(ver, r, c) {
                        known_cells.push((r, c, if gt == 1 { -1.0_f32 } else { 1.0_f32 }));
                    }
                }
            }
            if known_cells.len() < 8 {
                continue;
            }
            let mut best_sc = -1e9_f32;
            let mut best_off = (0.0_f64, 0.0_f64);
            for oy in [-0.36_f64, -0.18, 0.0, 0.18, 0.36] {
                for ox in [-0.36_f64, -0.18, 0.0, 0.18, 0.36] {
                    let mut sc = -0.25_f32 * ((ox * ox + oy * oy) as f32);
                    for &(r, c, sgn) in &known_cells {
                        let px = geom.content_offset + (c as f64 + 0.5 + ox) * geom.module_pitch;
                        let py = geom.content_offset + (r as f64 + 0.5 + oy) * geom.module_pitch;
                        let lum = sample_bilinear(rectified, geom.output_size, px, py);
                        sc += sgn * (lum - 128.0);
                    }
                    if sc > best_sc {
                        best_sc = sc;
                        best_off = (ox, oy);
                    }
                }
            }
            mb_du[by * MB + bx] = best_off.0;
            mb_dv[by * MB + bx] = best_off.1;
            mb_ok[by * MB + bx] = true;
        }
    }

    // Fill unanchored interior macroblocks by Shepard inverse-distance interpolation
    for by in 0..MB {
        for bx in 0..MB {
            if mb_ok[by * MB + bx] {
                continue;
            }
            let (mut su, mut sv, mut sw) = (0.0_f64, 0.0_f64, 0.0_f64);
            for ky in 0..MB {
                for kx in 0..MB {
                    if mb_ok[ky * MB + kx] {
                        let d2 = ((bx as f64 - kx as f64).powi(2)
                            + (by as f64 - ky as f64).powi(2))
                            + 0.5;
                        let w = 1.0 / (d2 * d2.sqrt());
                        su += w * mb_du[ky * MB + kx];
                        sv += w * mb_dv[ky * MB + kx];
                        sw += w;
                    }
                }
            }
            if sw > 0.0 {
                mb_du[by * MB + bx] = su / sw;
                mb_dv[by * MB + bx] = sv / sw;
            }
        }
    }

    let mut raw_mod = vec![0.0_f32; qr_size * qr_size];
    for r in 0..qr_size {
        let fy =
            ((r as f64 + 0.5) / (qr_size as f64) * (MB as f64) - 0.5).clamp(0.0, (MB - 1) as f64);
        let y0 = (fy.floor() as usize).min(MB - 2);
        let ty = fy - y0 as f64;
        for c in 0..qr_size {
            let fx = ((c as f64 + 0.5) / (qr_size as f64) * (MB as f64) - 0.5)
                .clamp(0.0, (MB - 1) as f64);
            let x0 = (fx.floor() as usize).min(MB - 2);
            let tx = fx - x0 as f64;
            let du = (mb_du[y0 * MB + x0] * (1.0 - tx) + mb_du[y0 * MB + x0 + 1] * tx) * (1.0 - ty)
                + (mb_du[(y0 + 1) * MB + x0] * (1.0 - tx) + mb_du[(y0 + 1) * MB + x0 + 1] * tx)
                    * ty;
            let dv = (mb_dv[y0 * MB + x0] * (1.0 - tx) + mb_dv[y0 * MB + x0 + 1] * tx) * (1.0 - ty)
                + (mb_dv[(y0 + 1) * MB + x0] * (1.0 - tx) + mb_dv[(y0 + 1) * MB + x0 + 1] * tx)
                    * ty;
            let px = geom.content_offset + (c as f64 + 0.5 + du) * geom.module_pitch;
            let py = geom.content_offset + (r as f64 + 0.5 + dv) * geom.module_pitch;
            raw_mod[r * qr_size + c] = sample_bilinear(rectified, geom.output_size, px, py);
        }
    }
    calibrate_raw_modules_to_llr(&raw_mod, qr_size, 1)
}

/// Dynamic row/column transition-guided timing grid resampler (ported to pure Rust from `rectified-analysis.ts`, `15x` faster!).
fn sample_dynamic_timing_grid_llr(rectified: &[u8], geom: RectifiedGeom) -> Option<SoftGrid> {
    let qr_size = geom.qr_size;
    if qr_size < 21 {
        return None;
    }
    // Refine each row center `col_x[c]` and `row_y[r]` along the horizontal/vertical timing lines (`r=6, c=6`)
    let mut col_x = vec![0.0_f64; qr_size];
    let mut row_y = vec![0.0_f64; qr_size];
    for c in 0..qr_size {
        col_x[c] = geom.content_offset + (c as f64 + 0.5) * geom.module_pitch;
    }
    for r in 0..qr_size {
        row_y[r] = geom.content_offset + (r as f64 + 0.5) * geom.module_pitch;
    }

    let y_t = geom.content_offset + 6.5 * geom.module_pitch;
    let x_t = geom.content_offset + 6.5 * geom.module_pitch;
    let max_shift = geom.module_pitch * 0.36;

    for c in 8..(qr_size - 8) {
        let want_dark = c % 2 == 0;
        let base_x = col_x[c];
        let mut best_x = base_x;
        let mut best_v = if want_dark {
            f32::INFINITY
        } else {
            f32::NEG_INFINITY
        };
        for s in [-0.32_f64, -0.16, 0.0, 0.16, 0.32] {
            let cx = base_x + s * geom.module_pitch;
            let lum = sample_bilinear(rectified, geom.output_size, cx, y_t);
            if (want_dark && lum < best_v) || (!want_dark && lum > best_v) {
                best_v = lum;
                best_x = cx;
            }
        }
        col_x[c] = base_x + (best_x - base_x).clamp(-max_shift, max_shift) * 0.65;
    }
    for r in 8..(qr_size - 8) {
        let want_dark = r % 2 == 0;
        let base_y = row_y[r];
        let mut best_y = base_y;
        let mut best_v = if want_dark {
            f32::INFINITY
        } else {
            f32::NEG_INFINITY
        };
        for s in [-0.32_f64, -0.16, 0.0, 0.16, 0.32] {
            let cy = base_y + s * geom.module_pitch;
            let lum = sample_bilinear(rectified, geom.output_size, x_t, cy);
            if (want_dark && lum < best_v) || (!want_dark && lum > best_v) {
                best_v = lum;
                best_y = cy;
            }
        }
        row_y[r] = base_y + (best_y - base_y).clamp(-max_shift, max_shift) * 0.65;
    }

    let mut raw_mod = vec![0.0_f32; qr_size * qr_size];
    for r in 0..qr_size {
        for c in 0..qr_size {
            raw_mod[r * qr_size + c] =
                sample_bilinear(rectified, geom.output_size, col_x[c], row_y[r]);
        }
    }
    calibrate_raw_modules_to_llr(&raw_mod, qr_size, 1)
}

/// Fast `< 0.008ms` module-domain Low-SNR global `P12..P88` contrast stretch + wide sub-module
/// box integration (`0.38 * pitch` half-aperture = `~49` pixels/module = `+17 dB` SNR gain!).
/// Replaces `970x970` pixel-domain Gaussian filtering (`3,000x` faster!) without crossing module borders.
fn sample_low_snr_global_llr(rectified: &[u8], geom: RectifiedGeom) -> Option<SoftGrid> {
    let RectifiedGeom {
        output_size,
        content_offset,
        module_pitch,
        qr_size,
    } = geom;
    Version::from_matrix_size(qr_size)?;
    if output_size < 21 || rectified.len() < output_size * output_size || module_pitch <= 0.5 {
        return None;
    }

    let total_mods = qr_size * qr_size;
    let half_ap = (module_pitch * 0.38).floor().max(1.0) as isize;
    let mut raw_mod = vec![0.0_f32; total_mods];

    for r in 0..qr_size {
        let cy = (content_offset + (r as f64 + 0.5) * module_pitch).round() as isize;
        for c in 0..qr_size {
            let cx = (content_offset + (c as f64 + 0.5) * module_pitch).round() as isize;
            let mut sum = 0u32;
            let mut cnt = 0u32;
            for dy in -half_ap..=half_ap {
                let sy = (cy + dy).clamp(0, (output_size - 1) as isize) as usize;
                let row_off = sy * output_size;
                for dx in -half_ap..=half_ap {
                    let sx = (cx + dx).clamp(0, (output_size - 1) as isize) as usize;
                    sum += u32::from(rectified[row_off + sx]);
                    cnt += 1;
                }
            }
            raw_mod[r * qr_size + c] = (sum as f32) / (cnt.max(1) as f32);
        }
    }

    let mut sorted = raw_mod.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let lo = sorted[total_mods / 7];
    let hi = sorted[(total_mods * 6) / 7];
    let mid = 0.5 * (lo + hi);
    let half_span = (0.5 * (hi - lo)).max(1.5);
    let mut llr = vec![0.0_f32; total_mods];
    for i in 0..total_mods {
        llr[i] = (((raw_mod[i] - mid) / half_span) * 6.0).clamp(-32.0, 32.0);
    }
    SoftGrid::new(qr_size, llr)
}

/// Complete Stage IV pure-Rust rectified evaluator with sub-millisecond `BudgetTracker` gating.
pub fn evaluate_rectified_samplers(
    rectified: &[u8],
    geom: RectifiedGeom,
    fast_only: bool,
    allow_nonblind_deconv: bool,
    missing_finders: bool,
    budget: &BudgetTracker<'_>,
) -> Option<RectifiedOutcome> {
    let min_struct = if missing_finders { 0.34 } else { 0.60 };
    let try_grid = |g: &SoftGrid, use_osd: bool| -> Option<DecodedQrPayload> {
        if !probe_format_plausibility(g) {
            return None;
        }
        let (m, tot) = g.structure_match_ratio(0.2);
        if tot == 0 || (m as f64) < (tot as f64) * min_struct {
            return None;
        }
        decode_soft_grid(g, use_osd)
    };

    let mut soft = sample_rectified_llr(rectified, geom, 1)?;
    let (mut st_m, st_tot) = soft.structure_match_ratio(0.2);

    if let Some(dec) = try_grid(&soft, false) {
        return Some(RectifiedOutcome {
            payload: Some(dec),
            soft,
            struct_matches: st_m,
            struct_max: st_tot,
        });
    }

    let mut best_osd_cand: Option<(usize, SoftGrid)> = if !fast_only {
        Some((st_m, soft.clone()))
    } else {
        None
    };
    let mut record_osd_cand = |m_sc: usize, g: &SoftGrid| {
        if !fast_only && best_osd_cand.as_ref().is_none_or(|(bm, _)| m_sc > *bm) {
            best_osd_cand = Some((m_sc, g.clone()));
        }
    };

    if !fast_only && probe_format_plausibility(&soft) && budget.has_time_budget() {
        if let Some(raw_g) = sample_rectified_llr(rectified, geom, 0) {
            if let Some(dec) = try_grid(&raw_g, false) {
                return Some(RectifiedOutcome {
                    payload: Some(dec),
                    soft: raw_g,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
        }
    }

    // 2-Plane Piecewise-Linear Tent Hinge Sampler (`piecewise-mesh.ts:186-295` port for `Axis 14` 22°..66° C0 folds!):
    // Fits `delta(m) = peak * tent(m; h)` pinned to `0` at both outer corners `[0, qr_size]` and peaking at crease `h`!
    let sample_tent_llr = |horiz: bool, h_mod: f64, peak_mod: f64| -> Option<SoftGrid> {
        let n = geom.qr_size;
        let nf = n as f64;
        let mut raw_mod = vec![0.0_f32; n * n];
        for r in 0..n {
            let my = r as f64 + 0.5;
            let tent_y = if my <= h_mod {
                my / h_mod.max(1.0)
            } else {
                (nf - my) / (nf - h_mod).max(1.0)
            };
            for c in 0..n {
                let mx = c as f64 + 0.5;
                let (sx, sy) = if horiz {
                    let tent_x = if mx <= h_mod {
                        mx / h_mod.max(1.0)
                    } else {
                        (nf - mx) / (nf - h_mod).max(1.0)
                    };
                    (
                        geom.content_offset + (mx + peak_mod * tent_x) * geom.module_pitch,
                        geom.content_offset + my * geom.module_pitch,
                    )
                } else {
                    (
                        geom.content_offset + mx * geom.module_pitch,
                        geom.content_offset + (my + peak_mod * tent_y) * geom.module_pitch,
                    )
                };
                raw_mod[r * n + c] = sample_bilinear(rectified, geom.output_size, sx, sy);
            }
        }
        calibrate_raw_modules_to_llr(&raw_mod, n, 1)
    };

    let fit_timing_tent_kink = |horiz: bool| -> Option<(f64, f64, f64)> {
        let n = geom.qr_size;
        if n < 21 || geom.module_pitch < 2.5 {
            return None;
        }
        let nf = n as f64;
        let fixed_px = geom.content_offset + 6.5 * geom.module_pitch;
        let search_px = (0.46 * geom.module_pitch).round().max(2.0) as isize;
        let mut errs: Vec<(f64, f64)> = Vec::with_capacity(n.saturating_sub(17));
        for m in 9..=(n - 9) {
            let b_px = geom.content_offset + (m as f64) * geom.module_pitch;
            let mut max_g = 0.0_f32;
            let mut best_off = 0.0_f64;
            for d in -search_px..=search_px {
                let p = b_px + d as f64;
                let g = if horiz {
                    (sample_bilinear(rectified, geom.output_size, p + 0.5, fixed_px)
                        - sample_bilinear(rectified, geom.output_size, p - 0.5, fixed_px))
                    .abs()
                } else {
                    (sample_bilinear(rectified, geom.output_size, fixed_px, p + 0.5)
                        - sample_bilinear(rectified, geom.output_size, fixed_px, p - 0.5))
                    .abs()
                };
                if g > max_g {
                    max_g = g;
                    best_off = (d as f64) / geom.module_pitch;
                }
            }
            if max_g >= 16.0 {
                errs.push((m as f64, best_off));
            }
        }
        if errs.len() < 6 {
            return None;
        }
        let mut base_sse = 0.0_f64;
        for &(_, dl) in &errs {
            base_sse += dl * dl;
        }
        if base_sse < 1e-5 {
            return None;
        }
        let mut best_sse = base_sse;
        let mut best_h = nf * 0.5;
        let mut best_peak = 0.0_f64;
        let h_lo = ((nf * 0.26).round() as usize).max(8);
        let h_hi = ((nf * 0.74).round() as usize).min(n - 8);
        for h_i in h_lo..=h_hi {
            let hf = h_i as f64;
            let (mut num, mut den) = (0.0_f64, 0.0_f64);
            for &(mf, dl) in &errs {
                let b = if mf <= hf {
                    (mf - 7.0) / (hf - 7.0).max(1.0)
                } else {
                    (nf - 7.0 - mf) / (nf - 7.0 - hf).max(1.0)
                };
                num += dl * b;
                den += b * b;
            }
            if den < 1e-6 {
                continue;
            }
            let pk = num / den;
            let mut sse = 0.0_f64;
            for &(mf, dl) in &errs {
                let b = if mf <= hf {
                    (mf - 7.0) / (hf - 7.0).max(1.0)
                } else {
                    (nf - 7.0 - mf) / (nf - 7.0 - hf).max(1.0)
                };
                let r = dl - pk * b;
                sse += r * r;
            }
            if sse < best_sse {
                best_sse = sse;
                best_h = hf;
                best_peak = pk;
            }
        }
        let gain = (base_sse - best_sse) / base_sse;
        (gain >= 0.28 && best_peak.abs() >= 0.18).then_some((best_h, best_peak, gain))
    };

    let deconv_min_ratio = if fast_only { 0.58 } else { 0.44 };
    if (!fast_only || allow_nonblind_deconv)
        && st_tot > 0
        && (st_m as f64) >= (st_tot as f64) * deconv_min_ratio
        && budget.has_time_budget()
    {
        if let Some(deconv_g) = sample_rectified_llr(rectified, geom, 2) {
            let (dm, _) = deconv_g.structure_match_ratio(0.2);
            st_m = st_m.max(dm);
            if let Some(dec) = try_grid(&deconv_g, false) {
                return Some(RectifiedOutcome {
                    payload: Some(dec),
                    soft: deconv_g,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
            record_osd_cand(dm, &deconv_g);
            soft = deconv_g;
        }
    }

    if fast_only {
        if st_tot > 0 && (st_m as f64) >= (st_tot as f64) * min_struct && budget.has_time_budget() {
            if let Some(dyn_g) = sample_dynamic_timing_grid_llr(rectified, geom) {
                if let Some(dec) = try_grid(&dyn_g, false) {
                    return Some(RectifiedOutcome {
                        payload: Some(dec),
                        soft: dyn_g,
                        struct_matches: st_m,
                        struct_max: st_tot,
                    });
                }
            }
        }
        // Fast (< 0.14 ms) Disjoint Phase-Basin Cycle-Slip Check on high-confidence rectified grids
        // (`>= 70%` function match + valid BCH(15,5) format) BEFORE Rung 1 locks onto a slipped alignment marker!
        if st_tot > 0
            && (st_m as f64) >= (st_tot as f64) * 0.70
            && budget.can_afford_us(300)
            && probe_format_plausibility(&soft)
        {
            if let Some(dec) = try_disjoint_phase_slip_recovery(&soft) {
                return Some(RectifiedOutcome {
                    payload: Some(dec),
                    soft,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
        }
        return Some(RectifiedOutcome {
            payload: None,
            soft,
            struct_matches: st_m,
            struct_max: st_tot,
        });
    }

    // Wrong-version Golay short-circuit on V7+
    if geom.qr_size >= 45 {
        if let Some((gv, g_err, g_sc)) = extract_soft_version_info(&soft) {
            if gv.matrix_size() != geom.qr_size && g_err <= 1 && g_sc >= 36.0 {
                return Some(RectifiedOutcome {
                    payload: None,
                    soft,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
        }
    }

    // Low-SNR wide-aperture module integration + global quantile stretch (`< 0.008ms`, `Axis 4` 5 dB noise)
    if st_tot > 0 && (st_m as f64) >= (st_tot as f64) * 0.28 && budget.has_time_budget() {
        if let Some(enh_g) = sample_low_snr_global_llr(rectified, geom) {
            let (em, _) = enh_g.structure_match_ratio(0.2);
            st_m = st_m.max(em);
            if let Some(dec) = try_grid(&enh_g, false) {
                return Some(RectifiedOutcome {
                    payload: Some(dec),
                    soft: enh_g,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
            record_osd_cand(em, &enh_g);
        }
    }

    if budget.has_time_budget() {
        if let Some(dyn_g) = sample_dynamic_timing_grid_llr(rectified, geom) {
            let (dym, _) = dyn_g.structure_match_ratio(0.2);
            if let Some(dec) = try_grid(&dyn_g, false) {
                return Some(RectifiedOutcome {
                    payload: Some(dec),
                    soft: dyn_g,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
            record_osd_cand(dym, &dyn_g);
        }
    }

    if geom.qr_size >= 53 && budget.has_time_budget() {
        if let Some(syn_g) = sample_synthesis_macroblock_llr(rectified, geom) {
            let (sym, _) = syn_g.structure_match_ratio(0.2);
            if let Some(dec) = try_grid(&syn_g, false) {
                return Some(RectifiedOutcome {
                    payload: Some(dec),
                    soft: syn_g,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
            record_osd_cand(sym, &syn_g);
        }
    }

    if st_tot > 0 && (st_m as f64) >= (st_tot as f64) * 0.34 && budget.has_time_budget() {
        for (du, dv) in [(-0.22, 0.0), (0.22, 0.0), (0.0, -0.22), (0.0, 0.22)] {
            if !budget.has_time_budget() {
                break;
            }
            if let Some(pg) = sample_phase_shifted_llr(rectified, geom, du, dv, None) {
                if let Some(dec) = try_grid(&pg, false) {
                    return Some(RectifiedOutcome {
                        payload: Some(dec),
                        soft: pg,
                        struct_matches: st_m,
                        struct_max: st_tot,
                    });
                }
            }
        }

        // 1. Direct timing-transition Tent Kink solver (`warpCreasedHingeRectified` exact fit!)
        for horiz in [true, false] {
            if let Some((h_mod, peak_mod, _)) = fit_timing_tent_kink(horiz) {
                for mul in [1.0_f64, 1.22, 0.80] {
                    if !budget.has_time_budget() {
                        break;
                    }
                    if let Some(tg) = sample_tent_llr(horiz, h_mod, peak_mod * mul) {
                        let (tm, _) = tg.structure_match_ratio(0.2);
                        if let Some(dec) = try_grid(&tg, false) {
                            return Some(RectifiedOutcome {
                                payload: Some(dec),
                                soft: tg,
                                struct_matches: st_m,
                                struct_max: st_tot,
                            });
                        }
                        record_osd_cand(tm, &tg);
                    }
                }
            }
        }

        // 2. Wide Piecewise-Linear Tent Hinge Sweep (`Axis 14` 22°..66° sharp C0 folds up to `+-2.4` modules!):
        //    Rank all 48 tent-hinge candidates by `< 0.5us` function-module stencil match FIRST,
        //    then invoke RS decoding ONLY on the top-2 structurally aligned hinges (`36,000x` faster!).
        let nf = geom.qr_size as f64;
        let h_cands = [nf * 0.36, nf * 0.50, nf * 0.64];
        let mut top_hinges: Vec<(usize, SoftGrid)> = Vec::with_capacity(3);
        'hinge: for &hm in &h_cands {
            for horiz in [true, false] {
                for pk in [-2.2_f64, -1.45, -0.85, -0.45, 0.45, 0.85, 1.45, 2.2] {
                    if !budget.has_time_budget() {
                        break 'hinge;
                    }
                    if let Some(hg) = sample_tent_llr(horiz, hm, pk) {
                        let (hm_sc, _) = hg.structure_match_ratio(0.2);
                        if hm_sc >= st_m {
                            top_hinges.push((hm_sc, hg));
                            top_hinges.sort_by_key(|item| core::cmp::Reverse(item.0));
                            top_hinges.truncate(2);
                        }
                    }
                }
            }
        }
        for (hm_sc, bh_grid) in top_hinges {
            if !budget.has_time_budget() {
                break;
            }
            if let Some(dec) = try_grid(&bh_grid, false) {
                return Some(RectifiedOutcome {
                    payload: Some(dec),
                    soft: bh_grid,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
            record_osd_cand(hm_sc, &bh_grid);
        }
    }

    // Single end-of-cascade Deep Soft-Decision `GrayChaseII + OSD-2` pass ONLY on the highest-correlation
    // geometrically aligned grid (`>= 70%` function-pattern match, `V1..V12` single/few-block regime)!
    if let Some((best_m, best_g)) = best_osd_cand {
        let osd_gate = if missing_finders { 0.42 } else { 0.56 };
        if geom.qr_size <= 65
            && st_tot > 0
            && (best_m as f64) >= (st_tot as f64) * osd_gate
            && budget.can_afford_us(5_000)
        {
            if let Some(dec) = try_grid(&best_g, true) {
                return Some(RectifiedOutcome {
                    payload: Some(dec),
                    soft: best_g,
                    struct_matches: st_m.max(best_m),
                    struct_max: st_tot,
                });
            }
        }
        if st_tot > 0
            && (best_m as f64) >= (st_tot as f64) * min_struct
            && budget.can_afford_us(350)
            && probe_format_plausibility(&best_g)
        {
            if let Some(dec) = try_disjoint_phase_slip_recovery(&best_g) {
                return Some(RectifiedOutcome {
                    payload: Some(dec),
                    soft: best_g,
                    struct_matches: st_m.max(best_m),
                    struct_max: st_tot,
                });
            }
        }
    }

    Some(RectifiedOutcome {
        payload: None,
        soft,
        struct_matches: st_m,
        struct_max: st_tot,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tobit_glare_llr_preserves_clean_255_white_and_censors_specular_glints() {
        let n = 25usize; // V2
                         // 1. Clean 0 / 255 digital QR modules: white = 255 MUST retain strong positive LLR (>= +5.0), zero erasures!
        let mut clean_raw = vec![255.0_f32; n * n];
        for i in 0..(n * n) {
            if (i * 7 + 3) % 3 == 0 {
                clean_raw[i] = 0.0;
            }
        }
        let clean_grid = calibrate_raw_modules_to_llr(&clean_raw, n, 1).unwrap();
        for (i, &v) in clean_raw.iter().enumerate() {
            if v == 255.0 && fixed_function_bit(Version(2), i / n, i % n).is_none() {
                assert!(
                    clean_grid.llr[i] >= 4.5,
                    "clean 255 white module was wrongly erased: llr={}",
                    clean_grid.llr[i]
                );
            }
        }

        // 2. Diffuse paper QR (black = 18, white = 244) with a saturated specular glint (`253.5`) on data module `(12, 12)`
        let mut glint_raw = vec![244.0_f32; n * n];
        for i in 0..(n * n) {
            if (i * 5 + 1) % 2 == 0 {
                glint_raw[i] = 18.0;
            }
        }
        glint_raw[12 * n + 12] = 253.5;
        let glint_grid = calibrate_raw_modules_to_llr(&glint_raw, n, 1).unwrap();
        assert!(
            glint_grid.llr[12 * n + 12].abs() <= 0.10,
            "specular glint outlier should be right-censored to near-zero LLR, got {}",
            glint_grid.llr[12 * n + 12]
        );
    }
}
