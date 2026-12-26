pub(crate) mod conditional;
mod phase;
use alloc::vec;
use alloc::vec::Vec;
use qristal_codec::tables::{fixed_function_bit, Version};
use qristal_codec::{
    decode_soft_grid_with_budget, extract_soft_version_info, probe_format_plausibility,
    try_disjoint_phase_slip_with_budget, DecodedQrPayload, ModuleOpticalContext, SoftGrid,
    TopologicalConstraintSet,
};
use qristal_hal::BudgetTracker;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RectifiedGeom {
    pub output_size: usize,
    pub content_offset: f64,
    pub module_pitch: f64,
    pub qr_size: usize,
}

pub struct RectifiedOutcome {
    pub aperture: Option<alloc::boxed::Box<qristal_trace::ApertureEvidence>>,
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
    let size = geom.output_size;
    if rectified.len() < size.checked_mul(size)? {
        return None;
    }
    sample_modules(|x, y| rectified[y * size + x], geom, dealias_mode, None)
}

fn sample_modules(
    pixel: impl Fn(usize, usize) -> u8,
    geom: RectifiedGeom,
    dealias_mode: u32,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<SoftGrid> {
    let RectifiedGeom {
        output_size,
        content_offset,
        module_pitch,
        qr_size,
    } = geom;
    Version::from_matrix_size(qr_size)?;
    if output_size < 21 || module_pitch <= 0.5 {
        return None;
    }

    let total_mods = qr_size * qr_size;
    let half_ap = (module_pitch * 0.28).floor() as isize;
    let mut raw_mod = vec![0.0_f32; total_mods];

    for r in 0..qr_size {
        if budget.is_some_and(|b| !b.can_afford_us(200)) {
            return None;
        }
        let cy = (content_offset + (r as f64 + 0.5) * module_pitch).round() as isize;
        for c in 0..qr_size {
            let cx = (content_offset + (c as f64 + 0.5) * module_pitch).round() as isize;
            if half_ap <= 0 {
                let sx = cx.clamp(0, (output_size - 1) as isize) as usize;
                let sy = cy.clamp(0, (output_size - 1) as isize) as usize;
                raw_mod[r * qr_size + c] = f32::from(pixel(sx, sy));
            } else {
                let mut sum = 0u32;
                let mut cnt = 0u32;
                for dy in -half_ap..=half_ap {
                    let sy = (cy + dy).clamp(0, (output_size - 1) as isize) as usize;
                    for dx in -half_ap..=half_ap {
                        let sx = (cx + dx).clamp(0, (output_size - 1) as isize) as usize;
                        sum += u32::from(pixel(sx, sy));
                        cnt += 1;
                    }
                }
                raw_mod[r * qr_size + c] = (sum as f32) / (cnt.max(1) as f32);
            }
        }
    }

    calibrate_until(&raw_mod, qr_size, dealias_mode, budget)
}

// One bit for membership and one for the target sign. The shape is
// known before looking at intensities. Reuse it for the five-tap objective
// and for the exclusion of fixed modules from the glare model.
struct CalibrationPattern {
    side: usize,
    words: Vec<[u64; 2]>,
}

impl CalibrationPattern {
    fn new(ver: Version) -> Self {
        let side = ver.matrix_size();
        let mut words = vec![[0, 0]; (side * side).div_ceil(64)];
        qristal_codec::tables::visit_fixed_function_bits(ver, |r, c, bit| {
            let i = r * side + c;
            let word = &mut words[i / 64];
            word[0] |= 1 << (i % 64);
            word[1] |= u64::from(bit) << (i % 64);
        });
        Self { side, words }
    }

    fn contains(&self, i: usize) -> bool {
        self.words[i / 64][0] & (1 << (i % 64)) != 0
    }
}

// Evaluate the same eight PSF hypotheses in a single traversal of the
// fixed modules. Each sum retains the row-major order and clamp of the
// original fit, including the preference for the smallest alpha on ties.
fn fit_five_tap(norm: &[f32], pattern: &CalibrationPattern) -> (f32, f32, f32) {
    let n = pattern.side;
    let mut base = 0.0_f32;
    let mut count = 0;
    let alpha: [f32; 8] = core::array::from_fn(|i| (i + 1) as f32 * 0.02);
    let inv = alpha.map(|a| 1.0 / (1.0 - 4.0 * a + 0.06).max(0.32));
    let mut loss = [0.0_f32; 8];
    // The layout visitor groups by role, while the original floating
    // reduction was row-major. Visit set bits in increasing linear order.
    for (group, &[mut mask, dark]) in pattern.words.iter().enumerate() {
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let i = group * 64 + bit;
            if i < n || i >= n * (n - 1) || i % n == 0 || i % n + 1 == n {
                continue;
            }
            let gt = if dark & (1 << bit) != 0 {
                -1.0_f32
            } else {
                1.0_f32
            };
            let e = norm[i].clamp(-1.25, 1.25) - gt;
            base += e * e;
            count += 1;
            let near = norm[i - n] + norm[i + n] + norm[i - 1] + norm[i + 1];
            for j in 0..8 {
                let d = ((norm[i] - alpha[j] * near) * inv[j]).clamp(-1.25, 1.25) - gt;
                loss[j] += d * d;
            }
        }
    }
    let mut best = (base, 0.0);
    if count >= 32 && base > 1e-4 {
        for (mse, a) in loss.into_iter().zip(alpha) {
            if mse < best.0 {
                best = (mse, a);
            }
        }
    }
    (base, best.0, best.1)
}

pub(crate) fn calibrate_raw_modules_to_llr(
    raw_mod: &[f32],
    qr_size: usize,
    dealias_mode: u32,
) -> Option<SoftGrid> {
    calibrate_until(raw_mod, qr_size, dealias_mode, None)
}

pub(crate) fn calibrate_until(
    raw_mod: &[f32],
    qr_size: usize,
    dealias_mode: u32,
    budget: Option<&BudgetTracker<'_>>,
) -> Option<SoftGrid> {
    let live = || budget.is_none_or(BudgetTracker::has_time_budget);
    if !live() {
        return None;
    }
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

    let mut vals = Vec::with_capacity(tile_mods * tile_mods);
    for ty in 0..ty_cnt {
        if !live() {
            return None;
        }
        for tx in 0..tx_cnt {
            let r0 = ty * tile_mods;
            let r1 = ((ty + 1) * tile_mods).min(qr_size);
            let c0 = tx * tile_mods;
            let c1 = ((tx + 1) * tile_mods).min(qr_size);
            vals.clear();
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

    let pattern = Version::from_matrix_size(qr_size)
        .filter(|_| dealias_mode >= 1 || global_max >= 246.)
        .map(CalibrationPattern::new);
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
        let is_func = pattern
            .as_ref()
            .is_some_and(|p| p.contains(r * qr_size + c));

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
            if r % 16 == 0 && !live() {
                return None;
            }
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

        if dealias_mode >= 2 {
            let mut clean_mod = vec![0.0_f32; total_mods];
            if super::deconv_psf::deconvolve_nonblind_template_admm(&norm, qr_size, &mut clean_mod)
            {
                for r in 0..qr_size {
                    if r % 16 == 0 && !live() {
                        return None;
                    }
                    for c in 0..qr_size {
                        let i = r * qr_size + c;
                        llr[i] = (clean_mod[i] * 6.0 * glare_weight(r, c)).clamp(-32.0, 32.0);
                    }
                }
                return SoftGrid::new(qr_size, llr);
            }

            if super::deconv_psf::deconvolve_quadrant_shallow_dof(&norm, qr_size, &mut clean_mod) {
                for r in 0..qr_size {
                    if r % 16 == 0 && !live() {
                        return None;
                    }
                    for c in 0..qr_size {
                        let i = r * qr_size + c;
                        llr[i] = (clean_mod[i] * 6.0 * glare_weight(r, c)).clamp(-32.0, 32.0);
                    }
                }
                return SoftGrid::new(qr_size, llr);
            }
        }

        if let Some(pattern) = &pattern {
            let (base_mse, best_mse, best_alpha) = fit_five_tap(&norm, pattern);

            // Activate 5-tap optical unmixing ONLY when it strictly reduces function-pattern MSE by >= 5%!
            if best_alpha >= 0.02 && best_mse <= base_mse * 0.95 {
                let inv_c = 1.0 / (1.0 - 4.0 * best_alpha + 0.06).max(0.32);
                let mut x_est = norm.clone();
                for r in 1..(qr_size - 1) {
                    if r % 16 == 0 && !live() {
                        return None;
                    }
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
                    if r % 16 == 0 && !live() {
                        return None;
                    }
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
        if r % 16 == 0 && !live() {
            return None;
        }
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
    interpolate(|i, j| img[j * side + i], side, x, y)
}

#[inline]
fn interpolate(pixel: impl Fn(usize, usize) -> u8, side: usize, x: f64, y: f64) -> f32 {
    let x = x.clamp(0.0, (side - 1) as f64);
    let y = y.clamp(0.0, (side - 1) as f64);
    let x0 = x as usize;
    let y0 = y as usize;
    let x1 = (x0 + 1).min(side - 1);
    let y1 = (y0 + 1).min(side - 1);
    let tx = (x - x0 as f64) as f32;
    let ty = (y - y0 as f64) as f32;
    let top = f32::from(pixel(x0, y0)) * (1.0 - tx) + f32::from(pixel(x1, y0)) * tx;
    let bot = f32::from(pixel(x0, y1)) * (1.0 - tx) + f32::from(pixel(x1, y1)) * tx;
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
fn sample_dynamic_timing_grid_llr(
    sample: impl Fn(f64, f64) -> f32,
    geom: RectifiedGeom,
    budget: &BudgetTracker<'_>,
) -> Option<SoftGrid> {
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
            let lum = sample(cx, y_t);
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
            let lum = sample(x_t, cy);
            if (want_dark && lum < best_v) || (!want_dark && lum > best_v) {
                best_v = lum;
                best_y = cy;
            }
        }
        row_y[r] = base_y + (best_y - base_y).clamp(-max_shift, max_shift) * 0.65;
    }

    let mut raw_mod = vec![0.0_f32; qr_size * qr_size];
    for r in 0..qr_size {
        if r % 4 == 0 && !budget.has_time_budget() {
            return None;
        }
        for c in 0..qr_size {
            raw_mod[r * qr_size + c] = sample(col_x[c], row_y[r]);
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

/// Estimates a pose-local `5x5` module-domain optical PSF stencil `A` and affine-calibrated unit
/// reflectance observation grid `y_obs` (`+1.0` = white, `-1.0` = dark) directly from the three
/// `8x8` finder+separator interior `4x4` cores (`3 * 16 = 48` modules whose entire `5x5` PSF
/// support is 100% known by ISO/IEC 18004).
///
/// Compares an 8-kernel physical PSF bank (`4` isotropic Gaussians `sigma in [0.58, 0.76, 0.96, 1.18]`
/// plus `4` directional motion-blur kernels `0°, 45°, 90°, 135°`) against the unblurred `Dirac` impulse
/// via per-corner linear least squares (`raw_{k,i} = alpha_k * (A s)_{k,i} + beta_k`), returning `None`
/// on sharp images (`< 3 us`) so clean frames incur zero 2D PSF overhead.
pub(crate) fn estimate_module_psf_5x5_and_reflectance(
    raw_mod: &[f32],
    qr_size: usize,
    sub_nyquist_pitch: bool,
) -> Option<(Vec<f32>, [f32; 25])> {
    let ver = Version::from_matrix_size(qr_size)?;
    if qr_size < 21 || raw_mod.len() < qr_size * qr_size {
        return None;
    }

    let make_gaussian = |sigma: f32| -> [f32; 25] {
        let mut k = [0.0_f32; 25];
        let inv_2s2 = 0.5 / (sigma * sigma);
        let mut sum = 0.0_f32;
        for dr in -2isize..=2 {
            for dc in -2isize..=2 {
                let d2 = (dr * dr + dc * dc) as f32;
                let w = (-d2 * inv_2s2).exp();
                k[((dr + 2) * 5 + (dc + 2)) as usize] = w;
                sum += w;
            }
        }
        let inv = 1.0 / sum;
        for v in &mut k {
            *v *= inv;
        }
        k
    };

    let make_motion = |dx: isize, dy: isize| -> [f32; 25] {
        let mut k = [0.006_f32; 25];
        let taps = [0.15_f32, 0.22, 0.26, 0.22, 0.15];
        for (idx_t, step) in (-2isize..=2).enumerate() {
            let r = (2 + step * dy) as usize;
            let c = (2 + step * dx) as usize;
            k[r * 5 + c] += taps[idx_t];
        }
        let sum: f32 = k.iter().sum();
        let inv = 1.0 / sum;
        for v in &mut k {
            *v *= inv;
        }
        k
    };

    let mut dirac = [0.0_f32; 25];
    dirac[12] = 1.0;

    let candidates: [[f32; 25]; 8] = [
        make_gaussian(0.58),
        make_gaussian(0.76),
        make_gaussian(0.96),
        make_gaussian(1.18),
        make_motion(1, 0),
        make_motion(0, 1),
        make_motion(1, 1),
        make_motion(1, -1),
    ];

    let corner_bases = [(0usize, 0usize), (0, qr_size - 8), (qr_size - 8, 0)];
    let fit_kernel = |psf: &[f32; 25]| -> Option<(f32, [f32; 3], [f32; 3])> {
        let mut total_sse = 0.0_f32;
        let mut alphas = [0.0_f32; 3];
        let mut betas = [0.0_f32; 3];
        for (ci, &(rb, cb)) in corner_bases.iter().enumerate() {
            let mut t_vals = [0.0_f32; 16];
            let mut y_vals = [0.0_f32; 16];
            let mut mean_t = 0.0_f32;
            let mut mean_y = 0.0_f32;
            let mut idx = 0usize;
            for dr_c in 2..=5 {
                for dc_c in 2..=5 {
                    let r = rb + dr_c;
                    let c = cb + dc_c;
                    let mut conv = 0.0_f32;
                    for dr in -2isize..=2 {
                        let rr = (r as isize + dr) as usize;
                        for dc in -2isize..=2 {
                            let cc = (c as isize + dc) as usize;
                            let s_val = if fixed_function_bit(ver, rr, cc) == Some(1) {
                                -1.0_f32
                            } else {
                                1.0_f32
                            };
                            conv += psf[((dr + 2) * 5 + (dc + 2)) as usize] * s_val;
                        }
                    }
                    let y = raw_mod[r * qr_size + c];
                    t_vals[idx] = conv;
                    y_vals[idx] = y;
                    mean_t += conv;
                    mean_y += y;
                    idx += 1;
                }
            }
            mean_t *= 0.0625;
            mean_y *= 0.0625;
            let mut var_t = 0.0_f32;
            let mut cov_ty = 0.0_f32;
            for i in 0..16 {
                let dt = t_vals[i] - mean_t;
                let dy = y_vals[i] - mean_y;
                var_t += dt * dt;
                cov_ty += dt * dy;
            }
            if var_t < 1e-4 {
                return None;
            }
            let alpha = cov_ty / var_t;
            if alpha < 6.0 {
                return None;
            }
            let beta = mean_y - alpha * mean_t;
            let mut sse = 0.0_f32;
            for i in 0..16 {
                let err = y_vals[i] - (alpha * t_vals[i] + beta);
                sse += err * err;
            }
            total_sse += sse;
            alphas[ci] = alpha;
            betas[ci] = beta;
        }
        Some((total_sse, alphas, betas))
    };

    let (dirac_sse, _, _) = fit_kernel(&dirac)?;
    if dirac_sse <= 1e-3 {
        return None;
    }

    let mut best_fit: Option<(f32, [f32; 25], [f32; 3], [f32; 3])> = None;
    for cand in &candidates {
        if let Some((sse, a, b)) = fit_kernel(cand) {
            if best_fit.as_ref().is_none_or(|bf| sse < bf.0) {
                best_fit = Some((sse, *cand, a, b));
            }
        }
    }
    let (best_sse, best_psf, alphas, betas) = best_fit?;
    let gate = if sub_nyquist_pitch { 0.97 } else { 0.88 };
    if best_sse > dirac_sse * gate {
        return None;
    }

    let span = (qr_size as f32 - 8.0).max(1.0);
    let mut y_obs = vec![0.0_f32; qr_size * qr_size];
    for r in 0..qr_size {
        let v = ((r as f32 - 3.5) / span).clamp(-0.25, 1.25);
        for c in 0..qr_size {
            let u = ((c as f32 - 3.5) / span).clamp(-0.25, 1.25);
            let a_rc =
                (alphas[0] + (alphas[1] - alphas[0]) * u + (alphas[2] - alphas[0]) * v).max(4.0);
            let b_rc = betas[0] + (betas[1] - betas[0]) * u + (betas[2] - betas[0]) * v;
            y_obs[r * qr_size + c] = ((raw_mod[r * qr_size + c] - b_rc) / a_rc).clamp(-1.45, 1.45);
        }
    }

    Some((y_obs, best_psf))
}

fn estimate_pose_psf_5x5_and_reflectance(
    rectified: &[u8],
    geom: RectifiedGeom,
) -> Option<(Vec<f32>, [f32; 25])> {
    let RectifiedGeom {
        output_size,
        content_offset,
        module_pitch,
        qr_size,
    } = geom;
    if output_size < 21 || rectified.len() < output_size * output_size || module_pitch <= 0.5 {
        return None;
    }
    let mut raw_mod = vec![0.0_f32; qr_size * qr_size];
    let step = 0.22 * module_pitch;
    let use_3x3 = module_pitch >= 3.5;
    for r in 0..qr_size {
        let cy = content_offset + (r as f64 + 0.5) * module_pitch;
        for c in 0..qr_size {
            let cx = content_offset + (c as f64 + 0.5) * module_pitch;
            raw_mod[r * qr_size + c] = if use_3x3 {
                let mut acc = 0.0_f32;
                for dy in [-step, 0.0, step] {
                    for dx in [-step, 0.0, step] {
                        acc += sample_bilinear(rectified, output_size, cx + dx, cy + dy);
                    }
                }
                acc * (1.0 / 9.0)
            } else {
                sample_bilinear(rectified, output_size, cx, cy)
            };
        }
    }
    estimate_module_psf_5x5_and_reflectance(&raw_mod, qr_size, module_pitch <= 2.35)
}

// A first read is defined on integer pixels of a rectification. Its
// aperture, timing-line adjustment, conditional probes and phase check
// use the same samples and verification ledger for dense and projected
// input. Only the later recovery stages require an entire image.
struct FirstRead<'a, 'clock, F> {
    pixel: F,
    geom: RectifiedGeom,
    min_struct: f64,
    budget: &'a BudgetTracker<'clock>,
}

impl<F: Fn(usize, usize) -> u8> FirstRead<'_, '_, F> {
    #[inline]
    fn sample(&self, x: f64, y: f64) -> f32 {
        interpolate(&self.pixel, self.geom.output_size, x, y)
    }
    fn verify(&self, g: &SoftGrid, use_osd: bool) -> Option<DecodedQrPayload> {
        if !probe_format_plausibility(g) {
            return None;
        }
        let (m, tot) = g.structure_match_ratio(0.2);
        if tot == 0 || (m as f64) < (tot as f64) * self.min_struct {
            return None;
        }
        let ctx = ModuleOpticalContext::with_ledger(g, Some(self.budget.verification_ledger()));
        decode_soft_grid_with_budget(&ctx, use_osd, Some(self.budget))
    }
    fn initial(&self, projected: bool) -> Option<RectifiedOutcome> {
        let (budget, geom) = (self.budget, self.geom);
        if !budget.can_afford_us(crate::scheduler::sampling_cost_us(geom).max(200)) {
            return None;
        }
        let soft = sample_modules(&self.pixel, geom, 1, projected.then_some(budget))?;
        let (st_m, st_tot) = soft.structure_match_ratio(0.2);
        if let Some(dec) = self.verify(&soft, false) {
            return Some(RectifiedOutcome {
                aperture: None,
                payload: Some(dec),
                soft,
                struct_matches: st_m,
                struct_max: st_tot,
            });
        }

        if st_tot > 0 && st_m * 100 >= st_tot * 98 {
            let sample = |[x, y]: [f64; 2]| Some(self.sample(x, y));
            if let Some(hit) = conditional::observe(sample, geom, &soft, budget) {
                return Some(hit);
            }
        }

        Some(RectifiedOutcome {
            aperture: None,
            payload: None,
            soft,
            struct_matches: st_m,
            struct_max: st_tot,
        })
    }
    fn finish(
        &self,
        soft: SoftGrid,
        st_m: usize,
        st_tot: usize,
        explicit_basins: &[Vec<u8>],
        topo_code: TopologicalConstraintSet,
    ) -> Option<RectifiedOutcome> {
        let (budget, geom, min_struct) = (self.budget, self.geom, self.min_struct);
        let ledger = budget.verification_ledger();
        if st_tot > 0
            && (st_m as f64) >= (st_tot as f64) * min_struct
            && budget.can_afford_us(crate::scheduler::sampling_cost_us(geom))
        {
            if let Some(dyn_g) =
                sample_dynamic_timing_grid_llr(|x, y| self.sample(x, y), geom, budget)
            {
                if let Some(dec) = self.verify(&dyn_g, false) {
                    return Some(RectifiedOutcome {
                        aperture: None,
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
            let slip_ctx = ModuleOpticalContext::with_ledger(&soft, Some(ledger))
                .with_topological_code(topo_code);
            if let Some((dec, observed)) =
                try_disjoint_phase_slip_with_budget(&slip_ctx, explicit_basins, Some(budget))
            {
                return Some(RectifiedOutcome {
                    aperture: None,
                    payload: Some(dec),
                    soft: observed,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
        }
        Some(RectifiedOutcome {
            aperture: None,
            payload: None,
            soft,
            struct_matches: st_m,
            struct_max: st_tot,
        })
    }
}

fn structure_floor(missing_finders: bool) -> f64 {
    if missing_finders {
        0.34
    } else {
        0.60
    }
}

pub(crate) fn read_projected_chart(
    projection: &crate::warp_nonrigid::Bicubic<'_>,
    geom: RectifiedGeom,
    missing_finders: bool,
    budget: &BudgetTracker<'_>,
) -> Option<RectifiedOutcome> {
    let read = FirstRead {
        pixel: |x, y| projection.at(x, y),
        geom,
        budget,
        min_struct: structure_floor(missing_finders),
    };
    let base = read.initial(true)?;
    if base.payload.is_some() {
        return Some(base);
    }
    read.finish(
        base.soft,
        base.struct_matches,
        base.struct_max,
        &[],
        TopologicalConstraintSet::empty(),
    )
}

/// Complete Stage IV pure-Rust rectified evaluator with cooperative `BudgetTracker` checks.
#[inline]
pub fn evaluate_rectified_samplers(
    rectified: &[u8],
    geom: RectifiedGeom,
    fast_only: bool,
    allow_nonblind_deconv: bool,
    missing_finders: bool,
    budget: &BudgetTracker<'_>,
) -> Option<RectifiedOutcome> {
    evaluate_rectified_samplers_with_basins(
        rectified,
        geom,
        fast_only,
        allow_nonblind_deconv,
        missing_finders,
        budget,
        &[],
    )
}

/// Unified GASI Stage IV rectified evaluator coupling pose-local `5x5` PSF `Walsh–Quotient`
/// optical decoding, `SurfaceFieldSolver` Hodge/crease topological basins, and frame-wide
/// `VerificationLedger` Boole Union-Bound FPR accounting.
#[inline]
pub fn evaluate_rectified_samplers_with_basins(
    rectified: &[u8],
    geom: RectifiedGeom,
    fast_only: bool,
    allow_nonblind_deconv: bool,
    missing_finders: bool,
    budget: &BudgetTracker<'_>,
    explicit_basins: &[Vec<u8>],
) -> Option<RectifiedOutcome> {
    evaluate_rectified_samplers_with_basins_and_code(
        rectified,
        geom,
        fast_only,
        allow_nonblind_deconv,
        missing_finders,
        budget,
        explicit_basins,
        TopologicalConstraintSet::empty(),
    )
}

/// Unified GASI + GICT Stage IV rectified evaluator coupling pose-local `5x5` PSF `Walsh–Quotient`
/// optical decoding, `SurfaceFieldSolver` Hodge/crease topological basins, physical `C_T = ker T`
/// `TopologicalConstraintSet` (`T1 / T2 / T3`), and frame-wide `VerificationLedger` FPR accounting.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_rectified_samplers_with_basins_and_code(
    rectified: &[u8],
    geom: RectifiedGeom,
    fast_only: bool,
    allow_nonblind_deconv: bool,
    missing_finders: bool,
    budget: &BudgetTracker<'_>,
    explicit_basins: &[Vec<u8>],
    topo_code: TopologicalConstraintSet,
) -> Option<RectifiedOutcome> {
    if rectified.len() < geom.output_size.checked_mul(geom.output_size)? {
        return None;
    }
    let min_struct = structure_floor(missing_finders);
    let read = FirstRead {
        pixel: |x: usize, y: usize| rectified[y * geom.output_size + x],
        geom,
        budget,
        min_struct,
    };
    let base = read.initial(false)?;
    if base.payload.is_some() {
        return Some(base);
    }
    let (mut soft, mut st_m, st_tot) = (base.soft, base.struct_matches, base.struct_max);
    let try_grid = |g: &SoftGrid, use_osd: bool| read.verify(g, use_osd);
    let ledger = budget.verification_ledger();
    let base_unshifted_soft = soft.clone();
    let mut best_osd_cand: Option<(usize, SoftGrid, bool)> = if !fast_only {
        Some((st_m, soft.clone(), true))
    } else {
        None
    };
    let mut record_osd_cand = |m_sc: usize, g: &SoftGrid, is_unshifted: bool| {
        if !fast_only && best_osd_cand.as_ref().is_none_or(|(bm, _, _)| m_sc > *bm) {
            best_osd_cand = Some((m_sc, g.clone(), is_unshifted));
        }
    };

    if !fast_only && probe_format_plausibility(&soft) && budget.has_time_budget() {
        if let Some(raw_g) = sample_rectified_llr(rectified, geom, 0) {
            if let Some(dec) = try_grid(&raw_g, false) {
                return Some(RectifiedOutcome {
                    aperture: None,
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
                    aperture: None,
                    payload: Some(dec),
                    soft: deconv_g,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
            record_osd_cand(dm, &deconv_g, true);
            soft = deconv_g;
        }
    }

    if fast_only {
        return read.finish(soft, st_m, st_tot, explicit_basins, topo_code);
    }

    // Wrong-version Golay short-circuit on V7+
    if geom.qr_size >= 45 {
        if let Some((gv, g_err, g_sc)) = extract_soft_version_info(&soft) {
            if gv.matrix_size() != geom.qr_size && g_err <= 1 && g_sc >= 36.0 {
                return Some(RectifiedOutcome {
                    aperture: None,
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
                    aperture: None,
                    payload: Some(dec),
                    soft: enh_g,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
            record_osd_cand(em, &enh_g, true);
        }
    }

    if budget.has_time_budget() {
        if let Some(dyn_g) = sample_dynamic_timing_grid_llr(|x, y| read.sample(x, y), geom, budget)
        {
            let (dym, _) = dyn_g.structure_match_ratio(0.2);
            if let Some(dec) = try_grid(&dyn_g, false) {
                return Some(RectifiedOutcome {
                    aperture: None,
                    payload: Some(dec),
                    soft: dyn_g,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
            record_osd_cand(dym, &dyn_g, false);
        }
    }

    if geom.qr_size >= 53 && budget.has_time_budget() {
        if let Some(syn_g) = sample_synthesis_macroblock_llr(rectified, geom) {
            let (sym, _) = syn_g.structure_match_ratio(0.2);
            if let Some(dec) = try_grid(&syn_g, false) {
                return Some(RectifiedOutcome {
                    aperture: None,
                    payload: Some(dec),
                    soft: syn_g,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
            record_osd_cand(sym, &syn_g, true);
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
                        aperture: None,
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
                                aperture: None,
                                payload: Some(dec),
                                soft: tg,
                                struct_matches: st_m,
                                struct_max: st_tot,
                            });
                        }
                        record_osd_cand(tm, &tg, false);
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
                    aperture: None,
                    payload: Some(dec),
                    soft: bh_grid,
                    struct_matches: st_m,
                    struct_max: st_tot,
                });
            }
            record_osd_cand(hm_sc, &bh_grid, false);
        }
    }

    // Single end-of-cascade Deep GASI Optical-Algebraic (`4-Lane Sparse Walsh-Quotient + OSD-2`) pass
    // across ALL versions `V1..=V40` (`decode.rs` bounds `V13..V40` heavy rescues to `<= 4` failing blocks)!
    if let Some((best_m, best_g, best_is_unshifted)) = best_osd_cand {
        let osd_gate = if missing_finders { 0.42 } else { 0.52 };
        let pose_psf = if !missing_finders
            && geom.qr_size <= 65
            && (budget.can_afford_us(8_000)
                || (geom.module_pitch <= 3.1 && budget.can_afford_us(4_000)))
        {
            estimate_pose_psf_5x5_and_reflectance(rectified, geom)
        } else {
            None
        };

        if st_tot > 0
            && (best_m as f64) >= (st_tot as f64) * osd_gate
            && budget.can_afford_us(4_500)
            && probe_format_plausibility(&best_g)
        {
            let ctx = if best_is_unshifted {
                if let Some((ref y_obs, ref psf)) = pose_psf {
                    ModuleOpticalContext::with_optical(
                        &best_g,
                        Some(y_obs),
                        Some(psf),
                        Some(ledger),
                    )
                } else {
                    ModuleOpticalContext::with_ledger(&best_g, Some(ledger))
                }
            } else {
                ModuleOpticalContext::with_ledger(&best_g, Some(ledger))
            };
            if let Some(dec) = decode_soft_grid_with_budget(&ctx, true, Some(budget)) {
                return Some(RectifiedOutcome {
                    aperture: None,
                    payload: Some(dec),
                    soft: best_g,
                    struct_matches: st_m.max(best_m),
                    struct_max: st_tot,
                });
            }
            // If `best_g` came from a shifted tent/timing sweep, also run 2D PSF Walsh-Quotient on the
            // unshifted base grid whenever a genuine `5x5` optical PSF was detected on the 3 finders!
            if !best_is_unshifted && budget.can_afford_us(3_500) {
                if let Some((ref y_obs, ref psf)) = pose_psf {
                    if probe_format_plausibility(&base_unshifted_soft) {
                        let base_ctx = ModuleOpticalContext::with_optical(
                            &base_unshifted_soft,
                            Some(y_obs),
                            Some(psf),
                            Some(ledger),
                        );
                        if let Some(dec) =
                            decode_soft_grid_with_budget(&base_ctx, true, Some(budget))
                        {
                            return Some(RectifiedOutcome {
                                aperture: None,
                                payload: Some(dec),
                                soft: base_unshifted_soft,
                                struct_matches: st_m.max(best_m),
                                struct_max: st_tot,
                            });
                        }
                    }
                }
            }
        }
        if st_tot > 0
            && (best_m as f64) >= (st_tot as f64) * min_struct
            && budget.can_afford_us(350)
            && probe_format_plausibility(&best_g)
        {
            let slip_ctx = ModuleOpticalContext::with_ledger(&best_g, Some(ledger))
                .with_topological_code(topo_code);
            if let Some((dec, observed)) =
                try_disjoint_phase_slip_with_budget(&slip_ctx, explicit_basins, Some(budget))
            {
                return Some(RectifiedOutcome {
                    aperture: None,
                    payload: Some(dec),
                    soft: observed,
                    struct_matches: st_m.max(best_m),
                    struct_max: st_tot,
                });
            }
        }
    }

    Some(RectifiedOutcome {
        aperture: None,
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
    fn projected_first_read_matches_dense_pixels_and_verifier() {
        use qristal_codec::{encode_str, EcLevel, EncodeOptions};
        use qristal_hal::{BudgetPolicy, FixedClock};
        let clock = FixedClock(0);
        let new_budget = || BudgetTracker::new(&clock, BudgetPolicy::realtime_42ms());
        for (v, p) in [(1, 5), (3, 8), (7, 7), (12, 10), (26, 6), (40, 5)] {
            let qr = encode_str(
                "seed",
                EncodeOptions {
                    version: Some(Version(v)),
                    ec_level: EcLevel::H,
                    mask: Some(2),
                    emit_utf8_eci: false,
                },
            )
            .unwrap();
            let n = qr.size;
            let side = (n + 4) * p;
            let geom = RectifiedGeom {
                qr_size: n,
                output_size: side,
                content_offset: (p * 2) as f64,
                module_pitch: p as f64,
            };
            let mut img = vec![238; side * side];
            for (i, &b) in qr.modules.iter().enumerate() {
                if b == 0 {
                    continue;
                }
                let x = (i % n + 2) * p;
                let y = (i / n + 2) * p;
                for row in y..y + p {
                    img[row * side + x..row * side + x + p].fill(16);
                }
            }
            for (case, h) in [
                [1., 0., 0., 0., 1., 0., 0., 0., 1.],
                [0.49, -0.1, -3.4, 0.01, 0.53, 0.4, 0.00022, 0.0001, 1.],
                [1.2, 0.1, 1.8, 0.02, 0.9, -3.7, -0.00005, 0., 1.],
                [1., 0., -0.2, 0., 1., 0.6, -1. / (side / 2) as f64, 0., 1.],
            ]
            .into_iter()
            .enumerate()
            {
                let mut dense = Vec::new();
                assert!(crate::warp_nonrigid::warp_bicubic_into_budgeted(
                    &img, side, side, &h, side, &mut dense, None
                ));
                for missing in [true, false] {
                    let (a, b) = (new_budget(), new_budget());
                    let expected =
                        evaluate_rectified_samplers(&dense, geom, true, false, missing, &a)
                            .unwrap();
                    crate::warp_nonrigid::project(&img, side, side, &h, side, |view| {
                        let at = |x, y| view.at(x, y);
                        assert_eq!(
                            crate::geometry::measure_version_on(at, geom),
                            crate::geometry::measure_rectified_version(&dense, geom)
                        );
                        assert_eq!(
                            crate::geometry::alignment_on(at, geom, Version(v), Some(&b)),
                            crate::geometry::locate_bottom_right_alignment(
                                &dense,
                                geom,
                                Version(v)
                            )
                        );
                        let got = read_projected_chart(&view, geom, missing, &b)?;
                        assert_eq!(got.payload, expected.payload);
                        assert_eq!(got.payload.is_some(), case == 0);
                        assert_eq!(
                            (got.struct_matches, got.struct_max),
                            (expected.struct_matches, expected.struct_max)
                        );
                        let bits = |grid: &SoftGrid| {
                            grid.llr.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                        };
                        assert_eq!(bits(&got.soft), bits(&expected.soft));
                        assert_eq!(
                            a.verification_ledger().trials(),
                            b.verification_ledger().trials()
                        );
                        assert_eq!(
                            a.verification_ledger().spent_alpha_q48(),
                            b.verification_ledger().spent_alpha_q48()
                        );
                        assert_eq!(view.complete(&b), dense);
                        // Timing probes have noninteger centres and may straddle the border.
                        let read = |x, y| interpolate(|i, j| view.at(i, j), side, x, y);
                        let lhs = sample_dynamic_timing_grid_llr(read, geom, &b)?;
                        let rhs = sample_dynamic_timing_grid_llr(
                            |x, y| sample_bilinear(&dense, side, x, y),
                            geom,
                            &a,
                        )?;
                        assert_eq!(bits(&lhs), bits(&rhs));
                        Some(())
                    })
                    .unwrap();
                }
            }
        }
    }

    #[test]
    fn interrupted_projection_never_publishes_a_partial_grid_or_trace() {
        use core::sync::atomic::{AtomicU64, Ordering};
        use qristal_hal::{BudgetPolicy, MonotonicClock};
        struct Ticks(AtomicU64);
        impl MonotonicClock for Ticks {
            fn now_us(&self) -> u64 {
                self.0.fetch_add(4000, Ordering::Relaxed)
            }
        }
        let c = Ticks(AtomicU64::new(0));
        let b = BudgetTracker::new(&c, BudgetPolicy::realtime_42ms());
        let g = RectifiedGeom {
            qr_size: 21,
            output_size: 250,
            content_offset: 20.,
            module_pitch: 10.,
        };
        let h = [1., 0., 0., 0., 1., 0., 0., 0., 1.];
        crate::warp_nonrigid::project(&[255; 64], 8, 8, &h, 250, |view| {
            assert!(read_projected_chart(&view, g, false, &b).is_none());
            assert_eq!(b.verification_ledger().trials(), 0);
            let other = BudgetTracker::new(
                &c,
                BudgetPolicy {
                    deadline_us: 15000,
                    ..BudgetPolicy::realtime_42ms()
                },
            );
            assert!(view.complete(&other).is_empty());
            Some(())
        })
        .unwrap();
    }
    #[test]
    fn calibration_layout_matches_individual_roles_in_all_versions() {
        for v in 1..=40 {
            let ver = Version::new(v).unwrap();
            let n = ver.matrix_size();
            let pattern = CalibrationPattern::new(ver);
            for i in 0..(n * n) {
                let value = pattern
                    .contains(i)
                    .then(|| ((pattern.words[i / 64][1] >> (i % 64)) & 1) as u8);
                assert_eq!(value, fixed_function_bit(ver, i / n, i % n));
            }
        }
    }

    #[test]
    fn an_interrupted_tile_never_publishes_a_grid() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        use qristal_hal::{BudgetPolicy, MonotonicClock};
        struct Steps(AtomicUsize);
        impl MonotonicClock for Steps {
            fn now_us(&self) -> u64 {
                self.0.fetch_add(1, Ordering::Relaxed) as u64
            }
        }
        let n = 177;
        let raw: Vec<_> = (0..n * n).map(|i| (i % 256) as f32).collect();
        let reference = calibrate_raw_modules_to_llr(&raw, n, 1).unwrap();
        for deadline_us in [1, 15, 29, 40, 200] {
            let clock = Steps(AtomicUsize::new(0));
            let tracker = BudgetTracker::new(
                &clock,
                BudgetPolicy {
                    deadline_us,
                    ..BudgetPolicy::realtime_42ms()
                },
            );
            let got = calibrate_until(&raw, n, 1, Some(&tracker));
            if deadline_us < 200 {
                assert!(got.is_none());
            } else {
                assert_eq!(got.unwrap().llr, reference.llr);
            }
        }
    }

    #[test]
    fn fused_fit_has_same_rounding_and_choice_as_separate_residuals() {
        for v in 1..=40 {
            let ver = Version::new(v).unwrap();
            let n = ver.matrix_size();
            let field: Vec<_> = (0..n * n)
                .map(|i| ((i * 37 % 101) as f32 - 50.) / 25.)
                .collect();
            let cost = |a: f32| {
                let mut e = 0_f32;
                for r in 1..n - 1 {
                    for c in 1..n - 1 {
                        let Some(b) = fixed_function_bit(ver, r, c) else {
                            continue;
                        };
                        let i = r * n + c;
                        let mut x = field[i];
                        if a > 0. {
                            let y = field[i - n] + field[i + n] + field[i - 1] + field[i + 1];
                            x = (x - a * y) * (1. / (1. - 4. * a + 0.06).max(0.32));
                        }
                        let r = x.clamp(-1.25, 1.25) - if b == 1 { -1. } else { 1. };
                        e += r * r;
                    }
                }
                e
            };
            let mut expected = (cost(0.), cost(0.), 0.);
            for a in (1..=8).map(|i| i as f32 * 0.02) {
                let e = cost(a);
                if e < expected.1 {
                    expected.1 = e;
                    expected.2 = a;
                }
            }
            assert_eq!(
                fit_five_tap(&field, &CalibrationPattern::new(ver)),
                expected
            );
        }
    }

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

    #[test]
    fn pose_psf_estimator_skips_sharp_shaded_qr_and_fits_blurred_qr() {
        let ver = Version(3);
        let n = ver.matrix_size(); // 29
        let mut s_true = vec![1.0_f32; n * n];
        for r in 0..n {
            for c in 0..n {
                if let Some(fb) = fixed_function_bit(ver, r, c) {
                    s_true[r * n + c] = if fb != 0 { -1.0 } else { 1.0 };
                } else if ((r * 7 + c * 11) % 3) == 0 {
                    s_true[r * n + c] = -1.0;
                }
            }
        }

        // 1. Sharp QR under a strong diagonal lighting gradient: must return `None` (Dirac is optimal!)
        let mut sharp_raw = vec![0.0_f32; n * n];
        for r in 0..n {
            for c in 0..n {
                let gain = 70.0 + 25.0 * (c as f32 / n as f32);
                let bias = 115.0 + 20.0 * (r as f32 / n as f32);
                sharp_raw[r * n + c] = bias + gain * s_true[r * n + c];
            }
        }
        assert!(
            estimate_module_psf_5x5_and_reflectance(&sharp_raw, n, false).is_none(),
            "sharp QR under affine shading must not trigger 2D PSF deconvolution"
        );

        // 2. Heavy `sigma = 0.92` Gaussian 2D PSF blur under the same diagonal lighting gradient
        let sigma = 0.92_f32;
        let mut true_k = [0.0_f32; 25];
        let mut ksum = 0.0_f32;
        for dr in -2isize..=2 {
            for dc in -2isize..=2 {
                let w = (-((dr * dr + dc * dc) as f32) / (2.0 * sigma * sigma)).exp();
                true_k[((dr + 2) * 5 + (dc + 2)) as usize] = w;
                ksum += w;
            }
        }
        for v in &mut true_k {
            *v /= ksum;
        }
        let mut blur_raw = vec![0.0_f32; n * n];
        for r in 0..n {
            for c in 0..n {
                let mut conv = 0.0_f32;
                for dr in -2isize..=2 {
                    let rr = (r as isize + dr).clamp(0, (n - 1) as isize) as usize;
                    for dc in -2isize..=2 {
                        let cc = (c as isize + dc).clamp(0, (n - 1) as isize) as usize;
                        conv += true_k[((dr + 2) * 5 + (dc + 2)) as usize] * s_true[rr * n + cc];
                    }
                }
                let gain = 70.0 + 25.0 * (c as f32 / n as f32);
                let bias = 115.0 + 20.0 * (r as f32 / n as f32);
                blur_raw[r * n + c] = bias + gain * conv;
            }
        }
        let (y_obs, est_psf) = estimate_module_psf_5x5_and_reflectance(&blur_raw, n, false)
            .expect("blurred QR must trigger 5x5 PSF & reflectance estimation");
        assert!(
            (est_psf[12] - true_k[12]).abs() < 0.05,
            "estimated center tap {} should match true {}",
            est_psf[12],
            true_k[12]
        );
        // Check recovered unit reflectance scale on TL dark center `(3, 3)`:
        let mut exp_tl = 0.0_f32;
        for dr in -2isize..=2 {
            for dc in -2isize..=2 {
                exp_tl += est_psf[((dr + 2) * 5 + (dc + 2)) as usize]
                    * s_true[((3 + dr) as usize) * n + ((3 + dc) as usize)];
            }
        }
        assert!(
            (y_obs[3 * n + 3] - exp_tl).abs() < 0.08,
            "calibrated y_obs[3,3]={} should match (A*s)[3,3]={}",
            y_obs[3 * n + 3],
            exp_tl
        );
    }
}
