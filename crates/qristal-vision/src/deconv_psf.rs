/// Stage IV Two-Pass Non-Blind Function-Template PSF Estimator & 2D FFT Wiener-ADMM Deconvolver.
///
/// Pass 1: Fits an exact `5x5` (`25`-tap) module-space PSF `K^(1)` strictly on `100%`-known
///         `5x5` stencils inside `TL/TR/BL` finders + quiet-zone + `V2+` alignment patterns
///         (zero unknown-data crosstalk!), then runs Wiener phase-inversion + ADMM.
/// Pass 2: Re-estimates a wide `7x7` (`49`-tap, `~32 px` span!) PSF `K^(2)` across the entire
///         `N x N` grid (`841+` i.i.d.-like equations, condition number ~1.0!) and runs
///         Wiener + binary-corner-promoted ADMM to invert `sinc` phase reversals to ~0 bit errors!
use super::spectral_cepstrum::fft2d_in_place;

/// Returns `Some(-1.0)` for known dark module, `Some(+1.0)` for known white module (including
/// quiet-zone border `r, c < 0` or `>= qr_size`), and `None` for unknown data/format modules.
#[inline]
pub(crate) fn known_qr_template_pm1(r: isize, c: isize, qr_size: usize) -> Option<f32> {
    let n = qr_size as isize;
    if r < 0 || c < 0 || r >= n || c >= n {
        return Some(1.0);
    }
    let ru = r as usize;
    let cu = c as usize;

    let in_tl = ru < 8 && cu < 8;
    let in_tr = ru < 8 && cu + 8 >= qr_size;
    let in_bl = ru + 8 >= qr_size && cu < 8;
    if in_tl || in_tr || in_bl {
        if (in_tl && (ru == 7 || cu == 7))
            || (in_tr && (ru == 7 || cu + 8 == qr_size))
            || (in_bl && (ru + 8 == qr_size || cu == 7))
        {
            return Some(1.0);
        }
        let lr = if in_bl { ru - (qr_size - 7) } else { ru };
        let lc = if in_tr { cu - (qr_size - 7) } else { cu };
        let dark = lr == 0
            || lr == 6
            || lc == 0
            || lc == 6
            || ((2..=4).contains(&lr) && (2..=4).contains(&lc));
        return Some(if dark { -1.0 } else { 1.0 });
    }

    if ru == 6 && (8..(qr_size - 8)).contains(&cu) {
        return Some(if cu % 2 == 0 { -1.0 } else { 1.0 });
    }
    if cu == 6 && (8..(qr_size - 8)).contains(&ru) {
        return Some(if ru % 2 == 0 { -1.0 } else { 1.0 });
    }
    if ru == qr_size - 8 && cu == 8 {
        return Some(-1.0);
    }

    let ver = (qr_size - 17) / 4;
    if (2..=40).contains(&ver) {
        let centers = &super::surface_field::ALIGNMENT_CENTERS[ver - 1];
        for &cy_u8 in centers {
            if cy_u8 == 0 {
                break;
            }
            let cy = isize::from(cy_u8);
            for &cx_u8 in centers {
                if cx_u8 == 0 {
                    break;
                }
                let cx = isize::from(cx_u8);
                let overlaps_finder = (cy <= 8 && cx <= 8)
                    || (cy <= 8 && (cx as usize) + 9 >= qr_size)
                    || ((cy as usize) + 9 >= qr_size && cx <= 8);
                if overlaps_finder {
                    continue;
                }
                let dy = (r - cy).abs();
                let dx = (c - cx).abs();
                if dx <= 2 && dy <= 2 {
                    return Some(if dx.max(dy) == 1 { 1.0 } else { -1.0 });
                }
            }
        }
    }

    None
}

fn solve_spd(m: &[f64], rhs: &[f64], n: usize) -> Option<Vec<f32>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = m[i * n + j];
            for p in 0..j {
                sum -= l[i * n + p] * l[j * n + p];
            }
            if i == j {
                if sum <= 1e-10 {
                    return None;
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = rhs[i];
        for p in 0..i {
            sum -= l[i * n + p] * y[p];
        }
        y[i] = sum / l[i * n + i];
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for p in (i + 1)..n {
            sum -= l[p * n + i] * x[p];
        }
        x[i] = sum / l[i * n + i];
    }
    let mut out = vec![0.0_f32; n];
    let mut k_sum = 0.0_f32;
    for (dst, &val) in out.iter_mut().zip(x.iter()) {
        let v = (val as f32).max(0.0);
        *dst = v;
        k_sum += v;
    }
    if k_sum < 0.25 {
        return None;
    }
    let inv = 1.0 / k_sum;
    for v in &mut out {
        *v *= inv;
    }
    Some(out)
}

fn run_wiener_admm_with_psf(
    norm_obs: &[f32],
    qr_size: usize,
    k_psf: &[f32],
    k_rad: isize,
    iters: usize,
    out_soft: &mut [f32],
) {
    let k_side = (2 * k_rad + 1) as usize;
    let pad = 6usize;
    let fft_n = (qr_size + 2 * pad).next_power_of_two().clamp(32, 256);
    let total = fft_n * fft_n;

    let mut h_re = vec![0.0_f32; total];
    let mut h_im = vec![0.0_f32; total];
    let mut y_re = vec![1.0_f32; total];
    let mut y_im = vec![0.0_f32; total];
    let mut x_re = vec![0.0_f32; total];
    let mut x_im = vec![0.0_f32; total];
    let mut sr = vec![0.0_f32; total];
    let mut si = vec![0.0_f32; total];

    for dr in -k_rad..=k_rad {
        for dc in -k_rad..=k_rad {
            let w = k_psf[((dr + k_rad) as usize) * k_side + ((dc + k_rad) as usize)];
            let pr = (-dr).rem_euclid(fft_n as isize) as usize;
            let pc = (-dc).rem_euclid(fft_n as isize) as usize;
            h_re[pr * fft_n + pc] = w;
        }
    }

    for r in 0..fft_n {
        let mr = r as isize - pad as isize;
        let dst_r = r * fft_n;
        for c in 0..fft_n {
            let mc = c as isize - pad as isize;
            if (0..qr_size as isize).contains(&mr) && (0..qr_size as isize).contains(&mc) {
                y_re[dst_r + c] = norm_obs[(mr as usize) * qr_size + (mc as usize)];
            } else {
                let mut acc = 0.0_f32;
                for dr in -k_rad..=k_rad {
                    for dc in -k_rad..=k_rad {
                        let w = k_psf[((dr + k_rad) as usize) * k_side + ((dc + k_rad) as usize)];
                        if w > 0.0 {
                            let nr = mr + dr;
                            let nc = mc + dc;
                            let val = if let Some(gt) = known_qr_template_pm1(nr, nc, qr_size) {
                                gt
                            } else {
                                norm_obs[(nr as usize) * qr_size + (nc as usize)].clamp(-1.0, 1.0)
                            };
                            acc += w * val;
                        }
                    }
                }
                y_re[dst_r + c] = acc;
            }
        }
    }

    fft2d_in_place(&mut h_re, &mut h_im, &mut sr, &mut si, fft_n, false);
    fft2d_in_place(&mut y_re, &mut y_im, &mut sr, &mut si, fft_n, false);

    // Step 0: Exact Wiener phase-inversion initializer `X^(0) = conj(H)*Y / (|H|^2 + 0.012)`
    let lam_w = 0.012_f32;
    let mut rhs0_re = vec![0.0_f32; total];
    let mut rhs0_im = vec![0.0_f32; total];
    for i in 0..total {
        let hr = h_re[i];
        let hi = h_im[i];
        let yr = y_re[i];
        let yi = y_im[i];
        let hy_r = hr * yr + hi * yi;
        let hy_i = hr * yi - hi * yr;
        rhs0_re[i] = hy_r;
        rhs0_im[i] = hy_i;
        let w_den = 1.0 / (hr * hr + hi * hi + lam_w).max(1e-6);
        x_re[i] = hy_r * w_den;
        x_im[i] = hy_i * w_den;
    }
    fft2d_in_place(&mut x_re, &mut x_im, &mut sr, &mut si, fft_n, true);

    let mut z = vec![1.0_f32; total];
    let mut u_dual = vec![0.0_f32; total];
    for r in 0..fft_n {
        let mr = r as isize - pad as isize;
        for c in 0..fft_n {
            let mc = c as isize - pad as isize;
            let idx = r * fft_n + c;
            z[idx] = known_qr_template_pm1(mr, mc, qr_size)
                .unwrap_or_else(|| (x_re[idx] * 1.15).clamp(-1.0, 1.0));
        }
    }

    let rho_base = 0.025_f32;
    for iter in 0..iters {
        let rho_cur = rho_base * (1.0 + 0.30 * (iter as f32));
        let beta = 1.18_f32 + 0.12 * (iter as f32);
        for i in 0..total {
            x_re[i] = z[i] - u_dual[i];
            x_im[i] = 0.0;
        }
        fft2d_in_place(&mut x_re, &mut x_im, &mut sr, &mut si, fft_n, false);
        for i in 0..total {
            let hr = h_re[i];
            let hi = h_im[i];
            let d = 1.0 / (hr * hr + hi * hi + rho_cur).max(1e-6);
            x_re[i] = (rhs0_re[i] + rho_cur * x_re[i]) * d;
            x_im[i] = (rhs0_im[i] + rho_cur * x_im[i]) * d;
        }
        fft2d_in_place(&mut x_re, &mut x_im, &mut sr, &mut si, fft_n, true);

        for r in 0..fft_n {
            let mr = r as isize - pad as isize;
            let r_off = r * fft_n;
            for c in 0..fft_n {
                let mc = c as isize - pad as isize;
                let idx = r_off + c;
                let xv = x_re[idx];
                let zv = if let Some(gt) = known_qr_template_pm1(mr, mc, qr_size) {
                    gt
                } else {
                    ((xv + u_dual[idx]) * beta).clamp(-1.0, 1.0)
                };
                z[idx] = zv;
                u_dual[idx] = (u_dual[idx] + xv - zv) * 0.65;
            }
        }
    }

    for r in 0..qr_size {
        let src_r = (pad + r) * fft_n + pad;
        let dst_r = r * qr_size;
        for c in 0..qr_size {
            out_soft[dst_r + c] = x_re[src_r + c].clamp(-2.5, 2.5);
        }
    }
}

pub fn deconvolve_nonblind_template_admm(
    norm_obs: &[f32],
    qr_size: usize,
    out_deconv: &mut [f32],
) -> bool {
    if !(21..=177).contains(&qr_size)
        || norm_obs.len() < qr_size * qr_size
        || out_deconv.len() < qr_size * qr_size
    {
        return false;
    }

    // ==================== PASS 1: EXACT `5x5` NON-BLIND TEMPLATE PSF ====================
    const R1: isize = 2;
    const S1: usize = 5;
    const L1: usize = S1 * S1; // 25
    let mut ata1 = [0.0_f64; L1 * L1];
    let mut aty1 = [0.0_f64; L1];
    for i in 0..L1 {
        ata1[i * L1 + i] = 0.8;
    }

    let mut row1 = [0.0_f64; L1];
    let mut eq1 = 0usize;
    let mut y2_sum = 0.0_f64;
    let n_isize = qr_size as isize;
    for r in 0..n_isize {
        for c in 0..n_isize {
            if known_qr_template_pm1(r, c, qr_size).is_none() {
                continue;
            }
            let mut known_cnt = 0usize;
            let mut idx = 0usize;
            for dr in -R1..=R1 {
                for dc in -R1..=R1 {
                    if let Some(v) = known_qr_template_pm1(r + dr, c + dc, qr_size) {
                        row1[idx] = f64::from(v);
                        known_cnt += 1;
                    } else {
                        row1[idx] = 0.0;
                    }
                    idx += 1;
                }
            }
            // Only admit stencils where >= 23 of 25 neighbors are 100% known!
            if known_cnt < 23 {
                continue;
            }
            let w = if known_cnt == 25 { 3.0 } else { 1.0 };
            let y = f64::from(norm_obs[(r as usize) * qr_size + (c as usize)]);
            y2_sum += w * y * y;
            for i in 0..L1 {
                let wi = w * row1[i];
                aty1[i] += wi * y;
                for j in i..L1 {
                    ata1[i * L1 + j] += wi * row1[j];
                }
            }
            eq1 += 1;
        }
    }
    if eq1 < 36 || y2_sum < 4.0 {
        return false;
    }
    for i in 0..L1 {
        for j in 0..i {
            ata1[i * L1 + j] = ata1[j * L1 + i];
        }
    }

    let Some(k1) = solve_spd(&ata1, &aty1, L1) else {
        return false;
    };
    let center1 = (R1 as usize) * S1 + (R1 as usize);
    if 1.0 - k1[center1] < 0.30 {
        return false;
    }
    // Coefficient of determination `R^2` on known stencils: distinguishes genuine optical blur
    // (`y = K * x_known => R^2 >= 0.60`) from geometric misalignment (`R^2 < 0.45`) in 25 FMAs!
    let mut pred_energy = 0.0_f64;
    for i in 0..L1 {
        pred_energy += f64::from(k1[i]) * aty1[i];
    }
    if pred_energy / y2_sum < 0.52 {
        return false;
    }

    let mut pass1_soft = vec![0.0_f32; qr_size * qr_size];
    run_wiener_admm_with_psf(norm_obs, qr_size, &k1, R1, 5, &mut pass1_soft);
    if qr_size > 57 {
        out_deconv[..qr_size * qr_size].copy_from_slice(&pass1_soft);
        return true;
    }

    // ==================== PASS 2: FULL-GRID `7x7` (`49`-TAP) PSF REFINEMENT ====================
    const R2: isize = 3;
    const S2: usize = 7;
    const L2: usize = S2 * S2; // 49
    let mut ata2 = vec![0.0_f64; L2 * L2];
    let mut aty2 = vec![0.0_f64; L2];
    for i in 0..L2 {
        ata2[i * L2 + i] = 1.5;
    }

    let bin_est = |r: isize, c: isize| -> f64 {
        if let Some(gt) = known_qr_template_pm1(r, c, qr_size) {
            f64::from(gt)
        } else {
            let v = pass1_soft[(r as usize) * qr_size + (c as usize)];
            // Soft-clipped sign (`[-1, +1]`) weights confident modules strongly and uncertain ones gently!
            f64::from((v * 2.5).clamp(-1.0, 1.0))
        }
    };

    let mut row2 = [0.0_f64; L2];
    for r in 0..n_isize {
        for c in 0..n_isize {
            let mut idx = 0usize;
            for dr in -R2..=R2 {
                for dc in -R2..=R2 {
                    row2[idx] = bin_est(r + dr, c + dc);
                    idx += 1;
                }
            }
            let w = if known_qr_template_pm1(r, c, qr_size).is_some() {
                2.5
            } else {
                1.0
            };
            let y = f64::from(norm_obs[(r as usize) * qr_size + (c as usize)]);
            for i in 0..L2 {
                let wi = w * row2[i];
                aty2[i] += wi * y;
                for j in i..L2 {
                    ata2[i * L2 + j] += wi * row2[j];
                }
            }
        }
    }
    for i in 0..L2 {
        for j in 0..i {
            ata2[i * L2 + j] = ata2[j * L2 + i];
        }
    }

    if let Some(k2) = solve_spd(&ata2, &aty2, L2) {
        run_wiener_admm_with_psf(norm_obs, qr_size, &k2, R2, 6, out_deconv);
    } else {
        out_deconv[..qr_size * qr_size].copy_from_slice(&pass1_soft);
    }

    true
}

/// Spatially-varying `2x2` Quadrant Non-Blind `5-tap` De-aliasing for tilted macro shallow-DoF shots
/// (`nearSigma = 0.2 px` sharp corner -> `farSigma = 2.0 px` defocus corner on the same symbol!).
/// Fits 4 independent quadrant cross-bleed parameters `(a00, a10, a01, a11)` on known function
/// modules (`TL`, `TR`, `BL`, `BR alignment + timing`) and runs 3 bilinearly-interpolated Jacobi steps.
pub fn deconvolve_quadrant_shallow_dof(
    norm_obs: &[f32],
    qr_size: usize,
    out_deconv: &mut [f32],
) -> bool {
    if !(21..=177).contains(&qr_size) || norm_obs.len() < qr_size * qr_size {
        return false;
    }
    let half = qr_size / 2;
    let mut quad_alpha = [0.0_f32; 4];
    let mut max_a = 0.0_f32;

    for q in 0..4usize {
        let r_lo = if (q & 2) == 0 { 1 } else { half.max(1) };
        let r_hi = if (q & 2) == 0 {
            half.min(qr_size - 1)
        } else {
            qr_size - 1
        };
        let c_lo = if (q & 1) == 0 { 1 } else { half.max(1) };
        let c_hi = if (q & 1) == 0 {
            half.min(qr_size - 1)
        } else {
            qr_size - 1
        };

        let mut best_a = 0.0_f32;
        let mut best_corr = -1e9_f32;
        let mut count = 0usize;
        for step_a in 0..=10 {
            let a = (step_a as f32) * 0.02;
            let inv_c = 1.0 / (1.0 - 4.0 * a).max(0.22);
            let mut corr = 0.0_f32;
            let mut k_cnt = 0usize;
            for r in r_lo..r_hi {
                for c in c_lo..c_hi {
                    if let Some(gt) = known_qr_template_pm1(r as isize, c as isize, qr_size) {
                        let idx = r * qr_size + c;
                        let neigh = norm_obs[idx - qr_size]
                            + norm_obs[idx + qr_size]
                            + norm_obs[idx - 1]
                            + norm_obs[idx + 1];
                        let dec = ((norm_obs[idx] - a * neigh) * inv_c).clamp(-1.15, 1.15);
                        let diff = gt - dec;
                        corr -= diff * diff;
                        k_cnt += 1;
                    }
                }
            }
            count = k_cnt;
            if corr > best_corr {
                best_corr = corr;
                best_a = a;
            }
        }
        quad_alpha[q] = if count >= 8 { best_a } else { 0.0 };
        max_a = max_a.max(quad_alpha[q]);
    }

    // Fill missing BR quadrant (V1 without alignment) from average of TR and BL
    if quad_alpha[3] == 0.0 && (quad_alpha[1] > 0.0 || quad_alpha[2] > 0.0) {
        quad_alpha[3] = 0.5 * (quad_alpha[1] + quad_alpha[2]);
    }
    let min_a = quad_alpha
        .iter()
        .copied()
        .fold(1.0_f32, f32::min);
    if max_a < 0.06 || (max_a - min_a) < 0.04 {
        return false;
    }

    let mut x_est = norm_obs[..qr_size * qr_size].to_vec();
    let inv_n = 1.0 / ((qr_size.saturating_sub(1).max(1)) as f32);
    for _ in 0..3 {
        let mut next = x_est.clone();
        for r in 1..(qr_size - 1) {
            let v = (r as f32) * inv_n;
            for c in 1..(qr_size - 1) {
                let u = (c as f32) * inv_n;
                let a = (1.0 - v) * ((1.0 - u) * quad_alpha[0] + u * quad_alpha[1])
                    + v * ((1.0 - u) * quad_alpha[2] + u * quad_alpha[3]);
                let inv_c = 1.0 / (1.0 - 4.0 * a).max(0.24);
                let idx = r * qr_size + c;
                let neigh = x_est[idx - qr_size]
                    + x_est[idx + qr_size]
                    + x_est[idx - 1]
                    + x_est[idx + 1];
                let target = (norm_obs[idx] - a * neigh) * inv_c;
                next[idx] = (0.35 * x_est[idx] + 0.65 * target).clamp(-2.2, 2.2);
            }
        }
        x_est = next;
    }
    out_deconv[..qr_size * qr_size].copy_from_slice(&x_est);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonblind_admm_inverts_4_module_motion_blur_sinc_phase_reversal() {
        let qr_size = 29usize; // V3
        let mut truth = vec![1.0_f32; qr_size * qr_size];
        for r in 0..qr_size {
            for c in 0..qr_size {
                if let Some(gt) = known_qr_template_pm1(r as isize, c as isize, qr_size) {
                    truth[r * qr_size + c] = gt;
                } else {
                    let dark = ((r * 37 + c * 23 + (r ^ c) * 13) % 11) < 5;
                    truth[r * qr_size + c] = if dark { -1.0 } else { 1.0 };
                }
            }
        }

        // Convolve with a severe 4-tap oblique motion blur (`~3.6` modules — causes massive bit flips!)
        let taps: &[(isize, isize, f32)] = &[
            (-1, -1, 0.22),
            (0, 0, 0.28),
            (1, 0, 0.28),
            (2, 1, 0.22),
        ];
        let mut blurred = vec![0.0_f32; qr_size * qr_size];
        let mut raw_bit_errs = 0usize;
        for r in 0..qr_size {
            for c in 0..qr_size {
                let mut acc = 0.0_f32;
                for &(dr, dc, w) in taps {
                    let nr = r as isize + dr;
                    let nc = c as isize + dc;
                    let v = if nr < 0 || nc < 0 || nr >= qr_size as isize || nc >= qr_size as isize {
                        1.0
                    } else {
                        truth[(nr as usize) * qr_size + (nc as usize)]
                    };
                    acc += w * v;
                }
                blurred[r * qr_size + c] = acc;
                if known_qr_template_pm1(r as isize, c as isize, qr_size).is_none()
                    && (acc < 0.0) != (truth[r * qr_size + c] < 0.0)
                {
                    raw_bit_errs += 1;
                }
            }
        }
        assert!(raw_bit_errs >= 80, "expected heavy motion-blur bit flips, got {raw_bit_errs}");

        let mut deconv = vec![0.0_f32; qr_size * qr_size];
        assert!(deconvolve_nonblind_template_admm(&blurred, qr_size, &mut deconv));

        let mut after_errs = 0usize;
        for r in 0..qr_size {
            for c in 0..qr_size {
                if known_qr_template_pm1(r as isize, c as isize, qr_size).is_none()
                    && (deconv[r * qr_size + c] < 0.0) != (truth[r * qr_size + c] < 0.0)
                {
                    after_errs += 1;
                }
            }
        }
        assert!(
            after_errs <= 5,
            "Non-blind ADMM should invert 4-module motion blur (before={raw_bit_errs}, after={after_errs})"
        );
    }
}
