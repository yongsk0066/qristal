/// Stage I Zero-Crate Radix-2 2D FFT, Bragg Lattice Wavevector Extractor,
/// and 2D Cepstral Motion-Blur Estimator + Frequency-Domain Wiener Pre-Deblurrer.
use std::cell::RefCell;

pub(crate) mod exposure;
mod fft;
pub(crate) use fft::fft2d_in_place;
use fft::{checkpoint, fft2d_until};
use qristal_hal::BudgetTracker;

#[inline]
fn parabolic_peak_offset(v_minus: f32, v_center: f32, v_plus: f32) -> f32 {
    let denom = 2.0 * (v_minus - 2.0 * v_center + v_plus);
    if denom.abs() < 1e-6 {
        0.0
    } else {
        ((v_minus - v_plus) / denom).clamp(-0.5, 0.5)
    }
}

#[inline]
fn hann_weight(i: usize, n: usize) -> f32 {
    let phase = core::f32::consts::TAU * (i as f32) / ((n - 1).max(1) as f32);
    0.5 * (1.0 - phase.cos())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SpectralCepstrumReport {
    /// Primary direct-space module step vector `(e1_x, e1_y)` in pixels/module.
    pub lattice_e1: (f64, f64),
    /// Secondary direct-space module step vector `(e2_x, e2_y)` in pixels/module.
    pub lattice_e2: (f64, f64),
    /// Lattice spectral peak SNR (`peak / median`).
    pub lattice_confidence: f64,
    /// Estimated motion-blur stroke length in pixels (`0.0` if negligible).
    pub motion_length_px: f64,
    /// Estimated motion-blur angle in radians (`[0, pi)`).
    pub motion_angle_rad: f64,
    /// Cepstral negative-rahmonic significance z-score.
    pub motion_confidence: f64,
    /// Narrowband screen-Moire Dirac spike ratio.
    pub moire_spike_ratio: f64,
    /// Isotropic circular out-of-focus disk radius in pixels (`0.0` if sharp).
    pub defocus_radius_px: f64,
}

pub struct SpectralCepstrumState {
    re: Vec<f32>,
    im: Vec<f32>,
    scratch_re: Vec<f32>,
    scratch_im: Vec<f32>,
    power: Vec<f32>,
    hann_128: [f32; 128],
    deblur_re: Vec<f32>,
    deblur_im: Vec<f32>,
    psf_re: Vec<f32>,
    psf_im: Vec<f32>,
    deblur_scratch_re: Vec<f32>,
    deblur_scratch_im: Vec<f32>,
    pub deblurred_gray: Vec<u8>,
    pub output_meta: [f64; 9],
}

impl Default for SpectralCepstrumState {
    fn default() -> Self {
        let mut hann_128 = [0.0f32; 128];
        for (i, slot) in hann_128.iter_mut().enumerate() {
            *slot = hann_weight(i, 128);
        }
        Self {
            re: vec![0.0; 128 * 128],
            im: vec![0.0; 128 * 128],
            scratch_re: vec![0.0; 128 * 128],
            scratch_im: vec![0.0; 128 * 128],
            power: vec![0.0; 128 * 128],
            hann_128,
            deblur_re: Vec::new(),
            deblur_im: Vec::new(),
            psf_re: Vec::new(),
            psf_im: Vec::new(),
            deblur_scratch_re: Vec::new(),
            deblur_scratch_im: Vec::new(),
            deblurred_gray: Vec::new(),
            output_meta: [0.0; 9],
        }
    }
}

impl SpectralCepstrumState {
    /// Simultaneous `128x128` 2D Cepstrum motion-blur estimator + Bragg gradient-lattice analyzer.
    pub fn analyze_roi(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        rx0: usize,
        ry0: usize,
        rx1: usize,
        ry1: usize,
    ) -> SpectralCepstrumReport {
        self.analyze_until(gray, width, height, rx0, ry0, rx1, ry1, None)
            .expect("an optical pass without a clock cannot expire")
    }

    pub(crate) fn analyze_until(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        rx0: usize,
        ry0: usize,
        rx1: usize,
        ry1: usize,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<SpectralCepstrumReport> {
        checkpoint(budget)?;
        let mut report = SpectralCepstrumReport::default();
        if width < 24 || height < 24 || gray.len() < width * height {
            return Some(report);
        }
        let x0 = rx0.min(width - 2);
        let y0 = ry0.min(height - 2);
        let x1 = rx1.clamp(x0 + 1, width - 1);
        let y1 = ry1.clamp(y0 + 1, height - 1);
        let roi_w = (x1 - x0 + 1) as f32;
        let roi_h = (y1 - y0 + 1) as f32;

        const N: usize = 128;
        self.re.resize(N * N, 0.0);
        self.im.resize(N * N, 0.0);
        self.scratch_re.resize(N * N, 0.0);
        self.scratch_im.resize(N * N, 0.0);
        self.power.resize(N * N, 0.0);

        // ==================== PART A: 1:1 PIXEL CEPSTRUM FOR MOTION BLUR ====================
        // First compute 2x2 gradient structure tensor on ROI:
        // Motion blur along unit vector `u_min` attenuates directional derivative `g . u_min`,
        // making `u_min` the minor eigenvector of `J = [[Jxx, Jxy], [Jxy, Jyy]]`!
        let mut jxx = 0.0_f64;
        let mut jxy = 0.0_f64;
        let mut jyy = 0.0_f64;
        let g_stride = (((x1 - x0).min(y1 - y0)) / 64).max(1);
        let mut gy_i = (y0 + 1).max(1);
        while gy_i < y1.min(height - 1) {
            let row = gy_i * width;
            let mut gx_i = (x0 + 1).max(1);
            while gx_i < x1.min(width - 1) {
                let gx = f64::from(gray[row + gx_i + 1]) - f64::from(gray[row + gx_i - 1]);
                let gy = f64::from(gray[row + width + gx_i]) - f64::from(gray[row - width + gx_i]);
                jxx += gx * gx;
                jxy += gx * gy;
                jyy += gy * gy;
                gx_i += g_stride;
            }
            gy_i += g_stride;
        }
        let tr = jxx + jyy;
        let df = jxx - jyy;
        let disc = (df * df + 4.0 * jxy * jxy).sqrt();
        let lam_max = 0.5 * (tr + disc);
        let lam_min = (0.5 * (tr - disc)).max(1e-6);
        let grad_atten = lam_max / lam_min;
        // Major eigenvector angle = `0.5 * atan2(2*jxy, df)`; minor (blurred) axis is `+ pi/2`!
        let est_blur_angle = (0.5 * (2.0 * jxy).atan2(df) + core::f64::consts::FRAC_PI_2)
            .rem_euclid(core::f64::consts::PI);

        if grad_atten >= 1.55 {
            let cep_step = if roi_w.min(roi_h) > 380.0 {
                2.0_f32
            } else {
                1.0_f32
            };
            let cx = 0.5 * (x0 + x1) as f32;
            let cy = 0.5 * (y0 + y1) as f32;
            let half_span = 0.5 * (N as f32 - 1.0) * cep_step;
            let mut sum = 0.0_f32;
            for r in 0..N {
                let sy = (cy + (r as f32) * cep_step - half_span)
                    .round()
                    .clamp(0.0, (height - 1) as f32) as usize;
                let row_off = sy * width;
                for c in 0..N {
                    let sx = (cx + (c as f32) * cep_step - half_span)
                        .round()
                        .clamp(0.0, (width - 1) as f32) as usize;
                    let v = f32::from(gray[row_off + sx]);
                    self.re[r * N + c] = v;
                    sum += v;
                }
            }
            let mean = sum / ((N * N) as f32);
            for r in 0..N {
                let wy = self.hann_128[r];
                for c in 0..N {
                    let idx = r * N + c;
                    self.re[idx] = (self.re[idx] - mean) * wy * self.hann_128[c];
                    self.im[idx] = 0.0;
                }
            }

            fft2d_until(
                &mut self.re,
                &mut self.im,
                &mut self.scratch_re,
                &mut self.scratch_im,
                N,
                false,
                budget,
            )?;

            // Normalized spectral floor (`1e-4 * mean_power`) prevents isolated noise zeroes
            // from dominating the real cepstrum!
            let mut pow_sum = 0.0_f64;
            for i in 0..(N * N) {
                let p = self.re[i] * self.re[i] + self.im[i] * self.im[i];
                self.power[i] = p;
                pow_sum += f64::from(p);
            }
            let eps = ((pow_sum / ((N * N) as f64)) * 1e-4).max(1e-6) as f32;
            for i in 0..(N * N) {
                self.re[i] = (self.power[i] + eps).ln();
                self.im[i] = 0.0;
            }
            fft2d_until(
                &mut self.re,
                &mut self.im,
                &mut self.scratch_re,
                &mut self.scratch_im,
                N,
                true,
                budget,
            )?;

            let cep_at = |cep: &[f32], dx: isize, dy: isize| -> f32 {
                let ux = dx.rem_euclid(N as isize) as usize;
                let uy = dy.rem_euclid(N as isize) as usize;
                cep[uy * N + ux]
            };
            let cep_bilinear = |cep: &[f32], fx: f64, fy: f64| -> f64 {
                let x0 = fx.floor() as isize;
                let y0 = fy.floor() as isize;
                let tx = fx - x0 as f64;
                let ty = fy - y0 as f64;
                let c00 = f64::from(cep_at(cep, x0, y0));
                let c10 = f64::from(cep_at(cep, x0 + 1, y0));
                let c01 = f64::from(cep_at(cep, x0, y0 + 1));
                let c11 = f64::from(cep_at(cep, x0 + 1, y0 + 1));
                let r0 = c00 * (1.0 - tx) + c10 * tx;
                let r1 = c01 * (1.0 - tx) + c11 * tx;
                r0 * (1.0 - ty) + r1 * ty
            };

            // Search within +-22 deg of `est_blur_angle` across lag `r in [3.0 .. 22.0]` bins;
            // pick the deepest directional negative rahmonic (`c_ortho - c_along`), preferring the
            // fundamental `L` over `2L` when `L` already exhibits >= 58% of the deepest trough!
            let mut best_angle = est_blur_angle;
            let mut best_dip = 0.0_f64;
            let mut best_lag_bins = 0.0_f64;

            for a_step in -11isize..=11isize {
                let ang = est_blur_angle + (a_step as f64) * (2.0_f64.to_radians());
                let (sa, ca) = ang.sin_cos();
                // Scan radial profile at 0.25-bin resolution
                let mut profile = [0.0_f64; 77]; // r = 3.0 .. 22.0 in 0.25 steps
                for (k, slot) in profile.iter_mut().enumerate() {
                    let r = 3.0 + (k as f64) * 0.25;
                    let c_par = cep_bilinear(&self.re, r * ca, r * sa);
                    let c_perp = cep_bilinear(&self.re, -r * sa, r * ca);
                    // Positive dip = how much more negative cepstrum is along `ang` than perpendicular
                    *slot = (c_perp - c_par).max(0.0);
                }
                // Find global max dip along this ray
                let mut ray_max = 0.0_f64;
                let mut ray_idx = 0usize;
                for k in 1..(profile.len() - 1) {
                    if profile[k] > ray_max
                        && profile[k] >= profile[k - 1]
                        && profile[k] >= profile[k + 1]
                    {
                        ray_max = profile[k];
                        ray_idx = k;
                    }
                }
                if ray_max > best_dip {
                    // Check if half-lag `r / 2` already has a local rahmonic peak (fundamental vs 2L harmonic)
                    let mut chosen_idx = ray_idx;
                    let r_peak = 3.0 + (ray_idx as f64) * 0.25;
                    if r_peak >= 7.0 {
                        let half_r = 0.5 * r_peak;
                        let hk = ((half_r - 3.0) * 4.0).round() as isize;
                        for dk in -2isize..=2isize {
                            let idx = (hk + dk).clamp(1, (profile.len() - 2) as isize) as usize;
                            if profile[idx] >= ray_max * 0.52
                                && profile[idx] >= profile[idx - 1]
                                && profile[idx] >= profile[idx + 1]
                            {
                                chosen_idx = idx;
                                break;
                            }
                        }
                    }
                    best_dip = ray_max;
                    best_angle = ang.rem_euclid(core::f64::consts::PI);
                    best_lag_bins = 3.0 + (chosen_idx as f64) * 0.25;
                }
            }

            let len_px = best_lag_bins * f64::from(cep_step);
            if len_px >= 3.2 && best_dip >= 0.018 {
                report.motion_length_px = len_px;
                report.motion_angle_rad = best_angle;
                report.motion_confidence = best_dip * 100.0;
            }
        }

        // ==================== PART B: 2D BRAGG GRADIENT LATTICE WAVEVECTORS ====================
        let step_x = roi_w / (N as f32);
        let step_y = roi_h / (N as f32);
        let mut g_sum = 0.0_f32;
        for r in 0..N {
            let fy = (y0 as f32 + (r as f32 + 0.5) * step_y).clamp(1.0, (height - 2) as f32);
            let iy = fy.round() as usize;
            let row = iy * width;
            for c in 0..N {
                let fx = (x0 as f32 + (c as f32 + 0.5) * step_x).clamp(1.0, (width - 2) as f32);
                let ix = fx.round() as usize;
                let gx = (f32::from(gray[row + ix + 1]) - f32::from(gray[row + ix - 1])).abs();
                let gy =
                    (f32::from(gray[row + width + ix]) - f32::from(gray[row - width + ix])).abs();
                let mag = gx + gy;
                self.re[r * N + c] = mag;
                g_sum += mag;
            }
        }
        let g_mean = g_sum / ((N * N) as f32);
        for r in 0..N {
            let wy = self.hann_128[r];
            for c in 0..N {
                let idx = r * N + c;
                self.re[idx] = (self.re[idx] - g_mean) * wy * self.hann_128[c];
                self.im[idx] = 0.0;
            }
        }

        fft2d_until(
            &mut self.re,
            &mut self.im,
            &mut self.scratch_re,
            &mut self.scratch_im,
            N,
            false,
            budget,
        )?;

        let mut p_sum = 0.0_f32;
        let mut p_cnt = 0u32;
        for r in 0..N {
            for c in 0..N {
                let idx = r * N + c;
                let p = (self.re[idx] * self.re[idx] + self.im[idx] * self.im[idx]).sqrt();
                self.power[idx] = p;
            }
        }

        let pow_at = |pow: &[f32], ku: isize, kv: isize| -> f32 {
            let ux = ku.rem_euclid(N as isize) as usize;
            let uy = kv.rem_euclid(N as isize) as usize;
            pow[uy * N + ux]
        };

        // Search upper half-plane `kv >= 0`, `r in [8.0 .. 54.0]` cycles/ROI for primary Bragg peak `k1`
        let mut k1 = (0isize, 0isize, 0.0_f32);
        for kv in 0..=54isize {
            for ku in -54isize..=54isize {
                if kv == 0 && ku <= 0 {
                    continue;
                }
                let r2 = ku * ku + kv * kv;
                if !(64..=2916).contains(&r2) {
                    continue;
                }
                let p = pow_at(&self.power, ku, kv);
                p_sum += p;
                p_cnt += 1;
                // Local 3x3 maximum check
                if p > k1.2
                    && p >= pow_at(&self.power, ku - 1, kv)
                    && p >= pow_at(&self.power, ku + 1, kv)
                    && p >= pow_at(&self.power, ku, kv - 1)
                    && p >= pow_at(&self.power, ku, kv + 1)
                {
                    k1 = (ku, kv, p);
                }
            }
        }

        let mean_pow = (p_sum / (p_cnt.max(1) as f32)).max(1e-6);
        if k1.2 > mean_pow * 2.2 {
            // Check if k1/2 is actually the fundamental (in case 2nd harmonic was slightly taller!)
            let (mut u1_i, mut v1_i, mut p1_val) = k1;
            if u1_i.abs() >= 16 || v1_i.abs() >= 16 {
                let hu = (u1_i as f32 * 0.5).round() as isize;
                let hv = (v1_i as f32 * 0.5).round() as isize;
                if hu * hu + hv * hv >= 49 {
                    let hp = pow_at(&self.power, hu, hv);
                    if hp >= p1_val * 0.52 {
                        u1_i = hu;
                        v1_i = hv;
                        p1_val = hp;
                    }
                }
            }

            let u1 = u1_i as f32
                + parabolic_peak_offset(
                    pow_at(&self.power, u1_i - 1, v1_i),
                    p1_val,
                    pow_at(&self.power, u1_i + 1, v1_i),
                );
            let v1 = v1_i as f32
                + parabolic_peak_offset(
                    pow_at(&self.power, u1_i, v1_i - 1),
                    p1_val,
                    pow_at(&self.power, u1_i, v1_i + 1),
                );
            let f1x = f64::from(u1 / roi_w);
            let f1y = f64::from(v1 / roi_h);
            let f1_norm = f1x.hypot(f1y).max(1e-9);

            // Search for secondary Bragg peak `k2` maximizing `p * sin^2(angle(f1, f2))`
            let mut best_k2_score = 0.0_f64;
            let mut k2_best = (0isize, 0isize, 0.0_f32);
            for kv in 0..=54isize {
                for ku in -54isize..=54isize {
                    if kv == 0 && ku <= 0 {
                        continue;
                    }
                    let r2 = ku * ku + kv * kv;
                    if !(49..=2916).contains(&r2) {
                        continue;
                    }
                    let fx = f64::from(ku as f32 / roi_w);
                    let fy = f64::from(kv as f32 / roi_h);
                    let f_norm = fx.hypot(fy).max(1e-9);
                    // Require comparable spatial frequency (`0.25x .. 4.0x` of f1) & strong angular separation
                    let ratio = f_norm / f1_norm;
                    if !(0.22..=4.5).contains(&ratio) {
                        continue;
                    }
                    let sin_ang = ((f1x * fy - f1y * fx) / (f1_norm * f_norm)).abs();
                    if sin_ang < 0.38 {
                        continue;
                    }
                    let p = pow_at(&self.power, ku, kv);
                    let sc = f64::from(p) * sin_ang * sin_ang;
                    if sc > best_k2_score
                        && p >= pow_at(&self.power, ku - 1, kv)
                        && p >= pow_at(&self.power, ku + 1, kv)
                        && p >= pow_at(&self.power, ku, kv - 1)
                        && p >= pow_at(&self.power, ku, kv + 1)
                    {
                        best_k2_score = sc;
                        k2_best = (ku, kv, p);
                    }
                }
            }

            if k2_best.2 > mean_pow * 1.6 {
                let (mut u2_i, mut v2_i, mut p2_val) = k2_best;
                if u2_i.abs() >= 16 || v2_i.abs() >= 16 {
                    let hu = (u2_i as f32 * 0.5).round() as isize;
                    let hv = (v2_i as f32 * 0.5).round() as isize;
                    if hu * hu + hv * hv >= 49 {
                        let hp = pow_at(&self.power, hu, hv);
                        if hp >= p2_val * 0.52 {
                            u2_i = hu;
                            v2_i = hv;
                            p2_val = hp;
                        }
                    }
                }
                let u2 = u2_i as f32
                    + parabolic_peak_offset(
                        pow_at(&self.power, u2_i - 1, v2_i),
                        p2_val,
                        pow_at(&self.power, u2_i + 1, v2_i),
                    );
                let v2 = v2_i as f32
                    + parabolic_peak_offset(
                        pow_at(&self.power, u2_i, v2_i - 1),
                        p2_val,
                        pow_at(&self.power, u2_i, v2_i + 1),
                    );
                let f2x = f64::from(u2 / roi_w);
                let f2y = f64::from(v2 / roi_h);

                // Invert reciprocal lattice `K * [e1, e2] = I_2`:
                let det = f1x * f2y - f1y * f2x;
                if det.abs() > 1e-7 {
                    let inv_det = 1.0 / det;
                    let e1 = (f2y * inv_det, -f2x * inv_det);
                    let e2 = (-f1y * inv_det, f1x * inv_det);
                    report.lattice_e1 = e1;
                    report.lattice_e2 = e2;
                    report.lattice_confidence = f64::from((p1_val.min(p2_val)) / mean_pow);
                }
            }
        }

        // Detect narrowband 1:1 pixel screen-Moire Dirac spikes (`period = 2.2..8.5 px` => `r_freq in 15..58` on `128x128`)
        let cx_m = 0.5 * (x0 + x1) as f32;
        let cy_m = 0.5 * (y0 + y1) as f32;
        let half_m = 63.5_f32;
        let mut mean_m = 0.0_f32;
        let mut lo_m = 255.0_f32;
        let mut hi_m = 0.0_f32;
        let mut max_step_m = 0.0_f32;
        for r in 0..N {
            let sy = (cy_m - half_m + r as f32)
                .round()
                .clamp(0.0, (height - 1) as f32) as usize;
            let row = &gray[sy * width..(sy + 1) * width];
            let mut prev_v = 0.0_f32;
            for c in 0..N {
                let sx = (cx_m - half_m + c as f32)
                    .round()
                    .clamp(0.0, (width - 1) as f32) as usize;
                let v = f32::from(row[sx]);
                lo_m = lo_m.min(v);
                hi_m = hi_m.max(v);
                if c > 0 {
                    max_step_m = max_step_m.max((v - prev_v).abs());
                }
                prev_v = v;
                self.re[r * N + c] = v;
                mean_m += v;
            }
        }
        let span_m = (hi_m - lo_m).max(1.0);
        let step_sharpness = max_step_m / span_m;
        mean_m /= (N * N) as f32;
        for r in 0..N {
            let wy = self.hann_128[r];
            for c in 0..N {
                self.re[r * N + c] = (self.re[r * N + c] - mean_m) * wy * self.hann_128[c];
                self.im[r * N + c] = 0.0;
            }
        }
        fft2d_until(
            &mut self.re,
            &mut self.im,
            &mut self.scratch_re,
            &mut self.scratch_im,
            N,
            false,
            budget,
        )?;
        for i in 0..(N * N) {
            self.power[i] = self.re[i] * self.re[i] + self.im[i] * self.im[i];
        }
        let mut max_moire_ratio = 0.0_f32;
        for v_i in -58isize..=58 {
            for u_i in 0isize..=58 {
                let r2 = u_i * u_i + v_i * v_i;
                if !(225..=3364).contains(&r2) {
                    continue;
                }
                let p0 = pow_at(&self.power, u_i, v_i);
                let mut ring_sum = 0.0_f32;
                let mut ring_cnt = 0usize;
                for dv in -3isize..=3 {
                    for du in -3isize..=3 {
                        if du.abs() <= 1 && dv.abs() <= 1 {
                            continue;
                        }
                        ring_sum += pow_at(&self.power, u_i + du, v_i + dv);
                        ring_cnt += 1;
                    }
                }
                let bg = (ring_sum / (ring_cnt.max(1) as f32)).max(1.0);
                let ratio = p0 / bg;
                if ratio > max_moire_ratio {
                    max_moire_ratio = ratio;
                }
            }
        }

        // Radial Airy / Bessel J1 First-Zero Annular Valley Estimator for Circular Defocus Blur (`blurred_040`):
        // A circular defocus disk of radius `R` produces an isotropic zero-ring at radial bin `k0 ≈ 0.6098 * 128 / R`
        // followed by a secondary sidelobe bump around `1.33 * k0`.
        let mut rad_sum = [0.0_f64; 60];
        let mut rad_cnt = [0u32; 60];
        for v_i in -58isize..=58 {
            for u_i in -58isize..=58 {
                let r = ((u_i * u_i + v_i * v_i) as f64).sqrt().round() as usize;
                if (2..60).contains(&r) {
                    rad_sum[r] += (pow_at(&self.power, u_i, v_i) as f64 + 1.0).ln();
                    rad_cnt[r] += 1;
                }
            }
        }
        let mut rad_log = [0.0_f64; 60];
        for r in 2..60 {
            if rad_cnt[r] > 0 {
                rad_log[r] = rad_sum[r] / f64::from(rad_cnt[r]);
            }
        }
        let hf_rolloff = rad_log[5] - 0.5 * (rad_log[48] + rad_log[52]);
        if step_sharpness < 0.42 && hf_rolloff >= 3.1 {
            let mut best_dip = 0.0_f64;
            let mut best_k0 = 0usize;
            for k0 in 7..=34usize {
                let k_in = (k0 * 7) / 10;
                let k_side = ((k0 * 135) / 100).min(58);
                if k_in >= 3 && k_side > k0 + 1 {
                    // Sidelobe rebound after isotropic Airy/Bessel annular zero (`rad_log[k_side] > rad_log[k0]`)
                    let rebound = rad_log[k_side] - rad_log[k0];
                    let drop_in = rad_log[k_in] - rad_log[k0];
                    if rebound >= 0.26 && drop_in >= 1.10 {
                        let score = rebound * drop_in;
                        if score > best_dip {
                            best_dip = score;
                            best_k0 = k0;
                        }
                    }
                }
            }
            if best_k0 > 0 {
                // `self.power` was sampled at native `1.0 px` step on `128x128`, so `R_px = 0.6098 * 128 / k0`!
                report.defocus_radius_px = (0.6098 * 128.0 / (best_k0 as f64)).clamp(1.9, 11.5);
            }
        }
        report.moire_spike_ratio = f64::from(max_moire_ratio);

        checkpoint(budget)?;
        self.output_meta = [
            report.lattice_e1.0,
            report.lattice_e1.1,
            report.lattice_e2.0,
            report.lattice_e2.1,
            report.lattice_confidence,
            report.motion_length_px,
            report.motion_angle_rad,
            report.motion_confidence,
            f64::from(max_moire_ratio),
        ];
        Some(report)
    }

    /// Unified Frequency-domain 2D FFT Spectral Moire Notch + Linear-Motion & Circular-Defocus Wiener Pre-Deblurrer!
    pub fn wiener_deblur_frame(
        &mut self,
        src: &[u8],
        width: usize,
        height: usize,
        length_px: f64,
        angle_rad: f64,
        nsr: f32,
    ) -> &[u8] {
        self.wiener_deblur_unified(src, width, height, length_px, angle_rad, 0.0, nsr)
    }

    pub fn wiener_deblur_unified(
        &mut self,
        src: &[u8],
        width: usize,
        height: usize,
        length_px: f64,
        angle_rad: f64,
        defocus_radius_px: f64,
        nsr: f32,
    ) -> &[u8] {
        self.wiener_deblur_capped(
            src,
            width,
            height,
            length_px,
            angle_rad,
            defocus_radius_px,
            nsr,
            512,
        )
    }

    /// Pose-local `< 0.9 ms` `<= 256x256` OTF Wiener + Moire-Notch restoration strictly inside
    /// a candidate QR bounding box `[rx0..=rx1, ry0..=ry1]`, eliminating background spectral dilution.
    #[allow(clippy::too_many_arguments)]
    pub fn analyze_and_deblur_pose_roi(
        &mut self,
        src: &[u8],
        width: usize,
        height: usize,
        rx0: usize,
        ry0: usize,
        rx1: usize,
        ry1: usize,
    ) -> Option<(&[u8], usize, usize, SpectralCepstrumReport)> {
        self.pose_until(src, width, height, rx0, ry0, rx1, ry1, None)
    }

    pub(crate) fn pose_until(
        &mut self,
        src: &[u8],
        width: usize,
        height: usize,
        rx0: usize,
        ry0: usize,
        rx1: usize,
        ry1: usize,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<(&[u8], usize, usize, SpectralCepstrumReport)> {
        checkpoint(budget)?;
        if width < 24 || height < 24 || src.len() < width * height {
            return None;
        }
        let x0 = rx0.min(width - 2);
        let y0 = ry0.min(height - 2);
        if width - x0 < 20 || height - y0 < 20 {
            return None;
        }
        let x1 = rx1.clamp(x0 + 15, width - 1);
        let y1 = ry1.clamp(y0 + 15, height - 1);
        let rw = x1 - x0 + 1;
        let rh = y1 - y0 + 1;
        if rw < 20 || rh < 20 {
            return None;
        }

        let rep = self.analyze_until(src, width, height, x0, y0, x1, y1, budget)?;
        let has_motion = rep.motion_length_px >= 2.6 && rep.motion_confidence >= 2.8;
        let has_defocus = rep.defocus_radius_px >= 1.9;
        let has_moire = rep.moire_spike_ratio >= 28.0;
        if !has_motion && !has_defocus && !has_moire {
            return None;
        }

        let mut crop = vec![0u8; rw * rh];
        for r in 0..rh {
            let s_off = (y0 + r) * width + x0;
            crop[r * rw..(r + 1) * rw].copy_from_slice(&src[s_off..s_off + rw]);
        }
        let eff_motion = if has_motion {
            rep.motion_length_px
        } else {
            0.0
        };
        let eff_defocus = if has_defocus {
            rep.defocus_radius_px
        } else {
            0.0
        };
        let out = self.wiener_until(
            &crop,
            rw,
            rh,
            eff_motion,
            rep.motion_angle_rad,
            eff_defocus,
            0.022,
            256,
            budget,
        )?;
        Some((&out[..rw * rh], rw, rh, rep))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wiener_deblur_capped(
        &mut self,
        src: &[u8],
        width: usize,
        height: usize,
        length_px: f64,
        angle_rad: f64,
        defocus_radius_px: f64,
        nsr: f32,
        max_fft_dim: usize,
    ) -> &[u8] {
        self.wiener_until(
            src,
            width,
            height,
            length_px,
            angle_rad,
            defocus_radius_px,
            nsr,
            max_fft_dim,
            None,
        )
        .expect("an optical pass without a clock cannot expire")
    }

    pub(crate) fn wiener_until(
        &mut self,
        src: &[u8],
        width: usize,
        height: usize,
        length_px: f64,
        angle_rad: f64,
        defocus_radius_px: f64,
        nsr: f32,
        max_fft_dim: usize,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<&[u8]> {
        let pixels = width * height;
        // Scratch may be interrupted. Expose a completed output plane
        // only. The resampler below overwrites every output location.
        self.deblurred_gray.clear();
        checkpoint(budget)?;
        let src = &src[..pixels];
        if width < 16 || height < 16 {
            self.deblurred_gray.extend_from_slice(src);
            return Some(&self.deblurred_gray);
        }

        // Choose smallest power-of-2 grid `fft_n in {64, 128, 256, ..=max_fft_dim}` covering ROI
        let cap = max_fft_dim.next_power_of_two().clamp(64, 512);
        let max_dim = width.max(height);
        let scale = if max_dim > cap {
            (cap as f64) / (max_dim as f64)
        } else {
            1.0
        };
        let sw = ((width as f64 * scale).round() as usize).max(16);
        let sh = ((height as f64 * scale).round() as usize).max(16);
        let fft_n = sw.max(sh).next_power_of_two().clamp(64, cap);
        let total = fft_n * fft_n;

        self.deblur_re.assign_len_zero(total);
        self.deblur_im.assign_len_zero(total);
        self.psf_re.assign_len_zero(total);
        self.psf_im.assign_len_zero(total);
        self.deblur_scratch_re.assign_len_zero(total);
        self.deblur_scratch_im.assign_len_zero(total);

        // Populate padded image with edge clamping so borders produce zero wrap-around ringing!
        let inv_scale = 1.0 / scale;
        for r in 0..fft_n {
            if r % 32 == 0 {
                checkpoint(budget)?;
            }
            let sy = (((r.min(sh - 1)) as f64) * inv_scale)
                .round()
                .clamp(0.0, (height - 1) as f64) as usize;
            let srow = &src[sy * width..(sy + 1) * width];
            let d_off = r * fft_n;
            for c in 0..fft_n {
                let sx = (((c.min(sw - 1)) as f64) * inv_scale)
                    .round()
                    .clamp(0.0, (width - 1) as f64) as usize;
                self.deblur_re[d_off + c] = f32::from(srow[sx]);
            }
        }

        // Build wrap-around zero-phase unified `(Linear-Motion * Circular-Defocus)` compound PSF!
        let eff_len = length_px * scale;
        let eff_rad = defocus_radius_px * scale;
        let mut psf_sum = 0.0_f32;
        let has_line = eff_len >= 2.2;
        let has_disk = eff_rad >= 1.4;

        let taps = if has_line {
            (((eff_len * 2.0).ceil() as usize).clamp(5, 33)) | 1
        } else {
            1
        };
        let (uy, ux) = angle_rad.sin_cos();
        let r_ceil = if has_disk {
            (eff_rad.ceil() as isize).clamp(1, 14)
        } else {
            0
        };

        for t in 0..taps {
            let s = if taps > 1 {
                (t as f64) / ((taps - 1) as f64) - 0.5
            } else {
                0.0
            };
            let cx = s * eff_len * ux;
            let cy = s * eff_len * uy;
            if has_disk {
                let x_base = cx.round() as isize;
                let y_base = cy.round() as isize;
                for dy in -r_ceil..=r_ceil {
                    for dx in -r_ceil..=r_ceil {
                        let gx = (x_base + dx) as f64 - cx;
                        let gy = (y_base + dy) as f64 - cy;
                        let d = gx.hypot(gy);
                        let w = (eff_rad + 0.5 - d).clamp(0.0, 1.0) as f32;
                        if w > 0.0 {
                            let px = (x_base + dx).rem_euclid(fft_n as isize) as usize;
                            let py = (y_base + dy).rem_euclid(fft_n as isize) as usize;
                            self.psf_re[py * fft_n + px] += w;
                            psf_sum += w;
                        }
                    }
                }
            } else {
                let x0 = cx.floor() as isize;
                let y0 = cy.floor() as isize;
                let tx = (cx - x0 as f64) as f32;
                let ty = (cy - y0 as f64) as f32;
                for (dy, wy) in [(0isize, 1.0 - ty), (1isize, ty)] {
                    for (dx, wx) in [(0isize, 1.0 - tx), (1isize, tx)] {
                        let w = wx * wy;
                        let px = (x0 + dx).rem_euclid(fft_n as isize) as usize;
                        let py = (y0 + dy).rem_euclid(fft_n as isize) as usize;
                        self.psf_re[py * fft_n + px] += w;
                        psf_sum += w;
                    }
                }
            }
        }
        let inv_psf = 1.0 / psf_sum.max(1e-6);
        for v in &mut self.psf_re {
            *v *= inv_psf;
        }

        fft2d_until(
            &mut self.deblur_re,
            &mut self.deblur_im,
            &mut self.deblur_scratch_re,
            &mut self.deblur_scratch_im,
            fft_n,
            false,
            budget,
        )?;

        // Automatic Narrowband Screen-Moire Notch Filter:
        // Screen subpixel / refresh grids manifest as razor-sharp Dirac spikes (`> 20x` surrounding
        // `7x7` spectral ring) at high spatial frequencies (`period <= 11 px`). Attenuating those
        // isolated spikes preserves 100% of broadband QR edges while erasing Moire fringes!
        let min_r = (fft_n / 11).max(8) as isize;
        let max_r = (fft_n as isize) / 2 - 2;
        self.psf_im.assign_len_zero(total);
        for i in 0..total {
            if i % 16384 == 0 {
                checkpoint(budget)?;
            }
            self.psf_im[i] =
                self.deblur_re[i] * self.deblur_re[i] + self.deblur_im[i] * self.deblur_im[i];
        }
        let pow_wrap = |ux: isize, vy: isize, pow_buf: &[f32]| -> f32 {
            let x = ux.rem_euclid(fft_n as isize) as usize;
            let y = vy.rem_euclid(fft_n as isize) as usize;
            pow_buf[y * fft_n + x]
        };
        for vy in -max_r..=max_r {
            if vy % 32 == 0 {
                checkpoint(budget)?;
            }
            for ux in -max_r..=max_r {
                let r2 = ux * ux + vy * vy;
                if r2 < min_r * min_r {
                    continue;
                }
                let x = ux.rem_euclid(fft_n as isize) as usize;
                let y = vy.rem_euclid(fft_n as isize) as usize;
                let idx = y * fft_n + x;
                let p0 = self.psf_im[idx];
                let mut bg_sum = 0.0_f32;
                for dv in [-3isize, 0, 3] {
                    for du in [-3isize, 0, 3] {
                        if du == 0 && dv == 0 {
                            continue;
                        }
                        bg_sum += pow_wrap(ux + du, vy + dv, &self.psf_im);
                    }
                }
                let bg = (bg_sum * 0.125).max(1.0);
                if p0 > bg * 20.0 {
                    let gain = (bg / p0).sqrt();
                    self.deblur_re[idx] *= gain;
                    self.deblur_im[idx] *= gain;
                }
            }
        }
        self.psf_im.fill(0.0);

        if length_px >= 2.5 || defocus_radius_px >= 1.8 {
            fft2d_until(
                &mut self.psf_re,
                &mut self.psf_im,
                &mut self.deblur_scratch_re,
                &mut self.deblur_scratch_im,
                fft_n,
                false,
                budget,
            )?;

            // Wiener filter `X = (H* / (|H|^2 + nsr)) * Y`
            for i in 0..total {
                if i % 16384 == 0 {
                    checkpoint(budget)?;
                }
                let hr = self.psf_re[i];
                let hi = self.psf_im[i];
                let denom = (hr * hr + hi * hi + nsr).max(1e-6);
                let yr = self.deblur_re[i];
                let yi = self.deblur_im[i];
                self.deblur_re[i] = (hr * yr + hi * yi) / denom;
                self.deblur_im[i] = (hr * yi - hi * yr) / denom;
            }
        }

        fft2d_until(
            &mut self.deblur_re,
            &mut self.deblur_im,
            &mut self.deblur_scratch_re,
            &mut self.deblur_scratch_im,
            fft_n,
            true,
            budget,
        )?;

        checkpoint(budget)?;
        self.deblurred_gray.resize(pixels, 0);
        if scale == 1.0 {
            for y in 0..height {
                if y % 16 == 0 && checkpoint(budget).is_none() {
                    self.deblurred_gray.clear();
                    return None;
                }
                let d_off = y * width;
                let s_off = y * fft_n;
                for x in 0..width {
                    self.deblurred_gray[d_off + x] =
                        self.deblur_re[s_off + x].round().clamp(0.0, 255.0) as u8;
                }
            }
        } else {
            for y in 0..height {
                if y % 16 == 0 && checkpoint(budget).is_none() {
                    self.deblurred_gray.clear();
                    return None;
                }
                let fy = ((y as f64) * scale).clamp(0.0, (sh - 1) as f64);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(sh - 1);
                let ty = (fy - y0 as f64) as f32;
                let d_off = y * width;
                for x in 0..width {
                    let fx = ((x as f64) * scale).clamp(0.0, (sw - 1) as f64);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(sw - 1);
                    let tx = (fx - x0 as f64) as f32;
                    let r0 = self.deblur_re[y0 * fft_n + x0] * (1.0 - tx)
                        + self.deblur_re[y0 * fft_n + x1] * tx;
                    let r1 = self.deblur_re[y1 * fft_n + x0] * (1.0 - tx)
                        + self.deblur_re[y1 * fft_n + x1] * tx;
                    let v = r0 * (1.0 - ty) + r1 * ty;
                    self.deblurred_gray[d_off + x] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        Some(&self.deblurred_gray)
    }
}

trait VecZeroExt {
    fn assign_len_zero(&mut self, len: usize);
}

impl VecZeroExt for Vec<f32> {
    #[inline]
    fn assign_len_zero(&mut self, len: usize) {
        self.resize(len, 0.0);
        self.fill(0.0);
    }
}

thread_local! {
    pub(crate) static CEPSTRUM: RefCell<SpectralCepstrumState> = RefCell::new(SpectralCepstrumState::default());
}

/// Admission estimate for a forward image FFT, PSF FFT, filtering and
/// inverse transform. Power-of-two padding produces large cost steps.
pub(crate) fn transform_us(side: usize) -> u64 {
    let n = side.clamp(64, 512) as u64;
    300 + n * n * (u64::from(n.ilog2()) + 1) / 64
}

pub(crate) fn roi_deblur_us(w: usize, h: usize) -> u64 {
    1700 + (w * h) as u64 / 100 + transform_us(w.max(h).min(256).next_power_of_two())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_spectral_scratch_cannot_be_seen_as_a_completed_plane() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        use qristal_hal::{BudgetPolicy, MonotonicClock};
        struct Count(AtomicUsize);
        impl MonotonicClock for Count {
            fn now_us(&self) -> u64 {
                self.0.fetch_add(1, Ordering::Relaxed) as u64
            }
        }
        let clock = Count(AtomicUsize::new(0));
        let timed = |limit| {
            clock.0.store(0, Ordering::Relaxed);
            BudgetTracker::new(
                &clock,
                BudgetPolicy {
                    deadline_us: limit,
                    ..BudgetPolicy::realtime_42ms()
                },
            )
        };
        let mut state = SpectralCepstrumState::default();
        let (w, h) = (163, 151);
        let plane: Vec<_> = (0..w * h)
            .map(|i| (i * 13 + i / w * 71 + i / 5) as u8)
            .collect();
        let other: Vec<_> = plane.iter().map(|&v| 255 - v).collect();
        let result = state
            .wiener_deblur_capped(&plane, w, h, 7., 0.5, 0., 0.022, 128)
            .to_vec();
        let full = state
            .wiener_until(&plane, w, h, 7., 0.5, 0., 0.022, 128, Some(&timed(100_000)))
            .unwrap();
        assert_eq!(full, result);
        let used = clock.0.load(Ordering::Relaxed) as u64;
        assert!(used > 20);
        for end in [1, used / 4, used / 2, used - 2, used - 1] {
            assert!(state
                .wiener_until(&other, w, h, 7., 0.5, 0., 0.022, 128, Some(&timed(end)))
                .is_none());
            assert!(state.deblurred_gray.is_empty());
            assert_eq!(
                state.wiener_deblur_capped(&plane, w, h, 7., 0.5, 0., 0.022, 128),
                result
            );
        }
        state.analyze_roi(&plane, w, h, 0, 0, w - 1, h - 1);
        let expected = state.output_meta;
        assert!(state
            .analyze_until(&other, w, h, 0, 0, w - 1, h - 1, Some(&timed(5)))
            .is_none());
        assert_eq!(state.output_meta, expected);
        state
            .analyze_until(&plane, w, h, 0, 0, w - 1, h - 1, Some(&timed(100_000)))
            .unwrap();
        assert_eq!(state.output_meta, expected);
    }

    #[test]
    fn transform_price_accounts_for_padding_and_roi_clipping() {
        assert!(transform_us(512) > 4 * transform_us(256));
        assert!(roi_deblur_us(129, 100) > roi_deblur_us(128, 100));
        let mut state = SpectralCepstrumState::default();
        assert!(state
            .analyze_and_deblur_pose_roi(&[0; 64 * 64], 64, 64, 60, 60, 63, 63)
            .is_none());
    }

    #[test]
    fn fft2d_round_trip_is_exact() {
        let n = 64usize;
        let mut re: Vec<f32> = (0..(n * n))
            .map(|i| ((i * 17 + 3) % 97) as f32 - 48.0)
            .collect();
        let orig = re.clone();
        let mut im = vec![0.0f32; n * n];
        let mut sr = vec![0.0f32; n * n];
        let mut si = vec![0.0f32; n * n];

        fft2d_in_place(&mut re, &mut im, &mut sr, &mut si, n, false);
        fft2d_in_place(&mut re, &mut im, &mut sr, &mut si, n, true);

        for i in 0..(n * n) {
            assert!(
                (re[i] - orig[i]).abs() < 1e-3,
                "mismatch at {i}: {} vs {}",
                re[i],
                orig[i]
            );
            assert!(im[i].abs() < 1e-3);
        }
    }

    #[test]
    fn cepstrum_recovers_motion_blur_vector_and_bragg_lattice() {
        let (w, h) = (192usize, 192usize);
        let pitch = 5usize; // 5.0 px/module
        let mut sharp = vec![240u8; w * h];
        // Render deterministic 29x29 pseudo-random QR-like grid centered in 192x192
        let ox = 24usize;
        let oy = 24usize;
        for mr in 0..29usize {
            for mc in 0..29usize {
                let dark = ((mr * 31 + mc * 17 + (mr ^ mc) * 7) % 11) < 5
                    || (mr == 6 && mc % 2 == 0)
                    || (mc == 6 && mr % 2 == 0);
                if dark {
                    for dy in 0..pitch {
                        for dx in 0..pitch {
                            sharp[(oy + mr * pitch + dy) * w + (ox + mc * pitch + dx)] = 20;
                        }
                    }
                }
            }
        }

        let mut st = SpectralCepstrumState::default();
        let rep_sharp = st.analyze_roi(&sharp, w, h, 16, 16, 176, 176);
        let p1 = rep_sharp.lattice_e1.0.hypot(rep_sharp.lattice_e1.1);
        let p2 = rep_sharp.lattice_e2.0.hypot(rep_sharp.lattice_e2.1);
        assert!(
            (p1 - 5.0).abs() < 0.45 && (p2 - 5.0).abs() < 0.45,
            "expected ~5.0 px/mod lattice vectors, got ({p1:.2}, {p2:.2})"
        );
        assert!(
            rep_sharp.motion_length_px < 1.0,
            "sharp QR should not report motion blur, got {}",
            rep_sharp.motion_length_px
        );

        // Apply 12px motion blur at 25 degrees
        let true_len = 12.0_f64;
        let true_ang = 25.0_f64.to_radians();
        let (uy, ux) = true_ang.sin_cos();
        let taps = 25usize;
        let mut blurred = vec![240u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0;
                for t in 0..taps {
                    let s = (t as f64) / ((taps - 1) as f64) - 0.5;
                    let sx = (x as f64 + s * true_len * ux)
                        .round()
                        .clamp(0.0, (w - 1) as f64) as usize;
                    let sy = (y as f64 + s * true_len * uy)
                        .round()
                        .clamp(0.0, (h - 1) as f64) as usize;
                    acc += f64::from(sharp[sy * w + sx]);
                }
                blurred[y * w + x] = (acc / (taps as f64)).round() as u8;
            }
        }

        let rep_blur = st.analyze_roi(&blurred, w, h, 16, 16, 176, 176);
        assert!(
            (rep_blur.motion_length_px - true_len).abs() <= 1.8,
            "expected ~12px motion blur, got {:.2}px",
            rep_blur.motion_length_px
        );
        let ang_err_deg = (rep_blur.motion_angle_rad - true_ang).abs().to_degrees();
        assert!(
            ang_err_deg <= 6.0,
            "expected ~25 deg motion angle, got {:.2} deg",
            rep_blur.motion_angle_rad.to_degrees()
        );

        // Pose-local 256x256 OTF deblur recovers sharp gradient energy strictly inside the QR ROI
        let (roi_deb, rw, rh, rep_local) = st
            .analyze_and_deblur_pose_roi(&blurred, w, h, 16, 16, 176, 176)
            .expect("expected local pose ROI deblur to trigger");
        assert_eq!((rw, rh), (161, 161));
        assert!(rep_local.motion_length_px >= 10.0);
        let grad_energy = |img: &[u8], stride: usize, ox: usize, oy: usize| -> f64 {
            let mut acc = 0.0;
            for r in 8..(rh - 8) {
                for c in 8..(rw - 8) {
                    let g = (img[(oy + r) * stride + (ox + c + 1)] as f64
                        - img[(oy + r) * stride + (ox + c - 1)] as f64)
                        .abs();
                    acc += g;
                }
            }
            acc
        };
        let e_before = grad_energy(&blurred, w, 16, 16);
        let e_after = grad_energy(roi_deb, rw, 0, 0);
        assert!(
            e_after > e_before * 1.18,
            "expected local OTF deblur to sharpen edges ({e_after:.1} vs {e_before:.1})"
        );
    }
}
