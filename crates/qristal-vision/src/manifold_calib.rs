use std::cell::RefCell;

#[derive(Clone, Copy)]
struct UnitToQuad {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    f: f64,
    g: f64,
    h: f64,
}

impl UnitToQuad {
    /// Closed-form Heckbert (1989) homography mapping unit square `(0,0),(1,0),(1,1),(0,1)`
    /// onto arbitrary 4-point quad `[(x0,y0), (x1,y1), (x2,y2), (x3,y3)]` in 12 multiplies.
    #[inline]
    fn from_quad(pts: [(f64, f64); 4]) -> Option<Self> {
        let [(x0, y0), (x1, y1), (x2, y2), (x3, y3)] = pts;
        let dx1 = x1 - x2;
        let dx2 = x3 - x2;
        let sx = x0 - x1 + x2 - x3;
        let dy1 = y1 - y2;
        let dy2 = y3 - y2;
        let sy = y0 - y1 + y2 - y3;
        let det = dx1 * dy2 - dx2 * dy1;
        if det.abs() < 1e-12 {
            return None;
        }
        let inv_det = 1.0 / det;
        let g = (sx * dy2 - dx2 * sy) * inv_det;
        let h = (dx1 * sy - sx * dy1) * inv_det;
        Some(Self {
            a: x1 - x0 + g * x1,
            b: x3 - x0 + h * x3,
            c: x0,
            d: y1 - y0 + g * y1,
            e: y3 - y0 + h * y3,
            f: y0,
            g,
            h,
        })
    }

    #[inline]
    fn map(&self, u: f64, v: f64) -> Option<(f64, f64)> {
        let w = self.g * u + self.h * v + 1.0;
        if w.abs() < 1e-12 {
            return None;
        }
        let inv_w = 1.0 / w;
        Some((
            (self.a * u + self.b * v + self.c) * inv_w,
            (self.d * u + self.e * v + self.f) * inv_w,
        ))
    }

    /// Adjugate inverse mapping `pts[i] -> (0,0),(1,0),(1,1),(0,1)`.
    #[inline]
    fn inverse_matrix(&self) -> [f64; 9] {
        let Self {
            a,
            b,
            c,
            d,
            e,
            f,
            g,
            h,
        } = *self;
        [
            e - f * h,
            c * h - b,
            b * f - c * e,
            f * g - d,
            a - c * g,
            c * d - a * f,
            d * h - e * g,
            b * g - a * h,
            a * e - b * d,
        ]
    }
}

#[derive(Clone, Copy)]
struct CylMapper {
    cos_p: f64,
    sin_p: f64,
    kappa: f64,
    kappa2: f64,
    ex: f64,
    ey: f64,
    ew: f64,
    pin: [f64; 9],
    identity: bool,
}

#[inline]
fn normalize_phi(phi: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let m = phi % pi;
    if m < 0.0 {
        m + pi
    } else {
        m
    }
}

impl CylMapper {
    #[inline]
    fn new(
        phi_rad: f64,
        kappa: f64,
        tau: f64,
        center_offset: f64,
        arch_beta: f64,
        kappa2: f64,
    ) -> Self {
        if kappa < 1e-4 && kappa2.abs() < 1e-4 {
            return Self {
                cos_p: 1.0,
                sin_p: 0.0,
                kappa: 0.0,
                kappa2: 0.0,
                ex: 0.0,
                ey: 0.0,
                ew: 0.0,
                pin: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                identity: true,
            };
        }
        let phi = normalize_phi(phi_rad);
        let (sin_p, cos_p) = phi.sin_cos();
        let et = 2.2 * (0.5 - center_offset);
        let es = arch_beta;
        let ex = et * cos_p - es * sin_p;
        let ey = et * sin_p + es * cos_p;
        let ew = tau * kappa.max(0.4);

        let raw = |u: f64, v: f64| -> (f64, f64) {
            let du = u - 0.5;
            let dv = v - 0.5;
            let t_rel = du * cos_p + dv * sin_p;
            let s_rel = -du * sin_p + dv * cos_p;
            let (t3d, z_cyl) = if kappa >= 1e-4 {
                let (s, c) = (kappa * t_rel).sin_cos();
                (s / kappa, (1.0 - c) / kappa)
            } else {
                (t_rel, 0.0)
            };
            let z3d = z_cyl + 0.5 * kappa2 * s_rel * s_rel;
            let x3d = t3d * cos_p - s_rel * sin_p;
            let y3d = t3d * sin_p + s_rel * cos_p;
            let denom = (1.0 + ew * z3d).max(0.2);
            (
                0.5 + (x3d + ex * z3d) / denom,
                0.5 + (y3d + ey * z3d) / denom,
            )
        };

        let corners = [raw(0.0, 0.0), raw(1.0, 0.0), raw(1.0, 1.0), raw(0.0, 1.0)];
        let Some(g) = UnitToQuad::from_quad(corners) else {
            return Self {
                cos_p,
                sin_p,
                kappa,
                kappa2,
                ex,
                ey,
                ew,
                pin: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                identity: true,
            };
        };

        Self {
            cos_p,
            sin_p,
            kappa,
            kappa2,
            ex,
            ey,
            ew,
            pin: g.inverse_matrix(),
            identity: false,
        }
    }

    #[inline]
    fn map(&self, u: f64, v: f64) -> (f64, f64) {
        if self.identity {
            return (u, v);
        }
        let du = u - 0.5;
        let dv = v - 0.5;
        let t_rel = du * self.cos_p + dv * self.sin_p;
        let s_rel = -du * self.sin_p + dv * self.cos_p;
        let (t3d, z_cyl) = if self.kappa >= 1e-4 {
            let (s, c) = (self.kappa * t_rel).sin_cos();
            (s / self.kappa, (1.0 - c) / self.kappa)
        } else {
            (t_rel, 0.0)
        };
        let z3d = z_cyl + 0.5 * self.kappa2 * s_rel * s_rel;
        let x3d = t3d * self.cos_p - s_rel * self.sin_p;
        let y3d = t3d * self.sin_p + s_rel * self.cos_p;
        let denom = (1.0 + self.ew * z3d).max(0.2);
        let qx = 0.5 + (x3d + self.ex * z3d) / denom;
        let qy = 0.5 + (y3d + self.ey * z3d) / denom;
        let p = &self.pin;
        let w = p[6] * qx + p[7] * qy + p[8];
        if w.abs() < 1e-12 {
            return (u, v);
        }
        let inv_w = 1.0 / w;
        (
            (p[0] * qx + p[1] * qy + p[2]) * inv_w,
            (p[3] * qx + p[4] * qy + p[5]) * inv_w,
        )
    }
}

#[inline]
fn undistort_point(px: f64, py: f64, k1: f64, cx: f64, cy: f64, norm_r: f64) -> (f64, f64) {
    if k1.abs() < 1e-7 {
        return (px, py);
    }
    let dx = (px - cx) / norm_r;
    let dy = (py - cy) / norm_r;
    let r2 = dx * dx + dy * dy;
    let denom = 1.0 + k1 * r2;
    if denom <= 0.15 {
        return (px, py);
    }
    let inv = 1.0 / denom;
    (cx + dx * inv * norm_r, cy + dy * inv * norm_r)
}

#[inline]
fn distort_point(ux: f64, uy: f64, k1: f64, cx: f64, cy: f64, norm_r: f64) -> (f64, f64) {
    if k1.abs() < 1e-7 {
        return (ux, uy);
    }
    let nx = (ux - cx) / norm_r;
    let ny = (uy - cy) / norm_r;
    let ru2 = nx * nx + ny * ny;
    if ru2 < 1e-12 {
        return (ux, uy);
    }
    let disc = 1.0 - 4.0 * k1 * ru2;
    if disc < 0.0 {
        return (ux, uy);
    }
    let scale = 2.0 / (1.0 + disc.sqrt());
    (cx + nx * scale * norm_r, cy + ny * scale * norm_r)
}

#[inline]
fn sample_bilinear(gray: &[u8], width: usize, height: usize, x: f64, y: f64) -> Option<f64> {
    if !(x >= 1.0 && x < (width - 2) as f64 && y >= 1.0 && y < (height - 2) as f64) {
        return None;
    }
    let ix = x as usize;
    let iy = y as usize;
    let fx = x - ix as f64;
    let fy = y - iy as f64;
    let r0 = iy * width + ix;
    let r1 = r0 + width;
    let top = f64::from(gray[r0]) * (1.0 - fx) + f64::from(gray[r0 + 1]) * fx;
    let bot = f64::from(gray[r1]) * (1.0 - fx) + f64::from(gray[r1 + 1]) * fx;
    Some(top * (1.0 - fy) + bot * fy)
}

#[derive(Clone, Copy)]
struct Probe {
    u: f64,
    v: f64,
    sign: f64,
    weight: f64,
    is_align: bool,
}

#[derive(Default)]
pub struct ManifoldCalibrator {
    /// `[p1x, p1y, p2x, p2y, p4x, p4y, p3x, p3y]`
    input_quad: [f64; 8],
    /// `[0..5]`: radial `(has, k1, dp4x, dp4y, imp)`
    /// `[5..12]`: centered cylinder `(has, phi, kappa, tau, c0, beta, imp)`
    /// `[12..22]`: oblique/yaw cylinder `(has, phi, kappa, tau, c0, beta, kappa2, dp4x, dp4y, imp)`
    output: [f64; 22],
    probes: Vec<Probe>,
}

impl ManifoldCalibrator {
    pub fn input_ptr(&mut self) -> *mut f64 {
        self.input_quad.as_mut_ptr()
    }

    fn build_probes(&mut self, qr_size: usize) {
        self.probes.clear();
        let nf = qr_size as f64;
        let timing_step = if qr_size > 77 { 2usize } else { 1usize };
        let mut i = 8usize;
        while i <= qr_size - 9 {
            let sign = if i % 2 == 0 { -1.0 } else { 1.0 };
            self.probes.push(Probe {
                u: (i as f64 + 0.5) / nf,
                v: 6.5 / nf,
                sign,
                weight: 1.5,
                is_align: false,
            });
            self.probes.push(Probe {
                u: 6.5 / nf,
                v: (i as f64 + 0.5) / nf,
                sign,
                weight: 1.5,
                is_align: false,
            });
            i += timing_step;
        }
        for (ox, oy) in [(0usize, 0usize), (qr_size - 7, 0), (0, qr_size - 7)] {
            for dy in 0..7usize {
                for dx in 0..7usize {
                    let ring = (dx as isize - 3).abs().max((dy as isize - 3).abs());
                    let (sign, weight) = if ring == 2 {
                        (1.0, 0.55)
                    } else {
                        (-1.0, 0.55 * (16.0 / 33.0))
                    };
                    self.probes.push(Probe {
                        u: ((ox + dx) as f64 + 0.5) / nf,
                        v: ((oy + dy) as f64 + 0.5) / nf,
                        sign,
                        weight,
                        is_align: false,
                    });
                }
            }
        }
        if qr_size >= 25 {
            let ac = (qr_size - 7) as isize;
            for dy in -2isize..=2 {
                for dx in -2isize..=2 {
                    let ring = dx.abs().max(dy.abs());
                    let (sign, weight) = if ring == 1 {
                        (1.0, 18.0 / 8.0)
                    } else if ring == 0 {
                        (-1.0, 18.0 * 0.55)
                    } else {
                        (-1.0, (18.0 * 0.45) / 16.0)
                    };
                    self.probes.push(Probe {
                        u: ((ac + dx) as f64 + 0.5) / nf,
                        v: ((ac + dy) as f64 + 0.5) / nf,
                        sign,
                        weight,
                        is_align: true,
                    });
                }
            }
        }
    }

    pub fn calibrate_on(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        qr_size: usize,
        has_source_quad: bool,
    ) -> *const f64 {
        self.calibrate_until(gray, width, height, qr_size, has_source_quad, None)
    }

    fn calibrate_until(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        qr_size: usize,
        has_source_quad: bool,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> *const f64 {
        let stopped = || budget.is_some_and(|b| !b.can_afford_us(400));
        self.output = [0.0; 22];
        if !(21..=177).contains(&qr_size)
            || width < 16
            || height < 16
            || gray.len() < width * height
        {
            return self.output.as_ptr();
        }

        let q = self.input_quad;
        let base_quad = [(q[0], q[1]), (q[2], q[3]), (q[4], q[5]), (q[6], q[7])];
        self.build_probes(qr_size);

        // ==================== 1. WIDE-APERTURE RADIAL LENS CALIBRATION ====================
        if has_source_quad {
            let cx = width as f64 * 0.5;
            let cy = height as f64 * 0.5;
            let norm_r = (0.5 * ((width * width + height * height) as f64).sqrt()).max(1.0);
            let nf = qr_size as f64;
            let timing_step = if qr_size > 77 { 2usize } else { 1usize };

            let score_rad = |k1: f64, dp4x: f64, dp4y: f64, include_align: bool| -> f64 {
                let shifted = [
                    base_quad[0],
                    base_quad[1],
                    (base_quad[2].0 + dp4x, base_quad[2].1 + dp4y),
                    base_quad[3],
                ];
                let undist = shifted.map(|(px, py)| undistort_point(px, py, k1, cx, cy, norm_r));
                let Some(u2q) = UnitToQuad::from_quad(undist) else {
                    return f64::NEG_INFINITY;
                };
                let mut acc = 0.0;
                let mut cnt = 0usize;
                let mut idx = 8usize;
                while idx <= qr_size - 9 {
                    let sgn = if idx % 2 == 0 { -1.0 } else { 1.0 };
                    let u_i = (idx as f64 + 0.5) / nf;
                    let u_6 = 6.5 / nf;
                    if let Some((ux, uy)) = u2q.map(u_i, u_6) {
                        let (dx, dy) = distort_point(ux, uy, k1, cx, cy, norm_r);
                        if let Some(lum) = sample_bilinear(gray, width, height, dx, dy) {
                            acc += sgn * (lum - 128.0);
                            cnt += 1;
                        }
                    }
                    if let Some((ux, uy)) = u2q.map(u_6, u_i) {
                        let (dx, dy) = distort_point(ux, uy, k1, cx, cy, norm_r);
                        if let Some(lum) = sample_bilinear(gray, width, height, dx, dy) {
                            acc += sgn * (lum - 128.0);
                            cnt += 1;
                        }
                    }
                    idx += timing_step;
                }
                if include_align && qr_size >= 25 {
                    let ac = (qr_size - 7) as isize;
                    let mut r0_sum = 0.0;
                    let mut r1_sum = 0.0;
                    let mut r1_cnt = 0usize;
                    let mut r2_sum = 0.0;
                    let mut r2_cnt = 0usize;
                    let mut has_center = false;
                    for oy in -2isize..=2 {
                        for ox in -2isize..=2 {
                            let ring = ox.abs().max(oy.abs());
                            let u = ((ac + ox) as f64 + 0.5) / nf;
                            let v = ((ac + oy) as f64 + 0.5) / nf;
                            if let Some((ux, uy)) = u2q.map(u, v) {
                                let (dx, dy) = distort_point(ux, uy, k1, cx, cy, norm_r);
                                if let Some(lum) = sample_bilinear(gray, width, height, dx, dy) {
                                    if ring == 0 {
                                        r0_sum = lum;
                                        has_center = true;
                                    } else if ring == 1 {
                                        r1_sum += lum;
                                        r1_cnt += 1;
                                    } else {
                                        r2_sum += lum;
                                        r2_cnt += 1;
                                    }
                                }
                            }
                        }
                    }
                    if has_center && r1_cnt >= 6 && r2_cnt >= 12 {
                        let ring_contrast = (r1_sum / r1_cnt as f64)
                            - 0.55 * r0_sum
                            - 0.45 * (r2_sum / r2_cnt as f64);
                        acc += ring_contrast * 16.0;
                        cnt += 16;
                    }
                }
                if cnt >= 8 {
                    acc / cnt as f64
                } else {
                    f64::NEG_INFINITY
                }
            };

            let rad_base = score_rad(0.0, 0.0, 0.0, true);
            let mut best_k1 = 0.0;
            let mut best_t_score = score_rad(0.0, 0.0, 0.0, false);
            let mut step_k = -16isize;
            while step_k <= 16 {
                let k1 = step_k as f64 * 0.04;
                let s = score_rad(k1, 0.0, 0.0, false);
                if s > best_t_score {
                    best_t_score = s;
                    best_k1 = k1;
                }
                step_k += 1;
            }
            for dk in [-0.03, -0.02, -0.01, 0.01, 0.02, 0.03] {
                let k1 = best_k1 + dk;
                let s = score_rad(k1, 0.0, 0.0, false);
                if s > best_t_score {
                    best_t_score = s;
                    best_k1 = k1;
                }
            }

            let mut dp4x = 0.0;
            let mut dp4y = 0.0;
            let mut joint_best = score_rad(best_k1, 0.0, 0.0, true);
            for step in [22.0, 10.0, 4.0, 1.5] {
                if stopped() {
                    return std::ptr::null();
                }
                for _ in 0..2 {
                    let mut improved = false;
                    let mut next_dx = dp4x;
                    let mut next_dy = dp4y;
                    for dy in [-step, 0.0, step] {
                        for dx in [-step, 0.0, step] {
                            if dx == 0.0 && dy == 0.0 {
                                continue;
                            }
                            let s = score_rad(best_k1, dp4x + dx, dp4y + dy, true);
                            if s > joint_best + 0.15 {
                                joint_best = s;
                                next_dx = dp4x + dx;
                                next_dy = dp4y + dy;
                                improved = true;
                            }
                        }
                    }
                    dp4x = next_dx;
                    dp4y = next_dy;
                    if !improved {
                        break;
                    }
                }
                for dk in [-0.03, -0.015, 0.015, 0.03] {
                    let k_try = (best_k1 + dk).clamp(-0.68, 0.68);
                    let s = score_rad(k_try, dp4x, dp4y, true);
                    if s > joint_best + 0.15 {
                        joint_best = s;
                        best_k1 = k_try;
                    }
                }
            }

            if best_k1.abs() >= 0.015 && joint_best > rad_base + 3.0 {
                let denom = rad_base.abs().max(1.0);
                self.output[0] = 1.0;
                self.output[1] = best_k1;
                self.output[2] = dp4x;
                self.output[3] = dp4y;
                self.output[4] = (joint_best - rad_base.max(1.0)) / denom;
            }
        }

        // ==================== 2. GENERAL SO(2) CYLINDRICAL + BIQUADRATIC SOLVER ====================
        let Some(base_u2q) = UnitToQuad::from_quad(base_quad) else {
            return self.output.as_ptr();
        };

        let eval_cyl = |mapper: &CylMapper, u2q: &UnitToQuad, include_align: bool| -> f64 {
            let mut acc = 0.0;
            let mut w_sum = 0.0;
            for p in &self.probes {
                if !include_align && p.is_align {
                    continue;
                }
                let (u_eff, v_eff) = mapper.map(p.u, p.v);
                if let Some((sx, sy)) = u2q.map(u_eff, v_eff) {
                    if let Some(lum) = sample_bilinear(gray, width, height, sx, sy) {
                        acc += p.weight * p.sign * (lum - 128.0);
                        w_sum += p.weight;
                    }
                }
            }
            if w_sum >= 12.0 {
                acc / w_sum
            } else {
                f64::NEG_INFINITY
            }
        };

        let cyl_base = eval_cyl(
            &CylMapper::new(0.0, 0.0, 0.0, 0.5, 0.0, 0.0),
            &base_u2q,
            true,
        );
        let pi = std::f64::consts::PI;

        // 2A. Centered-crest axis-aligned solver (`dp4 = 0`, `c0` seeded at `0.5`):
        // Immune to illumination gradients (`sweep-cylinder-82`) and corner cycle-slips!
        {
            let mut c_score = cyl_base;
            let mut c_phi = 0.0;
            let mut c_kappa = 0.0;
            let mut c_tau = 0.22;
            let mut c_c0 = 0.5;
            let mut c_beta = 0.0;
            for phi in [0.0, pi * 0.5] {
                for kappa in [0.6, 1.05, 1.45, 1.8, 2.15] {
                    if stopped() {
                        return std::ptr::null();
                    }
                    for tau in [0.08, 0.22, 0.38] {
                        for beta in [-0.22, -0.1, 0.0, 0.1, 0.22] {
                            let sc = eval_cyl(
                                &CylMapper::new(phi, kappa, tau, 0.5, beta, 0.0),
                                &base_u2q,
                                true,
                            );
                            if sc > c_score {
                                c_score = sc;
                                c_phi = phi;
                                c_kappa = kappa;
                                c_tau = tau;
                                c_beta = beta;
                            }
                        }
                    }
                }
            }
            if c_kappa >= 0.25 {
                for r in [1.0, 0.45, 0.18, 0.07] {
                    if stopped() {
                        return std::ptr::null();
                    }
                    for dk in [-0.24 * r, 0.24 * r] {
                        let k_try = (c_kappa + dk).clamp(0.15, 2.5);
                        let sc = eval_cyl(
                            &CylMapper::new(c_phi, k_try, c_tau, c_c0, c_beta, 0.0),
                            &base_u2q,
                            true,
                        );
                        if sc > c_score + 0.05 {
                            c_score = sc;
                            c_kappa = k_try;
                        }
                    }
                    for dt in [-0.1 * r, 0.1 * r] {
                        let t_try = (c_tau + dt).clamp(0.0, 0.65);
                        let sc = eval_cyl(
                            &CylMapper::new(c_phi, c_kappa, t_try, c_c0, c_beta, 0.0),
                            &base_u2q,
                            true,
                        );
                        if sc > c_score + 0.05 {
                            c_score = sc;
                            c_tau = t_try;
                        }
                    }
                    for dc in [-0.08 * r, 0.08 * r] {
                        let c0_try = (c_c0 + dc).clamp(0.22, 0.78);
                        let sc = eval_cyl(
                            &CylMapper::new(c_phi, c_kappa, c_tau, c0_try, c_beta, 0.0),
                            &base_u2q,
                            true,
                        );
                        if sc > c_score + 0.05 {
                            c_score = sc;
                            c_c0 = c0_try;
                        }
                    }
                    for db in [-0.09 * r, 0.09 * r] {
                        let b_try = (c_beta + db).clamp(-0.48, 0.48);
                        let sc = eval_cyl(
                            &CylMapper::new(c_phi, c_kappa, c_tau, c_c0, b_try, 0.0),
                            &base_u2q,
                            true,
                        );
                        if sc > c_score + 0.05 {
                            c_score = sc;
                            c_beta = b_try;
                        }
                    }
                }
                if c_score > cyl_base + 2.5 {
                    let denom = cyl_base.abs().max(1.0);
                    self.output[5] = 1.0;
                    self.output[6] = c_phi;
                    self.output[7] = c_kappa;
                    self.output[8] = c_tau;
                    self.output[9] = c_c0;
                    self.output[10] = c_beta;
                    self.output[11] = (c_score - cyl_base.max(1.0)) / denom;
                }
            }
        }

        // 2B. General SO(2) Oblique + Wide-Yaw + Joint `ΔP4` Cylinder Solver (`oblique-cyl-42deg`)!
        let mut best_score = eval_cyl(
            &CylMapper::new(0.0, 0.0, 0.0, 0.5, 0.0, 0.0),
            &base_u2q,
            false,
        );
        let mut best_phi = 0.0;
        let mut best_kappa = 0.0;
        let mut best_tau = 0.22;
        let mut best_c0 = 0.5;
        let mut best_beta = 0.0;
        let mut best_k2 = 0.0;

        for phi in [0.0, pi * 0.5] {
            for kappa in [0.65, 1.15, 1.55, 1.95] {
                if stopped() {
                    return std::ptr::null();
                }
                for c0 in [0.24, 0.5, 0.76] {
                    for beta in [-0.24, 0.0, 0.24] {
                        let sc = eval_cyl(
                            &CylMapper::new(phi, kappa, 0.22, c0, beta, 0.0),
                            &base_u2q,
                            false,
                        );
                        if sc > best_score {
                            best_score = sc;
                            best_phi = phi;
                            best_kappa = kappa;
                            best_c0 = c0;
                            best_beta = beta;
                        }
                    }
                }
            }
        }
        for phi in [pi / 6.0, pi / 3.0, 2.0 * pi / 3.0, 5.0 * pi / 6.0] {
            for kappa in [0.85, 1.45, 1.95] {
                if stopped() {
                    return std::ptr::null();
                }
                for c0 in [0.32, 0.5, 0.68] {
                    for beta in [-0.18, 0.18] {
                        let sc = eval_cyl(
                            &CylMapper::new(phi, kappa, 0.22, c0, beta, 0.0),
                            &base_u2q,
                            false,
                        );
                        if sc > best_score {
                            best_score = sc;
                            best_phi = phi;
                            best_kappa = kappa;
                            best_c0 = c0;
                            best_beta = beta;
                        }
                    }
                }
            }
        }

        if best_kappa >= 0.2 {
            let mut active_u2q = base_u2q;
            let mut cyl_dp4x = 0.0;
            let mut cyl_dp4y = 0.0;

            let polish = |u2q: &UnitToQuad,
                          include_align: bool,
                          rounds: &[f64],
                          best_score: &mut f64,
                          phi: &mut f64,
                          kappa: &mut f64,
                          tau: &mut f64,
                          c0: &mut f64,
                          beta: &mut f64,
                          k2: &mut f64| {
                for &r in rounds {
                    if stopped() {
                        return;
                    }
                    for dp in [-0.18 * r, 0.18 * r] {
                        let p_try = normalize_phi(*phi + dp);
                        let sc = eval_cyl(
                            &CylMapper::new(p_try, *kappa, *tau, *c0, *beta, *k2),
                            u2q,
                            include_align,
                        );
                        if sc > *best_score + 0.04 {
                            *best_score = sc;
                            *phi = p_try;
                        }
                    }
                    for dk in [-0.24 * r, 0.24 * r] {
                        let k_try = (*kappa + dk).clamp(0.15, 2.55);
                        let sc = eval_cyl(
                            &CylMapper::new(*phi, k_try, *tau, *c0, *beta, *k2),
                            u2q,
                            include_align,
                        );
                        if sc > *best_score + 0.04 {
                            *best_score = sc;
                            *kappa = k_try;
                        }
                    }
                    for dc in [-0.12 * r, 0.12 * r] {
                        let c_try = (*c0 + dc).clamp(0.04, 0.96);
                        let sc = eval_cyl(
                            &CylMapper::new(*phi, *kappa, *tau, c_try, *beta, *k2),
                            u2q,
                            include_align,
                        );
                        if sc > *best_score + 0.04 {
                            *best_score = sc;
                            *c0 = c_try;
                        }
                    }
                    for db in [-0.12 * r, 0.12 * r] {
                        let b_try = (*beta + db).clamp(-0.75, 0.75);
                        let sc = eval_cyl(
                            &CylMapper::new(*phi, *kappa, *tau, *c0, b_try, *k2),
                            u2q,
                            include_align,
                        );
                        if sc > *best_score + 0.04 {
                            *best_score = sc;
                            *beta = b_try;
                        }
                    }
                    for dt in [-0.1 * r, 0.1 * r] {
                        let t_try = (*tau + dt).clamp(0.0, 0.75);
                        let sc = eval_cyl(
                            &CylMapper::new(*phi, *kappa, t_try, *c0, *beta, *k2),
                            u2q,
                            include_align,
                        );
                        if sc > *best_score + 0.04 {
                            *best_score = sc;
                            *tau = t_try;
                        }
                    }
                    if r >= 0.18 {
                        for dk2 in [-0.12 * r, 0.12 * r] {
                            let k2_try = (*k2 + dk2).clamp(-0.45, 0.45);
                            let sc = eval_cyl(
                                &CylMapper::new(*phi, *kappa, *tau, *c0, *beta, k2_try),
                                u2q,
                                include_align,
                            );
                            if sc > *best_score + 0.08 {
                                *best_score = sc;
                                *k2 = k2_try;
                            }
                        }
                    }
                }
            };

            polish(
                &active_u2q,
                false,
                &[1.0, 0.45],
                &mut best_score,
                &mut best_phi,
                &mut best_kappa,
                &mut best_tau,
                &mut best_c0,
                &mut best_beta,
                &mut best_k2,
            );

            best_score = eval_cyl(
                &CylMapper::new(best_phi, best_kappa, best_tau, best_c0, best_beta, best_k2),
                &active_u2q,
                true,
            );

            if has_source_quad {
                for (step, p_round) in [(24.0, 0.55), (10.0, 0.3), (4.0, 0.15), (1.2, 0.07)] {
                    if stopped() {
                        return std::ptr::null();
                    }
                    for _ in 0..2 {
                        let mapper_cur = CylMapper::new(
                            best_phi, best_kappa, best_tau, best_c0, best_beta, best_k2,
                        );
                        let mut next_u2q = None;
                        let mut next_dx = cyl_dp4x;
                        let mut next_dy = cyl_dp4y;
                        for dy in [-step, 0.0, step] {
                            for dx in [-step, 0.0, step] {
                                if dx == 0.0 && dy == 0.0 {
                                    continue;
                                }
                                let shifted = [
                                    base_quad[0],
                                    base_quad[1],
                                    (
                                        base_quad[2].0 + cyl_dp4x + dx,
                                        base_quad[2].1 + cyl_dp4y + dy,
                                    ),
                                    base_quad[3],
                                ];
                                let Some(u2q_try) = UnitToQuad::from_quad(shifted) else {
                                    continue;
                                };
                                let sc = eval_cyl(&mapper_cur, &u2q_try, true);
                                if sc > best_score + 0.1 {
                                    best_score = sc;
                                    next_u2q = Some(u2q_try);
                                    next_dx = cyl_dp4x + dx;
                                    next_dy = cyl_dp4y + dy;
                                }
                            }
                        }
                        if let Some(u2q_win) = next_u2q {
                            active_u2q = u2q_win;
                            cyl_dp4x = next_dx;
                            cyl_dp4y = next_dy;
                        } else {
                            break;
                        }
                    }
                    polish(
                        &active_u2q,
                        true,
                        &[p_round],
                        &mut best_score,
                        &mut best_phi,
                        &mut best_kappa,
                        &mut best_tau,
                        &mut best_c0,
                        &mut best_beta,
                        &mut best_k2,
                    );
                }
            } else {
                polish(
                    &active_u2q,
                    true,
                    &[0.3, 0.1],
                    &mut best_score,
                    &mut best_phi,
                    &mut best_kappa,
                    &mut best_tau,
                    &mut best_c0,
                    &mut best_beta,
                    &mut best_k2,
                );
            }

            if best_score > cyl_base + 2.5 {
                let denom = cyl_base.abs().max(1.0);
                self.output[12] = 1.0;
                self.output[13] = normalize_phi(best_phi);
                self.output[14] = best_kappa;
                self.output[15] = best_tau;
                self.output[16] = best_c0;
                self.output[17] = best_beta;
                self.output[18] = best_k2;
                self.output[19] = cyl_dp4x;
                self.output[20] = cyl_dp4y;
                self.output[21] = (best_score - cyl_base.max(1.0)) / denom;
            }
        }

        self.output.as_ptr()
    }

    pub fn build_calibrated_charts(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        qr_size: usize,
        output_size: usize,
        content_offset: f64,
        module_pitch: f64,
        quad: [(f64, f64); 4], // [TL, TR, BR(P4), BL] outer module corners `(0,0),(N,0),(N,N),(0,N)`
    ) -> Vec<CalibratedChart> {
        self.build_charts_until(
            gray,
            width,
            height,
            qr_size,
            output_size,
            content_offset,
            module_pitch,
            quad,
            None,
        )
    }

    pub(crate) fn build_charts_until(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        qr_size: usize,
        output_size: usize,
        content_offset: f64,
        module_pitch: f64,
        quad: [(f64, f64); 4],
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> Vec<CalibratedChart> {
        self.input_quad = [
            quad[0].0, quad[0].1, quad[1].0, quad[1].1, quad[2].0, quad[2].1, quad[3].0, quad[3].1,
        ];
        if budget.is_some_and(|b| !b.can_afford_us(400))
            || self
                .calibrate_until(gray, width, height, qr_size, true, budget)
                .is_null()
            || budget.is_some_and(|b| !b.can_afford_us(400))
        {
            return Vec::new();
        }
        let out = self.output;
        let gn = 33usize;
        let nf = qr_size as f64;
        let max_px = (output_size.saturating_sub(1).max(1)) as f64;
        let denom_g = (gn - 1) as f64;
        let mut charts: Vec<CalibratedChart> = Vec::with_capacity(3);

        // 1. Radial Barrel / Pincushion Chart (`out[0] > 0`)
        if out[0] > 0.5 && out[1].abs() >= 0.015 {
            let k1 = out[1];
            let dp4x = out[2];
            let dp4y = out[3];
            let imp = out[4];
            let cx = width as f64 * 0.5;
            let cy = height as f64 * 0.5;
            let norm_r = (0.5 * ((width * width + height * height) as f64).sqrt()).max(1.0);
            let shifted = [
                quad[0],
                quad[1],
                (quad[2].0 + dp4x, quad[2].1 + dp4y),
                quad[3],
            ];
            let undist = shifted.map(|(px, py)| undistort_point(px, py, k1, cx, cy, norm_r));
            if let Some(u2q) = UnitToQuad::from_quad(undist) {
                let mut coords = Vec::with_capacity(gn * gn * 2);
                let mut ok = true;
                for gy in 0..gn {
                    let ry = (gy as f64 / denom_g) * max_px;
                    let v = (ry - content_offset) / (module_pitch * nf);
                    for gx in 0..gn {
                        let rx = (gx as f64 / denom_g) * max_px;
                        let u = (rx - content_offset) / (module_pitch * nf);
                        if let Some((ux, uy)) = u2q.map(u, v) {
                            let (dx, dy) = distort_point(ux, uy, k1, cx, cy, norm_r);
                            coords.push(dx as f32);
                            coords.push(dy as f32);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if ok {
                    charts.push(CalibratedChart {
                        k1,
                        cyl_kappa: 0.0,
                        score: imp,
                        grid_coords: coords,
                        corners: shifted,
                    });
                }
            }
        }

        // 2. Centered Cylindrical Chart (`out[5] > 0`)
        if out[5] > 0.5 && out[7] >= 0.02 {
            let mapper = CylMapper::new(out[6], out[7], out[8], out[9], out[10], 0.0);
            if let Some(u2q) = UnitToQuad::from_quad(quad) {
                let mut coords = Vec::with_capacity(gn * gn * 2);
                let mut ok = true;
                for gy in 0..gn {
                    let ry = (gy as f64 / denom_g) * max_px;
                    let v = (ry - content_offset) / (module_pitch * nf);
                    for gx in 0..gn {
                        let rx = (gx as f64 / denom_g) * max_px;
                        let u = (rx - content_offset) / (module_pitch * nf);
                        let (cu, cv) = mapper.map(u, v);
                        if let Some((sx, sy)) = u2q.map(cu, cv) {
                            coords.push(sx as f32);
                            coords.push(sy as f32);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if ok {
                    charts.push(CalibratedChart {
                        k1: 0.0,
                        cyl_kappa: out[7],
                        score: out[11],
                        grid_coords: coords,
                        corners: quad,
                    });
                }
            }
        }

        // 3. Oblique / Yaw Cylindrical Chart (`out[12] > 0`)
        if out[12] > 0.5 && out[14] >= 0.02 {
            let mapper = CylMapper::new(out[13], out[14], out[15], out[16], out[17], out[18]);
            let shifted = [
                quad[0],
                quad[1],
                (quad[2].0 + out[19], quad[2].1 + out[20]),
                quad[3],
            ];
            if let Some(u2q) = UnitToQuad::from_quad(shifted) {
                let mut coords = Vec::with_capacity(gn * gn * 2);
                let mut ok = true;
                for gy in 0..gn {
                    let ry = (gy as f64 / denom_g) * max_px;
                    let v = (ry - content_offset) / (module_pitch * nf);
                    for gx in 0..gn {
                        let rx = (gx as f64 / denom_g) * max_px;
                        let u = (rx - content_offset) / (module_pitch * nf);
                        let (cu, cv) = mapper.map(u, v);
                        if let Some((sx, sy)) = u2q.map(cu, cv) {
                            coords.push(sx as f32);
                            coords.push(sy as f32);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                if ok {
                    charts.push(CalibratedChart {
                        k1: 0.0,
                        cyl_kappa: out[14],
                        score: out[21],
                        grid_coords: coords,
                        corners: shifted,
                    });
                }
            }
        }

        charts.sort_by(|a, b| b.score.total_cmp(&a.score));
        charts
    }
}

pub struct CalibratedChart {
    pub k1: f64,
    pub cyl_kappa: f64,
    pub score: f64,
    pub grid_coords: Vec<f32>,
    pub corners: [(f64, f64); 4],
}

thread_local! {
    pub(super) static MANIFOLD_CALIB: RefCell<ManifoldCalibrator> = RefCell::new(ManifoldCalibrator::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cyl_mapper_pins_all_four_corners_across_oblique_azimuths() {
        for phi in [0.0, 0.73, std::f64::consts::FRAC_PI_2, 2.15] {
            let m = CylMapper::new(phi, 1.55, 0.24, 0.31, -0.18, 0.12);
            for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                let (ue, ve) = m.map(u, v);
                assert!(
                    (ue - u).abs() < 1e-10,
                    "u corner drift at phi={phi}: {ue} vs {u}"
                );
                assert!(
                    (ve - v).abs() < 1e-10,
                    "v corner drift at phi={phi}: {ve} vs {v}"
                );
            }
        }
    }
}
