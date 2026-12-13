use std::cell::RefCell;

const MAX_SIDE: usize = (177 + 4) * 10;
const MAX_GRID_N: usize = 65;

const LANCZOS_PHASES: usize = 256;

#[derive(Default)]
pub struct NonRigidWarp {
    grid_n: usize,
    grid_coords: Vec<f32>,
    output: Vec<u8>,
    lanczos3_lut: Vec<[f32; 6]>,
}

impl NonRigidWarp {
    pub fn prepare_grid(&mut self, grid_n: usize) -> bool {
        if !(2..=MAX_GRID_N).contains(&grid_n) {
            return false;
        }
        self.grid_n = grid_n;
        self.grid_coords.resize(grid_n * grid_n * 2, 0.0);
        true
    }

    pub fn grid_coords_ptr(&mut self) -> *mut f32 {
        self.grid_coords.as_mut_ptr()
    }

    pub fn output_slice(&self) -> &[u8] {
        &self.output
    }

    pub fn set_external_output(&mut self, slice: &[u8]) {
        self.output.resize(slice.len(), 255);
        self.output.copy_from_slice(slice);
    }

    /// Unified non-rigid control-grid bilinear warp (`33x33` handles TPS, Radial, Cylindrical, Crease).
    pub fn warp_grid_on(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        side: usize,
    ) -> *const u8 {
        self.warp_grid_on_until(gray, width, height, side, None)
    }
    fn warp_grid_on_until(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        side: usize,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> *const u8 {
        if !(2..=MAX_GRID_N).contains(&self.grid_n)
            || !(1..=MAX_SIDE).contains(&side)
            || width < 2
            || height < 2
            || gray.len() < width * height
        {
            return std::ptr::null();
        }
        self.output.resize(side * side, 255);
        let gn = self.grid_n;
        let coords = &self.grid_coords;
        let scale = ((gn - 1) as f32) / ((side.saturating_sub(1).max(1)) as f32);
        let w_max = (width - 1) as f32;
        let h_max = (height - 1) as f32;

        for y in 0..side {
            if y % 8 == 0 && budget.is_some_and(|b| !b.has_time_budget()) {
                return std::ptr::null();
            }
            let fy_full = (y as f32) * scale;
            let gy = (fy_full.floor() as usize).min(gn - 2);
            let ty = fy_full - (gy as f32);
            let row0 = gy * gn;
            let row1 = (gy + 1) * gn;
            let out_row = &mut self.output[y * side..(y + 1) * side];

            for (x, dst) in out_row.iter_mut().enumerate() {
                let fx_full = (x as f32) * scale;
                let gx = (fx_full.floor() as usize).min(gn - 2);
                let tx = fx_full - (gx as f32);

                let i00 = (row0 + gx) * 2;
                let i10 = (row0 + gx + 1) * 2;
                let i01 = (row1 + gx) * 2;
                let i11 = (row1 + gx + 1) * 2;

                let u_top = coords[i00] + (coords[i10] - coords[i00]) * tx;
                let u_bot = coords[i01] + (coords[i11] - coords[i01]) * tx;
                let u = u_top + (u_bot - u_top) * ty;

                let v_top = coords[i00 + 1] + (coords[i10 + 1] - coords[i00 + 1]) * tx;
                let v_bot = coords[i01 + 1] + (coords[i11 + 1] - coords[i01 + 1]) * tx;
                let v = v_top + (v_bot - v_top) * ty;

                if u < 0.0 || u >= w_max || v < 0.0 || v >= h_max {
                    *dst = 255;
                    continue;
                }
                let ix = u as usize;
                let iy = v as usize;
                let dx = u - (ix as f32);
                let dy = v - (iy as f32);
                let r0 = iy * width + ix;
                let r1 = r0 + width;
                let top =
                    f32::from(gray[r0]) + (f32::from(gray[r0 + 1]) - f32::from(gray[r0])) * dx;
                let bot =
                    f32::from(gray[r1]) + (f32::from(gray[r1 + 1]) - f32::from(gray[r1])) * dx;
                *dst = (top + (bot - top) * dy + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
        self.output.as_ptr()
    }

    /// Native 6-tap normalized Lanczos-3 / 4x4 Catmull-Rom perspective warp (`warp_frame_bicubic`).
    /// Uses normalized 6-tap Lanczos-3 when magnifying tight near-Nyquist modules (`jacobian < 0.72` src px / rect px,
    /// i.e. `< 2.8 px/module` source pitch such as `V34` in `350x375` JPEG), and 4x4 Catmull-Rom otherwise.
    pub fn warp_bicubic_on(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        inv: &[f64; 9],
        side: usize,
    ) -> *const u8 {
        self.warp_bicubic_with_budget(gray, width, height, inv, side, None)
    }

    fn warp_bicubic_with_budget(
        &mut self,
        gray: &[u8],
        width: usize,
        height: usize,
        inv: &[f64; 9],
        side: usize,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> *const u8 {
        if !(1..=MAX_SIDE).contains(&side) || width < 2 || height < 2 || gray.len() < width * height
        {
            return std::ptr::null();
        }
        self.output.resize(side * side, 255);
        let w = width as isize;
        let h = height as isize;
        let pixel = |x: isize, y: isize| -> f32 {
            if x >= 0 && x < w && y >= 0 && y < h {
                f32::from(gray[(y as usize) * width + (x as usize)])
            } else {
                255.0
            }
        };

        // Estimate local source-pixel-per-rectified-pixel step at center of `side x side`
        let mid = (side as f64) * 0.5;
        let den_c = (inv[6] * mid + inv[7] * mid + inv[8]).abs().max(1e-9);
        let step_u = (inv[0] / den_c).hypot(inv[3] / den_c);
        let step_v = (inv[1] / den_c).hypot(inv[4] / den_c);
        let use_lanczos3 = side >= 64 && step_u.min(step_v) < 0.68;

        #[inline]
        fn catmull_weights(t: f32) -> [f32; 4] {
            let t2 = t * t;
            let t3 = t2 * t;
            [
                -0.5 * t3 + t2 - 0.5 * t,
                1.5 * t3 - 2.5 * t2 + 1.0,
                -1.5 * t3 + 2.0 * t2 + 0.5 * t,
                0.5 * t3 - 0.5 * t2,
            ]
        }

        if use_lanczos3 && self.lanczos3_lut.len() != LANCZOS_PHASES + 1 {
            self.lanczos3_lut.resize(LANCZOS_PHASES + 1, [0.0; 6]);
            for p in 0..=LANCZOS_PHASES {
                let t = (p as f32) / (LANCZOS_PHASES as f32);
                if t <= 1e-6 {
                    self.lanczos3_lut[p] = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
                    continue;
                }
                let mut w_row = [0.0_f32; 6];
                let mut sum = 0.0_f32;
                for (k, slot) in w_row.iter_mut().enumerate() {
                    let x = t - ((k as f32) - 2.0);
                    if x.abs() < 3.0 {
                        let px = core::f32::consts::PI * x;
                        let px3 = px * (1.0 / 3.0);
                        let val = (px.sin() * px3.sin()) / (px * px3);
                        *slot = val;
                        sum += val;
                    }
                }
                if sum.abs() > 1e-6 {
                    let inv_s = 1.0 / sum;
                    for slot in &mut w_row {
                        *slot *= inv_s;
                    }
                }
                self.lanczos3_lut[p] = w_row;
            }
        }
        let lut = &self.lanczos3_lut;

        for y in 0..side {
            if y % 8 == 0 && budget.is_some_and(|b| !b.can_afford_us(200)) {
                return std::ptr::null();
            }
            let yf = y as f64;
            let ax = inv[1] * yf + inv[2];
            let ay = inv[4] * yf + inv[5];
            let aw = inv[7] * yf + inv[8];
            let out_row = &mut self.output[y * side..(y + 1) * side];

            for (x, dst) in out_row.iter_mut().enumerate() {
                let xf = x as f64;
                let den = inv[6] * xf + aw;
                let u = (inv[0] * xf + ax) / den;
                let v = (inv[3] * xf + ay) / den;
                if !(u > -1.0 && u < w as f64 && v > -1.0 && v < h as f64) {
                    *dst = 255;
                    continue;
                }
                let ix = u.floor() as isize;
                let iy = v.floor() as isize;
                let tx = (u - ix as f64) as f32;
                let ty = (v - iy as f64) as f32;
                let acc = if use_lanczos3 {
                    let px_i = ((tx * (LANCZOS_PHASES as f32) + 0.5) as usize).min(LANCZOS_PHASES);
                    let py_i = ((ty * (LANCZOS_PHASES as f32) + 0.5) as usize).min(LANCZOS_PHASES);
                    let wx = lut[px_i];
                    let wy = lut[py_i];
                    if ix >= 2 && ix + 3 < w && iy >= 2 && iy + 3 < h {
                        let bx = (ix - 2) as usize;
                        let mut s = 0.0_f32;
                        for (j, &wy_j) in wy.iter().enumerate() {
                            let ro = ((iy - 2) as usize + j) * width + bx;
                            let r_sl = &gray[ro..ro + 6];
                            let row_val = f32::from(r_sl[0]) * wx[0]
                                + f32::from(r_sl[1]) * wx[1]
                                + f32::from(r_sl[2]) * wx[2]
                                + f32::from(r_sl[3]) * wx[3]
                                + f32::from(r_sl[4]) * wx[4]
                                + f32::from(r_sl[5]) * wx[5];
                            s += row_val * wy_j;
                        }
                        s
                    } else {
                        let mut s = 0.0_f32;
                        for (j, &wy_j) in wy.iter().enumerate() {
                            let sy = iy + (j as isize) - 2;
                            let row_val = pixel(ix - 2, sy) * wx[0]
                                + pixel(ix - 1, sy) * wx[1]
                                + pixel(ix, sy) * wx[2]
                                + pixel(ix + 1, sy) * wx[3]
                                + pixel(ix + 2, sy) * wx[4]
                                + pixel(ix + 3, sy) * wx[5];
                            s += row_val * wy_j;
                        }
                        s
                    }
                } else {
                    let wx = catmull_weights(tx);
                    let wy = catmull_weights(ty);
                    if ix >= 1 && ix + 2 < w && iy >= 1 && iy + 2 < h {
                        let bx = (ix - 1) as usize;
                        let mut s = 0.0_f32;
                        for (j, &wy_j) in wy.iter().enumerate() {
                            let ro = ((iy - 1) as usize + j) * width + bx;
                            let r_sl = &gray[ro..ro + 4];
                            let row_val = f32::from(r_sl[0]) * wx[0]
                                + f32::from(r_sl[1]) * wx[1]
                                + f32::from(r_sl[2]) * wx[2]
                                + f32::from(r_sl[3]) * wx[3];
                            s += row_val * wy_j;
                        }
                        s
                    } else {
                        let mut s = 0.0_f32;
                        for (j, &wy_j) in wy.iter().enumerate() {
                            let sy = iy + (j as isize) - 1;
                            let row_val = pixel(ix - 1, sy) * wx[0]
                                + pixel(ix, sy) * wx[1]
                                + pixel(ix + 1, sy) * wx[2]
                                + pixel(ix + 2, sy) * wx[3];
                            s += row_val * wy_j;
                        }
                        s
                    }
                };
                *dst = (acc + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
        self.output.as_ptr()
    }
}

thread_local! { pub(super) static NONRIGID: RefCell<NonRigidWarp> = RefCell::new(NonRigidWarp::default()); }

pub(crate) fn warp_bicubic_into_budgeted(
    gray: &[u8],
    width: usize,
    height: usize,
    inv: &[f64; 9],
    side: usize,
    out: &mut Vec<u8>,
    budget: Option<&qristal_hal::BudgetTracker<'_>>,
) -> bool {
    NONRIGID.with_borrow_mut(|w| {
        let ptr = w.warp_bicubic_with_budget(gray, width, height, inv, side, budget);
        if ptr.is_null() {
            false
        } else {
            out.resize(side * side, 255);
            out.copy_from_slice(&w.output_slice()[..side * side]);
            true
        }
    })
}

pub(crate) fn warp_grid_into(
    gray: &[u8],
    width: usize,
    height: usize,
    grid_n: usize,
    coords: &[f32],
    side: usize,
    out: &mut Vec<u8>,
    budget: &qristal_hal::BudgetTracker<'_>,
) -> bool {
    if coords.len() < grid_n * grid_n * 2 {
        return false;
    }
    NONRIGID.with_borrow_mut(|w| {
        if !w.prepare_grid(grid_n) {
            return false;
        }
        w.grid_coords[..grid_n * grid_n * 2].copy_from_slice(&coords[..grid_n * grid_n * 2]);
        let ptr = w.warp_grid_on_until(gray, width, height, side, Some(budget));
        if ptr.is_null() {
            false
        } else {
            out.resize(side * side, 255);
            out.copy_from_slice(&w.output_slice()[..side * side]);
            true
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_grid_warp_reproduces_source_pixels() {
        let gray: Vec<u8> = (0..64).map(|i| (i * 4) as u8).collect();
        let mut w = NonRigidWarp::default();
        assert!(w.prepare_grid(5));
        for gy in 0..5 {
            for gx in 0..5 {
                let idx = (gy * 5 + gx) * 2;
                w.grid_coords[idx] = (gx as f32) * 7.0 / 4.0;
                w.grid_coords[idx + 1] = (gy as f32) * 7.0 / 4.0;
            }
        }
        let ptr = w.warp_grid_on(&gray, 8, 8, 8);
        assert!(!ptr.is_null());
        // Interior pixels match closely
        assert!((i16::from(w.output[3 * 8 + 3]) - i16::from(gray[3 * 8 + 3])).abs() <= 1);
    }

    #[test]
    fn bicubic_identity_reproduces_constant_and_linear_ramp() {
        let mut gray = vec![0u8; 64];
        for y in 0..8 {
            for x in 0..8 {
                gray[y * 8 + x] = (x * 20 + y * 10) as u8;
            }
        }
        let inv = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut w = NonRigidWarp::default();
        let ptr = w.warp_bicubic_on(&gray, 8, 8, &inv, 8);
        assert!(!ptr.is_null());
        for y in 2..6 {
            for x in 2..6 {
                assert!((i16::from(w.output[y * 8 + x]) - i16::from(gray[y * 8 + x])).abs() <= 1);
            }
        }
    }
}
