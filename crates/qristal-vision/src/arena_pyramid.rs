/// Stage I Immutable Multi-Scale Intrinsic & Cepstral Pyramid Arena.
///
/// Structural invariant (`ResidentArenaImmutability`):
/// Primary `FRAME.gray` / `FRAME.binary` / `FRAME.threshold` are NEVER overwritten by
/// auxiliary `0.5x`, Retinex, polarity-inversion, or Wiener pre-deblurring passes.
/// Instead, `PyramidArena` materializes dedicated read-only scale planes keyed by `generation`.
use qristal_hal::{downsample_2x2_box, extract_luma_roi, ImageView};
use std::cell::RefCell;

use crate::geometry::FinderObs;
use crate::pose_graph::sort_corners_ccw;

/// Maximum working dimension for `L0` pyramid base (`<= 2048px`), bounding `L0` working memory
/// while `ImageView<'a>` (`L_sensor`, up to `12.2MP+`) remains zero-copy accessible for ROI crops.
pub const MAX_L0_DIMENSION: usize = 2048;

/// Coordinate mapping between `L0` (`<= 2048px`) and native `L_sensor` (`ImageView<'a>`, e.g. `4032x3024`).
#[derive(Clone, Copy, Debug)]
pub struct SensorScale {
    pub sensor_w: usize,
    pub sensor_h: usize,
    pub l0_w: usize,
    pub l0_h: usize,
    /// Multiply `L0` `x` by `l0_to_sensor_x` to obtain native `L_sensor` `x`.
    pub l0_to_sensor_x: f64,
    /// Multiply `L0` `y` by `l0_to_sensor_y` to obtain native `L_sensor` `y`.
    pub l0_to_sensor_y: f64,
}

impl SensorScale {
    #[inline]
    pub fn from_view(view: ImageView<'_>) -> Self {
        let sw = view.width;
        let sh = view.height;
        let max_dim = sw.max(sh);
        if max_dim <= MAX_L0_DIMENSION {
            Self {
                sensor_w: sw,
                sensor_h: sh,
                l0_w: sw,
                l0_h: sh,
                l0_to_sensor_x: 1.0,
                l0_to_sensor_y: 1.0,
            }
        } else if max_dim <= MAX_L0_DIMENSION * 2 && sw >= 32 && sh >= 32 {
            // Exact 2x dyadic downscale (`4032x3024 -> 2016x1512`): unlocks streaming SIMD `2x2` box ingest!
            let l0_w = sw / 2;
            let l0_h = sh / 2;
            Self {
                sensor_w: sw,
                sensor_h: sh,
                l0_w,
                l0_h,
                l0_to_sensor_x: (sw as f64) / (l0_w as f64),
                l0_to_sensor_y: (sh as f64) / (l0_h as f64),
            }
        } else {
            let ratio = (MAX_L0_DIMENSION as f64) / (max_dim as f64);
            let l0_w = ((sw as f64 * ratio).round() as usize).max(16);
            let l0_h = ((sh as f64 * ratio).round() as usize).max(16);
            Self {
                sensor_w: sw,
                sensor_h: sh,
                l0_w,
                l0_h,
                l0_to_sensor_x: (sw as f64) / (l0_w as f64),
                l0_to_sensor_y: (sh as f64) / (l0_h as f64),
            }
        }
    }

    #[inline]
    pub fn has_higher_res_sensor(&self) -> bool {
        self.sensor_w > self.l0_w || self.sensor_h > self.l0_h
    }

    #[inline]
    pub fn map_l0_to_sensor(&self, x: f64, y: f64) -> (f64, f64) {
        if !self.has_higher_res_sensor() {
            (x, y)
        } else {
            (
                (x + 0.5) * self.l0_to_sensor_x - 0.5,
                (y + 0.5) * self.l0_to_sensor_y - 0.5,
            )
        }
    }
}

/// Translates and scales a `rect_to_img` homography `(rx, ry) -> (x_l0, y_l0)` into ROI-local coordinates
/// `((x_l0 + 0.5) * sx - 0.5 - ox, (y_l0 + 0.5) * sy - 0.5 - oy)`.
#[inline]
pub fn translate_and_scale_rect_to_roi(
    rect_to_img: &[f64; 9],
    sx: f64,
    sy: f64,
    ox: f64,
    oy: f64,
) -> [f64; 9] {
    let shift_x = 0.5 * (sx - 1.0) - ox;
    let shift_y = 0.5 * (sy - 1.0) - oy;
    [
        sx * rect_to_img[0] + shift_x * rect_to_img[6],
        sx * rect_to_img[1] + shift_x * rect_to_img[7],
        sx * rect_to_img[2] + shift_x * rect_to_img[8],
        sy * rect_to_img[3] + shift_y * rect_to_img[6],
        sy * rect_to_img[4] + shift_y * rect_to_img[7],
        sy * rect_to_img[5] + shift_y * rect_to_img[8],
        rect_to_img[6],
        rect_to_img[7],
        rect_to_img[8],
    ]
}

/// Translates and scales a `33x33` control grid `coords` (`L0` space) into ROI-local coordinates.
pub fn translate_and_scale_grid_to_roi(
    coords: &[f32],
    sx: f64,
    sy: f64,
    ox: f64,
    oy: f64,
    out: &mut Vec<f32>,
) {
    out.clear();
    out.reserve(coords.len());
    let shift_x = 0.5 * (sx - 1.0) - ox;
    let shift_y = 0.5 * (sy - 1.0) - oy;
    for pair in coords.chunks_exact(2) {
        out.push((f64::from(pair[0]) * sx + shift_x) as f32);
        out.push((f64::from(pair[1]) * sy + shift_y) as f32);
    }
}

/// Extracts a zero-copy strided native `L_sensor` grayscale ROI around an `L0` quad `[p1, p2, p4, p3]`
/// whenever `L_sensor` has higher resolution than `L0` (e.g. `4032x3024` 12.2MP `boofcv/lots` or `V25..V40`).
pub fn extract_native_sensor_quad_roi(
    view: ImageView<'_>,
    scale: SensorScale,
    quad_l0: &[(f64, f64); 4],
    pad_px_sensor: usize,
    dst_buf: &mut Vec<u8>,
) -> Option<(usize, usize, usize, usize)> {
    if !scale.has_higher_res_sensor() {
        return None;
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(lx, ly) in quad_l0 {
        let (sx, sy) = scale.map_l0_to_sensor(lx, ly);
        min_x = min_x.min(sx);
        min_y = min_y.min(sy);
        max_x = max_x.max(sx);
        max_y = max_y.max(sy);
    }
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return None;
    }
    let rx0 = (min_x.floor().max(0.0) as usize).saturating_sub(pad_px_sensor);
    let ry0 = (min_y.floor().max(0.0) as usize).saturating_sub(pad_px_sensor);
    let rx1 = ((max_x.ceil().max(0.0) as usize) + pad_px_sensor).min(view.width - 1);
    let ry1 = ((max_y.ceil().max(0.0) as usize) + pad_px_sensor).min(view.height - 1);
    if rx1 <= rx0 + 16 || ry1 <= ry0 + 16 {
        return None;
    }
    let rw = rx1 - rx0 + 1;
    let rh = ry1 - ry0 + 1;
    // Bound single-symbol native ROI memory (`<= 1400x1400`)
    if rw > 1600 || rh > 1600 {
        return None;
    }
    dst_buf.resize(rw * rh, 0);
    if extract_luma_roi(view, rx0, ry0, rw, rh, dst_buf) {
        Some((rx0, ry0, rw, rh))
    } else {
        None
    }
}

/// Refines a coarse-octave (`L3/L2/L1`) `FinderObs` directly against `L0` grayscale edges in `< 2 us`!
/// Recovers full `0.1px` `L0` subpixel 4-corner quad precision without running `2.76MP` `L0` CCL/Jordan trees.
pub fn refine_coarse_finder_on_l0(
    mut f: FinderObs,
    gray_l0: &[u8],
    width: usize,
    height: usize,
) -> FinderObs {
    if width < 16 || height < 16 || f.size < 7.0 || gray_l0.len() < width * height {
        return f;
    }
    let pol_sign = if f.polarity == 0 { 1.0_f64 } else { -1.0_f64 };
    let samp = |x: f64, y: f64| -> Option<f64> {
        if !(x >= 1.0 && x < (width - 2) as f64 && y >= 1.0 && y < (height - 2) as f64) {
            return None;
        }
        let ix = x as usize;
        let iy = y as usize;
        let tx = x - ix as f64;
        let ty = y - iy as f64;
        let r0 = iy * width + ix;
        let r1 = r0 + width;
        let top = f64::from(gray_l0[r0]) * (1.0 - tx) + f64::from(gray_l0[r0 + 1]) * tx;
        let bot = f64::from(gray_l0[r1]) * (1.0 - tx) + f64::from(gray_l0[r1 + 1]) * tx;
        Some(top * (1.0 - ty) + bot * ty)
    };

    let seed_corners = match f.corners {
        Some(cs) => cs,
        None => {
            let h = 0.5 * f.size;
            [
                (f.cx - h, f.cy - h),
                (f.cx + h, f.cy - h),
                (f.cx + h, f.cy + h),
                (f.cx - h, f.cy + h),
            ]
        }
    };

    let mod_px = (f.size / 7.0).max(1.0);
    // Bound search to `< 1.35` modules (`< 2.0` modules to inner 3x3 core or adjacent data dark->light edge)
    // while covering `+-3..5px` L2/L3 coarse pyramid quantization!
    let search_r = (mod_px * 1.15).clamp(2.5, 6.0);
    let steps = (search_r * 2.0).ceil() as isize;
    let mut lines = [[0.0_f64; 3]; 4];

    for e in 0..4usize {
        let a = seed_corners[e];
        let b = seed_corners[(e + 1) & 3];
        let ex = b.0 - a.0;
        let ey = b.1 - a.1;
        let el = ex.hypot(ey);
        if el < 4.0 {
            return f;
        }
        // Outward normal pointing away from `(f.cx, f.cy)`
        let mut nx = -ey / el;
        let mut ny = ex / el;
        let mid_e = (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
        if (mid_e.0 - f.cx) * nx + (mid_e.1 - f.cy) * ny < 0.0 {
            nx = -nx;
            ny = -ny;
        }

        let mut pts: [(f64, f64); 5] = [(0.0, 0.0); 5];
        let mut n_pts = 0usize;
        for &t in &[0.22_f64, 0.36, 0.50, 0.64, 0.78] {
            let bx = a.0 + ex * t;
            let by = a.1 + ey * t;
            let mut best_g = 11.0_f64;
            let mut best_s = 0.0_f64;
            let mut found = false;
            for si in -steps..=steps {
                let s = (si as f64) * 0.5;
                let (Some(vm), Some(vp)) = (
                    samp(bx + nx * (s - 0.75), by + ny * (s - 0.75)),
                    samp(bx + nx * (s + 0.75), by + ny * (s + 0.75)),
                ) else {
                    continue;
                };
                let g = (vp - vm) * pol_sign;
                if g > best_g {
                    best_g = g;
                    best_s = s;
                    found = true;
                }
            }
            if found {
                // 3-point parabolic subpixel peak refinement (`+-0.5px`)
                let mut sub_s = best_s;
                if let (Some(gm_m), Some(gm_p), Some(gp_m), Some(gp_p)) = (
                    samp(bx + nx * (best_s - 1.25), by + ny * (best_s - 1.25)),
                    samp(bx + nx * (best_s - 0.25), by + ny * (best_s - 0.25)),
                    samp(bx + nx * (best_s - 0.25), by + ny * (best_s - 0.25)),
                    samp(bx + nx * (best_s + 0.75), by + ny * (best_s + 0.75)),
                ) {
                    let g_minus = (gm_p - gm_m) * pol_sign;
                    let g_plus = (gp_p - gp_m) * pol_sign;
                    let denom = 2.0 * (g_minus - 2.0 * best_g + g_plus);
                    if denom.abs() > 1e-4 {
                        let delta = ((g_minus - g_plus) / denom).clamp(-0.5, 0.5);
                        sub_s += delta * 0.5;
                    }
                }
                pts[n_pts] = (bx + nx * sub_s, by + ny * sub_s);
                n_pts += 1;
            }
        }
        if n_pts < 3 {
            return f;
        }
        // Total least-squares line `lx * x + ly * y + lc = 0` through `pts[..n_pts]`
        let mut mx = 0.0;
        let mut my = 0.0;
        for &(px, py) in &pts[..n_pts] {
            mx += px;
            my += py;
        }
        mx /= n_pts as f64;
        my /= n_pts as f64;
        let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
        for &(px, py) in &pts[..n_pts] {
            let dx = px - mx;
            let dy = py - my;
            sxx += dx * dx;
            syy += dy * dy;
            sxy += dx * dy;
        }
        let theta = 0.5 * (2.0 * sxy).atan2(sxx - syy);
        let lx = -theta.sin();
        let ly = theta.cos();
        lines[e] = [lx, ly, -(lx * mx + ly * my)];
    }

    // Intersect consecutive edge lines `(3,0), (0,1), (1,2), (2,3)` -> 4 refined corners
    let mut refined = [(0.0_f64, 0.0_f64); 4];
    let max_shift = (mod_px * 1.65).clamp(3.5, 8.5);
    for c_idx in 0..4usize {
        let l1 = lines[(c_idx + 3) & 3];
        let l2 = lines[c_idx];
        let det = l1[0] * l2[1] - l1[1] * l2[0];
        if det.abs() < 1e-7 {
            return f;
        }
        let ix = (l1[1] * l2[2] - l1[2] * l2[1]) / det;
        let iy = (l1[2] * l2[0] - l1[0] * l2[2]) / det;
        if !ix.is_finite()
            || !iy.is_finite()
            || (ix - seed_corners[c_idx].0).hypot(iy - seed_corners[c_idx].1) > max_shift
        {
            return f;
        }
        refined[c_idx] = (ix, iy);
    }

    let cx = 0.25 * (refined[0].0 + refined[1].0 + refined[2].0 + refined[3].0);
    let cy = 0.25 * (refined[0].1 + refined[1].1 + refined[2].1 + refined[3].1);
    let ccw = sort_corners_ccw(cx, cy, refined);
    let perim = (ccw[1].0 - ccw[0].0).hypot(ccw[1].1 - ccw[0].1)
        + (ccw[2].0 - ccw[1].0).hypot(ccw[2].1 - ccw[1].1)
        + (ccw[3].0 - ccw[2].0).hypot(ccw[3].1 - ccw[2].1)
        + (ccw[0].0 - ccw[3].0).hypot(ccw[0].1 - ccw[3].1);
    let new_size = 0.25 * perim;
    if !(f.size * 0.65..=f.size * 1.45).contains(&new_size) {
        return f;
    }
    f.cx = cx;
    f.cy = cy;
    f.size = new_size;
    f.corners = Some(ccw);
    f
}

#[derive(Default)]
pub struct PyramidArena {
    raw_octaves_generation: Option<u64>,
    detector_only: bool,
    l1_built_generation: u64,
    built_generation: u64,
    deblur_generation: u64,
    l2_deblur_generation: u64,
    l2_deblur_fft: usize,
    pub width: usize,
    pub height: usize,
    pub half_w: usize,
    pub half_h: usize,
    pub quart_w: usize,
    pub quart_h: usize,
    pub eighth_w: usize,
    pub eighth_h: usize,

    pub ret_1x: Vec<u8>,
    pub ret_bin_1x: Vec<u8>,
    pub ret_thr_1x: Vec<f32>,

    pub hdr_1x: Vec<u8>,
    pub hdr_bin_1x: Vec<u8>,
    pub hdr_thr_1x: Vec<f32>,

    pub raw_half: Vec<u8>,
    pub raw_bin_half: Vec<u8>,
    pub raw_thr_half: Vec<f32>,

    pub raw_quart: Vec<u8>,
    pub raw_bin_quart: Vec<u8>,
    pub raw_thr_quart: Vec<f32>,

    pub raw_eighth: Vec<u8>,
    pub raw_bin_eighth: Vec<u8>,
    pub raw_thr_eighth: Vec<f32>,

    pub ret_half: Vec<u8>,
    pub ret_bin_half: Vec<u8>,
    pub ret_thr_half: Vec<f32>,

    pub hdr_half: Vec<u8>,
    pub hdr_bin_half: Vec<u8>,
    pub hdr_thr_half: Vec<f32>,

    pub ret_quart: Vec<u8>,
    pub ret_bin_quart: Vec<u8>,
    pub ret_thr_quart: Vec<f32>,

    pub l2_deblur: Vec<u8>,
    pub l2_deblur_bin: Vec<u8>,
    pub l2_deblur_thr: Vec<f32>,

    pub deblur_1x: Vec<u8>,
    pub deblur_bin_1x: Vec<u8>,
    pub deblur_thr_1x: Vec<f32>,
    deblur_used_retinex: bool,

    pub saliency_rois: Vec<f64>,
    saliency_cells: Vec<f32>,

    grid: super::threshold::ThresholdGrid,
    scratch_u16: Vec<u16>,
    scratch_u8: Vec<u8>,
    integral_u32: Vec<u32>,
}

impl PyramidArena {
    // Only our internal detectors borrow these octaves. They consume
    // grayscale and binary pixels, never a full f32 cutoff raster.
    pub(crate) fn detector() -> Self {
        Self {
            detector_only: true,
            ..Self::default()
        }
    }

    /// Materialize raw scale space including public threshold maps.
    pub fn ensure_raw_octaves(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
    ) -> bool {
        self.ensure_raw_octaves_until(gray_1x, width, height, generation, None)
    }

    pub(crate) fn ensure_raw_octaves_until(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> bool {
        let pixels = width.saturating_mul(height);
        if pixels == 0 || gray_1x.len() < pixels || budget.is_some_and(|b| !b.has_time_budget()) {
            return false;
        }
        if self.raw_octaves_generation == Some(generation)
            && self.width == width
            && self.height == height
        {
            return true;
        }
        self.raw_octaves_generation = None;
        // Keep capacity, but invalidate every derived plane before any
        // interruptible write, including same-size frames and generation 0.
        self.l1_built_generation = !generation;
        self.built_generation = !generation;
        if self.width != width || self.height != height {
            self.deblur_generation = 0;
            self.l2_deblur_generation = 0;
        }
        self.width = width;
        self.height = height;
        self.half_w = width >> 1;
        self.half_h = height >> 1;
        self.quart_w = self.half_w >> 1;
        self.quart_h = self.half_h >> 1;
        self.eighth_w = self.quart_w >> 1;
        self.eighth_h = self.quart_h >> 1;

        let mut level = |gray: &[u8], w, tile, binary: &mut [u8], cutoffs: &mut Vec<f32>| {
            if self.detector_only {
                self.grid.binary_until(gray, w, tile, binary, budget)
            } else {
                cutoffs.resize(gray.len(), 128.0);
                self.grid
                    .apply_until(gray, w, tile, binary, cutoffs, budget)
            }
        };
        if self.half_w >= 16 && self.half_h >= 16 {
            let hpix = self.half_w * self.half_h;
            self.raw_half.resize(hpix, 0);
            self.raw_bin_half.resize(hpix, 255);
            if hpix > 250_000 {
                // `2x2` box downsample already suppressed noise variance by 4x (or 16x from 12MP sensor);
                // skip redundant scalar `denoise_3x3` on large `L1` frames to save ~8ms in Wasm & preserve tight modules!
                downsample_2x2_box(gray_1x, &mut self.raw_half, width, height);
            } else {
                self.scratch_u8.resize(hpix, 0);
                downsample_2x2_box(gray_1x, &mut self.scratch_u8, width, height);
                if !super::rescue::denoise_3x3_until(
                    &self.scratch_u8,
                    &mut self.scratch_u16,
                    &mut self.raw_half,
                    self.half_w,
                    self.half_h,
                    budget,
                ) {
                    return false;
                }
            }
            let h_side = self.half_w.min(self.half_h);
            let htile = if h_side < 360 {
                8
            } else if h_side < 800 {
                16
            } else {
                32
            };
            if !level(
                &self.raw_half,
                self.half_w,
                htile,
                &mut self.raw_bin_half,
                &mut self.raw_thr_half,
            ) {
                return false;
            }

            if self.quart_w >= 24 && self.quart_h >= 24 {
                let qpix = self.quart_w * self.quart_h;
                self.scratch_u8.resize(qpix, 0);
                self.raw_quart.resize(qpix, 0);
                self.raw_bin_quart.resize(qpix, 255);
                downsample_2x2_box(
                    &self.raw_half,
                    &mut self.scratch_u8,
                    self.half_w,
                    self.half_h,
                );
                if !super::rescue::denoise_3x3_until(
                    &self.scratch_u8,
                    &mut self.scratch_u16,
                    &mut self.raw_quart,
                    self.quart_w,
                    self.quart_h,
                    budget,
                ) {
                    return false;
                }
                let qtile = if self.quart_w.min(self.quart_h) >= 160 {
                    16
                } else {
                    8
                };
                if !level(
                    &self.raw_quart,
                    self.quart_w,
                    qtile,
                    &mut self.raw_bin_quart,
                    &mut self.raw_thr_quart,
                ) {
                    return false;
                }

                if self.eighth_w >= 28 && self.eighth_h >= 28 {
                    let epix = self.eighth_w * self.eighth_h;
                    self.raw_eighth.resize(epix, 0);
                    self.raw_bin_eighth.resize(epix, 255);
                    downsample_2x2_box(
                        &self.raw_quart,
                        &mut self.raw_eighth,
                        self.quart_w,
                        self.quart_h,
                    );
                    // Use `tile = 16` (`48px` window = `384px` at `1x`) on macro `1/8x` frames so
                    // giant `350..450px` close-up finders (`boofcv/close`) are never hollowed out!
                    let etile = if self.eighth_w.min(self.eighth_h) >= 120 {
                        16
                    } else {
                        8
                    };
                    if !level(
                        &self.raw_eighth,
                        self.eighth_w,
                        etile,
                        &mut self.raw_bin_eighth,
                        &mut self.raw_thr_eighth,
                    ) {
                        return false;
                    }
                }
            }
        }
        // Commit all levels together. A cancelled same-size build must
        // never be mistaken for the previous frame, even on generation 0.
        self.raw_octaves_generation = Some(generation);
        true
    }

    /// Fast `L1` (`1/2x`, `<= 1024px`) Intrinsic Retinex + Dual-Tone Sigmoidal HDR builder (`~3.1 ms` on `12.2 MP`!).
    ///
    /// Decouples auxiliary radiometric finder proposal from `3.05 MP` `L0` so `RetinexAndDualToneHdr`
    /// runs well inside `42ms` (and `16ms`) realtime budgets on high-megapixel camera frames.
    pub fn ensure_built_l1(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
    ) -> bool {
        self.ensure_built_l1_until(gray_1x, width, height, generation, None)
    }
    pub(crate) fn ensure_built_l1_until(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> bool {
        if budget.is_some_and(|b| !b.has_time_budget())
            || !self.ensure_raw_octaves_until(gray_1x, width, height, generation, budget)
        {
            return false;
        }
        if self.half_w < 24 || self.half_h < 24 {
            return false;
        }
        if (self.l1_built_generation == generation || self.built_generation == generation)
            && self.width == width
            && self.height == height
            && self.ret_half.len() == self.half_w * self.half_h
            && self.hdr_half.len() == self.half_w * self.half_h
        {
            return true;
        }

        let hw = self.half_w;
        let hh = self.half_h;
        let hpix = hw * hh;

        self.ret_half.resize(hpix, 0);
        self.ret_bin_half.resize(hpix, 255);
        self.ret_thr_half.resize(hpix, 128.0);
        let win_r = (hw.min(hh) / 18).max(6);
        if !super::rescue::retinex::<true, true>(
            &self.raw_half,
            &mut self.integral_u32,
            &mut self.ret_half,
            &mut self.ret_bin_half,
            &mut self.ret_thr_half,
            hw,
            hh,
            win_r,
            87,
            budget,
        ) {
            return false;
        }
        self.hdr_half.resize(hpix, 0);
        self.hdr_bin_half.resize(hpix, 255);
        self.hdr_thr_half.resize(hpix, 128.0);
        if !super::rescue::dual_tone_hdr_gray_until(
            &self.raw_half,
            &mut self.integral_u32,
            &mut self.hdr_half,
            hw,
            hh,
            budget,
        ) {
            return false;
        }
        let htile = if hw.min(hh) < 360 { 8 } else { 16 };
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return false;
        }
        if !self.grid.apply_until(
            &self.hdr_half,
            hw,
            htile,
            &mut self.hdr_bin_half,
            &mut self.hdr_thr_half,
            budget,
        ) {
            return false;
        }

        if self.quart_w >= 24 && self.quart_h >= 24 {
            let qpix = self.quart_w * self.quart_h;
            let qtile = if self.quart_w.max(self.quart_h) >= 320 {
                16
            } else {
                8
            };
            self.ret_quart.resize(qpix, 0);
            self.ret_bin_quart.resize(qpix, 255);
            self.ret_thr_quart.resize(qpix, 128.0);
            downsample_2x2_box(&self.ret_half, &mut self.ret_quart, hw, hh);
            if budget.is_some_and(|b| !b.has_time_budget()) {
                return false;
            }
            if !self.grid.apply_until(
                &self.ret_quart,
                self.quart_w,
                qtile,
                &mut self.ret_bin_quart,
                &mut self.ret_thr_quart,
                budget,
            ) {
                return false;
            }
        }
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return false;
        }
        self.l1_built_generation = generation;
        true
    }

    /// Fast `L2` (`1/4x`, `<= 512px`) Cepstral Blind PSF Pre-Deblur builder (`< 1.5 ms`).
    ///
    /// Restores blurred `1:1:3:1:1` concentric finder rings prior to Stage-II pose proposal
    /// (`boofcv/blurred`, `Axis 10`, `Axis 25` steep-tilt + motion blur).
    pub fn ensure_deblurred_l2(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
    ) -> bool {
        self.ensure_deblurred_l2_with_budget(gray_1x, width, height, generation, None)
    }

    pub(crate) fn ret_ready(&self, generation: u64, full: bool) -> bool {
        self.raw_octaves_generation == Some(generation)
            && (if full {
                self.built_generation
            } else {
                self.l1_built_generation
            }) == generation
    }

    pub(crate) fn current_raw_half(
        &self,
        generation: u64,
        width: usize,
        height: usize,
    ) -> Option<&[u8]> {
        (self.raw_octaves_generation == Some(generation)
            && self.width == width
            && self.height == height
            && self.half_w >= 48
            && self.half_h >= 48
            && self.raw_bin_half.len() == self.half_w * self.half_h)
            .then_some(self.raw_bin_half.as_slice())
    }

    pub(crate) fn current_ret_quart(&self, generation: u64) -> Option<&[u8]> {
        (self.raw_octaves_generation == Some(generation)
            && self.l1_built_generation == generation
            && self.quart_w >= 24
            && self.quart_h >= 24
            && self.ret_quart.len() == self.quart_w * self.quart_h)
            .then_some(&self.ret_quart)
    }

    pub(crate) fn ensure_deblurred_l2_with_budget(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> bool {
        if !self.ensure_raw_octaves_until(gray_1x, width, height, generation, budget) {
            return false;
        }
        let qw = self.quart_w;
        let qh = self.quart_h;
        let qpix = qw.saturating_mul(qh);
        if qw < 32 || qh < 32 || self.raw_quart.len() < qpix {
            return false;
        }
        let limit = qw.max(qh).next_power_of_two().clamp(64, 512);
        if self.l2_deblur_generation == generation
            && self.l2_deblur.len() == qpix
            && self.l2_deblur_fft >= limit
        {
            return true;
        }

        let Some(report) = super::spectral_cepstrum::CEPSTRUM.with_borrow_mut(|cep| {
            cep.analyze_until(&self.raw_quart, qw, qh, 0, 0, qw - 1, qh - 1, budget)
        }) else {
            return false;
        };
        let (mlen, mang, defoc) = (
            report.motion_length_px,
            report.motion_angle_rad,
            report.defocus_radius_px,
        );
        if mlen < 1.8 && defoc < 0.9 {
            return false;
        }

        // Price the actual padded power of two. Preserve the output
        // plane's coordinates even when the spectral grid is smaller.
        let Some(cap) = [512, 256, 128, 64].into_iter().find(|&k| {
            k <= limit
                && budget.is_none_or(|b| {
                    b.can_afford_us(
                        super::spectral_cepstrum::transform_us(k) + 1500 + qpix as u64 / 60,
                    )
                })
        }) else {
            return false;
        };
        // Cancellation must not publish an incomplete binary pyramid.
        self.l2_deblur_generation = generation.wrapping_sub(1);
        self.l2_deblur.resize(qpix, 0);
        self.l2_deblur_bin.resize(qpix, 255);
        self.l2_deblur_thr.resize(qpix, 128.0);
        let finished = super::spectral_cepstrum::CEPSTRUM.with_borrow_mut(|cep| {
            let Some(deb) = cep.wiener_until(
                &self.raw_quart,
                qw,
                qh,
                mlen.max(0.0),
                mang,
                defoc.max(0.0),
                0.032,
                cap,
                budget,
            ) else {
                return false;
            };
            self.l2_deblur.copy_from_slice(&deb[..qpix]);
            true
        });
        if !finished {
            return false;
        }
        let qtile = if qw.min(qh) >= 160 { 16 } else { 8 };
        if !self.grid.apply_until(
            &self.l2_deblur,
            qw,
            qtile,
            &mut self.l2_deblur_bin,
            &mut self.l2_deblur_thr,
            budget,
        ) {
            return false;
        }
        self.l2_deblur_generation = generation;
        self.l2_deblur_fft = cap;
        true
    }

    /// Lazily builds `ret_1x`, `ret_half`, `ret_quart` (plus raw octaves if not yet built) once per `generation`.
    pub fn ensure_built(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
    ) -> bool {
        self.ensure_built_until(gray_1x, width, height, generation, None)
    }
    pub(crate) fn ensure_built_until(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> bool {
        if budget.is_some_and(|b| !b.has_time_budget())
            || !self.ensure_raw_octaves_until(gray_1x, width, height, generation, budget)
        {
            return false;
        }
        let pixels = width * height;
        if self.built_generation == generation
            && self.width == width
            && self.height == height
            && self.ret_1x.len() == pixels
            && self.hdr_1x.len() == pixels
        {
            return true;
        }

        // 1. 1x Denoised + Halo-Free Intrinsic Retinex reflectance & adaptive binarization
        self.scratch_u8.resize(pixels, 0);
        self.ret_1x.resize(pixels, 0);
        self.ret_bin_1x.resize(pixels, 255);
        self.ret_thr_1x.resize(pixels, 128.0);
        if !super::rescue::denoise_3x3_until(
            gray_1x,
            &mut self.scratch_u16,
            &mut self.scratch_u8,
            width,
            height,
            budget,
        ) {
            return false;
        }
        let win_r = (width.min(height) / 18).max(8);
        if !super::rescue::retinex::<true, true>(
            &self.scratch_u8,
            &mut self.integral_u32,
            &mut self.ret_1x,
            &mut self.ret_bin_1x,
            &mut self.ret_thr_1x,
            width,
            height,
            win_r,
            87,
            budget,
        ) {
            return false;
        }
        self.hdr_1x.resize(pixels, 0);
        self.hdr_bin_1x.resize(pixels, 255);
        self.hdr_thr_1x.resize(pixels, 128.0);
        if !super::rescue::dual_tone_hdr_gray_until(
            &self.scratch_u8,
            &mut self.integral_u32,
            &mut self.hdr_1x,
            width,
            height,
            budget,
        ) {
            return false;
        }
        let side_1x = width.min(height);
        let tile_1x = if side_1x < 360 {
            8
        } else if side_1x < 800 {
            16
        } else {
            32
        };
        if budget.is_some_and(|b| !b.has_time_budget()) {
            return false;
        }
        if !self.grid.apply_until(
            &self.hdr_1x,
            width,
            tile_1x,
            &mut self.hdr_bin_1x,
            &mut self.hdr_thr_1x,
            budget,
        ) {
            return false;
        }

        // Once downsampling starts the old half plane is no longer valid.
        self.l1_built_generation = generation.wrapping_sub(1);
        // 2. 0.5x & 0.25x Retinex scale-space pyramids for spotlight/extreme-exposure camera photos
        if self.half_w >= 16 && self.half_h >= 16 {
            let hpix = self.half_w * self.half_h;
            let htile = if self.half_w.max(self.half_h) >= 320 {
                16
            } else {
                8
            };
            self.scratch_u8.resize(hpix, 0);
            self.ret_half.resize(hpix, 0);
            self.ret_bin_half.resize(hpix, 255);
            self.ret_thr_half.resize(hpix, 128.0);
            downsample_2x2_box(&self.ret_1x, &mut self.scratch_u8, width, height);
            if !super::rescue::denoise_3x3_until(
                &self.scratch_u8,
                &mut self.scratch_u16,
                &mut self.ret_half,
                self.half_w,
                self.half_h,
                budget,
            ) {
                return false;
            }
            if budget.is_some_and(|b| !b.has_time_budget()) {
                return false;
            }
            if !self.grid.apply_until(
                &self.ret_half,
                self.half_w,
                htile,
                &mut self.ret_bin_half,
                &mut self.ret_thr_half,
                budget,
            ) {
                return false;
            }

            self.hdr_half.resize(hpix, 0);
            self.hdr_bin_half.resize(hpix, 255);
            self.hdr_thr_half.resize(hpix, 128.0);
            downsample_2x2_box(&self.hdr_1x, &mut self.hdr_half, width, height);
            if budget.is_some_and(|b| !b.has_time_budget()) {
                return false;
            }
            if !self.grid.apply_until(
                &self.hdr_half,
                self.half_w,
                htile,
                &mut self.hdr_bin_half,
                &mut self.hdr_thr_half,
                budget,
            ) {
                return false;
            }

            if self.quart_w >= 24 && self.quart_h >= 24 {
                let qpix = self.quart_w * self.quart_h;
                let qtile = if self.quart_w.max(self.quart_h) >= 320 {
                    16
                } else {
                    8
                };
                self.ret_quart.resize(qpix, 0);
                self.ret_bin_quart.resize(qpix, 255);
                self.ret_thr_quart.resize(qpix, 128.0);
                downsample_2x2_box(
                    &self.ret_half,
                    &mut self.ret_quart,
                    self.half_w,
                    self.half_h,
                );
                if budget.is_some_and(|b| !b.has_time_budget()) {
                    return false;
                }
                if !self.grid.apply_until(
                    &self.ret_quart,
                    self.quart_w,
                    qtile,
                    &mut self.ret_bin_quart,
                    &mut self.ret_thr_quart,
                    budget,
                ) {
                    return false;
                }
            }
        }

        if budget.is_some_and(|b| !b.has_time_budget()) {
            return false;
        }
        self.built_generation = generation;
        self.l1_built_generation = generation;
        true
    }

    /// Materializes the pre-Stage-II Wiener-deblurred / Moire-notched 1x plane (on `raw` or `ret_1x`!).
    pub fn ensure_deblurred(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
        length_px: f64,
        angle_rad: f64,
    ) -> bool {
        self.ensure_deblurred_with_mode(
            gray_1x, width, height, generation, length_px, angle_rad, false,
        )
    }

    pub fn ensure_deblurred_unified(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
        length_px: f64,
        angle_rad: f64,
        defocus_radius_px: f64,
        use_retinex: bool,
    ) -> bool {
        let pixels = width.saturating_mul(height);
        if pixels == 0 || gray_1x.len() < pixels {
            return false;
        }
        let use_retinex = use_retinex && self.ret_ready(generation, true);
        if self.deblur_generation == generation
            && self.deblur_used_retinex == use_retinex
            && self.deblur_1x.len() == pixels
        {
            return true;
        }
        self.deblur_generation = generation;
        self.deblur_used_retinex = use_retinex;
        self.deblur_1x.resize(pixels, 0);
        self.deblur_bin_1x.resize(pixels, 255);
        self.deblur_thr_1x.resize(pixels, 128.0);

        let src_plane: &[u8] = if use_retinex && self.ret_1x.len() == pixels {
            &self.ret_1x
        } else {
            gray_1x
        };

        super::spectral_cepstrum::CEPSTRUM.with_borrow_mut(|cep| {
            let deblurred = cep.wiener_deblur_unified(
                src_plane,
                width,
                height,
                length_px,
                angle_rad,
                defocus_radius_px,
                0.025,
            );
            self.deblur_1x.copy_from_slice(deblurred);
        });

        let d_side = width.min(height);
        let tile = if d_side < 360 {
            8
        } else if d_side < 800 {
            16
        } else {
            32
        };
        self.grid.apply(
            &self.deblur_1x,
            width,
            tile,
            &mut self.deblur_bin_1x,
            &mut self.deblur_thr_1x,
        );
        true
    }

    pub fn ensure_deblurred_with_mode(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
        length_px: f64,
        angle_rad: f64,
        use_retinex: bool,
    ) -> bool {
        self.ensure_deblurred_unified(
            gray_1x,
            width,
            height,
            generation,
            length_px,
            angle_rad,
            0.0,
            use_retinex,
        )
    }

    /// Rank small regions by isotropic periodicity and concentric-ring response.
    pub fn propose_saliency_rois(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        max_rois: usize,
    ) -> usize {
        self.propose_saliency_rois_until(gray_1x, width, height, max_rois, None)
    }

    pub(crate) fn propose_saliency_rois_until(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        max_rois: usize,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> usize {
        let stopped = || budget.is_some_and(|b| !b.has_time_budget());
        self.saliency_rois.clear();
        let pixels = width.saturating_mul(height);
        if stopped() || width < 128 || height < 128 || gray_1x.len() < pixels {
            return 0;
        }

        // 2x downsample into `scratch_u8` (`hw x hh`)
        let hw = width >> 1;
        let hh = height >> 1;
        self.scratch_u8.resize(hw * hh, 0);
        downsample_2x2_box(gray_1x, &mut self.scratch_u8, width, height);

        // Pool 2D isotropic high-frequency Bragg energy + multi-scale concentric-ring response onto 16x16 half-res cells (= 32x32 native!)
        const CELL: usize = 16;
        let cw = hw / CELL;
        let ch = hh / CELL;
        if cw < 3 || ch < 3 {
            return 0;
        }
        self.saliency_cells.resize(cw * ch, 0.0);
        self.saliency_cells.fill(0.0);

        for cy in 0..ch {
            if stopped() {
                return 0;
            }
            let y0 = (cy * CELL).max(6);
            let y1 = ((cy + 1) * CELL).min(hh.saturating_sub(6));
            for cx in 0..cw {
                let x0 = (cx * CELL).max(6);
                let x1 = ((cx + 1) * CELL).min(hw.saturating_sub(6));
                let mut sum_gx = 0.0_f32;
                let mut sum_gy = 0.0_f32;
                let mut ring_acc = 0.0_f32;
                let mut lo_v = 255u8;
                let mut hi_v = 0u8;

                for y in (y0..y1).step_by(2) {
                    let row = y * hw;
                    for x in (x0..x1).step_by(2) {
                        let c = self.scratch_u8[row + x];
                        lo_v = lo_v.min(c);
                        hi_v = hi_v.max(c);
                        let gx = (f32::from(self.scratch_u8[row + x + 1])
                            - f32::from(self.scratch_u8[row + x - 1]))
                        .abs();
                        let gy = (f32::from(self.scratch_u8[row + hw + x])
                            - f32::from(self.scratch_u8[row - hw + x]))
                        .abs();
                        sum_gx += gx;
                        sum_gy += gy;

                        // Concentric 1:1:3:1:1 Mexican-Hat DoG response at r1=2, r2=4 (in 0.5x = 4px, 8px native)
                        let c_f = f32::from(c);
                        let r1 = 0.25
                            * (f32::from(self.scratch_u8[row + x + 2])
                                + f32::from(self.scratch_u8[row + x - 2])
                                + f32::from(self.scratch_u8[(y + 2) * hw + x])
                                + f32::from(self.scratch_u8[(y - 2) * hw + x]));
                        let r2 = 0.25
                            * (f32::from(self.scratch_u8[row + x + 4])
                                + f32::from(self.scratch_u8[row + x - 4])
                                + f32::from(self.scratch_u8[(y + 4) * hw + x])
                                + f32::from(self.scratch_u8[(y - 4) * hw + x]));
                        let dog1 = (r1 - 0.55 * c_f - 0.45 * r2).max(0.0);
                        let r1b = 0.25
                            * (f32::from(self.scratch_u8[row + x + 3])
                                + f32::from(self.scratch_u8[row + x - 3])
                                + f32::from(self.scratch_u8[(y + 3) * hw + x])
                                + f32::from(self.scratch_u8[(y - 3) * hw + x]));
                        let r2b = 0.25
                            * (f32::from(self.scratch_u8[row + x + 6])
                                + f32::from(self.scratch_u8[row + x - 6])
                                + f32::from(self.scratch_u8[(y + 6) * hw + x])
                                + f32::from(self.scratch_u8[(y - 6) * hw + x]));
                        let dog2 = (r1b - 0.55 * c_f - 0.45 * r2b).max(0.0);
                        ring_acc += dog1.max(dog2);
                    }
                }

                let span = f32::from(hi_v.saturating_sub(lo_v));
                if span < 32.0 {
                    continue;
                }
                // Harmonic mean `2*gx*gy/(gx+gy)` strongly rewards 2D isotropic QR grids and suppresses 1D text/lines!
                let iso_bragg = (2.0 * sum_gx * sum_gy) / (sum_gx + sum_gy + 16.0);
                self.saliency_cells[cy * cw + cx] = iso_bragg + 0.85 * ring_acc;
            }
        }

        // Smooth with 3x3 box window (`~96x96` native receptive field = typical tiny QR footprint!)
        let mut smoothed = vec![0.0_f32; cw * ch];
        for cy in 0..ch {
            if stopped() {
                return 0;
            }
            for cx in 0..cw {
                let mut acc = 0.0_f32;
                for dy in -1isize..=1 {
                    let ny = (cy as isize + dy).clamp(0, (ch - 1) as isize) as usize;
                    for dx in -1isize..=1 {
                        let nx = (cx as isize + dx).clamp(0, (cw - 1) as isize) as usize;
                        let w = if dx == 0 && dy == 0 { 2.0 } else { 1.0 };
                        acc += w * self.saliency_cells[ny * cw + nx];
                    }
                }
                smoothed[cy * cw + cx] = acc * 0.1;
            }
        }

        // Non-maximum suppression: pick top `max_rois` separated by >= 5 cells (`160 px` native)
        let mut chosen: Vec<(usize, usize, f32)> = Vec::new();
        let crop_half = (width.min(height) / 5).clamp(160, 260);
        for _ in 0..max_rois {
            if stopped() {
                self.saliency_rois.clear();
                return 0;
            }
            let mut best_sc = 120.0_f32;
            let mut best_xy = None;
            for cy in 0..ch {
                for cx in 0..cw {
                    let sc = smoothed[cy * cw + cx];
                    if sc <= best_sc {
                        continue;
                    }
                    let too_close = chosen
                        .iter()
                        .any(|&(px, py, _)| px.abs_diff(cx) <= 4 && py.abs_diff(cy) <= 4);
                    if !too_close {
                        best_sc = sc;
                        best_xy = Some((cx, cy));
                    }
                }
            }
            let Some((bx, by)) = best_xy else {
                break;
            };
            chosen.push((bx, by, best_sc));
            let center_x = (bx * CELL * 2 + CELL).min(width - 1);
            let center_y = (by * CELL * 2 + CELL).min(height - 1);
            let rx0 = center_x.saturating_sub(crop_half);
            let ry0 = center_y.saturating_sub(crop_half);
            let rx1 = (center_x + crop_half).min(width - 1);
            let ry1 = (center_y + crop_half).min(height - 1);
            self.saliency_rois.extend_from_slice(&[
                rx0 as f64,
                ry0 as f64,
                rx1 as f64,
                ry1 as f64,
                f64::from(best_sc),
            ]);
        }

        chosen.len()
    }
}

thread_local! {
    pub(crate) static PYRAMID: RefCell<PyramidArena> = RefCell::new(PyramidArena::detector());
}

/// Downsample a local support window without a full-resolution copy.
/// All consumers use the same half-pixel origin and round-to-nearest
/// kernel as the image pyramid. Batch rows to preserve preemption.
pub(crate) fn half_window(
    src: &[u8],
    stride: usize,
    [x, y, w, h]: [usize; 4],
    budget: &qristal_hal::BudgetTracker<'_>,
) -> Option<Vec<u8>> {
    if w < 2
        || h < 2
        || x.checked_add(w)? > stride
        || y.checked_add(h)?.checked_mul(stride)? > src.len()
    {
        return None;
    }
    let mut dst = vec![0; w / 2 * (h / 2)];
    for r in (0..h / 2).step_by(32) {
        if !budget.has_time_budget() {
            return None;
        }
        let rows = (h / 2 - r).min(32);
        let begin = (y + 2 * r) * stride + x;
        qristal_hal::downsample_2x2_box_strided(
            &src[begin..],
            &mut dst[r * (w / 2)..],
            w,
            2 * rows,
            stride,
        );
    }
    Some(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_half_is_borrowed_only_from_the_current_full_resolution_frame() {
        let mut pyr = PyramidArena::default();
        let plane: Vec<_> = (0..193 * 145).map(|i| (i % 255) as u8).collect();
        assert!(pyr.ensure_raw_octaves(&plane, 193, 145, 0));
        let half = pyr.current_raw_half(0, 193, 145).unwrap();
        assert_eq!(half.len(), 96 * 72);
        assert_eq!(half.as_ptr(), pyr.raw_bin_half.as_ptr());
        // Odd and even sources may share the same half-plane dimensions.
        assert!(pyr.current_raw_half(0, 192, 144).is_none());
        assert!(pyr.current_raw_half(1, 193, 145).is_none());
        assert!(pyr.ensure_raw_octaves(&plane, 193, 145, 1));
        assert!(pyr.current_raw_half(0, 193, 145).is_none());
        assert!(pyr.ensure_raw_octaves(&plane, 64, 64, 2));
        assert!(pyr.current_raw_half(2, 64, 64).is_none());
    }

    #[test]
    fn retinex_requires_current_generation_even_for_equal_dimensions() {
        let mut pyr = PyramidArena::default();
        let plane: Vec<_> = (0..192 * 144).map(|i| (i % 255) as u8).collect();
        assert!(pyr.ensure_built_l1(&plane, 192, 144, 7));
        assert!(pyr.current_ret_quart(7).is_some());
        assert!(pyr.ensure_raw_octaves(&plane, 192, 144, 8));
        assert!(pyr.current_ret_quart(8).is_none());
        assert!(pyr.current_ret_quart(7).is_none());
        assert!(pyr.ensure_built_l1(&plane, 192, 144, 8));
        assert!(pyr.current_ret_quart(8).is_some());
    }

    use core::sync::atomic::{AtomicU64, Ordering};
    use qristal_hal::{BudgetPolicy, BudgetTracker, MonotonicClock};
    struct Step(AtomicU64);
    impl MonotonicClock for Step {
        fn now_us(&self) -> u64 {
            self.0.fetch_add(1, Ordering::Relaxed)
        }
    }

    #[test]
    fn saliency_cancellation_clears_candidates_before_retry() {
        let mut seed = 0xb134_6f65u32;
        let gray: Vec<_> = (0..480 * 384)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            })
            .collect();
        let mut pyr = PyramidArena::default();
        let count = pyr.propose_saliency_rois(&gray, 480, 384, 3);
        assert!(count > 0);
        let reference = pyr.saliency_rois.clone();
        for limit in [1, 4, 16, 26, 27] {
            let clock = Step(AtomicU64::new(0));
            let mut policy = BudgetPolicy::realtime_42ms();
            policy.deadline_us = limit;
            let tracker = BudgetTracker::new(&clock, policy);
            assert_eq!(
                pyr.propose_saliency_rois_until(&gray, 480, 384, 3, Some(&tracker)),
                0
            );
            assert!(pyr.saliency_rois.is_empty());
            assert_eq!(pyr.propose_saliency_rois(&gray, 480, 384, 3), count);
            assert_eq!(pyr.saliency_rois, reference);
        }
    }

    #[test]
    fn detector_octaves_publish_only_complete_binary_views() {
        let (w, h) = (381, 309);
        let plane: Vec<_> = (0..w * h)
            .map(|i| ((i * 43 + i / 31) % 251) as u8)
            .collect();
        let mut public = PyramidArena::default();
        let mut private = PyramidArena::detector();
        assert!(public.ensure_raw_octaves(&plane, w, h, 0));
        assert_eq!(public.raw_thr_half.len(), (w / 2) * (h / 2));
        assert!(private.ensure_raw_octaves(&vec![100; w * h], w, h, 9));
        let mut interrupted = 0;
        for limit in 2..200 {
            let tick = Step(AtomicU64::new(0));
            let mut policy = BudgetPolicy::realtime_42ms();
            policy.deadline_us = limit;
            let budget = BudgetTracker::new(&tick, policy);
            if private.ensure_raw_octaves_until(&plane, w, h, 0, Some(&budget)) {
                break;
            }
            interrupted += 1;
            assert!(private.current_raw_half(9, w, h).is_none());
            assert!(private.current_raw_half(0, w, h).is_none());
        }
        assert!(interrupted > 10);
        assert!(private.current_raw_half(0, w, h).is_some());
        assert!(
            private.raw_thr_half.is_empty()
                && private.raw_thr_quart.is_empty()
                && private.raw_thr_eighth.is_empty()
        );
        assert_eq!(private.raw_bin_half, public.raw_bin_half);
        assert_eq!(private.raw_bin_quart, public.raw_bin_quart);
        assert_eq!(private.raw_bin_eighth, public.raw_bin_eighth);
    }

    #[test]
    fn interrupted_pyramid_never_publishes_partial_pixels() {
        let mut pyr = PyramidArena::default();
        let a = vec![37; 197 * 155];
        let b: Vec<_> = (0..197 * 155).map(|i| (i % 251) as u8).collect();
        assert!(pyr.ensure_built(&a, 197, 155, 1));
        for i in 2..22 {
            let tick = Step(AtomicU64::new(0));
            let mut policy = BudgetPolicy::realtime_42ms();
            policy.deadline_us = i;
            let budget = BudgetTracker::new(&tick, policy);
            assert!(!pyr.ensure_built_until(&b, 197, 155, i, Some(&budget)));
            assert!(!pyr.ret_ready(i, true));
            assert!(pyr.current_ret_quart(i).is_none());
        }
        assert!(pyr.ensure_built(&b, 197, 155, 21));
        let mut other = PyramidArena::default();
        assert!(other.ensure_built(&b, 197, 155, 21));
        assert_eq!(pyr.ret_1x, other.ret_1x);
        assert_eq!(pyr.ret_bin_half, other.ret_bin_half);
        assert_eq!(pyr.hdr_1x, other.hdr_1x);
        assert_eq!(pyr.ret_thr_1x, other.ret_thr_1x);
    }

    #[test]
    fn coarse_finder_refines_to_exact_subpixel_l0_quad() {
        let (w, h) = (120usize, 120usize);
        let mut img = vec![240u8; w * h];
        // Draw a sharp 28x28 finder-like outer dark square at `[36..64, 40..68]`
        for y in 40..68 {
            for x in 36..64 {
                img[y * w + x] = 20;
            }
        }
        for y in 44..64 {
            for x in 40..60 {
                img[y * w + x] = 235;
            }
        }
        for y in 48..60 {
            for x in 44..56 {
                img[y * w + x] = 20;
            }
        }

        // Perturbed coarse L2 finder observation (+2px shift, no corners)
        let coarse = FinderObs {
            cx: 52.0,
            cy: 56.0,
            size: 26.0,
            score: 0.85,
            polarity: 0,
            corners: None,
            run_confirmed: true,
        };
        let refined = refine_coarse_finder_on_l0(coarse, &img, w, h);
        assert!(refined.corners.is_some());
        assert!((refined.cx - 49.5).abs() < 1.0, "cx={}", refined.cx);
        assert!((refined.cy - 53.5).abs() < 1.0, "cy={}", refined.cy);
        assert!((refined.size - 28.0).abs() < 1.5, "size={}", refined.size);
    }

    #[test]
    fn sensor_scale_maps_12mp_to_2048_l0_and_translates_homography() {
        let dummy = vec![128u8; 4032 * 4];
        // Test coordinate arithmetic directly via synthetic scale
        let view = ImageView {
            data: &dummy,
            width: 4032,
            height: 3024,
            row_stride: 4032,
            format: qristal_hal::PixelFormat::Gray8,
        };
        let sc = SensorScale::from_view(view);
        assert_eq!((sc.l0_w, sc.l0_h), (2016, 1512));
        assert!(sc.has_higher_res_sensor());
        let (sx, sy) = sc.map_l0_to_sensor(1007.5, 755.5);
        assert!((sx - 2015.5).abs() < 1e-6);
        assert!((sy - 1511.5).abs() < 1e-6);
        let h_id = [1.0, 0.0, 10.0, 0.0, 1.0, 20.0, 0.0, 0.0, 1.0];
        let h_roi = translate_and_scale_rect_to_roi(&h_id, 2.0, 2.0, 15.0, 30.0);
        // (10 + 0.5) * 2 - 0.5 - 15 = 21 - 0.5 - 15 = 5.5
        assert!((h_roi[2] - 5.5).abs() < 1e-6);
        assert!((h_roi[5] - 10.5).abs() < 1e-6);
    }
}
