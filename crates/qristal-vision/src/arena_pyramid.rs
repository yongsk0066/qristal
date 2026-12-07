/// Stage I Immutable Multi-Scale Intrinsic & Cepstral Pyramid Arena.
///
/// Structural invariant (`ResidentArenaImmutability`):
/// Primary `FRAME.gray` / `FRAME.binary` / `FRAME.threshold` are NEVER overwritten by
/// auxiliary `0.5x`, Retinex, polarity-inversion, or Wiener pre-deblurring passes.
/// Instead, `PyramidArena` materializes dedicated read-only scale planes keyed by `generation`.
use std::cell::RefCell;

#[derive(Default)]
pub struct PyramidArena {
    raw_octaves_generation: u64,
    built_generation: u64,
    deblur_generation: u64,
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

    pub ret_quart: Vec<u8>,
    pub ret_bin_quart: Vec<u8>,
    pub ret_thr_quart: Vec<f32>,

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

#[inline]
pub(crate) fn downsample_2x2_box(src: &[u8], dst: &mut [u8], width: usize, height: usize) {
    let hw = width >> 1;
    let hh = height >> 1;
    for y in 0..hh {
        let r0 = (y * 2) * width;
        let r1 = r0 + width;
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

impl PyramidArena {
    /// Tier-0 fast 4-octave raw scale space (`L1 = 1/2x`, `L2 = 1/4x`, `L3 = 1/8x`) in `< 0.6ms`!
    /// Eliminates close-up macro finder hollowing (`boofcv/close`), RGB screen subpixel Moiré (`monitor`),
    /// and wide-PSF defocus blur (`blurred`) without paying full-frame Retinex cost when unnecessary.
    pub fn ensure_raw_octaves(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        generation: u64,
    ) -> bool {
        let pixels = width.saturating_mul(height);
        if pixels == 0 || gray_1x.len() < pixels {
            return false;
        }
        if self.raw_octaves_generation == generation && self.width == width && self.height == height
        {
            return true;
        }
        self.raw_octaves_generation = generation;
        self.width = width;
        self.height = height;
        self.half_w = width >> 1;
        self.half_h = height >> 1;
        self.quart_w = self.half_w >> 1;
        self.quart_h = self.half_h >> 1;
        self.eighth_w = self.quart_w >> 1;
        self.eighth_h = self.quart_h >> 1;

        if self.half_w >= 16 && self.half_h >= 16 {
            let hpix = self.half_w * self.half_h;
            self.scratch_u8.resize(hpix, 0);
            self.raw_half.resize(hpix, 0);
            self.raw_bin_half.resize(hpix, 255);
            self.raw_thr_half.resize(hpix, 128.0);
            downsample_2x2_box(gray_1x, &mut self.scratch_u8, width, height);
            super::rescue::denoise_3x3(
                &self.scratch_u8,
                &mut self.scratch_u16,
                &mut self.raw_half,
                self.half_w,
                self.half_h,
            );
            let h_side = self.half_w.min(self.half_h);
            let htile = if h_side < 360 {
                8
            } else if h_side < 800 {
                16
            } else {
                32
            };
            self.grid.apply(
                &self.raw_half,
                self.half_w,
                htile,
                &mut self.raw_bin_half,
                &mut self.raw_thr_half,
            );

            if self.quart_w >= 24 && self.quart_h >= 24 {
                let qpix = self.quart_w * self.quart_h;
                self.scratch_u8.resize(qpix, 0);
                self.raw_quart.resize(qpix, 0);
                self.raw_bin_quart.resize(qpix, 255);
                self.raw_thr_quart.resize(qpix, 128.0);
                downsample_2x2_box(&self.raw_half, &mut self.scratch_u8, self.half_w, self.half_h);
                super::rescue::denoise_3x3(
                    &self.scratch_u8,
                    &mut self.scratch_u16,
                    &mut self.raw_quart,
                    self.quart_w,
                    self.quart_h,
                );
                let qtile = if self.quart_w.min(self.quart_h) >= 160 {
                    16
                } else {
                    8
                };
                self.grid.apply(
                    &self.raw_quart,
                    self.quart_w,
                    qtile,
                    &mut self.raw_bin_quart,
                    &mut self.raw_thr_quart,
                );

                if self.eighth_w >= 28 && self.eighth_h >= 28 {
                    let epix = self.eighth_w * self.eighth_h;
                    self.raw_eighth.resize(epix, 0);
                    self.raw_bin_eighth.resize(epix, 255);
                    self.raw_thr_eighth.resize(epix, 128.0);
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
                    self.grid.apply(
                        &self.raw_eighth,
                        self.eighth_w,
                        etile,
                        &mut self.raw_bin_eighth,
                        &mut self.raw_thr_eighth,
                    );
                }
            }
        }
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
        if !self.ensure_raw_octaves(gray_1x, width, height, generation) {
            return false;
        }
        if self.built_generation == generation && self.width == width && self.height == height {
            return true;
        }

        self.built_generation = generation;
        let pixels = width * height;

        // 1. 1x Denoised + Halo-Free Intrinsic Retinex reflectance & adaptive binarization
        self.scratch_u8.resize(pixels, 0);
        self.ret_1x.resize(pixels, 0);
        self.ret_bin_1x.resize(pixels, 255);
        self.ret_thr_1x.resize(pixels, 128.0);
        super::rescue::denoise_3x3(
            gray_1x,
            &mut self.scratch_u16,
            &mut self.scratch_u8,
            width,
            height,
        );
        super::rescue::intrinsic_retinex_gray(
            &self.scratch_u8,
            &mut self.integral_u32,
            &mut self.ret_1x,
            width,
            height,
        );
        let win_r = (width.min(height) / 18).max(8);
        super::rescue::log_retinex_threshold(
            &self.scratch_u8,
            &mut self.integral_u32,
            &mut self.ret_bin_1x,
            &mut self.ret_thr_1x,
            width,
            height,
            win_r,
            87, // round(0.34 * 256)
        );

        // 1B. Dual-Slope Sigmoidal HDR plane (`bright_spots`, `brightness`, `glare` halation & deep shadow)
        self.hdr_1x.resize(pixels, 0);
        self.hdr_bin_1x.resize(pixels, 255);
        self.hdr_thr_1x.resize(pixels, 128.0);
        super::rescue::dual_tone_hdr_gray(
            &self.scratch_u8,
            &mut self.integral_u32,
            &mut self.hdr_1x,
            width,
            height,
        );
        let side_1x = width.min(height);
        let tile_1x = if side_1x < 360 {
            8
        } else if side_1x < 800 {
            16
        } else {
            32
        };
        self.grid.apply(
            &self.hdr_1x,
            width,
            tile_1x,
            &mut self.hdr_bin_1x,
            &mut self.hdr_thr_1x,
        );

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
            super::rescue::denoise_3x3(
                &self.scratch_u8,
                &mut self.scratch_u16,
                &mut self.ret_half,
                self.half_w,
                self.half_h,
            );
            self.grid.apply(
                &self.ret_half,
                self.half_w,
                htile,
                &mut self.ret_bin_half,
                &mut self.ret_thr_half,
            );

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
                downsample_2x2_box(&self.ret_half, &mut self.ret_quart, self.half_w, self.half_h);
                self.grid.apply(
                    &self.ret_quart,
                    self.quart_w,
                    qtile,
                    &mut self.ret_bin_quart,
                    &mut self.ret_thr_quart,
                );
            }
        }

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

    /// Zero-weight analytical Multi-Scale Isotropic Periodicity + Concentric-Ring Saliency Filterbank.
    /// Locates tiny far-field QR symbols (`fillRatio = 0.05..0.15`) inside cluttered 1080p/4K frames in `< 0.7ms`!
    pub fn propose_saliency_rois(
        &mut self,
        gray_1x: &[u8],
        width: usize,
        height: usize,
        max_rois: usize,
    ) -> usize {
        self.saliency_rois.clear();
        let pixels = width.saturating_mul(height);
        if width < 128 || height < 128 || gray_1x.len() < pixels {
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
            let mut best_sc = 120.0_f32;
            let mut best_xy = None;
            for cy in 0..ch {
                for cx in 0..cw {
                    let sc = smoothed[cy * cw + cx];
                    if sc <= best_sc {
                        continue;
                    }
                    let too_close = chosen.iter().any(|&(px, py, _)| {
                        px.abs_diff(cx) <= 4 && py.abs_diff(cy) <= 4
                    });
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
    pub(crate) static PYRAMID: RefCell<PyramidArena> = RefCell::new(PyramidArena::default());
}
