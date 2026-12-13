use std::cell::RefCell;

const TOPO_STRIDE: usize = 12;
const MAX_PERSIST_CANDIDATES: usize = 24;

#[derive(Clone, Copy)]
struct PersistCand {
    rec: [f64; TOPO_STRIDE],
    hits: u32,
}

#[derive(Default)]
pub struct SpectralTiltState {
    raw_gray: Vec<u8>,
    sharp_gray: Vec<u8>,
    binary: Vec<u8>,
    shifted_bin: Vec<u8>,
    threshold: Vec<f32>,
    tmp_u16: Vec<u16>,
    grid: super::threshold::ThresholdGrid,
    merged_topo: Vec<f64>,
    /// `[out_w, out_h, min_u, min_v, inv_down, topo_count, runs_count]`
    meta: [f64; 7],
}

#[inline]
fn catmull_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2,
    ]
}

#[inline]
fn sample_catmull_rom(gray: &[u8], w: usize, h: usize, x: f64, y: f64) -> u8 {
    let ix = x.floor() as isize;
    let iy = y.floor() as isize;
    let wx = catmull_weights(x - ix as f64);
    let wy = catmull_weights(y - iy as f64);
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;

    let mut acc = 0.0;
    for j in 0..4 {
        let cy = (iy + j as isize - 1).clamp(0, max_y) as usize;
        let row = cy * w;
        let mut r_acc = 0.0;
        for i in 0..4 {
            let cx = (ix + i as isize - 1).clamp(0, max_x) as usize;
            r_acc += f64::from(gray[row + cx]) * wx[i];
        }
        acc += r_acc * wy[j];
    }
    acc.round().clamp(0.0, 255.0) as u8
}

impl SpectralTiltState {
    pub fn gray_ptr(&self) -> *const u8 {
        self.sharp_gray.as_ptr()
    }

    pub fn binary_ptr(&self) -> *const u8 {
        self.binary.as_ptr()
    }

    pub fn topo_ptr(&self) -> *const f64 {
        self.merged_topo.as_ptr()
    }

    pub fn topo_slice(&self) -> &[f64] {
        &self.merged_topo
    }

    pub fn meta_slice(&self) -> &[f64; 7] {
        &self.meta
    }

    pub fn warp_and_detect(
        &mut self,
        src_gray: &[u8],
        width: usize,
        height: usize,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        theta_rad: f64,
        scale: f64,
    ) -> *const f64 {
        self.warp_and_detect_with_budget(
            src_gray, width, height, x0, y0, x1, y1, theta_rad, scale, None,
        )
    }

    pub(crate) fn warp_and_detect_with_budget(
        &mut self,
        src_gray: &[u8],
        width: usize,
        height: usize,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
        theta_rad: f64,
        scale: f64,
        budget: Option<&qristal_hal::BudgetTracker<'_>>,
    ) -> *const f64 {
        self.meta = [0.0; 7];
        if width < 16
            || height < 16
            || src_gray.len() < width * height
            || x1 <= x0
            || y1 <= y0
            || x1 >= width
            || y1 >= height
            || !(1.1..=12.0).contains(&scale)
        {
            return std::ptr::null();
        }

        let cx = 0.5 * (x0 + x1) as f64;
        let cy = 0.5 * (y0 + y1) as f64;
        let (sin_t, cos_t) = theta_rad.sin_cos();

        let corners = [
            (x0 as f64 - cx, y0 as f64 - cy),
            (x1 as f64 - cx, y0 as f64 - cy),
            (x1 as f64 - cx, y1 as f64 - cy),
            (x0 as f64 - cx, y1 as f64 - cy),
        ];
        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for (dx, dy) in corners {
            let u = (dx * cos_t + dy * sin_t) * scale;
            let v = -dx * sin_t + dy * cos_t;
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }

        let raw_w = ((max_u - min_u).ceil() as usize).max(24);
        let raw_h = ((max_v - min_v).ceil() as usize).max(24);
        let max_dim = 960.0;
        let max_side = raw_w.max(raw_h) as f64;
        let down = if max_side > max_dim {
            max_dim / max_side
        } else {
            1.0
        };
        let out_w = ((raw_w as f64 * down).round() as usize).max(24);
        let out_h = ((raw_h as f64 * down).round() as usize).max(24);
        let inv_down = 1.0 / down;
        let inv_scale = 1.0 / scale;
        let pixels = out_w * out_h;

        self.raw_gray.resize(pixels, 0);
        let wf = (width - 1) as f64;
        let hf = (height - 1) as f64;

        for wy in 0..out_h {
            if wy % 8 == 0 && budget.is_some_and(|b| !b.can_afford_us(250)) {
                return std::ptr::null();
            }
            let v = min_v + (wy as f64) * inv_down;
            let base_x = cx - v * sin_t;
            let base_y = cy + v * cos_t;
            let row_off = wy * out_w;
            for wx in 0..out_w {
                let u = (min_u + (wx as f64) * inv_down) * inv_scale;
                let sx = base_x + u * cos_t;
                let sy = base_y + u * sin_t;
                if sx < 0.0 || sx >= wf || sy < 0.0 || sy >= hf {
                    let clx = sx.round().clamp(0.0, wf) as usize;
                    let cly = sy.round().clamp(0.0, hf) as usize;
                    self.raw_gray[row_off + wx] = src_gray[cly * width + clx];
                } else {
                    self.raw_gray[row_off + wx] =
                        sample_catmull_rom(src_gray, width, height, sx, sy);
                }
            }
        }

        // Unsharp 3x3 contrast restoration (`amount = 1.05`)
        if budget.is_some_and(|b| !b.can_afford_us(400 + pixels as u64 / 140)) {
            return std::ptr::null();
        }
        self.sharp_gray.resize(pixels, 0);
        super::rescue::denoise_3x3(
            &self.raw_gray,
            &mut self.tmp_u16,
            &mut self.sharp_gray,
            out_w,
            out_h,
        );
        for i in 0..pixels {
            let orig = f64::from(self.raw_gray[i]);
            let smooth = f64::from(self.sharp_gray[i]);
            let v = (orig + 1.05 * (orig - smooth)).round().clamp(0.0, 255.0) as u8;
            self.sharp_gray[i] = v;
        }

        let tile = if out_w.max(out_h) >= 512 { 16 } else { 8 };
        self.binary.resize(pixels, 255);
        self.threshold.resize(pixels, 128.0);
        if !self.grid.apply_until(
            &self.sharp_gray,
            out_w,
            tile,
            &mut self.binary,
            &mut self.threshold,
            budget,
        ) {
            return std::ptr::null();
        }

        // Multi-level persistence Jordan-tree extraction (`[-16, -6, 0, 6, 16]`) in native Rust
        let mut persist: Vec<PersistCand> = Vec::with_capacity(MAX_PERSIST_CANDIDATES);
        self.shifted_bin.resize(pixels, 255);

        for offset in [-16.0_f32, -6.0, 0.0, 6.0, 16.0] {
            if budget.is_some_and(|b| !b.can_afford_us(700 + pixels as u64 / 220)) {
                break;
            }
            let plane: &[u8] = if offset == 0.0 {
                &self.binary
            } else {
                for i in 0..pixels {
                    let cut = (self.threshold[i] + offset).clamp(1.0, 254.0);
                    self.shifted_bin[i] = if (self.sharp_gray[i] as f32) < cut {
                        0
                    } else {
                        255
                    };
                }
                &self.shifted_bin
            };

            super::topo_finder::TOPO.with_borrow_mut(|topo| {
                let count = topo.detect_topo_with_budget(plane, out_w, out_h, budget);
                let ptr = topo.output_ptr();
                // SAFETY: `detect_topo_on` populated `count * TOPO_STRIDE` f64 elements.
                let slice = unsafe { std::slice::from_raw_parts(ptr, count * TOPO_STRIDE) };
                for c_idx in 0..count {
                    let b = c_idx * TOPO_STRIDE;
                    let mut rec = [0.0f64; TOPO_STRIDE];
                    rec.copy_from_slice(&slice[b..b + TOPO_STRIDE]);
                    if let Some(old) = persist.iter_mut().find(|p| {
                        let d = (p.rec[0] - rec[0]).hypot(p.rec[1] - rec[1]);
                        let m = p.rec[2].max(rec[2]);
                        d < m * 0.35
                    }) {
                        old.hits += 1;
                        if rec[3] > old.rec[3] {
                            old.rec = rec;
                        }
                    } else if persist.len() < MAX_PERSIST_CANDIDATES {
                        persist.push(PersistCand { rec, hits: 1 });
                    }
                }
            });
        }

        for p in &mut persist {
            p.rec[3] = (p.rec[3] + 0.06 * f64::from(p.hits.saturating_sub(1))).min(1.0);
        }
        persist.sort_by(|a, b| b.rec[3].total_cmp(&a.rec[3]));

        self.merged_topo.clear();
        self.merged_topo.reserve(persist.len() * TOPO_STRIDE);
        for p in &persist {
            self.merged_topo.extend_from_slice(&p.rec);
        }

        // The native tilt channel only consumes topology. A separate
        // run scan is part of the public buffer API, not this channel.
        let runs_count = if budget.is_none() {
            super::finder_runs::RUNS.with_borrow_mut(|r| r.scan_on(&self.binary, out_w, out_h))
        } else {
            0
        };

        self.meta = [
            out_w as f64,
            out_h as f64,
            min_u,
            min_v,
            inv_down,
            persist.len() as f64,
            runs_count as f64,
        ];
        self.meta.as_ptr()
    }
}

thread_local! {
    pub(super) static SPECTRAL: RefCell<SpectralTiltState> = RefCell::new(SpectralTiltState::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anisotropic_roi_stretch_recovers_compressed_finder() {
        let (w, h) = (120, 120);
        let mut gray = vec![240u8; w * h];
        // Draw a vertically compressed 7x7 finder (dx=4px/mod, dy=1.5px/mod -> 28x11px) at (46, 54)
        for py in 0..14 {
            for px in 0..28 {
                let mx = px / 4;
                let my = py / 2;
                let dark = mx == 0
                    || mx == 6
                    || my == 0
                    || my == 6
                    || ((2..=4).contains(&mx) && (2..=4).contains(&my));
                if dark {
                    gray[(52 + py) * w + (46 + px)] = 20;
                }
            }
        }
        let mut st = SpectralTiltState::default();
        let meta_ptr = st.warp_and_detect(
            &gray,
            w,
            h,
            20,
            30,
            100,
            90,
            core::f64::consts::FRAC_PI_2,
            2.0,
        );
        assert!(!meta_ptr.is_null());
        assert!(
            st.meta[5] >= 1.0,
            "expected >=1 topological finder, got {}",
            st.meta[5]
        );
    }
}
