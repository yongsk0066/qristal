const BINS: usize = 64;
type Histogram = [u32; BINS];

#[derive(Default)]
pub(super) struct ThresholdGrid {
    histograms: Vec<Histogram>,
    cutoffs: Vec<u8>,
    x_weights: Vec<(usize, usize, u32)>,
}

fn tone_range(histogram: &Histogram, count: usize) -> (u8, u8) {
    let rank = (count.saturating_sub(1) / 20) as u32;
    let (mut lo, mut hi, mut left, mut right) = (0, BINS - 1, 0, 0);
    while lo < BINS - 1 && left + histogram[lo] <= rank {
        left += histogram[lo];
        lo += 1;
    }
    while hi > 0 && right + histogram[hi] <= rank {
        right += histogram[hi];
        hi -= 1;
    }
    ((2 * (lo + hi) + 2) as u8, (4 * (hi - lo)) as u8)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
fn accumulate_histogram(dst: &mut Histogram, src: &Histogram) {
    use core::arch::wasm32::*;
    for i in (0..BINS).step_by(4) {
        // SAFETY: BINS == 64 is a multiple of 4 and both arrays have length 64.
        unsafe {
            let dp = dst.as_mut_ptr().add(i) as *mut v128;
            let sp = src.as_ptr().add(i) as *const v128;
            v128_store(dp, i32x4_add(v128_load(dp), v128_load(sp)));
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline]
fn accumulate_histogram(dst: &mut Histogram, src: &Histogram) {
    for (out, &n) in dst.iter_mut().zip(src) {
        *out += n;
    }
}

fn weight(pixel: usize, cells: usize, tile: usize) -> (usize, usize, u32) {
    let scale = 2 * tile;
    let p = (2 * pixel + 1)
        .saturating_sub(tile)
        .min((cells - 1) * scale);
    (
        p / scale,
        (p / scale + 1).min(cells - 1),
        (p % scale) as u32,
    )
}

impl ThresholdGrid {
    pub(super) fn apply(
        &mut self,
        gray: &[u8],
        width: usize,
        tile: usize,
        binary: &mut [u8],
        threshold: &mut [f32],
    ) {
        let height = gray.len() / width;
        let (cols, rows) = (width.div_ceil(tile), height.div_ceil(tile));
        self.histograms.resize(cols * rows, [0; BINS]);
        self.histograms.fill([0; BINS]);
        self.cutoffs.resize(cols * rows, 0);
        let mut scene = [0; BINS];
        for (y, row) in gray.chunks_exact(width).enumerate() {
            for (x_tile, values) in row.chunks(tile).enumerate() {
                let hist = &mut self.histograms[(y / tile) * cols + x_tile];
                for &v in values {
                    let b = usize::from(v >> 2);
                    hist[b] += 1;
                    scene[b] += 1;
                }
            }
        }
        let (mid, span) = tone_range(&scene, gray.len());
        let fallback = if span >= 12 {
            mid
        } else {
            mid.saturating_sub(6)
        };
        for y in 0..rows {
            for x in 0..cols {
                let mut local = [0; BINS];
                let (x0, x1, y0, y1) = (
                    x.saturating_sub(1),
                    (x + 2).min(cols),
                    y.saturating_sub(1),
                    (y + 2).min(rows),
                );
                for j in y0..y1 {
                    for i in x0..x1 {
                        let hist = &self.histograms[j * cols + i];
                        accumulate_histogram(&mut local, hist);
                    }
                }
                let count =
                    ((x1 * tile).min(width) - x0 * tile) * ((y1 * tile).min(height) - y0 * tile);
                let (mid, span) = tone_range(&local, count);
                self.cutoffs[y * cols + x] = if span >= 12 { mid } else { fallback };
            }
        }
        self.x_weights.clear();
        self.x_weights
            .extend((0..width).map(|x| weight(x, cols, tile)));
        let scale = (2 * tile) as u32;
        let norm = (scale * scale) as f32;
        for y in 0..height {
            let (a, b, wy) = weight(y, rows, tile);
            let top = &self.cutoffs[a * cols..(a + 1) * cols];
            let bottom = &self.cutoffs[b * cols..(b + 1) * cols];
            let cols_out = &mut binary[y * width..(y + 1) * width];
            let cuts = &mut threshold[y * width..(y + 1) * width];
            for (x, &(l, r, wx)) in self.x_weights.iter().enumerate() {
                let t = u32::from(top[l]) * (scale - wx) + u32::from(top[r]) * wx;
                let b = u32::from(bottom[l]) * (scale - wx) + u32::from(bottom[r]) * wx;
                let cut = (t * (scale - wy) + b * wy) as f32 / norm;
                cuts[x] = cut;
                cols_out[x] = if f32::from(gray[y * width + x]) > cut {
                    255
                } else {
                    0
                };
            }
        }
    }
}
