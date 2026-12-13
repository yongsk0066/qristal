use qristal_hal::BudgetTracker;

const BINS: usize = 64;
type Histogram = [u32; BINS];

#[derive(Default)]
pub(super) struct ThresholdGrid {
    histograms: Vec<Histogram>,
    cutoffs: Vec<u8>,
    x_weights: Vec<(usize, usize, u32)>,
    upper: Vec<u32>,
    lower: Vec<u32>,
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
        self.binarize::<true>(gray, width, tile, binary, threshold, None);
    }

    /// Uncommitted output belongs to the caller until the entire grid is ready.
    pub(super) fn apply_until(
        &mut self,
        gray: &[u8],
        width: usize,
        tile: usize,
        binary: &mut [u8],
        threshold: &mut [f32],
        budget: Option<&BudgetTracker<'_>>,
    ) -> bool {
        self.binarize::<true>(gray, width, tile, binary, threshold, budget)
    }

    pub(super) fn binary_only(
        &mut self,
        gray: &[u8],
        width: usize,
        tile: usize,
        binary: &mut [u8],
    ) {
        self.binarize::<false>(gray, width, tile, binary, &mut [], None);
    }

    pub(super) fn binary_until(
        &mut self,
        gray: &[u8],
        width: usize,
        tile: usize,
        binary: &mut [u8],
        budget: &BudgetTracker<'_>,
    ) -> bool {
        self.binarize::<false>(gray, width, tile, binary, &mut [], Some(budget))
    }

    fn binarize<const SAVE: bool>(
        &mut self,
        gray: &[u8],
        width: usize,
        tile: usize,
        binary: &mut [u8],
        threshold: &mut [f32],
        budget: Option<&BudgetTracker<'_>>,
    ) -> bool {
        let stopped = || budget.is_some_and(|b| !b.has_time_budget());
        let height = gray.len() / width;
        let (cols, rows) = (width.div_ceil(tile), height.div_ceil(tile));
        self.histograms.resize(cols * rows, [0; BINS]);
        self.histograms.fill([0; BINS]);
        self.cutoffs.resize(cols * rows, 0);
        let mut scene = [0; BINS];
        for (y, row) in gray.chunks_exact(width).enumerate() {
            if y % 16 == 0 && stopped() {
                return false;
            }
            for (x_tile, values) in row.chunks(tile).enumerate() {
                let hist = &mut self.histograms[(y / tile) * cols + x_tile];
                for &v in values {
                    let b = usize::from(v >> 2);
                    hist[b] += 1;
                }
            }
        }
        for hist in &self.histograms {
            accumulate_histogram(&mut scene, hist);
        }
        let (mid, span) = tone_range(&scene, gray.len());
        let fallback = if span >= 12 {
            mid
        } else {
            mid.saturating_sub(6)
        };
        for y in 0..rows {
            if y % 4 == 0 && stopped() {
                return false;
            }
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
        // Keep horizontal sums in the exact integer numerator. Two adjacent
        // rows suffice for bilinear interpolation. The only float conversion
        // and division are the same as in the pointwise implementation.
        self.upper.resize(width, 0);
        self.lower.resize(width, 0);
        let horizontal = |r: usize, dst: &mut [u32]| {
            let data = &self.cutoffs[r * cols..(r + 1) * cols];
            for (c, &(l, r, wx)) in dst.iter_mut().zip(&self.x_weights) {
                *c = u32::from(data[l]) * (scale - wx) + u32::from(data[r]) * wx;
            }
        };
        horizontal(0, &mut self.upper);
        let mut lower = 1.min(rows - 1);
        horizontal(lower, &mut self.lower);
        let mut upper = 0;
        for y in 0..height {
            if y % 16 == 0 && stopped() {
                return false;
            }
            let (a, b, wy) = weight(y, rows, tile);
            if upper != a {
                debug_assert_eq!(lower, a);
                core::mem::swap(&mut self.upper, &mut self.lower);
                horizontal(b, &mut self.lower);
                upper = a;
                lower = b;
            }
            let range = y * width..(y + 1) * width;
            let row = &gray[range.clone()];
            let dst = &mut binary[range.clone()];
            let interpolate = |(&t, &b): (&u32, &u32)| (t * (scale - wy) + b * wy) as f32 / norm;
            let pixels = row.iter().zip(dst);
            let cuts = self.upper.iter().zip(&self.lower).map(interpolate);
            if SAVE {
                for (((&value, out), cut), saved) in pixels.zip(cuts).zip(&mut threshold[range]) {
                    *saved = cut;
                    *out = if f32::from(value) > cut { 255 } else { 0 };
                }
            } else {
                for ((&value, out), cut) in pixels.zip(cuts) {
                    *out = if f32::from(value) > cut { 255 } else { 0 };
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use qristal_hal::{BudgetPolicy, MonotonicClock};

    fn reference(gray: &[u8], w: usize, tile: usize) -> (Vec<u8>, Vec<f32>) {
        let h = gray.len() / w;
        let (cols, rows) = (w.div_ceil(tile), h.div_ceil(tile));
        let mut scene = [0; BINS];
        for &v in gray {
            scene[usize::from(v >> 2)] += 1;
        }
        let (mid, span) = tone_range(&scene, gray.len());
        let fallback = if span >= 12 {
            mid
        } else {
            mid.saturating_sub(6)
        };
        let mut table = vec![0u32; cols * rows];
        for y in 0..rows {
            for x in 0..cols {
                let mut hist = [0; BINS];
                let mut n = 0;
                for j in y.saturating_sub(1) * tile..h.min((y + 2) * tile) {
                    for i in x.saturating_sub(1) * tile..w.min((x + 2) * tile) {
                        hist[usize::from(gray[j * w + i] >> 2)] += 1;
                        n += 1;
                    }
                }
                let (cut, spread) = tone_range(&hist, n);
                table[y * cols + x] = u32::from(if spread < 12 { fallback } else { cut });
            }
        }
        let s = (2 * tile) as u32;
        let mut bin = vec![];
        let mut cuts = vec![];
        for y in 0..h {
            let (a, b, wy) = weight(y, rows, tile);
            for x in 0..w {
                let (l, r, wx) = weight(x, cols, tile);
                let t = table[a * cols + l] * (s - wx) + table[a * cols + r] * wx;
                let d = table[b * cols + l] * (s - wx) + table[b * cols + r] * wx;
                let cut = (t * (s - wy) + d * wy) as f32 / (s * s) as f32;
                cuts.push(cut);
                bin.push(if f32::from(gray[y * w + x]) > cut {
                    255
                } else {
                    0
                });
            }
        }
        (bin, cuts)
    }

    #[test]
    fn two_row_interpolation_matches_direct_histograms_and_pointwise_cuts() {
        let mut grid = ThresholdGrid::default();
        for (w, h, tile) in [
            (97, 91, 8),
            (1, 1, 16),
            (37, 11, 3),
            (111, 151, 12),
            (7, 33, 4),
            (35, 12, 24),
            (18, 17, 1),
            (256, 255, 32),
            (719, 721, 16),
        ] {
            for flat in [false, true] {
                let gray = (0..w * h)
                    .map(|i| {
                        if flat {
                            125
                        } else {
                            ((i * 103 + i / 7 * 73 + i / 11) % 256) as u8
                        }
                    })
                    .collect::<Vec<_>>();
                let (target, steps) = reference(&gray, w, tile);
                let mut out = vec![123; w * h];
                let mut cuts = vec![f32::NAN; w * h];
                grid.apply(&gray, w, tile, &mut out, &mut cuts);
                assert_eq!(out, target);
                assert!(cuts
                    .iter()
                    .zip(steps)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                out.fill(123);
                grid.binary_only(&gray, w, tile, &mut out);
                assert_eq!(out, target);
            }
        }
    }

    #[test]
    fn cancellation_in_each_pass_cannot_taint_a_retry() {
        struct Tick(AtomicUsize);
        impl MonotonicClock for Tick {
            fn now_us(&self) -> u64 {
                self.0.fetch_add(1, Ordering::Relaxed) as u64
            }
        }
        let mut grid = ThresholdGrid::default();
        let gray = (0..128 * 97)
            .map(|i| ((i * 47 + 19) % 256) as u8)
            .collect::<Vec<_>>();
        let (target, steps) = reference(&gray, 128, 8);
        let mut out = vec![17; gray.len()];
        let mut cuts = vec![f32::NAN; gray.len()];
        for time in [1, 5, 9, 12, 17] {
            let clock = Tick(AtomicUsize::new(0));
            let mut policy = BudgetPolicy::realtime_42ms();
            policy.deadline_us = time;
            let budget = BudgetTracker::new(&clock, policy);
            assert!(!grid.apply_until(&gray, 128, 8, &mut out, &mut cuts, Some(&budget)));
            assert!(!grid.binary_until(&gray, 128, 8, &mut out, &budget));
            grid.apply(&gray, 128, 8, &mut out, &mut cuts);
            assert_eq!(out, target);
            assert_eq!(cuts, steps);
        }
    }
}
