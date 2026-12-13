//! Pixel-centered expansion for the sub-Nyquist reader.
//!
//! The footprint is separable. Each source scanline contributes to several
//! output rows, but only four horizontally filtered lines are live at once.
//! Keep the floating-point sums in the original order and round only once.
use alloc::{vec, vec::Vec};
use qristal_hal::BudgetTracker;

#[derive(Clone, Copy)]
struct Kernel {
    index: [usize; 4],
    weight: [f32; 4],
}

impl Kernel {
    fn at(output: usize, length: usize, scale: usize) -> Self {
        let end = (length - 1) as f64;
        let x = ((output as f64 + 0.5) / scale as f64 - 0.5).clamp(0., end);
        let base = x as usize;
        let t = (x - base as f64) as f32;
        let t2 = t * t;
        let t3 = t2 * t;
        let a = -0.75;
        Self {
            index: core::array::from_fn(|i| (base + i).saturating_sub(1).min(length - 1)),
            weight: [
                a * t3 - 2. * a * t2 + a * t,
                (a + 2.) * t3 - (a + 3.) * t2 + 1.,
                -(a + 2.) * t3 + (2. * a + 3.) * t2 - a * t,
                -a * t3 + a * t2,
            ],
        }
    }

    #[inline]
    fn horizontal(&self, line: &[u8]) -> f32 {
        let [a, b, c, d] = self.index;
        let [u, v, w, z] = self.weight;
        f32::from(line[a]) * u
            + f32::from(line[b]) * v
            + f32::from(line[c]) * w
            + f32::from(line[d]) * z
    }
}

pub(super) fn cubic(
    gray: &[u8],
    width: usize,
    height: usize,
    scale: usize,
    budget: &BudgetTracker<'_>,
) -> Option<Vec<u8>> {
    if !budget.has_time_budget()
        || width == 0
        || height == 0
        || !matches!(scale, 2 | 4)
        || gray.len() < width.checked_mul(height)?
    {
        return None;
    }
    let w = width.checked_mul(scale)?;
    let h = height.checked_mul(scale)?;
    let mut image = vec![0; w.checked_mul(h)?];
    let columns: Vec<_> = (0..w).map(|i| Kernel::at(i, width, scale)).collect();
    let mut lines: [Vec<f32>; 4] = core::array::from_fn(|_| vec![0.; w]);
    let mut next = 0;
    for (y, row) in image.chunks_exact_mut(w).enumerate() {
        if y % 4 == 0 && !budget.has_time_budget() {
            return None;
        }
        let kernel = Kernel::at(y, height, scale);
        while next <= kernel.index[3] {
            let src = &gray[next * width..][..width];
            for (pixel, tap) in lines[next % 4].iter_mut().zip(&columns) {
                *pixel = tap.horizontal(src);
            }
            next += 1;
        }
        let [a, b, c, d] = kernel.index.map(|j| &lines[j % 4][..]);
        let [u, v, w, z] = kernel.weight;
        for (x, out) in row.iter_mut().enumerate() {
            let s = a[x] * u + b[x] * v + c[x] * w + d[x] * z;
            *out = s.round().clamp(0., 255.) as u8;
        }
    }
    budget.has_time_budget().then_some(image)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::{AtomicU64, Ordering};
    use qristal_hal::{BudgetPolicy, FixedClock, MonotonicClock};

    // Direct Keys product at each sample. The dyadic phases make the
    // polynomial exact before accumulation, including the clamped borders.
    fn reference(src: &[u8], w: usize, h: usize, scale: usize) -> Vec<u8> {
        let coord =
            |i: usize, n: usize| ((i as f32 + 0.5) / scale as f32 - 0.5).clamp(0., (n - 1) as f32);
        let weight = |d: f32| {
            let d = d.abs();
            if d <= 1. {
                1. - 2.25 * d * d + 1.25 * d * d * d
            } else {
                -0.75 * (d - 1.) * (2. - d) * (2. - d)
            }
        };
        let mut out = Vec::new();
        for j in 0..h * scale {
            let y = coord(j, h);
            for i in 0..w * scale {
                let x = coord(i, w);
                let mut acc = 0.;
                for yy in y as isize - 1..=y as isize + 2 {
                    let row = yy.clamp(0, h as isize - 1) as usize * w;
                    let mut line = 0.;
                    for xx in x as isize - 1..=x as isize + 2 {
                        let p = src[row + xx.clamp(0, w as isize - 1) as usize];
                        line += f32::from(p) * weight(x - xx as f32);
                    }
                    acc += line * weight(y - yy as f32);
                }
                out.push(acc.round().clamp(0., 255.) as u8);
            }
        }
        out
    }

    #[test]
    fn separable_expansion_matches_every_pixel_of_the_direct_product() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        for (w, h) in [(1, 1), (2, 13), (21, 3), (137, 84)] {
            let src: Vec<u8> = (0..w * h).map(|i| (i * 239 + i / 17 * 91) as u8).collect();
            for scale in [2, 4] {
                let out = cubic(&src, w, h, scale, &budget).unwrap();
                assert_eq!(out, reference(&src, w, h, scale));
            }
        }
    }

    #[test]
    fn deadline_during_expansion_cannot_publish_a_partial_frame() {
        struct Ticks(AtomicU64);
        impl MonotonicClock for Ticks {
            fn now_us(&self) -> u64 {
                self.0.fetch_add(1, Ordering::Relaxed)
            }
        }
        let pixels = [99; 64 * 48];
        for end in [1, 4, 20, 26] {
            let clock = Ticks(AtomicU64::new(0));
            let mut policy = BudgetPolicy::realtime_42ms();
            policy.deadline_us = end;
            let budget = BudgetTracker::new(&clock, policy);
            assert!(cubic(&pixels, 64, 48, 2, &budget).is_none());
        }
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        assert_eq!(
            cubic(&pixels, 64, 48, 2, &budget).unwrap(),
            vec![99; 128 * 96]
        );
    }
}
