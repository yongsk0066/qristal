//! Exact separable filters on the detector plane.
//!
//! Filter support moves monotonically over four input rows. Seven
//! horizontal Gaussian rows outlive the sharpened pixels they came from.
//! Keeping these rows instead of frame-sized intermediates changes no
//! interpolation phase, rounding, border or detector coordinate.
use super::{half_even, BudgetTracker};
use alloc::{vec, vec::Vec};

fn keys(i: usize, scale: f64) -> (usize, [i32; 4]) {
    let x = i as f64 / scale;
    let t = x - x.floor();
    if scale < 1. {
        // Integrate the linear interpolant over the projected detector pixel.
        // Within half to unit scale the footprint fits the same four taps.
        let half = 0.5 / scale;
        let cdf = |z: f64| {
            let q = 1. - z.abs().min(1.);
            if z < 0. {
                0.5 * q * q
            } else {
                1. - 0.5 * q * q
            }
        };
        let side = |u| ((cdf(u + half) - cdf(u - half)) * scale * 256.).round() as i32;
        // Round the three outer coefficients and put the residual on
        // the nearest tap. This preserves DC and reflection symmetry.
        let a = side(t + 1.);
        let d = side(t - 2.);
        let b = if t < 0.5 {
            256 - a - d - side(t - 1.)
        } else {
            side(t)
        };
        return (x as usize, [a, b, 256 - a - b - d, d]);
    }
    let l = (-0.75 * t * (1. - t) * (1. - t) * 256.).round() as i32;
    let r = (-0.75 * t * t * (1. - t) * 256.).round() as i32;
    let c = ((1. - 2.25 * t * t + 1.25 * t * t * t) * 256.).round() as i32;
    (x as usize, [l, c, 256 - l - c - r, r])
}

#[inline]
fn resample_horizontal(row: &mut [i32], src: &[u8], cols: &[(usize, [i32; 4])]) {
    for (pixel, &(x, [a, b, c, d])) in row.iter_mut().zip(cols) {
        let t = &src[x..x + 4];
        *pixel =
            i32::from(t[0]) * a + i32::from(t[1]) * b + i32::from(t[2]) * c + i32::from(t[3]) * d;
    }
}

#[inline]
fn resample_vertical(row: &mut [u8], lines: &[Vec<i32>; 4], top: usize, [a, b, c, d]: [i32; 4]) {
    let w = row.len();
    let [s0, s1, s2, s3] = [0, 1, 2, 3].map(|j| &lines[(j + top) % 4][..w]);
    for x in 0..w {
        row[x] =
            ((s0[x] * a + s1[x] * b + s2[x] * c + s3[x] * d + 32768) >> 16).clamp(0, 255) as u8;
    }
}

#[inline]
fn gaussian_horizontal(row: &[u8], dst: &mut [u16]) {
    for (out, s) in dst[3..row.len() - 3].iter_mut().zip(row.windows(7)) {
        *out = 2 * (u16::from(s[0]) + u16::from(s[6]))
            + 18 * (u16::from(s[1]) + u16::from(s[5]))
            + 62 * (u16::from(s[2]) + u16::from(s[4]))
            + 92 * u16::from(s[3]);
    }
}

#[inline]
fn unsharp(row: &mut [u8], lines: &[Vec<u16>; 7], top: usize) {
    let w = row.len();
    let [u, a, b, c, d, e, v] = [0, 1, 2, 3, 4, 5, 6].map(|j| &lines[(j + top) % 7][..w]);
    for x in 3..w - 3 {
        let blurred = 2 * (u32::from(u[x]) + u32::from(v[x]))
            + 18 * (u32::from(a[x]) + u32::from(e[x]))
            + 62 * (u32::from(b[x]) + u32::from(d[x]))
            + 92 * u32::from(c[x]);
        let twice = (5 * i32::from(row[x]) - 3 * ((blurred + 32768) >> 16) as i32).clamp(0, 510);
        row[x] = half_even(twice as u16);
    }
}

pub(super) fn detail(
    gray: &[u8],
    stride: usize,
    origin: [usize; 2],
    [w, h]: [usize; 2],
    scale: f64,
    budget: &BudgetTracker<'_>,
) -> Option<Vec<u8>> {
    let [x0, y0] = origin;
    let mut chip = vec![0; w * h];
    let mut smooth: [Vec<u16>; 7] = core::array::from_fn(|_| vec![0; w]);
    let mut rows: [Vec<i32>; 4] = core::array::from_fn(|_| vec![0; w]);
    let columns: Vec<_> = (0..w).map(|x| keys(x, scale)).collect();
    let mut next = 0;
    for j in 0..h {
        if j % 8 == 0 && !budget.has_time_budget() {
            return None;
        }
        let dst = &mut chip[j * w..][..w];
        if scale == 1. {
            dst.copy_from_slice(&gray[(y0 + j) * stride + x0..][..w]);
        } else {
            let (top, taps) = keys(j, scale);
            while next <= top + 3 {
                let src = &gray[(y0 + next - 1) * stride + x0 - 1..];
                resample_horizontal(&mut rows[next % 4], src, &columns);
                next += 1;
            }
            resample_vertical(dst, &rows, top, taps);
        }
        gaussian_horizontal(dst, &mut smooth[j % 7]);
        if j >= 6 {
            unsharp(&mut chip[(j - 3) * w..][..w], &smooth, j - 6);
        }
    }
    Some(chip)
}

pub(super) struct Contrast {
    pub blur: Vec<i16>,
    pub range: Vec<u16>,
    pub contrast: f32,
}

// The blur uses 1/16 luma units through both extrema passes. The
// threshold depends on the global range so retain one u16 per pixel
// until the last row has been observed.
pub(super) fn contrast(
    gray: &[u8],
    stride: usize,
    [x0, y0]: [usize; 2],
    [w, h]: [usize; 2],
    budget: &BudgetTracker<'_>,
) -> Option<Contrast> {
    let mut blur = vec![0; w * h];
    let mut range = vec![0; w * h];
    let mut horizontal: [Vec<u16>; 3] = core::array::from_fn(|_| vec![0; w]);
    let mut line = vec![0; w];
    let mut low: [Vec<u16>; 7] = core::array::from_fn(|_| vec![0; w]);
    let mut high: [Vec<u16>; 7] = core::array::from_fn(|_| vec![0; w]);
    let (mut lo, mut hi) = (u16::MAX, 0u16);
    for j in 0..=h {
        if j % 8 == 0 && !budget.has_time_budget() {
            return None;
        }
        if j < h {
            let src = &gray[(j + y0) * stride + x0 - 1..][..w + 2];
            for (out, p) in horizontal[j % 3].iter_mut().zip(src.windows(3)) {
                *out = u16::from(p[0]) + 2 * u16::from(p[1]) + u16::from(p[2]);
            }
        }
        if j == 0 {
            continue;
        }
        let y = j - 1;
        let [a, b, c] = [y.saturating_sub(1), y, j.min(h - 1)].map(|r| &horizontal[r % 3][..w]);
        let dst = &mut blur[y * w..][..w];
        for x in 0..w {
            let v = a[x] + 2 * b[x] + c[x];
            line[x] = v;
            dst[x] = v as i16;
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let mn = &mut low[y % 7][3..w - 3];
        let mx = &mut high[y % 7][3..w - 3];
        for ((out_l, out_h), window) in mn.iter_mut().zip(mx).zip(line.windows(7)) {
            let (mut l, mut u) = (window[0], window[0]);
            for &v in &window[1..] {
                l = l.min(v);
                u = u.max(v);
            }
            *out_l = l;
            *out_h = u;
        }
        // All seven rows participate in min/max, independently of order.
        if y >= 6 {
            let out = &mut range[(y - 3) * w..][..w];
            let [a, b, c, d, e, f, g] = low.each_ref().map(|line| &line[..w]);
            let [p, q, r, s, t, u, v] = high.each_ref().map(|line| &line[..w]);
            for x in 0..w {
                let lower = a[x]
                    .min(b[x])
                    .min(c[x])
                    .min(d[x])
                    .min(e[x])
                    .min(f[x])
                    .min(g[x]);
                let upper = p[x]
                    .max(q[x])
                    .max(r[x])
                    .max(s[x])
                    .max(t[x])
                    .max(u[x])
                    .max(v[x]);
                out[x] = upper - lower;
            }
        }
    }
    Some(Contrast {
        blur,
        range,
        contrast: (f32::from(hi - lo) / 16.).max(1.),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_hal::{BudgetPolicy, FixedClock};

    fn pixels(stride: usize, height: usize, seed: u32) -> Vec<u8> {
        let mut next = seed;
        (0..height * stride)
            .map(|i| {
                next = next.wrapping_mul(1664525).wrapping_add(1013904223);
                if seed == 0 {
                    71
                } else if seed == 1 {
                    u8::from(i % 2 == 0) * 255
                } else {
                    (next >> 24) as u8
                }
            })
            .collect()
    }

    // Direct 4x4 and 7x7 products, with separate immutable input planes.
    fn reference(
        gray: &[u8],
        stride: usize,
        [x0, y0]: [usize; 2],
        [w, h]: [usize; 2],
        scale: f64,
    ) -> Vec<u8> {
        let mut cubic = vec![0; w * h];
        for j in 0..h {
            for i in 0..w {
                let (x, k) = keys(i, scale);
                let (y, l) = keys(j, scale);
                let mut s = 0;
                for (b, r) in l.iter().enumerate() {
                    for (a, q) in k.iter().enumerate() {
                        s += r * q * i32::from(gray[(y0 + y + b - 1) * stride + x0 + x + a - 1]);
                    }
                }
                cubic[j * w + i] = ((s + 32768) >> 16).clamp(0, 255) as u8;
            }
        }
        let kernel = [2, 18, 62, 92, 62, 18, 2];
        let mut out = cubic.clone();
        for j in 3..h - 3 {
            for i in 3..w - 3 {
                let mut s = 0;
                for (b, r) in kernel.iter().enumerate() {
                    for (a, q) in kernel.iter().enumerate() {
                        s += r * q * i32::from(cubic[(j + b - 3) * w + i + a - 3]);
                    }
                }
                let smooth = (s + 32768) >> 16;
                let unmasked = 2.5 * f64::from(cubic[j * w + i]) - 1.5 * f64::from(smooth);
                out[j * w + i] = unmasked.round_ties_even().clamp(0., 255.) as u8;
            }
        }
        out
    }

    #[test]
    fn reduced_grid_preserves_dc_phase_and_reflection() {
        assert_eq!(keys(3, 0.5), (6, [64, 128, 64, 0]));
        for k in 4..8 {
            let scale = k as f64 / 8.;
            for i in 0..=k {
                let (origin, weights) = keys(i, scale);
                assert_eq!(origin, 8 * i / k);
                assert_eq!(weights.iter().sum::<i32>(), 256);
                assert!(weights.iter().all(|&w| w >= 0));
                let [l, c, r, d] = weights;
                if (8 * i) % k == 0 {
                    assert_eq!(l, r);
                    assert_eq!(d, 0);
                } else {
                    assert_eq!(keys(k - i, scale).1, [d, r, c, l]);
                }
                let center = origin as f64 + (r + 2 * d - l) as f64 / 256.;
                assert!((center - i as f64 / scale).abs() < 1. / 256.);
            }
        }
    }

    #[test]
    fn every_eighth_pitch_matches_direct_images_including_halos() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        for seed in [0, 1, 127] {
            let (w, h) = (35, 26);
            let stride = w + 24;
            let g = pixels(stride, h + 3, seed);
            for eighth in 4..=16 {
                let f = eighth as f64 / 8.;
                let shape = [w * eighth / 8, h * eighth / 8];
                let expected = reference(&g, stride, [1, 1], shape, f);
                assert_eq!(
                    detail(&g, stride, [1, 1], shape, f, &budget).unwrap(),
                    expected
                );
            }
        }
    }

    #[test]
    fn three_and_seven_row_buffers_match_direct_roi_with_vertical_clamping() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        for (w, h) in [(24, 24), (31, 35), (99, 59)] {
            let stride = w + 17;
            for seed in [0, 1, 3523] {
                let g = pixels(stride, h + 4, seed);
                let c = contrast(&g, stride, [3, 2], [w, h], &budget).unwrap();
                let mut dark = 255f32;
                let mut light = 0f32;
                for j in 0..h {
                    for i in 0..w {
                        let mut value = 0u16;
                        for (b, r) in [1u16, 2, 1].iter().enumerate() {
                            for (a, q) in [1u16, 2, 1].iter().enumerate() {
                                let y = (j + b).saturating_sub(1).min(h - 1);
                                value += r * q * u16::from(g[(y + 2) * stride + i + a + 2]);
                            }
                        }
                        let luma = f32::from(value) / 16.;
                        assert_eq!(f32::from(c.blur[j * w + i]) / 16., luma);
                        dark = dark.min(luma);
                        light = light.max(luma);
                    }
                }
                assert_eq!(c.contrast, (light - dark).max(1.));
                for j in 3..h - 3 {
                    for i in 3..w - 3 {
                        let (mut lo, mut hi) = (255f32, 0f32);
                        for y in j - 3..=j + 3 {
                            for x in i - 3..=i + 3 {
                                let v = f32::from(c.blur[y * w + x]) / 16.;
                                lo = lo.min(v);
                                hi = hi.max(v);
                            }
                        }
                        assert_eq!(c.range[j * w + i], ((hi - lo) * 16.) as u16);
                    }
                }
            }
        }
    }

    #[test]
    fn interrupted_octave_cannot_be_an_observation() {
        let budget = BudgetTracker::new(
            &FixedClock(0),
            BudgetPolicy {
                deadline_us: 0,
                max_hypothesis_evaluations: 1,
            },
        );
        let gray = pixels(51, 40, 7);
        assert!(contrast(&gray, 51, [3, 2], [31, 28], &budget).is_none());
        assert!(detail(&gray, 51, [3, 2], [47, 48], 1.75, &budget).is_none());
    }
}
