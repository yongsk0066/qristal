//! One-sided exposure. A smooth veil contracts distance to one sensor
//! rail: D = |Y-C| = |A-C| tau(x). Within a homogeneous module, both
//! D and its spatial derivative scale by the same albedo distance.
//! A completely clipped disk carries no sign.

use super::{BudgetTracker, SoftGrid};
use alloc::{vec, vec::Vec};

pub(super) struct Field {
    pub soft: SoftGrid,
    pub costs: Vec<u8>,
    pub variance: f32,
    pub energy: Vec<f32>,
    pub threshold: Vec<f32>,
}

#[derive(Clone, Copy)]
pub(super) struct Rail {
    pub dark: bool,
    pub scale: f32,
}

impl Rail {
    const MIN_RANGE: f32 = 32.;

    fn quantile(n: usize) -> usize {
        n * 92 / 100
    }

    fn polarity(n: usize, dark: usize, light: usize) -> Option<bool> {
        let peak = dark.max(light);
        (peak * 64 >= n && dark.min(light) * 4 < peak).then_some(dark > light)
    }

    pub(super) fn detect(sorted: &[f32]) -> Option<Self> {
        let n = sorted.len();
        if n == 0 || !sorted[0].is_finite() || !sorted[n - 1].is_finite() {
            return None;
        }
        let a = sorted.partition_point(|&l| l <= 0.5);
        let b = n - sorted.partition_point(|&l| l < 254.5);
        let dark = Self::polarity(n, a, b)?;
        let q = Self::quantile(n);
        let scale = if dark {
            sorted[q]
        } else {
            255. - sorted[n - 1 - q]
        };
        (scale >= Self::MIN_RANGE).then_some(Self { dark, scale })
    }

    /// The order uses only the side of the clipped range. For the q-th
    /// smallest distance to a rail (zero based), d[q] >= t iff at most q
    /// distances are strictly below t. This exactly preserves quantile ties
    /// without allocating or sorting a second copy of the measured chart.
    #[cfg(feature = "observation-policy")]
    pub(super) fn order_side(raw: &[f32]) -> Option<bool> {
        let (mut a, mut b, mut below, mut above) = (0usize, 0usize, 0usize, 0usize);
        let mut invalid = false;
        for &l in raw {
            // Interpolation may overshoot 255 by a few ulps. A missing tap
            // is negative. Reject it and nonfinite inputs before ranking.
            invalid |= !(0.0..255.5).contains(&l);
            a += usize::from(l <= 0.5);
            b += usize::from(l >= 254.5);
            below += usize::from(l < Self::MIN_RANGE);
            above += usize::from(255. - l < Self::MIN_RANGE);
        }
        let dark = Self::polarity(raw.len(), a, b)?;
        let narrow = if dark { below } else { above };
        (!invalid && narrow <= Self::quantile(raw.len())).then_some(dark)
    }

    pub(super) fn estimate(
        self,
        n: usize,
        raw: &[f32],
        phases: &[[f32; 9]],
        radius: f64,
        budget: &BudgetTracker<'_>,
    ) -> Option<Field> {
        let count = n.checked_mul(n)?;
        if n == 0
            || count != raw.len()
            || count != phases.len()
            || !radius.is_finite()
            || radius <= 0.0
        {
            return None;
        }
        // Squared second differences along the two axes. A submodule
        // edge crossing violates local affineness, so a large first
        // derivative alone must not be taken as evidence of ink.
        let mut curvature = Vec::with_capacity(count);
        for (i, p) in phases.iter().enumerate() {
            if i % 512 == 0 && !budget.has_time_budget() {
                return None;
            }
            let a =
                (p[0] + p[2] - 2. * p[1] + p[3] + p[5] - 2. * p[4] + p[6] + p[8] - 2. * p[7]) / 3.;
            let b =
                (p[0] + p[6] - 2. * p[3] + p[1] + p[7] - 2. * p[4] + p[2] + p[8] - 2. * p[5]) / 3.;
            curvature.push(a * a + b * b);
        }
        let mut sorted = curvature.clone();
        // Isotropic Gaussian reference only. Under that model the
        // median squared norm is 2 ln(2) times the component variance.
        let sigma2 = (*sorted.select_nth_unstable_by(count / 2, f32::total_cmp).1
            / (2. * core::f32::consts::LN_2))
            .max(1.);
        let mut response = Vec::with_capacity(count);
        let mut confidence = Vec::with_capacity(count);
        let mut threshold = Vec::with_capacity(count);
        let mut signs = vec![0.; count];
        let mut costs = vec![1; count];
        let inv = 1. / (6. * radius as f32);
        for (i, (&x, p)) in raw.iter().zip(phases).enumerate() {
            if i % 512 == 0 && !budget.has_time_budget() {
                return None;
            }
            let dx = ((p[2] - p[0]) + (p[5] - p[3]) + (p[8] - p[6])) * inv;
            let dy = ((p[6] - p[0]) + (p[7] - p[1]) + (p[8] - p[2])) * inv;
            let d = if self.dark { x } else { 255. - x };
            let k = curvature[i] / (9. * sigma2);
            let norm = (dx * dx + dy * dy) / (1. + k * k);
            // Transport scale of two modules, as in the local envelope below.
            response.push((d * d + 4. * norm).sqrt());
            confidence.push(if d <= self.scale / 255. {
                0.
            } else {
                d + norm.sqrt()
            });
        }
        for (i, &z) in response.iter().enumerate() {
            if i % 256 == 0 && !budget.has_time_budget() {
                return None;
            }
            let u = i % n;
            let v = i / n;
            let mut level = 0.375 * self.scale;
            for r in v.saturating_sub(2)..=(v + 2).min(n - 1) {
                for &x in &response[r * n + u.saturating_sub(2)..=r * n + (u + 2).min(n - 1)] {
                    level = level.max(x)
                }
            }
            threshold.push(level / 3.);
            let d = z - level / 3.;
            let val = d.clamp(-confidence[i], confidence[i]) / self.scale;
            signs[i] = (val * (if self.dark { 14. } else { -14. })).clamp(-12., 12.);
            costs[i] = (1. + 512. * val.abs()).min(254.) as u8;
        }
        Some(Field {
            soft: SoftGrid::new(n, signs)?,
            costs,
            variance: sigma2,
            energy: response,
            threshold,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_codec::{
        decode_punctured_grid_with_budget, encode_bytes, EcLevel, EncodeOptions, Version,
    };
    use qristal_hal::{BudgetPolicy, FixedClock};

    #[test]
    #[cfg(feature = "observation-policy")]
    fn ordered_side_matches_sorted_quantile_including_ties() {
        let reference = |x: &[f32]| {
            if x.iter().any(|v| !(0.0..255.5).contains(v)) {
                return None;
            }
            let mut sorted = x.to_vec();
            sorted.sort_unstable_by(f32::total_cmp);
            Rail::detect(&sorted).map(|p| p.dark)
        };
        let check = |x: &[f32]| assert_eq!(Rail::order_side(x), reference(x));
        check(&[]);
        for n in [1, 2, 3, 12, 63, 64, 65, 441, 625, 3_249] {
            let mut raw = vec![0.; n];
            let q = n * 92 / 100;
            for i in q.saturating_sub(1)..=(q + 1).min(n - 1) {
                for value in [31.999, 32., 32.001] {
                    raw.fill(0.);
                    raw[i..].fill(value);
                    check(&raw);
                    for x in &mut raw {
                        *x = 255. - *x;
                    }
                    check(&raw);
                }
            }
            for v in [-1., f32::NAN, f32::INFINITY, 255.00003, 255.5] {
                raw.fill(255.);
                raw[0] = v;
                check(&raw);
            }
        }
        // Both cutoff ratios and their boundary cases, with real ties.
        for n in [64, 65, 127, 137] {
            let mut raw = vec![128.; n];
            for black in 0..=12 {
                for white in 0..=12 {
                    raw.fill(128.);
                    raw[..black].fill(0.5);
                    raw[n - white..].fill(254.5);
                    check(&raw);
                }
            }
        }
    }

    #[test]
    fn reversing_the_sensor_swaps_signs_but_cannot_reveal_clipped_bits() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let n = 21;
        let mut p = vec![[40.; 9]; n * n];
        for row in p.iter_mut().step_by(2) {
            *row = [220.; 9]
        }
        for row in &mut p[40..53] {
            *row = [255.; 9]
        }
        p[108] = [240., 235., 230., 240., 235., 230., 240., 235., 230.];
        // A single tap at an edge is not an affine gradient.
        p[200][0] = 30.;
        let read = |p: &[[f32; 9]]| {
            let y = p
                .iter()
                .map(|v| v.iter().copied().sum::<f32>() / 9.)
                .collect::<Vec<_>>();
            let mut q = y.clone();
            q.sort_unstable_by(f32::total_cmp);
            let r = Rail::detect(&q).unwrap();
            r.estimate(n, &y, p, 0.31, &budget).unwrap()
        };
        let a = read(&p);
        let b = read(
            &p.iter()
                .map(|row| row.map(|x| 255. - x))
                .collect::<Vec<_>>(),
        );
        assert!(a
            .soft
            .llr
            .iter()
            .zip(&b.soft.llr)
            .all(|(u, v)| (*u + *v).abs() < 1e-4));
        assert_eq!(a.costs, b.costs);
        assert!(a.soft.llr[40..53].iter().all(|x| *x == 0.));
        assert!(a.energy[108] > 30.);
        assert!(a.soft.llr[200] > 0.);
        assert!(Rail::detect(&[20.; 16]).is_none());
        assert!(Rail::detect(&[0., 0., 255., 255.]).is_none());
        assert!(Rail::detect(&[]).is_none());
    }

    #[test]
    fn smooth_transmission_and_censored_plateau_share_the_same_binary_verifier() {
        for (v, ec) in [(3, EcLevel::M), (5, EcLevel::Q), (7, EcLevel::H)] {
            for mask in [0, 3, 7] {
                let q = encode_bytes(
                    b"exposure",
                    EncodeOptions {
                        version: Some(Version(v)),
                        ec_level: ec,
                        mask: Some(mask),
                        emit_utf8_eci: false,
                    },
                )
                .unwrap();
                let n = q.size;
                let mut y = Vec::new();
                let mut taps = Vec::new();
                for (i, &bit) in q.modules.iter().enumerate() {
                    let p = core::array::from_fn::<f32, 9, _>(|j| {
                        let x = (i % n) as f32 + ((j % 3) as f32 - 1.) * 0.31 - 0.56 * n as f32;
                        let y = (i / n) as f32 + ((j / 3) as f32 - 1.) * 0.31 - 0.51 * n as f32;
                        let tau = (((x * x + y * y).sqrt() - 0.115 * n as f32) / 6.).clamp(0., 1.);
                        255. - tau * if bit == 0 { 29. } else { 221. }
                    });
                    y.push(p.iter().copied().sum::<f32>() / 9.);
                    taps.push(p);
                }
                let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
                let mut qtile = y.clone();
                qtile.sort_unstable_by(f32::total_cmp);
                let f = Rail::detect(&qtile)
                    .unwrap()
                    .estimate(n, &y, &taps, 0.31, &budget)
                    .unwrap();
                let (r, _) = decode_punctured_grid_with_budget(&f.soft, &f.costs, &budget).unwrap();
                assert_eq!(r.payload.raw_bytes, b"exposure");
                assert!(!r.filled.is_empty());
                for (k, value) in r.filled {
                    assert_eq!(f.soft.llr[k as usize], 0.);
                    assert_eq!(value, q.modules[k as usize] != 0);
                }
            }
        }
    }
}

#[cfg(all(test, feature = "observation-policy"))]
mod order_tests {
    use super::Rail;
    use alloc::vec;

    #[test]
    fn counted_side_matches_the_sorted_quantile_including_ties() {
        // Exercise both 1/64 occupancy and 92% range boundaries in each
        // polarity. Do not infer the second polarity by negating the first:
        // the actual f32 complement may round.
        for n in [1usize, 63, 64, 65, 441, 841, 3249] {
            let cut = n * 92 / 100;
            for clipped in [0, n / 64, n.div_ceil(64), n / 3] {
                for below in [cut.saturating_sub(1), cut, cut + 1] {
                    for edge in [0.5, 32.0, 31.999998, 32.000004] {
                        let mut raw = vec![128.; n];
                        raw[..below].fill(edge);
                        raw[..clipped].fill(0.);
                        for flip in [false, true] {
                            if flip {
                                for y in &mut raw {
                                    *y = 255. - *y;
                                }
                            }
                            raw.rotate_left(n / 2);
                            let mut sorted = raw.clone();
                            sorted.sort_unstable_by(f32::total_cmp);
                            assert_eq!(
                                Rail::order_side(&raw),
                                Rail::detect(&sorted).map(|r| r.dark)
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_or_unavailable_taps_cannot_open_an_order() {
        assert_eq!(Rail::order_side(&[]), None);
        let mut samples = [128.; 64];
        samples[..4].fill(0.);
        for y in [-1., f32::NAN, f32::INFINITY, 255.5] {
            samples[8] = y;
            assert_eq!(Rail::order_side(&samples), None);
        }
    }
}
