//! Conditional optical models for the same nine measured taps. Local endpoints are
//! appropriate for smoothly varying exposure. A covering material instead
//! hides one polarity and can give a very strong, wrong sign. Rank that
//! uncertainty by a local residual field before any parity computation.
//! These are sensor scores, not calibrated log posterior probabilities.

mod rail;
mod visibility;

/// Rank candidate erasures on one already measured chart, before inspecting
/// parity. Use the same one-sided clipping test as the nine-tap profile.
/// A single luma has no spatial derivatives, so this order expresses only
/// distance to the detected rail. It never chooses or edits an optical sign.
#[cfg(feature = "observation-policy")]
pub(crate) fn rail_order(raw: &[f32], grid: &SoftGrid) -> Option<(bool, Vec<u8>)> {
    if raw.len() != grid.llr.len() {
        return None;
    }
    let dark = rail::Rail::order_side(raw)?;
    // Sampled intensities have fractional precision. A tier is 1/4 of a
    // Gray8 unit. Leave all ties intact. Cost 255 is outside the order.
    let costs = raw
        .iter()
        .zip(&grid.llr)
        .map(|(&y, &l)| {
            let d = if dark { y } else { (255. - y).max(0.) };
            if l == 0. || (l < 0.) != dark {
                255
            } else {
                1u8.saturating_add((4. * d + 0.5) as u8)
            }
        })
        .collect::<Vec<_>>();
    costs.iter().any(|&c| c < 255).then_some((dark, costs))
}
use super::{aperture, fit, median, ApertureEvidence, BudgetTracker, RectifiedGeom, Row, SoftGrid};
use crate::llr_sampler::RectifiedOutcome;
use alloc::{boxed::Box, vec, vec::Vec};
use qristal_codec::{
    decode_anchored_grid_with_budget, decode_soft_grid_with_budget, probe_format_plausibility,
    ModuleOpticalContext,
};
use qristal_trace::LocalResponse;

fn window(i: usize, n: usize) -> impl Iterator<Item = usize> {
    let (r, c) = (i / n, i % n);
    let (start, end) = (c.saturating_sub(1), (c + 1).min(n - 1));
    (r.saturating_sub(1)..=(r + 1).min(n - 1))
        .flat_map(move |y| (start..=end).map(move |x| y * n + x))
}

#[derive(Clone, Copy)]
enum Profile {
    Local,
    Smooth,
}

#[derive(Clone, Copy)]
enum Channel {
    Diffuse(Profile),
    Visibility { dark: bool },
    Rail(rail::Rail),
}

fn estimate(
    n: usize,
    raw: &[f32],
    levels: [f32; 2],
    profile: Profile,
    budget: &BudgetTracker<'_>,
) -> Option<(SoftGrid, Vec<u8>, Vec<f32>)> {
    let [lo, hi] = levels;
    let range = hi - lo;
    let mut signs = vec![0.; raw.len()];
    let mut costs = vec![u8::MAX; raw.len()];
    let mut residual = Vec::new();
    match profile {
        Profile::Smooth => {
            // A transposed, normalized Pascal row on each axis.
            // The DC estimate is preserved in the winning receipt.
            let smooth = |data: &[f32]| -> Option<Vec<f32>> {
                let mut out = vec![0.; n * n];
                let k = [
                    1., 12., 66., 220., 495., 792., 924., 792., 495., 220., 66., 12., 1.,
                ];
                for y in 0..n {
                    if y % 8 == 0 && !budget.has_time_budget() {
                        return None;
                    }
                    for x in 0..n {
                        let mut total = 0.;
                        for (j, z) in k.iter().copied().enumerate() {
                            let col = x + j;
                            if col >= 6 && col < n + 6 {
                                out[x * n + y] += z * data[y * n + col - 6];
                                total += z;
                            }
                        }
                        out[x * n + y] /= total;
                    }
                }
                Some(out)
            };
            residual = smooth(&smooth(raw)?)?;
            for (i, &x) in raw.iter().enumerate() {
                let d = x - residual[i];
                signs[i] = (d * (14. / range)).clamp(-9., 9.);
                costs[i] = (1. + d.abs() * (400. / range)).min(254.) as u8;
            }
        }
        Profile::Local => {
            for (i, &y) in raw.iter().enumerate() {
                if i % 512 == 0 && !budget.has_time_budget() {
                    return None;
                }
                let mut a = y;
                let mut b = y;
                for j in window(i, n) {
                    a = a.min(raw[j]);
                    b = b.max(raw[j]);
                }
                let d = y - 0.5 * (a + b);
                // Equal values under saturation provide no sign.
                if d.abs() >= 0.025 {
                    signs[i] = (d / (range * 0.065).max(1.)).clamp(-12., 12.);
                }
                costs[i] = (1. + d.abs() * (850. / range)).min(254.) as u8;
            }
        }
    }
    Some((SoftGrid::new(n, signs)?, costs, residual))
}

pub(crate) fn observe(
    read: impl Fn([f64; 2]) -> Option<f32> + Copy,
    geom: RectifiedGeom,
    budget: &BudgetTracker<'_>,
) -> Option<RectifiedOutcome> {
    let n = geom.qr_size;
    let count = n.checked_mul(n)?;
    qristal_codec::Version::from_matrix_size(n)?;
    if !budget.can_afford_us(500 + (count * 2 / 3) as u64) {
        return None;
    }
    let time = budget.elapsed_us();
    let mut receipt = ApertureEvidence {
        radius: 0.31 * geom.module_pitch,
        centers: Vec::with_capacity(count),
        luma: Vec::with_capacity(count),
        ..ApertureEvidence::default()
    };
    let mut phases = Vec::with_capacity(count);
    aperture(read, geom, None, &mut receipt, Some(&mut phases), budget)?;
    if receipt.luma.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut levels = receipt.luma.clone();
    levels.sort_unstable_by(f32::total_cmp);
    let [lo, hi] = [levels[count * 15 / 100], levels[count * 85 / 100]];
    if hi - lo < 4. {
        return None;
    }
    let dark = levels[count / 2] < (lo + hi) * 0.5;
    receipt.sampling_us = budget.elapsed_us().saturating_sub(time);
    // Detector gates and the primary order depend only on sensor data.
    // Only a completed negative scan can request the second footprint.
    let channels = (hi - lo < 48.)
        .then_some(Channel::Diffuse(Profile::Smooth))
        .into_iter()
        .chain((hi - lo >= 10.).then_some(Channel::Diffuse(Profile::Local)))
        .chain((hi - lo >= 10.).then_some(Channel::Visibility { dark }))
        .chain(rail::Rail::detect(&levels).map(Channel::Rail));
    for channel in channels {
        if !budget.can_afford_us(350 + (count / 4) as u64) {
            return None;
        }
        let start = budget.elapsed_us();
        let mut field = None;
        let mut visibility = None;
        let estimate = match channel {
            Channel::Diffuse(p) => estimate(n, &receipt.luma, [lo, hi], p, budget),
            Channel::Visibility { dark } => {
                visibility::measure(n, &receipt.luma, &phases, [lo, hi], dark, budget).map(
                    |measured| {
                        visibility = Some(measured.field);
                        (measured.grid, measured.costs, measured.residual)
                    },
                )
            }
            Channel::Rail(r) => r
                .estimate(
                    n,
                    &receipt.luma,
                    &phases,
                    receipt.radius / geom.module_pitch,
                    budget,
                )
                .map(|f| {
                    field = Some((r.scale, f.variance, f.energy, f.threshold));
                    (f.soft, f.costs, Vec::new())
                }),
        };
        let Some((mut soft, mut costs, residual)) = estimate else {
            receipt.regression_us += budget.elapsed_us().saturating_sub(start);
            continue;
        };
        let (m, t) = soft.structure_match_ratio(0.2);
        let plausible = t != 0 && m * 100 >= t * 85 && probe_format_plausibility(&soft);
        receipt.regression_us += budget.elapsed_us().saturating_sub(start);
        if !plausible {
            continue;
        }
        let verifying = budget.elapsed_us();
        let sampling_us = receipt.sampling_us;
        let mut format = None;
        let direct = if matches!(channel, Channel::Diffuse(Profile::Local | Profile::Smooth)) {
            let ctx = ModuleOpticalContext::with_ledger(&soft, Some(budget.verification_ledger()))
                .bounded_only();
            decode_soft_grid_with_budget(&ctx, false, Some(budget))
        } else {
            None
        };
        let payload = direct.or_else(|| {
            let (ordered, h) = match channel {
                Channel::Visibility { .. } => visibility?.verify(
                    read,
                    &mut receipt,
                    &mut phases,
                    &mut soft,
                    &mut costs,
                    budget,
                ),
                Channel::Rail(_) => {
                    qristal_codec::decode_punctured_grid_with_budget(&soft, &costs, budget)
                }
                Channel::Diffuse(_) => decode_anchored_grid_with_budget(&soft, &costs, budget),
            }?;
            if let Some((scale, variance, energy, threshold)) = field {
                receipt.rail = Some(Box::new(qristal_trace::RailEvidence {
                    taps: core::mem::take(&mut phases),
                    scale,
                    variance,
                    energy,
                    threshold,
                    anchor: h.masked_word,
                    erased: h.erased,
                }));
            }
            format = Some((h.distances, h.reserve_bits));
            receipt.costs = costs;
            receipt.thresholds = ordered.thresholds;
            receipt.admitted = ordered.admitted;
            receipt.changed = ordered.changed;
            receipt.filled = ordered.filled;
            Some(ordered.payload)
        });
        receipt.verification_us += budget
            .elapsed_us()
            .saturating_sub(verifying)
            .saturating_sub(receipt.sampling_us - sampling_us);
        if payload.is_none() {
            continue;
        }
        let model = match channel {
            Channel::Diffuse(Profile::Local) => "local-envelope",
            Channel::Diffuse(Profile::Smooth) => "local-mean",
            Channel::Visibility { dark: true } => "dark-screen",
            Channel::Visibility { dark: false } => "light-screen",
            Channel::Rail(r) => {
                if r.dark {
                    "dark-rail"
                } else {
                    "light-rail"
                }
            }
        };
        receipt.response = Some(LocalResponse {
            model,
            levels: [lo, hi],
            tails: Vec::new(),
            residual,
            format,
        });
        return budget.has_time_budget().then_some(RectifiedOutcome {
            soft,
            payload,
            struct_matches: m,
            struct_max: t,
            aperture: Some(Box::new(receipt)),
        });
    }
    if !budget.can_afford_us(600 + (count * 2) as u64) {
        return None;
    }
    let start = budget.elapsed_us();
    let (model, result) =
        crate::deconv_psf::spread::invert(n, phases, receipt.radius / geom.module_pitch, budget)?;
    let soft = SoftGrid::new(
        n,
        result
            .restored
            .iter()
            .map(|x| (5.0 * x).clamp(-8., 8.))
            .collect(),
    )?;
    let (m, t) = soft.structure_match_ratio(0.2);
    let h = probe_format_plausibility(&soft);

    if t == 0 || m * 100 < t * 93 || !h {
        return None;
    }
    receipt.regression_us += budget.elapsed_us().saturating_sub(start);
    let verifying = budget.elapsed_us();
    let ctx =
        ModuleOpticalContext::with_ledger(&soft, Some(budget.verification_ledger())).bounded_only();
    let payload = decode_soft_grid_with_budget(&ctx, false, Some(budget))?;
    receipt.verification_us += budget.elapsed_us().saturating_sub(verifying);
    receipt.transfer = Some(Box::new(result));
    receipt.response = Some(LocalResponse {
        model,
        levels: [lo, hi],
        tails: Vec::new(),
        residual: Vec::new(),
        format: None,
    });
    budget.has_time_budget().then_some(RectifiedOutcome {
        soft,
        payload: Some(payload),
        struct_matches: m,
        struct_max: t,
        aperture: Some(Box::new(receipt)),
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use qristal_codec::{
        encode_bytes, tables::zigzag_data_coords, EcLevel, EncodeOptions, Version,
    };
    use qristal_hal::{BudgetPolicy, FixedClock};

    #[test]
    fn one_sided_censor_retains_endpoint_symmetry_and_preserves_an_unresolved_plateau() {
        let n = 21;
        let levels = [30., 220.];
        let mut raw = (0..n * n)
            .map(|i| if i % 2 == 0 { 30. } else { 220. })
            .collect::<Vec<_>>();
        let mut taps = raw.iter().map(|&x| [x; 9]).collect::<Vec<_>>();
        let b = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        raw[110] = 71.;
        raw[112] = 71.;
        taps[110][..2].fill(220.);
        taps[112].fill(71.);
        let a = visibility::measure(n, &raw, &taps, levels, true, &b)
            .unwrap()
            .grid;
        assert!(a.llr[110] > 0. && a.llr[112] < 0.);
        let other = raw.iter().map(|&x| 250. - x).collect::<Vec<_>>();
        let reflected = taps.iter().map(|t| t.map(|x| 250. - x)).collect::<Vec<_>>();
        let c = visibility::measure(n, &other, &reflected, levels, false, &b)
            .unwrap()
            .grid;
        assert!(a.llr.iter().zip(&c.llr).all(|(&x, &y)| x == -y));
        for i in window(222, n) {
            raw[i] = 255.;
        }
        let (d, _, _) = estimate(n, &raw, levels, Profile::Local, &b).unwrap();
        assert_eq!(d.llr[222], 0.);
    }
    #[test]
    fn severe_local_gain_and_tinted_cover_use_the_measured_grid() {
        let version = Version(3);
        let n = version.matrix_size();
        let geom = RectifiedGeom {
            qr_size: n,
            module_pitch: 10.,
            content_offset: 20.,
            output_size: (n + 4) * 10,
        };
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        let opts = EncodeOptions {
            version: Some(version),
            ec_level: EcLevel::M,
            mask: Some(2),
            emit_utf8_eci: false,
        };
        let qr = encode_bytes(b"view", opts).unwrap();
        let base = qr
            .modules
            .iter()
            .map(|&x| if x == 0 { 220f32 } else { 30. })
            .collect::<Vec<_>>();
        for cover in [false, true] {
            let mut z = base.clone();
            if cover {
                let mut affected = 0usize;
                for chunk in zigzag_data_coords(version).chunks_exact(8) {
                    if let Some(i) = chunk
                        .iter()
                        .map(|&(r, c)| usize::from(r) * n + usize::from(c))
                        .find(|&i| qr.modules[i] == 0)
                    {
                        z[i] = 60.;
                        affected += 1;
                    }
                    if affected == 50 {
                        break;
                    }
                }
            } else {
                for (i, y) in z.iter_mut().enumerate() {
                    let x = (i % n) as f32 / n as f32;
                    *y *= 0.22 + 0.78 * x * x;
                }
            }
            let read = |[x, y]: [f64; 2]| {
                z.get(((y - 20.) / 10.) as usize * n + ((x - 20.) / 10.) as usize)
                    .copied()
            };
            let out = observe(read, geom, &budget).unwrap();
            let evidence = out.aperture.unwrap();
            assert_eq!(out.payload.unwrap().raw_bytes, b"view");
            assert!(evidence
                .luma
                .iter()
                .zip(&z)
                .all(|(a, b)| (a - b).abs() < 1e-4));
            assert_eq!(evidence.centers.len(), n * n);
            let response = evidence.response.unwrap();
            if cover {
                assert_eq!(response.model, "dark-screen");
                let visible = evidence.visibility.unwrap();
                assert_eq!(visible.taps.len(), n * n);
                assert_eq!(visible.support.len(), n * n);
                assert_eq!(visible.discrepancy.len(), n * n);
                assert_eq!(evidence.changed.len(), 50);
                assert_eq!(response.format, Some(([0, 0], 1)));
            } else {
                assert_eq!(response.model, "local-envelope");
            }
        }
        assert!(observe(|_| Some(230.), geom, &budget).is_none());
        assert!(observe(|_| Some(f32::NAN), geom, &budget).is_none());
        assert!(observe(|_| None, geom, &budget).is_none());
    }
}
