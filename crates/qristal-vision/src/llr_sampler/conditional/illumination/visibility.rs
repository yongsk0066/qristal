//! Visibility at a one-sided occlusion. Fit the dominating endpoint
//! preferentially where the opposite endpoint also remains visible.
//! Derive an order of uncertainty at the tap scale. A new measurement
//! footprint is allowed only after the primary scan was excluded.
use super::{fit, median, ApertureEvidence, BudgetTracker, Row, SoftGrid};
use alloc::boxed::Box;
use alloc::{vec, vec::Vec};
use qristal_codec::{
    decode_reobserved_grid_with_budget, FormatSupport, OrderedRead, Remeasurement,
};
use qristal_trace::{
    ObservationExchange, OuterSample, OutsideChange, PrefixConflict, VisibilityEvidence,
};

/// Fit the same global quadratic terms as the diffuse model. Local hats
/// would also explain away the very occlusion we are trying to localize.
fn residuals(
    raw: &[f32],
    n: usize,
    sign: f32,
    mid: f32,
    visible: &[u8],
    budget: &BudgetTracker<'_>,
) -> Option<Vec<f32>> {
    let field = SoftGrid::new(n, raw.iter().map(|&y| sign * (y - mid)).collect())?;
    let mut dev: Vec<_> = field
        .llr
        .iter()
        .copied()
        .filter(|&x| x > 0.)
        .map(f64::from)
        .collect();
    if dev.len() < 2 * super::super::GLOBAL {
        return None;
    }
    let level = median(&mut dev);
    let mut rows = field
        .llr
        .iter()
        .enumerate()
        .filter(|(_, x)| **x > 0.)
        .map(|(i, x)| {
            let mut row = Row::new(&field, i, f64::from(*x) - level);
            row.length = super::super::GLOBAL;
            row.error = row.y;
            row
        })
        .collect::<Vec<_>>();
    let supported = |i: usize| visible[i] > 0;
    if rows.iter().filter(|r| supported(r.module)).count() < 2 * super::super::GLOBAL {
        return None;
    }
    for _ in 0..4 {
        dev.clear();
        dev.extend(
            rows.iter()
                .filter(|r| supported(r.module))
                .map(|r| r.error.abs()),
        );
        let scale = median(&mut dev).max(1.);
        for row in &mut rows {
            let z = row.error / (2.5 * scale);
            row.weight = (1. + z.powi(4)).powi(-2) * f64::from(visible[row.module]);
        }
        let beta = fit(&rows, budget)?;
        for row in &mut rows {
            row.error = row.y;
            for i in 0..row.length {
                row.error -= row.x[i] * beta[row.column[i] as usize];
            }
        }
    }
    let mut out = vec![0.; raw.len()];
    for row in rows {
        out[row.module] = row.error as f32;
    }
    out.iter().all(|x| x.is_finite()).then_some(out)
}

pub(super) struct Field {
    sign: f32,
    mid: f32,
    range: f32,
    support: Vec<u8>,
    discrepancy: Vec<f32>,
}

pub(super) struct Measurement {
    pub grid: SoftGrid,
    pub costs: Vec<u8>,
    pub residual: Vec<f32>,
    pub field: Field,
}

// Smoothed signed discrepancy on the 3n × 3n lattice. Each pass
// transposes. Clamped boundary, normalized fourth Pascal row.
fn diffuse(input: &[f32], n: usize, budget: &BudgetTracker<'_>) -> Option<Vec<f32>> {
    let mut out = vec![0.; input.len()];
    for r in 0..n {
        if r % 16 == 0 && !budget.has_time_budget() {
            return None;
        }
        let row = &input[r * n..(r + 1) * n];
        for c in 0..n {
            let a = row[c.saturating_sub(2)] + row[(c + 2).min(n - 1)];
            let b = row[c.saturating_sub(1)] + row[(c + 1).min(n - 1)];
            out[c * n + r] = (a + 4. * b + 6. * row[c]) / 16.;
        }
    }
    Some(out)
}
pub(super) fn measure(
    n: usize,
    raw: &[f32],
    taps: &[[f32; 9]],
    levels: [f32; 2],
    dark: bool,
    budget: &BudgetTracker<'_>,
) -> Option<Measurement> {
    let sign = if dark { -1. } else { 1. };
    let [lo, hi] = levels;
    let range = hi - lo;
    let mid = (lo + hi) * 0.5;
    let mut visibility = vec![0u8; n * n];
    for (i, row) in taps.iter().enumerate() {
        if row.iter().all(|&v| sign * (v - mid) < -range / 4.) {
            for j in super::window(i, n) {
                visibility[j] += 1;
            }
        }
    }
    let dev = residuals(raw, n, sign, mid, &visibility, budget)?;
    let mut mask = vec![0.; 9 * n * n];
    let mut discrepancy = Vec::with_capacity(n * n);
    let mut costs = vec![u8::MAX; raw.len()];
    let mut signs = vec![0.; raw.len()];
    let index = |i: usize, j: usize| (i / n * 3 + j / 3) * (3 * n) + i % n * 3 + j % 3;
    for (i, (&m, row)) in raw.iter().zip(taps).enumerate() {
        if i % 512 == 0 && !budget.has_time_budget() {
            return None;
        }
        let mut y = f32::MAX;
        for (j, &p) in row.iter().enumerate() {
            let x = sign * (p - mid);
            let z = (dev[i] + sign * (p - m)) / (range * 0.05);
            mask[index(i, j)] = if x <= 0. { -1. } else { (z * z).min(1.) };
            y = y.min(x);
        }
        let margin = y - range * 0.125;
        signs[i] = (sign * margin * 14. / range).clamp(-12., 12.);
    }
    let measured = diffuse(&diffuse(&mask, 3 * n, budget)?, 3 * n, budget)?;
    for i in 0..signs.len() {
        if i % 512 == 0 && !budget.has_time_budget() {
            return None;
        }
        let mut first = f32::MAX;
        let mut second = first;
        for j in 0..9 {
            let x = measured[index(i, j)];
            second = second.min(first.max(x));
            first = first.min(x);
        }
        // Average the two minima to limit the effect of a single
        // isolated extreme in the smoothed order. In contrast the signed
        // aperture margin uses the actual minimum among all nine raw taps.
        discrepancy.push((first + second) * 0.5);
        if signs[i] * sign > 0. {
            costs[i] = (1. + (1. - discrepancy[i]) * 126.5).clamp(1., 254.) as u8;
        }
    }
    Some(Measurement {
        grid: SoftGrid::new(n, signs)?,
        costs,
        residual: dev,
        field: Field {
            sign,
            mid,
            range,
            support: visibility,
            discrepancy,
        },
    })
}

/// Only the optical observer can replace a sign. The codec nominates
/// modules, never a preferred value. Record the whole scan, not just the
/// measurements which crossed the decision boundary.
impl Field {
    pub(super) fn verify(
        self,
        read: impl Fn([f64; 2]) -> Option<f32>,
        aperture: &mut ApertureEvidence,
        taps: &mut Vec<[f32; 9]>,
        soft: &mut SoftGrid,
        costs: &mut [u8],
        budget: &BudgetTracker<'_>,
    ) -> Option<(OrderedRead, FormatSupport)> {
        let mut samples = Vec::new();
        let radius = aperture.radius * (0.4 / 0.31);
        let mut sampling_us = 0;
        let verified = decode_reobserved_grid_with_budget(soft, costs, budget, |conflicts| {
            let count = conflicts.iter().map(|c| c.candidates.len()).sum::<usize>();
            if !budget.can_afford_us(80 + count as u64) {
                return None;
            }
            let start = budget.elapsed_us();
            let mut changed = Vec::new();
            samples.reserve(count);
            for c in conflicts {
                for &module in &c.candidates {
                    if samples.len() % 32 == 0 && !budget.has_time_budget() {
                        return None;
                    }
                    let i = usize::from(module);
                    let [x, y] = aperture.centers[i];
                    let mut outer = [0.; 8];
                    let mut k = 0;
                    for dy in [-radius, 0., radius] {
                        for dx in [-radius, 0., radius] {
                            if dx == 0. && dy == 0. {
                                continue;
                            }
                            let v = read([x + dx, y + dy])?;
                            if !v.is_finite() {
                                return None;
                            }
                            outer[k] = v;
                            k += 1;
                        }
                    }
                    let low = outer
                        .iter()
                        .map(|&p| self.sign * (p - self.mid))
                        .fold(f32::MAX, f32::min);
                    let d = low - self.range * 0.125;
                    let replacement =
                        (d < 0.).then(|| (self.sign * d * 14. / self.range).clamp(-12., 12.));
                    if let Some(llr) = replacement {
                        changed.push(Remeasurement { module, llr });
                    }
                    samples.push(OuterSample {
                        module,
                        previous: soft.llr[i],
                        cost: costs[i],
                        taps: outer,
                        replacement,
                    });
                }
            }
            sampling_us = budget.elapsed_us().saturating_sub(start);
            Some(changed)
        });
        // Attribute sensor time even when the trial fails. The caller
        // subtracts it from the enclosing verification interval.
        aperture.sampling_us += sampling_us;
        let (mut result, header) = verified?;
        let exchange = result.revision.take().map(|revision| {
            for cell in revision.changed {
                let i = usize::from(cell.module);
                soft.llr[i] = cell.llr;
                costs[i] = 255;
            }
            let stats = revision.stats;
            ObservationExchange {
                radius,
                sampling_us,
                samples,
                conflicts: revision
                    .conflicts
                    .into_iter()
                    .map(|c| PrefixConflict {
                        block: c.block,
                        prefix: c.prefix,
                        syndrome: c.syndrome.bytes()[..c.checks].to_vec(),
                        witness: c.witness.bytes()[..c.checks].to_vec(),
                        candidates: c.candidates,
                        outside: c.outside,
                    })
                    .collect(),
                changed_symbols: stats.changed_symbols,
                changed_signs: stats.changed_signs,
                dirty_blocks: stats.dirty_blocks,
                rebuilt_bases: stats.rebuilt_bases,
            }
        });
        aperture.visibility = Some(Box::new(VisibilityEvidence {
            taps: core::mem::take(taps),
            support: self.support,
            discrepancy: self.discrepancy,
            anchor: header.masked_word,
            erased: header.erased,
            exceptions: result
                .exceptions
                .iter()
                .map(|v| OutsideChange {
                    block: v.block,
                    module: v.module,
                    wide: v.wide,
                    alternatives: v.alternatives,
                    reserve_bits: v.reserve_bits,
                })
                .collect(),
            exchange,
        }));
        Some((result, header))
    }
}
