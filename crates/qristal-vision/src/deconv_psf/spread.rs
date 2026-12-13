//! Preserve the nine phases of a module aperture until AFTER estimating
//! the optical transfer. The one-channel input is their mean. Along some
//! directions that mean has zeros while the vector response has rank one.
//! Neither the phases nor the fitted responses are independent votes.
use super::known_qr_template_pm1;
use alloc::{vec, vec::Vec};
use qristal_hal::{linalg::solve_damped_linear_system, BudgetTracker};
use qristal_trace::TransferEvidence;

type Phase = [f32; 9];
type Pilot = [f64; 25];
const RAD: usize = 2;

struct Row {
    module: u16,
    field: Pilot,
    y: [f64; 9],
}
// Compare both estimates on the exact same fully specified stencils.
// The quiet boundary is a conditional assumption, never a visible data bit.
fn pilots(n: usize, taps: &[Phase], budget: &BudgetTracker<'_>) -> Option<Vec<Row>> {
    let mut rows = Vec::new();
    for y in 0..n {
        if y % 8 == 0 && !budget.has_time_budget() {
            return None;
        }
        'pixel: for x in 0..n {
            if known_qr_template_pm1(y as isize, x as isize, n).is_none() {
                continue;
            }
            let mut field = [0.; 25];
            for (i, z) in field.iter_mut().enumerate() {
                let p = (y + i / 5) as isize - RAD as isize;
                let q = (x + i % 5) as isize - RAD as isize;
                let Some(value) = known_qr_template_pm1(p, q, n) else {
                    continue 'pixel;
                };
                *z = f64::from(value);
            }
            rows.push(Row {
                module: (y * n + x) as u16,
                field,
                y: taps[y * n + x].map(f64::from),
            });
        }
    }
    (rows.len() >= 32).then_some(rows)
}

struct Fit {
    model: &'static str,
    // Row-major displacement, then row-major aperture offset.
    weights: Vec<Phase>,
    pedestal: f32,
    rms: f64,
    sigma: Option<f64>,
}
// Fit the nine RHS against the same centered local pattern dictionary.
// A centrosymmetric exposure implies k(-delta,-j)=k(delta,j). Project
// the response onto that subspace, not onto radial symmetry.
fn directional(rows: &[Row]) -> Option<[Phase; 9]> {
    let mut a = [0.; 100];
    let mut b = [[0.; 10]; 9];
    for sample in rows {
        let x: [f64; 10] = core::array::from_fn(|i| {
            if i == 9 {
                1.
            } else {
                sample.field[6 + i / 3 * 5 + i % 3]
            }
        });
        for i in 0..10 {
            for j in 0..10 {
                a[i * 10 + j] += x[i] * x[j];
            }
            for (q, y) in b.iter_mut().enumerate() {
                y[i] += x[i] * sample.y[q];
            }
        }
    }
    let mut k = [[0.; 9]; 9];
    for (q, y) in b.iter().enumerate() {
        let z = solve_damped_linear_system(&a, y, 10, 0.25)?;
        for j in 0..9 {
            k[j][q] += 0.5 * z[j] as f32;
            k[8 - j][8 - q] += 0.5 * z[j] as f32;
        }
    }
    Some(k)
}
// Integrate a continuous Gaussian over a unit cell at each submodule
// phase. Truncation to five cells is explicit in the fitted model.
fn radial(sigma: f64, radius: f64) -> [Phase; 25] {
    let mut line = [[0.; 5]; 3];
    for (p, v) in line.iter_mut().enumerate() {
        let offset = (p as f64 - 1.) * radius;
        for (j, u) in v.iter_mut().enumerate() {
            for k in 0..8 {
                let x = (j as f64 - 2.5 + (k as f64 + 0.5) / 8. - offset) / sigma;
                *u += (-0.5 * x * x).exp();
            }
        }
        let total = v.iter().sum::<f64>();
        for u in v {
            *u /= total;
        }
    }
    core::array::from_fn(|j| {
        core::array::from_fn(|p| (line[p / 3][j / 5] * line[p % 3][j % 5]) as f32)
    })
}
#[derive(Default)]
struct Moments {
    count: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
    yy: f64,
}
impl Moments {
    fn observe(&mut self, x: f64, y: f64) {
        self.count += 1.;
        self.x += x;
        self.y += y;
        self.xx += x * x;
        self.yy += y * y;
        self.xy += x * y;
    }
    fn profile(&self) -> Option<(f64, f64, f64)> {
        let var = self.xx - self.x * self.x / self.count;
        let cross = self.xy - self.x * self.y / self.count;
        if var < 1e-9 || cross <= 0. {
            return None;
        }
        let gain = cross / var;
        let b = (self.y - gain * self.x) / self.count;
        let e = ((self.yy - self.y * self.y / self.count - gain * cross) / self.count)
            .max(0.)
            .sqrt();
        Some((gain, b, e))
    }
}
fn profile(rows: &[Row], k: &[Phase], sigma: Option<f64>) -> Option<Fit> {
    let mut moments = Moments::default();
    for row in rows {
        let mut predict = [0.; 9];
        for (i, phase) in k.iter().enumerate() {
            let x = row.field[if k.len() == 25 {
                i
            } else {
                6 + i / 3 * 5 + i % 3
            }] as f32;
            for (y, w) in predict.iter_mut().zip(phase) {
                *y += x * w;
            }
        }
        for (p, y) in predict.into_iter().zip(row.y) {
            moments.observe(f64::from(p), y);
        }
    }
    let (gain, dc, rms) = moments.profile()?;
    Some(Fit {
        model: if sigma.is_some() {
            "radial-transfer"
        } else {
            "directed-transfer"
        },
        weights: k.iter().map(|w| w.map(|v| v * gain as f32)).collect(),
        pedestal: dc as f32,
        rms,
        sigma,
    })
}

fn estimate(rows: &[Row], radius: f64, budget: &BudgetTracker<'_>) -> Option<Fit> {
    let k = directional(rows)?;
    let mut fit = profile(rows, &k, None)?;
    // If two axes disagree well above the fitted residual, a radial
    // model cannot explain the observed sensor response economically.
    let mut gap = 0f64;
    for (i, w) in k.iter().enumerate() {
        let r = |i: usize| (i % 3) * 3 + 2 - i / 3;
        for (q, &x) in w.iter().enumerate() {
            gap += f64::from(x - k[r(i)][r(q)]).powi(2);
        }
    }
    if gap.sqrt() < fit.rms * 12. {
        let mut best = f64::INFINITY;
        let mut center = 0.6;
        for (count, delta) in [(3, 0.1), (2, 0.025)] {
            let start = center;
            for i in -count..=count {
                if !budget.has_time_budget() {
                    return None;
                }
                let s = start + f64::from(i) * delta;
                let Some(v) = profile(rows, &radial(s, radius), Some(s)) else {
                    continue;
                };
                if v.rms < best {
                    best = v.rms;
                    center = s;
                    // The rotationally constrained fit has far fewer free
                    // coefficients. Prefer it under a small residual tie.
                    if v.rms <= fit.rms * 1.02 {
                        fit = v;
                    }
                }
            }
        }
    }
    let gain = fit.weights.iter().map(|a| a[4]).sum::<f32>();
    (gain > 8. && gain <= 190. && fit.rms < 0.27 * f64::from(gain)).then_some(fit)
}

// G=A' A for a finite (not periodic) field. All sites with the same
// distance to the boundary have identical normal stencils. There are
// only (2r+1)^2 distinct stencils, independent of the QR version.
struct Normal {
    n: usize,
    rhs: Vec<f32>,
    side: usize,
    rows: Vec<f32>,
    diagonal: f32,
}
impl Normal {
    fn new(f: &Fit, taps: &[Phase], n: usize, budget: &BudgetTracker<'_>) -> Option<Self> {
        let kd = if f.sigma.is_some() { 5 } else { 3 };
        let r = kd / 2;
        let d = 4 * r + 1;
        let mut rhs = vec![0.; n * n];
        let mut rows = vec![0.; kd * kd * d * d];
        let mut gain = [0.; 9];
        let mut norm = 0.;
        for w in &f.weights {
            for q in 0..9 {
                gain[q] += w[q];
                norm += w[q] * w[q];
            }
        }
        if !norm.is_finite() || norm < 1. {
            return None;
        }
        let inv = 1. / norm;
        // Center at a white image, so that samples outside the domain
        // constrain the observation model but introduce no extra rows.
        let diagonal = 0.001;
        let mut measures = vec![[0.; 9]; n * n];
        for (a, y) in measures.iter_mut().zip(taps) {
            for q in 0..9 {
                a[q] = (y[q] - f.pedestal - gain[q]) * inv;
            }
        }
        let dot = |a: &Phase, b: &Phase| (0..9).map(|i| a[i] * b[i]).sum::<f32>();
        for (i, ki) in f.weights.iter().enumerate() {
            let (iy, ix) = (i / kd, i % kd);
            for (j, kj) in f.weights.iter().enumerate() {
                let e = dot(ki, kj) * inv;
                let shift = (2 * r + j / kd - iy) * d + (2 * r + j % kd - ix);
                for a in iy.saturating_sub(r)..=(iy + r).min(2 * r) {
                    for b in ix.saturating_sub(r)..=(ix + r).min(2 * r) {
                        rows[(a * kd + b) * d * d + shift] += e;
                    }
                }
            }
        }
        for y in 0..n {
            if y % 8 == 0 && !budget.has_time_budget() {
                return None;
            }
            for x in 0..n {
                let mut z = -diagonal;
                for jy in r.saturating_sub(n - 1 - y)..=(r + y).min(2 * r) {
                    let row = (y + r - jy) * n;
                    for ix in r.saturating_sub(n - 1 - x)..=(r + x).min(2 * r) {
                        z += dot(&measures[row + x + r - ix], &f.weights[jy * kd + ix]);
                    }
                }
                rhs[y * n + x] = z;
            }
        }
        Some(Self {
            n,
            rhs,
            side: d,
            rows,
            diagonal,
        })
    }
    fn apply<const D: usize>(
        &self,
        u: &[f32],
        scratch: &mut [f32],
        out: &mut [f32],
        budget: &BudgetTracker<'_>,
    ) -> Option<()> {
        let n = self.n;
        let r = D / 4;
        let stride = n + D - 1;
        let section = |x: usize| {
            if x < r {
                x
            } else if x + r < n {
                r
            } else {
                2 * r + x + 1 - n
            }
        };
        for (row, w) in u.chunks_exact(n).enumerate() {
            let z = (row + 2 * r) * stride + 2 * r;
            scratch[z..z + n].copy_from_slice(w);
        }
        for y in 0..n {
            if y % 8 == 0 && !budget.has_time_budget() {
                return None;
            }
            let s = section(y) * (r * 2 + 1);
            for x in 0..n {
                let mut sum = self.diagonal * u[y * n + x];
                let base = (s + section(x)) * D * D;
                let w = &self.rows[base..base + D * D];
                for dy in 0..D {
                    let a = (y + dy) * stride + x;
                    let v = &scratch[a..a + D];
                    for j in 0..D {
                        sum += w[dy * D + j] * v[j];
                    }
                }
                out[y * n + x] = sum;
            }
        }
        Some(())
    }
    fn solve(&self, budget: &BudgetTracker<'_>) -> Option<(Vec<f32>, usize, f64)> {
        let dot = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(u, v)| f64::from(*u) * f64::from(*v))
                .sum::<f64>()
        };
        let mut pad = vec![0.; (self.n + self.side - 1).pow(2)];
        let mut r = self.rhs.clone();
        let mut p = r.clone();
        let mut accum = vec![0.; p.len()];
        let mut step = vec![0.; p.len()];
        let base = dot(&r, &r);
        if base < 1e-8 {
            return None;
        }
        let mut g = base;
        let mut count = 0;
        for _ in 0..26 {
            if self.side == 5 {
                self.apply::<5>(&p, &mut pad, &mut step, budget)?;
            } else {
                self.apply::<9>(&p, &mut pad, &mut step, budget)?;
            }
            let d = dot(&p, &step);
            if !(d > 0. && d.is_finite()) {
                return None;
            }
            let alpha = (g / d) as f32;
            for i in 0..r.len() {
                accum[i] += alpha * p[i];
                r[i] -= alpha * step[i];
            }
            if !budget.has_time_budget() {
                return None;
            }
            let gn = dot(&r, &r);
            count += 1;
            let beta = (gn / g) as f32;
            g = gn;
            if g < base * 1e-9 {
                break;
            }
            for i in 0..p.len() {
                p[i] = r[i] + beta * p[i];
            }
        }
        for v in &mut accum {
            *v += 1.;
        }
        Some((accum, count, (g / base).sqrt()))
    }
}
pub(crate) fn invert(
    n: usize,
    taps: Vec<Phase>,
    radius: f64,
    budget: &BudgetTracker<'_>,
) -> Option<(&'static str, TransferEvidence)> {
    qristal_codec::Version::from_matrix_size(n)?;
    if !radius.is_finite()
        || radius <= 0.
        || radius > 0.5
        || n * n != taps.len()
        || taps.iter().flatten().any(|x| !(0.0..=255.001).contains(x))
        || !budget.can_afford_us(500)
    {
        return None;
    }
    let rows = pilots(n, &taps, budget)?;
    let f = estimate(&rows, radius, budget)?;
    let a = Normal::new(&f, &taps, n, budget)?;
    let (restored, iterations, residual) = a.solve(budget)?;
    if !residual.is_finite() || !budget.has_time_budget() || restored.iter().any(|x| !x.is_finite())
    {
        return None;
    }
    Some((
        f.model,
        TransferEvidence {
            taps,
            weights: f.weights,
            pedestal: f.pedestal,
            sigma: f.sigma,
            pilots: rows.iter().map(|row| row.module).collect(),
            fit_rms: f.rms,
            damping: a.diagonal,
            iterations,
            residual,
            restored,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicBool;
    use qristal_codec::{encode_str, EcLevel, EncodeOptions, Version};
    use qristal_hal::{BudgetPolicy, FixedClock};

    // Independent, uncompressed forward operator. It is deliberately
    // written in observation order, unlike the spatial normal stencils.
    fn forward(
        k: &[Phase],
        side: usize,
        n: usize,
        x: &[f32],
        base: f32,
        outside: f32,
    ) -> Vec<Phase> {
        let mut result = vec![[base; 9]; n * n];
        for (i, measurement) in result.iter_mut().enumerate() {
            for (j, weights) in k.iter().enumerate() {
                let r = (i / n + j / side).wrapping_sub(side / 2);
                let c = (i % n + j % side).wrapping_sub(side / 2);
                let z = if r < n && c < n {
                    x[r * n + c]
                } else {
                    outside
                };
                for (y, w) in measurement.iter_mut().zip(weights) {
                    *y += z * w;
                }
            }
        }
        result
    }

    #[test]
    fn finite_normal_matches_uncompressed_adjoint_including_all_edges() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        for side in [3, 5] {
            let n = 8;
            let f = Fit {
                weights: (0..side * side)
                    .map(|j| core::array::from_fn(|p| ((j * 13 + p * 31 + 7) % 27) as f32 - 8.))
                    .collect(),
                sigma: (side == 5).then_some(0.53),
                model: "test",
                pedestal: 91.,
                rms: 0.,
            };
            let energy: f64 = f
                .weights
                .iter()
                .flatten()
                .map(|&w| f64::from(w).powi(2))
                .sum();
            let x: Vec<_> = (0..n * n)
                .map(|i| ((i * 73) % 41) as f32 / 21. - 1.)
                .collect();
            let rhs = forward(&f.weights, side, n, &x, f.pedestal, 1.);
            let a = Normal::new(&f, &rhs, n, &budget).unwrap();
            let z: Vec<_> = x.iter().map(|u| u - 1.).collect();
            let mut scratch = vec![0.; (n + a.side - 1).pow(2)];
            let mut out = vec![0.; n * n];
            if side == 3 {
                a.apply::<5>(&z, &mut scratch, &mut out, &budget).unwrap();
            } else {
                a.apply::<9>(&z, &mut scratch, &mut out, &budget).unwrap();
            }
            let az = forward(&f.weights, side, n, &z, 0., 0.);
            for (i, &value) in out.iter().enumerate() {
                let mut basis = vec![0.; n * n];
                basis[i] = 1.;
                let ai = forward(&f.weights, side, n, &basis, 0., 0.);
                let g: f64 = ai
                    .iter()
                    .flatten()
                    .zip(az.iter().flatten())
                    .map(|(&v, &u)| f64::from(v) * f64::from(u))
                    .sum::<f64>()
                    / energy;
                assert!(
                    (value - (g as f32 + a.diagonal * z[i])).abs() < 3e-5,
                    "side {side}, cell {i}"
                );
                assert!(
                    (value - a.rhs[i] - a.diagonal * x[i]).abs() < 3e-5,
                    "RHS {side}, cell {i}"
                );
            }
        }
    }

    #[test]
    fn vector_response_keeps_a_frequency_annihilated_by_the_mean() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        let qr = encode_str(
            "phase vector",
            EncodeOptions {
                version: Version::new(5),
                ec_level: EcLevel::Q,
                mask: Some(3),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = qr.size;
        let mut k = [[0.; 9]; 9];
        for p in 0..9 {
            if p % 3 == 1 {
                k[4][p] = 80.;
                k[3][p] = 10.;
                k[5][p] = 10.;
            } else {
                k[4][p] = 35.;
                k[3 + p % 3][p] = 65.;
            }
        }
        // At omega=(pi,0) the nine signed responses sum to zero.
        let response: Phase = core::array::from_fn(|p| k[4][p] - k[3][p] - k[5][p]);
        assert_eq!(response.iter().sum::<f32>(), 0.);
        assert!(response.iter().all(|x| x.abs() >= 30.));
        let x: Vec<_> = qr.modules.iter().map(|&b| 1. - 2. * f32::from(b)).collect();
        let taps = forward(&k, 3, n, &x, 128., 1.);
        let (model, receipt) = invert(n, taps.clone(), 0.31, &budget).unwrap();
        assert_eq!(model, "directed-transfer");
        assert_eq!(receipt.taps, taps);
        assert!(receipt.fit_rms < 1.);
        assert!(receipt.restored.iter().zip(&x).all(|(a, b)| a * b > 0.8));
        assert!(receipt.pilots.iter().all(|&cell| {
            let i = usize::from(cell);
            known_qr_template_pm1((i / n) as isize, (i % n) as isize, n) == Some(x[i])
        }));
    }

    #[test]
    fn radial_response_has_finite_unit_mass_and_recovers_its_calibrants() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
        let qr = encode_str(
            "radial",
            EncodeOptions {
                version: Version::new(2),
                ec_level: EcLevel::M,
                mask: Some(7),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        let n = qr.size;
        let k = radial(0.5, 0.31);
        for p in 0..9 {
            assert!((k.iter().map(|w| w[p]).sum::<f32>() - 1.).abs() < 1e-6);
            for j in 0..25 {
                assert!((k[j][p] - k[24 - j][8 - p]).abs() < 1e-6);
            }
        }
        let x: Vec<_> = qr.modules.iter().map(|&b| 1. - 2. * f32::from(b)).collect();
        let taps = forward(&k.map(|v| v.map(|x| x * 87.)), 5, n, &x, 125., 1.);
        let (model, t) = invert(n, taps, 0.31, &budget).unwrap();
        assert_eq!(model, "radial-transfer");
        assert!((t.sigma.unwrap() - 0.5).abs() < 1e-6);
        assert!(t.fit_rms < 0.01);
        assert!(t.restored.iter().zip(&x).all(|(a, b)| a * b > 0.5));
    }

    #[test]
    fn undefined_transfer_does_not_leave_a_partial_solution() {
        let clock = FixedClock(0);
        let b = BudgetTracker::new(&clock, BudgetPolicy::exhaustive_offline());
        let n = 21;
        let mut data = vec![[80.; 9]; n * n];
        assert!(invert(n, data.clone(), 0.31, &b).is_none());
        let stop = AtomicBool::new(true);
        let a = BudgetTracker::with_abort(&clock, BudgetPolicy::realtime_42ms(), Some(&stop));
        assert!(invert(n, data.clone(), 0.31, &a).is_none());
        data[63][4] = f32::NAN;
        assert!(invert(n, data.clone(), 0.31, &b).is_none());
        data.pop();
        assert!(invert(n, data, 0.31, &b).is_none());
    }
}
