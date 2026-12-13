//! One local step of the common projective tangent model. A signed
//! boundary displacement constrains only the normal component. Use
//! observed sign changes rather than decoded data to choose boundaries.
use super::RectifiedGeom;
use crate::surface_field::profile::fit_tangent;
use alloc::{vec, vec::Vec};
use qristal_codec::SoftGrid;
use qristal_hal::BudgetTracker;

pub(super) struct Step {
    pub delta: [f64; 8],
    pub count: usize,
    pub rms: [f64; 2],
    pub condition: f64,
}

// Normalised chart domain, displacements in modules. The two quadratic
// terms are shared. A pair of independent quadratics need not be tangent
// to any single homography.
fn tangent(p: [f64; 2], axis: usize) -> [f64; 8] {
    let [x, y] = p;
    let mut j = [0.; 8];
    j[3 * axis..3 * axis + 3].copy_from_slice(&[x, y, 1.]);
    j[6] = p[axis] * x;
    j[7] = p[axis] * y;
    j
}
fn dot(a: &[f64; 8], b: &[f64; 8]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
impl Step {
    pub fn offset(&self, p: [f64; 2]) -> [f64; 2] {
        [
            dot(&tangent(p, 0), &self.delta),
            dot(&tangent(p, 1), &self.delta),
        ]
    }
}

fn boundary(
    read: impl Fn([f64; 2]) -> Option<f32> + Copy,
    geom: RectifiedGeom,
    p: [f64; 2],
    axis: usize,
    direction: f32,
) -> Option<f64> {
    // First moment of the signed edge in a 1.2-module strip. The two
    // adjacent edges lie outside the strip for a well-initialised pose.
    let pos = p.map(|x| geom.content_offset + geom.module_pitch * x);
    let sample = |t: f64| {
        let mut s = pos;
        s[axis] += geom.module_pitch * t;
        read(s)
    };
    let mut prev = sample(-0.6)?;
    let (mut sum, mut moment) = (0., 0.);
    for k in -5..=6 {
        let v = sample(f64::from(k) * 0.1)?;
        let weight = f64::from(((v - prev) * direction - 1.).max(0.));
        sum += weight;
        moment += weight * (f64::from(k) - 0.5) * 0.1;
        prev = v;
    }
    (sum > 40.).then(|| moment / sum)
}

pub(super) fn estimate(
    read: impl Fn([f64; 2]) -> Option<f32> + Copy,
    geom: RectifiedGeom,
    grid: &SoftGrid,
    budget: &BudgetTracker<'_>,
) -> Option<Step> {
    let n = grid.size;
    let mut rows = Vec::with_capacity(n * n);
    for r in 0..n {
        if r % 4 == 0 && !budget.has_time_budget() {
            return None;
        }
        for c in 0..n {
            let i = r * n + c;
            for (axis, adj) in [(0, i + 1), (1, i + n)] {
                if [c, r][axis] + 1 == n {
                    continue;
                }
                let a = grid.llr[i];
                let b = grid.llr[adj];
                if a * b >= 0. || a.abs().min(b.abs()) < 0.2 {
                    continue;
                }
                let mut point = [c as f64 + 0.5, r as f64 + 0.5];
                point[axis] += 0.5;
                if let Some(shift) = boundary(read, geom, point, axis, b.signum()) {
                    rows.push((tangent(point.map(|v| v / n as f64 - 0.5), axis), shift));
                }
            }
        }
    }
    let count = rows.len();
    if count < n * n / 6 {
        return None;
    }
    let mut weights = vec![1.; count];
    let initial = rows.iter().map(|(_, v)| v * v).sum::<f64>();
    let mut result = None;
    for _ in 0..2 {
        let (delta, condition) = fit_tangent(&rows, &weights, budget)?;
        let mut residual = 0.;
        for ((j, y), w) in rows.iter().zip(&mut weights) {
            let e = y - dot(j, &delta);
            residual += e * e;
            let h = 1. / (1. + (e / 0.08).powi(2));
            *w = h * h;
        }
        let rms = [initial, residual].map(|s| (s / count as f64).sqrt());
        if rms[1] > 0.14 || condition > 1e3 {
            return None;
        }
        result = Some(Step {
            delta,
            count,
            rms,
            condition,
        });
    }
    result
}
