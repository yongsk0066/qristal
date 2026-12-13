//! A single projective tangent space for the corner fit and the measured
//! quadrature flow. The low-frequency deformation is on a conforming
//! membrane. Its value is shared at a crease. The normal derivative of the
//! *projective* part may jump.
use super::{eval_hom, incidence::w, CreaseLine};
use crate::surface_field::profile::{Linearization, Stencil};
use alloc::{vec, vec::Vec};
use qristal_hal::BudgetTracker;
use qristal_trace::SurfaceFitEvidence;

const N: usize = 4;
type H = [f64; 9];
type Point = [f64; 2];

/// One covector per (facet, free scalar jump). H[8]=1 is fixed ONLY
/// on the root. All relative scale changes flow through the same modes.
#[derive(Clone, Debug)]
pub(crate) struct Tangent {
    pub(crate) maps: Vec<H>,
    covectors: Vec<Vec<[f64; 3]>>,
}
impl Tangent {
    pub(crate) fn from_fit(
        modes: &[Vec<f64>],
        tree: &[CreaseLine],
        paths: &[Vec<usize>],
        fit: &[f64],
    ) -> Self {
        let covectors = paths
            .iter()
            .map(|path| {
                modes
                    .iter()
                    .map(|m| {
                        let mut a = [0.; 3];
                        for &e in path {
                            let l = tree[e];
                            a[0] += m[e] * l.nu;
                            a[1] += m[e] * l.nv;
                            a[2] += m[e] * l.c;
                        }
                        a
                    })
                    .collect()
            })
            .collect();
        let mut h = [0.; 9];
        h[8] = 1.;
        let mut t = Self {
            maps: vec![h; paths.len()],
            covectors,
        };
        t.advance(fit, 1.);
        t
    }
    pub fn dim(&self) -> usize {
        8 + 3 * self.covectors[0].len()
    }
    pub fn advance(&mut self, delta: &[f64], gain: f64) {
        for (h, l) in self.maps.iter_mut().zip(&self.covectors) {
            for i in 0..8 {
                h[i] += gain * delta[i];
            }
            for (k, line) in l.iter().enumerate() {
                for r in 0..3 {
                    let jump = gain * delta[8 + 3 * k + r];
                    for c in 0..3 {
                        h[3 * r + c] += jump * line[c];
                    }
                }
            }
        }
    }
    /// Derivative in sensor coordinates. No synthetic corner or prior
    /// enters the design matrix.
    pub fn jacobian(
        &self,
        f: usize,
        [u, v]: Point,
        jx: &mut [f64],
        jy: &mut [f64],
    ) -> Option<Point> {
        let h = &self.maps[f];
        let den = w(h, u, v);
        if !den.is_finite() || den <= 1e-6 {
            return None;
        }
        let [x, y] = eval_hom(h, u, v)?;
        let a = 1. / den;
        jx[..8].copy_from_slice(&[u * a, v * a, a, 0., 0., 0., -x * u * a, -x * v * a]);
        jy[..8].copy_from_slice(&[0., 0., 0., u * a, v * a, a, -y * u * a, -y * v * a]);
        for (k, c) in self.covectors[f].iter().enumerate() {
            let d = (c[0] * u + c[1] * v + c[2]) * a;
            let i = 8 + 3 * k;
            jx[i..i + 3].copy_from_slice(&[d, 0., -x * d]);
            jy[i..i + 3].copy_from_slice(&[0., d, -y * d]);
        }
        Some([x, y])
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Coupling {
    pub n: usize,
    pub faces: Vec<u8>,
    pub tangent: Tangent,
}
#[derive(Clone, Debug, Default)]
pub(super) struct Residual(pub Vec<f64>);
impl Residual {
    pub fn at(&self, p: Point, n: usize) -> Point {
        if self.0.is_empty() {
            return [0.; 2];
        }
        [0, 1].map(|k| Stencil::bilinear(p, n as f64, N, k).eval(&self.0))
    }
    pub fn project(&self, h: &H, p: Point, n: usize) -> Option<Point> {
        let q = eval_hom(h, p[0], p[1])?;
        let d = self.at(p, n);
        Some([q[0] + d[0], q[1] + d[1]])
    }
}

pub(super) struct Corners<'a> {
    pub n: usize,
    pub pitch: f64,
    pub obs: &'a [(usize, usize)],
    pub domain: &'a [Point],
    pub pixels: &'a [Point],
}
fn det(h: &H) -> f64 {
    h[0] * (h[4] * h[8] - h[5] * h[7]) - h[1] * (h[3] * h[8] - h[5] * h[6])
        + h[2] * (h[3] * h[7] - h[4] * h[6])
}
pub(super) fn cell_valid(h: &H, i: usize, j: usize, pitch: f64) -> bool {
    let d = det(h).abs();
    // A negative homogeneous representative on an independent chart is
    // legal. A pole *inside* the cell is not. This test is gauge-invariant
    // even when H[8] is a poor reference far outside the observed facet.
    let sign = w(h, i as f64 + 0.5, j as f64 + 0.5).signum();
    let min_w = 1e-9 * h[6..].iter().map(|x| x.abs()).fold(0., f64::max);
    // The affine denominator has no interior extrema on a module cell.
    // Check its vertices and a gauge-independent projected area bound.
    (i..=i + 1).all(|x| {
        (j..=j + 1).all(|y| {
            let a = sign * w(h, x as f64, y as f64);
            a > min_w && d.is_finite() && d > 1e-4 * a.powi(3) * pitch * pitch
        })
    })
}

impl Corners<'_> {
    pub fn rms(&self, h: &[H], res: &Residual) -> f64 {
        let mut sq = 0.;
        for &(i, f) in self.obs {
            let p = self.domain[i];
            let Some([x, y]) = res.project(&h[f], p, self.n) else {
                return f64::INFINITY;
            };
            sq += (x - self.pixels[i][0]).powi(2) + (y - self.pixels[i][1]).powi(2);
        }
        (sq / self.obs.len().max(1) as f64).sqrt() / self.pitch.max(1.)
    }
    /// Huber majorization, followed by retraction on the rank-one lift.
    /// The geometric and membrane priors regularize this step, not earlier
    /// evidence. Use the nonlinear data loss for the acceptance check.
    fn objective(&self, h: &[H], res: &Residual, cut: f64) -> f64 {
        let mut sum = 0.;
        for &(i, f) in self.obs {
            let p = self.domain[i];
            let a = w(&h[f], p[0], p[1]);
            if a < 1e-6 || det(&h[f]).abs() < 1e-5 * self.pitch.powi(2) * a.powi(3) {
                return f64::INFINITY;
            }
            let Some([x, y]) = res.project(&h[f], p, self.n) else {
                return f64::INFINITY;
            };
            let e = (x - self.pixels[i][0]).hypot(y - self.pixels[i][1]);
            sum += if e < cut { e * e } else { cut * (2. * e - cut) };
        }
        sum
    }
    pub fn fit(
        &self,
        t: &mut Tangent,
        info: &mut SurfaceFitEvidence,
        budget: &BudgetTracker<'_>,
    ) -> Residual {
        let mut field = Residual::default();
        let d = t.dim();
        if d > 32 || self.obs.len() < d + 4 {
            return field;
        }
        let mut jx = vec![0.; d];
        let mut jy = vec![0.; d];
        let cut = (0.20 * self.pitch).max(1.8);
        let mut energy = self.objective(&t.maps, &field, cut);
        if !energy.is_finite() || energy < 1e-9 {
            return field;
        }
        let count = self.obs.len();
        let mut projected = vec![0.; 2 * N * N];
        for _ in 0..3 {
            if !budget.can_afford_us(950 + count as u64) {
                break;
            }
            let mut model = Linearization::new(d, 2 * N * N, 2 * count);
            for &(i, f) in self.obs {
                let p = self.domain[i];
                let Some([x, y]) = t.jacobian(f, p, &mut jx, &mut jy) else {
                    return field;
                };
                let [dx, dy] = field.at(p, self.n);
                let r = [self.pixels[i][0] - x - dx, self.pixels[i][1] - y - dy];
                let weight = (cut / r[0].hypot(r[1]).max(cut)).min(1.);
                model.add(&jx, Stencil::bilinear(p, self.n as f64, N, 0), r[0], weight);
                model.add(&jy, Stencil::bilinear(p, self.n as f64, N, 1), r[1], weight);
            }
            let stiffness = count as f64 / (N * N) as f64;
            // Q1 membrane is continuous across faces, unlike a bending
            // energy on the entire folded projective surface.
            for i in 0..N * N {
                for k in 0..2 {
                    let u = 2 * i + k;
                    if i % N + 1 < N {
                        model.link(u, u + 2, 0.025 * stiffness);
                    }
                    if i / N + 1 < N {
                        model.link(u, u + 2 * N, 0.025 * stiffness);
                    }
                }
            }
            let Some(step) = model.solve(0.002, 0.01 * stiffness, 28, budget) else {
                break;
            };
            if step.relative_defect > 0.02 || step.predicted_gain < 1e-9 {
                break;
            }
            let mut accepted = false;
            for gain in [1., 0.5, 0.25, 0.125] {
                if !budget.has_time_budget() {
                    return field;
                }
                let mut trial = t.clone();
                trial.advance(&step.delta, gain);
                if trial
                    .maps
                    .iter()
                    .zip(&t.maps)
                    .any(|(a, b)| det(a) * det(b) <= 0.)
                {
                    continue;
                }
                let offsets = Residual(
                    projected
                        .iter()
                        .zip(&step.residual)
                        .map(|(&x, &y)| x + gain * y)
                        .collect(),
                );
                if offsets
                    .0
                    .chunks_exact(2)
                    .any(|p| p[0].hypot(p[1]) > self.pitch * 0.45)
                {
                    continue;
                }
                let next = self.objective(&trial.maps, &offsets, cut);
                if next < energy * (1. - 1e-5) && budget.has_time_budget() {
                    info.corner_steps += 1;
                    info.record(step.condition, step.relative_defect, step.iterations);
                    energy = next;
                    projected.copy_from_slice(&offsets.0);
                    field = offsets;
                    *t = trial;
                    accepted = true;
                    break;
                }
            }
            if !accepted || energy < 1e-9 {
                break;
            }
        }
        field
    }
}

/// Detect nonlocal preimages of a *sampled center*. Unknown depth means
/// neither sheet provides a trustworthy bit. This is a test of the fitted
/// charts, not a global visibility or injectivity certificate.
pub(super) fn visibility(
    h: &[H],
    xy: &[Point],
    faces: &[u8],
    n: usize,
    res: &Residual,
    budget: &BudgetTracker<'_>,
) -> Option<Vec<u8>> {
    let mut unknown = vec![0; n * n];
    if h.len() == 1 {
        return Some(unknown);
    }
    let inverses = h
        .iter()
        .map(crate::pose_graph::invert_3x3)
        .collect::<Option<Vec<_>>>()?;
    for (i, &[x, y]) in xy.iter().enumerate() {
        if i % n == 0 && !budget.has_time_budget() {
            return None;
        }
        for (f, map) in inverses.iter().enumerate() {
            if usize::from(faces[i]) == f {
                continue;
            }
            let Some(mut p) = eval_hom(map, x, y) else {
                continue;
            };
            if !res.0.is_empty() {
                for _ in 0..2 {
                    let d = res.at(p, n);
                    if let Some(u) = eval_hom(map, x - d[0], y - d[1]) {
                        p = u;
                    }
                }
            }
            if !(0.0..n as f64).contains(&p[0]) || !(0.0..n as f64).contains(&p[1]) {
                continue;
            }
            let k = p[1] as usize * n + p[0] as usize;
            if usize::from(faces[k]) == f {
                unknown[i] = 1;
                unknown[k] = 1;
            }
        }
    }
    Some(unknown)
}

#[cfg(test)]
mod tests {
    use super::super::{fit_observed_hinges, hinge_modes};
    use super::*;
    use qristal_hal::{BudgetPolicy, FixedClock};
    fn problem() -> (Vec<CreaseLine>, Vec<Vec<usize>>, Vec<Vec<f64>>, Vec<f64>) {
        let lines = vec![CreaseLine {
            nu: 1.,
            nv: 0.,
            c: -14.,
            parent_facet: 0,
            child_facet: 1,
        }];
        let paths = vec![vec![], vec![0]];
        let modes = hinge_modes(&lines, &[], &paths);
        (
            lines,
            paths,
            modes,
            vec![
                9.0, 0.2, 36., -0.5, 8., 48., 0.001, -0.0013, -1.2, 0.05, 0.002,
            ],
        )
    }

    #[test]
    fn glued_sensor_tangent_matches_finite_differences() {
        let (l, p, m, theta) = problem();
        let t = Tangent::from_fit(&m, &l, &p, &theta);
        let mut dx = vec![0.; t.dim()];
        let mut dy = dx.clone();
        for (f, uv) in [(0, [3., 18.]), (1, [14., 12.]), (1, [22., 7.])] {
            t.jacobian(f, uv, &mut dx, &mut dy).unwrap();
            for j in 0..t.dim() {
                let mut h = vec![0.; t.dim()];
                h[j] = 1.;
                let sample = |eps: f64| {
                    let mut z = t.clone();
                    z.advance(&h, eps);
                    eval_hom(&z.maps[f], uv[0], uv[1]).unwrap()
                };
                let (a, b) = (sample(-1e-6), sample(1e-6));
                for (k, e) in [dx[j], dy[j]].into_iter().enumerate() {
                    assert!(((b[k] - a[k]) * 5e5 - e).abs() < 1e-6 * (1. + e.abs()));
                }
            }
        }
    }

    #[test]
    fn nonlinear_fit_improves_held_out_centers_and_never_opens_a_crack() {
        let (l, p, m, theta) = problem();
        let t = Tangent::from_fit(&m, &l, &p, &theta);
        let n = 33;
        let truth = Residual(
            (0..N * N)
                .flat_map(|i| {
                    let (x, y) = ((i % N) as f64, (i / N) as f64);
                    [0.6 * (x - 1.5) * (y - 1.5), 0.65 * ((x - 1.5).powi(2) - 1.)]
                })
                .collect(),
        );
        let mut z = vec![];
        let mut pixels = vec![];
        let mut obs = vec![];
        let mut centers = vec![];
        let mut truth_xy = vec![];
        let mut test = vec![];
        for y in 0..n {
            for x in 0..n {
                let f = usize::from(x >= 14);
                let q = [x as f64, y as f64];
                let center = q.map(|x| x + 0.5);
                test.push((centers.len(), f));
                truth_xy.push(truth.project(&t.maps[f], center, n).unwrap());
                centers.push(center);
                if x % 2 == 0 && y % 2 == 0 {
                    obs.push((z.len(), f));
                    pixels.push(truth.project(&t.maps[f], q, n).unwrap());
                    z.push(q);
                }
            }
        }
        let (rank, seed) = fit_observed_hinges(&m, &l, &p, &obs, &z, &pixels);
        assert_eq!(rank, 11);
        let train = Corners {
            n,
            pitch: 8.,
            domain: &z,
            pixels: &pixels,
            obs: &obs,
        };
        let held = Corners {
            n,
            pitch: 8.,
            domain: &centers,
            pixels: &truth_xy,
            obs: &test,
        };
        let mut current = Tangent::from_fit(&m, &l, &p, &seed);
        let initial = held.rms(&current.maps, &Residual::default());
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let mut info = SurfaceFitEvidence::default();
        let field = train.fit(&mut current, &mut info, &budget);
        let end = held.rms(&current.maps, &field);
        eprintln!("glued held-out {} centers {initial:.8} -> {end:.8} module RMS, {} steps, residual {:?}",test.len(),info.corner_steps,info.max_relative_defect);
        assert!(end < initial * 0.45);
        for i in 0..=n {
            let q = [14., i as f64];
            let a = field.project(&current.maps[0], q, n).unwrap();
            let b = field.project(&current.maps[1], q, n).unwrap();
            assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-9);
        }
    }

    #[test]
    fn occluded_centers_are_not_evidence_for_either_facet() {
        let n = 6;
        let maps = [
            [1., 0., 0., 0., 1., 0., 0., 0., 1.],
            [-1., 0., 6., 0., 1., 0., 0., 0., 1.],
        ];
        let f = (0..n * n).map(|i| u8::from(i % n >= 3)).collect::<Vec<_>>();
        let xy = (0..n * n)
            .map(|i| {
                eval_hom(
                    &maps[usize::from(f[i])],
                    (i % n) as f64 + 0.5,
                    (i / n) as f64 + 0.5,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        assert!(visibility(&maps, &xy, &f, n, &Residual::default(), &budget)
            .unwrap()
            .iter()
            .all(|&v| v == 1));
        assert!(cell_valid(&maps[0].map(|v| v * (-1e-5)), 0, 1, 1.));
        let mut horizon = maps[0];
        horizon[6] = -2.;
        assert!(!cell_valid(&horizon, 0, 1, 1.));
    }
}
