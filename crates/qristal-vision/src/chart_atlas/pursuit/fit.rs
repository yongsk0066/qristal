//! An adaptive basis for globally glued straight creases. During pursuit
//! each added mode is orthogonalized against the current homogeneous
//! chart, then both the coefficients and the line itself are re-fitted.
//! The regularized system proposes geometry. Its rank is never reported
//! as the rank of the observations.
use super::{Point, Tracker};
use alloc::{vec, vec::Vec};
use qristal_hal::linalg::{solve_damped_linear_system, solve_damped_pair_3};

const MAX: usize = 3;
pub(super) const DIM: usize = 8 + 5 * MAX;
type Triple = [f64; 3];
type Basis = [f64; MAX + 3];

#[derive(Clone, Copy)]
pub(super) struct Map {
    pub n: usize,
    pub count: usize,
    pub center: Point,
    pub scale: f64,
    pub lines: [Triple; MAX],
    pub coef: [Triple; MAX + 3],
}

#[derive(Clone, Copy)]
struct Row {
    pos: Point,
    obs: Point,
    basis: Basis,
    error: Point,
    w: f64,
    robust: f64,
}

pub(super) struct System<const D: usize> {
    upper: [[f64; D]; D],
    rhs: [f64; D],
}

impl<const D: usize> System<D> {
    pub fn new() -> Self {
        Self {
            upper: [[0.; D]; D],
            rhs: [0.; D],
        }
    }
    #[inline(always)]
    fn accumulate(&mut self, i: usize, j: &[f64; DIM], res: f64, weight: f64, power: f64) {
        if j[i] != 0. {
            self.rhs[i] += j[i] * weight * res;
            let gain = j[i] * power;
            let row = &mut self.upper[i];
            for k in i..D {
                row[k] += j[k] * gain;
            }
        }
    }

    #[inline]
    pub fn add(&mut self, j: &[f64; DIM], res: f64, weight: f64, power: f64) {
        for i in 0..D {
            self.accumulate(i, j, res, weight, power);
        }
    }

    // An observed point contributes two rows. Expose the fixed triangular
    // extents to the compiler and finish both contributions while the
    // same destination row is hot. Each entry still sees x then y, in
    // point order, with the same rounding as two calls to add().
    #[inline]
    fn add_point(&mut self, j: &[[f64; DIM]; 2], error: Point, weight: f64) {
        const {
            assert!(D <= 18);
        } // 8 pose parameters and up to two fitted hinges
        macro_rules! rows {
            ($($i:literal),*) => {
                $(if $i < D {
                    for (row, e) in j.iter().zip(error) {
                        self.accumulate($i,row,e,weight,weight);
                    }
                })*
            }
        }
        rows!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17);
    }

    pub fn solve(mut self, prior: impl Fn(usize) -> (f64, f64)) -> Option<Vec<f64>> {
        for i in 0..D {
            for k in 0..i {
                self.upper[i][k] = self.upper[k][i];
            }
            let (diagonal, offset) = prior(i);
            self.upper[i][i] += diagonal;
            self.rhs[i] -= offset;
        }
        solve_damped_linear_system(self.upper.as_flattened(), &self.rhs, D, 0.)
            .filter(|x| x.iter().all(|v| v.is_finite()))
    }
}

#[inline]
pub(super) fn dot([a, b]: Point, [x, y]: Point) -> f64 {
    a * x + b * y
}
impl Map {
    #[inline]
    pub fn local(&self, [x, y]: Point) -> Point {
        [x / self.n as f64 - 0.5, y / self.n as f64 - 0.5]
    }
    #[inline]
    pub fn sensor(&self, p: Point) -> Point {
        [
            p[0] * self.scale + self.center[0],
            p[1] * self.scale + self.center[1],
        ]
    }
    #[inline]
    pub fn basis(&self, p: Point) -> Basis {
        let mut v = [p[0], p[1], 1., 0., 0., 0.];
        for k in 0..self.count {
            let [x, y, t] = self.lines[k];
            v[3 + k] = (dot(p, [x, y]) + t).max(0.);
        }
        v
    }
    #[inline]
    pub fn eval(&self, v: &Basis) -> Option<(Point, f64)> {
        let mut h = [0.; 3];
        for (&b, r) in v.iter().zip(&self.coef).take(3 + self.count) {
            for a in 0..3 {
                h[a] += b * r[a];
            }
        }
        let [x, y, w] = h;
        let w = (w >= 0.09 && x.is_finite() && y.is_finite() && w.is_finite()).then_some(w)?;
        Some(([x / w, y / w], w))
    }
    pub fn point(&self, p: Point) -> Option<(Point, f64)> {
        let (v, w) = self.eval(&self.basis(self.local(p)))?;
        Some((self.sensor(v), w))
    }
    pub fn append(&self, line: Triple, jump: Triple) -> Self {
        let mut m = *self;
        m.lines[m.count] = line;
        m.coef[3 + m.count] = jump;
        m.count += 1;
        m
    }
    pub fn derivative(
        &self,
        p: Point,
        b: &Basis,
        q: Point,
        w: f64,
        affine: bool,
    ) -> [[f64; DIM]; 2] {
        let mut a = [[0.; DIM]; 2];
        for (k, &s) in b.iter().enumerate().take(3 + self.count) {
            let j = k * 3 - usize::from(k >= 3);
            let v = s / w;
            a[0][j] = v;
            a[1][j + 1] = v;
            if k != 2 && !affine {
                a[0][j + 2] = -v * q[0];
                a[1][j + 2] = -v * q[1];
            }
            if k >= 3 && s > 0. {
                let i = k - 3;
                let d = 8 + 3 * self.count + 2 * i;
                let [x, y, _] = self.lines[i];
                let r = self.coef[k];
                for t in 0..2 {
                    let normal = (r[t] - q[t] * r[2]) / w;
                    a[t][d] = normal * (p[1] * x - p[0] * y);
                    a[t][d + 1] = normal;
                }
            }
        }
        a
    }
    pub fn update(&mut self, step: &[f64], gain: f64) {
        let d = 8 + 3 * self.count;
        let mut ratio = 1.0f64;
        for s in step[d..].chunks_exact(2) {
            ratio = ratio.max(s[0].abs() / 0.16).max(s[1].abs() / 0.052);
        }
        let g = gain / ratio;
        for (k, &v) in step[..d].iter().enumerate() {
            let j = k + usize::from(k >= 8);
            self.coef[j / 3][j % 3] += v * g;
        }
        for (r, s) in self.lines.iter_mut().zip(step[d..].chunks_exact(2)) {
            let (sin, cos) = (g * s[0]).sin_cos();
            *r = [
                r[0] * cos - r[1] * sin,
                r[1] * cos + r[0] * sin,
                r[2] + g * s[1],
            ];
        }
    }

    fn linearize(&self, rows: &mut [Row], errors: &mut [f64], budget: &Tracker<'_>) -> Option<()> {
        for (i, r) in rows.iter_mut().enumerate() {
            if i % 512 == 0 && !budget.can_afford_us(400) {
                return None;
            }
            r.basis = self.basis(r.pos);
            let (v, w) = self.eval(&r.basis)?;
            r.w = w;
            r.error = [r.obs[0] - v[0], r.obs[1] - v[1]];
            errors[i] = dot(r.error, r.error).sqrt() * self.n as f64;
        }
        let m = errors.len() / 2;
        let (low, mid, _) = errors.select_nth_unstable_by(m, f64::total_cmp);
        let median = if low.len() * 2 == rows.len() {
            0.5 * (*mid + low.iter().copied().fold(0., f64::max))
        } else {
            *mid
        };
        let scale = (median * 1.4).clamp(0.23, 2.5) / self.n as f64;
        for r in rows {
            r.robust = 1. / (1. + dot(r.error, r.error) / (scale * scale));
        }
        Some(())
    }

    fn refine<const D: usize>(
        &mut self,
        rows: &mut [Row],
        errors: &mut [f64],
        budget: &Tracker<'_>,
        steps: &mut usize,
    ) -> Option<()> {
        let d = 8 + 3 * self.count;
        for iter in 0..8 {
            self.linearize(rows, errors, budget)?;
            let mut sys = System::<D>::new();
            for (i, r) in rows.iter().enumerate() {
                if i % 256 == 0 && !budget.can_afford_us(400) {
                    return None;
                }
                let q = [r.obs[0] - r.error[0], r.obs[1] - r.error[1]];
                let j = self.derivative(r.pos, &r.basis, q, r.w, self.count == 0 && iter < 2);
                sys.add_point(&j, r.error, r.robust);
            }
            let step = sys.solve(|i| {
                if i >= d {
                    return (0.002, 0.);
                }
                let k = i + usize::from(i >= 8);
                let weight = if k % 3 == 2 {
                    if k < 8 {
                        0.12
                    } else {
                        0.08
                    }
                } else {
                    0.0001
                };
                (weight, weight * self.coef[k / 3][k % 3])
            })?;
            self.update(&step, 1.);
            *steps += 1;
            if iter >= 3 && step.iter().map(|x| x * x).sum::<f64>() < 1e-12 {
                break;
            }
        }
        self.linearize(rows, errors, budget)
    }

    /// A reusable crease seed. The caller can propose a third bend from
    /// boundary observations without modifying the seed's correspondences.
    pub fn fit(
        z: &[[i32; 2]],
        p: &[Point],
        n: usize,
        budget: &Tracker<'_>,
    ) -> Option<(Self, usize)> {
        if z.len() != p.len() || z.len() < 12 || n == 0 {
            return None;
        }
        let mut center = [0.; 2];
        for v in p {
            center[0] += v[0];
            center[1] += v[1];
        }
        let center = center.map(|v| v / p.len() as f64);
        let spread = p
            .iter()
            .map(|v| (v[0] - center[0]).powi(2) + (v[1] - center[1]).powi(2))
            .sum::<f64>();
        let scale = 2.5 * (spread / p.len() as f64).sqrt();
        if !scale.is_finite() || scale <= 1e-5 {
            return None;
        }
        let mut m = Self {
            n,
            count: 0,
            center,
            scale,
            lines: [[0.; 3]; 3],
            coef: [[0.; 3]; 6],
        };
        let (mut h, mut a, mut b) = ([0.; 9], [0.; 3], [0.; 3]);
        let mut rows = Vec::with_capacity(p.len());
        for (&at, &px) in z.iter().zip(p) {
            let pos = m.local(at.map(f64::from));
            let v = [pos[0], pos[1], 1.];
            let obs = [(px[0] - center[0]) / scale, (px[1] - center[1]) / scale];
            for i in 0..3 {
                for j in 0..3 {
                    h[3 * i + j] += v[i] * v[j];
                }
                a[i] += obs[0] * v[i];
                b[i] += obs[1] * v[i];
            }
            rows.push(Row {
                pos,
                obs,
                basis: [0.; 6],
                error: [0.; 2],
                w: 1.,
                robust: 1.,
            });
        }
        let (x, y) = solve_damped_pair_3(h, a, b, 0.)?;
        for i in 0..3 {
            m.coef[i] = [x[i], y[i], f64::from(i == 2)];
        }
        let mut steps = 0;
        let mut errors = vec![0.; p.len()];
        m.refine::<8>(&mut rows, &mut errors, budget, &mut steps)?;
        m = m.append(best_line::<3>(&rows, budget)?, [0.; 3]);
        m.refine::<13>(&mut rows, &mut errors, budget, &mut steps)?;
        m = m.append(best_line::<4>(&rows, budget)?, [0.; 3]);
        m.refine::<18>(&mut rows, &mut errors, budget, &mut steps)?;
        Some((m, steps))
    }
}

// For each normal, one prefix scan over projected points suffices to
// evaluate *all* offsets. The score fits a jump only in the complement
// of the current chart span, not an independent plane per side.
#[derive(Clone, Copy)]
struct Moment<const K: usize> {
    sq: [f64; 3],
    cov: [[f64; 2]; K],
    err: [[f64; 2]; 2],
}
impl<const K: usize> Moment<K> {
    fn zero() -> Self {
        Self {
            sq: [0.; 3],
            cov: [[0.; 2]; K],
            err: [[0.; 2]; 2],
        }
    }
    fn add(&mut self, b: &Self) {
        for (v, d) in self.sq.iter_mut().zip(b.sq) {
            *v += d;
        }
        for i in 0..K {
            for j in 0..2 {
                self.cov[i][j] += b.cov[i][j];
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                self.err[i][j] += b.err[i][j];
            }
        }
    }
    fn insert(&mut self, r: &Row, u: f64) {
        let rho = r.robust / (r.w * r.w);
        let s = rho * u;
        self.sq[0] += rho;
        self.sq[1] += s;
        self.sq[2] += s * u;
        for i in 0..K {
            self.cov[i][0] += rho * r.basis[i];
            self.cov[i][1] += s * r.basis[i];
        }
        for j in 0..2 {
            let v = r.error[j] * r.robust / r.w;
            self.err[j][0] += v;
            self.err[j][1] += v * u;
        }
    }
}

fn best_line<const K: usize>(rows: &[Row], budget: &Tracker<'_>) -> Option<Triple> {
    const A: usize = 32;
    const C: usize = 27;
    const HALF: f64 = 0.46;
    const DX: f64 = 2. * HALF / (C - 1) as f64;
    const REG: f64 = 1e-4;
    let mut h = [[0.; K]; K];
    let mut g = [[0.; K]; 2];
    for r in rows {
        for i in 0..K {
            let v = r.basis[i] * r.robust / r.w;
            for j in 0..K {
                h[i][j] += v * r.basis[j] / r.w;
            }
            for (axis, e) in g.iter_mut().zip(r.error) {
                axis[i] += v * e;
            }
        }
    }
    let mut inv = [[0.; K]; K];
    for i in 0..K {
        let mut rhs = [0.; K];
        rhs[i] = 1.;
        inv[i].copy_from_slice(&solve_damped_linear_system(h.as_flattened(), &rhs, K, REG)?);
    }
    let mut best = 0.;
    let mut line = None;
    for a in 0..A {
        if a % 4 == 0 && !budget.can_afford_us(450) {
            return None;
        }
        let (y, x) = (a as f64 * core::f64::consts::PI / A as f64).sin_cos();
        let mut bins = [Moment::<K>::zero(); C];
        for r in rows {
            let u = dot(r.pos, [x, y]);
            let index = ((HALF - u) / DX).ceil() as usize;
            if index < C {
                bins[index].insert(r, u);
            }
        }
        let mut prefix = Moment::<K>::zero();
        for (j, b) in bins.iter().enumerate() {
            prefix.add(b);
            let t = j as f64 * DX - HALF;
            let mut mass = prefix.sq[2] + t * (2. * prefix.sq[1] + t * prefix.sq[0]);
            let a = prefix.cov.map(|v| v[0] * t + v[1]);
            let mut v = prefix.err.map(|z| z[0] * t + z[1]);
            for i in 0..K {
                let beta = inv[i].iter().zip(a).map(|(u, w)| u * w).sum::<f64>();
                mass -= beta * (a[i] + REG * beta);
                for h in 0..2 {
                    v[h] -= beta * g[h][i];
                }
            }
            let score = dot(v, v) / (mass.max(0.) + 0.018);
            if score > best {
                best = score;
                line = Some([x, y, t]);
            }
        }
    }
    line
}

impl Map {
    /// Each active line changes the homogeneous coefficient matrix by
    /// exactly jump * line^T in the chart's common scale.
    pub fn face(&self, p: Point) -> usize {
        let x = self.local(p);
        let mut bits = 0;
        for k in 0..self.count {
            let [a, b, c] = self.lines[k];
            if dot(x, [a, b]) + c > 0. {
                bits |= 1 << k;
            }
        }
        bits
    }

    pub fn transform(&self, active: usize) -> [f64; 9] {
        let mut h = [0.; 9];
        let n = self.n as f64;
        for j in 0..3 {
            let mut x = self.coef[0][j];
            let mut y = self.coef[1][j];
            let mut c = self.coef[2][j];
            for k in 0..self.count {
                if (active >> k) & 1 == 0 {
                    continue;
                }
                let [a, b, d] = self.lines[k];
                let v = self.coef[k + 3][j];
                x += a * v;
                y += b * v;
                c += d * v;
            }
            h[3 * j..3 * j + 3].copy_from_slice(&[x / n, y / n, c - 0.5 * (x + y)]);
        }
        for i in 0..6 {
            h[i] = self.scale * h[i] + self.center[i / 3] * h[6 + i % 3];
        }
        h
    }
}

#[cfg(test)]
mod system_tests {
    use super::*;
    #[test]
    fn paired_updates_preserve_every_normal_equation_entry() {
        fn check<const D: usize>() {
            let mut old = System::<D>::new();
            let mut new = System::<D>::new();
            for i in 0..175 {
                let j = core::array::from_fn(|r| {
                    core::array::from_fn(|k| {
                        let v = (k * 17 + i * 257 + r * 883) % 101;
                        if v % 3 == 0 {
                            0.
                        } else {
                            (v as f64 - 51.) / 9.
                        }
                    })
                });
                let e = [(i as f64 - 75.) / 3., (98. - i as f64) / 7.];
                let weight = 2. / (i + 1) as f64;
                for (row, r) in j.iter().zip(e) {
                    old.add(row, r, weight, weight);
                }
                new.add_point(&j, e, weight);
                assert_eq!(new.rhs.map(f64::to_bits), old.rhs.map(f64::to_bits));
                assert_eq!(
                    new.upper.map(|r| r.map(f64::to_bits)),
                    old.upper.map(|r| r.map(f64::to_bits))
                );
            }
        }
        check::<8>();
        check::<13>();
        check::<18>();
    }
}
