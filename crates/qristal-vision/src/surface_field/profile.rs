//! Variable projection at a frozen optical linearization. The same operator
//! is used for addressed corners and phase observations. No full projector,
//! Jacobian normal equations, or dense surface inverse is formed.
//!
//! With Q = sqrt(W) J T orthonormal and D = sqrt(W) B, minimize
//! ||r - Q a - D u||² + lambda ||a||² + u' L u (r is whitened).
//! The trust region is in units of observed displacement, not raw H entries.
//! Changing coordinates to a' = a + Q' D u ALSO changes the prior to
//! lambda ||a' - Q' D u||². Eliminating a with that prior gives the Schur
//! operator D' [I - QQ'/(1+lambda)] D + L. The residual stencil is local.
//! Only the thin factor Q communicates across a cut in the residual graph.
use alloc::{vec, vec::Vec};
use qristal_hal::BudgetTracker;
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn axpy(dst: &mut [f64], a: f64, y: &[f64]) {
    for (d, x) in dst.iter_mut().zip(y) {
        *d += a * x;
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Stencil {
    pub node: [usize; 4],
    pub weight: [f64; 4],
}
impl Stencil {
    pub fn bilinear(p: [f64; 2], size: f64, n: usize, axis: usize) -> Self {
        let map = |x: f64| {
            let u = x.clamp(0., size) * (n - 1) as f64 / size;
            let i = (u.floor() as usize).min(n - 2);
            (i, u - i as f64)
        };
        let (x, dx) = map(p[0]);
        let (y, dy) = map(p[1]);
        let j = 2 * (x + y * n) + axis;
        Self {
            node: [j, j + 2, j + 2 * n, j + 2 * n + 2],
            weight: [
                (1. - dx) * (1. - dy),
                dx * (1. - dy),
                (1. - dx) * dy,
                dx * dy,
            ],
        }
    }
    #[inline]
    pub fn eval(&self, x: &[f64]) -> f64 {
        let mut s = 0.;
        for i in 0..4 {
            s += self.weight[i] * x[self.node[i]];
        }
        s
    }
}
/// Independent scalar observations. The two image components may have
/// different confidences or one may be entirely absent.
pub(crate) struct Linearization {
    cols: Vec<Vec<f64>>,
    target: Vec<f64>,
    rows: Vec<Stencil>,
    n: usize,
    edges: Vec<(usize, usize, f64)>,
}
pub(crate) struct Step {
    pub delta: Vec<f64>,
    pub residual: Vec<f64>,
    pub iterations: usize,
    pub condition: f64,
    pub relative_defect: f64,
    pub predicted_gain: f64,
}
struct Column {
    values: Vec<f64>,
    map: Vec<f64>,
    norm2: f64,
}
struct Basis {
    cols: Vec<Column>,
    condition: f64,
}
impl Basis {
    /// Scale then twice reorthogonalize with pivoting. The *unregularized*
    /// observation map must identify the requested tangent. Returning None
    /// leaves the previous complete model intact. Never count a prior row.
    fn new(columns: Vec<Vec<f64>>, budget: &BudgetTracker<'_>) -> Option<Self> {
        let d = columns.len();
        if d == 0 || columns[0].len() < d {
            return None;
        }
        let mut norms = Vec::new();
        let mut cols = Vec::with_capacity(d);
        for (k, mut values) in columns.into_iter().enumerate() {
            if !budget.has_time_budget() {
                return None;
            }
            let norm = dot(&values, &values).sqrt();
            if !norm.is_finite() || norm < 1e-12 {
                return None;
            }
            norms.push(norm);
            for x in &mut values {
                *x /= norm;
            }
            let mut map = vec![0.; d];
            map[k] = 1.;
            cols.push(Column {
                values,
                map,
                norm2: 1.,
            });
        }
        let mut frob = 0.;
        for k in 0..d {
            if !budget.has_time_budget() {
                return None;
            }
            let id = (k..d).max_by(|&i, &j| cols[i].norm2.total_cmp(&cols[j].norm2))?;
            cols.swap(k, id);
            let (prev, rest) = cols.split_at_mut(k);
            let (cur, trailing) = rest.split_first_mut()?;
            // A full second pass on the elected pivot controls drift on
            // nearly parallel crease covectors.
            for p in prev {
                let a = dot(&cur.values, &p.values);
                axpy(&mut cur.values, -a, &p.values);
                axpy(&mut cur.map, -a, &p.map);
            }
            let norm = dot(&cur.values, &cur.values).sqrt();
            if !norm.is_finite() || norm <= 1e-8 {
                return None;
            }
            for x in cur.values.iter_mut().chain(&mut cur.map) {
                *x /= norm;
            }
            frob += dot(&cur.map, &cur.map);
            for c in trailing {
                let a = dot(&c.values, &cur.values);
                axpy(&mut c.values, -a, &cur.values);
                axpy(&mut c.map, -a, &cur.map);
                c.norm2 = dot(&c.values, &c.values);
            }
        }
        // ||J_scaled||_F ||J_scaled^+||_F, an estimate from float factors.
        let condition = (d as f64 * frob).sqrt();
        if !condition.is_finite() || condition > 1e7 {
            return None;
        }
        for col in &mut cols {
            for (t, s) in col.map.iter_mut().zip(&norms) {
                *t /= s;
            }
        }
        Some(Self { cols, condition })
    }
    fn project_out(&self, work: &mut [f64], trust: f64, coeff: &mut [f64]) {
        for (i, col) in self.cols.iter().enumerate() {
            coeff[i] = dot(&col.values, work) / (1. + trust);
        }
        for (col, &a) in self.cols.iter().zip(coeff.iter()) {
            axpy(work, -a, &col.values);
        }
    }
}
/// Restricted case of the profiled problem with no residual mesh variables.
/// A fit still needs full unregularised tangent rank. Keep the exact same
/// column scaling and pivot guards as the surface and hinge solvers.
pub(crate) fn fit_tangent<const D: usize>(
    rows: &[([f64; D], f64)],
    weights: &[f64],
    budget: &BudgetTracker<'_>,
) -> Option<([f64; D], f64)> {
    if D == 0 || rows.len() < D + 2 || weights.len() != rows.len() {
        return None;
    }
    let mut jac = (0..D)
        .map(|_| Vec::with_capacity(rows.len()))
        .collect::<Vec<_>>();
    let mut target = Vec::with_capacity(rows.len());
    for (i, ((j, y), &w)) in rows.iter().zip(weights).enumerate() {
        if (i % 256 == 0 && !budget.has_time_budget()) || !w.is_finite() || w < 0. || !y.is_finite()
        {
            return None;
        }
        let s = w.sqrt();
        for (col, &v) in jac.iter_mut().zip(j) {
            col.push(v * s);
        }
        target.push(y * s);
    }
    let basis = Basis::new(jac, budget)?;
    let mut delta = [0.; D];
    for c in basis.cols {
        axpy(&mut delta, dot(&c.values, &target), &c.map);
    }
    delta
        .iter()
        .all(|x| x.is_finite())
        .then_some((delta, basis.condition))
}

impl Linearization {
    pub fn new(d: usize, n: usize, capacity: usize) -> Self {
        Self {
            cols: (0..d).map(|_| Vec::with_capacity(capacity)).collect(),
            target: Vec::with_capacity(capacity),
            rows: Vec::with_capacity(capacity),
            n,
            edges: Vec::new(),
        }
    }
    pub fn add(&mut self, j: &[f64], mut row: Stencil, r: f64, w: f64) {
        if w <= 0. {
            return;
        }
        debug_assert_eq!(j.len(), self.cols.len());
        let s = w.sqrt();
        for (col, &v) in self.cols.iter_mut().zip(j) {
            col.push(v * s);
        }
        self.target.push(r * s);
        for x in &mut row.weight {
            *x *= s;
        }
        self.rows.push(row);
    }
    pub fn link(&mut self, i: usize, j: usize, w: f64) {
        if w > 0. {
            self.edges.push((i, j, w));
        }
    }
    pub fn solve(
        mut self,
        trust: f64,
        anchor: f64,
        max_iter: usize,
        budget: &BudgetTracker<'_>,
    ) -> Option<Step> {
        let d = self.cols.len();
        if trust < 0.
            || anchor <= 0.
            || self.n == 0
            || self.rows.len() < d + 2
            || !budget.has_time_budget()
        {
            return None;
        }
        let basis = Basis::new(core::mem::take(&mut self.cols), budget)?;
        let mut diag = vec![anchor; self.n];
        for &(i, j, w) in &self.edges {
            diag[i] += w;
            diag[j] += w;
        }
        for r in &self.rows {
            for k in 0..4 {
                diag[r.node[k]] += r.weight[k] * r.weight[k];
            }
        }
        let mut coef = vec![0.; d];
        let mut tmp = self.target.clone();
        let mut y = vec![0.; self.n];
        let back = |t: &[f64], z: &mut [f64]| {
            for (r, &v) in self.rows.iter().zip(t) {
                for i in 0..4 {
                    z[r.node[i]] += v * r.weight[i];
                }
            }
        };
        basis.project_out(&mut tmp, trust, &mut coef);
        back(&tmp, &mut y);
        let rhs = y.clone();
        let apply = |x: &[f64], z: &mut [f64], work: &mut [f64], a: &mut [f64]| {
            for (u, &v) in z.iter_mut().zip(x) {
                *u = anchor * v;
            }
            for &(i, j, w) in &self.edges {
                let v = w * (x[i] - x[j]);
                z[i] += v;
                z[j] -= v;
            }
            for (u, r) in work.iter_mut().zip(&self.rows) {
                *u = r.eval(x);
            }
            basis.project_out(work, trust, a);
            back(work, z);
        };
        let mut u = vec![0.; self.n];
        let mut p = y.iter().zip(&diag).map(|(a, b)| a / b).collect::<Vec<_>>();
        let mut ap = vec![0.; self.n];
        let mut rho = dot(&p, &y);
        let ref2 = dot(&rhs, &rhs).max(1e-16);
        let mut iterations = 0;
        while iterations < max_iter && dot(&y, &y) > ref2 * 1e-10 {
            if !budget.has_time_budget() {
                return None;
            }
            apply(&p, &mut ap, &mut tmp, &mut coef);
            let curvature = dot(&p, &ap);
            if curvature <= 0. || !curvature.is_finite() {
                return None;
            }
            let a = rho / curvature;
            axpy(&mut u, a, &p);
            axpy(&mut y, -a, &ap);
            let next = y.iter().zip(&diag).map(|(v, s)| v * v / s).sum::<f64>();
            for ((pk, v), s) in p.iter_mut().zip(&y).zip(&diag) {
                *pk = v / s + next / rho * *pk;
            }
            rho = next;
            iterations += 1;
        }
        if !budget.has_time_budget() {
            return None;
        }
        apply(&u, &mut ap, &mut tmp, &mut coef);
        axpy(&mut ap, -1., &rhs);
        let defect = (dot(&ap, &ap) / ref2).sqrt();
        for ((v, &t), r) in tmp.iter_mut().zip(&self.target).zip(&self.rows) {
            *v = t - r.eval(&u);
        }
        basis.project_out(&mut tmp, trust, &mut coef);
        let after = dot(&tmp, &tmp)
            + trust * dot(&coef, &coef)
            + anchor * dot(&u, &u)
            + self
                .edges
                .iter()
                .map(|&(i, j, w)| w * (u[i] - u[j]).powi(2))
                .sum::<f64>();
        let predicted_gain = dot(&self.target, &self.target) - after;
        if !(predicted_gain > 0. && defect.is_finite()) {
            return None;
        }
        let mut delta = vec![0.; d];
        for (c, a) in basis.cols.iter().zip(coef) {
            axpy(&mut delta, a, &c.map);
        }
        Some(Step {
            delta,
            residual: u,
            iterations,
            relative_defect: defect,
            condition: basis.condition,
            predicted_gain,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_hal::{linalg::householder_qr_rank_and_solve, BudgetPolicy, FixedClock};
    #[test]
    fn weighted_schur_matches_seventy_augmented_systems_and_reparameterized_prior() {
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let mut seed = 73393u64;
        let mut value = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / 2147483648.) * 2. - 1.
        };
        let mut worst_step = 0.0f64;
        let mut worst_dot = 0.0f64;
        let mut worst_cost = 0.0f64;
        for test in 0..70 {
            let n = 2 + test % 4;
            let rows = 14 + test % 7;
            let trust = [0., 0.1, 1., 4.][test % 4];
            let anchor = 0.35;
            let mut m = Linearization::new(n, 4, rows);
            for i in 0..rows {
                let mut j = (0..n).map(|_| value()).collect::<Vec<_>>();
                j[0] *= 1000.;
                let w = if i == 0 { 0. } else { 0.1 + value().abs() };
                m.add(
                    &j,
                    Stencil {
                        node: [0, 1, 2, 3],
                        weight: [1., value(), value(), value()],
                    },
                    value(),
                    w,
                );
            }
            for i in 1..4 {
                m.link(i - 1, i, 0.17);
            }
            let basis = Basis::new(m.cols.clone(), &budget).unwrap();
            let mut other = vec![0.; n];
            let mut v = m
                .rows
                .iter()
                .map(|x| x.weight[test % 4])
                .collect::<Vec<_>>();
            basis.project_out(&mut v, 0., &mut other);
            for c in &basis.cols {
                worst_dot = worst_dot.max(dot(&c.values, &v).abs());
            }
            // Independent augmented least squares in the ORIGINAL raw
            // projective coordinates. ||a||² = ||sqrt(W) J delta||².
            let rows = m.target.len();
            let mut system = Vec::new();
            let mut rhs = Vec::new();
            for i in 0..rows {
                system.extend(m.cols.iter().map(|x| x[i]));
                system.extend(m.rows[i].weight);
                rhs.push(m.target[i]);
                system.extend(m.cols.iter().map(|x| x[i] * f64::sqrt(trust)));
                system.extend([0.; 4]);
                rhs.push(0.);
            }
            for i in 0..4 {
                let mut a = vec![0.; n + 4];
                a[n + i] = f64::sqrt(anchor);
                system.extend(a);
                rhs.push(0.);
            }
            for &(i, j, w) in &m.edges {
                let mut a = vec![0.; n + 4];
                a[n + i] = w.sqrt();
                a[n + j] = -w.sqrt();
                system.extend(a);
                rhs.push(0.);
            }
            let (rank, ref_sol) =
                householder_qr_rank_and_solve(&system, rhs.len(), n + 4, &rhs, 1e-12);
            assert_eq!(rank, n + 4);
            let prof = m.solve(trust, anchor, 18, &budget).unwrap();
            assert!(prof.relative_defect < 1e-8);
            let sol = [prof.delta, prof.residual].concat();
            for (a, b) in sol.iter().zip(&ref_sol) {
                worst_step = worst_step.max((a - b).abs());
            }
            let cost = system
                .chunks_exact(n + 4)
                .zip(&rhs)
                .map(|(r, y)| (dot(r, &sol) - y).powi(2))
                .sum::<f64>();
            worst_cost = worst_cost.max((cost + prof.predicted_gain - dot(&rhs, &rhs)).abs());
        }
        eprintln!("70 weighted cases: max step {worst_step:e}, orthogonality {worst_dot:e}, objective {worst_cost:e}");
        assert!(worst_step < 2e-9 && worst_dot < 2e-11 && worst_cost < 2e-9);
    }
    #[test]
    fn invisible_or_repeated_coordinates_do_not_acquire_rank_from_regularization() {
        let clock = FixedClock(0);
        let budget = BudgetTracker::new(&clock, BudgetPolicy::realtime_16ms());
        let mut m = Linearization::new(2, 4, 8);
        for i in 0..8 {
            let (p, w) = if i == 0 {
                ([1., -1.], 0.)
            } else {
                ([1., 1.], 1.)
            };
            m.add(
                &p,
                Stencil {
                    node: [0, 1, 2, 3],
                    weight: [1., 0., 0., 0.],
                },
                2.,
                w,
            );
        }
        assert!(m.solve(1., 1., 4, &budget).is_none());
        let abort = core::sync::atomic::AtomicBool::new(true);
        let stopped =
            BudgetTracker::with_abort(&clock, BudgetPolicy::realtime_42ms(), Some(&abort));
        assert!(Basis::new(vec![vec![1., 2.], vec![2., 1.]], &stopped).is_none());
    }
}
