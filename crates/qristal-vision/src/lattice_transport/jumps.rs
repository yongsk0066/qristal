//! Optional learned corrections in **relative integer** coordinates.
//! The posterior is over pairs, including a separate out-of-dictionary bin.
//! Keep at most two alternative pairs plus the original jump. Omitted mass
//! does not vote, and never becomes extra confidence in the original jump.
use super::{
    trained_jumps::{posterior, DELTA},
    AxisEdge, LatticeTransportState,
};
use alloc::{vec, vec::Vec};
use qristal_hal::BudgetTracker;

const Q: f64 = 1024.;

#[derive(Default, Clone, Copy)]
struct Neighborhood {
    total: u32,
    bad: u32,
    average: [f64; 4],
}
impl Neighborhood {
    fn observe(&mut self, frame: [f64; 4], conflict: bool) {
        self.total += 1;
        self.bad += u32::from(conflict);
        for (dst, value) in self.average.iter_mut().zip(frame) {
            *dst += value;
        }
    }
    fn rate(self) -> f64 {
        f64::from(self.bad) / f64::from(self.total.max(1))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Mixture {
    corrections: [[i8; 2]; 2],
    mass: [u16; 3],
}

impl Mixture {
    fn new(q: &[u16; 14], swap: bool, sign: [i32; 2]) -> Self {
        let mut indices = [0; 2];
        let mut mass = [q[0], 0, 0];
        for (k, &p) in q.iter().enumerate().take(DELTA.len()).skip(1) {
            if p > mass[1] {
                indices = [k, indices[0]];
                mass = [q[0], p, mass[1]];
            } else if p > mass[2] {
                indices[1] = k;
                mass[2] = p;
            }
        }
        let corrections = indices.map(|k| {
            let [a, b] = DELTA[k];
            let mut v = [(sign[0] * a) as i8, (sign[1] * b) as i8];
            if swap {
                v.swap(0, 1);
            }
            v
        });
        Self { corrections, mass }
    }

    /// Collapse parallel pair terms into one Hessian and one force per
    /// edge. The weight is shared across u and v. The first pass uses
    /// quadratic moments, the next one majorizes smoothed Euclidean TV.
    /// This can propose correlated jumps but provides no KKT certificate.
    pub(super) fn majorize(self, error: [f64; 2], base: f64, robust: bool) -> (f64, [f64; 2]) {
        let weigh = |mass, [u, v]: [f64; 2]| {
            let w = base * (f64::from(mass) / Q);
            if robust {
                w / (0.0625 + u * u + v * v).sqrt()
            } else {
                w
            }
        };
        let mut weight = weigh(self.mass[0], error);
        let mut correction = [0.; 2];
        for (offset, mass) in self.corrections.iter().zip(&self.mass[1..]) {
            if *mass == 0 {
                continue;
            }
            let [u, v] = offset.map(f64::from);
            let w = weigh(*mass, [error[0] - u, error[1] - v]);
            weight += w;
            correction[0] += w * u;
            correction[1] += w * v;
        }
        (
            weight,
            [
                weight * error[0] - correction[0],
                weight * error[1] - correction[1],
            ],
        )
    }

    /// Exact marginalization of the L1 *cost* for the retained, quantized
    /// mass. Combine terms at the same integer, without rounding or any
    /// multiplication of marginal probabilities.
    fn expand(self, axis: usize, (i, j, d, w): AxisEdge, out: &mut Vec<AxisEdge>) {
        let mut nominal = i64::from(self.mass[0]);
        let start = out.len();
        for (offset, &m) in self.corrections.iter().zip(&self.mass[1..]) {
            if m == 0 {
                continue;
            }
            let k = i32::from(offset[axis]);
            if k == 0 {
                nominal += i64::from(m);
            } else if out.len() > start && out[start].2 == d + k {
                out[start].3 += w * i64::from(m);
            } else {
                out.push((i, j, d + k, w * i64::from(m)));
            }
        }
        if nominal > 0 {
            out.push((i, j, d, w * nominal));
        }
    }
}

pub(super) fn marginal_edges(
    state: &LatticeTransportState,
    rows: &[Mixture],
) -> [Vec<AxisEdge>; 2] {
    assert_eq!(state.edges.len(), rows.len());
    let mut axes = [0, 1].map(|_| Vec::with_capacity(rows.len() + rows.len() / 2));
    for (&(i, j, u, v, w), &row) in state.edges.iter().zip(rows) {
        row.expand(0, (i, j, u, w), &mut axes[0]);
        row.expand(1, (i, j, v, w), &mut axes[1]);
    }
    axes
}

fn determinant([a, b, c, d]: [f64; 4]) -> f64 {
    a * d - b * c
}

fn project(frame: [f64; 4], dz: [f64; 2]) -> [f64; 2] {
    let det = determinant(frame);
    if det.abs() < 0.04 {
        return dz;
    }
    let [a, b, c, d] = frame;
    let [x, y] = dz;
    [d * x - b * y, a * y - c * x].map(|s| (s / det).clamp(-20., 20.))
}

#[inline]
fn mid(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [0, 1, 2, 3].map(|k| 0.5 * (a[k] + b[k]))
}

fn predict(
    d: [i32; 2],
    w: i64,
    tree: [i32; 2],
    dz: [f64; 2],
    frames: [[f64; 4]; 2],
    stats: [Neighborhood; 2],
) -> Mixture {
    let swap = d[1].abs() > d[0].abs() || (d[1].abs() == d[0].abs() && dz[1].abs() > dz[0].abs());
    let axes = if swap { [1, 0] } else { [0, 1] };
    let sign = axes.map(|k| {
        if d[k] < 0 || (d[k] == 0 && dz[k] < 0.) {
            -1
        } else {
            1
        }
    });
    let orient = |v: [f64; 2]| [0, 1].map(|i| v[axes[i]] * f64::from(sign[i]));
    let step = orient(d.map(f64::from));
    let delta = |v: [f64; 2]| {
        let t = orient(v);
        [t[0] - step[0], t[1] - step[1]]
    };
    let [a, b] = frames;
    let [l, r] = frames.map(|v| delta(project(v, dz)));
    let [p, q] = stats;
    let m = delta(project(mid(a, b), dz));
    let z = delta(dz);
    let t = delta(tree.map(f64::from));
    let s = delta(project(mid(p.average, q.average), dz));
    let [al, ar] = frames.map(|f| determinant(f).abs());
    let features = [
        w as f64,
        step[0],
        step[1],
        m[0],
        m[1],
        z[0],
        z[1],
        t[0],
        t[1],
        l[0].min(r[0]),
        l[1].min(r[1]),
        l[0].max(r[0]),
        l[1].max(r[1]),
        s[0],
        s[1],
        p.rate().min(q.rate()),
        p.rate().max(q.rate()),
        f64::from(p.total.min(q.total)),
        f64::from(p.total.max(q.total)),
        al.min(ar),
        al.max(ar),
        (0..4).map(|k| (a[k] - b[k]).powi(2)).sum(),
        (l[0] - r[0]).powi(2) + (l[1] - r[1]).powi(2),
        f64::from(tree != d),
    ];
    Mixture::new(posterior(&features.map(|v| v as f32)), swap, sign)
}

pub(super) fn infer(
    state: &LatticeTransportState,
    budget: &BudgetTracker<'_>,
) -> Option<Vec<Mixture>> {
    let mut stats = vec![Neighborhood::default(); state.pts.len()];
    let tree = |i: usize, j: usize| {
        [0, 1].map(|c| state.tree_addresses[j][c] - state.tree_addresses[i][c])
    };
    for (k, &(i, j, u, v, _)) in state.edges.iter().enumerate() {
        if k % 512 == 0 && !budget.has_time_budget() {
            return None;
        }
        let bad = tree(i, j) != [u, v];
        stats[i].observe(state.local_frames[j], bad);
        stats[j].observe(state.local_frames[i], bad);
    }
    for row in &mut stats {
        row.average = row.average.map(|x| x / f64::from(row.total.max(1)));
    }
    let mut out = Vec::with_capacity(state.edges.len());
    for (k, &(i, j, u, v, w)) in state.edges.iter().enumerate() {
        if k % 256 == 0 && !budget.has_time_budget() {
            return None;
        }
        let dz = [0, 1].map(|c| state.z_norm[j][c] - state.z_norm[i][c]);
        out.push(predict(
            [u, v],
            w,
            tree(i, j),
            dz,
            [state.local_frames[i], state.local_frames[j]],
            [stats[i], stats[j]],
        ));
    }
    Some(out)
}

/// A separate cursor owns the capacities of this objective. Even a zero
/// primal-dual gap here says nothing about the canonical seam slack.
pub(super) enum Marginal {
    Observed(Vec<Mixture>),
    Solving(alloc::boxed::Box<super::GraphTvProgress>),
    Solved(Vec<[i32; 2]>),
}
impl Marginal {
    pub(super) fn advance(
        &mut self,
        state: &LatticeTransportState,
        init: &[[i32; 2]],
        budget: &BudgetTracker<'_>,
    ) -> Option<&[[i32; 2]]> {
        if let Self::Observed(rows) = self {
            if !budget.can_afford_us(700 + rows.len() as u64 / 8) {
                return None;
            }
            let [u, v] = marginal_edges(state, rows);
            *self = Self::Solving(alloc::boxed::Box::new(super::GraphTvProgress::with_edges(
                state,
                Some(init),
                u,
                v,
            )));
        }
        if let Self::Solving(job) = self {
            let solution = job.advance(state, Some(budget))?;
            *self = Self::Solved(if solution.dual_certified {
                solution.addresses
            } else {
                Vec::new()
            });
        }
        if let Self::Solved(x) = self {
            Some(x)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{graph_tv_cost, repair_axis_graph_tv};
    use super::*;

    #[test]
    fn truncation_omits_unsupported_mass_and_undoes_orientation() {
        let mut q = [0; 14];
        q[0] = 11;
        q[1] = 85;
        q[3] = 85;
        q[7] = 80;
        q[13] = 763;
        let m = Mixture::new(&q, true, [-1, 1]);
        assert_eq!(m.corrections, [[0, 1], [-1, 0]]);
        assert_eq!(m.mass, [11, 85, 85]);
        let (w, f) = m.majorize([0., 0.], Q, false);
        assert_eq!((w, f), (181., [85., -85.]));
        for r in [[0., 0.], [-1., 2.], [0.003, 0.49]] {
            let loss = |x: [f64; 2]| -> f64 {
                [[0., 0.], [0., 1.], [-1., 0.]]
                    .iter()
                    .zip(m.mass)
                    .map(|(d, p)| {
                        f64::from(p)
                            * (0.0625 + (x[0] - d[0]).powi(2) + (x[1] - d[1]).powi(2)).sqrt()
                    })
                    .sum()
            };
            let (w, force) = m.majorize(r, Q, true);
            for step in [
                [1., -2.],
                [0.5, 0.5],
                [0.01, -0.01],
                [-force[0] / w, -force[1] / w],
            ] {
                let up = loss(r)
                    + step[0] * force[0]
                    + step[1] * force[1]
                    + 0.5 * w * (step[0] * step[0] + step[1] * step[1]);
                assert!(up + 1e-10 >= loss([r[0] + step[0], r[1] + step[1]]));
            }
        }
    }

    #[test]
    fn exact_marginal_tv_agrees_with_enumeration_including_ties() {
        let mut seed = 177u32;
        let mut number = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as usize
        };
        for _ in 0..96 {
            let mut direct = Vec::new();
            let mut expanded = Vec::new();
            let c = number() % 2;
            for (i, j, d) in [(0, 1, 1), (1, 2, -1), (0, 2, 1)] {
                let w = (number() % 7 + 1) as i64;
                let corrections = [0, 1].map(|_| DELTA[number() % 13].map(|x| x as i8));
                let m = Mixture {
                    corrections,
                    mass: [0, 1, 2].map(|_| (number() % 8) as u16),
                };
                m.expand(c, (i, j, d, w), &mut expanded);
                for (shift, p) in [[0, 0], corrections[0], corrections[1]].iter().zip(m.mass) {
                    direct.push((i, j, d + i32::from(shift[c]), w * i64::from(p)));
                }
            }
            let mut best = i64::MAX;
            for a in -8..=8 {
                for b in -8..=8 {
                    let x = [0, a, b];
                    let cost = graph_tv_cost(&x, &direct);
                    assert_eq!(cost, graph_tv_cost(&x, &expanded));
                    best = best.min(cost);
                }
            }
            let (x, _, f, p, _, cert) = repair_axis_graph_tv(&[1, -2, 5], &expanded, 64);
            assert!(cert);
            assert_eq!(best, f);
            assert_eq!(best, graph_tv_cost(&x, &direct));
            assert_eq!(
                f,
                -expanded
                    .iter()
                    .zip(&p)
                    .map(|(e, w)| i64::from(e.2) * w)
                    .sum::<i64>()
            );
        }
    }

    #[test]
    #[ignore = "requires Q_JUMP_ORACLE from bench/training/fit_jumps.py --reference"]
    fn reference_export_exact_for_all_observed_edges() {
        use qristal_hal::{BudgetPolicy, FixedClock};
        use std::io::Read;
        let mut input = std::io::BufReader::new(
            std::fs::File::open(std::env::var_os("Q_JUMP_ORACLE").unwrap()).unwrap(),
        );
        fn word(r: &mut impl Read) -> i32 {
            let mut dst = [0; 4];
            r.read_exact(&mut dst).unwrap();
            i32::from_le_bytes(dst)
        }
        let b = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let mut observed = 0;
        for n in 0..word(&mut input) {
            let vertices = word(&mut input) as usize;
            let count = word(&mut input);
            let mut state = LatticeTransportState {
                rough_n: 21,
                pitch_px: 7.,
                tl_center: [0.; 2],
                basis: [1., 0., 0., 1.],
                finder_rings: vec![],
                pts: vec![[0.; 2]; vertices],
                z_norm: vec![],
                local_frames: vec![],
                tree_addresses: vec![],
                component: vec![],
                edges: vec![],
                tree_conflicts: 0,
            };
            for _ in 0..vertices {
                let mut next = || {
                    let mut a = [0; 8];
                    input.read_exact(&mut a).unwrap();
                    f64::from_le_bytes(a)
                };
                state.z_norm.push([next(), next()]);
                state.local_frames.push([next(), next(), next(), next()]);
                state.tree_addresses.push([next() as i32, next() as i32]);
            }
            for _ in 0..count {
                state.edges.push((
                    word(&mut input) as usize,
                    word(&mut input) as usize,
                    word(&mut input),
                    word(&mut input),
                    i64::from(word(&mut input)),
                ));
            }
            for (i, m) in infer(&state, &b).unwrap().into_iter().enumerate() {
                let mut dst = [0; 10];
                input.read_exact(&mut dst).unwrap();
                let mut expected = [0; 10];
                for (a, v) in expected.chunks_exact_mut(2).zip(m.mass) {
                    a.copy_from_slice(&v.to_le_bytes());
                }
                for (a, v) in expected[6..]
                    .iter_mut()
                    .zip(m.corrections.into_iter().flatten())
                {
                    *a = v as u8;
                }
                assert_eq!(dst, expected, "graph {n} edge {i}");
                observed += 1;
            }
        }
        assert!(observed >= 1_685_968);
        assert_eq!(input.read(&mut [0]).unwrap(), 0);
        eprintln!("{observed} edges including edges excluded from training");
    }
}
