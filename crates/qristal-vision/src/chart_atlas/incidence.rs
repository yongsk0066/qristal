//! Incidence belongs to the topology hypothesis. The numerical rank of an
//! almost-concurrent unconstrained line fit is not a topology estimator.
use super::{householder_qr_rank_and_solve, CreaseLine};
use alloc::{vec, vec::Vec};

#[derive(Clone, Debug)]
pub(super) struct Vertex {
    pub point: [f64; 2],
    pub edges: Vec<usize>,
    pub residual: f64,
}

/// A small, supported fundamental cycle may be the star of a SINGLE
/// interior vertex. An active boundary through two such vertices must
/// use both. Do not project a hole, a strip of parallel lines, or a
/// general polygonal cycle onto a concurrent pencil by fiat.
pub(super) fn synchronize(
    tree: &mut [CreaseLine],
    extra: &mut [CreaseLine],
    paths: &[Vec<usize>],
    sites: &[Vec<[f64; 2]>],
    n: usize,
) -> Vec<Vertex> {
    let edges = tree.iter().chain(extra.iter()).copied().collect::<Vec<_>>();
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut incidents = vec![Vec::<[f64; 2]>::new(); edges.len()];
    let mut lifted = edges.clone();
    'cycle: for (k, e) in extra.iter().enumerate() {
        let mut ids = vec![tree.len() + k];
        let a = &paths[e.parent_facet];
        let b = &paths[e.child_facet];
        for &i in a.iter().chain(b) {
            if a.contains(&i) != b.contains(&i) {
                ids.push(i);
            }
        }
        if !(3..=8).contains(&ids.len()) {
            continue;
        }
        let (mut xx, mut xy, mut yy, mut sx, mut sy) = (0., 0., 0., 0., 0.);
        let mut faces = Vec::new();
        for &i in &ids {
            let l = edges[i];
            let den = l.nu * l.nu + l.nv * l.nv;
            if den < 1e-12 || !den.is_finite() {
                continue 'cycle;
            }
            xx += l.nu * l.nu / den;
            xy += l.nu * l.nv / den;
            yy += l.nv * l.nv / den;
            sx -= l.nu * l.c / den;
            sy -= l.nv * l.c / den;
            for f in [l.parent_facet, l.child_facet] {
                if !faces.contains(&f) {
                    faces.push(f);
                }
            }
        }
        let det = xx * yy - xy * xy;
        if det < 0.015 * (xx + yy).powi(2) {
            continue;
        }
        let p = [(yy * sx - xy * sy) / det, (xx * sy - xy * sx) / det];
        if p.iter()
            .any(|&u| !u.is_finite() || u <= 0. || u >= n as f64)
        {
            continue;
        }
        // Every incident face must have local evidence. A long circuit
        // enclosing a gap is not itself proof of an interior crossing.
        if faces.iter().any(|&f| {
            !sites[f]
                .iter()
                .any(|q| (q[0] - p[0]).hypot(q[1] - p[1]) <= 3.5)
        }) {
            continue;
        }
        let mut residual = 0.0f64;
        let mut updates = Vec::new();
        for &i in &ids {
            let mut l = edges[i];
            let d = l.signed_dist(p[0], p[1]).abs() / l.nu.hypot(l.nv);
            if d > 0.35 {
                continue 'cycle;
            }
            residual = residual.max(d);
            match incidents[i].as_slice() {
                [] => {}
                &[q] => {
                    let (x, y) = (q[1] - p[1], p[0] - q[0]);
                    let len = x.hypot(y);
                    let dot = l.nu * x + l.nv * y;
                    if len < 1.0 || dot.abs() < 0.97 * len * l.nu.hypot(l.nv) {
                        continue 'cycle;
                    }
                    l.nu = x * dot.signum() / len;
                    l.nv = y * dot.signum() / len;
                }
                _ => continue 'cycle,
            }
            l.c = -(l.nu * p[0] + l.nv * p[1]);
            updates.push((i, l));
        }
        for (i, l) in updates {
            lifted[i] = l;
            incidents[i].push(p);
        }
        vertices.push(Vertex {
            point: p,
            edges: ids,
            residual,
        });
    }
    tree.copy_from_slice(&lifted[..tree.len()]);
    extra.copy_from_slice(&lifted[tree.len()..]);
    vertices
}

pub(super) fn w(h: &[f64; 9], x: f64, y: f64) -> f64 {
    h[6] * x + h[7] * y + h[8]
}
/// A minimum-norm fit of log scales over ALL boundary observations, with
/// a fixed root. Returns the maximum log residual of the LS solution, not
/// a proof of exact holonomy. Nonpositive denominators are not logged.
pub(super) fn scales(h: &[[f64; 9]], edges: &[CreaseLine], n: usize) -> Option<(Vec<f64>, f64)> {
    if h.is_empty() {
        return None;
    }
    let m = h.len() - 1;
    let mut s = h.iter().map(|a| 1. / a[8]).collect::<Vec<_>>();
    if s.iter().any(|x| !x.is_finite()) {
        return None;
    }
    if m == 0 {
        return Some((s, 0.));
    }
    let mid = n as f64 * 0.5;
    let mut design = Vec::new();
    let mut rhs = Vec::new();
    for &e in edges {
        let (i, j) = (e.parent_facet, e.child_facet);
        let d = e.signed_dist(mid, mid) / (e.nu * e.nu + e.nv * e.nv);
        let (x, y) = (mid - d * e.nu, mid - d * e.nv);
        for a in [-0.2, 0.2] {
            let (u, v) = (x - a * mid * e.nv, y + a * mid * e.nu);
            let (wi, wj) = (w(&h[i], u, v) * s[i], w(&h[j], u, v) * s[j]);
            if wi.min(wj) <= 1e-8 || !wi.is_finite() || !wj.is_finite() {
                return None;
            }
            for k in 1..=m {
                design.push(f64::from(u8::from(k == j)) - f64::from(u8::from(k == i)));
            }
            rhs.push((wi / wj).ln());
        }
    }
    let (r, x) = householder_qr_rank_and_solve(&design, rhs.len(), m, &rhs, 1e-10);
    if r != m || x.iter().any(|v| !v.is_finite() || v.abs() > 20.) {
        return None;
    }
    let err = design
        .chunks_exact(m)
        .zip(rhs)
        .map(|(row, b)| (row.iter().zip(&x).map(|(a, x)| a * x).sum::<f64>() - b).abs())
        .fold(0.0, f64::max);
    for i in 1..=m {
        s[i] *= x[i - 1].exp();
    }
    Some((s, err))
}

/// Relative residual after removing all permitted rank-one jumps. It
/// tests the FULL matrices in a shared gauge, not just coincidence at
/// the points used to obtain a seed.
pub(super) fn closure(h: &[[f64; 9]], edges: &[CreaseLine]) -> f64 {
    let mut max: f64 = 0.;
    for e in edges {
        let l = [e.nu, e.nv, e.c];
        let den = l.iter().map(|x| x * x).sum::<f64>();
        if den < 1e-20 {
            return f64::INFINITY;
        }
        for (a, b) in h[e.parent_facet]
            .chunks_exact(3)
            .zip(h[e.child_facet].chunks_exact(3))
        {
            let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let dot = (0..3).map(|k| l[k] * d[k]).sum::<f64>() / den;
            for k in 0..3 {
                let r = (d[k] - dot * l[k]).abs() / (1. + a[k].abs() + b[k].abs());
                if !r.is_finite() {
                    return f64::INFINITY;
                }
                max = max.max(r);
            }
        }
    }
    max
}

#[cfg(test)]
mod tests {
    use super::super::hinge_modes;
    use super::*;
    fn square(delta: f64) -> (Vec<CreaseLine>, Vec<CreaseLine>, Vec<Vec<usize>>) {
        let line = |parent_facet, child_facet, nu, nv, c| CreaseLine {
            parent_facet,
            child_facet,
            nu,
            nv,
            c,
        };
        (
            vec![
                line(0, 1, 1., 0., -10.),
                line(0, 2, 0., 1., -12.),
                line(1, 3, 0., 1., -12.),
            ],
            vec![line(2, 3, 1., 0., -10. - delta)],
            vec![vec![], vec![0], vec![1], vec![0, 2]],
        )
    }
    #[test]
    fn shared_crossing_recovers_dimension_without_dynamic_rank_tolerance() {
        let (mut t, mut e, p) = square(1e-6);
        let dof = |t: &[CreaseLine], e: &[CreaseLine]| 8 + 3 * hinge_modes(t, e, &p).len();
        assert_eq!(dof(&t, &e), 11);
        let support = [
            vec![[9., 11.]],
            vec![[11., 11.]],
            vec![[9., 13.]],
            vec![[11., 13.]],
        ];
        let v = synchronize(&mut t, &mut e, &p, &support, 25);
        assert_eq!(v.len(), 1);
        assert_eq!(dof(&t, &e), 14);
        for l in t.iter().chain(&e) {
            assert!(l.signed_dist(v[0].point[0], v[0].point[1]).abs() < 1e-12);
        }
        assert!((v[0].residual - 5e-7).abs() < 1e-12);
        let (mut t, mut e, p) = square(1.5);
        assert!(synchronize(&mut t, &mut e, &p, &support, 25).is_empty());
        assert_eq!(dof(&t, &e), 11);
        let (mut t, mut e, p) = square(1e-6);
        let gap = vec![vec![[2., 2.]]; 4];
        assert!(synchronize(&mut t, &mut e, &p, &gap, 25).is_empty());
        for l in t.iter_mut().chain(&mut e) {
            l.nu = 1.;
            l.nv = 0.;
        }
        assert!(synchronize(&mut t, &mut e, &p, &support, 25).is_empty());
    }
    #[test]
    fn signed_gauge_is_normalized_before_log_and_denominator_is_checked() {
        let (mut t, e, _) = square(0.);
        t.extend(e);
        let base = [5., 0., 30., 0., 5., 20., 0., 0., 1.];
        let mut true_h = vec![base; 4];
        for (i, map) in true_h.iter_mut().enumerate() {
            if i & 1 != 0 {
                map[0] += 0.3;
                map[2] -= 3.;
                map[6] += 0.01;
                map[8] -= 0.1;
            }
            if i & 2 != 0 {
                map[4] -= 0.2;
                map[5] += 2.4;
                map[7] += 0.01;
                map[8] -= 0.12;
            }
        }
        let mut h = true_h.clone();
        for (a, s) in h.iter_mut().zip([2., -5., 0.3, 17.]) {
            for v in a {
                *v *= s;
            }
        }
        let (lambda, err) = scales(&h, &t, 25).unwrap();
        assert!(err < 1e-11);
        for (a, s) in h.iter_mut().zip(lambda) {
            for v in a {
                *v *= s;
            }
        }
        assert!(closure(&h, &t) < 1e-11);
        for (a, b) in h.iter().flatten().zip(true_h.iter().flatten()) {
            assert!((a - b).abs() < 1e-9);
        }
        h[2][6] = -10.;
        assert!(scales(&h, &t, 25).is_none());
        assert!(closure(&h, &t) > 0.01);
    }
}

/// Test a proposed contact with several independent boundary samples.
/// The proximity of a single outlier pair cannot supply an entire line.
/// A gap suggesting an integer translation remains a possible *address*
/// edge, but it does not reduce the rank-one tangent space.
pub(super) fn supported(
    l: &CreaseLine,
    sets: &[Vec<[f64; 2]>],
    maps: &[[f64; 9]],
    pitch: f64,
) -> bool {
    let (i, j) = (l.parent_facet, l.child_facet);
    let (a, b) = (&sets[i], &sets[j]);
    let on_face = |v: &[[f64; 2]], sign: f64| {
        v.iter()
            .filter(|p| sign * l.signed_dist(p[0], p[1]) >= -0.6)
            .count()
            * 4
            >= 3 * v.len()
    };
    if !on_face(a, -1.) || !on_face(b, 1.) {
        return false;
    }
    let mut samples = 0;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &[x, y] in a {
        let s = l.signed_dist(x, y);
        if s.abs() > 2.5
            || !b
                .iter()
                .any(|q| (x - q[0]).powi(2) + (y - q[1]).powi(2) < 12.25)
        {
            continue;
        }
        let (u, v) = (x - s * l.nu, y - s * l.nv);
        let (Some(p), Some(q)) = (
            super::eval_hom(&maps[i], u, v),
            super::eval_hom(&maps[j], u, v),
        ) else {
            continue;
        };
        if (p[0] - q[0]).hypot(p[1] - q[1]) > pitch * 0.5 {
            continue;
        }
        let t = l.nv * u - l.nu * v;
        lo = lo.min(t);
        hi = hi.max(t);
        samples += 1;
    }
    samples >= 2 && hi - lo >= 1.5
}

/// Four non-collinear pairs determine projective frames. If
/// x3 = X a, y3 = Y b for the first three lifted points as columns,
/// then Y diag(b/a) X^-1 maps the four points with the same gauge.
/// Use it only in the minimal-set search. Refit on all inliers.
pub(super) fn four(c: &[((f64, f64), (f64, f64)); 4]) -> Option<[f64; 9]> {
    let mat = |s: bool| {
        let col = |i: usize| if s { c[i].0 } else { c[i].1 };
        let [a, b, d] = [0, 1, 2].map(col);
        [a.0, b.0, d.0, a.1, b.1, d.1, 1., 1., 1.]
    };
    let x = mat(true);
    let y = mat(false);
    let a = crate::pose_graph::invert_3x3(&x)?;
    let b = crate::pose_graph::invert_3x3(&y)?;
    let mut r = [0.0; 9];
    for i in 0..3 {
        let apply =
            |m: &[f64; 9], p: (f64, f64)| m[3 * i] * p.0 + m[3 * i + 1] * p.1 + m[3 * i + 2];
        let u = apply(&a, c[3].0);
        let v = apply(&b, c[3].1);
        if u.abs().min(v.abs()) < 1e-8 {
            return None;
        }
        let scale = v / u;
        for j in 0..3 {
            r[3 * i + j] = scale * a[3 * i + j];
        }
    }
    let mut h = [0.; 9];
    for i in 0..3 {
        for j in 0..3 {
            h[3 * i + j] = y[3 * i] * r[j] + y[3 * i + 1] * r[3 + j] + y[3 * i + 2] * r[6 + j];
        }
    }
    // A correspondence near the pole is ill-conditioned. Follow the
    // checked general solver if this normalization is unsuitable.
    let t = h[8];
    if !t.is_finite() || t.abs() < 1e-9 {
        return None;
    }
    Some(h.map(|x| x / t))
}
#[test]
fn projective_frames_match_four_points_and_reject_collinearity() {
    let h = [11., -0.5, 42., 1., 8., 117., 0.002, -0.001, 1.];
    for k in 1..=40 {
        let mut p = [(0., 0.), (20., 4.), (1., 23.), (k as f64, 30.)].map(|q| {
            let r = super::eval_hom(&h, q.0, q.1).unwrap();
            (q, (r[0], r[1]))
        });
        let g = four(&p).unwrap();
        for (x, y) in h.iter().zip(g) {
            assert!((x - y).abs() < 1e-8);
        }
        p[3].0 = (10., 2.);
        assert!(four(&p).is_none());
    }
}
