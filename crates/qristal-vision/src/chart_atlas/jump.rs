//! Relative integer translations between independently fitted charts.
//!
//! In a shared local surface patch let the observed address on face i
//! be z = x + d_i. Then H_i = F T(-d_i) and H_j^-1 H_i(z)-z = d_j-d_i.
//! The same equality holds on the *true* contact of two continuous
//! piecewise-projective faces. Near a contact it is an observation with
//! uncertainty, never proof of a jump. Pool only bidirectional agreement.
//! Use the same integer TV optimizer on the much smaller quotient graph.
use super::{eval_hom, ChartAtlas};
use crate::{lattice_transport::repair_axis_graph_tv, pose_graph::invert_3x3};
use alloc::{vec, vec::Vec};
use qristal_hal::BudgetTracker;

type Mat = [f64; 9];
fn vote(a: &Mat, b: &Mat, ia: &Mat, ib: &Mat, x: f64, y: f64) -> Option<([i32; 2], i64)> {
    let p = eval_hom(a, x, y)?;
    let q = eval_hom(b, x, y)?;
    let v = eval_hom(ib, p[0], p[1])?;
    let u = eval_hom(ia, q[0], q[1])?;
    let mut jump = [0i32; 2];
    let mut defect = 0.0_f64;
    for k in 0..2 {
        let r = [x, y][k];
        let z = ((v[k] - u[k]) * 0.5).round();
        if !(-8.0..=8.0).contains(&z) {
            return None;
        }
        defect = defect.max((v[k] - r - z).abs()).max((r - u[k] - z).abs());
        jump[k] = z as i32;
    }
    if defect > 0.38 {
        return None;
    }
    Some((jump, (32. * (1. - defect / 0.41)).round().max(1.) as i64))
}

/// Only integer differences are identifiable until a root is chosen.
/// The weighted median of observed-module coverage is a proposal for
/// this remaining translation, not an observation of an absolute origin.
pub(super) fn estimates(
    h: &[Mat],
    index: &[u8],
    n: usize,
    budget: &BudgetTracker<'_>,
) -> Option<Vec<[i32; 2]>> {
    if h.len() < 2 || h.len() > 8 || index.len() != n * n {
        return None;
    }
    let inv = h.iter().map(invert_3x3).collect::<Option<Vec<_>>>()?;
    let mut weights = vec![0usize; h.len()];
    let mut graph: Vec<(usize, usize, [i32; 2], i64)> = Vec::new();
    for y in 0..n {
        if !budget.has_time_budget() {
            return None;
        }
        for x in 0..n {
            let pos = y * n + x;
            let i = index[pos] as usize;
            weights[i] += 1;
            for (dx, dy) in [(1, 0), (0, 1)] {
                if x + dx >= n || y + dy >= n {
                    continue;
                }
                let j = index[pos + dy * n + dx] as usize;
                if i == j {
                    continue;
                }
                let (a, b) = (i.min(j), i.max(j));
                let Some((delta, w)) = vote(
                    &h[a],
                    &h[b],
                    &inv[a],
                    &inv[b],
                    x as f64 + (1 + dx) as f64 * 0.5,
                    y as f64 + (1 + dy) as f64 * 0.5,
                ) else {
                    continue;
                };
                if let Some(t) = graph
                    .iter_mut()
                    .find(|(l, r, v, _)| *l == a && *r == b && *v == delta)
                {
                    t.3 += w;
                } else if graph.len() < 192 {
                    graph.push((a, b, delta, w));
                } else {
                    return None;
                }
            }
        }
    }
    // A single sample has weight at most 32. Require repeated support.
    graph.retain(|t| t.3 > 32);
    if !graph.iter().any(|t| t.2 != [0, 0]) {
        return None;
    }
    let mut parts = (0..h.len()).collect::<Vec<_>>();
    for &(a, b, _, _) in &graph {
        let (k, l) = (parts[a], parts[b]);
        for p in &mut parts {
            if *p == l {
                *p = k;
            }
        }
    }
    let mut shifts = vec![[0, 0]; h.len()];
    for k in 0..2 {
        if !budget.has_time_budget() {
            return None;
        }
        let edges = graph
            .iter()
            .map(|&(a, b, v, w)| (a, b, v[k], w))
            .collect::<Vec<_>>();
        let (x, _, _, _, _, cert) = repair_axis_graph_tv(&vec![0; h.len()], &edges, 24);
        if !cert {
            return None;
        }
        for &part in &parts {
            let mut points = (0..h.len())
                .filter(|&i| parts[i] == part)
                .collect::<Vec<_>>();
            points.sort_unstable_by_key(|&i| x[i]);
            let total = points.iter().map(|&i| weights[i]).sum::<usize>();
            let mut sum = 0;
            let root = *points.iter().find(|&&i| {
                sum += weights[i];
                2 * sum >= total
            })?;
            for i in points {
                shifts[i][k] = x[i] - x[root];
                if shifts[i][k].abs() > 8 {
                    return None;
                }
            }
        }
    }
    // Separate axes can vote for an absent 2-D pair. Require at least
    // one *jointly* supported relation for every moved face.
    for (i, v) in shifts.iter().enumerate() {
        if *v == [0, 0] {
            continue;
        }
        if !graph.iter().any(|&(a, b, d, _)| {
            (a == i || b == i) && d != [0, 0] && [0, 1].map(|k| shifts[b][k] - shifts[a][k]) == d
        }) {
            return None;
        }
    }
    shifts.iter().any(|v| *v != [0, 0]).then_some(shifts)
}

/// Re-index the *measured* faces. If a cell has no translated support,
/// retain its old facet as a local extrapolation and record its actual
/// coordinates. No LLR is translated or copied from another payload.
pub(super) fn transport(
    atlas: &ChartAtlas,
    shifts: &[[i32; 2]],
    budget: &BudgetTracker<'_>,
) -> Option<Vec<[f64; 2]>> {
    let n = atlas.qr_size;
    let mut xy = Vec::with_capacity(n * n);
    for r in 0..n {
        if !budget.has_time_budget() {
            return None;
        }
        for c in 0..n {
            let current = usize::from(atlas.module_facet[r * n + c]);
            let inside = |f: usize| {
                let [dx, dy] = shifts[f];
                let (x, y) = (c as i32 + dx, r as i32 + dy);
                x >= 0
                    && x < n as i32
                    && y >= 0
                    && y < n as i32
                    && atlas.module_facet[y as usize * n + x as usize] == f as u8
            };
            let f = if inside(current) {
                current
            } else {
                (0..shifts.len()).find(|&f| inside(f)).unwrap_or(current)
            };
            let [u, v] = shifts[f];
            let point = [c as f64 + 0.5 + u as f64, r as f64 + 0.5 + v as f64];
            let q = atlas
                .residual
                .project(&atlas.facet_homographies[f], point, n)?;
            xy.push(q);
        }
    }
    Some(xy)
}

#[cfg(test)]
mod tests {
    use super::*;
    use qristal_hal::{BudgetPolicy, FixedClock};
    #[test]
    fn shared_projective_footprint_infers_signed_joint_offsets_in_any_root_gauge() {
        let n = 25;
        let h = [7., 2., 45., 1., 5., 80., 0.002, 0.001, 1.];
        let translate = |dx: f64, dy: f64, scale: f64| {
            let mut g = h;
            for r in 0..3 {
                g[3 * r + 2] -= h[r * 3] * dx + h[r * 3 + 1] * dy;
            }
            g.map(|z| z * scale)
        };
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let ids = (0..n * n)
            .map(|i| {
                if i % n < 14 {
                    0
                } else if i / n < 10 {
                    1
                } else {
                    2
                }
            })
            .collect::<Vec<_>>();
        let maps = [h, translate(1., -2., 7.), translate(-1., 3., -0.5)];
        assert_eq!(
            estimates(&maps, &ids, n, &budget).unwrap(),
            [[0, 0], [1, -2], [-1, 3]]
        );
        assert!(estimates(&[h, h, h], &ids, n, &budget).is_none());
    }
}
