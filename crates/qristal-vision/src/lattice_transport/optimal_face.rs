//! Conditional certificates for the integer addresses of ONE Graph-TV objective.
//!
//! At a feasible signed dual f with zero gap, the *entire* excess energy
//! of a correction h is the sum, over oriented arcs, of
//! `price * max(0, h[to] - h[from] - length)`.
//! For residual `r = z[j]-z[i]-d` the forward pair is (-r,w-f) and the
//! reverse pair is (r,w+f). Only positive prices are retained, hence all
//! lengths are nonnegative. No uniqueness of the physical grid follows.
use super::{AxisEdge, Dinic};
use alloc::{collections::BinaryHeap, vec, vec::Vec};
use core::cmp::Reverse;
use qristal_hal::BudgetTracker;

#[derive(Clone, Copy)]
struct Edge {
    residual: i64,
    weight: i64,
    flow: i64,
}
#[derive(Clone, Copy, Default)]
struct Incidence {
    to: u32,
    index: u32,
}

/// One coordinate of a certified solution. Construct afresh if the graph,
/// jumps, scale or weights change. A relaxed or interrupted solve is insufficient.
pub struct AxisFace {
    offsets: Vec<usize>,
    links: Vec<Incidence>,
    edges: Vec<Edge>,
}

/// Closed interval on the *correction*, in a declared component frame.
/// Do not pin an unobserved origin. Multiple intervals here are conjunctive.
#[derive(Clone, Copy, Debug)]
pub struct Anchor {
    pub vertex: usize,
    pub lower: i32,
    pub upper: i32,
}

/// Evidence against compatibility of these two anchors with this objective.
/// A conflict does not decide whether the anchors or the jumps are wrong.
#[derive(Debug, PartialEq, Eq)]
pub struct Conflict {
    /// Indices in the caller's anchor list, ordered from upper to lower.
    pub upper: usize,
    pub lower: usize,
    /// Original edge indices in path order and whether each is reversed.
    pub path: Vec<(usize, bool)>,
    pub violation: u64,
    /// None for mutually exclusive intervals at the same vertex.
    pub excess_lower_bound: Option<u128>,
}

impl AxisFace {
    /// Recheck divergence, capacity and complementary slackness exactly.
    /// In particular, substituting the learned jump mixture's flow without
    /// demonstrating optimality for these edges cannot create a certificate.
    pub fn checked(z: &[i32], edges: &[(usize, usize, i32, i64)], flow: &[i64]) -> Option<Self> {
        if flow.len() != edges.len() {
            return None;
        }
        Self::from_rows(
            z.len(),
            edges.len(),
            |k| {
                let (i, j, d, w): AxisEdge = edges[k];
                Some((
                    i,
                    j,
                    i64::from(*z.get(j)?) - i64::from(*z.get(i)?) - i64::from(d),
                    w,
                    flow[k],
                ))
            },
            None,
        )
    }

    fn from_rows(
        n: usize,
        m: usize,
        row: impl Fn(usize) -> Option<(usize, usize, i64, i64, i64)>,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<Self> {
        if n > u32::MAX as usize || m > u32::MAX as usize / 2 {
            return None;
        }
        let mut div = vec![0i128; n];
        let mut offsets = vec![0usize; n + 1];
        let mut edges = Vec::with_capacity(m);
        for k in 0..m {
            if k % 1024 == 0 && expired(budget) {
                return None;
            }
            let (i, j, r, w, f) = row(k)?;
            if i >= n
                || j >= n
                || w < 0
                || f < -w
                || f > w
                || (r > 0 && f != w)
                || (r < 0 && f != -w)
            {
                return None;
            }
            div[i] -= i128::from(f);
            div[j] += i128::from(f);
            offsets[i + 1] += 1;
            offsets[j + 1] += 1;
            edges.push(Edge {
                residual: r,
                weight: w,
                flow: f,
            });
        }
        if div.into_iter().any(|v| v != 0) {
            return None;
        }
        for k in 1..=n {
            offsets[k] += offsets[k - 1];
        }
        let mut links = vec![Incidence::default(); 2 * m];
        // Fill from the right. The previous ends become the new starts.
        for k in (0..m).rev() {
            if k % 1024 == 0 && expired(budget) {
                return None;
            }
            let (i, j, _, _, _) = row(k)?;
            for (from, to, dir) in [(i, j, 0), (j, i, 1)] {
                offsets[from + 1] -= 1;
                links[offsets[from + 1]] = Incidence {
                    to: to as u32,
                    index: (k as u32) * 2 + dir,
                };
            }
        }
        offsets.rotate_left(1);
        offsets[n] = 2 * m;
        Some(Self {
            offsets,
            links,
            edges,
        })
    }
    fn n(&self) -> usize {
        self.offsets.len() - 1
    }
    fn outgoing(&self, u: usize) -> &[Incidence] {
        &self.links[self.offsets[u]..self.offsets[u + 1]]
    }
    #[inline]
    fn terms(&self, index: u32) -> (i64, u64) {
        let e = self.edges[(index / 2) as usize];
        let sign = if index & 1 == 0 { 1 } else { -1 };
        // The difference may reach 2*i64::MAX. abs_diff is exact here.
        (-sign * e.residual, e.weight.abs_diff(sign * e.flow))
    }

    /// Vertices have equal IDs iff their address difference is the same
    /// in every optimum. Uses only zero-length, positive-price directions.
    pub fn fixed_groups(&self) -> Vec<usize> {
        self.groups(0, None).expect("unlimited search")
    }

    // Iterative Kosaraju. A directed arc costing more than the whole excess
    // budget cannot be crossed by even one integral unit of correction.
    fn groups(&self, delta: u64, budget: Option<&BudgetTracker<'_>>) -> Option<Vec<usize>> {
        let n = self.n();
        let mut order = Vec::with_capacity(n);
        let mut stack = Vec::new();
        let mut mark = vec![usize::MAX; n];
        let usable = |k| {
            let (len, c) = self.terms(k);
            len == 0 && c > delta
        };
        for start in 0..n {
            if start % 256 == 0 && expired(budget) {
                return None;
            }
            if mark[start] != usize::MAX {
                continue;
            }
            mark[start] = 0;
            stack.push((start, self.offsets[start]));
            while let Some((u, k)) = stack.last_mut() {
                if *k == self.offsets[*u + 1] {
                    order.push(*u);
                    stack.pop();
                    continue;
                }
                let link = self.links[*k];
                *k += 1;
                let v = link.to as usize;
                if mark[v] == usize::MAX && usable(link.index) {
                    mark[v] = 0;
                    stack.push((v, self.offsets[v]));
                }
            }
        }
        if expired(budget) {
            return None;
        }
        mark.fill(usize::MAX);
        let mut visit = Vec::new();
        let mut count = 0;
        for u in order.into_iter().rev() {
            if mark[u] != usize::MAX {
                continue;
            }
            mark[u] = count;
            visit.push(u);
            while let Some(a) = visit.pop() {
                for e in self.outgoing(a) {
                    let b = e.to as usize;
                    if mark[b] == usize::MAX && usable(e.index ^ 1) {
                        mark[b] = count;
                        visit.push(b);
                    }
                }
            }
            count += 1;
        }
        Some(mark)
    }

    /// Return a least-change integral correction compatible with all the
    /// anchors, or an explicit path forbidding them within this optimal face.
    /// None is malformed input or insufficient time, never proof of conflict.
    pub fn project(
        &self,
        anchors: &[Anchor],
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<Result<Vec<i32>, Conflict>> {
        if expired(budget)
            || anchors
                .iter()
                .any(|a| a.vertex >= self.n() || a.lower > a.upper)
        {
            return None;
        }
        let mut prev = vec![None; self.n()];
        let mut source = vec![usize::MAX; self.n()];
        let mut upper = self.envelope(anchors, false, budget, |v, root, edge| {
            source[v] = root;
            prev[v] = edge;
        })?;
        for (lower, a) in anchors.iter().enumerate() {
            let mut v = a.vertex;
            if upper[v] >= i64::from(a.lower) {
                continue;
            }
            let violation = (i64::from(a.lower) - upper[v]) as u64;
            let mut path = Vec::new();
            let mut price = None;
            while let Some((p, k)) = prev[v] {
                let c = self.terms(k).1;
                price = Some(price.map_or(c, |x: u64| x.min(c)));
                path.push(((k / 2) as usize, k & 1 != 0));
                v = p;
            }
            path.reverse();
            return Some(Err(Conflict {
                upper: source[v],
                lower,
                path,
                violation,
                excess_lower_bound: price.map(|c| u128::from(c) * u128::from(violation)),
            }));
        }
        // The feasible potentials form a lattice under min and max. Clamping
        // the feasible zero correction to [L,U] therefore satisfies the *joint*
        // difference constraints and minimizes every |h_v| simultaneously.
        drop(prev);
        drop(source);
        let neg_lower = self.envelope(anchors, true, budget, |_, _, _| {})?;
        for (u, l) in upper.iter_mut().zip(neg_lower) {
            *u = (*u).min(0).max(-l);
        }
        Some(Ok(upper
            .into_iter()
            .map(i32::try_from)
            .collect::<Result<_, _>>()
            .ok()?))
    }

    fn envelope(
        &self,
        anchors: &[Anchor],
        reverse: bool,
        budget: Option<&BudgetTracker<'_>>,
        mut record: impl FnMut(usize, usize, Option<(usize, u32)>),
    ) -> Option<Vec<i64>> {
        // Beyond every possible +/- i32 bound a nonnegative path cannot
        // affect feasibility or the projection of zero. No sentinel addition.
        let limit = (1i64 << 31) + 1;
        let mut d = vec![limit; self.n()];
        let mut queue = BinaryHeap::new();
        for (k, a) in anchors.iter().enumerate() {
            let v = a.vertex;
            let x = if reverse {
                -i64::from(a.lower)
            } else {
                i64::from(a.upper)
            };
            if x < d[v] {
                d[v] = x;
                queue.push(Reverse((x, v)));
                record(v, k, None);
            }
        }
        let mut work = 0;
        while let Some(Reverse((cur, v))) = queue.pop() {
            if d[v] != cur {
                continue;
            }
            if work % 128 == 0 && expired(budget) {
                return None;
            }
            work += 1;
            for e in self.outgoing(v) {
                let index = e.index ^ u32::from(reverse);
                let (len, price) = self.terms(index);
                let w = e.to as usize;
                if price > 0 && cur + len < d[w] {
                    d[w] = cur + len;
                    queue.push(Reverse((d[w], w)));
                    record(w, usize::MAX, Some((v, index)));
                }
            }
        }
        Some(d)
    }

    /// A true entry proves the relative address fixed within the given
    /// integral excess. A false entry includes vertices not checked in time.
    /// At zero excess this coincides with membership in the root's SCC.
    ///
    /// For `h[v] > h[root]` the set `h > h[root]` is a directed cut. Every entering
    /// zero-length arc is violated by >=1. Conversely its 0/1 indicator
    /// violates exactly those arcs (lengths are integral). Thus the smallest
    /// excess for a nonzero change is the smaller of the two directed cuts.
    pub fn persistent(
        &self,
        root: usize,
        delta: i64,
        quota: usize,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<Vec<bool>> {
        if root >= self.n() || !(0..i64::MAX).contains(&delta) {
            return None;
        }
        let id = self.groups(delta as u64, budget)?;
        let k = id.iter().copied().max()? + 1;
        let r = id[root];
        let mut pinned = vec![false; k];
        pinned[r] = true;
        if delta > 0 && quota > 0 && k > 1 {
            let target = delta + 1;
            // Contract strong SCCs first. For a cut of price <= delta a
            // contracted vertex must be entirely on one side of the cut.
            let mut arcs = Vec::new();
            let mut incoming = vec![0i64; k];
            let mut outgoing = vec![0i64; k];
            for u in 0..self.n() {
                if u % 512 == 0 && expired(budget) {
                    return None;
                }
                let from = id[u];
                for e in self.outgoing(u) {
                    let to = id[e.to as usize];
                    if to == from {
                        continue;
                    }
                    let (len, c) = self.terms(e.index);
                    if len == 0 && c != 0 {
                        let cap = c.min(target as u64) as i64;
                        arcs.push((from, to, cap));
                        outgoing[from] = outgoing[from].saturating_add(cap);
                        incoming[to] = incoming[to].saturating_add(cap);
                    }
                }
            }
            let mut tested = vec![false; k];
            let mut remaining = quota;
            for &v in &id {
                if tested[v] || pinned[v] || incoming[v] < target || outgoing[v] < target {
                    continue;
                }
                if remaining == 0 || expired(budget) {
                    break;
                }
                tested[v] = true;
                remaining -= 1;
                let cut = |a, b| -> Option<bool> {
                    let mut flow = Dinic::new(k);
                    for (j, &(i, l, c)) in arcs.iter().enumerate() {
                        if j % 1024 == 0 && expired(budget) {
                            return None;
                        }
                        flow.add_directed(i, l, c);
                    }
                    let mut sent = 0;
                    flow.advance_flow(a, b, target, &mut sent, budget)?;
                    Some(sent == target)
                };
                let Some(proven) =
                    cut(r, v).and_then(|ok| if ok { cut(v, r) } else { Some(false) })
                else {
                    break;
                };
                pinned[v] = proven;
            }
        }
        Some(id.iter().map(|&s| pinned[s]).collect())
    }
}

fn expired(b: Option<&BudgetTracker<'_>>) -> bool {
    b.is_some_and(|b| !b.can_afford_us(400))
}

/// The canonical graph and this witness travel inside one ChartProgress.
/// |flow| = w - slack, including non-tight edges. Two signs suffice per
/// edge. Marginal solves have different objectives and never enter here.
pub(crate) struct CutSolution {
    pub(crate) repair: super::MinCutRepairResult,
    signs: Vec<u8>,
}
impl CutSolution {
    pub(super) fn canonical(repair: super::MinCutRepairResult, flow: [Vec<i64>; 2]) -> Self {
        let signs = if repair.dual_certified {
            flow[0]
                .iter()
                .zip(&flow[1])
                .map(|(&a, &b)| u8::from(a < 0) | (u8::from(b < 0) << 1))
                .collect()
        } else {
            Vec::new()
        };
        Self { repair, signs }
    }
    pub(crate) fn axis(
        &self,
        state: &super::LatticeTransportState,
        axis: usize,
        budget: Option<&BudgetTracker<'_>>,
    ) -> Option<AxisFace> {
        let r = &self.repair;
        let slack = match axis {
            0 => &r.tight_slack_u,
            1 => &r.tight_slack_v,
            _ => return None,
        };
        if !r.dual_certified
            || state.edges.len() != self.signs.len()
            || r.addresses.len() != state.pts.len()
            || slack.len() != self.signs.len()
            || expired(budget)
        {
            return None;
        }
        AxisFace::from_rows(
            state.pts.len(),
            state.edges.len(),
            |k| {
                let (i, j, u, v, w) = state.edges[k];
                if !(0..=w).contains(&slack[k]) {
                    return None;
                }
                let abs = w - slack[k];
                let f = if self.signs[k] & (1 << axis) == 0 {
                    abs
                } else {
                    -abs
                };
                let d = if axis == 0 { u } else { v };
                let res = i64::from(r.addresses.get(j)?[axis])
                    - i64::from(r.addresses.get(i)?[axis])
                    - i64::from(d);
                Some((i, j, res, w, f))
            },
            budget,
        )
    }
    pub(crate) fn pinned(
        &self,
        state: &super::LatticeTransportState,
        root: usize,
        delta: i64,
        budget: &BudgetTracker<'_>,
    ) -> Option<Vec<bool>> {
        let axis = |i| {
            self.axis(state, i, Some(budget))?
                .persistent(root, delta, 64, Some(budget))
        };
        let u = axis(0)?;
        let v = axis(1)?;
        Some(u.into_iter().zip(v).map(|(a, b)| a && b).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{graph_tv_cost, repair_axis_graph_tv};
    use super::*;
    fn interval(vertex: usize, lower: i32, upper: i32) -> Anchor {
        Anchor {
            vertex,
            lower,
            upper,
        }
    }
    #[test]
    fn saturated_cycle_has_no_two_sided_slack_but_fixes_every_difference() {
        let e = [(0, 1, 0, 1), (1, 2, 0, 1), (2, 0, 0, 1)];
        let f = AxisFace::checked(&[0; 3], &e, &[1; 3]).unwrap();
        assert_eq!(f.fixed_groups(), vec![0; 3]);
        assert_eq!(f.persistent(0, 1, 0, None), Some(vec![true; 3]));
        assert_eq!(f.persistent(0, 2, 8, None), Some(vec![true, false, false]));
        let c = f
            .project(&[interval(0, 0, 0), interval(1, 1, 1)], None)
            .unwrap()
            .unwrap_err();
        assert_eq!(
            c,
            Conflict {
                upper: 0,
                lower: 1,
                path: vec![(2, true), (1, true)],
                violation: 1,
                excess_lower_bound: Some(2)
            }
        );
        let opposite = f
            .project(&[interval(0, 0, 0), interval(1, -1, -1)], None)
            .unwrap()
            .unwrap_err();
        assert_eq!((opposite.upper, opposite.lower), (1, 0));
        assert_eq!(opposite.path, vec![(0, true)]);
    }
    #[test]
    fn free_gauges_and_separated_intervals() {
        // One flat range, d=0..5. An infeasible pair straddles zero even
        // though neither one-sided envelope alone needs to cross zero.
        let f = AxisFace::checked(
            &[0; 4],
            &[(0, 1, 0, 3), (0, 1, 5, 3), (2, 3, 0, 2)],
            &[3, -3, 0],
        )
        .unwrap();
        let a = interval(0, -4, -4);
        let c = f
            .project(&[a, interval(1, 4, 4)], None)
            .unwrap()
            .unwrap_err();
        assert_eq!((c.violation, c.excess_lower_bound), (3, Some(18)));
        assert_eq!(
            f.project(&[a, interval(1, 0, 2), interval(2, 3, 4)], None),
            Some(Ok(vec![-4, 0, 3, 3]))
        );
        assert_eq!(
            f.project(&[interval(1, 3, 5)], None),
            Some(Ok(vec![0, 3, 0, 0]))
        );
        assert_eq!(f.project(&[a, a], None), Some(Ok(vec![-4, 0, 0, 0])));
        assert_eq!(
            f.project(&[a, interval(0, 0, 3)], None)
                .unwrap()
                .unwrap_err()
                .excess_lower_bound,
            None
        );
        assert_eq!(f.project(&[], None), Some(Ok(vec![0; 4])));
        assert!(f.project(&[interval(5, 0, 1)], None).is_none());
        assert!(f.project(&[interval(0, 1, -1)], None).is_none());
    }
    #[test]
    fn malformed_or_infeasible_primal_dual_witness_is_unknown() {
        let a = &[(0, 1, 0, 3)];
        assert!(AxisFace::checked(&[0; 2], a, &[]).is_none());
        assert!(AxisFace::checked(&[0; 2], a, &[1]).is_none());
        assert!(AxisFace::checked(&[0, 1], a, &[0]).is_none());
        assert!(AxisFace::checked(&[0; 1], a, &[0]).is_none());
        assert!(AxisFace::checked(&[0; 2], &[(0, 1, 0, -1)], &[0]).is_none());
        assert!(AxisFace::checked(&[0; 2], a, &[i64::MIN]).is_none());
        let edge = (0, 1, 0, i64::MAX);
        let f = AxisFace::checked(&[0; 2], &[edge, edge], &[i64::MAX, -i64::MAX]).unwrap();
        let left = interval(0, i32::MIN, i32::MIN);
        assert_eq!(f.project(&[left], None), Some(Ok(vec![i32::MIN; 2])));
        let c = f
            .project(&[left, interval(1, i32::MAX, i32::MAX)], None)
            .unwrap()
            .unwrap_err();
        assert_eq!(
            c.excess_lower_bound,
            Some(2 * i64::MAX as u128 * u128::from(u32::MAX))
        );
        assert!(f.persistent(0, -1, 3, None).is_none());
    }

    #[test]
    fn exhaustive_integer_face_directed_excess_and_anchor_paths() {
        for mut code in 0..216 {
            let edges = [(0, 1), (1, 2), (2, 0)].map(|(a, b)| {
                let s = code % 6;
                code /= 6;
                (a, b, s % 3 - 1, i64::from(1 + s / 3))
            });
            let (z, _, best, flow, _, ok) = repair_axis_graph_tv(&[0; 3], &edges, 64);
            assert!(ok);
            let f = AxisFace::checked(&z, &edges, &flow).unwrap();
            let labels = f.fixed_groups();
            let mut change = [[i64::MAX; 3]; 3];
            let mut optimum = Vec::new();
            for a in -4..=4 {
                for b in -4..=4 {
                    let h = [0, a, b];
                    let x = [z[0], z[1] + a, z[2] + b];
                    let gap = graph_tv_cost(&x, &edges) - best;
                    let mut sum = 0;
                    for i in 0..3 {
                        for l in f.outgoing(i) {
                            let (len, c) = f.terms(l.index);
                            let r = i64::from(h[l.to as usize] - h[i]) - len;
                            sum += c as i64 * r.max(0);
                        }
                        for j in 0..3 {
                            if h[i] != h[j] {
                                change[i][j] = change[i][j].min(gap);
                            }
                        }
                    }
                    assert_eq!(sum, gap);
                    if gap == 0 {
                        optimum.push(h)
                    }
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    assert_eq!(labels[i] == labels[j], change[i][j] > 0);
                }
                for d in 0..=6 {
                    assert_eq!(
                        f.persistent(i, d, 3, None).unwrap(),
                        change[i].map(|x| x > d)
                    );
                    let partial = f.persistent(i, d, 0, None).unwrap();
                    assert!(partial
                        .iter()
                        .enumerate()
                        .all(|(j, &p)| !p || change[i][j] > d));
                }
            }
            for x in -2..=2 {
                for y in -2..=2 {
                    let a = [
                        interval(0, 0, 0),
                        interval(1, x, x + 1),
                        interval(2, y, y + 1),
                    ];
                    let fits =
                        |h: &[i32; 3]| a.iter().all(|b| (b.lower..=b.upper).contains(&h[b.vertex]));
                    let rows: Vec<_> = optimum.iter().copied().filter(fits).collect();
                    match f.project(&a, None).unwrap() {
                        Ok(h) => {
                            assert!(rows.iter().any(|r| r.as_slice() == h));
                            assert!(rows
                                .iter()
                                .all(|r| (0..3).all(|j| r[j].abs() >= h[j].abs())));
                        }
                        Err(cert) => {
                            assert!(rows.is_empty());
                            let floor = cert.excess_lower_bound.unwrap() as i64;
                            assert!(floor > 0);
                            for i in x..=x + 1 {
                                for j in y..=y + 1 {
                                    assert!(
                                        graph_tv_cost(&[z[0], z[1] + i, z[2] + j], &edges)
                                            >= best + floor
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
