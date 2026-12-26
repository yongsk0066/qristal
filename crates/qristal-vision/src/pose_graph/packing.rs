//! Ordered finder triples. Geometric constraints are cheap. Testing two
//! timing lines can require 98 image samples for every surviving triangle.
//! Give each leg its largest possible bonus first and measure a triangle
//! only when it reaches the front. A claimed vertex never becomes free
//! within this packing pass. Ties retain the original enumeration order.
use super::FinderNode;
use std::cmp::Ordering;
use std::collections::{binary_heap::PeekMut, BinaryHeap};

const MATCH: f64 = 0.30;

/// Upper triangle, one distance per unordered finder pair. A neighborhood
/// and all its triangles use the same magnitude. Build only one row
/// between budget checks. Indices are local to one polarity (at most 256).
pub(super) struct Separations {
    rows: Vec<usize>,
    data: Vec<f64>,
}
impl Separations {
    pub(super) fn new(n: usize) -> Self {
        Self {
            rows: Vec::with_capacity(n),
            data: Vec::with_capacity(n * n.saturating_sub(1) / 2),
        }
    }
    pub(super) fn add_row(
        &mut self,
        a: &FinderNode,
        nodes: &[FinderNode],
        indices: &[usize],
        i: usize,
    ) {
        debug_assert_eq!(i, self.rows.len());
        self.rows.push(self.data.len());
        for &j in &indices[i + 1..] {
            let b = &nodes[j];
            self.data.push((a.cx - b.cx).hypot(a.cy - b.cy));
        }
    }
    #[inline]
    pub(super) fn at(&self, i: usize, j: usize) -> f64 {
        debug_assert_ne!(i, j);
        let (lo, hi) = (i.min(j), i.max(j));
        self.data[self.rows[lo] + (hi - lo - 1)]
    }
}

/// Each row stores both directed neighbor sets. For a < b < c, the
/// triple is proposed exactly when one vertex selected the other two.
/// The third vertex therefore belongs to the union of
///   * the outgoing set of a if a selected b
///   * the outgoing set of b if b selected a
///   * the intersection of their incoming sets.
///
/// The long side need not be a neighbor in either direction. Emit the
/// union in lexicographic order without allocating or sorting triples.
pub(super) struct Neighborhoods {
    n: usize,
    stride: usize,
    sets: Vec<[u64; 2]>,
}
impl Neighborhoods {
    pub(super) fn new(n: usize) -> Self {
        let stride = n.div_ceil(64);
        Self {
            n,
            stride,
            sets: vec![[0, 0]; n * stride],
        }
    }
    pub(super) fn connect(&mut self, from: usize, to: usize) {
        self.sets[from * self.stride + to / 64][0] |= 1 << (to % 64);
        self.sets[to * self.stride + from / 64][1] |= 1 << (from % 64);
    }
    pub(super) fn pairs(&self, a: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let aa = &self.sets[a * self.stride..][..self.stride];
        (a + 1..self.n).flat_map(move |b| {
            let bb = &self.sets[b * self.stride..][..self.stride];
            let bit = 1u64 << (b % 64);
            let use_a = aa[b / 64][0] & bit != 0;
            let use_b = aa[b / 64][1] & bit != 0;
            let start = (b + 1) / 64;
            (start..self.stride).flat_map(move |k| {
                let mut mask = aa[k][1] & bb[k][1];
                if use_a {
                    mask |= aa[k][0];
                }
                if use_b {
                    mask |= bb[k][0];
                }
                if k == start {
                    mask &= u64::MAX << ((b + 1) % 64);
                }
                core::iter::from_fn(move || {
                    if mask == 0 {
                        return None;
                    }
                    let c = 64 * k + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    Some((b, c))
                })
            })
        })
    }
}

pub(super) struct Trio {
    pub tl: usize,
    pub tr: usize,
    pub bl: usize,
    pub polarity: u8,
    pub score: f64,
    measured: bool,
    ordinal: u32,
}

impl Ord for Trio {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.ordinal.cmp(&self.ordinal))
    }
}
impl PartialOrd for Trio {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Trio {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Trio {}

pub(super) struct Geometry<'a> {
    origin: &'a FinderNode,
    right: &'a FinderNode,
    bottom: &'a FinderNode,
    u_len: f64,
    v_len: f64,
    mod_px: f64,
    cos_ang: f64,
    est_mods: f64,
}

impl<'a> Geometry<'a> {
    fn new([tl, tr, bl]: [&'a FinderNode; 3], u_len: f64, v_len: f64) -> Self {
        let ux = tr.cx - tl.cx;
        let uy = tr.cy - tl.cy;
        let vx = bl.cx - tl.cx;
        let vy = bl.cy - tl.cy;
        let avg_s = (tl.size + tr.size + bl.size) / 3.0;
        let cos_ang = ((ux * vx + uy * vy) / (u_len * v_len)).abs();
        let mod_px = (avg_s / 7.).max(1.);
        let est_mods = 0.5 * (u_len + v_len) / mod_px + 7.;
        Self {
            origin: tl,
            right: tr,
            bottom: bl,
            u_len,
            v_len,
            mod_px,
            cos_ang,
            est_mods,
        }
    }
    // Use the same addition and deduction order for the bound and the
    // final score. Subtracting a correction from a rounded bound can
    // reverse ties. All other terms are independent of the timing lines.
    fn score(&self, timing_bonus: f64, single_mode: bool) -> f64 {
        let Self {
            origin: tl,
            right: tr,
            bottom: bl,
            u_len,
            v_len,
            cos_ang,
            est_mods,
            ..
        } = *self;
        let min_s = tl.size.min(tr.size).min(bl.size);
        let max_s = tl.size.max(tr.size).max(bl.size);
        let size_pen = (max_s / min_s - 1.0) * 0.35;
        let aspect_pen = (u_len.max(v_len) / u_len.min(v_len) - 1.0) * 0.25;
        let quad_bonus = 0.15
            * (usize::from(tl.has_quad) + usize::from(tr.has_quad) + usize::from(bl.has_quad))
                as f64;
        let compact_pen = if !single_mode {
            0.015 * (est_mods - 21.0).max(0.0)
        } else {
            0.0
        };
        (tl.score + tr.score + bl.score) + quad_bonus + timing_bonus
            - cos_ang * 0.9
            - size_pen
            - aspect_pen
            - compact_pen
    }
    pub(super) fn timing(
        &self,
        plane_bin: &[u8],
        pb_w: usize,
        pb_h: usize,
        pb_sc: f64,
        single_mode: bool,
    ) -> Option<f64> {
        let Self {
            origin: tl,
            right: tr,
            bottom: bl,
            u_len,
            v_len,
            mod_px,
            ..
        } = *self;
        let ux = tr.cx - tl.cx;
        let uy = tr.cy - tl.cy;
        let vx = bl.cx - tl.cx;
        let vy = bl.cy - tl.cy;
        let mut timing_bonus = 0.0_f64;
        if pb_w > 0 && plane_bin.len() >= pb_w * pb_h && mod_px * pb_sc >= 1.1 {
            for (dx, dy, len, ix, iy) in [
                (ux / u_len, uy / u_len, u_len, vx / v_len, vy / v_len),
                (vx / v_len, vy / v_len, v_len, ux / u_len, uy / u_len),
            ] {
                let t0 = 4.2 * mod_px;
                let t1 = len - 4.2 * mod_px;
                if t1 <= t0 + 2.0 * mod_px {
                    continue;
                }
                let steps = ((t1 - t0).round() as usize).clamp(12, 48);
                let mut trans = 0usize;
                let mut max_run = 0usize;
                let mut cur_run = 0usize;
                let mut prev = 127u8;
                for s in 0..=steps {
                    let t = t0 + (t1 - t0) * ((s as f64) / (steps as f64));
                    let sx = ((tl.cx + dx * t + ix * 3.0 * mod_px) * pb_sc).round() as isize;
                    let sy = ((tl.cy + dy * t + iy * 3.0 * mod_px) * pb_sc).round() as isize;
                    if sx < 0 || sy < 0 || sx >= pb_w as isize || sy >= pb_h as isize {
                        break;
                    }
                    let b = plane_bin[(sy as usize) * pb_w + (sx as usize)];
                    if prev != 127 {
                        if b != prev {
                            trans += 1;
                            cur_run = 1;
                        } else {
                            cur_run += 1;
                            max_run = max_run.max(cur_run);
                        }
                    } else {
                        cur_run = 1;
                    }
                    prev = b;
                }
                let step_px = (t1 - t0) / (steps as f64);
                let max_run_mods = (max_run as f64 * step_px) / mod_px;
                if !single_mode && max_run_mods > 7.5 {
                    return None;
                }
                let exp_trans = ((t1 - t0) / mod_px).max(4.0);
                let ratio = (trans as f64) / exp_trans;
                timing_bonus += if (0.42..=1.65).contains(&ratio) {
                    MATCH
                } else {
                    -0.18
                };
            }
        }
        Some(timing_bonus)
    }
}
impl Trio {
    pub(super) fn propose(
        nodes: &[FinderNode],
        indices: [usize; 3],
        [u_len, v_len]: [f64; 2],
        pgl_fit: f64,
        dense: bool,
        single_mode: bool,
        ordinal: usize,
    ) -> Option<Self> {
        let vertices = indices.map(|id| &nodes[id]);
        let [tl, tr, bl] = vertices;
        let avg_s = (tl.size + tr.size + bl.size) / 3.;
        if u_len < avg_s * 1.25 || v_len < avg_s * 1.25 {
            return None;
        }
        let aspect = u_len / v_len;
        let max_aspect = if pgl_fit >= 3.25 { 6.2 } else { 4.5 };
        if !(1. / max_aspect..=max_aspect).contains(&aspect) {
            return None;
        }
        let cross = (tr.cx - tl.cx) * (bl.cy - tl.cy) - (tr.cy - tl.cy) * (bl.cx - tl.cx);
        let min_sin = if pgl_fit >= 3.25 { 0.20 } else { 0.32 };
        if cross.abs() / (u_len * v_len) < min_sin {
            return None;
        }
        let geometry = Geometry::new(vertices, u_len, v_len);
        if (dense && geometry.cos_ang > 0.55) || !(17.5..=185.0).contains(&geometry.est_mods) {
            return None;
        }
        let score = geometry.score(MATCH + MATCH, single_mode);
        let [tl, tr, bl] = indices;
        Some(Self {
            tl,
            tr,
            bl,
            polarity: nodes[tl].polarity,
            score,
            measured: false,
            // Two sets of at most 256 finders give fewer than 2^23 triples.
            ordinal: ordinal as u32,
        })
    }
}

pub(super) struct Packing(BinaryHeap<Trio>);
impl Packing {
    pub(super) fn new(items: Vec<Trio>) -> Self {
        Self(BinaryHeap::from(items))
    }
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Examine one frontier entry. Lowering a bound repairs the heap
    /// before any decision can consume a finder. A failed timing line
    /// removes only this triple. Each step samples at most two lines.
    pub(super) fn step(
        &mut self,
        nodes: &[FinderNode],
        single_mode: bool,
        claimed: &[bool],
        observe: impl FnOnce(u8, &Geometry<'_>) -> Option<f64>,
    ) -> Option<Trio> {
        let mut t = self.0.peek_mut()?;
        if !single_mode && (claimed[t.tl] || claimed[t.tr] || claimed[t.bl]) {
            PeekMut::pop(t);
            return None;
        }
        if !t.measured {
            let [tl, tr, bl] = [t.tl, t.tr, t.bl].map(|id| &nodes[id]);
            let g = Geometry::new(
                [tl, tr, bl],
                (tr.cx - tl.cx).hypot(tr.cy - tl.cy),
                (bl.cx - tl.cx).hypot(bl.cy - tl.cy),
            );
            let Some(bonus) = observe(t.polarity, &g) else {
                PeekMut::pop(t);
                return None;
            };
            let exact = g.score(bonus, single_mode);
            debug_assert!(exact.total_cmp(&t.score).is_le());
            let lowered = exact.to_bits() != t.score.to_bits();
            t.score = exact;
            t.measured = true;
            if lowered {
                return None;
            }
        }
        Some(PeekMut::pop(t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn incoming_or_outgoing_wedges_preserve_all_centers_and_order() {
        // An asymmetric neighbor graph can generate the same triangle
        // from several centers, including the greatest numbered vertex.
        for n in [3_usize, 48, 63, 64, 65, 127, 128, 129, 255, 256] {
            let mut graph = Neighborhoods::new(n);
            let mut eager = BTreeSet::new();
            for center in 0..n {
                let mut targets = Vec::new();
                for j in 0..n {
                    if j == center || (j * 7 + center * 37 + j * center * 5) % 31 > 1 {
                        continue;
                    }
                    for &k in &targets {
                        let mut triangle = [center, k, j];
                        triangle.sort_unstable();
                        eager.insert(triangle);
                    }
                    graph.connect(center, j);
                    targets.push(j);
                }
            }
            let mut observed = Vec::new();
            for a in 0..n {
                observed.extend(graph.pairs(a).map(|(b, c)| [a, b, c]));
            }
            assert!(observed.into_iter().eq(eager), "n={n}");
        }
    }

    fn node(cx: f64, cy: f64, score: f64) -> FinderNode {
        FinderNode {
            cx,
            cy,
            score,
            size: 14.,
            corners: [(0., 0.); 4],
            has_quad: true,
            polarity: 0,
        }
    }

    #[test]
    fn timing_bounds_recover_eager_order_on_ties_rejections_and_claims() {
        // Two proposals share the elbow. The third is disjoint. Keep all
        // pitches equal so the exact scores also exercise stable ties.
        let nodes = [
            node(40., 40., 0.87),
            node(80., 40., 0.90),
            node(40., 80., 0.90),
            node(0., 40., 0.90),
            node(40., 0., 0.90),
            node(160., 40., 0.87),
            node(200., 40., 0.90),
            node(160., 80., 0.90),
        ];
        let candidates = [[0, 1, 2], [0, 3, 4], [5, 6, 7]];
        let bonuses = [
            None,
            Some(-0.36),
            Some(-0.18),
            Some(0.),
            Some(0.12),
            Some(MATCH),
            Some(2. * MATCH),
        ];
        let mut skipped = 0;
        for single in [false, true] {
            for mask in 0..bonuses.len().pow(3) {
                let actual: [Option<f64>; 3] = core::array::from_fn(|i| {
                    bonuses[mask / bonuses.len().pow(i as u32) % bonuses.len()]
                });
                let mut upper = Vec::new();
                let mut eager = Vec::new();
                for (i, indices) in candidates.iter().copied().enumerate() {
                    let bound =
                        Trio::propose(&nodes, indices, [40., 40.], 4., false, single, i).unwrap();
                    let g = Geometry::new(indices.map(|k| &nodes[k]), 40., 40.);
                    if let Some(bonus) = actual[i] {
                        let score = g.score(bonus, single);
                        assert!(score <= bound.score);
                        eager.push((i, score));
                    }
                    upper.push(bound);
                }
                eager.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut claimed = [false; 8];
                let mut expected = Vec::new();
                for (i, score) in eager {
                    if !single && candidates[i].iter().any(|&k| claimed[k]) {
                        continue;
                    }
                    for k in candidates[i] {
                        claimed[k] = true;
                    }
                    expected.push((i, score.to_bits()));
                }
                let mut todo = Packing::new(upper);
                let mut measured = [false; 3];
                let mut consumed = [false; 8];
                let mut found = Vec::new();
                let mut steps = 0;
                while !todo.is_empty() {
                    steps += 1;
                    assert!(steps <= 2 * candidates.len());
                    let Some(t) = todo.step(&nodes, single, &consumed, |_, g| {
                        let i = candidates
                            .iter()
                            .position(|p| core::ptr::eq(&nodes[p[1]], g.right))
                            .unwrap();
                        assert!(!measured[i]);
                        measured[i] = true;
                        actual[i]
                    }) else {
                        continue;
                    };
                    assert!(t.measured);
                    found.push((t.ordinal as usize, t.score.to_bits()));
                    for k in [t.tl, t.tr, t.bl] {
                        consumed[k] = true;
                    }
                }
                assert_eq!(expected, found);
                assert_eq!(consumed, claimed);
                if single {
                    assert!(measured.iter().all(|b| *b));
                }
                skipped += measured.iter().filter(|&&v| !v).count();
            }
        }
        assert!(skipped > 0);
    }
}
