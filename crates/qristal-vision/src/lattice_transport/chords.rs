//! Transport from additional observations of fixed QR structure.
//!
//! If the inverse surface map has the form h(p) = (Ap+b)/w(p) on
//! one facet, let v = q - p. Then Dh(p)v = w(q)/w(p) (h(q)-h(p)).
//! Dh(q)v has the reciprocal factor. One can thus measure the whole
//! chord without knowing either depth. The identity is exact only for
//! a single chart, nonzero like-signed denominators and exact frames.
//! We reduce trust when endpoint predictions disagree. Rounding and
//! the subsequent least squares fit are *proposals*, never proofs.
use super::{
    apply_2x2 as mv, integrate, invert_2x2 as inverse, BudgetTracker, CellGrid2D, Displacement,
    LabeledLatticeSet, LatticeTransportState,
};
use alloc::{vec, vec::Vec};
use qristal_codec::Version;

type P = [f64; 2];
type M = [f64; 4];
#[inline]
fn norm2([x, y]: P) -> f64 {
    x * x + y * y
}
#[inline]
fn sub([x, y]: P, [u, v]: P) -> P {
    [x - u, y - v]
}
#[inline]
fn add([x, y]: P, [u, v]: P) -> P {
    [x + u, y + v]
}
#[inline]
fn scaled([x, y]: P, a: f64) -> P {
    [x * a, y * a]
}
#[inline]
fn product(a: M, b: M) -> M {
    let [x, u] = mv(a, [b[0], b[2]]);
    let [y, v] = mv(a, [b[1], b[3]]);
    [x, y, u, v]
}

#[derive(Clone, Copy)]
struct Chord {
    weight: f64,
    i: u16,
    j: u16,
    rounded: [i8; 2],
}
impl Displacement for Chord {
    #[inline]
    fn ends(&self) -> (usize, usize) {
        (usize::from(self.i), usize::from(self.j))
    }
    #[inline]
    fn jump(&self) -> [i32; 2] {
        self.rounded.map(i32::from)
    }
}

#[inline]
fn projective(a: P, b: P) -> Option<P> {
    let dir = add(a, b);
    let den = norm2(dir);
    let scale = (norm2(a) * norm2(b)).sqrt();
    if !scale.is_finite() || scale <= 0. || !den.is_finite() || den < 1e-9 {
        return None;
    }
    Some(scaled(dir, (scale / den).sqrt()))
}

use qristal_trace::{ChordTrial, PatternObservation as Observation};

#[derive(Clone, Copy)]
struct Ring {
    address: P,
    position: P,
    radius: i32,
    best: f64,
    start: usize,
}

struct Vote {
    which: usize,
    center: P,
    basis: M,
    score: f64,
    adjusted: f64,
}

/// Signed contrast, normalized by within-class dispersion. The polarity
/// is that of the active pyramid plane. No expected data bits are used.
fn response(r: i32, center: P, basis: M, sample: &impl Fn(P) -> f32) -> Option<f64> {
    let mut level = [0.; 2];
    let mut sq = 0.;
    let mut count = [0.; 2];
    for y in -r..=r {
        for x in -r..=r {
            let p = add(center, mv(basis, [x as f64, y as f64]));
            let value = f64::from(sample(p));
            if !(0. ..=255.).contains(&value) {
                return None;
            }
            let white = usize::from(x.abs().max(y.abs()) == r - 1);
            count[white] += 1.;
            level[white] += value;
            sq += value * value;
        }
    }
    let mu = [0, 1].map(|k| level[k] / count[k]);
    let var = (sq - level[0] * mu[0] - level[1] * mu[1]) / (count[0] + count[1]);
    let score = (mu[1] - mu[0]) / (2. * (var.max(0.) + 121.).sqrt());
    (score > 0.70).then_some(score.min(5.))
}

fn observe(
    state: &LatticeTransportState,
    version: Version,
    frames: &[M],
    initial: &[P],
    sample: &impl Fn(P) -> f32,
    budget: &BudgetTracker<'_>,
) -> Option<Vec<Observation>> {
    let n = version.matrix_size();
    let mut rings = Vec::with_capacity(12);
    for z in [[0., 0.], [1., 0.], [0., 1.]] {
        let position = add(
            state.tl_center,
            mv(state.basis, scaled(z, (state.rough_n - 7) as f64)),
        );
        let address = add([3.5; 2], scaled(z, (n - 7) as f64));
        rings.push(Ring {
            position,
            address,
            radius: 3,
            best: 0.,
            start: 0,
        });
    }
    for &a in version.alignment_centers() {
        for &b in version.alignment_centers() {
            let (x, y) = (usize::from(a), usize::from(b));
            if (x == 6 && (y == 6 || y + 7 == n)) || (y == 6 && x + 7 == n) {
                continue;
            }
            let address = [x as f64 + 0.5, y as f64 + 0.5];
            rings.push(Ring {
                address,
                position: [0.; 2],
                radius: 2,
                best: 0.,
                start: 0,
            });
        }
    }
    let mut votes = Vec::new();
    for (i, (&p, &basis)) in state.pts.iter().zip(frames).enumerate() {
        if i % 16 == 0 && !budget.can_afford_us(900) {
            return None;
        }
        for (which, ring) in rings.iter_mut().enumerate() {
            let finder = ring.radius == 3;
            let predicted = if finder { p } else { initial[i] };
            let origin = if finder { ring.position } else { ring.address };
            let rate = if finder { state.pitch_px } else { 1. };
            let gate = if finder { 6.0 } else { 9.8 };
            if norm2(sub(predicted, origin)) > gate * gate * rate * rate {
                continue;
            }
            let radius = if finder { 1.5 } else { 0.5 };
            for u in [-radius, radius] {
                for v in [-radius, radius] {
                    let center = add(p, mv(basis, [u, v]));
                    let pos = if finder {
                        center
                    } else {
                        add(initial[i], [u, v])
                    };
                    let d = norm2(sub(pos, origin)) / (rate * rate);
                    if d > if finder { 9. } else { 81. } {
                        continue;
                    }
                    let Some(score) = response(ring.radius, center, basis, sample) else {
                        continue;
                    };
                    let adjusted = score / (1. + 0.01 * d);
                    if adjusted > ring.best {
                        ring.best = adjusted;
                        ring.start = votes.len();
                    }
                    // Very dense, repeated texture must not grow the ledger unboundedly.
                    if votes.len() >= 8 * super::MAX_SITES {
                        return None;
                    }
                    votes.push(Vote {
                        which,
                        center,
                        basis,
                        score,
                        adjusted,
                    });
                }
            }
        }
    }
    let mut records = Vec::new();
    for (i, r) in rings.iter().enumerate() {
        if r.best <= 0. {
            continue;
        }
        let main = &votes[r.start];
        let Some(inv) = inverse(main.basis) else {
            continue;
        };
        let (mut weight, mut count, mut center, mut basis) = (0., 0u16, [0.; 2], [0.; 4]);
        for a in votes.iter().filter(|a| a.which == i) {
            if norm2(mv(inv, sub(a.center, main.center))) > 0.67 * 0.67 {
                continue;
            }
            weight += a.score;
            count = count.saturating_add(1);
            center = add(center, scaled(a.center, a.score));
            for k in 0..4 {
                basis[k] += a.basis[k] * a.score;
            }
        }
        if count == 0
            || main.adjusted < 0.80
            || main.score
                < if r.radius == 3 {
                    0.9
                } else if count > 1 {
                    1.25
                } else {
                    2.
                }
        {
            continue;
        }
        let basis = basis.map(|x| x / weight);
        if inverse(basis).is_none() {
            continue;
        }
        records.push(Observation {
            address: r.address,
            width: (2 * r.radius + 1) as u8,
            center: scaled(center, 1. / weight),
            basis,
            score: main.score,
            votes: count,
        });
    }
    Some(records)
}

fn chords(s: &LatticeTransportState, b: &BudgetTracker<'_>) -> Option<Vec<Chord>> {
    let radius: f64 = 3.6;
    let cutoff = 0.035;
    let strength = 4.;
    let ids = CellGrid2D::build(&s.z_norm, radius);
    let inv = s
        .local_frames
        .iter()
        .copied()
        .map(inverse)
        .collect::<Option<Vec<_>>>()?;
    let mut edges = Vec::with_capacity(12 * s.pts.len());
    for (i, &p) in s.z_norm.iter().enumerate() {
        if i % 16 == 0 && !b.can_afford_us(800) {
            return None;
        }
        ids.for_each_in_radius(p[0], p[1], radius, |j| {
            if j <= i {
                return;
            }
            let d = sub(s.z_norm[j], p);
            if norm2(d) > radius * radius {
                return;
            }
            let a = mv(inv[i], d);
            let z = mv(inv[j], d);
            let Some(step) = projective(a, z) else {
                return;
            };
            // Sampling radius is an acquisition constraint, separate from the projective identity.
            if !(0.19..36.).contains(&norm2(step)) {
                return;
            }
            let round = step.map(f64::round);
            if round == [0., 0.] {
                return;
            }
            let residual = norm2(sub(step, round)) / (0.32 * 0.32);
            let weight = 1.
                / ((1. + strength * norm2(sub(a, z)))
                    * (1. + 0.2 * norm2(step))
                    * (1. + residual * residual));
            if weight > cutoff {
                edges.push(Chord {
                    weight,
                    i: i as u16,
                    j: j as u16,
                    rounded: round.map(|x| x as i8),
                });
            }
        });
        if edges.len() > 64 * s.pts.len() {
            return None;
        }
    }
    Some(edges)
}

/// Fit local metric observations and known-pattern anchors on the same
/// corner set as a failed optical read. The caller always charges the
/// elapsed time, including discarded and interrupted proposals.
pub(crate) fn fit(
    state: &LatticeTransportState,
    seed: &LabeledLatticeSet,
    sample: impl Fn(P) -> f32,
    budget: &BudgetTracker<'_>,
    record: &mut ChordTrial,
) -> Option<LabeledLatticeSet> {
    record.outcome = "observe";
    let count = state.pts.len();
    if !(24..=super::MAX_SITES).contains(&count) || !budget.can_afford_us(1200) {
        return None;
    }
    let n = seed.qr_size;
    let version = Version::from_matrix_size(n)?;
    let start = budget.elapsed_us();
    let frames: Vec<M> = state
        .local_frames
        .iter()
        .map(|&f| product(state.basis, f))
        .collect();
    let rate = ((n - 7) as f64) / ((state.rough_n - 7) as f64);
    let origin: Vec<_> = state
        .z_norm
        .iter()
        .map(|&z| add([3.5; 2], scaled(sub(z, [3.5; 2]), rate)))
        .collect();
    let mut initial = origin.clone();
    for (&i, &label) in seed.vertex_ids.iter().zip(&seed.z_int) {
        initial[i] = label.map(f64::from);
    }
    record.patterns = observe(state, version, &frames, &initial, &sample, budget)?;
    if !record.patterns.iter().any(|x| x.width == 5) {
        record.outcome = "no-alignment";
        return None;
    }
    let mut support = vec![[0.; 3]; count];
    for f in &record.patterns {
        let Some(inv) = inverse(f.basis) else {
            continue;
        };
        for (i, &p) in state.pts.iter().enumerate() {
            let d = mv(inv, sub(p, f.center));
            if d[0].abs().max(d[1].abs()) > f64::from(f.width) * 0.5 + 0.6 {
                continue;
            }
            let y = add(d, f.address);
            let r = y.map(f64::round);
            let w = f.score.clamp(1., 3.) * (-norm2(sub(y, r)) / 0.15).exp();
            for k in 0..2 {
                support[i][k] += w * r[k];
            }
            support[i][2] += w;
        }
    }
    for off in [[0., 0.], [1., 0.], [0., 1.]] {
        let center = add(
            state.tl_center,
            mv(state.basis, scaled(off, (state.rough_n - 7) as f64)),
        );
        let z = add([3.5; 2], scaled(off, (n - 7) as f64));
        for (i, &p) in state.pts.iter().enumerate() {
            let Some(inv) = inverse(frames[i]) else {
                continue;
            };
            let d = mv(inv, sub(p, center));
            if d[0].abs().max(d[1].abs()) >= 4.5 || norm2(d) >= 5.6 * 5.6 {
                continue;
            }
            let y = add(d, z);
            let r = y.map(f64::round);
            let w = (-norm2(sub(y, r)) / 0.25).exp() / (1. + 0.05 * norm2(d));
            for k in 0..2 {
                support[i][k] += w * r[k];
            }
            support[i][2] += w;
        }
    }
    let mut votes = vec![0usize; count];
    let mut anchors = Vec::with_capacity(count);
    for (i, [u, v, w]) in support.into_iter().enumerate() {
        let (mut s, mut q) = (0.01, scaled(origin[i], 0.01));
        if w > 0.01 {
            votes[state.component[i]] += 1;
            s += 300. * w;
            q = add(q, [300. * u, 300. * v]);
        }
        anchors.push((i, scaled(q, 1. / s), s));
    }
    let measured = budget.elapsed_us();
    record.durations_us[0] = measured.saturating_sub(start);
    let constraints = votes.iter().sum();
    record.constrained = constraints;
    if constraints < 12 {
        record.outcome = "thin";
        return None;
    }
    record.outcome = "graph";
    let edges = chords(state, budget)?;
    let updated = budget.elapsed_us();
    record.chords = edges.len();
    record.durations_us[1] = updated.saturating_sub(measured);
    if edges.is_empty() {
        record.outcome = "no-edge";
        return None;
    }
    record.outcome = "fit";
    let x = controlled_fit(&initial, &edges, &anchors, budget, record)?;
    let thin = 0.375;
    // This is a soft fit. Reject non-finite coordinates before any cast,
    // even on an unreferenced component.
    if !x.iter().flatten().all(|x| x.is_finite()) {
        return None;
    }
    let mut v = Vec::with_capacity(count);
    let mut p = Vec::with_capacity(count);
    let mut z = Vec::with_capacity(count);
    let mut shifts = Vec::new();
    for (i, &root) in state.component.iter().enumerate() {
        if root == i {
            shifts.push((root, x[i].map(|a| a.round() as i32), votes[root]));
        }
        let k = x[i].map(f64::round);
        if norm2(sub(x[i], k)) <= thin * thin && k.iter().all(|&r| (0. ..=n as f64).contains(&r)) {
            v.push(i);
            p.push(state.pts[i]);
            z.push(k.map(|a| a as i32));
        }
    }
    record.retained = v.len();
    record.moved = seed
        .vertex_ids
        .iter()
        .zip(&seed.z_int)
        .filter(|&(&i, &q)| x[i].map(|v| v.round() as i32) != q)
        .count();
    if v.len() < 24 {
        record.outcome = "filtered";
        return None;
    }
    record.outcome = "fitted";
    Some(LabeledLatticeSet {
        qr_size: n,
        vote_support: constraints,
        z_int: z,
        p_px: p,
        vertex_ids: v,
        component_shifts: shifts,
    })
}

// Integer contraction x_i = y_{p(i)} + h_i.
// For an edge i -> j with observation d the transformed observation
// is d + h_i - h_j. Identical oriented rows can be merged by adding
// their weights even after robustification. Internal rows are constant
// on this subspace. The subspace itself is a hypothesis, so the
// resulting integral labels are always checked on independent code data.
struct Partition {
    groups: Vec<usize>,
    delta: Vec<[i8; 2]>,
    size: usize,
}
impl Partition {
    fn stars(count: usize, edges: &[Chord], threshold: f64) -> Self {
        let mut owner: Vec<_> = (0..count).collect();
        let mut delta = vec![[0i8; 2]; count];
        let mut wins = vec![threshold; count];
        for &e in edges {
            let (i, j) = e.ends();
            debug_assert!(i < j);
            // Rows are ordered by their lower endpoint. All assignments
            // of i have therefore finished when it can first be a root.
            if owner[i] == i && e.weight > wins[j] {
                owner[j] = i;
                delta[j] = e.rounded;
                wins[j] = e.weight;
            }
        }
        let mut size = 0;
        for i in 0..count {
            owner[i] = if owner[i] == i {
                size += 1;
                size - 1
            } else {
                owner[owner[i]]
            };
        }
        Self {
            groups: owner,
            delta,
            size,
        }
    }
    fn merge(&self, edges: &[Chord]) -> Vec<Chord> {
        const EMPTY: usize = usize::MAX;
        let mut first = vec![EMPTY; self.size];
        let mut next = Vec::with_capacity(edges.len());
        let mut reduced: Vec<Chord> = Vec::with_capacity(edges.len() / 3);
        for (idx, e) in edges.iter().enumerate() {
            let (i, j) = e.ends();
            let (a, b) = (self.groups[i], self.groups[j]);
            if a == b {
                next.push(EMPTY);
                continue;
            }
            next.push(core::mem::replace(&mut first[a.min(b)], idx));
        }
        let mut previous: Vec<usize> = vec![EMPTY; self.size];
        for (a, &edge) in first.iter().enumerate() {
            let mut k = edge;
            while k != EMPTY {
                let e = edges[k];
                k = next[k];
                let (i, j) = e.ends();
                let (s, t) = (self.groups[i], self.groups[j]);
                let b = s.max(t);
                let mut r = [0, 1].map(|c| e.rounded[c] + self.delta[i][c] - self.delta[j][c]);
                if t < s {
                    r = r.map(|v| -v);
                }
                if let Some(old) = reduced.get_mut(previous[b]) {
                    if usize::from(old.i) == a && old.rounded == r {
                        old.weight += e.weight;
                        continue;
                    }
                }
                previous[b] = reduced.len();
                reduced.push(Chord {
                    i: a as u16,
                    j: b as u16,
                    weight: e.weight,
                    rounded: r,
                });
            }
        }
        reduced
    }
    fn observations(
        &self,
        input: &[(usize, P, f64)],
        seed: &[P],
    ) -> (Vec<(usize, P, f64)>, Vec<P>) {
        let mut y = vec![[0.; 2]; self.size];
        let mut rhs = y.clone();
        let mut support = vec![0.; self.size];
        let mut count = vec![0usize; self.size];
        for (i, x) in seed.iter().enumerate() {
            let p = self.groups[i];
            y[p] = add(y[p], sub(*x, self.delta[i].map(f64::from)));
            count[p] += 1;
        }
        for &(i, q, w) in input {
            let p = self.groups[i];
            support[p] += w;
            rhs[p] = add(rhs[p], scaled(sub(q, self.delta[i].map(f64::from)), w));
        }
        let mut anchors = Vec::with_capacity(self.size);
        for k in 0..self.size {
            y[k] = scaled(y[k], 1. / count[k] as f64);
            if support[k] > 0. {
                anchors.push((k, scaled(rhs[k], 1. / support[k]), support[k]));
            }
        }
        (anchors, y)
    }
    fn lift(&self, y: &[P]) -> Vec<P> {
        self.groups
            .iter()
            .zip(&self.delta)
            .map(|(&k, &d)| add(y[k], d.map(f64::from)))
            .collect()
    }
}

fn controlled_fit(
    initial: &[P],
    original: &[Chord],
    constraints: &[(usize, P, f64)],
    budget: &BudgetTracker<'_>,
    record: &mut ChordTrial,
) -> Option<Vec<P>> {
    let cutoff = 0.3;
    let steps = 20;
    let groups = Partition::stars(initial.len(), original, cutoff);
    record.groups = groups.size;
    let edges = groups.merge(original);
    record.reduced = edges.len();
    let (anchors, mut y) = groups.observations(constraints, initial);
    if !budget.can_afford_us(750) {
        return None;
    }
    integrate(&edges, &anchors, &mut y, steps, budget, |k, err, robust| {
        let mut w = 100. * edges[k].weight;
        if robust {
            w /= (1. + 16. * norm2(err)).sqrt();
        }
        (w, scaled(err, w))
    })?;
    let mut x = groups.lift(&y);
    let mut accum = vec![[0.; 3]; x.len()];
    // One damped Jacobi sweep in the original space can break weak
    // contractions. A hard star substitution is not an assignment proof.
    {
        if !budget.can_afford_us(500) {
            return None;
        }
        for &(i, q, w) in constraints {
            accum[i][0] += q[0] * w;
            accum[i][1] += q[1] * w;
            accum[i][2] += w;
        }
        for &e in original {
            let (i, j) = e.ends();
            let d = e.rounded.map(f64::from);
            let z = sub(x[j], d);
            let u = add(x[i], d);
            let w = 100. * e.weight / (1. + 16. * norm2(sub(x[i], z))).sqrt();
            for k in 0..2 {
                accum[i][k] += w * z[k];
                accum[j][k] += w * u[k];
            }
            accum[i][2] += w;
            accum[j][2] += w;
        }
        for (v, &[a, b, w]) in x.iter_mut().zip(&accum) {
            if w > 0. {
                *v = add(scaled(*v, 0.2), scaled([a, b], 0.8 / w));
            }
        }
    }
    Some(x)
}

#[cfg(test)]
mod tests;
