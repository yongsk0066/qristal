//! Integrate integer jumps in stable Kruskal order. A potential is the
//! address relative to a parent. The smallest site in each component is
//! its root, so every component has the same origin as a raster-order DFS.
use super::MAX_SITES;
use alloc::{vec, vec::Vec};

const _: () = assert!(MAX_SITES < u16::MAX as usize);
const _: () = assert!(MAX_SITES * 18 < i32::MAX as usize);

/// Keep the full sorting key. Cost < 0.44 implies a jump norm < 19
/// and the reliability weight belongs to 1..=100.
#[derive(Clone, Copy)]
pub(super) struct Candidate {
    cost: f64,
    from: u16,
    to: u16,
    dx: i8,
    dy: i8,
    weight: u8,
}

impl Candidate {
    pub(super) fn new(cost: f64, i: usize, j: usize, dx: i32, dy: i32, weight: i64) -> Self {
        debug_assert!(cost.is_finite() && cost.is_sign_positive());
        debug_assert!(i < MAX_SITES && j < MAX_SITES);
        debug_assert!(dx.unsigned_abs().max(dy.unsigned_abs()) <= 18);
        debug_assert!((1..=100).contains(&weight));
        Self {
            cost,
            from: i as u16,
            to: j as u16,
            dx: dx as i8,
            dy: dy as i8,
            weight: weight as u8,
        }
    }
    fn unpack(self) -> (usize, usize, i32, i32, i64) {
        (
            self.from.into(),
            self.to.into(),
            self.dx.into(),
            self.dy.into(),
            self.weight.into(),
        )
    }
}

#[derive(Clone, Copy)]
struct Link {
    parent: usize,
    delta: [i32; 2],
}

/// Return the root and the site minus root translation. Path halving
/// composes two exact transitions and preserves the potential difference.
#[inline]
fn root(links: &mut [Link], mut site: usize) -> (usize, [i32; 2]) {
    let mut z = [0; 2];
    loop {
        let a = links[site];
        if a.parent == site {
            return (site, z);
        }
        let b = links[a.parent];
        let delta = [a.delta[0] + b.delta[0], a.delta[1] + b.delta[1]];
        links[site] = Link {
            parent: b.parent,
            delta,
        };
        z[0] += delta[0];
        z[1] += delta[1];
        site = b.parent;
    }
}

pub(super) struct Integrated {
    pub edges: Vec<(usize, usize, i32, i32, i64)>,
    pub tree_addresses: Vec<[i32; 2]>,
    pub component: Vec<usize>,
    pub tree_conflicts: usize,
}

// Stable sorting of a large observation graph can otherwise run past
// cancellation without a single poll. Positive finite costs have unsigned
// bit order. Split on the highest differing bits, preserving the raster
// order of equal keys. Even a dense tie bucket either terminates or loses
// eight significant bits at each level. Only short runs use a comparison
// sort, so no affinity or weight is rounded to obtain the checkpoints.
const CHUNK: usize = 512;
fn order(edges: &mut [Candidate], tmp: &mut [Candidate], live: &impl Fn() -> bool) -> Option<()> {
    if edges.len() <= CHUNK {
        edges.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        return Some(());
    }
    let first = edges[0].cost.to_bits();
    let mut varying = 0;
    for run in edges.chunks(CHUNK) {
        if !live() {
            return None;
        }
        for e in run {
            varying |= first ^ e.cost.to_bits();
        }
    }
    if varying == 0 {
        return Some(());
    }
    let shift = 56u32.saturating_sub(varying.leading_zeros());
    let bin = |e: &Candidate| ((e.cost.to_bits() >> shift) as u8) as usize;
    let mut ends = [0usize; 256];
    for run in edges.chunks(CHUNK) {
        if !live() {
            return None;
        }
        for e in run {
            ends[bin(e)] += 1;
        }
    }
    let mut p = 0;
    for cursor in &mut ends {
        let n = *cursor;
        *cursor = p;
        p += n;
    }
    for run in edges.chunks(CHUNK) {
        if !live() {
            return None;
        }
        for e in run {
            let cursor = &mut ends[bin(e)];
            tmp[*cursor] = *e;
            *cursor += 1;
        }
    }
    let (mut start, mut polled) = (0, 0);
    for end in ends {
        if end == start {
            continue;
        }
        if end - polled >= CHUNK {
            if !live() {
                return None;
            }
            polled = end;
        }
        if end > start + 1 {
            order(&mut tmp[start..end], &mut edges[start..end], live)?;
        }
        for (a, b) in edges[start..end]
            .chunks_mut(CHUNK)
            .zip(tmp[start..end].chunks(CHUNK))
        {
            if end - start > CHUNK && !live() {
                return None;
            }
            a.copy_from_slice(b);
        }
        start = end;
    }
    Some(())
}

pub(super) fn integrate(
    n: usize,
    mut candidates: Vec<Candidate>,
    live: impl Fn() -> bool,
) -> Option<Integrated> {
    if !live() {
        return None;
    }
    if candidates.len() > CHUNK {
        let mut tmp = vec![candidates[0]; candidates.len()];
        order(&mut candidates, &mut tmp, &live)?;
    } else {
        order(&mut candidates, &mut [], &live)?;
    }
    let mut links: Vec<_> = (0..n)
        .map(|parent| Link {
            parent,
            delta: [0, 0],
        })
        .collect();
    let mut edges = Vec::with_capacity(candidates.len());
    let mut tree_conflicts = 0;
    for (k, e) in candidates.into_iter().enumerate() {
        if k % CHUNK == 0 && !live() {
            return None;
        }
        let (i, j, du, dv, w) = e.unpack();
        let (a, x) = root(&mut links, i);
        let (b, y) = root(&mut links, j);
        // z_b - z_a = z_i - z_a + jump_ij - (z_j - z_b).
        let delta = [x[0] + du - y[0], x[1] + dv - y[1]];
        if a == b {
            // Subsequent unions can only translate this entire component.
            tree_conflicts += usize::from(delta != [0, 0]);
        } else if a < b {
            links[b] = Link { parent: a, delta };
        } else {
            links[a] = Link {
                parent: b,
                delta: [-delta[0], -delta[1]],
            };
        }
        edges.push((i, j, du, dv, w));
    }
    let mut component = vec![0; n];
    let mut tree_addresses = vec![[0; 2]; n];
    for i in 0..n {
        if i % CHUNK == 0 && !live() {
            return None;
        }
        (component[i], tree_addresses[i]) = root(&mut links, i);
    }
    live().then_some(Integrated {
        edges,
        tree_addresses,
        component,
        tree_conflicts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dense_costs_keep_all_low_bits_and_interrupt_before_publication() {
        use core::cell::Cell;
        let mut state = 41u32;
        let mut uniform = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        let costs: Vec<_> = (0..16000)
            .map(|i| {
                let cost = match i % 5 {
                    0 => 0.2,
                    1 => f64::from_bits(0.2f64.to_bits() + u64::from(uniform() % 10)),
                    2 => 0.31 + f64::from(uniform()) * 1e-16,
                    _ => 0.024 + 0.41 * f64::from(uniform()) / f64::from(u32::MAX),
                };
                Candidate::new(cost, i % 1024, (i / 1024) + 1024, 0, 1, 5)
            })
            .collect();
        let mut sorted = costs.clone();
        sorted.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        let got = integrate(1040, costs.clone(), || true).unwrap();
        assert_eq!(
            got.edges,
            sorted
                .into_iter()
                .map(Candidate::unpack)
                .collect::<Vec<_>>()
        );
        for limit in [1, 35, 68, 98, 120] {
            let calls = Cell::new(0);
            let aborted = integrate(1040, costs.clone(), || {
                calls.set(calls.get() + 1);
                calls.get() < limit
            });
            assert!(aborted.is_none());
            assert_eq!(calls.get(), limit);
        }
    }

    #[test]
    fn exact_order_component_gauge_and_conflicts_include_ties_and_isolates() {
        assert_eq!(core::mem::size_of::<Candidate>(), 16);
        let mut x = 0xbabe_0731_u32;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x as usize
        };
        for n in 2..100 {
            let mut raw = Vec::new();
            for _ in 0..n * 7 {
                let (i, j) = (next() % (n - 1), next() % (n - 1));
                if i == j {
                    continue;
                }
                raw.push((
                    next() % 5,
                    i,
                    j,
                    (next() % 37) as i32 - 18,
                    (next() % 37) as i32 - 18,
                    1 + (next() % 100) as i64,
                ));
            }
            let out = integrate(
                n,
                raw.iter()
                    .map(|&(s, i, j, u, v, w)| Candidate::new(s as f64 / 20., i, j, u, v, w))
                    .collect(),
                || true,
            )
            .unwrap();
            raw.sort_by_key(|e| e.0);
            let mut z = vec![[0; 2]; n];
            let mut part: Vec<_> = (0..n).collect();
            // Independent dense reference. Move every vertex during a union.
            for (k, &(_, i, j, u, v, w)) in raw.iter().enumerate() {
                assert_eq!(out.edges[k], (i, j, u, v, w));
                let (a, b) = (part[i], part[j]);
                if a == b {
                    continue;
                }
                let sign = if a < b { 1 } else { -1 };
                let shift = [
                    sign * (z[i][0] + u - z[j][0]),
                    sign * (z[i][1] + v - z[j][1]),
                ];
                for p in 0..n {
                    if part[p] == a.max(b) {
                        part[p] = a.min(b);
                        z[p][0] += shift[0];
                        z[p][1] += shift[1];
                    }
                }
            }
            assert_eq!(out.tree_addresses, z);
            assert_eq!(out.component, part);
            assert_eq!(
                out.tree_conflicts,
                raw.iter()
                    .filter(|&&(_, i, j, u, v, _)| z[j] != [z[i][0] + u, z[i][1] + v])
                    .count()
            );
        }
    }
}
