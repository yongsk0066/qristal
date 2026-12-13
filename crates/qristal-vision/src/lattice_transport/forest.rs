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

pub(super) fn integrate(n: usize, mut candidates: Vec<Candidate>) -> Integrated {
    // Stable ties matter. An equally cheap edge can encode a different jump.
    candidates.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    let mut links: Vec<_> = (0..n)
        .map(|parent| Link {
            parent,
            delta: [0, 0],
        })
        .collect();
    let mut edges = Vec::with_capacity(candidates.len());
    let mut tree_conflicts = 0;
    for e in candidates {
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
        (component[i], tree_addresses[i]) = root(&mut links, i);
    }
    Integrated {
        edges,
        tree_addresses,
        component,
        tree_conflicts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
            );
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
