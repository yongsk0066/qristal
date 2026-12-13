//! The image of an error support in a linear sketch of a block quotient.
//! If a common assignment is feasible at radius r, its two half-keys
//! coincide modulo the projected span of some r positions. Zero errors
//! and smaller supports are included by extending the support with zeros.
//! A hit still owes the full binary check in every block on the same ID.
//!
//! Build each small span once per support, not once per candidate pair.
//! Search cost is proportional to the number of supports times the sum
//! of the half lengths, plus actual hash probes and full checks.

use super::fault::Search;
use super::*;
use crate::syndrome::{passes_minors, BlockQuotient, Sketch};

#[derive(Clone)]
struct Span {
    pivots: u64,
    row: [u64; 64],
    expression: [u16; 64],
}

impl Span {
    fn new() -> Self {
        Self {
            pivots: 0,
            row: [0; 64],
            expression: [0; 64],
        }
    }

    #[inline]
    fn key(&self, mut x: u64) -> u64 {
        while x & self.pivots != 0 {
            x ^= self.row[(x & self.pivots).trailing_zeros() as usize];
        }
        x
    }

    /// The sidecar remembers a preimage on the two symbols. It is
    /// a proposal, never a proof of membership in the full quotient.
    #[inline]
    fn reduce(&self, mut x: u64) -> (u64, u16) {
        let mut mask = 0;
        while x & self.pivots != 0 {
            let i = (x & self.pivots).trailing_zeros() as usize;
            x ^= self.row[i];
            mask ^= self.expression[i];
        }
        (x, mask)
    }

    fn insert(&mut self, column: u64, source: u16) {
        let (r, mask) = self.reduce(column);
        if r != 0 {
            let p = r.trailing_zeros() as usize;
            self.row[p] = r;
            self.expression[p] = mask ^ source;
            self.pivots |= 1 << p;
        }
    }

    fn extend(&mut self, columns: &[u64; 8], offset: usize) {
        for (bit, &column) in columns.iter().enumerate() {
            if column != 0 {
                self.insert(column, 1 << (bit + offset));
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Seed {
    pub block: usize,
    positions: [usize; 2],
    errors: [u8; 2],
}

impl Seed {
    pub fn verify(self, q: &BlockQuotient, mut s: Syndrome) -> Option<Vec<usize>> {
        let mut support = Vec::with_capacity(2);
        for (j, e) in self.positions.into_iter().zip(self.errors) {
            if e == 0 {
                continue;
            }
            if e & q.unknown()[j] != 0 {
                return None;
            }
            s ^= q.column(j, e)?;
            support.push(j);
        }
        (!support.is_empty() && q.remainder(s).is_zero()).then_some(support)
    }
}

struct Support<'a> {
    block: usize,
    positions: [usize; 2],
    singles: &'a [(usize, Span)],
    span: &'a Span,
}

impl Support<'_> {
    fn explain(&self, residual: u64) -> Option<Seed> {
        if residual == 0 {
            return None;
        }
        // Even when the current support has size two, classification
        // must choose radius one when a singleton is possible. Absence
        // from the projected singleton union rules it out in the full
        // quotient, including after conditional masks are tightened.
        for (j, one) in self.singles {
            if one.key(residual) == 0 {
                let (_, mask) = one.reduce(residual);
                return Some(Seed {
                    block: self.block,
                    positions: [*j, *j],
                    errors: mask.to_le_bytes(),
                });
            }
        }
        let (rest, mask) = self.span.reduce(residual);
        (rest == 0).then_some(Seed {
            block: self.block,
            positions: self.positions,
            errors: mask.to_le_bytes(),
        })
    }
}

// All storage is reused while changing the hypothesized error positions.
// Each key collision is resolved by equality of the entire reduced key.
struct Index {
    head: Vec<usize>,
    next: Vec<usize>,
    keys: Vec<u64>,
    visited: Vec<u64>,
    pending: usize,
    shift: u32,
}

impl Index {
    fn new(left: usize, count: usize) -> Self {
        let capacity = (2 * left).next_power_of_two();
        Self {
            head: vec![usize::MAX; capacity],
            next: vec![usize::MAX; left],
            keys: vec![0; left],
            pending: count,
            visited: vec![0; count.div_ceil(64)],
            shift: 64 - capacity.trailing_zeros(),
        }
    }

    fn bucket(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9e3779b97f4a7c15) >> self.shift) as usize
    }

    fn probe(
        &mut self,
        search: &mut Search<'_, '_>,
        keys: &[u64],
        support: Support<'_>,
        radius: usize,
    ) -> bool {
        let span = support.span;
        if !search.more() {
            return false;
        }
        self.head.fill(usize::MAX);
        let count = search.left.len();
        for (index, &raw) in keys[..count].iter().enumerate().rev() {
            if index % 256 == 255 && !search.more() {
                return false;
            }
            let key = span.key(raw);
            self.keys[index] = key;
            let slot = self.bucket(key);
            self.next[index] = self.head[slot];
            self.head[slot] = index;
        }
        for (j, &raw) in keys[count..].iter().enumerate() {
            if j % 128 == 127 && !search.more() {
                return false;
            }
            search.stats.probes += 1;
            let right = span.key(raw);
            let mut i = self.head[self.bucket(right)];
            let mut chain = 0;
            while i != usize::MAX {
                chain += 1;
                if chain % 128 == 0 && !search.more() {
                    return false;
                }
                if self.keys[i] == right {
                    // The same residual may have several admissible
                    // supports. Charge its full check exactly once.
                    let id = j * count + i;
                    let word = &mut self.visited[id / 64];
                    let bit = 1 << (id % 64);
                    if *word & bit == 0 {
                        *word |= bit;
                        let seed = support.explain(keys[i] ^ raw);
                        if !search.check_seeded(search.left[i], search.right[j], radius, seed) {
                            return false;
                        }
                        self.pending -= 1;
                        if self.pending == 0 {
                            return true;
                        }
                    }
                }
                i = self.next[i];
            }
        }
        true
    }
}

/// Where enough consecutive checks survive erasing every touched
/// symbol, a cached half-sequence beats a separate index for each
/// support. The relaxation never decides feasibility, even at zero.
pub(super) fn minors(search: &mut Search<'_, '_>, radius: usize) -> Option<bool> {
    let l = search.left.len();
    let r = search.right.len();
    let block = search
        .blocks
        .iter()
        .max_by_key(|b| b.q.checks_after_relaxation())?;
    let checks = block.q.checks_after_relaxation();
    if checks < 2 * radius + 1 || l * r <= 4 || (radius == 1 && l * r > (l + r) * block.q.n) {
        return None;
    }
    let mut seq = Vec::with_capacity(l + r);
    for (halves, range, init) in [
        (search.left, 0..search.split, block.base),
        (
            search.right,
            search.split..block.deltas.len(),
            Syndrome::default(),
        ),
    ] {
        for (j, half) in halves.iter().enumerate() {
            if j % 16 == 0 && !search.more() {
                return Some(false);
            }
            seq.push(
                block
                    .q
                    .annihilate(block.syndrome(half.code, range.clone(), init)),
            );
        }
    }
    // At most four overlapping minors. Every one of them has to vanish.
    let len = checks.min(2 * radius + 4);
    let mut w = [0; 8];
    for (j, right) in seq[l..].iter().enumerate() {
        for (i, left) in seq[..l].iter().enumerate() {
            if i % 64 == 0 && !search.more() {
                return Some(false);
            }
            search.stats.probes += 1;
            for k in 0..len {
                w[k] = left[k] ^ right[k];
            }
            if passes_minors(&w[..len], radius)
                && !search.check(search.left[i], search.right[j], radius)
            {
                return Some(false);
            }
        }
    }
    Some(true)
}

pub(super) fn probe(search: &mut Search<'_, '_>, id: usize, radius: usize) -> bool {
    let block = &search.blocks[id];
    let count = search.left.len() * search.right.len();
    // Avoid an unbounded allocation. The direct search uses the same
    // check and obeys the same work limit, including on saturated blocks.
    if count > 1_048_576 || block.q.dimension() == 0 || count < 5 {
        return search.full(radius);
    }
    let q = &block.q;
    let sketch = Sketch::new(q);
    let mut keys = Vec::with_capacity(search.left.len() + search.right.len());
    for (halves, range, init) in [
        (search.left, 0..search.split, block.base),
        (
            search.right,
            search.split..block.deltas.len(),
            Syndrome::default(),
        ),
    ] {
        for (j, half) in halves.iter().enumerate() {
            if j % 16 == 0 && !search.more() {
                return false;
            }
            keys.push(sketch.project(q.remainder(block.syndrome(half.code, range.clone(), init))));
        }
    }
    // Every assignment lies in anchor + F, where F spans all changes
    // within either half. For a support S to work for even one assignment
    // we need [anchor]_F in the image of V_S in the *second* quotient.
    // Project the columns through F once, before indexing any assignment.
    let l = search.left.len();
    let mut family = Span::new();
    for half in [&keys[..l], &keys[l..]] {
        for (i, &x) in half.iter().enumerate() {
            if i % 128 == 127 && !search.more() {
                return false;
            }
            family.insert(x ^ half[0], 0);
        }
    }
    let anchor = family.key(keys[0] ^ keys[l]);
    let mut columns = Vec::new();
    let mut singles = Vec::new();
    for j in q.known_positions() {
        if !search.more() {
            return false;
        }
        let raw = sketch.symbol(q, j);
        let mut single = Span::new();
        single.extend(&raw, 0);
        singles.push((j, single));
        columns.push((raw, raw.map(|col| family.key(col))));
    }
    if columns.len() < radius {
        return search.full(radius);
    }
    let mut index = Index::new(search.left.len(), count);
    for (i, (j, single)) in singles.iter().enumerate() {
        let mut relaxed = Span::new();
        if anchor != 0 {
            relaxed.extend(&columns[i].1, 0);
        }
        if radius == 1 {
            search.stats.supports_tested += 1;
            if anchor != 0 && relaxed.key(anchor) != 0 {
                search.stats.supports_pruned += 1;
                continue;
            }
            let support = Support {
                block: id,
                positions: [*j, *j],
                singles: &[],
                span: single,
            };
            if !index.probe(search, &keys, support, 1) {
                return false;
            }
            if index.pending == 0 {
                return true;
            }
        } else {
            for (k, (position, _)) in singles.iter().enumerate().skip(i + 1) {
                if k % 32 == 0 && !search.more() {
                    return false;
                }
                search.stats.supports_tested += 1;
                if anchor != 0 {
                    let mut test = relaxed.clone();
                    test.extend(&columns[k].1, 8);
                    if test.key(anchor) != 0 {
                        search.stats.supports_pruned += 1;
                        continue;
                    }
                }
                let mut pair = single.clone();
                pair.extend(&columns[k].0, 8);
                let support = Support {
                    block: id,
                    positions: [*j, *position],
                    singles: &singles,
                    span: &pair,
                };
                if !index.probe(search, &keys, support, 2) {
                    return false;
                }
                if index.pending == 0 {
                    return true;
                }
            }
        }
    }
    true
}
