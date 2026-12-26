//! Effects of re-observing a set of QR modules under one fixed layout.
//!
//! A forecast removes columns of the unknown-bit matrix. It does not
//! predict the signs, the reliability of a new read, or decoder success.
//! A revision, in contrast, may introduce new erasures or flip known signs.
//! Neither operation has access to the verification ledger.
use super::{BlockEvidence, BlockQuotient};
use alloc::vec::Vec;

/// Structural unknowns for one deinterleaved RS block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub unknown_bits: usize,
    pub unknown_symbols: usize,
    pub rank: usize,
    pub checks: usize,
}

impl Shape {
    fn from_basis(q: &BlockQuotient) -> Self {
        Self {
            unknown_bits: q.unknown().iter().map(|b| b.count_ones() as usize).sum(),
            unknown_symbols: q.unknown().iter().filter(|&&b| b != 0).count(),
            rank: q.rank(),
            checks: q.ec,
        }
    }
    /// Kernel dimension. Counts free bits of a completion only for a
    /// consistent syndrome in the specified known-sign model.
    pub fn nullity(self) -> usize {
        self.unknown_bits - self.rank
    }
    /// Residual binary checks, independent of whether the RHS is feasible.
    pub fn residual(self) -> usize {
        8 * self.checks - self.rank
    }
    /// Remaining erasure-only burden if every touched symbol is erased.
    /// Zero does not imply that the known symbols are correct.
    pub fn symbol_deficit(self) -> usize {
        self.unknown_symbols.saturating_sub(self.checks)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockState {
    pub shape: Shape,
    pub consistent: bool,
}

impl BlockState {
    pub fn completion_dimension(self) -> Option<usize> {
        self.consistent.then(|| self.shape.nullity())
    }
}

/// A projection onto a subset of the original unknown bits. The released
/// bit count splits exactly into lost kernel dimensions and new checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Forecast {
    pub parent: BlockState,
    pub remaining: Shape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Revision {
    pub parent: BlockState,
    pub observed: BlockState,
    pub released: usize,
    pub newly_unknown: usize,
    pub known_flips: usize,
    pub changed_symbols: usize,
}

/// Number of unknown bits that would have to be supplied perfectly to
/// meet two *count* limits. No sign or verification decision is implied.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Burden {
    pub remaining_bits: usize,
    pub remaining_symbols: usize,
    pub binary: usize,
    pub symbol: usize,
}

impl Burden {
    fn from_mask(checks: usize, unknown: &[u8]) -> Self {
        // Exact relaxation of the two 0.5 count gates. These numbers
        // describe a comparison, not authorization to enter either decoder.
        let mut histogram = [0usize; 9];
        for &mask in unknown {
            histogram[mask.count_ones() as usize] += 1;
        }
        let remaining_bits = histogram
            .iter()
            .enumerate()
            .map(|(i, n)| i * n)
            .sum::<usize>();
        let remaining_symbols = unknown.len() - histogram[0];
        let binary = remaining_bits.saturating_sub((8 * checks).saturating_sub(32).min(120));
        let mut left = remaining_symbols.saturating_sub(checks.saturating_sub(2));
        let mut symbol = 0;
        // An erased symbol must be completed in full. Exchange a more
        // expensive one for a cheaper one until this prefix is optimal.
        for (price, count) in histogram.iter().enumerate().skip(1) {
            let paid = left.min(*count);
            left -= paid;
            symbol += price * paid;
        }
        Self {
            remaining_bits,
            remaining_symbols,
            binary,
            symbol,
        }
    }
    pub fn mixed(self) -> usize {
        self.binary.min(self.symbol)
    }
}

impl BlockEvidence {
    /// Reuse the basis already computed by measure/update.
    pub fn observed_block(&self, index: usize) -> Option<BlockState> {
        let (q, syndrome) = self.quotient(index)?;
        Some(BlockState {
            shape: Shape::from_basis(q),
            consistent: q.remainder(syndrome).is_zero(),
        })
    }

    /// Structural projection assuming the selected unknown coordinates
    /// become known and all other observations stay fixed. Function modules
    /// and QR remainder bits do not contribute. Cancellation returns no
    /// estimate, never an optimistic partial rank.
    pub fn forecast(
        &self,
        selected: &[bool],
        mut more: impl FnMut() -> bool,
    ) -> Option<Vec<Forecast>> {
        let masks = self.remaining_masks(selected, &mut more)?;
        masks
            .iter()
            .enumerate()
            .map(|(i, mask)| {
                if !more() {
                    return None;
                }
                let parent = self.observed_block(i)?;
                let q = &self.blocks[i].q;
                let remaining = if q.unknown() == mask {
                    parent.shape
                } else if parent.shape.nullity() == 0 {
                    // Every subset of independent columns is independent.
                    // This shortcut applies to rank only, never to a reread.
                    let b = Burden::from_mask(q.ec, mask);
                    Shape {
                        unknown_bits: b.remaining_bits,
                        unknown_symbols: b.remaining_symbols,
                        rank: b.remaining_bits,
                        checks: q.ec,
                    }
                } else {
                    Shape::from_basis(&BlockQuotient::new_until(q.ec, mask, &mut more)?)
                };
                Some(Forecast { parent, remaining })
            })
            .collect()
    }

    /// Cheap comparison without factoring the remaining columns.
    pub fn burden(&self, selected: &[bool], mut more: impl FnMut() -> bool) -> Option<Vec<Burden>> {
        self.remaining_masks(selected, &mut more)?
            .iter()
            .zip(&self.blocks)
            .map(|(mask, b)| more().then(|| Burden::from_mask(b.q.ec, mask)))
            .collect()
    }

    fn remaining_masks(
        &self,
        selected: &[bool],
        more: &mut impl FnMut() -> bool,
    ) -> Option<Vec<Vec<u8>>> {
        let n = self.key.version.matrix_size();
        if selected.len() != n * n || !more() {
            return None;
        }
        let mut masks: Vec<_> = self.blocks.iter().map(|b| b.q.unknown().to_vec()).collect();
        for (i, p) in self.sites().iter().enumerate() {
            if i % 256 == 0 && !more() {
                return None;
            }
            if selected[p.module] {
                masks[p.block][p.symbol] &= !p.mask;
            }
        }
        Some(masks)
    }

    /// Compare actual signs and erasures over the entire block. A changed
    /// mask, EC level or version invalidates the mapping, even at the same
    /// pixel coordinates.
    pub fn revision(&self, after: &Self, index: usize) -> Option<Revision> {
        if self.key != after.key {
            return None;
        }
        let (a, u, _) = self.block(index)?;
        let (b, v, _) = after.block(index)?;
        let mut r = Revision {
            parent: self.observed_block(index)?,
            observed: after.observed_block(index)?,
            released: 0,
            newly_unknown: 0,
            known_flips: 0,
            changed_symbols: 0,
        };
        for i in 0..a.len() {
            let flip = (a[i] ^ b[i]) & !(u[i] | v[i]);
            r.released += (u[i] & !v[i]).count_ones() as usize;
            r.newly_unknown += (v[i] & !u[i]).count_ones() as usize;
            r.known_flips += flip.count_ones() as usize;
            r.changed_symbols += usize::from(flip != 0 || u[i] != v[i]);
        }
        Some(r)
    }
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::{DecodedFormat, EcLevel, SoftGrid};
    use alloc::vec;

    fn read(n: usize) -> (SoftGrid, DecodedFormat) {
        (
            SoftGrid::new(n, vec![4.; n * n]).unwrap(),
            DecodedFormat {
                ec_level: EcLevel::H,
                mask: 2,
                hamming_errors: 0,
                score: 0.,
            },
        )
    }

    #[test]
    fn completing_the_cheapest_symbols_is_optimal() {
        for checks in [3usize, 5, 27] {
            for mask in [vec![7, 3, 1, 255, 128, 0, 0], vec![255; 7], vec![0; 7]] {
                let b = Burden::from_mask(checks, &mask);
                let mut cost = usize::MAX;
                for chosen in 0..1usize << mask.len() {
                    let mut remaining = b.remaining_symbols;
                    let mut price = 0;
                    for (i, v) in mask.iter().enumerate() {
                        if chosen & (1 << i) != 0 && *v != 0 {
                            remaining -= 1;
                            price += v.count_ones() as usize;
                        }
                    }
                    if remaining <= checks - 2 {
                        cost = cost.min(price);
                    }
                }
                assert_eq!(b.symbol, cost);
            }
        }
        assert_eq!(Burden::from_mask(30, &[255; 16]).binary, 8);
    }

    #[test]
    fn exact_projection_agrees_with_full_rebuild_across_large_and_partial_blocks() {
        for n in [21, 41, 61, 177] {
            let (g, fmt) = read(n);
            let u: Vec<_> = (0..n * n).map(|i| u8::from(i % 11 != 0)).collect();
            let e = BlockEvidence::measure(&g, fmt, &u, || true).unwrap();
            for stride in [1, 3, 17] {
                let sel: Vec<_> = (0..n * n).map(|i| i % stride == 0).collect();
                let v: Vec<_> = u
                    .iter()
                    .zip(&sel)
                    .map(|(&b, &x)| if x { 0 } else { b })
                    .collect();
                let rebuilt = BlockEvidence::measure(&g, fmt, &v, || true).unwrap();
                let plan = e.forecast(&sel, || true).unwrap();
                assert_eq!(plan.len(), e.block_count());
                let costs = e.burden(&sel, || true).unwrap();
                assert!(!costs.is_empty() && e.burden(&sel, || false).is_none());
                for (i, p) in plan.iter().enumerate() {
                    let r = e.revision(&rebuilt, i).unwrap();
                    assert_eq!(r.observed.shape, p.remaining);
                    assert_eq!(p.remaining.unknown_bits, costs[i].remaining_bits);
                    assert_eq!(p.remaining.unknown_symbols, costs[i].remaining_symbols);
                    assert_eq!(r.newly_unknown + r.known_flips, 0);
                    let old = p.parent.shape;
                    assert_eq!(
                        r.released,
                        (old.nullity() - p.remaining.nullity())
                            + (p.remaining.residual() - old.residual())
                    );
                }
            }
            assert!(e.forecast(&[], || true).is_none());
            let mut left = 2;
            assert!(e
                .forecast(&vec![true; n * n], || {
                    left -= 1;
                    left > 0
                })
                .is_none());
        }
    }

    #[test]
    fn revision_separates_lost_support_from_known_flips_and_layout_changes() {
        let (mut g, mut fmt) = read(21);
        let mut u = vec![0; 441];
        let a = BlockEvidence::measure(&g, fmt, &u, || true).unwrap();
        let sites = a.sites();
        u[sites[0].module] = 1;
        g.llr[sites[1].module] *= -1.;
        let b = BlockEvidence::measure(&g, fmt, &u, || true).unwrap();
        let r = a.revision(&b, 0).unwrap();
        assert_eq!(
            [
                r.released,
                r.newly_unknown,
                r.known_flips,
                r.changed_symbols
            ],
            [0, 1, 1, 1]
        );
        assert_eq!(r.observed.shape.nullity(), 0);
        assert_eq!(r.observed.completion_dimension(), None);
        fmt.mask = 4;
        let c = BlockEvidence::measure(&g, fmt, &u, || true).unwrap();
        assert_eq!(b.revision(&c, 0), None);
    }
}
