//! A confidence filtration on a single block. No likelihood model is
//! required. The costs need only specify a weak order, including ties.
use super::{bits, BlockQuotient, ConflictWitness, Feasibility, Syndrome};
use alloc::{vec, vec::Vec};

/// Exact only for the model in which any subset of the admitted bits may
/// change, with arbitrary changes in the original erasures. In particular
/// this is NOT the minimum number of symbol errors, or a decoded message.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct Frontier {
    /// Minimum possible maximum cost of a changed known bit.
    pub cost: u8,
    /// Annihilates every strictly cheaper column and all original
    /// erasures. Odd parity on the RHS. Its intersection with the tied
    /// tier must be hit by any completion at the first feasible cost.
    pub witness: ConflictWitness,
    /// Per-symbol masks of known bits changed in ALL completions up to
    /// this cost. These may include bits cheaper than the last tier.
    pub forced: Vec<u8>,
    /// Number of possible words at the threshold is 2^nullity.
    pub nullity: usize,
    pub admitted: usize,
}

impl BlockQuotient {
    /// Project a uniquely determined partial correction back to the erased
    /// coordinates. The erased basis is in insertion order. If it is full
    /// column rank, the i-th original column reduces to the i-th pivot
    /// modulo the earlier columns. Peeling in reverse recovers its
    /// coefficient without a second elimination or a stored inverse.
    /// A zero right hand side still requires zero erasure nullity.
    pub(crate) fn unique_erasure_lift(
        &self,
        mut rhs: Syndrome,
        mut more: impl FnMut() -> bool,
    ) -> Option<Vec<u8>> {
        if !more() || self.erasure_nullity() != 0 || !self.remainder(rhs).is_zero() {
            return None;
        }
        let mut lift = vec![0; self.n];
        let mut k = self.rank();
        for (j, &mask) in self.unknown.iter().enumerate().rev() {
            let mut bits_left = mask;
            while bits_left != 0 {
                k = k.checked_sub(1)?;
                if k % 8 == 0 && !more() {
                    return None;
                }
                // Match bits(mask), which streams from LSB to MSB.
                let bit = 128u8 >> bits_left.leading_zeros();
                bits_left ^= bit;
                let mut reduced = rhs;
                for &(row, col) in &self.erased.0[..k] {
                    if reduced.at(row) {
                        reduced ^= col;
                    }
                }
                if reduced.at(self.erased.0[k].0) {
                    lift[j] |= bit;
                    rhs ^= Syndrome::column(self.n, self.ec, j, bit);
                }
            }
        }
        (k == 0 && rhs.is_zero() && more()).then_some(lift)
    }

    /// Find the first nonempty affine fiber as the threshold rises. Byte
    /// j has `costs[j][k]` for mask `1 << k`. Existing erasures are always free.
    /// Feasible(None) means they already suffice. Incomplete means no
    /// conclusion, even if a solution was found before finishing a tie.
    pub fn first_feasible_tier(
        &self,
        s: Syndrome,
        costs: &[[u8; 8]],
        more: impl FnMut() -> bool,
    ) -> Feasibility<Option<Frontier>> {
        self.first_through(s, costs, u8::MAX, more)
    }

    // All costs above the ceiling are excluded together, including ties.
    // Inconsistent only excludes assignments inside the specified support.
    pub(crate) fn first_through(
        &self,
        s: Syndrome,
        costs: &[[u8; 8]],
        ceiling: u8,
        more: impl FnMut() -> bool,
    ) -> Feasibility<Option<Frontier>> {
        self.scan_through(s, costs, ceiling, None, more)
    }

    /// On a completed negative scan only, optionally return a separating
    /// functional on the original parity coordinates, not a preferred flip.
    pub(crate) fn scan_through(
        &self,
        s: Syndrome,
        costs: &[[u8; 8]],
        ceiling: u8,
        rejected: Option<&mut Syndrome>,
        mut more: impl FnMut() -> bool,
    ) -> Feasibility<Option<Frontier>> {
        if costs.len() != self.n || !more() {
            return Feasibility::Incomplete;
        }
        let mut residual = self.remainder(s);
        if residual.is_zero() {
            return Feasibility::Feasible(None);
        }
        let mut queue = Vec::with_capacity(self.n * 8);
        for (j, &erased) in self.unknown.iter().enumerate() {
            for bit in bits(!erased) {
                let cost = costs[j][bit.trailing_zeros() as usize];
                if cost <= ceiling {
                    queue.push((cost, j as u8, bit));
                }
            }
        }
        queue.sort_unstable();
        // Start from an immutable erasure basis. Alongside each new
        // pivot store its representation in the independent, admitted
        // known columns modulo erasures. This representation also lets
        // us propagate the particular solution and every fundamental
        // circuit without materializing a kernel with one row per bit.
        let mut basis = self.erased.clone();
        let base = self.rank();
        let mut ids = Vec::new();
        let mut coefficients: Vec<Syndrome> = Vec::new();
        let mut solution = Syndrome::default();
        let mut varies = Syndrome::default();
        let mut first = None;
        let mut admitted = 0;
        for (cost, j, bit) in queue {
            if first.is_some_and(|(c, _)| cost > c) {
                break;
            }
            if admitted % 8 == 0 && !more() {
                return Feasibility::Incomplete;
            }
            admitted += 1;
            let j = usize::from(j);
            let mut value = self.remainder(Syndrome::column(self.n, self.ec, j, bit));
            let mut coords = Syndrome::default();
            for (&(p, v), &c) in basis.0[base..].iter().zip(&coefficients) {
                if value.at(p) {
                    value ^= v;
                    coords ^= c;
                }
            }
            if let Some(p) = value.first() {
                let next = coords ^ Syndrome::unit(ids.len());
                // The residual already vanishes at the previous pivots.
                if residual.at(p) {
                    residual ^= value;
                    solution ^= next;
                    if residual.is_zero() {
                        // Before this column the cheaper prefix was
                        // inconsistent. Later ties cannot invalidate that
                        // witness, but can destroy forced-bit claims.
                        let Some(row) = basis.witness(s) else {
                            return Feasibility::Incomplete;
                        };
                        first = Some((cost, row));
                    }
                }
                basis.0.push((p, value));
                coefficients.push(next);
                ids.push((j, bit));
            } else {
                // This nonbasis column plus coords is a homogeneous
                // solution. Such circuits span the entire kernel on
                // the known coordinates after quotienting erasures.
                for (dst, src) in varies.0.iter_mut().zip(coords.0) {
                    *dst |= src;
                }
            }
        }
        let Some((cost, row)) = first else {
            if !more() {
                return Feasibility::Incomplete;
            }
            if let Some(rejected) = rejected {
                let Some(row) = basis.witness(s) else {
                    return Feasibility::Incomplete;
                };
                *rejected = row;
            }
            return Feasibility::Inconsistent;
        };
        let mut forced = vec![0; self.n];
        for (i, (j, bit)) in ids.iter().copied().enumerate() {
            if solution.at(i) && !varies.at(i) {
                forced[j] |= bit;
            }
        }
        let mut known_masks = Vec::with_capacity(self.n);
        for j in 0..self.n {
            if j % 8 == 0 && !more() {
                return Feasibility::Incomplete;
            }
            known_masks.push(self.affected(row, j));
        }
        Feasibility::Feasible(Some(Frontier {
            cost,
            witness: ConflictWitness { row, known_masks },
            forced,
            admitted,
            nullity: self.erasure_nullity() + admitted - ids.len(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gf_rs::{compute_syndromes, rs_encode_parity};

    #[test]
    fn late_tie_can_remove_a_previously_forced_bit() {
        // One parity byte, H = [I I]. Both cost 0 flips repair the word.
        let q = BlockQuotient::new(1, &[0, 0]).unwrap();
        let s = q.column(0, 1).unwrap();
        let mut costs = [[7; 8]; 2];
        costs[0][0] = 0;
        let get = |c: &[[u8; 8]]| match q.first_feasible_tier(s, c, || true) {
            Feasibility::Feasible(Some(f)) => f,
            _ => panic!(),
        };
        let f = get(&costs);
        assert_eq!((f.cost, f.nullity, f.forced), (0, 0, vec![1, 0]));
        costs[1][0] = 0;
        let f = get(&costs);
        assert_eq!((f.cost, f.nullity, f.forced), (0, 1, vec![0, 0]));
        assert_eq!(f.witness.known_masks, vec![1, 1]);
        // Budget exhausted after finding a feasible solution.
        let mut left = 2;
        assert_eq!(
            q.first_feasible_tier(s, &costs, || {
                left -= 1;
                left >= 0
            }),
            Feasibility::Incomplete
        );
        assert_eq!(
            q.first_feasible_tier(s, &costs[..1], || true),
            Feasibility::Incomplete
        );
    }

    #[test]
    fn all_shortened_codewords_match_the_filtration_and_forced_bits() {
        let mut state = 85u32;
        let mut byte = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        };
        for ec in [1, 3, 7, 9, 16, 30, 68] {
            let n = 1 + ec;
            let words: Vec<_> = (0..=255)
                .map(|b| {
                    let mut v = vec![b];
                    v.extend(rs_encode_parity(&v, ec));
                    v
                })
                .collect();
            for tier in [0, 1, 7, 15, 255] {
                for density in [0, 1, 2, 3] {
                    let observed: Vec<u8> = (0..n).map(|_| byte()).collect();
                    let erased: Vec<u8> = (0..n)
                        .map(|_| match density {
                            0 => 0,
                            1 => byte() & byte(),
                            2 => byte(),
                            _ => byte() | byte(),
                        })
                        .collect();
                    let q = BlockQuotient::new(ec, &erased).unwrap();
                    let c: Vec<[u8; 8]> = (0..n)
                        .map(|_| core::array::from_fn(|_| byte() & tier))
                        .collect();
                    let mut sy = [0; 68];
                    compute_syndromes(&observed, ec, &mut sy);
                    let s = Syndrome::from_bytes(&sy[..ec]).unwrap();
                    let mut best = 257usize;
                    let mut intersection = vec![255; n];
                    let mut count = 0usize;
                    for v in &words {
                        let mut high = 0;
                        let diffs: Vec<_> = (0..n)
                            .map(|j| {
                                let d = (v[j] ^ observed[j]) & !erased[j];
                                for m in bits(d) {
                                    high = high
                                        .max(1 + usize::from(c[j][m.trailing_zeros() as usize]));
                                }
                                d
                            })
                            .collect();
                        if high < best {
                            count = 0;
                            best = high;
                            intersection.fill(255);
                        }
                        if high == best {
                            count += 1;
                            for (a, b) in intersection.iter_mut().zip(diffs) {
                                *a &= b;
                            }
                        }
                    }
                    let Feasibility::Feasible(f) = q.first_feasible_tier(s, &c, || true) else {
                        panic!()
                    };
                    if best == 0 {
                        assert_eq!(f, None);
                        continue;
                    }
                    let f = f.unwrap();
                    assert_eq!(usize::from(f.cost) + 1, best);
                    assert_eq!(intersection, f.forced);
                    assert_eq!(count, 1usize << f.nullity);
                    let mut tier_hit = false;
                    assert!(f.witness.row.dot(s));
                    for j in 0..n {
                        for bit in bits(255) {
                            let charge = c[j][bit.trailing_zeros() as usize];
                            let hit = f.witness.row.dot(q.column(j, bit).unwrap());
                            assert_eq!(hit, f.witness.known_masks[j] & bit != 0);
                            if hit {
                                assert_eq!(erased[j] & bit, 0);
                                assert!(charge >= f.cost);
                                tier_hit |= charge == f.cost;
                            }
                        }
                    }
                    assert!(tier_hit);
                }
            }
        }
    }

    #[test]
    fn unique_extension_matches_every_subset_including_noncontiguous_holes() {
        let q = BlockQuotient::new(3, &[0x45, 0, 0x82, 0x01, 0, 0x98, 0x04]).unwrap();
        assert_eq!(q.erasure_nullity(), 0);
        let sites = q
            .unknown
            .iter()
            .enumerate()
            .flat_map(|(j, &m)| bits(m).map(move |b| (j, b)))
            .collect::<Vec<_>>();
        for pattern in 0..1usize << sites.len() {
            let mut fill = vec![0; q.n];
            let mut rhs = Syndrome::default();
            for (k, &(j, bit)) in sites.iter().enumerate() {
                if pattern >> k & 1 != 0 {
                    fill[j] |= bit;
                    rhs ^= q.column(j, bit).unwrap();
                }
            }
            assert_eq!(q.unique_erasure_lift(rhs, || true).unwrap(), fill);
        }
        assert!(q
            .unique_erasure_lift(q.column(1, 4).unwrap(), || true)
            .is_none());
        assert!(q
            .unique_erasure_lift(Syndrome::default(), || false)
            .is_none());
        // H=[I I], two identical erased binary columns. Syndrome zero is
        // consistent both with no changes and with changing both positions.
        let duplicate = BlockQuotient::new(1, &[1, 1]).unwrap();
        assert_eq!(duplicate.erasure_nullity(), 1);
        assert!(duplicate
            .unique_erasure_lift(Syndrome::default(), || true)
            .is_none());
    }
}
