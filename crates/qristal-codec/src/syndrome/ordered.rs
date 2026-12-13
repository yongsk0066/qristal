//! Greedy binary information set for a shortened RS block.
//!
//! In increasing order of |LLR|, let P be the first independent columns
//! of H until rank r. Echelon elimination by rows chooses these same
//! pivots, including when a dependent column appears before full rank.
//! For hard decisions h and a trial flip set F among the non-pivots,
//! the only possible pivot correction is
//!
//! `P⁻¹ H h + sum_{j in F} P⁻¹ H_j`.
//!
//! Only these coordinates are needed. Once the proposal list and P
//! are complete we do not materialize the other columns of H.
use crate::gf_rs::{compute_syndromes, gf_exp};
use alloc::{vec, vec::Vec};

// OSD accepts up to 34 parity bytes. The general block quotient accepts 68.
pub(crate) type Mask = [u64; 5];

pub(crate) struct OrderedBasis {
    pub pivots: Vec<usize>,
    pub mismatch: Mask,
    pub weak: Vec<usize>,
    pub flips: Vec<Mask>,
}

#[derive(Clone, Copy)]
struct Entry<const W: usize> {
    vector: [u64; W],
    coordinates: [u64; W],
}

impl<const W: usize> Entry<W> {
    const EMPTY: Self = Self {
        vector: [0; W],
        coordinates: [0; W],
    };

    // Throughout the loop, the original column equals the remaining
    // vector plus P times the accumulated coordinates. Each column
    // reduction clears the lowest one and never restores an earlier bit.
    #[inline(always)]
    fn reduce(mut vector: [u64; W], basis: &[Self], rank: usize) -> Result<Mask, (usize, Self)> {
        let mut coordinates = [0u64; W];
        for i in 0..W {
            while vector[i] != 0 {
                let p = 64 * i + vector[i].trailing_zeros() as usize;
                let e = &basis[p];
                if e.vector[i] == 0 {
                    coordinates[rank / 64] |= 1 << (rank % 64);
                    return Err((
                        p,
                        Self {
                            vector,
                            coordinates,
                        },
                    ));
                }
                for k in 0..W {
                    vector[k] ^= e.vector[k];
                    coordinates[k] ^= e.coordinates[k];
                }
            }
        }
        let mut out = [0; 5];
        out[..W].copy_from_slice(&coordinates);
        Ok(out)
    }
}

/// The reliability order refers to bits in MSB-first block order.
/// The right hand side follows the LLR signs even if the supplied hard
/// word differs, e.g. at an optical erasure.
pub(crate) fn factor(ec: usize, llr: &[f32], order: &[usize]) -> Option<OrderedBasis> {
    let n = order.len() / 8;
    if n * 8 != order.len() || n <= ec || n > 140 || llr.len() < order.len() {
        return None;
    }
    match ec {
        7..=8 => compressed::<1>(ec, llr, order),
        9..=16 => compressed::<2>(ec, llr, order),
        17..=24 => compressed::<3>(ec, llr, order),
        25..=32 => compressed::<4>(ec, llr, order),
        33..=34 => compressed::<5>(ec, llr, order),
        _ => None,
    }
}

fn compressed<const W: usize>(ec: usize, llr: &[f32], order: &[usize]) -> Option<OrderedBasis> {
    let n = order.len() / 8;
    let rows = 8 * ec;
    let mut basis = vec![Entry::<W>::EMPTY; rows];
    let mut pivots = Vec::with_capacity(rows);
    let keep = (order.len() - rows).min(64);
    let mut weak = Vec::with_capacity(keep);
    let mut flips = Vec::with_capacity(keep);
    for (col, &bit) in order.iter().enumerate() {
        if pivots.len() == rows && weak.len() == keep {
            break;
        }
        let position = n - 1 - (bit >> 3);
        let power = 7 - (bit & 7);
        let mut v = [0; W];
        // A one-bit byte 1<<power is exactly alpha^power.
        for r in 0..ec {
            v[r / 8] |= u64::from(gf_exp(r * position + power)) << (8 * (r % 8));
        }
        match Entry::reduce(v, &basis, pivots.len()) {
            Err((p, e)) => {
                basis[p] = e;
                pivots.push(col);
            }
            Ok(mask) if weak.len() < keep => {
                weak.push(col);
                flips.push(mask);
            }
            _ => {}
        }
    }
    if pivots.len() != rows || weak.len() != keep {
        return None;
    }
    let mut hard = [0u8; 140];
    for (x, y) in hard[..n].iter_mut().zip(llr.chunks_exact(8)) {
        for &l in y {
            *x = (*x << 1) | u8::from(l < 0.);
        }
    }
    let mut bytes = [0; 40];
    compute_syndromes(&hard[..n], ec, &mut bytes);
    let v =
        core::array::from_fn(|i| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap()));
    let mismatch = Entry::reduce(v, &basis, rows).ok()?;
    Some(OrderedBasis {
        pivots,
        mismatch,
        weak,
        flips,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syndrome::{Basis, Syndrome};

    #[test]
    fn columns_match_the_full_quotient_and_lexicographic_pivots() {
        // Recompute each H_j through the general GF(256) column path.
        // Check every retained target, including dependencies that occur
        // before the final pivot. Explicit ties stress stable bit order.
        for ec in 7..=34 {
            for n in [ec + 1, 2 * ec + 5, 140] {
                let llr: Vec<_> = (0..8 * n)
                    .map(|i| ((i * i + 31 * i + 3 * n) % 11) as f32 - 5.)
                    .collect();
                let mut order: Vec<_> = (0..8 * n).collect();
                order.sort_by(|&a, &b| llr[a].abs().total_cmp(&llr[b].abs()));
                let result = factor(ec, &llr, &order).unwrap();
                let h = |j: usize| Syndrome::column(n, ec, j / 8, 128 >> (j % 8));
                let a = |j: usize| h(order[j]);
                let mut basis = Basis::default();
                let mut pivots = Vec::new();
                let mut weak = Vec::new();
                for j in 0..8 * n {
                    if basis.insert(a(j)) {
                        pivots.push(j);
                    } else if weak.len() < 64 {
                        weak.push(j);
                    }
                    if pivots.len() == 8 * ec && weak.len() >= 64 {
                        break;
                    }
                }
                assert_eq!(result.pivots, pivots);
                assert_eq!(result.weak, weak);
                let expand = |v: &Mask| {
                    let mut out = Syndrome::default();
                    for (i, &pivot) in pivots.iter().enumerate() {
                        if v[i / 64] >> (i % 64) & 1 == 1 {
                            out ^= a(pivot);
                        }
                    }
                    out
                };
                let mut rhs = Syndrome::default();
                for (i, &l) in llr.iter().enumerate() {
                    if l < 0. {
                        rhs ^= h(i);
                    }
                }
                assert_eq!(expand(&result.mismatch), rhs);
                for (j, mask) in result.weak.iter().zip(&result.flips) {
                    assert_eq!(expand(mask), a(*j));
                }
            }
        }
    }

    #[test]
    fn shortened_block_bounds_and_rank_loss_do_not_issue_an_osd_trial() {
        assert!(factor(7, &[1.; 64], &[0; 64]).is_none());
        let mut corrected = [55u8; 7];
        let ledger = qristal_hal::VerificationLedger::default();
        assert!(!crate::gf_rs::try_binary_image_osd2_with_ledger(
            &[1; 8],
            7,
            &[7.; 64],
            0,
            Some(&ledger),
            &mut corrected
        ));
        assert_eq!(corrected, [55; 7]);
        assert_eq!(ledger.trials(), 0);
    }
}
