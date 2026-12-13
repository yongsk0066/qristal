//! Offline diagnostics for an arbitrary trusted subset K. Work on the
//! same per-bit quotient as the coupled join. This is a conditional count,
//! not a verification budget, measured reliability or payload decision.
//!
//! For a fixed observed word, each matching error support in K admits a
//! disjoint coset of size 2^nullity inside U. Distinct supports cannot
//! cancel through U because the two sets of coordinates are disjoint.
use super::BlockEvidence;
use crate::syndrome::{BlockQuotient, Distance, Syndrome};
use alloc::vec::Vec;

#[derive(Debug, PartialEq, Eq)]
pub struct BitBall {
    /// Dimension of the correction in U for each feasible support in K.
    pub nullity: usize,
    /// Number of parity coordinates after elimination. The selection of U
    /// may depend on observed signs, so this is not a false-positive bound.
    pub checks_left: usize,
    /// Minimum distance of distinct original words restricted to K.
    pub separation: Distance,
    /// Includes the empty support if feasible, and each known bit once.
    pub supports: usize,
    pub empty_support_matches: bool,
    /// XOR against block values. Only present for a singleton under the
    /// specified model, with arbitrary erasures and <= 1 known-bit change.
    pub unique_delta: Option<Vec<u8>>,
}

impl BlockEvidence {
    /// An invalid block index or interrupted analysis returns None. A
    /// completed analysis with no matching word returns Some with zero
    /// supports. No signature of a projection is truncated for this test.
    pub fn audit_puncture(&self, block: usize, more: impl FnMut() -> bool) -> Option<BitBall> {
        let b = self.blocks.get(block)?;
        profile(&b.q, b.s, more)
    }
}
fn profile(q: &BlockQuotient, rhs: Syndrome, mut more: impl FnMut() -> bool) -> Option<BitBall> {
    if !more() {
        return None;
    }
    let target = q.remainder(rhs);
    let nullity = q.erasure_nullity();
    let mut columns = Vec::new();
    let mut matches = usize::from(target.is_zero());
    let mut change = None;
    for (j, mask) in q.unknown().iter().copied().enumerate() {
        if !more() {
            return None;
        }
        for t in 0..8 {
            let bit = 1 << t;
            if mask & bit != 0 {
                continue;
            }
            let raw = q.column(j, bit)?;
            let col = q.remainder(raw);
            if col == target {
                matches += 1;
                change = Some((j, bit, raw));
            }
            columns.push(col);
        }
    }
    if !more() {
        return None;
    }
    columns.sort_unstable();
    let separation = if nullity != 0 {
        Distance::Exact(0)
    } else if columns.first().is_some_and(|c| c.is_zero()) {
        Distance::Exact(1)
    } else if columns.windows(2).any(|p| p[0] == p[1]) {
        Distance::Exact(2)
    } else {
        Distance::ProvenLower(3)
    };
    let unique_delta = if matches == 1 && nullity == 0 {
        let mut delta =
            q.unique_erasure_lift(rhs ^ change.map_or(Syndrome::default(), |c| c.2), &mut more)?;
        if let Some((j, bit, _)) = change {
            delta[j] ^= bit;
        }
        Some(delta)
    } else {
        None
    };
    more().then_some(BitBall {
        nullity,
        checks_left: q.dimension(),
        separation,
        supports: matches,
        empty_support_matches: target.is_zero(),
        unique_delta,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn restricted_ball_counts_match_enumeration_even_with_rank_loss() {
        // The length-two, one-parity-symbol code consists of [x,x].
        for erased in [
            [0, 0],
            [255, 0],
            [255, 255],
            [0x86, 0x18],
            [0x81, 0xa3],
            [0x80, 0x40],
        ] {
            let q = BlockQuotient::new(1, &erased).unwrap();
            let weight =
                |w: [u8; 2]| (w[0] & !erased[0]).count_ones() + (w[1] & !erased[1]).count_ones();
            let d = (1..=255).map(|x| weight([x, x])).min().unwrap();
            for y in 0..=255 {
                let target = Syndrome::from_bytes(&[y]).unwrap();
                let report = profile(&q, target, || true).unwrap();
                let solutions = (0..=255)
                    .map(|x| [y ^ x, x])
                    .filter(|&z| weight(z) <= 1)
                    .collect::<Vec<_>>();
                assert_eq!(report.separation, Distance::Exact(d as u16));
                assert_eq!(solutions.len(), report.supports << report.nullity);
                assert_eq!(
                    report.empty_support_matches,
                    solutions.iter().any(|&z| weight(z) == 0)
                );
                assert_eq!(
                    report.unique_delta.as_deref(),
                    (solutions.len() == 1).then(|| solutions[0].as_slice())
                );
            }
        }
    }
    #[test]
    fn full_syndrome_and_stop_before_or_during_lift() {
        let q = BlockQuotient::new(24, &[0; 34]).unwrap();
        let target = q.column(19, 64).unwrap();
        let result = profile(&q, target, || true).unwrap();
        assert_eq!(result.separation, Distance::ProvenLower(3));
        assert_eq!(result.supports, 1);
        assert_eq!(result.unique_delta.unwrap()[19], 64);
        let q = BlockQuotient::new(2, &[255, 0, 0]).unwrap();
        let mut calls = 0;
        let target = q.column(0, 0x73).unwrap();
        let _ = profile(&q, target, || {
            calls += 1;
            true
        })
        .unwrap();
        for stop in 1..=calls {
            let mut count = 0;
            assert!(profile(&q, target, || {
                count += 1;
                count < stop
            })
            .is_none());
        }
    }
}
