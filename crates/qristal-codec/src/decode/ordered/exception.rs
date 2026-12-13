//! The permitted corrections are fixed before the first syndrome test.
//! Admit every subset of a complete prefix P. Optionally admit every
//! subset of a smaller prefix W plus ONE exception chosen from T, the
//! tail strictly outside P. Neither a tie nor a locked bit may be cut.
//!
//! For e mandatory erasures the exact count of support assignments is
//!   2^e (2^|P| + |T| 2^|W|).
//! With spare capacity b after erasures, choose |P| <= b-1 and
//! |W| <= b-1-ceil(log2 |T|). Both families together then fit in 2^b.
//! This bounds a search volume, not the probability of a camera error.

use super::{ceiling, RankOrder};
use crate::syndrome::{BlockQuotient, Feasibility, Syndrome};
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Price {
    pub prefix: u8,
    pub tail: Option<Tail>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Tail {
    pub narrow: u8,
    pub choices: u16,
    pub reserve: u8,
}

pub(super) fn price(counts: &[u16; 256], capacity: usize, scheme: RankOrder) -> Price {
    let plain = ceiling(counts, capacity);
    if scheme == RankOrder::Prefix || plain == 254 || capacity == 0 {
        return Price {
            prefix: plain,
            tail: None,
        };
    }
    let prefix = ceiling(counts, capacity - 1);
    let choices = counts[usize::from(prefix) + 1..=254].iter().sum::<u16>();
    let reserve = 1 + u16::BITS - (choices - 1).leading_zeros();
    let Some(left) = capacity.checked_sub(reserve as usize) else {
        return Price {
            prefix: plain,
            tail: None,
        };
    };
    Price {
        prefix,
        tail: Some(Tail {
            narrow: ceiling(counts, left),
            choices,
            reserve: reserve as u8,
        }),
    }
}

#[derive(Debug, Clone)]
pub(super) struct Correction {
    pub cost: u8,
    pub forced: Vec<u8>,
    pub admitted: usize,
    /// The single identified e_j (byte, mask) strictly outside P.
    pub exception: Option<(usize, u8)>,
}

/// A stopped or non-unique scan returns None. A contradiction requires
/// that both pre-priced supports (when enabled) were exhausted. Its row
/// separates the wide prefix alone. It need not annihilate the tail.
#[derive(Debug)]
pub(super) enum Selection {
    Solved(Option<Correction>),
    Excluded(Syndrome),
}

pub(super) fn select(
    q: &BlockQuotient,
    s: Syndrome,
    costs: &[[u8; 8]],
    plan: Price,
    mut more: impl FnMut() -> bool,
) -> Option<Selection> {
    let mut rejected = Syndrome::default();
    match q.scan_through(s, costs, plan.prefix, Some(&mut rejected), &mut more) {
        Feasibility::Feasible(Some(f)) => {
            if f.nullity != 0 {
                return None;
            }
            return Some(Selection::Solved(Some(Correction {
                cost: f.cost,
                forced: f.forced,
                admitted: f.admitted,
                exception: None,
            })));
        }
        Feasibility::Feasible(None) => {
            return (q.erasure_nullity() == 0).then_some(Selection::Solved(None))
        }
        Feasibility::Incomplete => return None,
        Feasibility::Inconsistent => {}
    }
    // Only a completed contradiction on P authorizes using the tail.
    // Never reinterpret ambiguity or interruption as a negative answer.
    let Some(tail) = plan.tail else {
        return more().then_some(Selection::Excluded(rejected));
    };
    let mut weak = q.unknown().to_vec();
    let mut width = 0;
    let mut outside = Vec::with_capacity(usize::from(tail.choices));
    for (j, row) in costs.iter().enumerate() {
        if j % 8 == 0 && !more() {
            return None;
        }
        for (k, &charge) in row.iter().enumerate() {
            let bit = 1u8 << k;
            if weak[j] & bit != 0 || charge == 255 {
                continue;
            }
            if charge <= tail.narrow {
                weak[j] |= bit;
                width += 1
            } else if charge > plan.prefix {
                outside.push((j, bit))
            }
        }
    }
    if outside.len() != usize::from(tail.choices) {
        return None;
    }
    let restricted = BlockQuotient::new_until(q.ec, &weak, &mut more)?;
    if restricted.erasure_nullity() != 0 {
        return None;
    }
    let target = restricted.remainder(s);
    if target.is_zero() {
        return None;
    }
    let mut matched = None;
    for (i, (j, bit)) in outside.into_iter().enumerate() {
        if i % 8 == 0 && !more() {
            return None;
        }
        let column = q.column(j, bit)?;
        if restricted.remainder(column) == target {
            if matched.is_some() {
                return None;
            }
            matched = Some((j, bit, column));
        }
    }
    let Some((j, bit, column)) = matched else {
        return more().then_some(Selection::Excluded(rejected));
    };
    let mut forced = restricted.unique_erasure_lift(s ^ column, &mut more)?;
    // As on the ordinary path, return measured changes only. The
    // caller lifts the original erasures and validates every RS root.
    for (f, &u) in forced.iter_mut().zip(q.unknown()) {
        *f &= !u;
    }
    forced[j] |= bit;
    more().then_some(Selection::Solved(Some(Correction {
        cost: tail.narrow,
        forced,
        admitted: width + 1,
        exception: Some((j, bit)),
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn support_volume_is_precommitted_ties_and_locks_included() {
        for width in [1u16, 2, 3, 8, 27, 49, 100] {
            let mut counts = [0_u16; 256];
            counts[255] = 70;
            for j in 0..15 {
                counts[2 + 13 * j] = width;
            }
            for b in 0..=252 {
                let price = price(&counts, b, RankOrder::OneException);
                let entered = |limit: u8| {
                    counts[..=limit as usize]
                        .iter()
                        .map(|&n| usize::from(n))
                        .sum::<usize>()
                };
                let p = entered(price.prefix);
                assert!(p <= b);
                if let Some(t) = price.tail {
                    let m = entered(t.narrow);
                    let choices = usize::from(t.choices);
                    assert_eq!(choices + p, 15 * usize::from(width));
                    assert!(p < b && m + usize::from(t.reserve) <= b && m <= p);
                    assert!((2 * choices) <= (1 << t.reserve));
                    assert!((1 << (t.reserve - 1)) < 2 * choices);
                }
            }
        }
    }

    #[test]
    fn every_tier_and_every_single_tail_completion_match_a_tiny_full_code() {
        // H = [I I]. For each RHS the 256 possible assignments below
        // exhaust all words, including both sides of any equal-column alias.
        let mut reached = [0usize; 4];
        for holes in [[0_u8, 0], [0x08, 0], [0x40, 0x10], [1, 1]] {
            let q = BlockQuotient::new(1, &holes).unwrap();
            for row in [
                [[1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13, 14, 15, 16]],
                [[2, 2, 4, 4, 4, 8, 9, 10], [255, 5, 255, 6, 255, 9, 14, 6]],
                [[255; 8], [1, 1, 2, 3, 4, 5, 6, 255]],
            ] {
                let mut counts = [0u16; 256];
                for (j, charges) in row.iter().enumerate() {
                    for (k, &c) in charges.iter().enumerate() {
                        if holes[j] & (1 << k) == 0 {
                            counts[c as usize] += 1
                        }
                    }
                }
                let cap =
                    7usize.saturating_sub(holes.iter().map(|x| x.count_ones() as usize).sum());
                let plan = price(&counts, cap, RankOrder::OneException);
                for value in 0u8..=255 {
                    let rhs = Syndrome::from_bytes(&[value]).unwrap();
                    let mut best = None;
                    let mut matches = Vec::new();
                    for low in 0..=255u8 {
                        let d = [low, low ^ value];
                        let mut costs = Vec::new();
                        for j in 0..2 {
                            for k in 0..8 {
                                if d[j] & !holes[j] & (1 << k) != 0 {
                                    costs.push(row[j][k]);
                                }
                            }
                        }
                        costs.sort_unstable();
                        let last = costs.pop().unwrap_or(0);
                        let ordinary = last <= plan.prefix;
                        let alt = plan.tail.is_some_and(|t| {
                            last > plan.prefix
                                && last < 255
                                && costs.last().is_none_or(|&v| v <= t.narrow)
                        });
                        if !ordinary && !alt {
                            continue;
                        }
                        let priority = if ordinary { last } else { 255 };
                        if best.is_none_or(|v| priority < v) {
                            matches.clear();
                            best = Some(priority)
                        }
                        if best == Some(priority) {
                            matches.push(d);
                        }
                    }
                    let outcome = match select(&q, rhs, &row, plan, || true) {
                        Some(Selection::Solved(c)) => Some(c),
                        Some(Selection::Excluded(w)) => {
                            assert!(matches.is_empty());
                            assert!(w.dot(rhs));
                            for j in 0..2 {
                                for k in 0..8 {
                                    if holes[j] & (1 << k) != 0 || row[j][k] <= plan.prefix {
                                        assert!(!w.dot(q.column(j, 1 << k).unwrap()));
                                    }
                                }
                            }
                            None
                        }
                        None => None,
                    };
                    if matches.len() != 1 {
                        assert!(outcome.is_none());
                        reached[usize::from(!matches.is_empty())] += 1;
                    } else {
                        let correction = outcome.unwrap();
                        let expect_alt = best == Some(255);
                        assert_eq!(
                            correction.as_ref().is_some_and(|c| c.exception.is_some()),
                            expect_alt
                        );
                        let known = correction.map_or_else(|| vec![0; 2], |x| x.forced);
                        assert_eq!(
                            known,
                            [matches[0][0] & !holes[0], matches[0][1] & !holes[1]]
                        );
                        reached[2 + usize::from(expect_alt)] += 1;
                    }
                }
            }
        }
        assert!(reached.iter().all(|n| *n > 0), "{reached:?}");
    }

    #[test]
    fn interruption_after_a_match_is_still_incomplete() {
        let q = BlockQuotient::new(1, &[0; 2]).unwrap();
        let row = [[1, 2, 3, 4, 5, 6, 7, 8], [255; 8]];
        let mut counts = [0u16; 256];
        counts[1..=8].fill(1);
        let plan = price(&counts, 4, RankOrder::OneException);
        let rhs = Syndrome::from_bytes(&[8]).unwrap();
        let mut steps = 0;
        let Selection::Solved(Some(got)) = select(&q, rhs, &row, plan, || {
            steps += 1;
            true
        })
        .unwrap() else {
            panic!()
        };
        assert_eq!(got.exception, Some((0, 8)));
        for stop in 1..=steps {
            let mut i = 0;
            assert!(select(&q, rhs, &row, plan, || {
                i += 1;
                i < stop
            })
            .is_none());
        }
        let tied = [
            [1, 2, 3, 4, 5, 6, 7, 8],
            [255, 255, 255, 4, 255, 255, 255, 255],
        ];
        counts[4] += 1;
        let plan = price(&counts, 5, RankOrder::OneException);
        assert!(select(&q, rhs, &tied, plan, || true).is_none());
    }
}
