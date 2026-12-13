//! Information dimension on a *consistent*, fixed affine branch.
//! Rank differences refer to GF(2) coordinates, never continuous pose DOFs.
//! Multiple branches require a union before drawing a uniqueness conclusion.
use crate::syndrome::Distance;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InformationGain {
    pub rank: usize,
    pub rank_gain: usize,
    pub code_before: usize,
    pub code_after: usize,
}
impl InformationGain {
    pub fn code_gain(&self) -> usize {
        self.code_before - self.code_after
    }
}

#[derive(Clone)]
struct Rows {
    basis: [u64; 64],
    rank: usize,
}
impl Rows {
    fn add(&mut self, rows: &[u64]) {
        for &x in rows {
            let mut v = x;
            while v != 0 {
                let i = v.trailing_zeros() as usize;
                if self.basis[i] == 0 {
                    self.basis[i] = v;
                    self.rank += 1;
                    break;
                }
                v ^= self.basis[i];
            }
        }
    }
}

/// `rank([A; F]) - rank(A)`, before and after appending L. Each row has up
/// to 64 binary variables, with no packed right-hand side. For a singular
/// or inconsistent observation use a separate feasibility test first.
pub fn information_gain(a: &[u64], f: &[u64], l: &[u64]) -> InformationGain {
    let mut before = Rows {
        basis: [0; 64],
        rank: 0,
    };
    before.add(a);
    let rank = before.rank;
    let mut after = before.clone();
    after.add(l);
    let augmented = after.rank;
    before.add(f);
    after.add(f);
    InformationGain {
        rank,
        rank_gain: augmented - rank,
        code_before: before.rank - rank,
        code_after: after.rank - augmented,
    }
}

/// Restrict T and F to the spatial kernel. On disjoint basin supports,
/// one non-erased flip per visible column detects that column exactly.
/// Pure erasure-kernel coordinates always have T=0. The kernel generators
/// need not be adapted to gauge. Dependence is not the same as zero.
pub(crate) fn separation(
    kernel: &[u32],
    visible: u32,
    erasure_nullity: usize,
    t: &[u32],
    mut more: impl FnMut() -> bool,
) -> Option<(InformationGain, Distance)> {
    if kernel.len() > 32 || t.len() > 64 {
        return None;
    }
    let restrict = |row: u32| {
        kernel.iter().enumerate().fold(0, |acc, (i, &h)| {
            acc | (u64::from((row & h).count_ones() & 1) << i)
        })
    };
    let obs: Vec<_> = t.iter().map(|&r| restrict(r)).collect();
    let f: Vec<_> = (0..32)
        .filter(|i| visible & (1 << i) != 0)
        .map(|i| restrict(1 << i))
        .collect();
    let mut info = information_gain(&[], &f, &obs);
    info.code_before += erasure_nullity;
    info.code_after += erasure_nullity;
    if info.code_before == 0 {
        return Some((info, Distance::Unknown));
    }
    // A surviving alias is a proof of distance zero, even for a large kernel.
    if info.code_after != 0 {
        return Some((info, Distance::Exact(0)));
    }
    let eval = |h: u32| t.iter().filter(|&&r| (r & h).count_ones() & 1 != 0).count() as u16;
    if kernel.len() > 10 {
        let sample = kernel
            .iter()
            .filter(|&&h| h & visible != 0)
            .map(|&h| eval(h))
            .min()?;
        return Some((
            info,
            if sample == 1 {
                Distance::Exact(1)
            } else {
                Distance::SampledUpper(sample)
            },
        ));
    }
    let mut min = u16::MAX;
    let mut h = 0;
    // Gray-code traversal, only one generator changes per step.
    for k in 1..1usize << kernel.len() {
        if k % 32 == 0 && !more() {
            return None;
        }
        h ^= kernel[k.trailing_zeros() as usize];
        if h & visible != 0 {
            min = min.min(eval(h));
            if min == 1 {
                break;
            }
        }
    }
    Some((info, Distance::Exact(min)))
}

/// Bound d_G on known coordinates. The punctured RS triangle bound
/// is directional. A witness consisting of all known flips itself is
/// a feasible correction and hence an upper bound on the true distance.
pub(crate) fn geometric_distance(
    cols: &[Vec<[u64; 4]>],
    erased: &[[u64; 4]],
    ec: usize,
    mut more: impl FnMut() -> bool,
) -> Option<Distance> {
    let count = |row: &[u64; 4]| row.iter().map(|x| x.count_ones() as usize).sum::<usize>();
    let n = cols.first()?.len();
    let d: Vec<_> = erased
        .iter()
        .map(|s| (ec + 1).saturating_sub(count(s)))
        .collect();
    let mut min = usize::MAX;
    if n <= 10 {
        for i in 1..1usize << n {
            if i % 16 == 0 && !more() {
                return None;
            }
            let mut known = false;
            let mut lb = 0;
            for (block, &d) in cols.iter().zip(&d) {
                let mut active = [0; 4];
                let mut mask = i;
                while mask != 0 {
                    let c = mask.trailing_zeros() as usize;
                    for (dst, &v) in active.iter_mut().zip(&block[c]) {
                        *dst |= v;
                    }
                    mask &= mask - 1;
                }
                let w = count(&active);
                known |= w != 0;
                lb += w.min(d.saturating_sub(w));
            }
            if known {
                min = min.min(lb);
                if min == 0 {
                    break;
                }
            }
        }
    } else {
        // Non-overlapping bit flips make symbol support monotone in
        // the selected set. A singleton suffices for this upper bound.
        for j in 0..n {
            let w = cols.iter().map(|b| count(&b[j])).sum::<usize>();
            if w != 0 {
                min = min.min(w);
            }
        }
    }
    Some(if min == usize::MAX {
        Distance::Unknown
    } else if n <= 10 {
        Distance::ProvenLower(min as u16)
    } else {
        Distance::SampledUpper(min as u16)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    #[test]
    fn complementary_observations_break_greedy_diminishing_returns() {
        // x is the code bit and y is nuisance. y or x+y alone reveal nothing.
        let f = [1];
        for l in [2, 3] {
            let i = information_gain(&[], &f, &[l]);
            assert_eq!((i.rank_gain, i.code_gain()), (1, 0));
        }
        assert_eq!(information_gain(&[], &f, &[2, 3]).code_gain(), 1);
        assert_eq!(information_gain(&[2], &f, &[3]).code_gain(), 1);
        assert_eq!(information_gain(&[2], &f, &[2]).rank_gain, 0);
    }
    #[test]
    fn dependent_nonzero_columns_are_not_gauge() {
        // K=<101,110>. F sees the top coordinate. T that sees only
        // low bit has no code gain, since 011 is the true gauge.
        let (i, d) = separation(&[5, 6], 4, 0, &[1], || true).unwrap();
        assert_eq!(
            (i.code_before, i.code_gain(), d),
            (1, 0, Distance::Exact(0))
        );
        let (j, d) = separation(&[5, 6], 4, 0, &[4], || true).unwrap();
        assert_eq!((j.code_gain(), d), (1, Distance::Exact(1)));
        assert_eq!(
            separation(&[5, 6], 4, 1, &[4], || true).unwrap().1,
            Distance::Exact(0)
        );
        assert_eq!(
            separation(&[5, 6], 0, 0, &[4], || true).unwrap().1,
            Distance::Unknown
        );
    }
    #[test]
    fn sampled_minima_are_not_lower_bounds() {
        let k: Vec<_> = (0..11).map(|i| 1 << i).collect();
        let mut t = k.clone();
        t.extend([2047, 1365, 682]);
        let (_, d) = separation(&k, 2047, 0, &t, || true).unwrap();
        assert_eq!(d, Distance::SampledUpper(3));
        assert_eq!(d.guaranteed(), None); // two equal-parity columns give weight two
        let mut c = vec![[7u64, 0, 0, 0]; 11];
        assert_eq!(
            geometric_distance(&[c.clone()], &[[0; 4]], 7, || true),
            Some(Distance::SampledUpper(3))
        );
        c.truncate(2);
        assert_eq!(
            geometric_distance(&[c], &[[0; 4]], 7, || true),
            Some(Distance::ProvenLower(3))
        );
        assert!(separation(&k[..9], 511, 0, &t, || false).is_none());
    }
}
