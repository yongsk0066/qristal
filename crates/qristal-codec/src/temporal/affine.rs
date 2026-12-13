//! Binary affine intersection with existentially quantified local columns.
//! For a shared bias place its column in the common space, never twice in
//! independent local spaces. The sparse QR specialization lives in temporal.rs.
use alloc::{vec, vec::Vec};

/// A row is the XOR of the indicated common and frame-local bit variables.
/// Repeated indices cancel. The caller names up to 64 live origins.
pub struct Equation<'a> {
    pub common: &'a [usize],
    pub local: &'a [usize],
    pub value: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    Committed {
        gain: usize,
        remaining: usize,
    },
    /// The bitmap is the union of the sources used in the contradiction.
    Conflict(u64),
    Incomplete,
}

#[derive(Clone)]
struct Row {
    bits: Vec<u64>,
    value: bool,
    sources: u64,
}
impl Row {
    fn xor(&mut self, v: &Self) {
        for (a, b) in self.bits.iter_mut().zip(&v.bits) {
            *a ^= b;
        }
        self.value ^= v.value;
        self.sources |= v.sources;
    }
    fn toggle(&mut self, i: usize) {
        self.bits[i / 64] ^= 1 << (i % 64);
    }
    fn pivot(&self) -> Option<usize> {
        self.bits
            .iter()
            .enumerate()
            .find(|(_, w)| **w != 0)
            .map(|(i, w)| i * 64 + w.trailing_zeros() as usize)
    }
}

/// Append-only echelon form. Older pivots are immutable. Rolling back
/// all newer pivots also removes everything derived from them.
#[derive(Clone)]
pub struct AffineIntersection {
    pivots: Vec<Option<Row>>,
    insertions: Vec<usize>,
}
impl AffineIntersection {
    pub fn new(common_bits: usize) -> Self {
        Self {
            pivots: vec![None; common_bits],
            insertions: vec![],
        }
    }
    pub fn rank(&self) -> usize {
        self.insertions.len()
    }
    pub fn remaining(&self) -> usize {
        self.pivots.len() - self.rank()
    }
    pub fn rollback(&mut self, rank: usize) -> bool {
        if rank > self.rank() {
            return false;
        }
        while self.rank() > rank {
            if let Some(j) = self.insertions.pop() {
                self.pivots[j] = None;
            }
        }
        true
    }
    pub fn provenance(&self, j: usize) -> Option<u64> {
        self.pivots.get(j)?.as_ref().map(|r| r.sources)
    }
    /// Reduce local pivots first. The rows left with zero local part are
    /// exactly constraints on the common word. A conflict or interruption
    /// cannot partly commit a frame.
    pub fn intersect(
        &mut self,
        source: u8,
        local_bits: usize,
        equations: &[Equation<'_>],
        mut more: impl FnMut() -> bool,
    ) -> Step {
        let checkpoint = self.rank();
        let status = self.append(source, local_bits, equations, &mut more);
        if !matches!(status, Step::Committed { .. }) {
            self.rollback(checkpoint);
        }
        status
    }
    fn append(
        &mut self,
        source: u8,
        local_bits: usize,
        eqs: &[Equation<'_>],
        more: &mut impl FnMut() -> bool,
    ) -> Step {
        let n = self.pivots.len();
        let start = self.rank();
        if source >= 64 || local_bits > 1 << 16 || !more() {
            return Step::Incomplete;
        }
        let l = local_bits.div_ceil(64);
        let mut local = vec![None::<Row>; local_bits];
        for e in eqs {
            if !more()
                || e.local.iter().any(|&j| j >= local_bits)
                || e.common.iter().any(|&j| j >= n)
            {
                return Step::Incomplete;
            }
            let mut r = Row {
                bits: vec![0; l + n.div_ceil(64)],
                value: e.value,
                sources: 1 << source,
            };
            for &i in e.local {
                r.toggle(i);
            }
            for &i in e.common {
                r.toggle(64 * l + i);
            }
            loop {
                if !more() {
                    return Step::Incomplete;
                }
                match r.pivot() {
                    None if r.value => return Step::Conflict(r.sources),
                    None => break,
                    Some(j) if j < local_bits => {
                        if let Some(old) = &local[j] {
                            r.xor(old);
                        } else {
                            local[j] = Some(r);
                            break;
                        }
                    }
                    Some(_) => {
                        r.bits.drain(..l);
                        loop {
                            if !more() {
                                return Step::Incomplete;
                            }
                            if let Some(i) = r.pivot() {
                                if let Some(old) = &self.pivots[i] {
                                    r.xor(old);
                                } else {
                                    self.pivots[i] = Some(r);
                                    self.insertions.push(i);
                                    break;
                                }
                            } else if r.value {
                                return Step::Conflict(r.sources);
                            } else {
                                break;
                            }
                        }
                        break;
                    }
                }
            }
        }
        Step::Committed {
            gain: self.rank() - start,
            remaining: self.remaining(),
        }
    }
    pub fn unique(&self) -> Option<Vec<bool>> {
        if self.remaining() != 0 {
            return None;
        }
        let mut x = vec![0u64; self.pivots.len().div_ceil(64)];
        for (i, r) in self.pivots.iter().enumerate().rev() {
            let r = r.as_ref()?;
            let v = r
                .bits
                .iter()
                .zip(&x)
                .fold(r.value, |b, (a, x)| b ^ ((a & x).count_ones() & 1 != 0));
            if v {
                x[i / 64] |= 1 << (i % 64);
            }
        }
        Some(
            (0..self.pivots.len())
                .map(|i| x[i / 64] >> (i % 64) & 1 != 0)
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn e<'a>(common: &'a [usize], local: &'a [usize], value: bool) -> Equation<'a> {
        Equation {
            common,
            local,
            value,
        }
    }
    #[test]
    fn paired_local_nuisance_and_rollback() {
        let mut a = AffineIntersection::new(3);
        assert_eq!(
            a.intersect(0, 0, &[e(&[0, 1, 2], &[], false)], || true),
            Step::Committed {
                gain: 1,
                remaining: 2
            }
        );
        let first = [e(&[0], &[0], false), e(&[], &[0], true)];
        assert_eq!(
            a.intersect(1, 1, &first, || true),
            Step::Committed {
                gain: 1,
                remaining: 1
            }
        );
        assert_eq!(
            a.intersect(2, 1, &first, || true),
            Step::Committed {
                gain: 0,
                remaining: 1
            }
        );
        let next = [e(&[1], &[0], false), e(&[], &[0], false)];
        assert_eq!(
            a.intersect(2, 1, &next, || true),
            Step::Committed {
                gain: 1,
                remaining: 0
            }
        );
        assert_eq!(a.unique(), Some(vec![true, false, true]));
        assert!(
            matches!(a.intersect(3,0,&[e(&[0],&[],false)],||true),Step::Conflict(s) if s&10==10)
        );
        assert!(a.rollback(2));
        assert_eq!(a.remaining(), 1);
        let mut calls = 0;
        assert_eq!(
            a.intersect(2, 0, &[e(&[1], &[], true), e(&[], &[], false)], || {
                calls += 1;
                calls < 6
            }),
            Step::Incomplete
        );
        assert_eq!(a.remaining(), 1);
        assert_eq!(
            a.intersect(2, 1, &[e(&[1], &[0], true)], || true),
            Step::Committed {
                gain: 0,
                remaining: 1
            }
        );
    }
    #[test]
    fn exhaustive_small_existential_projection_matches_enumeration() {
        let mut s = 7320_u32;
        for _ in 0..180 {
            let rows: Vec<_> = (0..6)
                .map(|_| {
                    s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let idx = |k: usize, n: usize| {
                        (0..n)
                            .filter(|&j| s >> (j + k) & 1 != 0)
                            .collect::<Vec<_>>()
                    };
                    (idx(0, 4), idx(4, 3), s & 128 != 0)
                })
                .collect();
            let eqs: Vec<_> = rows.iter().map(|(a, b, u)| e(a, b, *u)).collect();
            let truth: Vec<_> = (0..16)
                .filter(|&x: &u32| {
                    (0..8u32).any(|z| {
                        rows.iter().all(|(c, l, v)| {
                            let bit = |a: u32, indices: &[usize]| {
                                indices.iter().fold(0, |b, j| b ^ ((a >> j) & 1))
                            };
                            bit(x, c) ^ bit(z, l) == u32::from(*v)
                        })
                    })
                })
                .collect();
            let mut a = AffineIntersection::new(4);
            match a.intersect(1, 3, &eqs, || true) {
                Step::Committed { remaining, .. } => {
                    assert_eq!(truth.len(), 1 << remaining);
                    if truth.len() == 1 {
                        assert_eq!(
                            a.unique().unwrap(),
                            (0..4).map(|i| truth[0] >> i & 1 != 0).collect::<Vec<_>>()
                        );
                    }
                }
                Step::Conflict(_) => assert!(truth.is_empty()),
                Step::Incomplete => panic!(),
            }
        }
    }
}
