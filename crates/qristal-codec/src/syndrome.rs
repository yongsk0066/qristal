//! Linear observations in one *shortened* QR RS block. Bits use the actual
//! byte masks of the symbol. Error cost counts changed *known symbols*.
//! A feasible support is neither a decoded word nor a uniqueness certificate.
pub mod filtration;
pub(crate) mod ordered;
pub mod prefix;

use crate::gf_rs::{gf_div, gf_exp, gf_mul};
use alloc::{vec, vec::Vec};

/// Direction of an estimate is part of its contract. A minimum sampled
/// over a subset of the domain cannot serve as a separation certificate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Distance {
    Exact(u16),
    ProvenLower(u16),
    SampledUpper(u16),
    #[default]
    Unknown,
}
impl Distance {
    pub fn guaranteed(self) -> Option<u16> {
        match self {
            Self::Exact(d) | Self::ProvenLower(d) => Some(d),
            _ => None,
        }
    }
}

/// Only relative to the supplied finite model. A timeout, unsupported
/// shape or a clipped search is never a proof of absence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Feasibility<T> {
    Feasible(T),
    Inconsistent,
    Incomplete,
}

const WORDS: usize = 9;
/// Parity coordinates, not data coordinates. Maximum 68 parity bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Syndrome([u64; WORDS]);
impl Syndrome {
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() > 68 {
            return None;
        }
        let mut v = Self::default();
        for (i, x) in b.iter().enumerate() {
            v.0[i / 8] |= u64::from(*x) << (8 * (i % 8));
        }
        Some(v)
    }
    pub fn bytes(self) -> [u8; 68] {
        core::array::from_fn(|i| self.byte(i))
    }
    pub(crate) fn byte(&self, i: usize) -> u8 {
        (self.0[i / 8] >> (8 * (i % 8))) as u8
    }
    fn unit(i: usize) -> Self {
        let mut s = Self::default();
        s.0[i / 64] = 1u64 << (i % 64);
        s
    }
    fn first(self) -> Option<usize> {
        self.0
            .iter()
            .enumerate()
            .find(|(_, x)| **x != 0)
            .map(|(w, x)| 64 * w + x.trailing_zeros() as usize)
    }
    fn at(&self, p: usize) -> bool {
        self.0[p / 64] >> (p % 64) & 1 != 0
    }
    pub fn dot(self, rhs: Self) -> bool {
        self.0
            .iter()
            .zip(rhs.0)
            .fold(0u32, |sum, (x, y)| sum ^ (x & y).count_ones())
            & 1
            != 0
    }
    pub fn is_zero(self) -> bool {
        self == Self::default()
    }
    pub(crate) fn column(n: usize, ec: usize, j: usize, mask: u8) -> Self {
        let mut s = Self::default();
        for r in 0..ec {
            let x = gf_mul(mask, gf_exp(r * (n - 1 - j)));
            s.0[r / 8] |= u64::from(x) << (8 * (r % 8));
        }
        s
    }
}
impl core::ops::BitXorAssign for Syndrome {
    fn bitxor_assign(&mut self, other: Self) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a ^= b;
        }
    }
}
impl core::ops::BitXor for Syndrome {
    type Output = Self;
    fn bitxor(mut self, rhs: Self) -> Self {
        self ^= rhs;
        self
    }
}

/// Append-only column basis. Each later pivot vector has zero in every
/// earlier pivot. Replaying the transposed XOR steps backwards gives a
/// functional on the *original* checks even when rows were not normalized.
#[derive(Clone, Default)]
pub(crate) struct Basis(Vec<(usize, Syndrome)>);
impl Basis {
    pub(crate) fn insert(&mut self, s: Syndrome) -> bool {
        let v = self.reduce(s);
        if let Some(p) = v.first() {
            self.0.push((p, v));
            true
        } else {
            false
        }
    }
    pub(crate) fn reduce(&self, mut s: Syndrome) -> Syndrome {
        for &(p, v) in &self.0 {
            if s.at(p) {
                s ^= v;
            }
        }
        s
    }
    fn witness(&self, s: Syndrome) -> Option<Syndrome> {
        let mut dual = Syndrome::unit(self.reduce(s).first()?);
        for &(p, v) in self.0.iter().rev() {
            if dual.dot(v) {
                dual ^= Syndrome::unit(p);
            }
        }
        Some(dual)
    }
}

/// Up to 64 non-pivot coordinates of a reduced syndrome. A sketch is
/// injective on residuals only when every free coordinate fits. It
/// never replaces the full membership check, even in that case.
pub(crate) struct Sketch(Vec<usize>);
impl Sketch {
    pub(crate) fn new(q: &BlockQuotient) -> Self {
        let mut taken = Syndrome::default();
        for &(i, _) in &q.erased.0 {
            taken ^= Syndrome::unit(i);
        }
        Self((0..q.ec * 8).filter(|&i| !taken.at(i)).take(64).collect())
    }
    pub(crate) fn project(&self, residual: Syndrome) -> u64 {
        self.0.iter().enumerate().fold(0, |acc, (bit, &index)| {
            acc | (u64::from(residual.at(index)) << bit)
        })
    }
    pub(crate) fn symbol(&self, q: &BlockQuotient, j: usize) -> [u64; 8] {
        let mut columns = [0; 8];
        for bit in bits(!q.unknown[j]) {
            columns[bit.trailing_zeros() as usize] =
                self.project(q.remainder(Syndrome::column(q.n, q.ec, j, bit)));
        }
        columns
    }
}

/// The row annihilates all currently erasable columns. Its dot product
/// with the observed syndrome is one. At least one listed symbol must
/// participate in any additional repair, even if their total cost is >1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictWitness {
    pub row: Syndrome,
    pub known_masks: Vec<u8>,
}

#[derive(Clone)]
pub struct BlockQuotient {
    pub(crate) n: usize,
    pub(crate) ec: usize,
    unknown: Vec<u8>,
    erased: Basis,
    partial: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Location {
    Zero,
    One(usize),
    Impossible,
    NotEnoughChecks,
}
impl BlockQuotient {
    /// `unknown[j]` is a bit mask. A partially erased symbol is not free.
    pub fn new(ec: usize, unknown: &[u8]) -> Option<Self> {
        Self::new_until(ec, unknown, || true)
    }
    pub(crate) fn unknown(&self) -> &[u8] {
        &self.unknown
    }
    pub(crate) fn new_until(
        ec: usize,
        unknown: &[u8],
        mut more: impl FnMut() -> bool,
    ) -> Option<Self> {
        let n = unknown.len();
        if ec == 0 || ec > 68 || n <= ec || n > 255 {
            return None;
        }
        let mut erased = Basis::default();
        for (j, &mask) in unknown.iter().enumerate() {
            if j % 8 == 0 && !more() {
                return None;
            }
            if erased.0.len() == ec * 8 {
                break;
            }
            for bit in bits(mask) {
                erased.insert(Syndrome::column(n, ec, j, bit));
            }
        }
        Some(Self {
            n,
            ec,
            unknown: unknown.to_vec(),
            erased,
            partial: unknown.iter().any(|&m| m != 0 && m != 255),
        })
    }
    pub fn rank(&self) -> usize {
        self.erased.0.len()
    }
    pub fn dimension(&self) -> usize {
        self.ec * 8 - self.rank()
    }
    /// Conditional on a consistent RHS and no errors outside U.
    pub fn erasure_nullity(&self) -> usize {
        self.unknown
            .iter()
            .map(|x| x.count_ones() as usize)
            .sum::<usize>()
            - self.rank()
    }
    pub fn column(&self, j: usize, byte: u8) -> Option<Syndrome> {
        (j < self.n).then(|| Syndrome::column(self.n, self.ec, j, byte))
    }
    pub fn remainder(&self, s: Syndrome) -> Syndrome {
        self.erased.reduce(s)
    }
    pub fn witness(&self, s: Syndrome) -> Option<ConflictWitness> {
        let row = self.erased.witness(s)?;
        Some(ConflictWitness {
            row,
            known_masks: (0..self.n).map(|j| self.affected(row, j)).collect(),
        })
    }
    fn affected(&self, row: Syndrome, j: usize) -> u8 {
        bits(!self.unknown[j])
            .filter(|&bit| row.dot(Syndrome::column(self.n, self.ec, j, bit)))
            .fold(0, |x, y| x | y)
    }
    pub(crate) fn known_positions(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.n).filter(|&j| self.unknown[j] != 255)
    }
    /// D_j after Q. At most eight additional independent columns.
    pub(crate) fn symbol_space(&self, j: usize) -> Basis {
        let mut v = Basis::default();
        for bit in bits(!self.unknown[j]) {
            v.insert(self.remainder(Syndrome::column(self.n, self.ec, j, bit)));
        }
        v
    }
    /// Exact t=1 membership at a specified known-symbol position.
    pub fn admits_at(&self, s: Syndrome, j: usize) -> bool {
        j < self.n && self.symbol_space(j).reduce(self.remainder(s)).is_zero()
    }

    /// Eliminate symbols using (shift - X_j). On partial masks this is
    /// only a relaxation. Never accept the relaxed answer without bit checks.
    pub(crate) fn checks_after_relaxation(&self) -> usize {
        self.ec
            .saturating_sub(self.unknown.iter().filter(|&&u| u != 0).count())
    }
    pub(crate) fn annihilate(&self, s: Syndrome) -> Vec<u8> {
        let mut seq: Vec<u8> = (0..self.ec).map(|i| s.byte(i)).collect();
        for (j, &u) in self.unknown.iter().enumerate() {
            if u != 0 && !seq.is_empty() {
                difference(&mut seq, gf_exp(self.n - 1 - j));
            }
        }
        seq
    }
    pub(crate) fn recurrence_key(&self, seq: &[u8], j: usize) -> Syndrome {
        let x = gf_exp(self.n - 1 - j);
        let mut k = Syndrome::default();
        for (i, w) in seq.windows(2).enumerate() {
            k.0[i / 8] |= u64::from(w[1] ^ gf_mul(w[0], x)) << (8 * (i % 8));
        }
        k
    }
    pub(crate) fn whole_symbols(&self) -> bool {
        !self.partial
    }
    pub(crate) fn locate(&self, s: Syndrome) -> Location {
        let a = self.annihilate(s);
        if a.len() < 2 {
            return Location::NotEnoughChecks;
        }
        if a.iter().all(|&x| x == 0) {
            return Location::Zero;
        }
        if a[0] == 0 {
            return Location::Impossible;
        }
        let x = gf_div(a[1], a[0]);
        if a.windows(2).any(|w| w[1] != gf_mul(w[0], x)) {
            return Location::Impossible;
        }
        (0..self.n)
            .find(|&j| self.unknown[j] == 0 && gf_exp(self.n - 1 - j) == x)
            .map_or(Location::Impossible, Location::One)
    }
    pub fn search(
        &self,
        s: Syndrome,
        t: usize,
        mut more: impl FnMut() -> bool,
    ) -> Feasibility<Vec<usize>> {
        use Feasibility::*;
        if !more() || (self.ec..WORDS * 8).any(|j| s.byte(j) != 0) {
            return Incomplete;
        }
        if self.remainder(s).is_zero() {
            return Feasible(Vec::new());
        }
        if t == 0 {
            return Inconsistent;
        }
        if t == 1 {
            match self.locate(s) {
                Location::Impossible => return Inconsistent,
                Location::One(j) => {
                    return if self.admits_at(s, j) {
                        Feasible(vec![j])
                    } else {
                        Inconsistent
                    }
                }
                Location::Zero if self.whole_symbols() => return Inconsistent, // nonzero binary residual
                _ => {}
            }
            for j in self.known_positions() {
                if !more() {
                    return Incomplete;
                }
                if self.admits_at(s, j) {
                    return Feasible(vec![j]);
                }
            }
            return Inconsistent;
        }
        // Fixed recursion ceiling for bounded live callers, never a refutation.
        if t > 4 {
            return Incomplete;
        }
        // Each unknown known-symbol error contributes rank at most one
        // to any Hankel minor after eliminating whole erased positions.
        // Relaxing a partial symbol can only lower this necessary bound.
        if t == 2 && !passes_minors(&self.annihilate(s), 2) {
            return Inconsistent;
        }
        let mut basis = self.erased.clone();
        self.branch(s, t, &mut basis, &mut vec![false; self.n], &mut more)
    }
    fn branch(
        &self,
        s: Syndrome,
        t: usize,
        basis: &mut Basis,
        excluded: &mut [bool],
        more: &mut impl FnMut() -> bool,
    ) -> Feasibility<Vec<usize>> {
        use Feasibility::*;
        if !more() {
            return Incomplete;
        }
        let Some(row) = basis.witness(s) else {
            return Feasible(Vec::new());
        };
        if t == 0 {
            return Inconsistent;
        }
        let start = basis.0.len();
        let mut removed = Vec::new();
        // Partition by the first chosen member of this witness. Positions
        // outside W, including smaller indices, remain available in children.
        for j in self.known_positions() {
            if !more() {
                return Incomplete;
            }
            if excluded[j] || self.affected(row, j) == 0 {
                continue;
            }
            excluded[j] = true;
            removed.push(j);
            for bit in bits(!self.unknown[j]) {
                basis.insert(Syndrome::column(self.n, self.ec, j, bit));
            }
            let res = if t == 1 {
                if basis.reduce(s).is_zero() {
                    Feasible(Vec::new())
                } else {
                    Inconsistent
                }
            } else {
                self.branch(s, t - 1, basis, excluded, more)
            };
            basis.0.truncate(start);
            match res {
                Feasible(mut v) => {
                    v.push(j);
                    return Feasible(v);
                }
                Incomplete => return Incomplete,
                Inconsistent => {}
            }
        }
        for j in removed {
            excluded[j] = false;
        }
        Inconsistent
    }
}

/// An annihilated error sequence supported on at most r positions
/// has Hankel rank <= r. A vanishing minor is only a necessary test.
pub(crate) fn passes_minors(sequence: &[u8], radius: usize) -> bool {
    match radius {
        1 => sequence
            .windows(3)
            .all(|w| gf_mul(w[0], w[2]) == gf_mul(w[1], w[1])),
        2 => sequence.windows(5).all(|w| {
            let [a, b, c, d, e] = [w[0], w[1], w[2], w[3], w[4]];
            gf_mul(a, gf_mul(c, e) ^ gf_mul(d, d))
                ^ gf_mul(e, gf_mul(b, b))
                ^ gf_mul(c, gf_mul(c, c))
                == 0
        }),
        _ => true,
    }
}

fn difference(seq: &mut Vec<u8>, x: u8) {
    for i in 1..seq.len() {
        seq[i - 1] = seq[i] ^ gf_mul(seq[i - 1], x);
    }
    seq.pop();
}
fn bits(mask: u8) -> impl Iterator<Item = u8> {
    (0..8).map(|i| 1 << i).filter(move |x| mask & x != 0)
}

#[cfg(test)]
mod tests;
