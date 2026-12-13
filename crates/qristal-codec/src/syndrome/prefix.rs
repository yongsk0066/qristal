//! Reverse column elimination for projected systematic data.
//!
//! Let D_i be the erased bit columns, ordered by encoded position,
//! including the parity bytes. Process them in reverse. A column in
//! span(D_{i+1:}) supplies a kernel vector whose first nonzero bit is
//! exactly i. These triangular vectors form a basis, so the number of
//! such indices below t equals the dimension projected onto [0,t).
//! Reading those actual bits fixes the prefix. Fewer noiseless binary
//! measurements cannot distinguish every possible prefix.
//!
//! This describes a fixed version, ECC, mask, signs and erasures. It
//! neither approves a decode nor treats an arbitrary completion as data.

use super::{bits, Basis, Feasibility, Syndrome};
use crate::{
    block_evidence::{BitSite, BlockEvidence},
    gf_rs::compute_syndromes,
    parse_iso18004_bitstream, BlockLayout,
};
use alloc::{vec, vec::Vec};

/// A basis coordinate in parser order and its original interleaved site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Probe {
    pub data_bit: usize,
    pub site: BitSite,
}

/// Conditional on the fixed sign equations of this branch only.
/// The payload projection concerns single-symbol raw bytes. ECI text,
/// multi-symbol assembly and linked resources are separate questions.
#[derive(Debug, PartialEq, Eq)]
pub struct PrefixProjection {
    /// Total systematic bit count before parsing the first segment.
    pub data_bits: usize,
    probes: Vec<Probe>,
    parser_end: Option<usize>,
    /// Never expose a particular solution or return a scanner result here.
    pub(crate) fixed: Option<Vec<u8>>,
}

impl PrefixProjection {
    pub fn code_dimension(&self) -> usize {
        self.probes.len()
    }
    /// Number of consecutive source bits forced from the start.
    pub fn fixed_prefix_bits(&self) -> usize {
        self.probes.first().map_or(self.data_bits, |p| p.data_bit)
    }
    /// One minimal set of exact bit observations sufficient to fix the
    /// given prefix, relative to this branch. The choice need not minimize
    /// camera cost. Selecting a different layout invalidates the whole set.
    pub fn probes(&self, length: usize) -> Option<&[Probe]> {
        (length <= self.data_bits)
            .then(|| &self.probes[..self.probes.partition_point(|p| p.data_bit < length)])
    }
    /// Includes the terminating mode. If this crosses a variable bit, the
    /// candidate parse is useful only to suggest a query. An alternate
    /// assignment may change the parser path or even make it invalid.
    pub fn parser_end(&self) -> Option<usize> {
        self.parser_end
    }
    pub fn parser_dimension(&self) -> Option<usize> {
        Some(self.probes(self.parser_end?)?.len())
    }
    /// A sufficient condition, not a converse. The accepted QR reader
    /// continues to require independent validation of actual observations.
    pub fn forces_payload(&self) -> bool {
        self.fixed.is_some()
    }
    pub fn forces_raw_bytes(&self, bytes: &[u8]) -> bool {
        self.fixed.as_deref() == Some(bytes)
    }
}

#[derive(Default)]
struct Reverse {
    echelon: Basis,
    // Combination of original pivot columns for each eliminated row.
    // Both the rank and the coordinate width are <= 8 * ec <= 544.
    provenance: Vec<Syndrome>,
    positions: Vec<(usize, u8)>,
}

impl Reverse {
    fn reduce(&self, mut v: Syndrome) -> (Syndrome, Syndrome) {
        let mut x = Syndrome::default();
        for (&(p, a), &tag) in self.echelon.0.iter().zip(&self.provenance) {
            if v.at(p) {
                v ^= a;
                x ^= tag;
            }
        }
        (v, x)
    }
    fn extend(&mut self, col: Syndrome, i: usize, bit: u8) -> bool {
        let (v, mut combination) = self.reduce(col);
        let Some(p) = v.first() else {
            return false;
        };
        combination ^= Syndrome::unit(self.positions.len());
        self.provenance.push(combination);
        self.positions.push((i, bit));
        self.echelon.0.push((p, v));
        true
    }
}

/// Compute one completion and a reverse-rank profile. Only its invariant
/// prefix may inform payload identifiability. An interrupted factorization
/// never publishes partial information.
pub(crate) fn profile(
    values: &[u8],
    masks: &[u8],
    rhs: Syndrome,
    ec: usize,
    more: &mut impl FnMut() -> bool,
) -> Feasibility<(Vec<u8>, Vec<usize>)> {
    use Feasibility::*;
    let n = values.len();
    if n <= ec || ec == 0 || ec > 68 || n > 255 || masks.len() != n {
        return Incomplete;
    }
    let mut reduced = Reverse::default();
    let mut offsets = Vec::new();
    for (i, &mask) in masks.iter().enumerate().rev() {
        if i % 4 == 0 && !more() {
            return Incomplete;
        }
        // MSB appears first on the QR stream. LSB comes first here.
        for bit in bits(mask) {
            if reduced.positions.len() < 8 * ec
                && reduced.extend(Syndrome::column(n, ec, i, bit), i, bit)
            {
                continue;
            }
            // RS parity columns are independent for a systematic word.
            if i >= n - ec {
                return Incomplete;
            }
            offsets.push(8 * i + bit.leading_zeros() as usize);
        }
    }
    if !more() {
        return Incomplete;
    }
    let (r, combination) = reduced.reduce(rhs);
    if !r.is_zero() {
        return Inconsistent;
    }
    let mut candidate = values.to_vec();
    for (p, &(i, bit)) in reduced.positions.iter().enumerate() {
        if combination.at(p) {
            candidate[i] ^= bit;
        }
    }
    // An arithmetic or mapping mismatch must not become a proof.
    if !compute_syndromes(&candidate, ec, &mut [0; 68]) {
        return Incomplete;
    }
    candidate.truncate(n - ec);
    offsets.reverse();
    Feasible((candidate, offsets))
}

impl BlockEvidence {
    pub fn prefix_projection(
        &self,
        mut more: impl FnMut() -> bool,
    ) -> Feasibility<PrefixProjection> {
        use Feasibility::*;
        if !more() {
            return Incomplete;
        }
        let Some(dim) = self.code_nullity() else {
            return Inconsistent;
        };
        let layout = BlockLayout::for_version(self.key().version, self.key().ec_level);
        let mut candidate = Vec::with_capacity(layout.total_data_codewords);
        let mut positions = Vec::with_capacity(dim);
        let mut targets = Vec::with_capacity(self.block_count());
        for b in 0..self.block_count() {
            let Some((v, u, s)) = self.block(b) else {
                return Incomplete;
            };
            let (word, bits) = match profile(v, u, s, layout.ec_per_block, &mut more) {
                Feasible(p) => p,
                Inconsistent => return Inconsistent,
                Incomplete => return Incomplete,
            };
            let base = candidate.len() * 8;
            let mut ids = vec![usize::MAX; word.len() * 8];
            for k in bits {
                ids[k] = positions.len();
                positions.push((base + k, None));
            }
            targets.push(ids);
            candidate.extend(word);
        }
        if positions.len() != dim || candidate.len() != layout.total_data_codewords {
            return Incomplete;
        }
        if dim > 0 {
            for &p in self.sites() {
                if p.stream_bit % 512 == 0 && !more() {
                    return Incomplete;
                }
                let offset = p.symbol * 8 + p.mask.leading_zeros() as usize;
                if let Some(&id) = targets[p.block].get(offset) {
                    if id != usize::MAX {
                        positions[id].1 = Some(p);
                    }
                }
            }
        }
        let mut probes = Vec::with_capacity(dim);
        for (data_bit, site) in positions {
            let Some(site) = site else {
                return Incomplete;
            };
            probes.push(Probe { data_bit, site });
        }
        let data_bits = candidate.len() * 8;
        let mut out = PrefixProjection {
            data_bits,
            probes,
            parser_end: None,
            fixed: None,
        };
        if !more() {
            return Incomplete;
        }
        if let Some((_, raw, segments, ..)) =
            parse_iso18004_bitstream(&candidate, self.key().version)
        {
            // The empty-content guard inspects padding, so it requires the
            // entire word. For nonempty streams parse through the terminator.
            let end = segments.last().map_or(data_bits, |s| {
                (s.bit_offset + s.bit_length + 4).min(data_bits)
            });
            out.parser_end = Some(end);
            if end <= out.fixed_prefix_bits() {
                out.fixed = Some(raw);
            }
        }
        if !more() {
            return Incomplete;
        }
        Feasible(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gf_rs::rs_encode_parity;
    use alloc::collections::BTreeSet;

    #[test]
    fn prefix_rank_equals_exhaustive_projection_at_every_bit() {
        let mut seed = 0x7721e3u32;
        for (n, ec) in [(4, 1), (5, 2), (6, 3)] {
            for round in 0..12 {
                // Some masks include long colliding groups in one bit plane.
                let mut unknown = vec![0u8; n];
                for i in 0..12 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let index = (seed >> 10) as usize % n;
                    unknown[index] |= if round % 2 == 0 {
                        1 << (i % 3)
                    } else {
                        1 << (seed % 8)
                    };
                }
                let mut word = (0..n - ec)
                    .map(|i| (37 * i + round) as u8)
                    .collect::<Vec<_>>();
                word.extend(rs_encode_parity(&word, ec));
                let base: Vec<_> = word.iter().zip(&unknown).map(|(x, u)| x & !u).collect();
                let mut rhs = [0; 68];
                compute_syndromes(&base, ec, &mut rhs);
                let Feasibility::Feasible((rep, ids)) = profile(
                    &base,
                    &unknown,
                    Syndrome::from_bytes(&rhs).unwrap(),
                    ec,
                    &mut || true,
                ) else {
                    panic!()
                };
                let positions: Vec<_> = unknown
                    .iter()
                    .enumerate()
                    .flat_map(|(i, &m)| bits(m).map(move |b| (i, b)))
                    .collect();
                let mut completions = Vec::new();
                for code in 0..1usize << positions.len() {
                    let mut row = base.clone();
                    for (j, &(i, b)) in positions.iter().enumerate() {
                        if code >> j & 1 != 0 {
                            row[i] ^= b;
                        }
                    }
                    if compute_syndromes(&row, ec, &mut [0; 68]) {
                        row.truncate(n - ec);
                        completions.push(row);
                    }
                }
                assert!(completions.contains(&rep));
                for k in 0..=8 * (n - ec) {
                    let cols = ids.iter().filter(|&&i| i < k).copied().collect::<Vec<_>>();
                    let mut observed = BTreeSet::new();
                    let mut prefixes = BTreeSet::new();
                    for c in &completions {
                        let bit = |i: usize| c[i / 8] >> (7 - i % 8) & 1;
                        let projection = cols.iter().map(|&i| bit(i)).collect::<Vec<_>>();
                        let prefix = (0..k).map(bit).collect::<Vec<_>>();
                        prefixes.insert(prefix.clone());
                        observed.insert((projection, prefix));
                    }
                    assert_eq!(prefixes.len(), 1usize << cols.len());
                    assert_eq!(observed.len(), prefixes.len());
                    assert_eq!(
                        observed
                            .iter()
                            .map(|(q, _)| q)
                            .collect::<BTreeSet<_>>()
                            .len(),
                        prefixes.len()
                    );
                }
            }
        }
    }

    #[test]
    fn partial_equation_conflict_and_interrupt_are_distinct() {
        let rhs = Syndrome::from_bytes(&[0x02]).unwrap();
        let bad = profile(&[0, 0, 2], &[1, 1, 0], rhs, 1, &mut || true);
        assert!(matches!(bad, Feasibility::Inconsistent));
        let aborted = profile(&[0, 0, 2], &[1, 1, 0], rhs, 1, &mut || false);
        assert!(matches!(aborted, Feasibility::Incomplete));
    }
}
