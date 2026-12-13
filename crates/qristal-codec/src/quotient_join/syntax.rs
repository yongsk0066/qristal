//! Some exact parity survivors have no parseable payload in the whole
//! admitted error ball. Test this BEFORE truncating a crowded join.
//!
//! Let u count symbols with at least one lost bit. If a feasible support
//! S has u + |S| + t <= ec, every competitor within radius t differs from
//! its completion in at most ec positions. The shortened RS distance is
//! ec + 1. At radius zero the binary rank profile gives a stronger test
//! for partial erasures. An unresolved projection can never veto a read.
//! The final optical decoder, including its own ledger, remains mandatory.

use super::fault::{digit, Block};
use super::*;
use crate::syndrome::{prefix::profile, Feasibility};

pub(super) struct Projection<'a> {
    pub version: Version,
    pub radius: usize,
    pub base: &'a [Vec<u8>],
    pub changes: &'a [Vec<Change>],
}

/// A candidate changes this unmasked bit iff its option is in 'options'.
pub(super) struct Change {
    pub island: usize,
    pub options: u16,
    pub position: usize,
    pub bit: u8,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Verdict {
    Invalid,
    Parseable,
    Undetermined,
}

impl Projection<'_> {
    pub fn inspect(
        &self,
        code: u64,
        blocks: &[Block],
        corrections: &[(usize, Vec<usize>)],
        mut more: impl FnMut() -> bool,
    ) -> Verdict {
        let mut data = Vec::new();
        for (i, block) in blocks.iter().enumerate() {
            if !more() {
                return Verdict::Undetermined;
            }
            // A nonzero erasure kernel in a systematic block necessarily
            // changes data. With conditional masks the union used for keys
            // can be too large, so only take this shortcut on the exact mask.
            if block.conditional.is_empty() && block.q.erasure_nullity() != 0 {
                return Verdict::Undetermined;
            }
            let mut erased = block.mask(code);
            let ec = block.q.ec;
            let charged = corrections.iter().find(|(k, _)| *k == i);
            let touched = erased.iter().filter(|&&mask| mask != 0).count();
            let errors = charged.map_or(0, |(_, positions)| positions.len());
            if (self.radius > 0 && touched + errors + self.radius > ec)
                || (self.radius == 0
                    && !block.conditional.is_empty()
                    && erased
                        .iter()
                        .map(|x| x.count_ones() as usize)
                        .sum::<usize>()
                        > 8 * ec)
            {
                return Verdict::Undetermined;
            }
            if let Some((_, positions)) = charged {
                for &j in positions {
                    erased[j] = u8::MAX;
                }
            }
            let mut values = self.base[i].clone();
            for d in &self.changes[i] {
                if d.options & (1 << digit(code, d.island)) != 0 {
                    values[d.position] ^= d.bit;
                }
            }
            if erased[..values.len() - ec].iter().any(|&mask| mask != 0) {
                let rhs = block.syndrome(code, 0..block.deltas.len(), block.base);
                match profile(&values, &erased, rhs, ec, &mut more) {
                    Feasibility::Feasible((filled, free)) if free.is_empty() => data.extend(filled),
                    _ => return Verdict::Undetermined,
                }
            } else {
                // The preceding membership check already proved feasibility.
                // Erased parity cannot change any systematic bit here.
                data.extend_from_slice(&values[..values.len() - ec]);
            }
        }
        if !more() {
            return Verdict::Undetermined;
        }
        if crate::parse_iso18004_bitstream(&data, self.version).is_none() {
            Verdict::Invalid
        } else {
            Verdict::Parseable
        }
    }
}
