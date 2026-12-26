//! Canonical deinterleaved bit observations. No pixel coordinates, camera
//! lifetime, previous payload or geometry assumptions live in this module.
//! Revisions are immutable. An interrupted update cannot change the parent.
pub mod observation;
pub mod puncture;
pub mod support;
use crate::gf_rs::{compute_syndromes, try_error_and_erasure, try_error_only};
use crate::syndrome::{BlockQuotient, ConflictWitness, Syndrome};
use crate::tables::{mask_bit, zigzag_data_coords, BlockLayout, EcLevel, Version};
use crate::{DecodedFormat, SoftGrid};
use alloc::{sync::Arc, vec, vec::Vec};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LayoutKey {
    pub version: Version,
    pub ec_level: EcLevel,
    pub mask: u8,
}
impl LayoutKey {
    pub fn for_grid(grid: &SoftGrid, fmt: DecodedFormat) -> Option<Self> {
        let version = Version::from_matrix_size(grid.size)?;
        (fmt.mask < 8 && grid.llr.len() == grid.size * grid.size).then_some(Self {
            version,
            ec_level: fmt.ec_level,
            mask: fmt.mask,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UpdateStats {
    pub full: bool,
    pub changed_symbols: usize,
    pub changed_signs: usize,
    pub changed_erasures: usize,
    pub dirty_blocks: usize,
    pub rebuilt_bases: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitSite {
    pub block: usize,
    pub symbol: usize,
    pub mask: u8,
    pub stream_bit: usize,
    pub module: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockWitness {
    pub block: usize,
    pub syndrome: Syndrome,
    pub conflict: ConflictWitness,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddressConflicts {
    pub contradictory_blocks: usize,
    /// +1 suspected sign error, -1 agreement with a rechecked RS proposal,
    /// 0 unknown. None of these scores is a replacement measurement.
    pub evidence: Vec<i8>,
    pub witnesses: Vec<BlockWitness>,
    /// Exact support of each witness, back to interleaved data modules.
    /// Membership alone does not identify an incorrect bit.
    pub support: Vec<BitSite>,
}
#[derive(Clone)]
struct Block {
    values: Vec<u8>,
    s: Syndrome,
    q: BlockQuotient,
}
#[derive(Clone)]
pub struct BlockEvidence {
    key: LayoutKey,
    blocks: Vec<Block>,
    /// Ordered by interleaved bit index. Reuses the canonical QR map.
    sites: Arc<[BitSite]>,
}
impl BlockEvidence {
    pub fn key(&self) -> LayoutKey {
        self.key
    }
    pub fn sites(&self) -> &[BitSite] {
        &self.sites
    }
    pub fn check_bytes(&self, i: usize) -> Option<usize> {
        self.blocks.get(i).map(|b| b.q.ec)
    }
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }
    pub fn block(&self, i: usize) -> Option<(&[u8], &[u8], Syndrome)> {
        let b = self.blocks.get(i)?;
        Some((&b.values, b.q.unknown(), b.s))
    }
    /// Complete only the unknown coordinates after applying a proposed
    /// correction to the measured signs. Does not write to optical evidence.
    pub(crate) fn lift_after(
        &self,
        block: usize,
        known: &[u8],
        more: impl FnMut() -> bool,
    ) -> Option<Vec<u8>> {
        let b = self.blocks.get(block)?;
        if known.len() != b.values.len() {
            return None;
        }
        let mut rhs = b.s;
        for (j, (&delta, &erased)) in known.iter().zip(b.q.unknown()).enumerate() {
            if delta & erased != 0 {
                return None;
            }
            if delta != 0 {
                rhs ^= b.q.column(j, delta)?;
            }
        }
        b.q.unique_erasure_lift(rhs, more)
    }

    pub fn contradictory_blocks(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| !b.q.remainder(b.s).is_zero())
            .count()
    }
    /// Nullity of the completion fiber conditional on these signs, mask
    /// and erasures. A contradictory branch has no such affine fiber.
    pub fn code_nullity(&self) -> Option<usize> {
        (self.contradictory_blocks() == 0)
            .then(|| self.blocks.iter().map(|b| b.q.erasure_nullity()).sum())
    }
    pub fn measure(
        grid: &SoftGrid,
        fmt: DecodedFormat,
        erased: &[u8],
        mut more: impl FnMut() -> bool,
    ) -> Option<Self> {
        let key = LayoutKey::for_grid(grid, fmt)?;
        if !more() || erased.len() != grid.llr.len() {
            return None;
        }
        let layout = BlockLayout::for_version(key.version, key.ec_level);
        let coords = zigzag_data_coords(key.version);
        let positions = crate::quotient_join::stream_block_positions(&layout);
        let sites = coords
            .iter()
            .take(positions.len() * 8)
            .enumerate()
            .map(|(k, &(r, c))| {
                let (block, symbol) = positions[k / 8];
                BitSite {
                    block,
                    symbol,
                    mask: 128 >> (k % 8),
                    stream_bit: k,
                    module: usize::from(r) * grid.size + usize::from(c),
                }
            })
            .collect::<Vec<_>>();
        let empty: Vec<_> = (0..layout.total_blocks)
            .map(|b| vec![0; layout.block_spec(b).1])
            .collect();
        let mut masks = empty.clone();
        let mut values = empty;
        read_sites(
            &sites,
            grid,
            key.mask,
            erased,
            &mut values,
            &mut masks,
            &mut more,
        )?;
        let mut blocks = Vec::with_capacity(layout.total_blocks);
        for (v, m) in values.into_iter().zip(masks) {
            if !more() {
                return None;
            }
            let mut syn = [0; 68];
            compute_syndromes(&v, layout.ec_per_block, &mut syn);
            blocks.push(Block {
                values: v,
                s: Syndrome::from_bytes(&syn)?,
                q: BlockQuotient::new_until(layout.ec_per_block, &m, &mut more)?,
            });
        }
        Some(Self {
            key,
            blocks,
            sites: sites.into(),
        })
    }
    /// Compare complete current signs/masks, including changes outside
    /// the moved region after global photometric recalibration. A change of
    /// mask/version/ECC or invalidation of the geometry forces a full rebuild.
    pub fn update(
        &self,
        grid: &SoftGrid,
        fmt: DecodedFormat,
        erased: &[u8],
        invalidated: bool,
        mut more: impl FnMut() -> bool,
    ) -> Option<(Self, UpdateStats)> {
        if !more() || grid.llr.len() != erased.len() {
            return None;
        }
        if invalidated || LayoutKey::for_grid(grid, fmt)? != self.key {
            let next = Self::measure(grid, fmt, erased, more)?;
            let count = next.blocks.len();
            return Some((
                next,
                UpdateStats {
                    full: true,
                    dirty_blocks: count,
                    rebuilt_bases: count,
                    ..Default::default()
                },
            ));
        }
        let mut values: Vec<_> = self
            .blocks
            .iter()
            .map(|b| vec![0; b.values.len()])
            .collect();
        let mut masks = values.clone();
        read_sites(
            &self.sites,
            grid,
            self.key.mask,
            erased,
            &mut values,
            &mut masks,
            &mut more,
        )?;
        let mut next = self.clone();
        let mut stats = UpdateStats::default();
        for ((b, v), m) in next.blocks.iter_mut().zip(values).zip(masks) {
            if !more() {
                return None;
            }
            if v == b.values && m == b.q.unknown() {
                continue;
            }
            stats.dirty_blocks += 1;
            for (j, (&old, &new)) in b.values.iter().zip(&v).enumerate() {
                let diff = old ^ new;
                if diff != 0 {
                    b.s ^= b.q.column(j, diff)?;
                    stats.changed_symbols += 1;
                    stats.changed_signs += diff.count_ones() as usize;
                }
            }
            if m != b.q.unknown() {
                stats.changed_erasures += m
                    .iter()
                    .zip(b.q.unknown())
                    .map(|(a, b)| (a ^ b).count_ones() as usize)
                    .sum::<usize>();
                b.q = BlockQuotient::new_until(b.q.ec, &m, &mut more)?;
                stats.rebuilt_bases += 1;
            }
            b.values = v;
        }
        Some((next, stats))
    }

    /// Confidence-ordered conflict analysis. Indexing is row-major QR
    /// module order on input and deinterleaved RS order on output. A
    /// smaller ordinal means more willing to reconsider that sign.
    /// No correction returned by this analysis is a camera observation.
    pub fn frontiers(
        &self,
        costs: &[u8],
        more: impl FnMut() -> bool,
    ) -> Option<Vec<Option<crate::syndrome::filtration::Frontier>>> {
        self.frontiers_through(costs, &vec![u8::MAX; self.blocks.len()], more)
    }

    pub(crate) fn quotient(&self, i: usize) -> Option<(&BlockQuotient, Syndrome)> {
        self.blocks.get(i).map(|b| (&b.q, b.s))
    }
    pub(crate) fn charges(
        &self,
        costs: &[u8],
        mut more: impl FnMut() -> bool,
    ) -> Option<Vec<Vec<[u8; 8]>>> {
        let n = self.key.version.matrix_size();
        if costs.len() != n * n || !more() {
            return None;
        }
        let mut charges: Vec<_> = self
            .blocks
            .iter()
            .map(|b| vec![[0; 8]; b.values.len()])
            .collect();
        for (index, p) in self.sites.iter().enumerate() {
            if index % 512 == 0 && !more() {
                return None;
            }
            charges[p.block][p.symbol][p.mask.trailing_zeros() as usize] = costs[p.module];
        }
        Some(charges)
    }
    pub(crate) fn frontiers_through(
        &self,
        costs: &[u8],
        ceilings: &[u8],
        mut more: impl FnMut() -> bool,
    ) -> Option<Vec<Option<crate::syndrome::filtration::Frontier>>> {
        if ceilings.len() != self.blocks.len() {
            return None;
        }
        let charges = self.charges(costs, &mut more)?;
        self.blocks
            .iter()
            .zip(charges)
            .zip(ceilings)
            .map(
                |((b, c), &limit)| match b.q.first_through(b.s, &c, limit, &mut more) {
                    crate::syndrome::Feasibility::Feasible(f) => Some(f),
                    _ => None,
                },
            )
            .collect()
    }
    /// Risk order must be chosen from data independent of the syndrome.
    /// The row is exact. Decoding with nested erasures suggests a direction
    /// for the next measurement, with no assertion that it is true.
    pub fn conflicts(
        &self,
        risk: &[u8],
        mut more: impl FnMut() -> bool,
    ) -> Option<AddressConflicts> {
        let n = self.key.version.matrix_size();
        if risk.len() != n * n || !more() {
            return None;
        }
        let mut scores: Vec<_> = self
            .blocks
            .iter()
            .map(|b| vec![0u16; b.values.len()])
            .collect();
        for p in self.sites.iter() {
            scores[p.block][p.symbol] += u16::from(risk[p.module]);
        }
        let mut result = AddressConflicts {
            contradictory_blocks: 0,
            evidence: vec![0; n * n],
            witnesses: vec![],
            support: vec![],
        };
        let mut ids = vec![None; self.blocks.len()];
        let mut flips = vec![None; self.blocks.len()];
        for (bi, b) in self.blocks.iter().enumerate() {
            if !more() {
                return None;
            }
            let Some(conflict) = b.q.witness(b.s) else {
                continue;
            };
            ids[bi] = Some(result.witnesses.len());
            result.witnesses.push(BlockWitness {
                block: bi,
                syndrome: b.s,
                conflict,
            });
            let ec = b.q.ec;
            let mut fixed = vec![0; b.values.len()];
            let mut order: Vec<_> = (0..b.values.len()).collect();
            order.sort_unstable_by_key(|&j| (core::cmp::Reverse(scores[bi][j]), j));
            let syn: Vec<_> = (0..ec).map(|i| b.s.byte(i)).collect();
            let mut positions = Vec::with_capacity(ec);
            let mut solved = try_error_only(&b.values, &syn, ec, &mut fixed);
            if !solved {
                for j in order.into_iter().take(ec.saturating_sub(2)) {
                    if scores[bi][j] == 0 {
                        break;
                    }
                    positions.push(b.values.len() - 1 - j);
                    if (ec - positions.len()) % 2 != 0 {
                        continue;
                    }
                    if !more() {
                        return None;
                    }
                    if try_error_and_erasure(&b.values, &syn, ec, &positions, 2, &mut fixed) {
                        solved = true;
                        break;
                    }
                }
            }
            if solved && compute_syndromes(&fixed, ec, &mut [0; 68]) {
                for (x, &y) in fixed.iter_mut().zip(&b.values) {
                    *x ^= y;
                }
                flips[bi] = Some(fixed);
            }
        }
        result.contradictory_blocks = result.witnesses.len();
        for &p in self.sites.iter() {
            let Some(index) = ids[p.block] else {
                continue;
            };
            if result.witnesses[index].conflict.known_masks[p.symbol] & p.mask != 0 {
                result.support.push(p);
            }
            if self.blocks[p.block].q.unknown()[p.symbol] & p.mask == 0 {
                if let Some(d) = &flips[p.block] {
                    result.evidence[p.module] = if d[p.symbol] & p.mask != 0 { 1 } else { -1 };
                }
            }
        }
        Some(result)
    }
}
fn read_sites(
    sites: &[BitSite],
    grid: &SoftGrid,
    mask: u8,
    erased: &[u8],
    values: &mut [Vec<u8>],
    masks: &mut [Vec<u8>],
    more: &mut impl FnMut() -> bool,
) -> Option<()> {
    for p in sites {
        if p.stream_bit % 512 == 0 && !more() {
            return None;
        }
        let x = grid.llr[p.module];
        if !x.is_finite() {
            return None;
        }
        let flip = mask_bit(mask, p.module / grid.size, p.module % grid.size);
        if (if flip { -x } else { x }) < 0.0 {
            values[p.block][p.symbol] |= p.mask;
        }
        if x == 0.0 || erased[p.module] != 0 {
            masks[p.block][p.symbol] |= p.mask;
        }
    }
    Some(())
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::{encode_bytes, EncodeOptions};
    fn observed(v: u8, ec_level: EcLevel, mask: u8) -> (SoftGrid, DecodedFormat, Vec<u8>) {
        let enc = encode_bytes(
            b"theta",
            EncodeOptions {
                version: Version::new(v),
                ec_level,
                mask: Some(mask),
                emit_utf8_eci: false,
            },
        )
        .unwrap();
        (
            SoftGrid::new(
                enc.size,
                enc.modules
                    .iter()
                    .map(|&b| if b == 1 { -5. } else { 5. })
                    .collect(),
            )
            .unwrap(),
            DecodedFormat {
                mask,
                ec_level,
                hamming_errors: 0,
                score: 0.,
            },
            vec![0; enc.size * enc.size],
        )
    }
    fn compare(a: &BlockEvidence, b: &BlockEvidence) {
        assert_eq!(a.key, b.key);
        assert_eq!(a.sites, b.sites);
        assert_eq!(a.block_count(), b.block_count());
        for i in 0..a.block_count() {
            assert_eq!(a.block(i), b.block(i));
        }
        assert_eq!(a.code_nullity(), b.code_nullity());
        let risk = vec![1; a.key.version.matrix_size().pow(2)];
        assert_eq!(a.conflicts(&risk, || true), b.conflicts(&risk, || true));
    }
    #[test]
    fn revisions_match_full_interleaved_rebuild_and_dual_support() {
        for (v, ec) in [
            (1, EcLevel::L),
            (5, EcLevel::Q),
            (10, EcLevel::M),
            (16, EcLevel::H),
        ] {
            let (mut g, f, mut u) = observed(v, ec, v % 8);
            let mut b = BlockEvidence::measure(&g, f, &u, || true).unwrap();
            assert_eq!(b.code_nullity(), Some(0));
            let sample = b.sites()[13];
            g.llr[sample.module] *= -1.;
            let (next, s) = b.update(&g, f, &u, false, || true).unwrap();
            assert_eq!(
                (
                    s.dirty_blocks,
                    s.rebuilt_bases,
                    s.changed_symbols,
                    s.changed_signs
                ),
                (1, 0, 1, 1)
            );
            let trace = next.conflicts(&u, || true).unwrap();
            assert_eq!(trace.witnesses.len(), 1);
            assert!(trace.support.contains(&sample));
            assert_eq!(trace.evidence[sample.module], 1);
            assert_eq!(next.code_nullity(), None);
            let w = &trace.witnesses[0];
            assert!(w.conflict.row.dot(w.syndrome));
            for p in next.sites().iter().filter(|p| p.block == w.block) {
                let col = next.blocks[p.block].q.column(p.symbol, p.mask).unwrap();
                assert_eq!(trace.support.contains(p), w.conflict.row.dot(col));
            }
            u[sample.module] = 1;
            let (repaired, s) = next.update(&g, f, &u, false, || true).unwrap();
            assert_eq!(
                (s.changed_signs, s.changed_erasures, s.rebuilt_bases),
                (0, 1, 1)
            );
            assert_eq!(repaired.code_nullity(), Some(0));
            compare(
                &repaired,
                &BlockEvidence::measure(&g, f, &u, || true).unwrap(),
            );
            b = repaired;
            let mut seed = 97_u32;
            for i in 0..7 {
                for j in 0..(3 + i * 4) {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let id = seed as usize % u.len();
                    if j % 3 == 0 {
                        u[id] ^= 1;
                    } else if j % 7 == 0 {
                        g.llr[id] = 0.;
                    } else {
                        g.llr[id] *= -1.;
                    }
                }
                b = b.update(&g, f, &u, false, || true).unwrap().0;
                compare(&b, &BlockEvidence::measure(&g, f, &u, || true).unwrap());
            }
        }
    }
    #[test]
    fn invalidation_rebuilds_and_interrupted_updates_do_not_commit() {
        let (mut g, f, u) = observed(5, EcLevel::Q, 3);
        let b = BlockEvidence::measure(&g, f, &u, || true).unwrap();
        let bad = b.sites()[0].module;
        g.llr[bad] *= -1.;
        for (v, e, m) in [
            (5, EcLevel::Q, 4),
            (5, EcLevel::H, 3),
            (3, EcLevel::Q, 3),
            (5, EcLevel::Q, 3),
        ] {
            let (h, k, z) = observed(v, e, m);
            let (n, s) = b.update(&h, k, &z, k == f, || true).unwrap();
            assert!(s.full);
            assert_eq!(s.rebuilt_bases, n.block_count());
            compare(&n, &BlockEvidence::measure(&h, k, &z, || true).unwrap());
        }
        let mut calls = 0;
        assert!(b
            .update(&g, f, &u, false, || {
                calls += 1;
                calls < 5
            })
            .is_none());
        assert!(b.update(&g, f, &u[1..], false, || true).is_none());
        assert_eq!(b.code_nullity(), Some(0));
        g.llr[bad] = f32::NAN;
        assert!(b.update(&g, f, &u, false, || true).is_none());
    }
}
