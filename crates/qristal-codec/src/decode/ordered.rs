//! An ordered support is supplied by the observer before checking parity.
//! No pixel coordinates, spatial model or image thresholds live here.
mod exception;
mod reobserve;
use exception::Selection;
use reobserve::Observer;
pub use reobserve::{OrderConflict, OrderRevision, Remeasurement};

use super::{
    extract_soft_version_info, finish_blocks, format_copy2_coord, BlockLayout, DecodedFormat,
    DecodedQrPayload, EcLevel, RsBlockOutcome, SoftGrid, Version, FORMAT_COPY1_COORDS,
    FORMAT_INFO_MASK, FORMAT_WORDS,
};
use crate::{block_evidence::BlockEvidence, gf_rs::compute_syndromes};
use alloc::{vec, vec::Vec};
use qristal_hal::{BudgetTracker, VerificationLedger};

/// Support volume is fixed before observing any parity outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RankOrder {
    Prefix,
    OneException,
}
/// One charged exception outside the wide confidence prefix.
/// The corresponding threshold in OrderedRead is the narrower prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailChange {
    pub block: usize,
    pub module: u16,
    pub wide: u8,
    pub alternatives: u16,
    pub reserve_bits: u8,
}

#[derive(Clone, Debug)]
pub struct OrderedRead {
    pub payload: DecodedQrPayload,
    pub exceptions: Vec<TailChange>,
    /// Present only if fresh observations, rather than algebraic
    /// completions, changed the accepted signs on a second scan.
    pub revision: Option<OrderRevision>,
    /// Last admitted cost in each block. Zero means the observed word
    /// was already valid. A tier's tied columns enter simultaneously.
    pub thresholds: Vec<u8>,
    /// Module indices of the actual data-bit support at these thresholds.
    pub admitted: Vec<u16>,
    /// Subset changed in the unique minimum-threshold solution per block.
    pub changed: Vec<u16>,
    /// Erased data positions and their decoded *masked* darkness. None
    /// of these assignments is a correction to a measured sign.
    pub filled: Vec<(u16, bool)>,
}

/// Format evidence is observed before the parity filtration is attempted.
/// Errors are distances to ONE codeword, in the original copy order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatSupport {
    pub distances: [u8; 2],
    pub reserve_bits: u8,
    /// Exactly as printed. The high bit (bit 14) is sampled first.
    pub masked_word: u16,
    /// Positions excluded from the two distance counts, in the same
    /// high-bit-first order. Both zero in the strict and anchored modes.
    pub erased: [u16; 2],
}

#[derive(Clone, Copy)]
enum Header {
    Identical,
    Anchored,
    Punctured,
}

fn anchor(words: [u16; 2], mode: Header) -> Option<(u16, FormatSupport)> {
    // One copy must be an exact BCH(15,5,7) word. A second word within
    // three flips has a unique nearest codeword by the triangle inequality.
    // No layout search and no choice between conflicting exact copies.
    let [a, b] = words;
    let d = (a ^ b).count_ones() as u8;
    let reserve_bits = match mode {
        Header::Identical if d == 0 => 0,
        Header::Identical => return None,
        // Number of received pairs per anchor at distance 0,1,2,3:
        // 1,30,210,910. 8192 + 3840 + 3360 + 910 <= 2^14.
        // This combinatorial envelope assumes fixed costs and observation.
        // It is NOT a probability model for correlated camera errors.
        Header::Anchored | Header::Punctured => *[1, 7, 10, 14].get(usize::from(d))?,
    };
    let (word, distances) = if FORMAT_WORDS.contains(&a) {
        (a, [0, d])
    } else if FORMAT_WORDS.contains(&b) {
        (b, [d, 0])
    } else {
        return None;
    };
    Some((
        word,
        FormatSupport {
            distances,
            reserve_bits,
            erased: [0; 2],
            masked_word: word ^ FORMAT_INFO_MASK,
        },
    ))
}

/// BCH(15,5,7), with censorship only in the other copy. No format
/// hypotheses: the fully observed anchor and the unique radius of the
/// punctured code must agree. Missing locations are not bit flips.
fn punctured(words: [u16; 2], missing: [u16; 2], mode: Header) -> Option<(u16, FormatSupport)> {
    if missing == [0; 2] {
        return anchor(words, mode);
    }
    if !matches!(mode, Header::Punctured) {
        return None;
    }
    let other = usize::from(missing[1] != 0);
    let known = 1 - other;
    let word = words[known];
    if missing[known] != 0 || !FORMAT_WORDS.contains(&word) {
        return None;
    }
    let z = missing[other].count_ones();
    let d = ((word ^ words[other]) & !missing[other]).count_ones();
    if 2 * d + z > 6 {
        return None;
    }
    let mut distances = [0; 2];
    distances[other] = d as u8;
    // Additional patterns per anchor, including both latent values
    // at each erased location and the choice of damaged copy:
    // 2 sum_z C(15,z) 2^z sum_{2d<=6-z} C(15-z,d) = 1,535,272.
    // 1,535,272 / 2^29 < (16,384 - 16,302) / 2^14.
    // This only bounds support multiplicity for a fixed observation.
    Some((
        word,
        FormatSupport {
            distances,
            reserve_bits: 29,
            erased: missing,
            masked_word: word ^ FORMAT_INFO_MASK,
        },
    ))
}

fn agreed_header(
    grid: &SoftGrid,
    version: Version,
    mode: Header,
) -> Option<(DecodedFormat, FormatSupport)> {
    let n = grid.size;
    let mut copies = [0u16; 2];
    let mut missing = [0u16; 2];
    for (i, &(r, c)) in FORMAT_COPY1_COORDS.iter().enumerate() {
        let (x, y) = format_copy2_coord(n, i);
        for ((out, lost), bit) in copies
            .iter_mut()
            .zip(&mut missing)
            .zip([grid.llr[r * n + c], grid.llr[x * n + y]])
        {
            if !bit.is_finite() {
                return None;
            }
            *lost = (*lost << 1) | u16::from(bit.abs() <= 0.05);
            *out = (*out << 1) | u16::from(bit < 0.);
        }
    }
    let (word, support) = punctured(copies.map(|v| v ^ FORMAT_INFO_MASK), missing, mode)?;
    if version.0 >= 7 {
        let (read, errors, _) = extract_soft_version_info(grid)?;
        if read != version || errors != 0 {
            return None;
        }
    }
    let data = (word >> 10) as u8;
    Some((
        DecodedFormat {
            mask: data & 7,
            ec_level: EcLevel::from_format_bits(data >> 3),
            hamming_errors: 0,
            score: 0.,
        },
        support,
    ))
}

// Whole tiers only. 0 and 255 can never enter the support.
fn ceiling(counts: &[u16; 256], mut capacity: usize) -> u8 {
    for tier in 1..=254u8 {
        let width = usize::from(counts[tier as usize]);
        if width > capacity {
            return tier - 1;
        }
        capacity -= width;
    }
    254
}

/// Decode a fixed layout and sign observation with an independent weak
/// ordering from the sensor. Smaller costs enter first. 255 locks a known
/// bit. Missing signs are mandatory erasures, independent of the ordering.
/// They consume capacity and must have a unique lift. No sign is ever
/// replaced in the observation. Zero in the cost array is reserved.
///
/// Uniqueness is conditional on a block's first feasible *whole* tier.
/// Nested trials all lie in ONE precommitted outer column span. Charge
/// that envelope to the ledger before computing any syndrome. This accounts
/// for multiplicity within this order, not for optical model misspecification
/// or correlation between measured signs and the order.
pub fn decode_ordered_grid_with_budget(
    grid: &SoftGrid,
    costs: &[u8],
    budget: &BudgetTracker<'_>,
) -> Option<OrderedRead> {
    solve(grid, costs, budget, Header::Identical, None).map(|(read, _)| read)
}

/// Profiled observations may lose **one** copy of individual format bits.
/// An extra support reserve accounts for the permitted received patterns.
/// Both copies still have to determine the same unique layout. Callers
/// must not repair, replace or impute either copy before submitting it.
pub fn decode_anchored_grid_with_budget(
    grid: &SoftGrid,
    costs: &[u8],
    budget: &BudgetTracker<'_>,
) -> Option<(OrderedRead, FormatSupport)> {
    solve(grid, costs, budget, Header::Anchored, None)
}

/// Same fixed ordered observation and validation as the anchored reader,
/// with an explicit additional reserve for a partially censored second
/// copy. Only one exact copy and a corroborating error/erasure decode
/// are accepted. Input locations with |score| <= .05 in a format copy
/// are erasures regardless of sign.
pub fn decode_punctured_grid_with_budget(
    grid: &SoftGrid,
    costs: &[u8],
    budget: &BudgetTracker<'_>,
) -> Option<(OrderedRead, FormatSupport)> {
    solve(grid, costs, budget, Header::Punctured, None)
}

/// Give the observer at most one chance to resolve a completed contradiction.
/// This mode pre-prices one possible out-of-prefix error. The callback may
/// tighten only the listed positions, using new measurements. Grid and
/// ordering are immutable. The accepted revision carries all changed signs.
/// No return value means no accepted read, not a proof of impossibility.
pub fn decode_reobserved_grid_with_budget(
    grid: &SoftGrid,
    costs: &[u8],
    budget: &BudgetTracker<'_>,
    mut observe: impl FnMut(&[OrderConflict]) -> Option<Vec<Remeasurement>>,
) -> Option<(OrderedRead, FormatSupport)> {
    solve(grid, costs, budget, Header::Punctured, Some(&mut observe))
}

fn solve(
    grid: &SoftGrid,
    costs: &[u8],
    budget: &BudgetTracker<'_>,
    mode: Header,
    observer: Option<&mut Observer<'_>>,
) -> Option<(OrderedRead, FormatSupport)> {
    let version = Version::from_matrix_size(grid.size)?;
    if costs.len() != grid.size * grid.size
        || grid.llr.len() != costs.len()
        || !budget.has_time_budget()
        || costs.contains(&0)
        || (costs.iter().all(|&x| x == 255) && !grid.llr.contains(&0.))
        || grid.llr.iter().any(|&x| !x.is_finite())
    {
        return None;
    }
    let (fmt, header) = agreed_header(grid, version, mode)?;
    let layout = BlockLayout::for_version(version, fmt.ec_level);
    // Keep at least 32 checks after the ledger's selection deduction in
    // every block. This scheduling guard is not an empirical FPR estimate.
    const RESERVE: usize = 32;
    let penalty = VerificationLedger::ADAPTIVE_SELECTION_PENALTY_BITS;
    let cap = (8 * layout.ec_per_block)
        .checked_sub(RESERVE + penalty + usize::from(header.reserve_bits))?;
    budget
        .verification_ledger()
        .try_admit_trial(0, RESERVE * layout.total_blocks + penalty)?;
    let mut grid = alloc::borrow::Cow::Borrowed(grid);
    let mut costs = alloc::borrow::Cow::Borrowed(costs);
    let erased = vec![0; costs.len()];
    let mut more = || budget.has_time_budget();
    let mut evidence = BlockEvidence::measure(&grid, fmt, &erased, &mut more)?;
    let order = if observer.is_some() {
        RankOrder::OneException
    } else {
        RankOrder::Prefix
    };
    let mut scans = reobserve::Scans::run(&evidence, &costs, cap, order, &mut more)?;
    let revision = if scans.blocked() {
        let observe = observer?;
        let conflicts = scans.requests(&evidence, &costs, &mut more)?;
        if !more() {
            return None;
        }
        let changed = observe(&conflicts)?;
        if !more() {
            return None;
        }
        reobserve::commit(&conflicts, &changed, grid.to_mut(), costs.to_mut())?;
        // The revised order is a distinct adaptive trial. A timely, unique
        // primary solution never enters here. Do not count previously
        // solved, unchanged blocks again as independent check bits.
        budget
            .verification_ledger()
            .try_admit_trial(0, RESERVE * conflicts.len() + penalty)?;
        let (next, stats) = evidence.update(&grid, fmt, &erased, false, &mut more)?;
        if stats.changed_signs != changed.len()
            || stats.rebuilt_bases != 0
            || stats.dirty_blocks != conflicts.len()
        {
            return None;
        }
        scans.refresh(&next, &costs, cap, order, &mut more)?;
        evidence = next;
        Some(OrderRevision {
            conflicts,
            changed,
            stats,
        })
    } else {
        None
    };
    let reobserve::Scans {
        plans,
        tiers,
        available,
    } = scans;
    let mut exceptions = Vec::new();
    let mut thresholds = vec![0; layout.total_blocks];
    let mut outcomes = Vec::with_capacity(layout.total_blocks);
    let mut admitted = Vec::new();
    let mut changed = Vec::new();
    let mut filled = Vec::new();
    for (block, scan) in tiers.iter().enumerate() {
        let Selection::Solved(f) = scan else {
            return None;
        };
        if !budget.has_time_budget() {
            return None;
        }
        let (observed, erased, _) = evidence.block(block)?;
        let mut corrected = observed.to_vec();
        let mut delta = vec![0; corrected.len()];
        if let Some(f) = f {
            if f.admitted > available[block] || f.cost > plans[block].prefix {
                return None;
            }
            thresholds[block] = f.cost;
            delta.copy_from_slice(&f.forced);
        }
        let has_erasures = available[block] < cap;
        if has_erasures {
            let lift = evidence.lift_after(block, &delta, || budget.has_time_budget())?;
            for (x, u) in delta.iter_mut().zip(lift) {
                *x |= u;
            }
        }
        // Report distinct affected symbols. A fully determined erased
        // zero still counted as missing evidence on the way in.
        let mut errors_fixed = 0;
        for ((v, &m), &u) in corrected.iter_mut().zip(&delta).zip(erased) {
            *v ^= m;
            errors_fixed += usize::from(m | u != 0);
        }
        // Independent evaluation at every RS root after the GF(2) solve.
        if !compute_syndromes(&corrected, layout.ec_per_block, &mut [0; 68]) {
            return None;
        }
        outcomes.push(Some(RsBlockOutcome {
            corrected,
            errors_fixed,
            method: if f.as_ref().is_some_and(|e| e.exception.is_some()) {
                "ordered-exception"
            } else if has_erasures {
                "ordered-erasure-lift"
            } else if f.is_some() {
                "ordered-quotient"
            } else {
                "zero-syndrome"
            },
        }));
    }
    for p in evidence.sites() {
        if grid.llr[p.module] == 0. {
            let data = outcomes[p.block].as_ref()?.corrected[p.symbol] & p.mask != 0;
            let masked =
                data ^ super::mask_bit(fmt.mask, p.module / grid.size, p.module % grid.size);
            filled.push((u16::try_from(p.module).ok()?, masked));
        } else if let Selection::Solved(Some(f)) = &tiers[p.block] {
            let module = u16::try_from(p.module).ok()?;
            let outside = f.exception == Some((p.symbol, p.mask));
            if outside {
                let plan = plans[p.block];
                let tail = plan.tail?;
                if costs[p.module] <= plan.prefix || costs[p.module] == 255 {
                    return None;
                }
                exceptions.push(TailChange {
                    block: p.block,
                    module,
                    wide: plan.prefix,
                    alternatives: tail.choices,
                    reserve_bits: tail.reserve,
                });
            }
            let selected = outside || costs[p.module] <= f.cost;
            if selected {
                admitted.push(module);
            }
            if f.forced[p.symbol] & p.mask != 0 {
                if !selected {
                    return None;
                }
                changed.push(module);
            }
        }
    }
    if (changed.is_empty() && filled.is_empty()) || !budget.has_time_budget() {
        return None;
    }
    let payload = finish_blocks(&grid, version, fmt, &layout, outcomes)?;
    budget.has_time_budget().then_some((
        OrderedRead {
            payload,
            thresholds,
            exceptions,
            revision,
            admitted,
            changed,
            filled,
        },
        header,
    ))
}

#[cfg(all(test, feature = "encode"))]
mod tests {
    use super::*;
    use crate::{encode_bytes, tables::zigzag_data_coords, EncodeOptions};
    use qristal_hal::{BudgetPolicy, FixedClock};

    fn encoded(v: u8, ec_level: EcLevel, mask: u8) -> (SoftGrid, Vec<usize>) {
        let version = Version::new(v).unwrap();
        let opts = EncodeOptions {
            version: Some(version),
            ec_level,
            mask: Some(mask),
            emit_utf8_eci: false,
        };
        let e = encode_bytes(b"order", opts).unwrap();
        let ids = zigzag_data_coords(version)
            .into_iter()
            .map(|(r, c)| usize::from(r) * e.size + usize::from(c))
            .collect();
        (
            SoftGrid::new(
                e.size,
                e.modules
                    .iter()
                    .map(|&b| if b == 0 { 4. } else { -4. })
                    .collect(),
            )
            .unwrap(),
            ids,
        )
    }
    #[test]
    fn anchored_radius_and_support_charge_are_exhaustive() {
        let mut hist = [0u32; 4];
        for &valid in &FORMAT_WORDS {
            for bits in 0..1u16 << 15 {
                let d = bits.count_ones() as usize;
                let a = anchor([valid, valid ^ bits], Header::Anchored);
                let b = anchor([valid ^ bits, valid], Header::Anchored);
                assert_eq!(a.is_some(), d <= 3);
                assert_eq!(b.is_some(), d <= 3);
                if d <= 3 {
                    let (x, l) = a.unwrap();
                    let (y, r) = b.unwrap();
                    assert_eq!((x, y), (valid, valid));
                    assert_eq!(l.distances, [0, d as u8]);
                    assert_eq!(r.distances, [d as u8, 0]);
                    assert_eq!(l.reserve_bits, r.reserve_bits);
                    hist[d] += if d == 0 { 1 } else { 2 };
                }
            }
        }
        assert_eq!(hist, [1, 30, 210, 910].map(|n| 32 * n));
        let upper: u32 = hist
            .into_iter()
            .zip([1, 7, 10, 14])
            .map(|(n, r)| n << (14 - r))
            .sum();
        assert!(upper <= 32 << 14);
        let a = FORMAT_WORDS[0] ^ 1;
        assert!(anchor([a, a], Header::Anchored).is_none());
    }

    #[test]
    fn partial_copy_stays_inside_a_single_ball_with_a_reserved_envelope() {
        fn choose(n: u32, k: u32) -> u64 {
            (0..k).fold(1, |v, i| v * u64::from(n - i) / u64::from(i + 1))
        }
        let mut total = 0;
        let mut first = [0_u64; 7];
        for &target in &FORMAT_WORDS {
            // Erase each support in turn. Magnitudes or choices of erased
            // signs cannot move an exact anchor. Include the first distance
            // that would violate guaranteed unique decoding.
            for mask in 1u16..(1 << 15) {
                let z = mask.count_ones();
                if z > 7 {
                    continue;
                }
                let mut flips = 0_u16;
                for d in 0..=3 {
                    let decision = punctured(
                        [target, target ^ mask ^ flips],
                        [0, mask],
                        Header::Punctured,
                    );
                    let accepted = 2 * d + z <= 6;
                    assert_eq!(decision.is_some(), accepted);
                    if accepted {
                        let (word, h) = decision.unwrap();
                        assert_eq!(word, target);
                        assert_eq!(h.masked_word, target ^ FORMAT_INFO_MASK);
                        assert_eq!(h.erased, [0, mask]);
                        assert_eq!(h.distances, [0, d as u8]);
                        assert_eq!(h.reserve_bits, 29);
                        if target == FORMAT_WORDS[0] {
                            first[z as usize] += 1;
                            // Include both copy orders, every unread sign
                            // and every placement of the d observed errors.
                            total += 2 * (1u64 << z) * choose(15 - z, d);
                        }
                    }
                    flips |= 1u16 << (!(flips | mask)).trailing_zeros();
                }
            }
        }
        assert!(first[1..].iter().all(|&n| n > 0));
        assert_eq!(total, 1_535_272);
        assert!((16_302u64 << 15) + total <= 1u64 << 29);
        assert!((16_302u64 << 14) + total > 1u64 << 28);
        let t = FORMAT_WORDS[0];
        assert!(punctured([t, t], [1, 1], Header::Punctured).is_none());
        assert!(punctured([t, t ^ 1], [1, 0], Header::Punctured).is_none());
        assert!(punctured([t, t], [0, 1], Header::Anchored).is_none());
        assert!(punctured([t, t], [0, 1], Header::Identical).is_none());
    }

    #[test]
    fn measured_erasures_have_distinct_header_and_block_charges() {
        let b = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        for side in 0..2 {
            let (mut g, ids) = encoded(3, EcLevel::M, 4);
            let mut costs = vec![255; g.llr.len()];
            g.llr[ids[0]] = 0.;
            g.llr[ids[2]] *= -1.;
            costs[ids[2]] = 1;
            let n = g.size;
            let cell = |k: usize, which: usize| {
                let (r, c) = if which == 0 {
                    FORMAT_COPY1_COORDS[k]
                } else {
                    format_copy2_coord(n, k)
                };
                r * n + c
            };
            g.llr[cell(0, side)] = 0.;
            g.llr[cell(1, side)] = -0.05;
            for j in [3, 6] {
                g.llr[cell(j, side)] *= -1.;
            }
            let expected = g.llr.clone();
            let trials = b.verification_ledger().trials();
            assert!(decode_ordered_grid_with_budget(&g, &costs, &b).is_none());
            assert!(decode_anchored_grid_with_budget(&g, &costs, &b).is_none());
            assert_eq!(b.verification_ledger().trials(), trials);
            let (r, h) = decode_punctured_grid_with_budget(&g, &costs, &b).unwrap();
            assert!(b.verification_ledger().trials() > trials);
            assert_eq!(r.payload.raw_bytes, b"order");
            assert_eq!(h.erased[side], 3 << 13);
            assert_eq!(h.erased[1 - side], 0);
            assert_eq!(h.distances[side], 2);
            assert_eq!(h.reserve_bits, 29);
            assert_eq!(r.filled.len(), 1);
            assert_eq!(r.filled[0].0, ids[0] as u16);
            assert_eq!(r.changed, vec![ids[2] as u16]);
            assert_eq!(g.llr, expected);
            for j in [cell(4, side), cell(5, 1 - side)] {
                g.llr[j] = 0.;
                assert!(decode_punctured_grid_with_budget(&g, &costs, &b).is_none());
                g.llr[j] = expected[j];
            }
            let cap = 8 * BlockLayout::for_version(Version(3), EcLevel::M).ec_per_block
                - 32
                - VerificationLedger::ADAPTIVE_SELECTION_PENALTY_BITS
                - 29;
            for &id in &ids[..=cap] {
                costs[id] = 1;
            }
            assert!(decode_punctured_grid_with_budget(&g, &costs, &b).is_none());
        }
    }

    #[test]
    fn anchored_salvage_reserves_parity_without_mutating_a_format_copy() {
        let (mut g, ids) = encoded(3, EcLevel::M, 1);
        let mut costs = vec![255; g.llr.len()];
        let (r, c) = FORMAT_COPY1_COORDS[2];
        let k = r * g.size + c;
        g.llr[k] *= -1.;
        g.llr[ids[3]] *= -1.;
        costs[ids[3]] = 1;
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let before = g.llr.clone();
        assert!(decode_ordered_grid_with_budget(&g, &costs, &budget).is_none());
        let (read, h) = decode_anchored_grid_with_budget(&g, &costs, &budget).unwrap();
        assert_eq!(read.payload.raw_bytes, b"order");
        assert_eq!(h.distances, [1, 0]);
        assert_eq!(read.changed, vec![ids[3] as u16]);
        assert_eq!(g.llr, before);
        let cap = 8 * BlockLayout::for_version(Version(3), EcLevel::M).ec_per_block
            - 32
            - VerificationLedger::ADAPTIVE_SELECTION_PENALTY_BITS
            - 7;
        for &id in &ids[..=cap] {
            costs[id] = 1;
        }
        assert!(decode_anchored_grid_with_budget(&g, &costs, &budget).is_none());
        g.llr[k] = 0.;
        assert!(decode_anchored_grid_with_budget(&g, &costs, &budget).is_none());
    }
    #[test]
    fn ordered_deinterleaving_and_immutable_signs() {
        for (v, ec) in [
            (1, EcLevel::L),
            (2, EcLevel::M),
            (5, EcLevel::Q),
            (7, EcLevel::H),
            (14, EcLevel::M),
        ] {
            for mask in 0..8 {
                let (mut grid, ids) = encoded(v, ec, mask);
                let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
                let mut costs = vec![255; grid.llr.len()];
                let mut changes = Vec::new();
                let layout = BlockLayout::for_version(Version::new(v).unwrap(), ec);
                for j in 0..layout.total_blocks * (layout.ec_per_block / 2 + 1) {
                    let i = ids[j * 8 + j % 8];
                    let t = ids[j * 8 + (j + 3) % 8];
                    grid.llr[i] *= -1.;
                    costs[i] = 23;
                    costs[t] = if layout.ec_per_block < 10 { 24 } else { 23 };
                    changes.push(i as u16);
                }
                let before = grid.llr.clone();
                let read = decode_ordered_grid_with_budget(&grid, &costs, &budget).unwrap();
                assert_eq!(read.payload.raw_bytes, b"order");
                assert_eq!(read.changed, changes);
                assert_eq!(
                    read.admitted.len(),
                    changes.len() * if layout.ec_per_block < 10 { 1 } else { 2 }
                );
                assert_eq!(read.thresholds, vec![23; layout.total_blocks]);
                assert_eq!(before, grid.llr);
                assert_eq!(budget.verification_ledger().trials(), 1);
            }
        }
    }
    #[test]
    fn tie_over_reserve_wrong_copy_prohibited_change_and_cancel_do_not_return_payload() {
        let (mut grid, ids) = encoded(2, EcLevel::M, 1);
        let mut costs = vec![255; grid.llr.len()];
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        grid.llr[ids[2]] *= -1.;
        costs[ids[0]] = 1;
        assert!(decode_ordered_grid_with_budget(&grid, &costs, &budget).is_none());
        for &i in &ids[..93] {
            costs[i] = 42;
        }
        assert!(decode_ordered_grid_with_budget(&grid, &costs, &budget).is_none());
        costs.fill(255);
        costs[ids[2]] = 1;
        let flag = core::sync::atomic::AtomicBool::new(true);
        let stop =
            BudgetTracker::with_abort(&FixedClock(0), BudgetPolicy::realtime_42ms(), Some(&flag));
        assert!(decode_ordered_grid_with_budget(&grid, &costs, &stop).is_none());
        assert_eq!(stop.verification_ledger().trials(), 0);
        let (r, c) = FORMAT_COPY1_COORDS[2];
        grid.llr[r * grid.size + c] *= -1.;
        assert!(decode_ordered_grid_with_budget(&grid, &costs, &budget).is_none());
        assert_eq!(budget.verification_ledger().trials(), 2);
    }

    #[test]
    fn a_missing_sign_is_never_the_placeholder_white_or_an_ignored_position() {
        for (v, ec) in [
            (1, EcLevel::L),
            (2, EcLevel::M),
            (5, EcLevel::Q),
            (7, EcLevel::H),
        ] {
            for mask in 0..8 {
                let (mut grid, ids) = encoded(v, ec, mask);
                let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::exhaustive_offline());
                let mut costs = vec![u8::MAX; grid.llr.len()];
                let n = grid.size;
                let original = grid.llr.clone();
                // Both signs and both mask-bit values, all in the first codewords.
                // One extra correction in a known bit of a partially erased byte.
                let mut filled = Vec::new();
                for j in [0, 2, 3, 6, 7, 8, 12, 14, 16, 19, 23] {
                    let i = ids[j];
                    filled.push((i as u16, grid.llr[i] < 0.));
                    grid.llr[i] = if j % 2 == 0 { 0. } else { -0. };
                }
                let before = grid.llr.clone();
                let erasures = decode_ordered_grid_with_budget(&grid, &costs, &budget).unwrap();
                assert_eq!(erasures.filled, filled);
                assert!(erasures.changed.is_empty() && erasures.admitted.is_empty());
                assert!(erasures.thresholds.iter().all(|&c| c == 0));
                assert_eq!(grid.llr, before);
                assert_eq!(erasures.payload.raw_bytes, b"order");
                let i = ids[4];
                costs[i] = 13;
                grid.llr[i] *= -1.;
                let read = decode_ordered_grid_with_budget(&grid, &costs, &budget).unwrap();
                assert_eq!(read.payload.raw_bytes, b"order");
                assert_eq!(read.filled, filled);
                assert_eq!(read.admitted, vec![i as u16]);
                assert_eq!(read.changed, read.admitted);
                assert_eq!(grid.llr[i], -original[i]);
                assert_eq!(grid.size, n);
            }
        }
    }

    #[test]
    fn erasures_also_consume_the_precommitted_outer_support() {
        let (mut grid, ids) = encoded(1, EcLevel::L, 5);
        let budget = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let count = 8 * 7 - 32 - VerificationLedger::ADAPTIVE_SELECTION_PENALTY_BITS;
        let mut costs = vec![255; grid.llr.len()];
        for &i in &ids[..count] {
            grid.llr[i] = 0.;
        }
        assert!(decode_ordered_grid_with_budget(&grid, &costs, &budget).is_some());
        grid.llr[ids[count]] *= -1.;
        costs[ids[count]] = 1;
        assert!(decode_ordered_grid_with_budget(&grid, &costs, &budget).is_none());
        grid.llr[ids[count]] = 0.;
        assert!(decode_ordered_grid_with_budget(&grid, &costs, &budget).is_none());
    }
    #[test]
    fn sign_exchange_needs_an_outside_column_and_preserves_other_blocks() {
        use core::sync::atomic::{AtomicBool, Ordering};
        let (mut grid, ids) = encoded(3, EcLevel::Q, 4);
        // Two interleaved, equal-size blocks. For the first, at most
        // 144-32-4-1=107 columns can be opened. A 2-bit tie at 107/108
        // cannot be cut. All 108 columns lie in <=14 symbols and are
        // independent by the shortened RS minimum distance.
        let first = ids
            .chunks_exact(8)
            .step_by(2)
            .flat_map(|s| s.iter().copied())
            .take(108)
            .collect::<Vec<_>>();
        let mut costs = vec![255; grid.llr.len()];
        for (i, &m) in first.iter().enumerate() {
            costs[m] = 1 + i.min(106) as u8;
        }
        costs[ids[8]] = 5;
        for m in [first[0], first[1], first[106], first[107], ids[8]] {
            grid.llr[m] *= -1.;
        }
        grid.llr[ids[9]] = 0.;
        let old = grid.llr.clone();
        let changes = first[..2]
            .iter()
            .map(|&i| Remeasurement {
                module: i as u16,
                llr: -grid.llr[i],
            })
            .collect::<Vec<_>>();
        let b = BudgetTracker::new(&FixedClock(0), BudgetPolicy::realtime_42ms());
        let (read, _) = decode_reobserved_grid_with_budget(&grid, &costs, &b, |conflicts| {
            assert_eq!(conflicts.len(), 1);
            let c = &conflicts[0];
            assert!(c.witness.dot(c.syndrome));
            assert_eq!((c.block, c.prefix, c.candidates.len()), (0, 106, 106));
            assert!(c
                .outside
                .iter()
                .all(|&m| first[106..].contains(&(m as usize))));
            assert_eq!(c.outside.len(), 1);
            Some(changes.clone())
        })
        .unwrap();
        assert_eq!(b.verification_ledger().trials(), 2);
        assert_eq!(b.verification_ledger().spent_alpha_q48(), 1 + (1 << 16));
        assert_eq!(read.payload.raw_bytes, b"order");
        let rev = read.revision.unwrap();
        assert_eq!(rev.changed, changes);
        assert_eq!(rev.stats.dirty_blocks, 1);
        assert_eq!(rev.stats.changed_signs, 2);
        assert_eq!(rev.stats.rebuilt_bases, 0);
        assert_eq!(rev.stats.changed_erasures, 0);
        assert_eq!(read.filled.len(), 1);
        assert_eq!(read.changed.len(), 3);
        assert!(read.changed.contains(&(ids[8] as u16)));
        assert!(changes
            .iter()
            .all(|m| !read.changed.contains(&m.module) && !read.admitted.contains(&m.module)));
        for bad in [
            vec![],
            vec![changes[0]; 2],
            vec![Remeasurement {
                module: ids[8] as u16,
                llr: -grid.llr[ids[8]],
            }],
            vec![Remeasurement {
                module: first[106] as u16,
                llr: -grid.llr[first[106]],
            }],
            vec![Remeasurement {
                module: u16::MAX,
                llr: 1.,
            }],
            vec![Remeasurement {
                llr: 0.,
                ..changes[0]
            }],
            vec![Remeasurement {
                llr: f32::NAN,
                ..changes[0]
            }],
            vec![Remeasurement {
                llr: -changes[0].llr,
                ..changes[0]
            }],
        ] {
            assert!(
                decode_reobserved_grid_with_budget(&grid, &costs, &b, |_| Some(bad.clone()))
                    .is_none()
            );
        }
        let flag = AtomicBool::new(false);
        let stop =
            BudgetTracker::with_abort(&FixedClock(0), BudgetPolicy::realtime_42ms(), Some(&flag));
        assert!(
            decode_reobserved_grid_with_budget(&grid, &costs, &stop, |_| {
                flag.store(true, Ordering::Relaxed);
                Some(changes.clone())
            })
            .is_none()
        );
        assert_eq!(stop.verification_ledger().trials(), 1);
        assert_eq!(grid.llr, old);
        // If exactly one outside sign was wrong, the *priced* first
        // pass succeeds without touching the observer or its ledger.
        grid.llr[first[107]] *= -1.;
        let (single, _) =
            decode_reobserved_grid_with_budget(&grid, &costs, &b, |_| panic!("primary survived"))
                .unwrap();
        assert_eq!(single.payload.raw_bytes, b"order");
        assert!(single.revision.is_none());
        assert_eq!(single.exceptions.len(), 1);
        assert_eq!(
            single.exceptions[0],
            TailChange {
                block: 0,
                module: first[106] as u16,
                wide: 106,
                alternatives: 2,
                reserve_bits: 2
            }
        );
        assert_eq!(single.thresholds, [105, 5]);
        assert_eq!(single.changed.len(), 4);
    }
}
