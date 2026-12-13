//! Meet-in-the-Middle Quotient Syndrome Join & Active Marginal Module Gain Oracle (`quotient_join.rs`).
//!
//! Pure `#![no_std] + alloc` implementation providing algebraic-combinatorial bridges
//! between `qristal-vision`'s `LatticeChartAtlas` and `qristal-codec`'s Reed-Solomon code:
//! 1. **Meet-in-the-Middle Quotient Syndrome Join (`solve_quotient_syndrome_join`)**:
//!    When glare, folds, or severe occlusion disconnect the integer corner graph into `C >= 2`
//!    components with discrete relative translation hypotheses `\mathcal{H}_1 \times \dots \times \mathcal{H}_C`
//!    (e.g., `9^6 = 531,441` combinations), projects per-block syndromes modulo the seam erasure
//!    subspace `im(H_U)` (`\pi_U`), partitions components into Left (`L`) and Right (`R`), sorts
//!    quotient signatures on the left and probes them from the right. A second
//!    quotient by a symbol's image, or its shortened recurrence, admits noisy
//!    candidates. Every retained ID is checked in the original binary quotient
//!    for all blocks. The shared soft decoder still decides whether to read it.
//! 2. **Active Marginal Module Gain Oracle (`rank_marginal_module_gain`)**:
//!    Computes the exact incremental parity-rank reduction `q(m) = rank(H_U) - rank(H_{U \setminus \{m\}})`
//!    for candidate erased modules and the associated codeword ambiguity reduction `1-q` for erased bits.

#[cfg(all(test, feature = "encode"))]
mod caps;
mod fault;
mod sieve;
mod syntax;

use crate::syndrome::{BlockQuotient, Syndrome};
use alloc::vec;
use alloc::vec::Vec;
pub use fault::{JoinLimits, JoinReport, JoinStatus};
use qristal_hal::BudgetTracker;

use crate::binary_nullspace::ModuleOpticalContext;
use crate::decode::{
    decode_soft_grid_with_budget, extract_soft_version_info, rank_soft_format_candidates,
    DecodedQrPayload, SoftGrid,
};
use crate::gf_rs::{compute_syndromes, gf_exp, gf_mul};
use crate::tables::{
    is_function_module, mask_bit, zigzag_data_coords, BlockLayout, EcLevel, Version,
};

/// Common QR deinterleaving order for the quotient join, rank and backtrace.
pub(crate) fn stream_block_positions(layout: &BlockLayout) -> Vec<(usize, usize)> {
    let num_blocks = layout.total_blocks;
    let ec_len = layout.ec_per_block;
    let max_data_len = layout
        .group2
        .map_or(layout.group1.data_count, |g2| g2.data_count);

    let mut stream_to_block = vec![(0usize, 0usize); layout.total_codewords];
    let mut sp = 0usize;
    for col in 0..max_data_len {
        for bi in 0..num_blocks {
            let (d_cnt, _) = layout.block_spec(bi);
            if col < d_cnt {
                stream_to_block[sp] = (bi, col);
                sp += 1;
            }
        }
    }
    for col in 0..ec_len {
        for bi in 0..num_blocks {
            let (d_cnt, _) = layout.block_spec(bi);
            stream_to_block[sp] = (bi, d_cnt + col);
            sp += 1;
        }
    }

    stream_to_block
}

pub use crate::block_evidence::AddressConflicts;

#[cfg(test)]
/// Check all left-null rows of H_U, including those beyond the 128-bit join key.
fn contradicts(total: usize, ec: usize, erased: &[(usize, u8)], syndrome: &[u8]) -> bool {
    let (rows, pivots) = reduce_erasure_matrix(total, ec, erased, true);
    let start = erased.len().div_ceil(64);
    rows[pivots.len()..].iter().any(|row| {
        syndrome.iter().enumerate().fold(0u32, |parity, (j, &s)| {
            let mask = (row[start + j / 8] >> (8 * (j % 8))) as u8;
            parity ^ (mask & s).count_ones()
        }) & 1
            != 0
    })
}

/// Locate suspect *known* cells in a contradictory partial codeword. The
/// geometry order must be computed before syndrome inspection. Check nested
/// byte erasures (reserving two parity symbols) as well as ordinary RS errors.
/// A block proposal can be wrong outside its decoding radius. No sign is
/// modified here. The caller must resample and verify the complete symbol.
pub fn trace_address_conflicts(
    grid: &SoftGrid,
    format: crate::DecodedFormat,
    erased: &[u8],
    risk: &[u8],
    mut can_continue: impl FnMut() -> bool,
) -> Option<AddressConflicts> {
    if !(21..=57).contains(&grid.size) {
        return None;
    }
    crate::block_evidence::BlockEvidence::measure(grid, format, erased, &mut can_continue)?
        .conflicts(risk, can_continue)
}

/// One discrete translation / lattice-shift hypothesis for a single spatially disconnected island.
pub struct IslandShiftOption<'a> {
    pub du: i8,
    pub dv: i8,
    /// Full `size * size` `SoftGrid` sampled under this island's candidate coordinate map.
    pub grid: &'a SoftGrid,
    /// Prior optical/geometric penalty (lower is better; used to break ties among surviving joins).
    pub prior_cost: f32,
}

/// One disconnected spatial island (`mask[r * size + c] != 0`) with its candidate lattice shifts.
pub struct DisconnectedIsland<'a> {
    pub mask: &'a [u8],
    pub options: &'a [IslandShiftOption<'a>],
}

/// Summary metrics of a successful Meet-in-the-Middle Quotient Syndrome Join solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuotientJoinStats {
    pub left_states: usize,
    pub right_states: usize,
    pub quotient_key_bits: usize,
    pub matched_joins: usize,
    pub verified_joins: usize,
}

/// Exact marginal information gain of resolving one candidate erased module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarginalModuleGain {
    pub row: u8,
    pub col: u8,
    pub block_index: u8,
    /// `1` iff observing this module strictly reduces `rank(H_U)` (non-redundant over `GF(2)`), `0` if gauge-redundant.
    pub parity_rank_gain: u8,
    /// Reduction in erasure nullity after observing the true value (zero for known cells).
    pub ambiguity_reduction: u8,
}

/// Row reduce the complete binary syndrome matrix E, optionally carrying an identity
/// matrix at a word boundary. Pivot rows give marginal ranks, zero rows give the projector.
fn reduce_erasure_matrix(
    total_len: usize,
    ec_len: usize,
    columns: &[(usize, u8)],
    with_projector: bool,
) -> (Vec<Vec<u64>>, Vec<usize>) {
    let height = ec_len * 8;
    let words = columns.len().div_ceil(64);
    let right = if with_projector {
        height.div_ceil(64)
    } else {
        0
    };
    let mut rows = vec![vec![0u64; words + right]; height];
    if with_projector {
        for (r, row) in rows.iter_mut().enumerate() {
            row[words + r / 64] = 1 << (r % 64);
        }
    }
    for (col, &(pos, bit)) in columns.iter().enumerate() {
        for j in 0..ec_len {
            let mut bits = gf_mul(bit, gf_exp(j * (total_len - 1 - pos)));
            while bits != 0 {
                rows[8 * j + bits.trailing_zeros() as usize][col / 64] |= 1 << (col % 64);
                bits &= bits - 1;
            }
        }
    }

    let mut pivots = Vec::new();
    for col in 0..columns.len() {
        let rank = pivots.len();
        if rank == height {
            break;
        }
        let w = col / 64;
        let mask = 1u64 << (col % 64);
        let Some(found) = (rank..height).find(|&r| rows[r][w] & mask != 0) else {
            continue;
        };
        rows.swap(rank, found);
        // The projector needs echelon form only. Marginal ranks need RREF.
        let (before, rest) = rows.split_at_mut(rank);
        let (pivot, after) = rest.split_first_mut().unwrap();
        for row in after
            .iter_mut()
            .chain(before.iter_mut().filter(|_| !with_projector))
        {
            if row[w] & mask != 0 {
                for (dst, src) in row[w..].iter_mut().zip(&pivot[w..]) {
                    *dst ^= *src;
                }
            }
        }
        pivots.push(col);
    }
    (rows, pivots)
}

fn build_block_quotient_projector(
    total_len: usize,
    ec_len: usize,
    erasures: &[(usize, u8)],
    max_key_bits: usize,
) -> Vec<Vec<u64>> {
    if max_key_bits == 0 {
        return Vec::new();
    }
    let (rows, pivots) = reduce_erasure_matrix(total_len, ec_len, erasures, true);
    let words = erasures.len().div_ceil(64);
    rows.into_iter()
        .skip(pivots.len())
        .take(max_key_bits)
        .map(|row| row[words..].to_vec())
        .collect()
}

#[inline]
fn project_syndrome_to_key_bits(
    syn_bytes: &[u8],
    ec_len: usize,
    projector_rows: &[Vec<u64>],
    bit_offset: usize,
) -> u128 {
    let m_rows = ec_len * 8;
    let m_words = m_rows.div_ceil(64);
    let mut syn_words = [0u64; 9]; // max `m_rows = 68 * 8 = 544 -> 9 u64 words`
    for (j, &sb) in syn_bytes[..ec_len].iter().enumerate() {
        if sb != 0 {
            let base = j * 8;
            for rb in 0..8 {
                if ((sb >> rb) & 1) != 0 {
                    let r = base + rb;
                    syn_words[r >> 6] |= 1u64 << (r & 63);
                }
            }
        }
    }
    let mut out = 0u128;
    for (q, prow) in projector_rows.iter().enumerate() {
        let shift = bit_offset + q;
        if shift >= 128 {
            break;
        }
        let mut parity = 0u32;
        for w in 0..m_words.min(9) {
            parity ^= (prow[w] & syn_words[w]).count_ones();
        }
        if (parity & 1) != 0 {
            out |= 1u128 << shift;
        }
    }
    out
}

/// Try strict assignment first and a bounded, one-symbol-per-block search next.
/// No hit does not establish impossibility. Use search_quotient_join for diagnostics.
pub fn solve_quotient_syndrome_join(
    ctx: &ModuleOpticalContext<'_>,
    erasure_mask: &[u8],
    islands: &[DisconnectedIsland<'_>],
) -> Option<(DecodedQrPayload, QuotientJoinStats)> {
    solve_quotient_syndrome_join_with_evidence(ctx, erasure_mask, islands)
        .map(|hit| (hit.payload, hit.stats))
}

pub struct QuotientJoinHit {
    pub payload: DecodedQrPayload,
    pub soft_grid: SoftGrid,
    /// Option index in each island, in the caller's island order.
    pub choices: Vec<usize>,
    pub stats: QuotientJoinStats,
}

/// Returns the precise merged LLRs (including zeroed seam cells) used to validate the hit.
pub fn solve_quotient_syndrome_join_with_evidence(
    ctx: &ModuleOpticalContext<'_>,
    erasure_mask: &[u8],
    islands: &[DisconnectedIsland<'_>],
) -> Option<QuotientJoinHit> {
    search_quotient_join(
        ctx,
        erasure_mask,
        islands,
        JoinLimits::default(),
        None,
        &mut JoinReport::default(),
    )
}

/// Search only the selected, non-transposed format candidates with a
/// common mask. An interruption cannot publish a partial word.
pub fn search_quotient_join(
    ctx: &ModuleOpticalContext<'_>,
    erasure_mask: &[u8],
    islands: &[DisconnectedIsland<'_>],
    limits: JoinLimits,
    budget: Option<&BudgetTracker<'_>>,
    stats: &mut JoinReport,
) -> Option<QuotientJoinHit> {
    search_join::<true>(ctx, erasure_mask, islands, limits, budget, stats)
}

fn search_join<const SCREEN: bool>(
    ctx: &ModuleOpticalContext<'_>,
    erasure_mask: &[u8],
    islands: &[DisconnectedIsland<'_>],
    limits: JoinLimits,
    budget: Option<&BudgetTracker<'_>>,
    stats: &mut JoinReport,
) -> Option<QuotientJoinHit> {
    *stats = JoinReport::default();
    let base_grid = ctx.base_grid;
    let size = base_grid.size;
    let version = Version::from_matrix_size(size)?;
    let n_islands = islands.len();
    if limits.radius > 4
        || limits.verify == 0
        || limits.retain == 0
        || limits.retain > 4096
        || !stats.more(limits, budget)
        || base_grid.llr.len() != size * size
        || !base_grid.llr.iter().all(|x| x.is_finite())
        || n_islands == 0
        || n_islands > 12
        || erasure_mask.len() < size * size
    {
        return None;
    }
    if islands.iter().any(|isl| {
        isl.mask.len() < size * size
            || isl.options.is_empty()
            || isl.options.len() > 16
            || isl.options.iter().any(|o| {
                o.grid.size != size
                    || o.grid.llr.len() != size * size
                    || !o.prior_cost.is_finite()
                    || !o.grid.llr.iter().all(|x| x.is_finite())
            })
    }) {
        return None;
    }

    if version.0 >= 7 {
        if let Some((golay_v, g_err, g_sc)) = extract_soft_version_info(base_grid) {
            if golay_v != version && g_err <= 1 && g_sc >= 42.0 {
                return None;
            }
        }
    }

    // Verify pairwise disjointness of islands on data modules
    let mut cell_to_island = vec![u8::MAX; size * size];
    for (ii, isl) in islands.iter().enumerate() {
        for idx in 0..(size * size) {
            if isl.mask[idx] != 0 && !is_function_module(version, idx / size, idx % size) {
                if cell_to_island[idx] != u8::MAX {
                    return None;
                }
                cell_to_island[idx] = ii as u8;
            }
        }
    }

    // Split islands into balanced Left / Right halves so `prod_L ~ prod_R <= 4,096`
    let mut split = 0usize;
    let mut prod_l = 1usize;
    let total_prod: usize = islands
        .iter()
        .try_fold(1usize, |acc, isl| acc.checked_mul(isl.options.len()))
        .unwrap_or(usize::MAX);
    while split < n_islands {
        let next_l = prod_l.saturating_mul(islands[split].options.len());
        if split > 0 && next_l.saturating_mul(next_l) > total_prod && next_l > 64 {
            break;
        }
        prod_l = next_l;
        split += 1;
        if prod_l >= 4_096 {
            break;
        }
    }
    let prod_r = islands[split..]
        .iter()
        .try_fold(1usize, |acc, isl| acc.checked_mul(isl.options.len()))?;
    if prod_l > 8_192 || prod_r > 8_192 {
        return None;
    }

    let format_cands = rank_soft_format_candidates(base_grid);
    if format_cands.is_empty() {
        return None;
    }
    let coords = zigzag_data_coords(version);
    let max_cw = BlockLayout::for_version(version, EcLevel::L).total_codewords;
    if coords.len() < max_cw * 8 {
        return None;
    }

    for fmt in format_cands.into_iter().take(2) {
        if fmt.hamming_errors > 3 {
            continue;
        }
        if !stats.more(limits, budget) {
            return None;
        }
        stats.formats += 1;
        let pairs = prod_l.checked_mul(prod_r)?;
        stats.combinations += pairs;
        let layout = BlockLayout::for_version(version, fmt.ec_level);
        let num_blocks = layout.total_blocks;
        let ec_len = layout.ec_per_block;
        let stream_to_block = stream_block_positions(&layout);
        // Collect base bytes, per-block erasure bits, and per-(island, option) bit-flip lists
        let total_bits = layout.total_codewords * 8;
        let mut base_blocks: Vec<Vec<u8>> = (0..num_blocks)
            .map(|bi| vec![0u8; layout.block_spec(bi).1])
            .collect();
        let mut block_erasures: Vec<Vec<(usize, u8)>> = vec![Vec::new(); num_blocks];
        let mut conditional = vec![Vec::new(); num_blocks];
        // No syntax screen can save a verification slot on a smaller product.
        let screen = SCREEN && pairs > limits.retain.min(limits.verify);
        let mut changes: Vec<Vec<syntax::Change>> = (0..if screen { num_blocks } else { 0 })
            .map(|_| Vec::new())
            .collect();
        let mut deltas = vec![
            islands
                .iter()
                .map(|isl| vec![Syndrome::default(); isl.options.len()])
                .collect::<Vec<_>>();
            num_blocks
        ];

        for bit_stream_idx in 0..total_bits {
            if bit_stream_idx % 256 == 0 && !stats.more(limits, budget) {
                return None;
            }
            let sym_idx = bit_stream_idx >> 3;
            let bit_mask = 1u8 << (7 - (bit_stream_idx & 7));
            let (r_u8, c_u8) = coords[bit_stream_idx];
            let r = usize::from(r_u8);
            let c = usize::from(c_u8);
            let cell = r * size + c;
            let m_flip = mask_bit(fmt.mask, r, c);
            let (bi, bcol) = stream_to_block[sym_idx];

            let base_l = if m_flip {
                -base_grid.llr[cell]
            } else {
                base_grid.llr[cell]
            };
            let base_bit = u8::from(base_l < 0.0);
            if base_bit != 0 {
                base_blocks[bi][bcol] |= bit_mask;
            }
            let itag = cell_to_island[cell];
            if erasure_mask[cell] != 0 {
                block_erasures[bi].push((bcol, bit_mask));
                continue;
            }
            if itag == u8::MAX {
                if base_l == 0.0 {
                    block_erasures[bi].push((bcol, bit_mask));
                }
                continue;
            }
            let ii = usize::from(itag);
            let mut zero = 0u16;
            let mut flips = 0u16;
            let mut col = None;
            for (oi, opt) in islands[ii].options.iter().enumerate() {
                let llr = opt.grid.llr[cell];
                if llr == 0.0 {
                    zero |= 1 << oi;
                }
                let alt = if m_flip { -llr } else { llr };
                if u8::from(alt < 0.0) != base_bit {
                    flips |= 1 << oi;
                    deltas[bi][ii][oi] ^= *col.get_or_insert_with(|| {
                        Syndrome::column(base_blocks[bi].len(), ec_len, bcol, bit_mask)
                    });
                }
            }
            if screen && flips != 0 {
                changes[bi].push(syntax::Change {
                    island: ii,
                    options: flips,
                    position: bcol,
                    bit: bit_mask,
                });
            }
            if zero != 0 {
                block_erasures[bi].push((bcol, bit_mask));
                if zero.count_ones() as usize != islands[ii].options.len() {
                    conditional[bi].push((ii, bcol, bit_mask, zero));
                }
            }
        }

        let mut blocks = Vec::with_capacity(num_blocks);
        for (bi, base) in base_blocks.iter().enumerate() {
            if !stats.more(limits, budget) {
                return None;
            }
            let mut unknown = vec![0; base.len()];
            for &(j, mask) in &block_erasures[bi] {
                unknown[j] |= mask;
            }
            let q = BlockQuotient::new(ec_len, &unknown)?;
            let mut raw = [0u8; 68];
            compute_syndromes(base, ec_len, &mut raw);
            blocks.push(fault::Block {
                q,
                unknown,
                base: Syndrome::from_bytes(&raw)?,
                conditional: core::mem::take(&mut conditional[bi]),
                deltas: core::mem::take(&mut deltas[bi]),
            });
        }
        // Prepay all combinations and the error support volume. If the
        // requested radius is unaffordable, keep the smaller search only.
        let Some(t) = (0..=limits.radius)
            .rev()
            .find(|&r| fault::admit(ctx, &blocks, pairs, r))
        else {
            stats.ledger_stop = true;
            continue;
        };
        stats.ledger_stop |= t != limits.radius;
        let mut base_key = 0u128;
        let mut keys = islands
            .iter()
            .map(|isl| vec![0u128; isl.options.len()])
            .collect::<Vec<_>>();
        let mut key_bits = 0;
        let per_block = (128 / num_blocks).max(4);
        for (bi, b) in blocks.iter().enumerate() {
            if key_bits >= 128 {
                break;
            }
            if !stats.more(limits, budget) {
                return None;
            }
            let proj = build_block_quotient_projector(
                b.q.n,
                ec_len,
                &block_erasures[bi],
                per_block.min(128 - key_bits),
            );
            if proj.is_empty() {
                continue;
            }
            let project = |s: Syndrome| {
                let mut bytes = [0; 68];
                for (i, x) in bytes[..ec_len].iter_mut().enumerate() {
                    *x = s.byte(i);
                }
                project_syndrome_to_key_bits(&bytes, ec_len, &proj, key_bits)
            };
            base_key ^= project(b.base);
            for (k, d) in keys.iter_mut().zip(&b.deltas) {
                for (val, &delta) in k.iter_mut().zip(d) {
                    if !delta.is_zero() {
                        *val ^= project(delta);
                    }
                }
            }
            key_bits += proj.len();
        }
        stats.max_key_bits = stats.max_key_bits.max(key_bits);
        let mut left = fault::halves(islands, &keys, prod_l, 0..split, base_key);
        left.sort_unstable_by_key(|x| x.key);
        let right = fault::halves(islands, &keys, prod_r, split..n_islands, 0);
        let projection = screen.then_some(syntax::Projection {
            version,
            radius: t,
            base: &base_blocks,
            changes: &changes,
        });
        let mut search = fault::Search {
            projection,
            blocks: &blocks,
            left: &left,
            right: &right,
            split,
            limits,
            budget,
            stats,
            found: Vec::new(),
        };
        let mut verified = 0;
        // Verify strict survivors immediately. The first successful
        // verification stops the search, and therefore cannot prove uniqueness.
        for radius in 0..=t.min(2) {
            let complete = match radius {
                0 => search.strict(key_bits),
                1 => search.one(),
                _ if t == 2 => search.pairs(),
                _ => search.full(t),
            };
            let count = search.found.len();
            let allowance = limits.verify.saturating_sub(verified);
            if count > allowance {
                search.stats.unverified += count - allowance;
                search.stats.clipped = true;
            }
            for (idx, candidate) in search.found.iter().take(allowance).enumerate() {
                if budget.is_some_and(|b| !b.has_time_budget()) {
                    search.stats.budget_stop = true;
                    search.stats.unverified += count.min(allowance) - idx;
                    return None;
                }
                let choices: Vec<_> = (0..n_islands)
                    .map(|i| fault::digit(candidate.code, i))
                    .collect();
                let mut merged_llr = base_grid.llr.clone();
                for (cell, x) in merged_llr.iter_mut().enumerate() {
                    let ii = usize::from(cell_to_island[cell]);
                    if ii < n_islands {
                        *x = islands[ii].options[choices[ii]].grid.llr[cell];
                    }
                    if erasure_mask[cell] != 0
                        && !is_function_module(version, cell / size, cell % size)
                    {
                        *x = 0.0;
                    }
                }
                let grid = SoftGrid {
                    size,
                    llr: merged_llr,
                };
                let mut c = ModuleOpticalContext::with_ledger(&grid, ctx.ledger);
                c.bounded_distance_only = ctx.bounded_distance_only;
                verified += 1;
                search.stats.verified += 1;
                if let Some(dec) = decode_soft_grid_with_budget(&c, true, budget) {
                    // A decoder may also consider other formats, transposition
                    // and more errors. Charge only the actually tested model.
                    if dec.transposed
                        || dec.ec_level != fmt.ec_level
                        || dec.mask != fmt.mask
                        || !matches_word(
                            &dec,
                            &layout,
                            &blocks,
                            &stream_to_block,
                            &coords,
                            &grid,
                            t,
                        )
                    {
                        continue;
                    }
                    search.stats.unverified += count.min(allowance) - idx - 1;
                    return Some(QuotientJoinHit {
                        payload: dec,
                        soft_grid: grid,
                        choices,
                        stats: QuotientJoinStats {
                            left_states: prod_l,
                            right_states: prod_r,
                            quotient_key_bits: key_bits,
                            matched_joins: count,
                            verified_joins: verified,
                        },
                    });
                }
            }
            if !complete {
                return None;
            }
            if verified >= limits.verify && radius < t.min(2) {
                search.stats.clipped = true;
                break;
            }
            search.found.clear();
        }
    }
    if budget.is_some_and(|b| !b.has_time_budget()) {
        stats.budget_stop = true;
    }
    stats.finish();
    None
}

#[allow(clippy::too_many_arguments)]
fn matches_word(
    dec: &DecodedQrPayload,
    layout: &BlockLayout,
    blocks: &[fault::Block],
    stream: &[(usize, usize)],
    coords: &[(u8, u8)],
    grid: &SoftGrid,
    t: usize,
) -> bool {
    let mut offset = 0;
    let mut corrected = Vec::new();
    for bi in 0..layout.total_blocks {
        let end = offset + layout.block_spec(bi).0;
        let Some(data) = dec.data_codewords.get(offset..end) else {
            return false;
        };
        let mut word = data.to_vec();
        word.extend(crate::gf_rs::rs_encode_parity(data, layout.ec_per_block));
        corrected.push(word);
        offset = end;
    }
    let mut errors = vec![0usize; blocks.len()];
    for (k, &(bi, j)) in stream.iter().enumerate() {
        let mut diff = false;
        for bit in 0..8 {
            let (r, c) = coords[k * 8 + bit];
            let (r, c) = (r as usize, c as usize);
            let x = grid.llr[r * grid.size + c];
            if x == 0.0 {
                continue;
            }
            let observed = (x < 0.0) ^ mask_bit(dec.mask, r, c);
            diff |= observed != (corrected[bi][j] & (128 >> bit) != 0);
        }
        if diff {
            errors[bi] += 1;
            if errors[bi] > t {
                return false;
            }
        }
    }
    true
}

/// Computes the exact incremental parity-rank reduction `q(m) = rank(H_U) - rank(H_{U \setminus \{m\}})`
/// for every candidate module `(row, col)` inside `erased_mask`.
///
/// A module has `parity_rank_gain == 1` iff removing it from the erasure column set strictly decreases
/// the binary rank of its RS block's erasure submatrix. Observing an erased bit reduces
/// codeword ambiguity by 1 - q under a consistent fixed-erasure model.
pub fn rank_marginal_module_gain(
    version: Version,
    ec_level: EcLevel,
    erased_mask: &[u8],
    candidates: &[(u8, u8)],
) -> Vec<MarginalModuleGain> {
    let size = version.matrix_size();
    if erased_mask.len() < size * size || candidates.is_empty() {
        return Vec::new();
    }
    let layout = BlockLayout::for_version(version, ec_level);
    let num_blocks = layout.total_blocks;
    let ec_len = layout.ec_per_block;
    let coords = zigzag_data_coords(version);
    if coords.len() < layout.total_codewords * 8 {
        return Vec::new();
    }

    let stream_to_block = stream_block_positions(&layout);
    // Map each `(r, c)` data cell -> `(block_index, bcol, bit_mask)`
    let mut cell_info: Vec<Option<(usize, usize, u8)>> = vec![None; size * size];
    let mut blk_erased_cells: Vec<Vec<(usize, usize, u8)>> = vec![Vec::new(); num_blocks];
    for (bit_idx, &(ru, cu)) in coords.iter().take(layout.total_codewords * 8).enumerate() {
        let cell = usize::from(ru) * size + usize::from(cu);
        let (bi, bcol) = stream_to_block[bit_idx >> 3];
        let bmask = 1u8 << (7 - (bit_idx & 7));
        cell_info[cell] = Some((bi, bcol, bmask));
        if erased_mask[cell] != 0 {
            blk_erased_cells[bi].push((cell, bcol, bmask));
        }
    }

    // A pivot column is indispensable exactly when its RREF row contains no free column.
    // One reduction per requested block answers every candidate in that block.
    let mut computed = vec![false; num_blocks];
    let mut indispensable = vec![0u8; size * size];
    let mut out = Vec::with_capacity(candidates.len());
    for &(ru, cu) in candidates {
        let r = usize::from(ru);
        let c = usize::from(cu);
        if r >= size || c >= size {
            continue;
        }
        let cell = r * size + c;
        let Some((bi, _, _)) = cell_info[cell] else {
            continue;
        };
        let erased = erased_mask[cell] != 0;
        if erased && !computed[bi] {
            let cells = &blk_erased_cells[bi];
            let columns: Vec<_> = cells.iter().map(|&(_, pos, bit)| (pos, bit)).collect();
            let (rows, pivots) =
                reduce_erasure_matrix(layout.block_spec(bi).1, ec_len, &columns, false);
            for (row, &pivot) in rows.iter().zip(&pivots) {
                if row.iter().map(|w| w.count_ones()).sum::<u32>() == 1 {
                    indispensable[cells[pivot].0] = 1;
                }
            }
            computed[bi] = true;
        }
        let q = indispensable[cell];
        out.push(MarginalModuleGain {
            row: ru,
            col: cu,
            block_index: bi as u8,
            parity_rank_gain: q,
            ambiguity_reduction: u8::from(erased) - q,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contradiction_includes_tail_and_respects_erasures() {
        let mut syn = [0u8; 17];
        syn[16] = 0x80;
        assert!(contradicts(26, 17, &[], &syn));
        let mut byte = [0u8; 26];
        byte[7] = 32;
        compute_syndromes(&byte, 17, &mut syn);
        assert!(!contradicts(26, 17, &[(7, 32)], &syn));
        assert!(contradicts(26, 17, &[(7, 16)], &syn));
    }

    #[test]
    fn address_votes_reverse_mask_and_unequal_block_interleave() {
        for (v, level) in [(Version(1), EcLevel::H), (Version(5), EcLevel::Q)] {
            let fmt = crate::DecodedFormat {
                mask: 3,
                ec_level: level,
                hamming_errors: 0,
                score: 1.,
            };
            let n = v.matrix_size();
            let at = |i: usize| {
                let (r, c) = zigzag_data_coords(v)[i];
                usize::from(r) * n + usize::from(c)
            };
            let mut grid = SoftGrid {
                size: n,
                llr: (0..n * n)
                    .map(|i| {
                        if mask_bit(fmt.mask, i / n, i % n) {
                            -6.
                        } else {
                            6.
                        }
                    })
                    .collect(),
            };
            let mut erased = vec![0; n * n];
            let mut risk = vec![0; n * n];
            let layout = BlockLayout::for_version(v, level);
            let last = at(layout.total_codewords * 8 - 1);
            grid.llr[last] *= -1.;
            assert!(trace_address_conflicts(&grid, fmt, &erased, &risk, || false).is_none());
            let tr = trace_address_conflicts(&grid, fmt, &erased, &risk, || true).unwrap();
            assert_eq!(tr.contradictory_blocks, 1);
            assert_eq!(tr.evidence[last], 1);
            assert_eq!(tr.evidence.iter().filter(|&&x| x > 0).count(), 1);
            erased[last] = 1;
            let tr = trace_address_conflicts(&grid, fmt, &erased, &risk, || true).unwrap();
            assert_eq!(tr.contradictory_blocks, 0);
            if v == Version(1) {
                // Nine symbol errors exceed the ordinary eight-error radius.
                // An independently supplied ordering puts three bad bytes first.
                erased[last] = 0;
                for k in 0..8 {
                    let j = at(k * 8);
                    grid.llr[j] *= -1.;
                    if k < 3 {
                        risk[j] = 255;
                    }
                }
                let tr = trace_address_conflicts(&grid, fmt, &erased, &risk, || true).unwrap();
                assert_eq!(tr.evidence.iter().filter(|&&e| e > 0).count(), 9);
                assert_eq!(tr.evidence[last], 1);
                assert_eq!(tr.evidence[at(1)], -1);
            }
        }
    }

    #[test]
    fn full_erasure_columns_determine_marginals_and_projector() {
        let ver = Version(1);
        let n = ver.matrix_size();
        let coords = zigzag_data_coords(ver);
        // The 17 parity bytes of V1-H are independent when the nine data bytes are fixed.
        for count in [1, 126, 127, 136] {
            let cells = &coords[9 * 8..9 * 8 + count];
            let mut erased = vec![0; n * n];
            for &(r, c) in cells {
                erased[usize::from(r) * n + usize::from(c)] = 1;
            }
            let gains = rank_marginal_module_gain(ver, EcLevel::H, &erased, cells);
            assert_eq!(gains.len(), count);
            assert!(gains
                .iter()
                .all(|g| (g.parity_rank_gain, g.ambiguity_reduction) == (1, 0)));
            let columns: Vec<_> = (0..count).map(|i| (9 + i / 8, 0x80 >> (i % 8))).collect();
            let proj = build_block_quotient_projector(26, 17, &columns, 128);
            assert_eq!(proj.len(), (136 - count).min(128));
            for &(pos, bit) in &columns {
                let mut block = [0; 26];
                block[pos] = bit;
                let mut synd = [0; 68];
                compute_syndromes(&block, 17, &mut synd);
                assert_eq!(project_syndrome_to_key_bits(&synd, 17, &proj, 0), 0);
            }
        }
        let all = vec![1; n * n];
        let gains = rank_marginal_module_gain(ver, EcLevel::H, &all, &coords[..208]);
        assert!(gains
            .iter()
            .all(|g| (g.parity_rank_gain, g.ambiguity_reduction) == (0, 1)));
    }
}
