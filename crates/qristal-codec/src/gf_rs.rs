use alloc::vec;
use alloc::vec::Vec;

const fn build_gf256_tables() -> ([u8; 512], [u8; 256]) {
    let mut exp = [0u8; 512];
    let mut log = [0u8; 256];
    let mut x = 1u16;
    let mut i = 0usize;
    while i < 255 {
        exp[i] = x as u8;
        exp[i + 255] = x as u8;
        log[x as usize] = i as u8;
        x <<= 1;
        if (x & 0x100) != 0 {
            x ^= 0x11D;
        }
        i += 1;
    }
    exp[510] = exp[0];
    exp[511] = exp[1];
    (exp, log)
}

static GF_TABLES: ([u8; 512], [u8; 256]) = build_gf256_tables();

#[inline]
pub fn gf_mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        0
    } else {
        let (exp, log) = &GF_TABLES;
        exp[usize::from(log[usize::from(a)]) + usize::from(log[usize::from(b)])]
    }
}

#[inline]
pub fn gf_div(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        0
    } else {
        let (exp, log) = &GF_TABLES;
        exp[usize::from(log[usize::from(a)]) + 255 - usize::from(log[usize::from(b)])]
    }
}

#[inline]
pub fn gf_exp(power: usize) -> u8 {
    GF_TABLES.0[power % 255]
}

/// Computes `ec_count` Reed-Solomon parity bytes for `data` under generator `prod_{i=0..ec-1} (x - alpha^i)`.
pub fn rs_encode_parity(data: &[u8], ec_count: usize) -> Vec<u8> {
    let mut g = vec![0u8; ec_count + 1];
    g[0] = 1;
    for i in 0..ec_count {
        let r = gf_exp(i);
        for j in (1..=(i + 1)).rev() {
            g[j] ^= gf_mul(g[j - 1], r);
        }
    }
    let mut rem = vec![0u8; ec_count];
    for &byte in data {
        let factor = byte ^ rem[0];
        rem.copy_within(1..ec_count, 0);
        rem[ec_count - 1] = 0;
        if factor != 0 {
            for j in 0..ec_count {
                rem[j] ^= gf_mul(g[j + 1], factor);
            }
        }
    }
    rem
}

// Simultaneous Horner evaluations at the generator roots. These tables
// hold y -> y*alpha^i, so zero remains zero. Grouping independent roots
// avoids a long serial chain of dependent field lookups.
const ROOTS: usize = 32;
const fn build_root_products() -> [[u8; 256]; ROOTS] {
    let (exp, log) = build_gf256_tables();
    let mut t = [[0; 256]; ROOTS];
    let mut i = 0;
    while i < ROOTS {
        let mut y = 1;
        while y < 256 {
            t[i][y] = exp[log[y] as usize + i];
            y += 1;
        }
        i += 1;
    }
    t
}
static ROOT_PRODUCTS: [[u8; 256]; ROOTS] = build_root_products();
pub fn compute_syndromes(block: &[u8], ec_count: usize, out: &mut [u8]) -> bool {
    let mut all_zero = true;
    const GROUP: usize = 16;
    let common = ROOTS.min(ec_count);
    let out = &mut out[..ec_count];
    for (i, chunk) in out[..common].chunks_mut(GROUP).enumerate() {
        let mut y = [0_u8; GROUP];
        let table = &ROOT_PRODUCTS[i * GROUP..(i + 1) * GROUP];
        for &byte in block {
            for j in 0..GROUP {
                y[j] = table[j][y[j] as usize] ^ byte;
            }
        }
        chunk.copy_from_slice(&y[..chunk.len()]);
        all_zero &= chunk.iter().all(|&s| s == 0);
    }
    for (j, slot) in out[common..].iter_mut().enumerate() {
        let root = gf_exp(j + common);
        *slot = block.iter().fold(0, |acc, &byte| gf_mul(acc, root) ^ byte);
        all_zero &= *slot == 0;
    }
    all_zero
}

fn berlekamp_massey(syndromes: &[u8], lambda: &mut [u8; 68]) -> usize {
    let n = syndromes.len();
    let mut c = [0u8; 68];
    let mut b = [0u8; 68];
    c[0] = 1;
    b[0] = 1;
    let mut l = 0usize;
    let mut m = 1usize;
    let mut bb = 1u8;
    // The backup polynomial is a snapshot of c with degree at most
    // the previous linear complexity. Its trailing slots are all zero.
    let mut backup_degree = 0usize;

    for step in 0..n {
        let mut d = syndromes[step];
        for i in 1..=l {
            d ^= gf_mul(c[i], syndromes[step - i]);
        }
        if d == 0 {
            m += 1;
        } else if 2 * l <= step {
            let t = c;
            let coef = gf_div(d, bb);
            for i in 0..(backup_degree + 1).min(68 - m) {
                if b[i] != 0 {
                    c[i + m] ^= gf_mul(coef, b[i]);
                }
            }
            backup_degree = l;
            l = step + 1 - l;
            b = t;
            bb = d;
            m = 1;
        } else {
            let coef = gf_div(d, bb);
            for i in 0..(backup_degree + 1).min(68 - m) {
                if b[i] != 0 {
                    c[i + m] ^= gf_mul(coef, b[i]);
                }
            }
            m += 1;
        }
    }
    *lambda = c;
    l
}

mod packed_roots;
use packed_roots::chien_search;

fn forney_correct_and_verify(
    base_block: &[u8],
    full_syndromes: &[u8],
    ec_count: usize,
    psi: &[u8],
    deg: usize,
    positions: &[usize],
    corrected: &mut [u8],
) -> bool {
    let block_len = base_block.len();
    corrected[..block_len].copy_from_slice(base_block);

    let mut omega = [0u8; 68];
    for i in 0..ec_count {
        let mut acc = 0u8;
        for j in 0..=i.min(deg) {
            acc ^= gf_mul(full_syndromes[i - j], psi[j]);
        }
        omega[i] = acc;
    }

    for &pos in &positions[..deg] {
        let x_inv = if pos == 0 {
            1
        } else {
            gf_exp(255 - (pos % 255))
        };
        let mut num = 0u8;
        let mut x_pow = 1u8;
        for &w in &omega[..ec_count] {
            num ^= gf_mul(w, x_pow);
            x_pow = gf_mul(x_pow, x_inv);
        }
        let mut den = 0u8;
        let x_inv2 = gf_mul(x_inv, x_inv);
        let mut odd_pow = 1u8;
        let mut k = 1usize;
        while k <= deg {
            den ^= gf_mul(psi[k], odd_pow);
            odd_pow = gf_mul(odd_pow, x_inv2);
            k += 2;
        }
        if den == 0 {
            return false;
        }
        let x_k = gf_exp(pos);
        let mag = gf_mul(x_k, gf_div(num, den));
        corrected[block_len - 1 - pos] ^= mag;
    }

    let mut verify_syn = [0u8; 68];
    compute_syndromes(&corrected[..block_len], ec_count, &mut verify_syn)
}

pub(crate) fn try_error_only(
    block: &[u8],
    syndromes: &[u8],
    ec_count: usize,
    corrected: &mut [u8],
) -> bool {
    let max_e = ec_count / 2;
    let mut lambda = [0u8; 68];
    let deg = berlekamp_massey(&syndromes[..ec_count], &mut lambda);
    if deg == 0 || deg > max_e {
        return false;
    }
    let mut positions = [0usize; 68];
    if chien_search(&lambda, deg, block.len(), &mut positions) != deg {
        return false;
    }
    forney_correct_and_verify(
        block, syndromes, ec_count, &lambda, deg, &positions, corrected,
    )
}

pub(crate) fn try_error_and_erasure(
    block: &[u8],
    syndromes: &[u8],
    ec_count: usize,
    erasures_rs_pos: &[usize],
    min_unused: usize,
    corrected: &mut [u8],
) -> bool {
    let s = erasures_rs_pos.len();
    let effective_budget = ec_count.saturating_sub(min_unused);
    if s == 0
        || s > effective_budget
        || ec_count > 68
        || syndromes.len() < ec_count
        || corrected.len() < block.len()
        || block.len() > 255
        || erasures_rs_pos.iter().any(|&i| i >= block.len())
    {
        return false;
    }
    // Degree 68 needs 69 coefficients, including the constant term.
    let mut gamma = [0u8; 69];
    gamma[0] = 1;
    let mut g_deg = 0usize;
    for &pos in erasures_rs_pos {
        let a_p = gf_exp(pos);
        for k in (1..=(g_deg + 1)).rev() {
            gamma[k] ^= gf_mul(gamma[k - 1], a_p);
        }
        g_deg += 1;
    }

    let mut mod_syn = [0u8; 68];
    for i in 0..ec_count {
        let mut acc = 0u8;
        for j in 0..=i.min(g_deg) {
            acc ^= gf_mul(syndromes[i - j], gamma[j]);
        }
        mod_syn[i] = acc;
    }

    let mut err_lambda = [0u8; 68];
    err_lambda[0] = 1;
    let mut e_deg = 0usize;
    let mut err_positions = [0usize; 68];
    if s < ec_count {
        let tail = &mod_syn[s..ec_count];
        if tail.iter().any(|&v| v != 0) {
            e_deg = berlekamp_massey(tail, &mut err_lambda);
            if 2 * e_deg + s > effective_budget {
                return false;
            }
            if chien_search(&err_lambda, e_deg, block.len(), &mut err_positions) != e_deg {
                return false;
            }
            for &ep in &err_positions[..e_deg] {
                if erasures_rs_pos.contains(&ep) {
                    return false;
                }
            }
        }
    }

    let mut psi = [0u8; 69];
    let total_deg = e_deg + g_deg;
    for i in 0..=e_deg {
        for j in 0..=g_deg {
            psi[i + j] ^= gf_mul(err_lambda[i], gamma[j]);
        }
    }
    let mut all_pos = [0usize; 68];
    all_pos[..s].copy_from_slice(erasures_rs_pos);
    all_pos[s..(s + e_deg)].copy_from_slice(&err_positions[..e_deg]);

    forney_correct_and_verify(
        block, syndromes, ec_count, &psi, total_deg, &all_pos, corrected,
    )
}

#[allow(clippy::too_many_arguments)]
fn try_binary_image_osd2_inner(
    block: &[u8],
    ec_count: usize,
    asc_order: &[usize],
    abs_perm: &[f32],
    hard_perm: &[u8],
    info: &crate::syndrome::ordered::OrderedBasis,
    med_abs: f32,
    holdout_rv_bits: usize,
    ledger: Option<&qristal_hal::VerificationLedger>,
    corrected: &mut [u8],
) -> bool {
    let crate::syndrome::ordered::OrderedBasis {
        pivots: pivot_cols,
        mismatch: mismatch_mask,
        weak: mrb_weak,
        flips: col_piv_masks,
    } = info;
    let block_len = block.len();
    let m_rows = ec_count * 8;
    let piv_words = m_rows.div_ceil(64);
    let max_bit_flips = ec_count * 2 + 2;
    let pair_cap = if ledger.is_some() && ec_count < 10 && holdout_rv_bits == 0 {
        mrb_weak.len().min(12)
    } else {
        mrb_weak.len().min(28)
    };
    let osd_trials = (1 + mrb_weak.len() + pair_cap * pair_cap.saturating_sub(1) / 2) as u64;
    if let Some(led) = ledger {
        let osd_touched_rv = ((m_rows * 27) / 100).max(38);
        if led
            .try_admit_trials(holdout_rv_bits, osd_touched_rv, osd_trials)
            .is_none()
        {
            return false;
        }
    }

    let mut best_cost = 0.0_f32;
    let mut best_flips = 0usize;
    let mut best_mrb_pair: (Option<usize>, Option<usize>) = (None, None);
    for r in 0..m_rows {
        let pcol = pivot_cols[r];
        if (mismatch_mask[r >> 6] >> (r & 63)) & 1 != 0 {
            best_cost += abs_perm[pcol];
            best_flips += 1;
        }
    }

    for (idx1, &q_col) in mrb_weak.iter().enumerate() {
        if abs_perm[q_col] >= best_cost {
            break;
        }
        let m1 = &col_piv_masks[idx1];
        let mut cost = abs_perm[q_col];
        let mut flips = 1usize;
        for w in 0..piv_words {
            let mut diff = mismatch_mask[w] ^ m1[w];
            flips += diff.count_ones() as usize;
            while diff != 0 {
                let tz = diff.trailing_zeros() as usize;
                let r = (w << 6) + tz;
                cost += abs_perm[pivot_cols[r]];
                diff &= diff - 1;
            }
            if cost >= best_cost {
                break;
            }
        }
        if cost < best_cost {
            best_cost = cost;
            best_flips = flips;
            best_mrb_pair = (Some(idx1), None);
        }
    }

    for i in 0..pair_cap {
        let c1 = mrb_weak[i];
        let base_c1 = abs_perm[c1];
        if base_c1 >= best_cost {
            break;
        }
        let m1 = &col_piv_masks[i];
        for j in (i + 1)..pair_cap {
            let c2 = mrb_weak[j];
            let pair_base = base_c1 + abs_perm[c2];
            if pair_base >= best_cost {
                break;
            }
            let m2 = &col_piv_masks[j];
            let mut pop = 2usize;
            for w in 0..piv_words {
                pop += (mismatch_mask[w] ^ m1[w] ^ m2[w]).count_ones() as usize;
            }
            if pop > max_bit_flips {
                continue;
            }
            let mut cost = pair_base;
            for w in 0..piv_words {
                let mut diff = mismatch_mask[w] ^ m1[w] ^ m2[w];
                while diff != 0 {
                    let tz = diff.trailing_zeros() as usize;
                    let r = (w << 6) + tz;
                    cost += abs_perm[pivot_cols[r]];
                    diff &= diff - 1;
                }
                if cost >= best_cost {
                    break;
                }
            }
            if cost < best_cost {
                best_cost = cost;
                best_flips = pop;
                best_mrb_pair = (Some(i), Some(j));
            }
        }
    }

    if best_flips == 0 || best_flips > max_bit_flips {
        return false;
    }
    let avg_flip_llr = best_cost / (best_flips as f32);
    if avg_flip_llr > med_abs * 0.70 {
        return false;
    }

    let mut final_perm = hard_perm.to_vec();
    let mut correction = *mismatch_mask;
    for idx in [best_mrb_pair.0, best_mrb_pair.1].into_iter().flatten() {
        final_perm[mrb_weak[idx]] ^= 1;
        for (w, x) in correction.iter_mut().zip(col_piv_masks[idx]) {
            *w ^= x;
        }
    }
    for (r, &p) in pivot_cols.iter().enumerate() {
        final_perm[p] ^= ((correction[r >> 6] >> (r & 63)) & 1) as u8;
    }

    corrected[..block_len].fill(0);
    for (col, &bit_val) in final_perm.iter().enumerate() {
        if bit_val != 0 {
            let orig_b = asc_order[col];
            corrected[orig_b >> 3] |= 1u8 << (7 - (orig_b & 7));
        }
    }

    let byte_dist = block
        .iter()
        .zip(corrected[..block_len].iter())
        .filter(|&(a, b)| a != b)
        .count();
    if byte_dist > (ec_count * 7) / 4 {
        return false;
    }

    let mut verify_syn = [0u8; 68];
    compute_syndromes(&corrected[..block_len], ec_count, &mut verify_syn)
}

/// Ledger-accounted Binary-Image OSD-2 block decoder charging exact `1 + K_1 + C(K_2, 2)` candidate trials.
pub fn try_binary_image_osd2_with_ledger(
    block: &[u8],
    ec_count: usize,
    bit_llrs: &[f32],
    holdout_rv_bits: usize,
    ledger: Option<&qristal_hal::VerificationLedger>,
    corrected: &mut [u8],
) -> bool {
    let block_len = block.len();
    let n_bits = block_len * 8;
    let m_rows = ec_count * 8;
    if !(7..=34).contains(&ec_count)
        || block_len > 140
        || corrected.len() < block_len
        || n_bits <= m_rows
        || bit_llrs.len() < n_bits
        || m_rows > 272
    {
        return false;
    }

    let mut weak_bytes = 0usize;
    for sym in 0..block_len {
        let base = sym * 8;
        let mut min_b = f32::INFINITY;
        for b in 0..8 {
            min_b = min_b.min(bit_llrs[base + b].abs());
        }
        if min_b < 5.5 {
            weak_bytes += 1;
        }
    }
    if weak_bytes > ec_count * 2 + 8 {
        return false;
    }

    let mut asc_order: Vec<usize> = (0..n_bits).collect();
    asc_order.sort_by(|&a, &b| bit_llrs[a].abs().total_cmp(&bit_llrs[b].abs()));

    let med_abs = bit_llrs[asc_order[n_bits / 2]].abs();
    if med_abs < 0.35 {
        return false;
    }

    let mut abs_perm = vec![0.0_f32; n_bits];
    let mut hard_perm = vec![0u8; n_bits];
    for (col, &orig_b) in asc_order.iter().enumerate() {
        let l = bit_llrs[orig_b];
        abs_perm[col] = l.abs();
        hard_perm[col] = u8::from(l < 0.0);
    }

    let Some(info) = crate::syndrome::ordered::factor(ec_count, bit_llrs, &asc_order) else {
        return false;
    };
    try_binary_image_osd2_inner(
        block,
        ec_count,
        &asc_order,
        &abs_perm,
        &hard_perm,
        &info,
        med_abs,
        holdout_rv_bits,
        ledger,
        corrected,
    )
}

/// Zero-ledger-burn `O(n_bits)` algebraic feasibility pre-gate evaluated across ALL Stage-A failed
/// blocks BEFORE spending a single Q48 unit in `VerificationLedger`.
pub fn is_block_adaptive_rescue_feasible(
    block_len: usize,
    ec_count: usize,
    bit_llrs: &[f32],
    allow_osd: bool,
    use_2d_psf: bool,
) -> bool {
    let n_bits = block_len * 8;
    let m_rows = ec_count * 8;
    if block_len == 0 || ec_count == 0 || ec_count >= block_len || bit_llrs.len() < n_bits {
        return false;
    }

    // 1. Walsh-Quotient 2D PSF feasibility
    if use_2d_psf && (7..=30).contains(&ec_count) && block_len <= 255 && n_bits > m_rows + 8 {
        return true;
    }

    // 2. Binary Nullspace feasibility (matches exact structural thresholds without GF(2) RREF or ledger burn)
    if (10..=68).contains(&ec_count) && block_len <= 255 {
        let max_u = m_rows
            .saturating_sub(crate::binary_nullspace::MIN_BLOCK_CODIMENSION_BITS)
            .min(126)
            .min(n_bits);
        let min_u = (ec_count / 2 + 1).min(max_u);
        if max_u >= min_u && min_u > 0 {
            let mut weak_cnt = 0usize;
            let mut strong_cnt = 0usize;
            for &l in &bit_llrs[..n_bits] {
                let a = l.abs();
                if a <= 0.85 {
                    weak_cnt += 1;
                } else if a >= 1.5 {
                    strong_cnt += 1;
                }
            }
            if weak_cnt >= min_u && strong_cnt >= n_bits / 2 {
                return true;
            }
        }
    }

    // 3. Binary-Image OSD-2 feasibility
    if allow_osd
        && (7..=34).contains(&ec_count)
        && block_len <= 140
        && n_bits > m_rows
        && m_rows <= 272
    {
        let mut weak_bytes = 0usize;
        let mut above_med = 0usize;
        for sym in 0..block_len {
            let base = sym * 8;
            let mut min_b = f32::INFINITY;
            for b in 0..8 {
                let a = bit_llrs[base + b].abs();
                min_b = min_b.min(a);
                if a >= 0.35 {
                    above_med += 1;
                }
            }
            if min_b < 5.5 {
                weak_bytes += 1;
            }
        }
        if weak_bytes <= ec_count * 2 + 8 && above_med >= n_bits / 2 {
            return true;
        }
    }

    false
}

#[derive(Clone, Debug)]
pub struct RsBlockOutcome {
    pub corrected: Vec<u8>,
    pub errors_fixed: usize,
    pub method: &'static str,
}

/// Unified 5-stage Soft-Decision Reed-Solomon Block Decoder:
/// `ZeroSyndrome -> BerlekampMassey -> ErasureForney -> ForneyGMD -> GrayChaseII -> BinaryImageOSD2`.
pub fn decode_rs_block_soft(
    block: &[u8],
    ec_count: usize,
    erasures: &[u8],
    reliabilities: &[f32],
    weak_masks: &[u8],
    bit_llrs: &[f32],
    allow_osd: bool,
) -> Option<RsBlockOutcome> {
    decode_rs_block_soft_with_ledger(
        block,
        ec_count,
        erasures,
        reliabilities,
        weak_masks,
        bit_llrs,
        allow_osd,
        None,
    )
}

pub fn decode_rs_block_soft_with_ledger(
    block: &[u8],
    ec_count: usize,
    erasures: &[u8],
    reliabilities: &[f32],
    weak_masks: &[u8],
    bit_llrs: &[f32],
    allow_osd: bool,
    ledger: Option<&qristal_hal::VerificationLedger>,
) -> Option<RsBlockOutcome> {
    decode_rs_block_bounded_distance(
        block,
        ec_count,
        erasures,
        reliabilities,
        weak_masks,
        bit_llrs,
        allow_osd,
    )
    .or_else(|| decode_rs_block_adaptive_rescue(block, ec_count, bit_llrs, allow_osd, ledger))
}

/// Phase A of Two-Phase Multi-Block GICT Decoding:
/// Runs strictly deterministic bounded-distance & erasure stages (`zero-syndrome`, `berlekamp-massey`,
/// `erasure-forney`, `GMD`, `chase-ii`, `hybrid-chase-erasure`) with ZERO adaptive GF(2) nullspace
/// construction and ZERO `VerificationLedger` probability mass consumption.
pub fn decode_rs_block_bounded_distance(
    block: &[u8],
    ec_count: usize,
    erasures: &[u8],
    reliabilities: &[f32],
    weak_masks: &[u8],
    _bit_llrs: &[f32],
    allow_osd: bool,
) -> Option<RsBlockOutcome> {
    let block_len = block.len();
    if block_len == 0 || ec_count == 0 || ec_count >= block_len || block_len > 255 || ec_count > 68
    {
        return None;
    }

    let mut base_syn = [0u8; 68];
    if compute_syndromes(block, ec_count, &mut base_syn) {
        return Some(RsBlockOutcome {
            corrected: block.to_vec(),
            errors_fixed: 0,
            method: "zero-syndrome",
        });
    }

    let mut corrected = vec![0u8; block_len];
    let count_diff =
        |a: &[u8], b: &[u8]| -> usize { a.iter().zip(b.iter()).filter(|&(x, y)| x != y).count() };

    if try_error_only(block, &base_syn, ec_count, &mut corrected) {
        let fixed = count_diff(block, &corrected);
        return Some(RsBlockOutcome {
            corrected,
            errors_fixed: fixed,
            method: "berlekamp-massey",
        });
    }

    let mut exp_erasures: Vec<usize> = Vec::new();
    if erasures.len() >= block_len {
        for (idx, &flag) in erasures[..block_len].iter().enumerate() {
            if flag != 0 {
                exp_erasures.push(block_len - 1 - idx);
            }
        }
    }
    let exp_min_unused = if ec_count >= 4 { 2 } else { 1 };
    if !exp_erasures.is_empty()
        && exp_erasures.len() + exp_min_unused <= ec_count
        && try_error_and_erasure(
            block,
            &base_syn,
            ec_count,
            &exp_erasures,
            exp_min_unused,
            &mut corrected,
        )
    {
        let fixed = count_diff(block, &corrected);
        return Some(RsBlockOutcome {
            corrected,
            errors_fixed: fixed,
            method: "erasure-forney",
        });
    }

    let mut order: Vec<usize> = (0..block_len).collect();
    let mut min_rel = 1.0f32;
    if reliabilities.len() >= block_len {
        order.sort_by(|&a, &b| reliabilities[a].total_cmp(&reliabilities[b]));
        min_rel = reliabilities[order[0]];
    }

    let gmd_min_unused = if ec_count >= 8 { 4 } else { 2 };
    if ec_count >= 6 && min_rel < 0.72 {
        let max_s_full = ec_count.saturating_sub(gmd_min_unused).min(block_len);
        let max_s = if allow_osd {
            max_s_full
        } else {
            max_s_full.min(4)
        };
        let mut s = 2usize;
        while s <= max_s {
            if reliabilities.len() >= block_len && reliabilities[order[s - 1]] >= 0.85 {
                break;
            }
            let er_pos: Vec<usize> = order[..s].iter().map(|&idx| block_len - 1 - idx).collect();
            if try_error_and_erasure(
                block,
                &base_syn,
                ec_count,
                &er_pos,
                gmd_min_unused,
                &mut corrected,
            ) {
                let fixed = count_diff(block, &corrected);
                return Some(RsBlockOutcome {
                    corrected,
                    errors_fixed: fixed,
                    method: "forney-gmd",
                });
            }
            s += 2;
        }
    }

    if ec_count >= 8 && min_rel < 0.65 && weak_masks.len() >= block_len {
        let max_p = if allow_osd {
            if ec_count >= 16 {
                8usize
            } else {
                6usize
            }
        } else {
            5usize
        };
        let mut flip_sites: Vec<(usize, u8)> = Vec::with_capacity(max_p);
        for &sym_idx in &order {
            if reliabilities.len() >= block_len && reliabilities[sym_idx] >= 0.75 {
                break;
            }
            if erasures.len() >= block_len && erasures[sym_idx] != 0 {
                continue;
            }
            let mask = weak_masks[sym_idx];
            if mask == 0 {
                continue;
            }
            for bit in 0..8 {
                if (mask & (1 << bit)) != 0 {
                    flip_sites.push((sym_idx, 1u8 << bit));
                    if flip_sites.len() >= max_p {
                        break;
                    }
                }
            }
            if flip_sites.len() >= max_p {
                break;
            }
        }

        let p = flip_sites.len();
        if p > 0 {
            let mut delta_syn = [[0u8; 68]; 10];
            for (k, &(sym_idx, bit_mask)) in flip_sites.iter().enumerate() {
                let rs_pos = block_len - 1 - sym_idx;
                for j in 0..ec_count {
                    delta_syn[k][j] = gf_mul(bit_mask, gf_exp(j * rs_pos));
                }
            }

            let mut trial_block = block.to_vec();
            let mut cur_syn = base_syn;
            let mut prev_gray = 0usize;
            let max_total_dist = (ec_count / 2) + 2;

            for step in 1..(1usize << p) {
                let gray = step ^ (step >> 1);
                let diff_bit = (gray ^ prev_gray).trailing_zeros() as usize;
                prev_gray = gray;

                let (sym_idx, bit_mask) = flip_sites[diff_bit];
                trial_block[sym_idx] ^= bit_mask;
                let d_row = &delta_syn[diff_bit];
                let mut all_zero = true;
                for j in 0..ec_count {
                    cur_syn[j] ^= d_row[j];
                    if cur_syn[j] != 0 {
                        all_zero = false;
                    }
                }
                if all_zero {
                    let dist = count_diff(block, &trial_block);
                    if dist <= max_total_dist {
                        return Some(RsBlockOutcome {
                            corrected: trial_block,
                            errors_fixed: dist,
                            method: "chase-ii",
                        });
                    }
                }
                if try_error_only(&trial_block, &cur_syn, ec_count, &mut corrected) {
                    let dist = count_diff(block, &corrected);
                    if dist <= max_total_dist {
                        return Some(RsBlockOutcome {
                            corrected,
                            errors_fixed: dist,
                            method: "chase-ii",
                        });
                    }
                }
            }

            if !exp_erasures.is_empty() && exp_erasures.len() <= 4 && ec_count >= 12 {
                let p_hyb = p.min(5);
                trial_block.copy_from_slice(block);
                cur_syn = base_syn;
                prev_gray = 0;
                for step in 1..(1usize << p_hyb) {
                    let gray = step ^ (step >> 1);
                    let diff_bit = (gray ^ prev_gray).trailing_zeros() as usize;
                    prev_gray = gray;
                    let (sym_idx, bit_mask) = flip_sites[diff_bit];
                    trial_block[sym_idx] ^= bit_mask;
                    let d_row = &delta_syn[diff_bit];
                    for j in 0..ec_count {
                        cur_syn[j] ^= d_row[j];
                    }
                    if try_error_and_erasure(
                        &trial_block,
                        &cur_syn,
                        ec_count,
                        &exp_erasures,
                        gmd_min_unused,
                        &mut corrected,
                    ) {
                        let fixed = count_diff(block, &corrected);
                        return Some(RsBlockOutcome {
                            corrected,
                            errors_fixed: fixed,
                            method: "hybrid-chase-erasure",
                        });
                    }
                }
            }
        }
    }

    None
}

/// Phase B of Two-Phase Multi-Block GICT Decoding:
/// Invokes adaptive GF(2) bit-level nullspace and ledger-accounted `OSD-2` recovery ONLY after
/// Stage A has verified algebraic feasibility across ALL blocks (`0` premature ledger burn!).
pub fn decode_rs_block_adaptive_rescue(
    block: &[u8],
    ec_count: usize,
    bit_llrs: &[f32],
    allow_osd: bool,
    ledger: Option<&qristal_hal::VerificationLedger>,
) -> Option<RsBlockOutcome> {
    decode_rs_block_adaptive_rescue_with_holdout(block, ec_count, bit_llrs, allow_osd, 0, ledger)
}

pub fn decode_rs_block_adaptive_rescue_with_holdout(
    block: &[u8],
    ec_count: usize,
    bit_llrs: &[f32],
    allow_osd: bool,
    holdout_rv_bits: usize,
    ledger: Option<&qristal_hal::VerificationLedger>,
) -> Option<RsBlockOutcome> {
    let block_len = block.len();
    if block_len == 0 || ec_count == 0 || ec_count >= block_len || block_len > 255 || ec_count > 68
    {
        return None;
    }
    let mut corrected = vec![0u8; block_len];
    let count_diff =
        |a: &[u8], b: &[u8]| -> usize { a.iter().zip(b.iter()).filter(|&(x, y)| x != y).count() };

    if bit_llrs.len() >= block_len * 8
        && crate::binary_nullspace::try_rs_binary_nullspace_block_with_holdout(
            block,
            ec_count,
            &bit_llrs[..block_len * 8],
            holdout_rv_bits,
            ledger,
            &mut corrected,
        )
    {
        let fixed = count_diff(block, &corrected);
        return Some(RsBlockOutcome {
            corrected,
            errors_fixed: fixed,
            method: "binary-nullspace",
        });
    }

    if allow_osd
        && bit_llrs.len() >= block_len * 8
        && try_binary_image_osd2_with_ledger(
            block,
            ec_count,
            &bit_llrs[..block_len * 8],
            holdout_rv_bits,
            ledger,
            &mut corrected,
        )
    {
        let fixed = count_diff(block, &corrected);
        return Some(RsBlockOutcome {
            corrected,
            errors_fixed: fixed,
            method: "binary-osd2",
        });
    }

    None
}

#[cfg(test)]
mod algebraic_radius {
    use super::*;
    #[test]
    fn mixed_and_full_erasure_radius_includes_maximum_degree() {
        for (n, ec) in [(26, 7), (44, 16), (134, 30), (255, 68)] {
            let mut original: Vec<u8> = (0..n - ec).map(|i| (i * 193 + 9) as u8).collect();
            original.extend(rs_encode_parity(&original, ec));
            for s in 1..=ec {
                let mut rx = original.clone();
                let positions: Vec<usize> = (0..s).map(|i| n - 1 - i).collect();
                for (i, v) in rx.iter_mut().take(s + (ec - s) / 2).enumerate() {
                    *v ^= (i + 1) as u8;
                }
                let mut syn = [0; 68];
                assert!(!compute_syndromes(&rx, ec, &mut syn));
                let mut out = vec![0; n];
                assert!(
                    try_error_and_erasure(&rx, &syn, ec, &positions, 0, &mut out),
                    "ec={ec} s={s}"
                );
                assert_eq!(out, original);
            }
        }
    }
}

#[cfg(test)]
mod polynomial_equivalence {
    use super::*;

    // The untrimmed recurrence, with room even for the degree-68
    // discrepancy that can occur for an uncorrectable syndrome.
    fn full_bm(s: &[u8]) -> (usize, [u8; 69]) {
        let mut poly = [0u8; 69];
        poly[0] = 1;
        let mut prior = poly;
        let (mut l, mut previous, mut gap) = (0, 1, 1);
        for step in 0..s.len() {
            let d = (0..=l).fold(0, |acc, i| acc ^ gf_mul(poly[i], s[step - i]));
            if d != 0 {
                let old = poly;
                for (dst, coef) in poly[gap..].iter_mut().zip(prior) {
                    *dst ^= gf_mul(gf_div(d, previous), coef);
                }
                if 2 * l <= step {
                    prior = old;
                    l = step + 1 - l;
                    previous = d;
                    gap = 0;
                }
            }
            gap += 1;
        }
        (l, poly)
    }
    #[test]
    fn bounded_backup_matches_full_recurrence() {
        let mut seed = 0x5caa33d6u32;
        for n in 1..=68 {
            for first in 0..=n {
                let mut s = [0u8; 68];
                for v in &mut s[first..n] {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *v = (seed >> 24) as u8;
                }
                let mut lambda = [0; 68];
                let (degree, full) = full_bm(&s[..n]);
                assert_eq!(berlekamp_massey(&s[..n], &mut lambda), degree);
                assert_eq!(&lambda[..], &full[..68]);
            }
        }
    }
    #[test]
    fn simultaneous_horner_including_non_qr_lengths() {
        let bytes: Vec<u8> = (0..255u16).map(|x| x.wrapping_mul(119) as u8).collect();
        for n in [0, 1, 26, 77, 153, 255] {
            for ec in 0..=68 {
                let mut y = [0x53; 69];
                let zero = compute_syndromes(&bytes[..n], ec, &mut y);
                assert_eq!(zero, y[..ec].iter().all(|&v| v == 0));
                assert_eq!(y[ec], 0x53);
                for (i, &v) in y[..ec].iter().enumerate() {
                    assert_eq!(
                        v,
                        bytes[..n]
                            .iter()
                            .rev()
                            .enumerate()
                            .fold(0, |s, (j, &b)| s ^ gf_mul(b, gf_exp(i * j)))
                    );
                }
            }
        }
    }
}
