//! Unified GASI Algebraic–Topological–Spectral Nullspace Kernel (`binary_nullspace.rs`).
//!
//! Pure `#![no_std] + alloc` implementation unifying three mathematical pillars into one solver:
//! 1. **Block-Diagonal Schur Quotient Elimination (`BlockSchurQuotientSolver`)**:
//!    Exploits the block-diagonal structure of Reed-Solomon parity `H = diag(H_1, ..., H_B)` and
//!    erasure unknowns `E = diag(E_1, ..., E_B)` to eliminate `[E_b | G_b]` in Quotient-First order
//!    locally per RS block (`m_b <= 240`) and fold quotient rows `\pi_b(G_b z) = \pi_b(s_b)` into a
//!    stack-allocated `[u64; 32]` global RREF basis across **all `1..=81` blocks (`V1..V40`)** with
//!    **zero row truncation**, exact Parity Information Conservation `m = r_e + r_g + r_v`, and exact
//!    `ker(\pi G_joint)` unobservable-basin identification.
//! 2. **4-Lane Sparse SIMD128 Walsh–Quotient Optical Inference (`try_rs_walsh_quotient_optical_block`)**:
//!    Bridges `GF(2)` RS affine nullspaces (`k <= 8..10`, up to `1,024` valid RS codewords) with continuous
//!    2D PSF camera forward operators `A = [A_F | A_V]` and 3D illumination Quotient projection `P_B^\perp`
//!    in a single `f32x4` SIMD128 Fast Walsh–Hadamard Transform (`[E_sparse, g_DC, g_gradX, g_gradY]`),
//!    preserving `5x5` PSF stencil sparsity (`zero` dense projection fill-in) and certifying uniqueness
//!    via Dual-Observability energy margin `\hat{\delta}_{dual}^2 = E_Q(z_{(2)}) - E_Q(z_{(1)})`.
//! 3. **Frame-Wide Fixed-Point Boole Union-Bound Ledger (`qristal_hal::VerificationLedger`)**:
//!    Accounts for cumulative false-positive probability mass across all attempted trials per frame
//!    with zero independence assumption across correlated single-frame channels and an explicit
//!    `4`-bit adaptive `|LLR|` column-selection deduction (zero deduction on untouched holdout blocks).

use alloc::vec;
use alloc::vec::Vec;

use qristal_hal::{fwht_f32_inplace, fwht_f32x4_inplace, VerificationLedger};
use qristal_trace::RsBlockTrace;

use crate::decode::{
    decode_soft_grid_with_context, extract_soft_version_info, parse_iso18004_bitstream,
    rank_soft_format_candidates, DecodedQrPayload, SoftGrid,
};
use crate::gf_rs::{compute_syndromes, gf_exp, gf_mul};
use crate::tables::{
    fixed_function_bit, is_function_module, mask_bit, zigzag_data_coords, BlockLayout, EcLevel,
    Version,
};

/// Minimum raw binary parity equations (`m_rows - rank(E_b)`) required for single-block bit-level
/// nullspace recovery (`32 - 4 = 28` effective bits after adaptive selection deduction).
pub const MIN_BLOCK_CODIMENSION_BITS: usize = 32;

/// Minimum raw binary parity equations (`m_total - (r_e + r_g)`) required for coupled multi-block
/// disjoint-basin phase-slip recovery.
pub const MIN_COUPLED_CODIMENSION_BITS: usize = 40;

/// Legacy compatibility constant (`BlockSchurQuotientSolver` now couples all `1..=81` blocks
/// via a `256`-byte `[u64; 32]` global quotient basis without truncating at `1,024` rows).
pub const MAX_COUPLED_PARITY_ROWS: usize = 1_024;

/// Exact Parity Information Conservation Identity (`m = r_e + r_g + r_v`) over `GF(2)^m`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParityBudgetDecomposition {
    /// Total binary Reed-Solomon parity equations `m = 8 * \sum_{b=1}^B ec_b`.
    pub total_parity_bits: usize,
    /// Independent rank consumed by erasure / seam bit recovery `r_e = \sum_{b=1}^B rank(E_b)`.
    pub erasure_rank_bits: usize,
    /// Additional rank consumed by spatial phase-basin switches in quotient space `r_g = rank(\pi G_joint)`.
    pub geometric_rank_bits: usize,
    /// Remaining independent parity check equations `r_v = m - (r_e + r_g)`.
    pub verification_bits: usize,
    /// Bitmask of active spatial basins lying in `ker(\pi G_joint)` (algebraically confounded with erasures).
    pub unobservable_basin_mask: u32,
}

/// Explicit algebraic, topological & optical GICT/GASI verification certificate for a recovered QR payload.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecoveryCertificate {
    pub codimension_bits: usize,
    pub nullity: usize,
    /// Dimension of `K_gauge` (witness-confined spatial freedom leaving the RS codeword 100% invariant; Lean 4 Theorem 1B).
    pub benign_gauge_nullity: usize,
    /// Dimension of `K_alias` (non-witness spatial freedom capable of aliasing distinct RS codewords).
    pub aliasing_nullity: usize,
    /// Count of RS blocks satisfying the MDS Spatial Witness condition `|\sigma_b(S_b(A) \cup U_b)| <= r_b` (Lean 4 Theorem 1).
    pub witness_block_count: u8,
    /// Spatial rank gain `rank(T_J)` contributed by the physical Topological Geometry Code `C_T = ker T` (Lean 4 Theorem 3).
    pub topological_rank_gain: u8,
    /// Multi-block punctured Geometric Syndrome Distance lower bound `d_G` in RS symbols (Lean 4 Theorem 5).
    pub geometric_distance_lb: u16,
    /// Conservative base-2 log upper bound on cumulative frame-level RS false-positive probability (`<= -24`).
    pub union_bound_log2_fpr: i32,
    /// Fraction of confident observed modules (`|LLR| >= 2.0`) matching the re-synthesized codeword bits.
    pub optical_anchor_agreement: f32,
    /// Exact Parity Information Conservation breakdown `m = r_e + r_g + r_v`.
    pub parity_budget: ParityBudgetDecomposition,
    /// Squared Quotient-Optical separation `E_Q(z_(2)) - E_Q(z_(1))` (`0.0` when `nullity == 0` or 1D LLR).
    pub dual_observability_margin_sq: f32,
    /// Exact L2 Quotient-Optical perturbation stability radius `\rho_{cert} = min_{z != z*} (E_Q(z) - E_Q(z*)) / (2 d_Q(z, z*))`.
    pub optical_stability_radius: f32,
    /// Effective codeword-level topological rank gain `g = rank(T|_K) - rank(T|_G)`.
    pub topological_codeword_gain: u8,
    /// Fault-tolerant topological separation distance `d = min_{h in K, Fh != 0} wt(T h)` (`2e + s < d`).
    pub topological_separation_distance: u8,
}

/// Stack-allocated physical `F_2^R` Topological Geometry Code (`C_T = ker T`, `T z = b`)
/// extracted from `SurfaceFieldSolver` Geman-McClure & Discrete Hodge lattice invariants (`0 B` heap).
///
/// Because the binary spatial switch vector `z \in \mathbb{F}_2^R` is a **0-cochain** (basin potential
/// `\Delta p_j = z_j \delta`), smooth intra-facet continuity is expressed via its 1-cochain coboundary
/// `(d_0 z)(a, b) = z_a \oplus z_b = 0` (`Rule T2`), whose triangle curl `d_1(d_0 z) \equiv 0` vanishes
/// identically for every `z` (Lean 4 Theorem 8 `zero_cochain_triangle_coboundary`). Heuristic `Rule T1`
/// Dirichlet anchor pins (`z_j = 0`) and `Rule T2` coboundary couplings are evaluated in Tier 1 with
/// mandatory end-to-end Tier-2 unpinned fallback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopologicalConstraintSet {
    /// Rule T1: Heuristic bitmask of spatial basins `j < 32` Dirichlet-pinned to `z_j = 0` by smooth
    /// connection to verified finder/alignment anchors (`|\Delta \phi_j| <= 0.16` mod).
    pub anchor_pinned_mask: u32,
    /// Rule T2 (and general affine tests): Packed `F_2` parity equations over raw basin indices `0..32`
    /// (bits `0..32` = LHS basin coefficients, bit `32` = RHS bit `b_l`).
    pub equations: [u64; 16],
    pub len: u8,
}

impl Default for TopologicalConstraintSet {
    fn default() -> Self {
        Self::empty()
    }
}

impl TopologicalConstraintSet {
    pub const RHS_RAW_BIT: u64 = 1u64 << 32;

    #[inline]
    pub const fn empty() -> Self {
        Self {
            anchor_pinned_mask: 0,
            equations: [0u64; 16],
            len: 0,
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.anchor_pinned_mask == 0 && self.len == 0
    }

    /// Rule T1: Heuristic Dirichlet prior pinning spatial basin `basin_idx` (`< 32`) to `z_{basin_idx} = 0`.
    #[inline]
    pub fn pin_zero(&mut self, basin_idx: usize) {
        if basin_idx < 32 {
            self.anchor_pinned_mask |= 1u32 << basin_idx;
        }
    }

    /// Rule T2: Enforces 0-cochain coboundary smooth continuity `(d_0 z)(b1, b2) = z_{b1} \oplus z_{b2} = 0`.
    #[inline]
    pub fn couple_equal(&mut self, b1: usize, b2: usize) {
        if b1 < 32 && b2 < 32 && b1 != b2 && (self.len as usize) < self.equations.len() {
            let eq = (1u64 << b1) | (1u64 << b2);
            if !self.equations[..(self.len as usize)].contains(&eq) {
                self.equations[self.len as usize] = eq;
                self.len += 1;
            }
        }
    }

    /// Pushes a raw packed equation (`bits 0..32` = LHS coefficients, `bit 32` = RHS).
    #[inline]
    pub fn push_raw_equation(&mut self, lhs_mask: u32, rhs: bool) {
        if lhs_mask != 0 && (self.len as usize) < self.equations.len() {
            let eq = u64::from(lhs_mask) | if rhs { Self::RHS_RAW_BIT } else { 0 };
            if !self.equations[..(self.len as usize)].contains(&eq) {
                self.equations[self.len as usize] = eq;
                self.len += 1;
            }
        }
    }
}

/// Unified pose-local algebraic–topological–optical observation context passed from `qristal-vision` to `qristal-codec`.
#[derive(Clone, Copy)]
pub struct ModuleOpticalContext<'a> {
    pub base_grid: &'a SoftGrid,
    /// Optional normalized rectified camera reflectance `y[r * size + c]` (`+1.0` = white, `-1.0` = dark)
    /// populated when sub-Nyquist (`ppm < 2.35`) or 2D optical blur (`sigma >= 0.60 mod`) is active.
    pub observed_reflectance: Option<&'a [f32]>,
    /// Optional pose-local `5x5` (`[-2..=2] x [-2..=2]`) optical PSF stencil `A` (`sum = 1.0`).
    pub psf_5x5: Option<&'a [f32; 25]>,
    /// Optional frame-scoped fixed-point Boole Union-Bound verification ledger.
    pub ledger: Option<&'a VerificationLedger>,
    /// Physical `F_2^R` Topological Geometry Code (`C_T = ker T`, `T z = b`) from `SurfaceFieldSolver`.
    pub topo_constraints: TopologicalConstraintSet,
    /// When `true`, skips adaptive Phase B GF(2) nullspace construction on intermediate geometry sweeps.
    pub bounded_distance_only: bool,
}

impl<'a> ModuleOpticalContext<'a> {
    #[inline]
    pub const fn plain(base_grid: &'a SoftGrid) -> Self {
        Self {
            base_grid,
            observed_reflectance: None,
            psf_5x5: None,
            ledger: None,
            topo_constraints: TopologicalConstraintSet::empty(),
            bounded_distance_only: false,
        }
    }

    #[inline]
    pub const fn with_ledger(
        base_grid: &'a SoftGrid,
        ledger: Option<&'a VerificationLedger>,
    ) -> Self {
        Self {
            base_grid,
            observed_reflectance: None,
            psf_5x5: None,
            ledger,
            topo_constraints: TopologicalConstraintSet::empty(),
            bounded_distance_only: false,
        }
    }

    #[inline]
    pub const fn with_optical(
        base_grid: &'a SoftGrid,
        observed_reflectance: Option<&'a [f32]>,
        psf_5x5: Option<&'a [f32; 25]>,
        ledger: Option<&'a VerificationLedger>,
    ) -> Self {
        Self {
            base_grid,
            observed_reflectance,
            psf_5x5,
            ledger,
            topo_constraints: TopologicalConstraintSet::empty(),
            bounded_distance_only: false,
        }
    }

    #[inline]
    pub const fn with_topological_code(mut self, topo: TopologicalConstraintSet) -> Self {
        self.topo_constraints = topo;
        self
    }

    #[inline]
    pub const fn bounded_only(mut self) -> Self {
        self.bounded_distance_only = true;
        self
    }

    #[inline]
    pub fn has_optical_psf(&self) -> bool {
        let n2 = self.base_grid.size * self.base_grid.size;
        self.psf_5x5.is_some()
            && self
                .observed_reflectance
                .is_some_and(|y| y.len() >= n2 && n2 > 0)
    }
}

/// Pure `#![no_std]` 53-bit IEEE-754 square-root via 6-step Newton-Raphson (zero `std`/`libm` dependency).
#[inline]
fn sqrt_f64_nostd(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    // Initial exponent-halving estimate from IEEE-754 bits
    let bits = x.to_bits();
    let init_bits = (bits >> 1) + (0x3FF0_0000_0000_0000_u64 >> 1);
    let mut g = f64::from_bits(init_bits);
    for _ in 0..6 {
        g = 0.5 * (g + x / g);
    }
    g
}

const MAX_PACKED_UNKNOWNS: usize = 120;
const RHS_WORD: usize = 1;
const RHS_BIT: u64 = 1u64 << 63;

#[inline]
fn xor_bit_syndrome_into_rows128(
    rows: &mut [[u64; 2]],
    row_offset: usize,
    ec_count: usize,
    rs_pos: usize,
    bit_mask: u8,
    col_word: usize,
    col_bit: u64,
) {
    for j in 0..ec_count {
        let syn_byte = gf_mul(bit_mask, gf_exp(j * rs_pos));
        if syn_byte != 0 {
            let r_base = row_offset + j * 8;
            for rb in 0..8 {
                if ((syn_byte >> rb) & 1) != 0 {
                    rows[r_base + rb][col_word] ^= col_bit;
                }
            }
        }
    }
}

#[inline]
fn xor_bit_syndrome_into_rows256(
    rows: &mut [[u64; 4]],
    ec_count: usize,
    rs_pos: usize,
    bit_mask: u8,
    col_word: usize,
    col_bit: u64,
) {
    for j in 0..ec_count {
        let syn_byte = gf_mul(bit_mask, gf_exp(j * rs_pos));
        if syn_byte != 0 {
            let r_base = j * 8;
            for rb in 0..8 {
                if ((syn_byte >> rb) & 1) != 0 {
                    rows[r_base + rb][col_word] ^= col_bit;
                }
            }
        }
    }
}

/// Eliminates ONLY the first `n_elim` columns (`0..n_elim`) of `rows` (`m_rows` equations, `[u64; 2]`)
/// in-place via Gauss-Jordan elimination, leaving any trailing columns `n_elim..n_total` and the RHS
/// bit at `(RHS_WORD, RHS_BIT)` projected onto the Quotient Space `\mathbb{F}_2^{m_rows} / im(E)`
/// in rows `piv_row .. m_rows`!
///
/// Does NOT abort early on `0 == 1` so `m_rows - piv_row` always reflects the exact linear operator
/// codimension BEFORE checking RHS consistency (required for strict Boole Union-Bound accounting).
fn eliminate_prefix_gf2_packed128(
    rows: &mut [[u64; 2]],
    m_rows: usize,
    n_elim: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut piv_row = 0usize;
    let mut pivot_cols = Vec::with_capacity(n_elim);
    let mut free_cols = Vec::new();

    for col in 0..n_elim {
        let w_idx = col >> 6;
        let w_bit = 1u64 << (col & 63);
        let found = (piv_row..m_rows).find(|&r| (rows[r][w_idx] & w_bit) != 0);
        let Some(r_hit) = found else {
            free_cols.push(col);
            continue;
        };
        if r_hit != piv_row {
            rows.swap(piv_row, r_hit);
        }
        let prow = rows[piv_row];
        for (r, row) in rows[..m_rows].iter_mut().enumerate() {
            if r != piv_row && (row[w_idx] & w_bit) != 0 {
                row[0] ^= prow[0];
                row[1] ^= prow[1];
            }
        }
        pivot_cols.push(col);
        piv_row += 1;
    }

    (pivot_cols, free_cols)
}

/// Stack-allocated `[u64; 32]` Incremental Global Spatial Quotient Basis over `R <= 32` disjoint
/// phase-slip basins (`bits 0..R` = `\pi_b G_b`, `bit R` = `\pi_b s_b`).
///
/// Maintains full Reduced Row Echelon Form (RREF) across all `1..=81` RS blocks in `256` bytes of stack!
#[derive(Clone, Copy)]
struct GlobalSpatialQuotientBasis {
    r_cols: usize,
    basis: [u64; 32],
    r_g: usize,
    zero_check_rows: usize,
    inconsistent: bool,
}

impl GlobalSpatialQuotientBasis {
    #[inline]
    const fn new(r_cols: usize) -> Self {
        Self {
            r_cols,
            basis: [0u64; 32],
            r_g: 0,
            zero_check_rows: 0,
            inconsistent: false,
        }
    }

    /// Folds one quotient equation `q_row` (`bits 0..r_cols` = coefficients, `bit r_cols` = RHS) into RREF.
    #[inline]
    fn fold_quotient_row(&mut self, mut cur: u64) {
        let rhs_bit = 1u64 << self.r_cols;
        let coeff_mask = rhs_bit - 1;
        if (cur & coeff_mask) == 0 {
            if (cur & rhs_bit) != 0 {
                self.inconsistent = true;
            }
            self.zero_check_rows += 1;
            return;
        }

        for g_col in 0..self.r_cols {
            if ((cur >> g_col) & 1) != 0 {
                let brow = self.basis[g_col];
                if brow != 0 {
                    cur ^= brow;
                } else {
                    // 1. Reduce trailing columns `(g_col + 1)..r_cols` against any already-inserted pivots below `g_col`!
                    for next_col in (g_col + 1)..self.r_cols {
                        if ((cur >> next_col) & 1) != 0 && self.basis[next_col] != 0 {
                            cur ^= self.basis[next_col];
                        }
                    }
                    // 2. Eliminate `g_col` above (`0..g_col`) so `basis` remains in exact full RREF!
                    for prev_col in 0..g_col {
                        if ((self.basis[prev_col] >> g_col) & 1) != 0 {
                            self.basis[prev_col] ^= cur;
                        }
                    }
                    self.basis[g_col] = cur;
                    self.r_g += 1;
                    return;
                }
            }
        }

        // Reduced to all-zero spatial coefficients: check RHS consistency (`0 == 0` vs `0 == 1`)!
        if (cur & rhs_bit) != 0 {
            self.inconsistent = true;
        }
        self.zero_check_rows += 1;
    }

    /// Returns `(pivot_cols, free_cols, unobservable_mask)`.
    fn decomposition(&self) -> (Vec<usize>, Vec<usize>, u32) {
        let mut pivots = Vec::with_capacity(self.r_g);
        let mut frees = Vec::new();
        let mut mask = 0u32;
        for col in 0..self.r_cols {
            if self.basis[col] != 0 {
                pivots.push(col);
            } else {
                frees.push(col);
                mask |= 1u32 << col;
            }
        }
        (pivots, frees, mask)
    }

    /// Enumerates gauge-reduced spatial switch representatives `z \in {0, 1}^{r_cols}` modulo `K_gauge`:
    /// pins every gauge-invariant free column (`fcol \notin true_alias_col_mask`) directly to `0`
    /// (Lean 4 Theorem 1B & Theorem 7A/7B `codeword_quotient_identifiability`) and enumerates only
    /// independent codeword-aliasing spatial pivot columns (`<= max_alias_nullity`), sorted by `col_costs`.
    fn enumerate_gauge_reduced_representatives(
        &self,
        col_costs: &[f32],
        true_alias_col_mask: u32,
        max_alias_nullity: usize,
    ) -> Option<Vec<Vec<u8>>> {
        if self.inconsistent {
            return None;
        }
        let (pivots, frees, _) = self.decomposition();
        let alias_frees: Vec<usize> = frees
            .into_iter()
            .filter(|&fcol| ((true_alias_col_mask >> fcol) & 1) != 0)
            .collect();
        let alias_nullity = alias_frees.len();
        if alias_nullity > max_alias_nullity {
            return None;
        }
        let rhs_bit = 1u64 << self.r_cols;

        if alias_nullity == 0 {
            let mut z = vec![0u8; self.r_cols];
            for &pcol in &pivots {
                z[pcol] = u8::from((self.basis[pcol] & rhs_bit) != 0);
            }
            return Some(vec![z]);
        }

        let mut scored: Vec<(f32, Vec<u8>)> = Vec::with_capacity(1usize << alias_nullity);
        for mask in 0..(1usize << alias_nullity) {
            let mut z = vec![0u8; self.r_cols];
            for (fi, &fcol) in alias_frees.iter().enumerate() {
                z[fcol] = ((mask >> fi) & 1) as u8;
            }
            for &pcol in &pivots {
                let row = self.basis[pcol];
                let mut val = u8::from((row & rhs_bit) != 0);
                for (fi, &fcol) in alias_frees.iter().enumerate() {
                    if ((row >> fcol) & 1) != 0 {
                        val ^= ((mask >> fi) & 1) as u8;
                    }
                }
                z[pcol] = val;
            }
            let cost: f32 = z
                .iter()
                .enumerate()
                .map(|(c, &b)| if b != 0 { col_costs[c] } else { 0.0 })
                .sum();
            scored.push((cost, z));
        }
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        Some(scored.into_iter().map(|(_, z)| z).collect())
    }

    /// folds physical `TopologicalConstraintSet` (`T1` anchor zero-pins + `T2/T3` parity equations)
    /// directly into this `[u64; 32]` quotient basis (`< 40 ns`, zero heap allocation!).
    ///Note: `zero_check_rows` is intentionally NOT incremented by `T` because `T` adds topological
    /// priors rather than independent Reed-Solomon parity check bits!
    fn fold_topological_code(&mut self, topo: &TopologicalConstraintSet, active_basins: &[usize]) {
        let saved_checks = self.zero_check_rows;
        let rhs_bit = 1u64 << self.r_cols;

        // 1. Rule T1: Anchor-pinned zero-phase basins (`z_{g_col} = 0`)
        if topo.anchor_pinned_mask != 0 {
            for (g_col, &b_idx) in active_basins.iter().enumerate() {
                if b_idx < 32 && ((topo.anchor_pinned_mask >> b_idx) & 1) != 0 {
                    self.fold_quotient_row(1u64 << g_col);
                }
            }
        }

        // 2. Rules T2 & T3: Smooth intra-facet & curl-free loop parity equations (`t^T z = b`)
        for &raw_eq in &topo.equations[..(topo.len as usize)] {
            let mut mapped = 0u64;
            let mut any_lhs = false;
            for (g_col, &b_idx) in active_basins.iter().enumerate() {
                if b_idx < 32 && ((raw_eq >> b_idx) & 1) != 0 {
                    mapped |= 1u64 << g_col;
                    any_lhs = true;
                }
            }
            let rhs = (raw_eq & TopologicalConstraintSet::RHS_RAW_BIT) != 0;
            if any_lhs {
                if rhs {
                    mapped |= rhs_bit;
                }
                self.fold_quotient_row(mapped);
            } else if rhs {
                self.inconsistent = true;
            }
        }
        self.zero_check_rows = saved_checks;
    }
}

/// Evaluates the minimum-LLR-penalty solution in a local affine nullspace `x = x_0 + N \alpha`
/// when `free_cols.len() <= max_nullity`.
fn select_best_nullspace_assignment128(
    rows: &[[u64; 2]],
    pivot_cols: &[usize],
    free_cols: &[usize],
    n_cols: usize,
    rhs_mask_override: Option<&[u8]>,
    col_flip_cost: &[f32],
    max_nullity: usize,
) -> Option<Vec<u8>> {
    let nullity = free_cols.len();
    if nullity > max_nullity {
        return None;
    }
    let rank = pivot_cols.len();

    let mut base_piv = vec![0u8; rank];
    for (r, slot) in base_piv.iter_mut().enumerate() {
        *slot = match rhs_mask_override {
            Some(ov) => ov[r],
            None => u8::from((rows[r][RHS_WORD] & RHS_BIT) != 0),
        };
    }

    if nullity == 0 {
        let mut x = vec![0u8; n_cols];
        for (r, &pcol) in pivot_cols.iter().enumerate() {
            x[pcol] = base_piv[r];
        }
        return Some(x);
    }

    let mut free_effect: Vec<Vec<u8>> = Vec::with_capacity(nullity);
    for &fcol in free_cols {
        let fw = fcol >> 6;
        let fb = 1u64 << (fcol & 63);
        let mut eff = vec![0u8; rank];
        for (r, slot) in eff.iter_mut().enumerate() {
            *slot = u8::from((rows[r][fw] & fb) != 0);
        }
        free_effect.push(eff);
    }

    let mut cur_piv = base_piv;
    let mut cur_free = vec![0u8; nullity];
    let score_state = |piv: &[u8], fr: &[u8]| -> f32 {
        let mut s = 0.0_f32;
        for (r, &b) in piv.iter().enumerate() {
            if b != 0 {
                s += col_flip_cost[pivot_cols[r]];
            }
        }
        for (fi, &b) in fr.iter().enumerate() {
            if b != 0 {
                s += col_flip_cost[free_cols[fi]];
            }
        }
        s
    };

    let mut best_score = score_state(&cur_piv, &cur_free);
    let mut best_piv = cur_piv.clone();
    let mut best_free = cur_free.clone();

    let mut prev_gray = 0usize;
    for step in 1..(1usize << nullity) {
        let gray = step ^ (step >> 1);
        let diff_idx = (gray ^ prev_gray).trailing_zeros() as usize;
        prev_gray = gray;

        cur_free[diff_idx] ^= 1;
        let eff = &free_effect[diff_idx];
        for (p, &e) in cur_piv.iter_mut().zip(eff.iter()) {
            *p ^= e;
        }
        let sc = score_state(&cur_piv, &cur_free);
        if sc < best_score {
            best_score = sc;
            best_piv.copy_from_slice(&cur_piv);
            best_free.copy_from_slice(&cur_free);
        }
    }

    let mut x = vec![0u8; n_cols];
    for (r, &pcol) in pivot_cols.iter().enumerate() {
        x[pcol] = best_piv[r];
    }
    for (fi, &fcol) in free_cols.iter().enumerate() {
        x[fcol] = best_free[fi];
    }
    Some(x)
}

/// Bit-level Binary-Image Reed-Solomon Nullspace Solver (`H_U x_U = s`) for a single RS block.
#[inline]
pub fn try_rs_binary_nullspace_block(
    block: &[u8],
    ec_count: usize,
    bit_llrs: &[f32],
    corrected: &mut [u8],
) -> bool {
    try_rs_binary_nullspace_block_with_ledger(block, ec_count, bit_llrs, None, corrected)
}

/// Single-block specialization (`B = 1, R = 0`) of the unified Quotient Nullspace Kernel,
/// integrated directly with `qristal_hal::VerificationLedger`.
#[inline]
pub fn try_rs_binary_nullspace_block_with_ledger(
    block: &[u8],
    ec_count: usize,
    bit_llrs: &[f32],
    ledger: Option<&VerificationLedger>,
    corrected: &mut [u8],
) -> bool {
    try_rs_binary_nullspace_block_with_holdout(block, ec_count, bit_llrs, 0, ledger, corrected)
}

/// Multi-block holdout-aware single-block binary nullspace solver.
pub fn try_rs_binary_nullspace_block_with_holdout(
    block: &[u8],
    ec_count: usize,
    bit_llrs: &[f32],
    holdout_rv_bits: usize,
    ledger: Option<&VerificationLedger>,
    corrected: &mut [u8],
) -> bool {
    let block_len = block.len();
    let n_bits = block_len * 8;
    let m_rows = ec_count * 8;
    if !(6..=68).contains(&ec_count)
        || block_len > 255
        || n_bits <= m_rows
        || bit_llrs.len() < n_bits
        || m_rows <= MIN_BLOCK_CODIMENSION_BITS + 4
    {
        return false;
    }

    let max_u = (m_rows - MIN_BLOCK_CODIMENSION_BITS).min(MAX_PACKED_UNKNOWNS);
    let min_u = (ec_count / 2).max(4);
    if max_u < min_u {
        return false;
    }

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
    if weak_cnt < min_u || strong_cnt < n_bits / 2 {
        return false;
    }

    let mut order: Vec<usize> = (0..n_bits).collect();
    order.sort_by(|&a, &b| bit_llrs[a].abs().total_cmp(&bit_llrs[b].abs()));

    let mut candidate_counts: [usize; 2] = [0; 2];
    let mut n_cands = 0usize;
    for &tau in &[0.16_f32, 0.85] {
        let cnt = order
            .iter()
            .take(max_u)
            .take_while(|&&idx| bit_llrs[idx].abs() <= tau)
            .count();
        if cnt >= min_u && (n_cands == 0 || cnt > candidate_counts[n_cands - 1]) {
            candidate_counts[n_cands] = cnt;
            n_cands += 1;
        }
    }
    if n_cands == 0 {
        return false;
    }

    let mut rows = vec![[0u64; 2]; m_rows];
    for &u_cnt in &candidate_counts[..n_cands] {
        let unknown_bits = &order[..u_cnt];
        let mut base_bytes = block.to_vec();
        for &b_idx in unknown_bits {
            base_bytes[b_idx >> 3] &= !(1u8 << (7 - (b_idx & 7)));
        }

        let mut base_syn = [0u8; 68];
        let _ = compute_syndromes(&base_bytes, ec_count, &mut base_syn);

        rows.fill([0u64; 2]);
        for (j, &sb) in base_syn[..ec_count].iter().enumerate() {
            if sb != 0 {
                let r_base = j * 8;
                for rb in 0..8 {
                    if ((sb >> rb) & 1) != 0 {
                        rows[r_base + rb][RHS_WORD] |= RHS_BIT;
                    }
                }
            }
        }

        let mut col_costs = vec![0.0_f32; u_cnt];
        for (col, &b_idx) in unknown_bits.iter().enumerate() {
            let sym_idx = b_idx >> 3;
            let bit_mask = 1u8 << (7 - (b_idx & 7));
            let rs_pos = block_len - 1 - sym_idx;
            let cw = col >> 6;
            let cb = 1u64 << (col & 63);
            xor_bit_syndrome_into_rows128(&mut rows, 0, ec_count, rs_pos, bit_mask, cw, cb);
            col_costs[col] = bit_llrs[b_idx];
        }

        // Eliminate `E_b` WITHOUT breaking early so `touched_rv` is exact BEFORE spending Union-Bound budget!
        let (pivots, frees) = eliminate_prefix_gf2_packed128(&mut rows, m_rows, u_cnt);
        let piv_row = pivots.len();
        let touched_rv = m_rows.saturating_sub(piv_row);
        if touched_rv < MIN_BLOCK_CODIMENSION_BITS {
            continue;
        }
        if let Some(led) = ledger {
            // Spend `2^{-r_{v,eff}}` on EVERY attempted trial prior to inspecting RHS consistency!
            if led.try_admit_trial(holdout_rv_bits, touched_rv).is_none() {
                return false;
            }
        }
        if rows[piv_row..m_rows]
            .iter()
            .any(|row| (row[RHS_WORD] & RHS_BIT) != 0)
        {
            continue;
        }

        let Some(sol) =
            select_best_nullspace_assignment128(&rows, &pivots, &frees, u_cnt, None, &col_costs, 8)
        else {
            continue;
        };

        corrected[..block_len].copy_from_slice(&base_bytes);
        for (col, &val) in sol.iter().enumerate() {
            if val != 0 {
                let b_idx = unknown_bits[col];
                corrected[b_idx >> 3] |= 1u8 << (7 - (b_idx & 7));
            }
        }

        let mut verify_syn = [0u8; 68];
        if compute_syndromes(&corrected[..block_len], ec_count, &mut verify_syn) {
            return true;
        }
    }

    false
}

/// 4-Lane Sparse SIMD128 Walsh–Quotient Optical Nullspace Solver (`k <= 8`, `256` valid RS codewords)
/// for severe 2D optical PSF blur / sub-Nyquist interference (`\delta_{dual} > 2 \eta`).
///
/// Forms the exact `k`-dimensional reliability-ordered RS affine nullspace over the `m_rows + k`
/// least-reliable modules of `block`, evaluates ALL `2^k` valid RS codewords simultaneously via
/// one 4-lane SIMD128 FWHT (`[E_unprojected_sparse, g_DC, g_gradX, g_gradY]`) using the pose-local
/// `5x5` PSF stencil `A` and 3D illumination Quotient subspace `P_B^\perp`, and accepts ONLY when
/// BOTH the Dual-Observability separation ratio and high-confidence optical anchor agreement pass!
pub fn try_rs_walsh_quotient_optical_block(
    block: &[u8],
    ec_count: usize,
    bit_llrs: &[f32],
    bit_coords: &[(u8, u8)],
    qr_mask: u8,
    ctx: &ModuleOpticalContext<'_>,
    corrected: &mut [u8],
) -> bool {
    try_rs_walsh_quotient_optical_block_certified(
        block, ec_count, bit_llrs, bit_coords, qr_mask, 0, ctx, corrected,
    )
    .is_some()
}

/// Certified 4-Lane Sparse Walsh–Quotient Optical Nullspace Solver returning exact L2 perturbation
/// stability radius `\rho_{cert} = min_{z != z*} (E_Q(z) - E_Q(z*)) / (2 d_Q(z, z*))` and charging
/// all `2^k` evaluated nullspace candidates strictly against `VerificationLedger` before inspection.
#[allow(clippy::too_many_arguments)]
pub fn try_rs_walsh_quotient_optical_block_certified(
    block: &[u8],
    ec_count: usize,
    bit_llrs: &[f32],
    bit_coords: &[(u8, u8)],
    qr_mask: u8,
    holdout_rv_bits: usize,
    ctx: &ModuleOpticalContext<'_>,
    corrected: &mut [u8],
) -> Option<f32> {
    const WALSH_K: usize = 8;
    const RHS_W256: usize = 3;
    const RHS_B256: u64 = 1u64 << 63;

    let (Some(y_obs), Some(psf)) = (ctx.observed_reflectance, ctx.psf_5x5) else {
        return None;
    };
    let size = ctx.base_grid.size;
    let block_len = block.len();
    let n_bits = block_len * 8;
    let m_rows = ec_count * 8;
    // Supports up to `ec_count = 30` (`m_rows = 240`, `240 + 8 = 248 <= 250` columns in `[u64; 4]`)!
    if !(7..=30).contains(&ec_count)
        || block_len > 255
        || n_bits <= m_rows + WALSH_K
        || bit_llrs.len() < n_bits
        || bit_coords.len() < n_bits
        || y_obs.len() < size * size
    {
        return None;
    }

    // PSF-Exact 2D Affine Illumination Calibration (`< 0.3 us`, ZERO blur bias!):
    // For the `4x4` interior core `(2..=5, 2..=5)` of each `8x8` finder+separator (TL, TR, BL),
    // the entire `5x5` PSF support `(±2, ±2)` lies 100% inside known `fixed_function_bit` modules!
    // Thus `y_obs[r, c] - (A * s_finder)[r, c] == g(r, c)` identically for ANY `5x5` PSF `A`!
    let ver_opt = Version::from_matrix_size(size).unwrap_or(Version(1));
    let corner_bias = |r_base: usize, c_base: usize| -> (f32, f32, f32) {
        let mut g_sum = 0.0_f32;
        let mut r_sum = 0.0_f32;
        let mut c_sum = 0.0_f32;
        let mut cnt = 0usize;
        for dr_core in 2..=5 {
            for dc_core in 2..=5 {
                let r = r_base + dr_core;
                let c = c_base + dc_core;
                if r >= size || c >= size {
                    continue;
                }
                let mut expected_conv = 0.0_f32;
                let mut all_known = true;
                for dr in -2isize..=2 {
                    let rr = (r as isize + dr).clamp(0, (size - 1) as isize) as usize;
                    for dc in -2isize..=2 {
                        let cc = (c as isize + dc).clamp(0, (size - 1) as isize) as usize;
                        if let Some(fb) = fixed_function_bit(ver_opt, rr, cc) {
                            let s_val = if fb != 0 { -1.0_f32 } else { 1.0_f32 };
                            expected_conv += psf[((dr + 2) * 5 + (dc + 2)) as usize] * s_val;
                        } else {
                            all_known = false;
                        }
                    }
                }
                if all_known {
                    g_sum += y_obs[r * size + c] - expected_conv;
                    r_sum += r as f32;
                    c_sum += c as f32;
                    cnt += 1;
                }
            }
        }
        if cnt > 0 {
            let inv = 1.0 / (cnt as f32);
            (g_sum * inv, r_sum * inv, c_sum * inv)
        } else {
            (0.0, (r_base + 3) as f32, (c_base + 3) as f32)
        }
    };
    let (g_tl, r_tl, c_tl) = corner_bias(0, 0);
    let (g_tr, _r_tr, c_tr) = corner_bias(0, size.saturating_sub(8));
    let (g_bl, r_bl, _c_bl) = corner_bias(size.saturating_sub(8), 0);
    let span_c = (c_tr - c_tl).max(1.0);
    let span_r = (r_bl - r_tl).max(1.0);

    // 16-Step Normal-Equation FISTA Pre-Conditioner (`x <- clamp(z + 1.65 * A^T (y_cal - A z))`):
    let mut y_cal = vec![0.0_f32; size * size];
    for r in 0..size {
        let v = (r as f32 - r_tl) / span_r;
        for c in 0..size {
            let u = (c as f32 - c_tl) / span_c;
            let g_rc = g_tl + (g_tr - g_tl) * u + (g_bl - g_tl) * v;
            y_cal[r * size + c] = y_obs[r * size + c] - g_rc;
        }
    }
    let is_censored_glint = |r: usize, c: usize, cell: usize| -> bool {
        fixed_function_bit(ver_opt, r, c).is_none()
            && ctx.base_grid.llr[cell].abs() <= 0.15
            && y_cal[cell] >= 0.65
    };
    let mut x_est = y_cal.clone();
    let mut x_prev = y_cal.clone();
    let mut z_mom = y_cal.clone();
    let mut res_buf = vec![0.0_f32; size * size];
    let mut at_buf = vec![0.0_f32; size * size];
    for _ in 0..16 {
        for r in 0..size {
            for c in 0..size {
                if let Some(fb) = fixed_function_bit(ver_opt, r, c) {
                    z_mom[r * size + c] = if fb != 0 { -1.0_f32 } else { 1.0_f32 };
                } else if is_function_module(ver_opt, r, c)
                    && ctx.base_grid.llr[r * size + c].abs() >= 3.0
                {
                    z_mom[r * size + c] = if ctx.base_grid.llr[r * size + c] < 0.0 {
                        -1.0_f32
                    } else {
                        1.0_f32
                    };
                }
            }
        }
        for pr in 0..size {
            for pc in 0..size {
                let pcell = pr * size + pc;
                if is_censored_glint(pr, pc, pcell) {
                    res_buf[pcell] = 0.0;
                    continue;
                }
                let mut ax = 0.0_f32;
                for dr in -2isize..=2 {
                    let rr = (pr as isize + dr).clamp(0, (size - 1) as isize) as usize;
                    for dc in -2isize..=2 {
                        let cc = (pc as isize + dc).clamp(0, (size - 1) as isize) as usize;
                        ax += psf[((dr + 2) * 5 + (dc + 2)) as usize] * z_mom[rr * size + cc];
                    }
                }
                res_buf[pcell] = y_cal[pcell] - ax;
            }
        }
        at_buf.fill(0.0);
        for pr in 0..size {
            for pc in 0..size {
                let r_val = res_buf[pr * size + pc];
                for dr in -2isize..=2 {
                    let rr = (pr as isize + dr).clamp(0, (size - 1) as isize) as usize;
                    for dc in -2isize..=2 {
                        let cc = (pc as isize + dc).clamp(0, (size - 1) as isize) as usize;
                        at_buf[rr * size + cc] += psf[((dr + 2) * 5 + (dc + 2)) as usize] * r_val;
                    }
                }
            }
        }
        // Strictly stable step `gamma = 1.65 < 2 / ||A^T A||_2 = 2.0` + FISTA/Nesterov momentum `0.62`!
        for idx in 0..(size * size) {
            let nxt = (z_mom[idx] + 1.65 * at_buf[idx]).clamp(-1.15, 1.15);
            z_mom[idx] = (nxt + 0.62 * (nxt - x_prev[idx])).clamp(-1.25, 1.25);
            x_prev[idx] = nxt;
            x_est[idx] = nxt;
        }
    }

    let mut blur_inv_rel = vec![0.0_f32; n_bits];
    let mut deconv_unmasked_llr = vec![0.0_f32; n_bits];
    for (b_idx, &(r_u8, c_u8)) in bit_coords[..n_bits].iter().enumerate() {
        let r = usize::from(r_u8);
        let c = usize::from(c_u8);
        let y_deconv = x_est[r * size + c];
        let unmasked_deconv = if mask_bit(qr_mask, r, c) {
            -y_deconv * 3.0
        } else {
            y_deconv * 3.0
        };
        deconv_unmasked_llr[b_idx] = unmasked_deconv;
        // Route any right-censored Tobit glint erasure (`|bit_llrs| <= 0.45`) directly into `unknown_bits`!
        blur_inv_rel[b_idx] = if bit_llrs[b_idx].abs() <= 0.45 {
            0.0
        } else {
            unmasked_deconv.abs()
        };
    }

    let mut order: Vec<usize> = (0..n_bits).collect();
    order.sort_by(|&a, &b| blur_inv_rel[a].total_cmp(&blur_inv_rel[b]));

    let cand_limit = (m_rows + WALSH_K + 16).min(n_bits).min(250);
    let unknown_bits = &order[..cand_limit];

    // Initialize `base_bytes` from illumination-calibrated deconvolved polarity across ALL `n_bits`.
    // Solving `H_V delta_V = H base_bytes` in flip-indicator coordinates (`delta_i in {0, 1}`) means
    // any trailing column `col >= active_cols` not included in `pivots U frees` automatically retains
    // its calibrated `base_bytes` bit (`delta = 0`) with zero corruption!
    let mut base_bytes = vec![0u8; block_len];
    for b_idx in 0..n_bits {
        if deconv_unmasked_llr[b_idx] < 0.0 {
            base_bytes[b_idx >> 3] |= 1u8 << (7 - (b_idx & 7));
        }
    }
    let mut base_syn = [0u8; 68];
    if compute_syndromes(&base_bytes, ec_count, &mut base_syn) {
        corrected[..block_len].copy_from_slice(&base_bytes);
        return Some(f32::INFINITY);
    }

    let mut rows = vec![[0u64; 4]; m_rows];
    for (j, &sb) in base_syn[..ec_count].iter().enumerate() {
        if sb != 0 {
            let r_base = j * 8;
            for rb in 0..8 {
                if ((sb >> rb) & 1) != 0 {
                    rows[r_base + rb][RHS_W256] |= RHS_B256;
                }
            }
        }
    }

    for (col, &b_idx) in unknown_bits.iter().enumerate() {
        let sym_idx = b_idx >> 3;
        let bit_mask = 1u8 << (7 - (b_idx & 7));
        let rs_pos = block_len - 1 - sym_idx;
        xor_bit_syndrome_into_rows256(
            &mut rows,
            ec_count,
            rs_pos,
            bit_mask,
            col >> 6,
            1u64 << (col & 63),
        );
    }

    let mut piv_row = 0usize;
    let mut pivots = Vec::with_capacity(m_rows);
    let mut frees = Vec::with_capacity(WALSH_K);

    for col in 0..cand_limit {
        if piv_row == m_rows && frees.len() == WALSH_K {
            break;
        }
        let w_idx = col >> 6;
        let w_bit = 1u64 << (col & 63);
        if piv_row == m_rows {
            if frees.len() < WALSH_K {
                frees.push(col);
            }
            continue;
        }
        let found = (piv_row..m_rows).find(|&r| (rows[r][w_idx] & w_bit) != 0);
        let Some(r_hit) = found else {
            if frees.len() < WALSH_K {
                frees.push(col);
            }
            continue;
        };
        if r_hit != piv_row {
            rows.swap(piv_row, r_hit);
        }
        let prow = rows[piv_row];
        for (r, row) in rows[..m_rows].iter_mut().enumerate() {
            if r != piv_row && (row[w_idx] & w_bit) != 0 {
                row[0] ^= prow[0];
                row[1] ^= prow[1];
                row[2] ^= prow[2];
                row[3] ^= prow[3];
            }
        }
        pivots.push(col);
        piv_row += 1;
    }

    if rows[piv_row..m_rows]
        .iter()
        .any(|row| (row[RHS_W256] & RHS_B256) != 0)
    {
        return None;
    }
    let k = frees.len();
    if k == 0 || k > 10 {
        return None;
    }

    // Charge all `2^k` evaluated nullspace candidates strictly BEFORE inspecting Walsh energies!
    if let Some(led) = ctx.ledger {
        let walsh_touched_rv = (32 + k).max(38);
        led.try_admit_trials(holdout_rv_bits, walsh_touched_rv, 1u64 << k)?;
    }

    // `codeword_bit_i(z) = (base_bit_i ^ delta_{0,i}) ^ (n_i^T z)`!
    let mut var_cols: Vec<usize> = Vec::with_capacity(pivots.len() + k);
    let mut a_codeword: Vec<u8> = Vec::with_capacity(pivots.len() + k);
    let mut n_masks: Vec<u16> = Vec::with_capacity(pivots.len() + k);

    for (r, &pcol) in pivots.iter().enumerate() {
        let b_idx = unknown_bits[pcol];
        let base_bit = (base_bytes[b_idx >> 3] >> (7 - (b_idx & 7))) & 1;
        let delta_0 = u8::from((rows[r][RHS_W256] & RHS_B256) != 0);
        var_cols.push(pcol);
        a_codeword.push(base_bit ^ delta_0);
        let mut mask = 0u16;
        for (fi, &fcol) in frees.iter().enumerate() {
            if (rows[r][fcol >> 6] & (1u64 << (fcol & 63))) != 0 {
                mask |= 1u16 << fi;
            }
        }
        n_masks.push(mask);
    }
    for (fi, &fcol) in frees.iter().enumerate() {
        let b_idx = unknown_bits[fcol];
        let base_bit = (base_bytes[b_idx >> 3] >> (7 - (b_idx & 7))) & 1;
        var_cols.push(fcol);
        a_codeword.push(base_bit);
        n_masks.push(1u16 << fi);
    }

    let n_u = var_cols.len();

    // Build visual dark-bit matrix `fixed_visual[cell]` (`1` = dark, `0` = white) for all FIXED modules `cell \notin V`,
    // and map each variable `i in 0..n_u` to its QR cell & visual polarity `visual_a[i] = a_codeword[i] ^ mask_bit`!
    let mut is_var_cell = vec![false; size * size];
    let mut var_cells = Vec::with_capacity(n_u);
    let mut signs = Vec::with_capacity(n_u); // `(-1)^{visual_a[i]}`: `+1.0` if visual white (`0`), `-1.0` if visual dark (`1`)

    for i in 0..n_u {
        let b_idx = unknown_bits[var_cols[i]];
        let (r_u8, c_u8) = bit_coords[b_idx];
        let r = usize::from(r_u8);
        let c = usize::from(c_u8);
        let cell = r * size + c;
        is_var_cell[cell] = true;
        var_cells.push((r, c, cell));
        let vis_a = a_codeword[i] ^ u8::from(mask_bit(qr_mask, r, c));
        signs.push(if vis_a == 0 { 1.0_f32 } else { -1.0_f32 });
    }

    // Fixed visual reflectance `s_fixed[cell]` (`0.0` on variable cells `V`; `+1.0` white / `-1.0` dark on fixed cells `F`)
    let mut s_fixed = vec![0.0_f32; size * size];
    for r in 0..size {
        for c in 0..size {
            let cell = r * size + c;
            if is_var_cell[cell] {
                continue;
            }
            let vis_dark = if let Some(fb) = fixed_function_bit(ver_opt, r, c) {
                fb != 0
            } else {
                x_est[cell] < 0.0
            };
            s_fixed[cell] = if vis_dark { -1.0_f32 } else { 1.0_f32 };
        }
    }
    // Override `s_fixed` on non-variable codeword bits of THIS block (including any `col` cleared to `0` in `base_bytes`!)
    let mut in_var_bidx = vec![false; n_bits];
    for &vc in &var_cols {
        in_var_bidx[unknown_bits[vc]] = true;
    }
    for (b_idx, &(r_u8, c_u8)) in bit_coords[..n_bits].iter().enumerate() {
        if in_var_bidx[b_idx] {
            continue;
        }
        let r = usize::from(r_u8);
        let c = usize::from(c_u8);
        let cw_bit = (base_bytes[b_idx >> 3] >> (7 - (b_idx & 7))) & 1;
        let vis_dark = (cw_bit ^ u8::from(mask_bit(qr_mask, r, c))) != 0;
        s_fixed[r * size + c] = if vis_dark { -1.0_f32 } else { 1.0_f32 };
    }

    // Collect dilated `5x5` active sensor pixel neighborhood `\Omega_V` around `var_cells`!
    let mut pix_slot = vec![u32::MAX; size * size];
    let mut omega_pixels: Vec<(usize, usize, usize)> =
        Vec::with_capacity((n_u * 9).min(size * size));
    for &(vr, vc, _) in &var_cells {
        let r0 = vr.saturating_sub(2);
        let r1 = (vr + 2).min(size - 1);
        let c0 = vc.saturating_sub(2);
        let c1 = (vc + 2).min(size - 1);
        for pr in r0..=r1 {
            for pc in c0..=c1 {
                let pcell = pr * size + pc;
                if pix_slot[pcell] == u32::MAX && !is_censored_glint(pr, pc, pcell) {
                    pix_slot[pcell] = omega_pixels.len() as u32;
                    omega_pixels.push((pr, pc, pcell));
                }
            }
        }
    }
    let m_pix = omega_pixels.len();
    if m_pix < 8 {
        return None;
    }

    // Compute fixed optical residual `r_0[p] = y[p] - (A_F s_F)[p]` for `p \in \Omega_V`
    let mut r0 = vec![0.0_f32; m_pix];
    for (p_idx, &(pr, pc, pcell)) in omega_pixels.iter().enumerate() {
        let mut af = 0.0_f32;
        for dr in -2isize..=2 {
            let rr = (pr as isize + dr).clamp(0, (size - 1) as isize) as usize;
            for dc in -2isize..=2 {
                let cc = (pc as isize + dc).clamp(0, (size - 1) as isize) as usize;
                let w = psf[((dr + 2) * 5 + (dc + 2)) as usize];
                af += w * s_fixed[rr * size + cc];
            }
        }
        r0[p_idx] = y_obs[pcell] - af;
    }

    // Orthonormalize 3D Quotient nuisance basis `U = [u_DC, u_x, u_y]` over `\Omega_V` via `#![no_std]` Gram-Schmidt
    let nf = size as f64;
    let mut u_basis = [
        vec![1.0_f64; m_pix],
        omega_pixels
            .iter()
            .map(|&(_, pc, _)| (pc as f64) / nf - 0.5)
            .collect::<Vec<f64>>(),
        omega_pixels
            .iter()
            .map(|&(pr, _, _)| (pr as f64) / nf - 0.5)
            .collect::<Vec<f64>>(),
    ];
    let mut active_u = 0usize;
    let mut u_ortho: [Vec<f32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    for b_idx in 0..3 {
        let mut v = core::mem::take(&mut u_basis[b_idx]);
        for prev in u_ortho.iter().take(active_u) {
            let dot: f64 = v
                .iter()
                .zip(prev.iter())
                .map(|(&vi, &ui)| vi * f64::from(ui))
                .sum();
            for (vi, &ui) in v.iter_mut().zip(prev.iter()) {
                *vi -= dot * f64::from(ui);
            }
        }
        let norm_sq: f64 = v.iter().map(|&vi| vi * vi).sum();
        if norm_sq > 1e-9 {
            let inv = 1.0 / sqrt_f64_nostd(norm_sq);
            u_ortho[active_u] = v.into_iter().map(|vi| (vi * inv) as f32).collect();
            active_u += 1;
        }
    }

    // Build sparse `A_V` columns over `\Omega_V` & inverted pixel->variable lists for `O(nnz)` `K_VV` overlap!
    let mut a_cols: Vec<Vec<(usize, f32)>> = vec![Vec::with_capacity(25); n_u];
    let mut pix_to_vars: Vec<Vec<(usize, f32)>> = vec![Vec::new(); m_pix];

    // Remember boundary clamping in `A`: a pixel `(pr, pc)` gathers weight `psf[dr+2, dc+2]` from `(rr, cc)`!
    for (p_idx, &(pr, pc, _)) in omega_pixels.iter().enumerate() {
        for dr in -2isize..=2 {
            let rr = (pr as isize + dr).clamp(0, (size - 1) as isize) as usize;
            for dc in -2isize..=2 {
                let cc = (pc as isize + dc).clamp(0, (size - 1) as isize) as usize;
                if !is_var_cell[rr * size + cc] {
                    continue;
                }
                let w = psf[((dr + 2) * 5 + (dc + 2)) as usize];
                if w == 0.0 {
                    continue;
                }
                // Find variable index `i` for `(rr, cc)` (at most 1 bit per cell)
                if let Some(v_i) = var_cells.iter().position(|&(_, _, c)| c == rr * size + cc) {
                    if let Some(last) = a_cols[v_i].last_mut().filter(|e| e.0 == p_idx) {
                        last.1 += w;
                    } else {
                        a_cols[v_i].push((p_idx, w));
                    }
                }
            }
        }
    }
    for (v_i, col_entries) in a_cols.iter().enumerate() {
        for &(p_idx, w) in col_entries {
            pix_to_vars[p_idx].push((v_i, w));
        }
    }

    // Allocate 4-lane aligned spectrum `[E_sparse, g_0, g_1, g_2]` (`2^k * 16` bytes <= `4 KB` at `k = 8`!)
    let spec_len = 1usize << k;
    let mut spectrum = vec![[0.0_f32; 4]; spec_len];

    let r0_norm_sq: f32 = r0.iter().map(|&v| v * v).sum();
    let mut u_r0 = [0.0_f32; 3];
    for ell in 0..active_u {
        u_r0[ell] = r0
            .iter()
            .zip(u_ortho[ell].iter())
            .map(|(&rv, &uv)| rv * uv)
            .sum();
    }

    // Accumulate diagonal `||a_i||^2` and sparse off-diagonal `2 * <a_i, a_j> * s_i * s_j` directly into Lane 0!
    // Since `n_u <= 248` and each module only overlaps `<= 24` spatial neighbors within `4` modules,
    // use a tiny per-`i` scratch slice or direct pixel inner loop (`<= 25` pixels * `<= 9` vars/pixel = `< 2,200` FMAs total!).
    let mut diag_sum = 0.0_f32;
    for plist in &pix_to_vars {
        let len = plist.len();
        for a_idx in 0..len {
            let (i, wi) = plist[a_idx];
            diag_sum += wi * wi;
            let si = signs[i];
            let mi = usize::from(n_masks[i]);
            for &(j, wj) in &plist[(a_idx + 1)..len] {
                let xor_mask = mi ^ usize::from(n_masks[j]);
                spectrum[xor_mask][0] += 2.0 * (wi * wj) * (si * signs[j]);
            }
        }
    }

    spectrum[0][0] += r0_norm_sq + diag_sum;
    spectrum[0][1] = u_r0[0];
    spectrum[0][2] = u_r0[1];
    spectrum[0][3] = u_r0[2];

    for i in 0..n_u {
        let si = signs[i];
        let mi = usize::from(n_masks[i]);
        let mut hi = 0.0_f32;
        let mut ua = [0.0_f32; 3];
        for &(p_idx, w) in &a_cols[i] {
            hi += w * r0[p_idx];
            for ell in 0..active_u {
                ua[ell] += w * u_ortho[ell][p_idx];
            }
        }
        spectrum[mi][0] -= 2.0 * hi * si;
        spectrum[mi][1] -= ua[0] * si;
        spectrum[mi][2] -= ua[1] * si;
        spectrum[mi][3] -= ua[2] * si;
    }

    // Single hardware-accelerated 4-lane SIMD128 Fast Walsh-Hadamard Transform!
    fwht_f32x4_inplace(&mut spectrum);

    // Find minimum Quotient-Optical energy `z_(1)` and runner-up `z_(2)` for Dual-Observability certification!
    let mut best_z = 0usize;
    let mut best_e = f32::INFINITY;
    let mut second_e = f32::INFINITY;
    for (z, lanes) in spectrum.iter().enumerate() {
        let proj_sq = lanes[1] * lanes[1] + lanes[2] * lanes[2] + lanes[3] * lanes[3];
        let eq = lanes[0] - proj_sq;
        if eq < best_e {
            second_e = best_e;
            best_e = eq;
            best_z = z;
        } else if eq < second_e {
            second_e = eq;
        }
    }

    // Compute `||P_B^\perp y_{\Omega_V}||^2` for exact Quotient-Optical R^2 forward-model verification!
    let mut y_omega_sq = 0.0_f32;
    let mut u_y = [0.0_f32; 3];
    for (p_idx, &(_, _, pcell)) in omega_pixels.iter().enumerate() {
        let yv = y_obs[pcell];
        y_omega_sq += yv * yv;
        for ell in 0..active_u {
            u_y[ell] += yv * u_ortho[ell][p_idx];
        }
    }
    let y_quotient_norm_sq =
        (y_omega_sq - (u_y[0] * u_y[0] + u_y[1] * u_y[1] + u_y[2] * u_y[2])).max(1e-4);

    // Non-Tautological Dual-Observability, Exact L2 Stability Radius (`rho_cert`), Quotient-Optical
    // R^2 (`>= 76%`), & Pivot-Flip Binomial Gates:
    // Exact 1-lane FWHT identity for ALL `z != best_z` (`< 1 us`):
    //   `d_Q(z, z*)^2 = (E_Q(z) - E_Q(z*)) + 2 * (<r*, A_V s(z)> - <r*, A_V s(z*)>)`
    // where `r* = P_B^\perp (r_0 - A_V s(z*))` is the exact optimal projected optical residual!
    let mut r_star = r0.clone();
    for i in 0..n_u {
        let parity = ((usize::from(n_masks[i]) & best_z).count_ones() & 1) as u8;
        let s_best = if parity == 0 { signs[i] } else { -signs[i] };
        for &(p_idx, w) in &a_cols[i] {
            r_star[p_idx] -= w * s_best;
        }
    }
    for ell in 0..active_u {
        let dot: f32 = r_star
            .iter()
            .zip(u_ortho[ell].iter())
            .map(|(&rv, &uv)| rv * uv)
            .sum();
        for (rv, &uv) in r_star.iter_mut().zip(u_ortho[ell].iter()) {
            *rv -= dot * uv;
        }
    }
    let mut phi_spec = vec![0.0_f32; spec_len];
    for i in 0..n_u {
        let mut inner = 0.0_f32;
        for &(p_idx, w) in &a_cols[i] {
            inner += w * r_star[p_idx];
        }
        phi_spec[usize::from(n_masks[i])] += inner * signs[i];
    }
    fwht_f32_inplace(&mut phi_spec);
    let phi_best = phi_spec[best_z];

    let mut rho_cert = f32::INFINITY;
    for (z, lanes) in spectrum.iter().enumerate() {
        if z == best_z {
            continue;
        }
        let eq = lanes[0] - (lanes[1] * lanes[1] + lanes[2] * lanes[2] + lanes[3] * lanes[3]);
        let de = (eq - best_e).max(0.0);
        let dq_sq = (de + 2.0 * (phi_spec[z] - phi_best)).max(0.0);
        if dq_sq > 1e-6 {
            let dq = sqrt_f64_nostd(f64::from(dq_sq)) as f32;
            let r_cand = de / (2.0 * dq);
            if r_cand < rho_cert {
                rho_cert = r_cand;
            }
        }
    }
    if !rho_cert.is_finite() {
        rho_cert = 0.0;
    }

    let dual_margin_sq = (second_e - best_e).max(0.0);
    let mean_mod_psf_energy = (diag_sum / (n_u.max(1) as f32)).max(1e-4);
    let sqrt_psf_e = sqrt_f64_nostd(f64::from(mean_mod_psf_energy)) as f32;
    if dual_margin_sq < 0.35 * mean_mod_psf_energy
        || rho_cert < 0.06 * sqrt_psf_e
        || best_e > 0.24 * y_quotient_norm_sq
    {
        return None;
    }

    corrected[..block_len].copy_from_slice(&base_bytes);
    let mut piv_flips = 0usize;
    for i in 0..n_u {
        let parity = ((usize::from(n_masks[i]) & best_z).count_ones() & 1) as u8;
        let bit_val = a_codeword[i] ^ parity;
        let b_idx = unknown_bits[var_cols[i]];
        let base_bit = (base_bytes[b_idx >> 3] >> (7 - (b_idx & 7))) & 1;
        if bit_val != base_bit {
            piv_flips += 1;
        }
        let mask_b = 1u8 << (7 - (b_idx & 7));
        if bit_val != 0 {
            corrected[b_idx >> 3] |= mask_b;
        } else {
            corrected[b_idx >> 3] &= !mask_b;
        }
    }
    if piv_flips * 100 > n_u * 34 {
        return None;
    }

    let mut verify_syn = [0u8; 68];
    compute_syndromes(&corrected[..block_len], ec_count, &mut verify_syn).then_some(rho_cert)
}

/// One spatially disjoint phase-slip basin hypothesis `(mask, shifted_llr_grid)`.
pub struct DisjointBasinCandidate<'a> {
    /// Row-major `size * size` mask (`1` = module belongs to this basin, `0` = outside).
    /// Must be pairwise disjoint across all basins passed to a single coupled solve!
    pub mask: &'a [u8],
    /// Alternative `SoftGrid` sampled under this basin's shifted phase (e.g., `(u ± 1, v)` or `(u, v ± 1)`).
    pub shifted_grid: &'a SoftGrid,
}

struct LocalBlockRref {
    rows: Vec<[u64; 2]>,
    pivots_e: Vec<usize>,
    frees_e: Vec<usize>,
    erasure_stream_bits: Vec<(usize, f32)>, // `(bit_stream_idx, col_flip_cost)`
    n_eb: usize,
}

/// Coupled Multi-Block Interleaved Topological–Algebraic Joint Nullspace Solver (`BlockSchurQuotientSolver`).
#[inline]
pub fn decode_coupled_disjoint_basins(
    base_grid: &SoftGrid,
    basins: &[DisjointBasinCandidate<'_>],
) -> Option<DecodedQrPayload> {
    decode_coupled_disjoint_basins_with_context(&ModuleOpticalContext::plain(base_grid), basins)
}

/// Couples ALL `1..=81` interleaved Reed-Solomon blocks (`V1..=V40`) simultaneously with ZERO row truncation
/// via Block-Diagonal Schur Quotient Elimination (`\mathcal{Q} = \bigoplus_{b=1}^B \mathbb{F}_2^{m_b} / im(E_b)`).
#[inline]
pub fn decode_coupled_disjoint_basins_with_context(
    ctx: &ModuleOpticalContext<'_>,
    basins: &[DisjointBasinCandidate<'_>],
) -> Option<DecodedQrPayload> {
    decode_coupled_disjoint_basins_certified(ctx, basins).map(|(payload, _)| payload)
}

/// Unified GASI + GICT Single-Kernel Spatial-Topological-Algebraic Solver returning both the
/// recovered `DecodedQrPayload` and its machine-verifiable `RecoveryCertificate` (`MDS Spatial Witness`,
/// `Codeword Gauge Invariance` `K_gauge \oplus K_alias`, `Two-Tier Topological Geometry Code` `C_T = ker T`,
/// and `Punctured Geometric Syndrome Distance Lower Bound` `d_G`).
pub fn decode_coupled_disjoint_basins_certified(
    ctx: &ModuleOpticalContext<'_>,
    basins: &[DisjointBasinCandidate<'_>],
) -> Option<(DecodedQrPayload, RecoveryCertificate)> {
    let base_grid = ctx.base_grid;
    let r_count = basins.len();
    if r_count == 0 || r_count > 32 {
        return None;
    }
    let version = Version::from_matrix_size(base_grid.size)?;
    let size = base_grid.size;
    if basins
        .iter()
        .any(|b| b.mask.len() < size * size || b.shifted_grid.size != size)
    {
        return None;
    }

    if version.0 >= 7 {
        if let Some((golay_v, g_err, g_sc)) = extract_soft_version_info(base_grid) {
            if golay_v != version && g_err <= 1 && g_sc >= 42.0 {
                return None;
            }
        }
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

    // Verify strict spatial disjointness so `GF(2)` basin superposition is 100% exact
    let mut cell_to_basin = vec![u8::MAX; size * size];
    for (bi, basin) in basins.iter().enumerate() {
        for idx in 0..(size * size) {
            if basin.mask[idx] != 0 && !is_function_module(version, idx / size, idx % size) {
                if cell_to_basin[idx] != u8::MAX {
                    return None;
                }
                cell_to_basin[idx] = bi as u8;
            }
        }
    }

    for fmt in format_cands.into_iter().take(2) {
        if fmt.hamming_errors > 3 {
            continue;
        }
        let layout = BlockLayout::for_version(version, fmt.ec_level);
        let num_blocks = layout.total_blocks;
        let ec_len = layout.ec_per_block;
        let block_m = ec_len * 8;
        let total_m = num_blocks * block_m;
        if block_m == 0 || total_m < r_count + MIN_COUPLED_CODIMENSION_BITS {
            continue;
        }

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

        let total_bits = layout.total_codewords * 8;
        let mut block_bufs: Vec<Vec<u8>> = (0..num_blocks)
            .map(|bi| vec![0u8; layout.block_spec(bi).1])
            .collect();
        // Per-block basin flip lists `block_basin_flips[bi][basin_idx]` and per-block seam erasures!
        let mut block_basin_flips: Vec<Vec<Vec<usize>>> =
            vec![vec![Vec::new(); r_count]; num_blocks];
        let mut basin_any_flip = vec![false; r_count];
        let mut per_block_seams: Vec<Vec<(f32, usize, f32)>> = vec![Vec::new(); num_blocks];

        for bit_stream_idx in 0..total_bits {
            let sym_idx = bit_stream_idx >> 3;
            let bit_in_byte = bit_stream_idx & 7;
            let bit_mask = 1u8 << (7 - bit_in_byte);
            let (r_u8, c_u8) = coords[bit_stream_idx];
            let r = usize::from(r_u8);
            let c = usize::from(c_u8);
            let cell = r * size + c;
            let m_flip = mask_bit(fmt.mask, r, c);

            let base_raw = base_grid.llr[cell];
            let base_l = if m_flip { -base_raw } else { base_raw };
            let base_bit = u8::from(base_l < 0.0);

            let (bi, bcol) = stream_to_block[sym_idx];
            if base_bit != 0 {
                block_bufs[bi][bcol] |= bit_mask;
            }

            let b_tag = cell_to_basin[cell];
            let mut is_seam_neighbor = false;
            if b_tag != u8::MAX {
                for (nr, nc) in [
                    (r.wrapping_sub(1), c),
                    (r + 1, c),
                    (r, c.wrapping_sub(1)),
                    (r, c + 1),
                ] {
                    if nr < size && nc < size && !is_function_module(version, nr, nc) {
                        let n_tag = cell_to_basin[nr * size + nc];
                        if n_tag != b_tag {
                            is_seam_neighbor = true;
                            break;
                        }
                    }
                }
                let b_idx = usize::from(b_tag);
                let alt_raw = basins[b_idx].shifted_grid.llr[cell];
                let alt_l = if m_flip { -alt_raw } else { alt_raw };
                let alt_bit = u8::from(alt_l < 0.0);
                if alt_bit != base_bit {
                    block_basin_flips[bi][b_idx].push(bit_stream_idx);
                    basin_any_flip[b_idx] = true;
                }
            }

            let abs_l = base_l.abs();
            if is_seam_neighbor || abs_l <= 1.15 {
                let prio = if is_seam_neighbor {
                    abs_l * 0.02
                } else {
                    1.0 + abs_l
                };
                per_block_seams[bi].push((prio, bit_stream_idx, base_l));
            }
        }

        let active_basins: Vec<usize> = (0..r_count).filter(|&ri| basin_any_flip[ri]).collect();
        let r_act = active_basins.len();
        if r_act == 0 || r_act > 32 {
            continue;
        }
        for seams in &mut per_block_seams {
            seams.sort_by(|a, b| a.0.total_cmp(&b.0));
        }

        // Max local erasures per block keeps `n_eb + r_act <= 120` AND leaves ample per-block parity rows!
        let max_eb_per_blk = (block_m.saturating_sub(16))
            .min(MAX_PACKED_UNKNOWNS.saturating_sub(r_act))
            .min(72);

        for e_tier in [0usize, max_eb_per_blk / 2, max_eb_per_blk] {
            if e_tier > 0 && per_block_seams.iter().all(Vec::is_empty) {
                continue;
            }

            let mut global_q = GlobalSpatialQuotientBasis::new(r_act);
            let mut local_blocks: Vec<Option<LocalBlockRref>> =
                (0..num_blocks).map(|_| None).collect();
            let mut working_bufs = block_bufs.clone();
            let mut r_e_total = 0usize;
            let mut holdout_rv_bits = 0usize;
            let mut already_all_zero = true;

            // GICT In-Flight `[u64; 4]` (`<= 256` bytes/block) MDS Spatial Witness & Punctured Distance trackers:
            let mut blk_erased_syms = vec![[0u64; 4]; num_blocks];
            let mut blk_col_nonerased_syms = vec![vec![[0u64; 4]; r_act]; num_blocks];
            let mut witness_cnt_t1 = 0u8;
            let mut witness_cnt_t2 = 0u8;
            let pinned_raw_mask = ctx.topo_constraints.anchor_pinned_mask;

            for bi in 0..num_blocks {
                let (_, tot_len) = layout.block_spec(bi);
                let has_g = active_basins
                    .iter()
                    .any(|&b_idx| !block_basin_flips[bi][b_idx].is_empty());
                let n_eb = per_block_seams[bi].len().min(e_tier);

                // Compute `[u64; 4]` symbol footprints `\sigma_b(U_b)` and `\sigma_b((D_{b,g})|_{U_b^c})` in O(1)!
                let mut erased_bit_marks: Vec<usize> = Vec::with_capacity(n_eb);
                for j in 0..n_eb {
                    let (_, bit_stream_idx, _) = per_block_seams[bi][j];
                    erased_bit_marks.push(bit_stream_idx);
                    let (_, bcol) = stream_to_block[bit_stream_idx >> 3];
                    blk_erased_syms[bi][bcol >> 6] |= 1u64 << (bcol & 63);
                }
                erased_bit_marks.sort_unstable();

                let mut union_t1 = blk_erased_syms[bi];
                let mut union_t2 = blk_erased_syms[bi];
                let mut col_touches_blk_mask = 0u32;

                for (g_col, &b_idx) in active_basins.iter().enumerate() {
                    let flips = &block_basin_flips[bi][b_idx];
                    if flips.is_empty() {
                        continue;
                    }
                    col_touches_blk_mask |= 1u32 << g_col;
                    let is_pinned = b_idx < 32 && ((pinned_raw_mask >> b_idx) & 1) != 0;
                    for &bit_stream_idx in flips {
                        let (_, bcol) = stream_to_block[bit_stream_idx >> 3];
                        let w = bcol >> 6;
                        let b = 1u64 << (bcol & 63);
                        union_t2[w] |= b;
                        if !is_pinned {
                            union_t1[w] |= b;
                        }
                        if erased_bit_marks.binary_search(&bit_stream_idx).is_err() {
                            blk_col_nonerased_syms[bi][g_col][w] |= b;
                        }
                    }
                }

                let popcnt4 = |m: &[u64; 4]| -> usize {
                    (m[0].count_ones() + m[1].count_ones() + m[2].count_ones() + m[3].count_ones())
                        as usize
                };
                let is_wit_t1 = popcnt4(&union_t1) <= ec_len;
                let is_wit_t2 = popcnt4(&union_t2) <= ec_len;
                if is_wit_t1 {
                    witness_cnt_t1 = witness_cnt_t1.saturating_add(1);
                }
                if is_wit_t2 {
                    witness_cnt_t2 = witness_cnt_t2.saturating_add(1);
                }

                let mut syn = [0u8; 68];
                let syn_is_zero = compute_syndromes(&working_bufs[bi], ec_len, &mut syn);
                if !syn_is_zero {
                    already_all_zero = false;
                }

                if !has_g && n_eb == 0 {
                    // Pure untouched holdout block (`0` adaptive columns -> `0` selection penalty!)
                    if syn_is_zero {
                        holdout_rv_bits += block_m;
                    } else if let Some(bm_out) = crate::gf_rs::decode_rs_block_soft(
                        &working_bufs[bi],
                        ec_len,
                        &[],
                        &[],
                        &[],
                        &[],
                        false,
                    ) {
                        // Isolated dust error outside all spatial basins: clean deterministically via BM
                        let parity_used = (bm_out.errors_fixed * 2 * 8).min(block_m);
                        r_e_total += parity_used;
                        global_q.zero_check_rows += block_m - parity_used;
                        working_bufs[bi] = bm_out.corrected;
                    } else {
                        global_q.inconsistent = true;
                        holdout_rv_bits += block_m;
                    }
                    continue;
                }

                // Lean 4 Theorem 1 & 2A Fast-Path (`mds_spatial_witness_iff` + `partial_witness_pins_observable`):
                // On any zero-syndrome (`s_b == 0`), zero-erasure (`n_eb == 0`) MDS Witness block, every
                // observable basin (`col_touches_blk_mask`) is deterministically pinned to `z_{g_col} = 0`
                // WITHOUT constructing or eliminating the `block_m x r_act` GF(2) parity matrix!
                if n_eb == 0 && syn_is_zero && is_wit_t2 {
                    let prev_rg = global_q.r_g;
                    let prev_zc = global_q.zero_check_rows;
                    for g_col in 0..r_act {
                        if ((col_touches_blk_mask >> g_col) & 1) != 0 {
                            global_q.fold_quotient_row(1u64 << g_col);
                        }
                    }
                    let consumed = (global_q.r_g - prev_rg) + (global_q.zero_check_rows - prev_zc);
                    global_q.zero_check_rows += block_m.saturating_sub(consumed);
                    continue;
                }

                // Quotient-First `[E_b | G_b | s_b]` local packing (`columns 0..n_eb` = `E_b`, `n_eb..n_eb+r_act` = `G_b`)!
                let mut rows_b = vec![[0u64; 2]; block_m];
                for (j, &sb) in syn[..ec_len].iter().enumerate() {
                    if sb != 0 {
                        let r_base = j * 8;
                        for rb in 0..8 {
                            if ((sb >> rb) & 1) != 0 {
                                rows_b[r_base + rb][RHS_WORD] |= RHS_BIT;
                            }
                        }
                    }
                }

                let mut erasure_stream_bits = Vec::with_capacity(n_eb);
                for j in 0..n_eb {
                    let (_prio, bit_stream_idx, base_l) = per_block_seams[bi][j];
                    let sym_idx = bit_stream_idx >> 3;
                    let (_, bcol) = stream_to_block[sym_idx];
                    let bit_mask = 1u8 << (7 - (bit_stream_idx & 7));
                    let rs_pos = tot_len - 1 - bcol;
                    xor_bit_syndrome_into_rows128(
                        &mut rows_b,
                        0,
                        ec_len,
                        rs_pos,
                        bit_mask,
                        j >> 6,
                        1u64 << (j & 63),
                    );
                    erasure_stream_bits.push((bit_stream_idx, base_l.abs().max(0.05)));
                }

                for (g_col, &b_idx) in active_basins.iter().enumerate() {
                    let col = n_eb + g_col;
                    let cw = col >> 6;
                    let cb = 1u64 << (col & 63);
                    for &bit_stream_idx in &block_basin_flips[bi][b_idx] {
                        let sym_idx = bit_stream_idx >> 3;
                        let (_, bcol) = stream_to_block[sym_idx];
                        let bit_mask = 1u8 << (7 - (bit_stream_idx & 7));
                        let rs_pos = tot_len - 1 - bcol;
                        xor_bit_syndrome_into_rows128(
                            &mut rows_b,
                            0,
                            ec_len,
                            rs_pos,
                            bit_mask,
                            cw,
                            cb,
                        );
                    }
                }

                // Eliminate `E_b` ONLY (`0..n_eb`) -> rows `piv_e..block_m` ARE `\pi_b([G_b | s_b])`!
                let (pivots_e, frees_e) =
                    eliminate_prefix_gf2_packed128(&mut rows_b, block_m, n_eb);
                let piv_e = pivots_e.len();
                r_e_total += piv_e;

                for row in &rows_b[piv_e..block_m] {
                    let mut q_row = 0u64;
                    for g_col in 0..r_act {
                        let col = n_eb + g_col;
                        if (row[col >> 6] & (1u64 << (col & 63))) != 0 {
                            q_row |= 1u64 << g_col;
                        }
                    }
                    if (row[RHS_WORD] & RHS_BIT) != 0 {
                        q_row |= 1u64 << r_act;
                    }
                    global_q.fold_quotient_row(q_row);
                }

                local_blocks[bi] = Some(LocalBlockRref {
                    rows: rows_b,
                    pivots_e,
                    frees_e,
                    erasure_stream_bits,
                    n_eb,
                });
            }

            if already_all_zero {
                break;
            }

            // Exact Parity Information Conservation Identity on pure RS quotient: `m == r_e + r_g + r_v`!
            let touched_rv_bits = global_q.zero_check_rows;
            let total_rv_bits = holdout_rv_bits + touched_rv_bits;
            debug_assert_eq!(total_m, r_e_total + global_q.r_g + total_rv_bits);

            if total_rv_bits < MIN_COUPLED_CODIMENSION_BITS {
                continue;
            }

            // Helper inserting a word-packed `total_bits` codeword-difference vector `v = F n_k` into a
            // GF(2) echelon basis `(lead_bit, Vec<u64>)` to compute exact `k_alias = rank(F N_K)`
            // (Lean 4 Theorem 7A/7B `codeword_quotient_identifiability`, zero MDS Witness assumption required!).
            let num_cw_words = total_bits.div_ceil(64);
            let insert_fnk_basis = |basis: &mut Vec<(usize, Vec<u64>)>,
                                    mut vec_w: Vec<u64>|
             -> bool {
                for (piv_bit, brow) in basis.iter() {
                    if ((vec_w[piv_bit >> 6] >> (piv_bit & 63)) & 1) != 0 {
                        for (dst, &src) in vec_w.iter_mut().zip(brow.iter()) {
                            *dst ^= src;
                        }
                    }
                }
                if let Some((w_idx, &w_val)) = vec_w.iter().enumerate().find(|&(_, &v)| v != 0) {
                    let lead_bit = (w_idx << 6) + (w_val.trailing_zeros() as usize);
                    basis.push((lead_bit, vec_w));
                    true
                } else {
                    false
                }
            };

            // ==================== END-TO-END TWO-TIER TOPOLOGICAL -> UNPINNED FALLBACK ====================
            // Evaluates:
            //   Tier 1 (`RS + C_T`): Heuristic T1 Dirichlet anchor pins + T2 smooth 0-cochain coboundary.
            //   Tier 2 (`RS` Unpinned `global_q`): Always evaluated when Tier 1 fails OR when Tier 1
            //   lacks fault-tolerant separation (`d < 3` or optical anchor `< 0.94`) to prevent a
            //   corrupted topological pin (`2e + s >= d`) from short-circuiting a competing valid ISO payload!
            let has_topo = !ctx.topo_constraints.is_empty();

            // Pack active topological parity rows `T` over active basin indices `0..r_act` for
            // fault-tolerant topological codeword gain `g = rank(T|_K) - rank(T|_G)` and separation
            // distance `d = min_{h in K, Fh != 0} wt(T h)`.
            let mut active_topo_rows: Vec<u32> = Vec::new();
            if has_topo {
                for (g_col, &b_idx) in active_basins.iter().enumerate() {
                    if b_idx < 32 && ((ctx.topo_constraints.anchor_pinned_mask >> b_idx) & 1) != 0 {
                        let row = 1u32 << g_col;
                        if !active_topo_rows.contains(&row) {
                            active_topo_rows.push(row);
                        }
                    }
                }
                for eq_idx in 0..usize::from(ctx.topo_constraints.len) {
                    let raw = ctx.topo_constraints.equations[eq_idx];
                    let mut mapped = 0u32;
                    for (g_col, &b_idx) in active_basins.iter().enumerate() {
                        if b_idx < 32 && ((raw >> b_idx) & 1) != 0 {
                            mapped |= 1u32 << g_col;
                        }
                    }
                    if mapped != 0 && !active_topo_rows.contains(&mapped) {
                        active_topo_rows.push(mapped);
                    }
                }
            }

            // Compute exact `g` and `d` on unpinned RS spatial kernel `K = ker(\pi G_joint)` when `has_topo`.
            let (topo_cw_gain_t1, topo_sep_dist_t1) = if has_topo && !active_topo_rows.is_empty() {
                let (rs_piv_g, rs_free_g, _) = global_q.decomposition();
                let mut rs_fnk: Vec<(usize, Vec<u64>)> = Vec::new();
                for lb in local_blocks.iter().flatten() {
                    for &f_e in &lb.frees_e {
                        let mut cw_diff = vec![0u64; num_cw_words];
                        let b0 = lb.erasure_stream_bits[f_e].0;
                        cw_diff[b0 >> 6] ^= 1u64 << (b0 & 63);
                        let fw = f_e >> 6;
                        let fb = 1u64 << (f_e & 63);
                        for (r, &p_e) in lb.pivots_e.iter().enumerate() {
                            if (lb.rows[r][fw] & fb) != 0 {
                                let bp = lb.erasure_stream_bits[p_e].0;
                                cw_diff[bp >> 6] ^= 1u64 << (bp & 63);
                            }
                        }
                        let _ = insert_fnk_basis(&mut rs_fnk, cw_diff);
                    }
                }
                let mut k_vecs: Vec<(u32, bool)> = Vec::with_capacity(rs_free_g.len());
                for &fcol in &rs_free_g {
                    let mut h_mask = 1u32 << fcol;
                    for &pcol in &rs_piv_g {
                        if ((global_q.basis[pcol] >> fcol) & 1) != 0 {
                            h_mask |= 1u32 << pcol;
                        }
                    }
                    let mut cw_diff = vec![0u64; num_cw_words];
                    for bi in 0..num_blocks {
                        for (g_col, &b_idx) in active_basins.iter().enumerate() {
                            if ((h_mask >> g_col) & 1) != 0 {
                                for &bit_stream_idx in &block_basin_flips[bi][b_idx] {
                                    cw_diff[bit_stream_idx >> 6] ^= 1u64 << (bit_stream_idx & 63);
                                }
                            }
                        }
                        if let Some(lb) = &local_blocks[bi] {
                            for (r, &p_e) in lb.pivots_e.iter().enumerate() {
                                let mut dx = 0u8;
                                for g_col in 0..r_act {
                                    if ((h_mask >> g_col) & 1) != 0 {
                                        let col = lb.n_eb + g_col;
                                        if (lb.rows[r][col >> 6] & (1u64 << (col & 63))) != 0 {
                                            dx ^= 1;
                                        }
                                    }
                                }
                                if dx != 0 {
                                    let bp = lb.erasure_stream_bits[p_e].0;
                                    cw_diff[bp >> 6] ^= 1u64 << (bp & 63);
                                }
                            }
                        }
                    }
                    let is_alias = insert_fnk_basis(&mut rs_fnk, cw_diff);
                    k_vecs.push((h_mask, is_alias));
                }

                // Rank of `T` restricted to `G` (gauge vectors) and to `K` (all kernel vectors)
                let gf2_rank_u64 = |cols: &[u64]| -> usize {
                    let mut basis: Vec<u64> = Vec::new();
                    for &v_in in cols {
                        let mut v = v_in;
                        for &b in &basis {
                            let msb = 63 - b.leading_zeros();
                            if ((v >> msb) & 1) != 0 {
                                v ^= b;
                            }
                        }
                        if v != 0 {
                            basis.push(v);
                        }
                    }
                    basis.len()
                };
                let eval_t_vec = |h_mask: u32| -> u64 {
                    let mut out = 0u64;
                    for (ri, &trow) in active_topo_rows.iter().take(64).enumerate() {
                        if ((trow & h_mask).count_ones() & 1) != 0 {
                            out |= 1u64 << ri;
                        }
                    }
                    out
                };
                let t_g_cols: Vec<u64> = k_vecs
                    .iter()
                    .filter(|&&(_, is_alias)| !is_alias)
                    .map(|&(hm, _)| eval_t_vec(hm))
                    .collect();
                let t_k_cols: Vec<u64> = k_vecs.iter().map(|&(hm, _)| eval_t_vec(hm)).collect();
                let rank_t_g = gf2_rank_u64(&t_g_cols);
                let rank_t_k = gf2_rank_u64(&t_k_cols);
                let g_gain = rank_t_k.saturating_sub(rank_t_g) as u8;

                // Minimum separation weight `d = min_{h in K, Fh != 0} wt(T h)`
                let alias_idx_mask: u32 = k_vecs
                    .iter()
                    .enumerate()
                    .filter(|&(_, &(_, is_a))| is_a)
                    .fold(0u32, |acc, (idx, _)| acc | (1u32 << idx));
                let sep_d: u8 = if alias_idx_mask == 0 {
                    255u8 // No non-gauge spatial aliasing exists in `K`: unconditionally separated
                } else if k_vecs.len() <= 10 {
                    let mut min_wt = 255u32;
                    for comb in 1u32..(1u32 << k_vecs.len()) {
                        if (comb & alias_idx_mask) == 0 {
                            continue;
                        }
                        let mut h_mask = 0u32;
                        for (idx, &(hm, _)) in k_vecs.iter().enumerate() {
                            if ((comb >> idx) & 1) != 0 {
                                h_mask ^= hm;
                            }
                        }
                        let wt = eval_t_vec(h_mask).count_ones();
                        if wt < min_wt {
                            min_wt = wt;
                        }
                    }
                    min_wt.min(255) as u8
                } else {
                    let mut min_wt = 255u32;
                    for &(hm, is_a) in &k_vecs {
                        if is_a {
                            min_wt = min_wt.min(eval_t_vec(hm).count_ones());
                        }
                    }
                    min_wt.min(255) as u8
                };
                (g_gain, sep_d)
            } else {
                (0u8, 0u8)
            };

            // Precompute exact Theorem 5 punctured multi-block geometric distance lower bound `d_G`
            // minimized over ALL non-gauge competing spatial transitions `h != 0` (never zeroing on `z_sol == 0`!).
            let d_prime_blk: Vec<usize> = (0..num_blocks)
                .map(|bi| {
                    let u_b = (blk_erased_syms[bi][0].count_ones()
                        + blk_erased_syms[bi][1].count_ones()
                        + blk_erased_syms[bi][2].count_ones()
                        + blk_erased_syms[bi][3].count_ones())
                        as usize;
                    (ec_len + 1).saturating_sub(u_b)
                })
                .collect();
            let eval_geom_lb_for_h = |h_mask: u32| -> Option<u16> {
                let mut sum_lb = 0usize;
                let mut any_nonerased_sym = false;
                for bi in 0..num_blocks {
                    let mut active_sym_u = [0u64; 4];
                    for g_col in 0..r_act {
                        if ((h_mask >> g_col) & 1) != 0 {
                            for w in 0..4 {
                                active_sym_u[w] |= blk_col_nonerased_syms[bi][g_col][w];
                            }
                        }
                    }
                    let w_b = (active_sym_u[0].count_ones()
                        + active_sym_u[1].count_ones()
                        + active_sym_u[2].count_ones()
                        + active_sym_u[3].count_ones()) as usize;
                    if w_b > 0 {
                        any_nonerased_sym = true;
                    }
                    sum_lb += w_b.min(d_prime_blk[bi].saturating_sub(w_b));
                }
                any_nonerased_sym.then_some(sum_lb.min(u16::MAX as usize) as u16)
            };
            let min_geom_distance_lb: u16 = if r_act <= 10 {
                let mut best_lb = u16::MAX;
                for h_mask in 1u32..(1u32 << r_act) {
                    if let Some(lb) = eval_geom_lb_for_h(h_mask) {
                        if lb < best_lb {
                            best_lb = lb;
                        }
                    }
                }
                if best_lb == u16::MAX {
                    0
                } else {
                    best_lb
                }
            } else {
                let mut best_lb = u16::MAX;
                for g1 in 0..r_act {
                    if let Some(lb) = eval_geom_lb_for_h(1u32 << g1) {
                        best_lb = best_lb.min(lb);
                    }
                    for g2 in (g1 + 1)..r_act {
                        if let Some(lb) = eval_geom_lb_for_h((1u32 << g1) | (1u32 << g2)) {
                            best_lb = best_lb.min(lb);
                        }
                    }
                }
                if best_lb == u16::MAX {
                    0
                } else {
                    best_lb
                }
            };

            let mut tier_candidates: Vec<(GlobalSpatialQuotientBasis, u8, u8, u8, u8, bool)> =
                Vec::with_capacity(2);
            if has_topo {
                let mut tier1_q = global_q;
                tier1_q.fold_topological_code(&ctx.topo_constraints, &active_basins);
                let gain = tier1_q.r_g.saturating_sub(global_q.r_g) as u8;
                tier_candidates.push((
                    tier1_q,
                    witness_cnt_t1,
                    gain,
                    topo_cw_gain_t1,
                    topo_sep_dist_t1,
                    true,
                ));
            }
            tier_candidates.push((global_q, witness_cnt_t2, 0u8, 0u8, 0u8, false));

            let mut tier1_best: Option<(DecodedQrPayload, RecoveryCertificate)> = None;

            for (cand_q, witness_cnt, topo_rank_gain, topo_cw_gain, topo_sep_dist, is_tier1) in
                tier_candidates
            {
                // Spend Boole Union-Bound budget BEFORE inspecting `cand_q.inconsistent`!
                let (eff_rv, union_log2_fpr) = if let Some(led) = ctx.ledger {
                    led.try_admit_trial(holdout_rv_bits, touched_rv_bits)?
                } else {
                    let eff =
                        VerificationLedger::effective_codimension(holdout_rv_bits, touched_rv_bits);
                    if eff < 32 {
                        continue;
                    }
                    (eff, 8 - (eff as i32))
                };

                if cand_q.inconsistent {
                    continue;
                }

                // Compute EXACT `k_alias = rank(F N_K)` and `K_gauge = K \cap ker F` across ALL blocks
                // (`N_codeword = 2^{k_alias}`, valid even when blocks violate MDS Spatial Witness!).
                let (piv_g, free_g, unobs_mask) = cand_q.decomposition();
                let mut fnk_basis: Vec<(usize, Vec<u64>)> = Vec::new();
                let mut total_erasure_frees = 0usize;

                // 1. Type-I homogeneous generators: local erasure kernel `(0, \delta x_b)` (`z = 0`)
                for lb in local_blocks.iter().flatten() {
                    for &f_e in &lb.frees_e {
                        total_erasure_frees += 1;
                        let mut cw_diff = vec![0u64; num_cw_words];
                        let b0 = lb.erasure_stream_bits[f_e].0;
                        cw_diff[b0 >> 6] ^= 1u64 << (b0 & 63);
                        let fw = f_e >> 6;
                        let fb = 1u64 << (f_e & 63);
                        for (r, &p_e) in lb.pivots_e.iter().enumerate() {
                            if (lb.rows[r][fw] & fb) != 0 {
                                let bp = lb.erasure_stream_bits[p_e].0;
                                cw_diff[bp >> 6] ^= 1u64 << (bp & 63);
                            }
                        }
                        let _ = insert_fnk_basis(&mut fnk_basis, cw_diff);
                    }
                }

                // 2. Type-II homogeneous generators: spatial quotient kernel `(h^{(f)}, \delta x^{(f)})`
                let mut true_alias_col_mask = 0u32;
                for &fcol in &free_g {
                    let mut h = vec![0u8; r_act];
                    h[fcol] = 1;
                    for &pcol in &piv_g {
                        if ((cand_q.basis[pcol] >> fcol) & 1) != 0 {
                            h[pcol] = 1;
                        }
                    }
                    let mut cw_diff = vec![0u64; num_cw_words];
                    for bi in 0..num_blocks {
                        for (g_col, &b_idx) in active_basins.iter().enumerate() {
                            if h[g_col] != 0 {
                                for &bit_stream_idx in &block_basin_flips[bi][b_idx] {
                                    cw_diff[bit_stream_idx >> 6] ^= 1u64 << (bit_stream_idx & 63);
                                }
                            }
                        }
                        if let Some(lb) = &local_blocks[bi] {
                            for (r, &p_e) in lb.pivots_e.iter().enumerate() {
                                let mut dx = 0u8;
                                for (g_col, &hv) in h.iter().enumerate() {
                                    if hv != 0 {
                                        let col = lb.n_eb + g_col;
                                        if (lb.rows[r][col >> 6] & (1u64 << (col & 63))) != 0 {
                                            dx ^= 1;
                                        }
                                    }
                                }
                                if dx != 0 {
                                    let bp = lb.erasure_stream_bits[p_e].0;
                                    cw_diff[bp >> 6] ^= 1u64 << (bp & 63);
                                }
                            }
                        }
                    }
                    if insert_fnk_basis(&mut fnk_basis, cw_diff) {
                        true_alias_col_mask |= 1u32 << fcol;
                    }
                }

                let total_k_dim = free_g.len() + total_erasure_frees;
                let aliasing_nullity = fnk_basis.len();
                if aliasing_nullity > 4 {
                    continue;
                }
                let benign_gauge_nullity = total_k_dim.saturating_sub(aliasing_nullity);

                // Find ONE particular spatial representative `z_base` (joint Type-I + Type-II cosets
                // are enumerated completely and non-redundantly via `c_0 ^ span(fnk_basis)` below!).
                let mut g_costs = vec![0.20_f32; r_act];
                for g_col in 0..r_act {
                    if ((unobs_mask >> g_col) & 1) != 0 {
                        g_costs[g_col] = 0.45;
                    }
                }
                let Some(z_reps) = cand_q.enumerate_gauge_reduced_representatives(
                    &g_costs,
                    true_alias_col_mask,
                    4,
                ) else {
                    continue;
                };

                // Reserve exact `2^{aliasing_nullity} - 1` additional coset trials in `VerificationLedger`
                // covering BOTH Type-I local erasure and Type-II spatial aliasing simultaneously!
                let mut eff_rv_branch = eff_rv;
                let mut union_log2_branch = union_log2_fpr;
                if aliasing_nullity > 0 {
                    let extra_trials = (1u64 << aliasing_nullity) - 1;
                    if let Some(led) = ctx.ledger {
                        let (e2, u2) =
                            led.try_admit_trials(holdout_rv_bits, touched_rv_bits, extra_trials)?;
                        eff_rv_branch = e2;
                        union_log2_branch = u2;
                    } else {
                        eff_rv_branch = eff_rv.saturating_sub(aliasing_nullity);
                        union_log2_branch += aliasing_nullity as i32;
                    }
                }

                // First find one particular RS-valid codeword `base_sol_blocks` from `z_reps[0]`,
                // then enumerate ALL `1 << aliasing_nullity` distinct RS codewords `c_0 ^ span(fnk_basis)`!
                let mut base_particular: Option<(Vec<u8>, Vec<Vec<u8>>)> = None;
                for z_sol in &z_reps {
                    let mut corrected_blocks = working_bufs.clone();
                    let mut backsub_ok = true;
                    for bi in 0..num_blocks {
                        for (g_col, &b_idx) in active_basins.iter().enumerate() {
                            if z_sol[g_col] != 0 {
                                for &bit_stream_idx in &block_basin_flips[bi][b_idx] {
                                    let sym_idx = bit_stream_idx >> 3;
                                    let (_, bcol) = stream_to_block[sym_idx];
                                    corrected_blocks[bi][bcol] ^= 1u8 << (7 - (bit_stream_idx & 7));
                                }
                            }
                        }
                        if let Some(lb) = &local_blocks[bi] {
                            if lb.n_eb > 0 {
                                let rank_e = lb.pivots_e.len();
                                let mut adj_rhs = vec![0u8; rank_e];
                                for (r, slot) in adj_rhs.iter_mut().enumerate() {
                                    let row = lb.rows[r];
                                    let mut rhs = u8::from((row[RHS_WORD] & RHS_BIT) != 0);
                                    for (g_col, &zv) in z_sol.iter().enumerate() {
                                        if zv != 0 {
                                            let col = lb.n_eb + g_col;
                                            if (row[col >> 6] & (1u64 << (col & 63))) != 0 {
                                                rhs ^= 1;
                                            }
                                        }
                                    }
                                    *slot = rhs;
                                }
                                let costs_e: Vec<f32> =
                                    lb.erasure_stream_bits.iter().map(|&(_, c)| c).collect();
                                let Some(x_sol) = select_best_nullspace_assignment128(
                                    &lb.rows,
                                    &lb.pivots_e,
                                    &lb.frees_e,
                                    lb.n_eb,
                                    Some(&adj_rhs),
                                    &costs_e,
                                    6,
                                ) else {
                                    backsub_ok = false;
                                    break;
                                };
                                for (j, &xv) in x_sol.iter().enumerate() {
                                    if xv != 0 {
                                        let (bit_stream_idx, _) = lb.erasure_stream_bits[j];
                                        let sym_idx = bit_stream_idx >> 3;
                                        let (_, bcol) = stream_to_block[sym_idx];
                                        corrected_blocks[bi][bcol] ^=
                                            1u8 << (7 - (bit_stream_idx & 7));
                                    }
                                }
                            }
                        }
                    }
                    if !backsub_ok {
                        continue;
                    }
                    let mut all_syn_ok = true;
                    for bi in 0..num_blocks {
                        let mut verify_syn = [0u8; 68];
                        if !compute_syndromes(&corrected_blocks[bi], ec_len, &mut verify_syn) {
                            all_syn_ok = false;
                            break;
                        }
                    }
                    if all_syn_ok {
                        base_particular = Some((z_sol.clone(), corrected_blocks));
                        break;
                    }
                }
                let Some((ref z_anchor, ref particular_blocks)) = base_particular else {
                    continue;
                };

                let mut unique_accepted: Option<(DecodedQrPayload, RecoveryCertificate)> = None;
                let mut ambiguous_payloads = false;
                let coset_count = 1usize << aliasing_nullity;

                for coset_mask in 0..coset_count {
                    let mut corrected_blocks = particular_blocks.clone();
                    if coset_mask != 0 {
                        let mut delta_words = vec![0u64; num_cw_words];
                        for (j, (_, basis_w)) in fnk_basis.iter().enumerate() {
                            if ((coset_mask >> j) & 1) != 0 {
                                for (dst, &src) in delta_words.iter_mut().zip(basis_w.iter()) {
                                    *dst ^= src;
                                }
                            }
                        }
                        for (w_idx, &word) in delta_words.iter().enumerate() {
                            let mut w = word;
                            while w != 0 {
                                let tz = w.trailing_zeros() as usize;
                                let bit_stream_idx = (w_idx << 6) + tz;
                                if bit_stream_idx < total_bits {
                                    let (bi, bcol) = stream_to_block[bit_stream_idx >> 3];
                                    corrected_blocks[bi][bcol] ^= 1u8 << (7 - (bit_stream_idx & 7));
                                }
                                w &= w - 1;
                            }
                        }
                    }

                    // Verify every single RS block `0..num_blocks` passes exact GF(256) syndrome check!
                    let mut all_ok = true;
                    let mut data_codewords = Vec::with_capacity(layout.total_data_codewords);
                    let mut rs_traces = Vec::with_capacity(num_blocks);
                    let mut total_fixed = 0usize;

                    for bi in 0..num_blocks {
                        let (d_cnt, tot_cnt) = layout.block_spec(bi);
                        let mut verify_syn = [0u8; 68];
                        if !compute_syndromes(&corrected_blocks[bi], ec_len, &mut verify_syn) {
                            all_ok = false;
                            break;
                        }
                        let fixed = block_bufs[bi]
                            .iter()
                            .zip(corrected_blocks[bi].iter())
                            .filter(|&(a, b)| a != b)
                            .count();
                        total_fixed += fixed;
                        data_codewords.extend_from_slice(&corrected_blocks[bi][..d_cnt]);
                        rs_traces.push(RsBlockTrace {
                            block_index: bi,
                            total_codewords: tot_cnt,
                            data_codewords: d_cnt,
                            ec_codewords: ec_len,
                            corrected_errors: fixed,
                            method: "block-schur-quotient-nullspace",
                            success: true,
                        });
                    }
                    if !all_ok {
                        continue;
                    }

                    // Optical Anchor Agreement Gate: evaluate best anchor fit over `z_reps` compatible with coset
                    let mut best_anchor_agreement = 0.0_f32;
                    for z_eval in &z_reps {
                        let mut anchor_checked = 0usize;
                        let mut anchor_matched = 0usize;
                        for bit_stream_idx in 0..total_bits {
                            let (r_u8, c_u8) = coords[bit_stream_idx];
                            let r = usize::from(r_u8);
                            let c = usize::from(c_u8);
                            let cell = r * size + c;
                            let b_tag = cell_to_basin[cell];
                            let basin_was_slipped = b_tag != u8::MAX
                                && active_basins
                                    .iter()
                                    .position(|&ab| ab == usize::from(b_tag))
                                    .is_some_and(|col| z_eval[col] != 0);
                            let eff_raw = if basin_was_slipped {
                                basins[usize::from(b_tag)].shifted_grid.llr[cell]
                            } else {
                                base_grid.llr[cell]
                            };
                            if eff_raw.abs() >= 2.0 {
                                let obs_unmasked =
                                    u8::from(eff_raw < 0.0) ^ u8::from(mask_bit(fmt.mask, r, c));
                                let sym_idx = bit_stream_idx >> 3;
                                let (bi, bcol) = stream_to_block[sym_idx];
                                let rec_bit =
                                    (corrected_blocks[bi][bcol] >> (7 - (bit_stream_idx & 7))) & 1;
                                anchor_checked += 1;
                                if obs_unmasked == rec_bit {
                                    anchor_matched += 1;
                                }
                            }
                        }
                        let agree = if anchor_checked > 0 {
                            anchor_matched as f32 / anchor_checked as f32
                        } else {
                            1.0
                        };
                        if agree > best_anchor_agreement {
                            best_anchor_agreement = agree;
                        }
                    }
                    let _ = z_anchor;

                    let parity_budget = ParityBudgetDecomposition {
                        total_parity_bits: total_m,
                        erasure_rank_bits: r_e_total,
                        geometric_rank_bits: global_q.r_g,
                        verification_bits: total_rv_bits,
                        unobservable_basin_mask: unobs_mask,
                    };
                    let cert = RecoveryCertificate {
                        codimension_bits: eff_rv_branch,
                        nullity: total_k_dim,
                        benign_gauge_nullity,
                        aliasing_nullity,
                        witness_block_count: witness_cnt,
                        topological_rank_gain: topo_rank_gain,
                        geometric_distance_lb: min_geom_distance_lb,
                        union_bound_log2_fpr: union_log2_branch,
                        optical_anchor_agreement: best_anchor_agreement,
                        parity_budget,
                        dual_observability_margin_sq: 0.0,
                        optical_stability_radius: 0.0,
                        topological_codeword_gain: topo_cw_gain,
                        topological_separation_distance: topo_sep_dist,
                    };
                    let min_anchor_gate = if aliasing_nullity > 0 { 0.86 } else { 0.76 };
                    if cert.union_bound_log2_fpr > -20
                        || cert.optical_anchor_agreement < min_anchor_gate
                    {
                        continue;
                    }

                    let Some((
                        text,
                        raw_bytes,
                        segments,
                        structured_append,
                        fnc1_first,
                        fnc1_second,
                    )) = parse_iso18004_bitstream(&data_codewords, version)
                    else {
                        continue;
                    };

                    if let Some((prev_pay, _)) = &unique_accepted {
                        if prev_pay.data_codewords != data_codewords {
                            ambiguous_payloads = true;
                            break;
                        }
                        continue;
                    }

                    let mut unmasked_bits = vec![0u8; size * size];
                    for r in 0..size {
                        for c in 0..size {
                            let raw_bit = u8::from(base_grid.llr[r * size + c] < 0.0);
                            unmasked_bits[r * size + c] = if is_function_module(version, r, c) {
                                raw_bit
                            } else {
                                raw_bit ^ u8::from(mask_bit(fmt.mask, r, c))
                            };
                        }
                    }

                    unique_accepted = Some((
                        DecodedQrPayload {
                            text,
                            raw_bytes,
                            data_codewords,
                            version,
                            ec_level: fmt.ec_level,
                            mask: fmt.mask,
                            format_errors: fmt.hamming_errors,
                            total_rs_errors_corrected: total_fixed,
                            structured_append,
                            fnc1_first_position: fnc1_first,
                            fnc1_second_indicator: fnc1_second,
                            segments,
                            rs_blocks: rs_traces,
                            unmasked_bits,
                        },
                        cert,
                    ));
                }

                if !ambiguous_payloads {
                    if let Some(res) = unique_accepted {
                        if is_tier1 {
                            // If Tier 1 has strong fault-tolerant separation (`d >= 3`) AND strong
                            // optical anchor agreement (`>= 0.94`), return immediately; otherwise
                            // cross-check Tier 2 unpinned to guard against a corrupted pin!
                            if res.1.topological_separation_distance >= 3
                                && res.1.optical_anchor_agreement >= 0.94
                            {
                                return Some(res);
                            }
                            tier1_best = Some(res);
                        } else if let Some((p1, c1)) = tier1_best.take() {
                            if p1.data_codewords == res.0.data_codewords {
                                return Some((p1, c1));
                            } else if res.1.optical_anchor_agreement
                                >= c1.optical_anchor_agreement + 0.04
                            {
                                return Some(res);
                            } else if c1.optical_anchor_agreement
                                >= res.1.optical_anchor_agreement + 0.04
                            {
                                return Some((p1, c1));
                            }
                            // Competing Tier-1 vs Tier-2 distinct valid ISO payloads with tied anchor score -> reject!
                            return None;
                        } else {
                            return Some(res);
                        }
                    }
                }
            }

            if let Some(res) = tier1_best {
                return Some(res);
            }
        }
    }

    None
}

/// Recovers a `SoftGrid` suffering from single-seam OR multi-basin interior pinched-pleat (`[0 | ±1 | 0]`)
/// spatial phase cycle-slips across all `V1..=V40` (`1..=81` RS blocks).
#[inline]
pub fn try_disjoint_phase_slip_recovery(base_grid: &SoftGrid) -> Option<DecodedQrPayload> {
    try_disjoint_phase_slip_recovery_with_context(&ModuleOpticalContext::plain(base_grid), &[])
}

/// Unified Topological–Algebraic Phase-Slip Recovery accepting optional explicit `SurfaceFieldSolver`
/// Hodge/crease basin masks (`explicit_basin_masks`) and falling back smoothly to per-strip multi-basin
/// Schur Quotient coupling + oblique seam collar solving.
pub fn try_disjoint_phase_slip_recovery_with_context(
    ctx: &ModuleOpticalContext<'_>,
    explicit_basin_masks: &[Vec<u8>],
) -> Option<DecodedQrPayload> {
    let base_grid = ctx.base_grid;
    let size = base_grid.size;
    let ver = Version::from_matrix_size(size)?;
    let finder_guard = 8usize;
    let nf = size as f32;

    let build_shifted = |dr: isize, dc: isize| -> SoftGrid {
        let mut out = vec![0.0_f32; size * size];
        for r in 0..size {
            let sr = (r as isize + dr).clamp(0, (size - 1) as isize) as usize;
            for c in 0..size {
                let sc = (c as isize + dc).clamp(0, (size - 1) as isize) as usize;
                out[r * size + c] = base_grid.llr[sr * size + sc];
            }
        }
        SoftGrid { size, llr: out }
    };

    let shifts = [
        build_shifted(0, -1),
        build_shifted(0, 1),
        build_shifted(-1, 0),
        build_shifted(1, 0),
    ];

    // 1. Fast (< 0.14 ms) Oblique & Half-Plane Function-Verified Seam-Collar Splice (`<= 6` top candidates)
    let collar = 1.90 / nf;
    let mut ranked_seams: Vec<(i32, usize, usize, f32, f32, f32)> = Vec::with_capacity(64);
    for (s_idx, shifted) in shifts.iter().enumerate() {
        let dc_nonzero = s_idx < 2;
        let normals: &[(f32, f32)] = if dc_nonzero {
            &[(1.0, 0.0), (0.82, 0.57), (0.82, -0.57)]
        } else {
            &[(0.0, 1.0), (0.57, 0.82), (-0.57, 0.82)]
        };
        for (n_idx, &(nx, ny)) in normals.iter().enumerate() {
            let axis_bonus = if n_idx == 0 { 2i32 } else { 0 };
            for &hinge in &[0.44_f32, 0.50, 0.56, 0.62, 0.68, 0.74] {
                let seam = hinge - 0.5;
                let mut gain = 0i32;
                let mut tested_func = 0i32;
                for r in 0..size {
                    let v = (r as f32 + 0.5) / nf - 0.5;
                    for c in 0..size {
                        let in_finder = (r < finder_guard && c < finder_guard)
                            || (r < finder_guard && c + finder_guard >= size)
                            || (r + finder_guard >= size && c < finder_guard);
                        if in_finder {
                            continue;
                        }
                        let Some(gt) = fixed_function_bit(ver, r, c) else {
                            continue;
                        };
                        let u = (c as f32 + 0.5) / nf - 0.5;
                        if u * nx + v * ny - seam > collar {
                            tested_func += 1;
                            let b_ok = u8::from(base_grid.llr[r * size + c] < 0.0) == gt;
                            let s_ok = u8::from(shifted.llr[r * size + c] < 0.0) == gt;
                            gain += i32::from(s_ok) - i32::from(b_ok);
                        }
                    }
                }
                if gain >= 1 || (tested_func == 0 && n_idx == 0) {
                    ranked_seams.push((gain * 4 + axis_bonus, s_idx, n_idx, nx, ny, hinge));
                }
            }
        }
    }

    ranked_seams.sort_by_key(|a| core::cmp::Reverse(a.0));

    let mut per_dir_norm = [[0u8; 3]; 4];
    let mut tried = 0usize;
    for &(_score, s_idx, n_idx, nx, ny, hinge) in &ranked_seams {
        if tried >= 6 {
            break;
        }
        if per_dir_norm[s_idx][n_idx] >= 2 {
            continue;
        }
        per_dir_norm[s_idx][n_idx] += 1;
        tried += 1;
        let shifted = &shifts[s_idx];
        let seam = hinge - 0.5;
        let mut spliced = base_grid.llr.clone();
        for r in 0..size {
            let v = (r as f32 + 0.5) / nf - 0.5;
            for c in 0..size {
                let in_finder = (r < finder_guard && c < finder_guard)
                    || (r < finder_guard && c + finder_guard >= size)
                    || (r + finder_guard >= size && c < finder_guard);
                if in_finder || is_function_module(ver, r, c) {
                    continue;
                }
                let u = (c as f32 + 0.5) / nf - 0.5;
                let proj = u * nx + v * ny - seam;
                if proj.abs() <= collar {
                    spliced[r * size + c] = 0.0;
                } else if proj > collar {
                    spliced[r * size + c] = shifted.llr[r * size + c];
                }
            }
        }
        let trial = SoftGrid { size, llr: spliced };
        let trial_ctx = ModuleOpticalContext::with_ledger(&trial, ctx.ledger);
        if let Some(dec) = decode_soft_grid_with_context(&trial_ctx, false) {
            return Some(dec);
        }
    }

    // 2. Per-Strip Function-Module Observability Ranking (`< 4 us`) for Multi-Basin Schur Quotient Coupling
    if ver.0 >= 3 {
        let n_strips = if size >= 77 { 8usize } else { 4usize };
        let mut dir_scores = [(0i32, 0usize, [0i32; 8]); 4];
        for (s_idx, shifted) in shifts.iter().enumerate() {
            let dc_nonzero = s_idx < 2;
            let mut strip_gains = [0i32; 8];
            for r in 0..size {
                for c in 0..size {
                    let in_finder = (r < finder_guard && c < finder_guard)
                        || (r < finder_guard && c + finder_guard >= size)
                        || (r + finder_guard >= size && c < finder_guard);
                    if in_finder {
                        continue;
                    }
                    let Some(gt) = fixed_function_bit(ver, r, c) else {
                        continue;
                    };
                    let strip = if dc_nonzero {
                        (c * n_strips) / size
                    } else {
                        (r * n_strips) / size
                    };
                    let b_ok = u8::from(base_grid.llr[r * size + c] < 0.0) == gt;
                    let s_ok = u8::from(shifted.llr[r * size + c] < 0.0) == gt;
                    strip_gains[strip.min(n_strips - 1)] += i32::from(s_ok) - i32::from(b_ok);
                }
            }
            // Sum ONLY positive strip gains so an interior pleat `[0 | +gain | -loss]` is NEVER cancelled out!
            let pos_gain: i32 = strip_gains[..n_strips].iter().filter(|&&g| g > 0).sum();
            dir_scores[s_idx] = (pos_gain, s_idx, strip_gains);
        }
        dir_scores.sort_by_key(|a| core::cmp::Reverse(a.0));

        // 2a. Explicit `SurfaceFieldSolver` Hodge / Crease Topological Basins on top positive-gain shift direction!
        if !explicit_basin_masks.is_empty() && explicit_basin_masks.len() <= 12 {
            let max_explicit_dirs = if ver.0 <= 10 { 2usize } else { 1usize };
            for &(pos_gain, s_idx, _) in dir_scores.iter().take(max_explicit_dirs) {
                if pos_gain < 1 && s_idx != dir_scores[0].1 {
                    continue;
                }
                if ver.0 > 14 && pos_gain < 2 {
                    continue;
                }
                let cands: Vec<DisjointBasinCandidate<'_>> = explicit_basin_masks
                    .iter()
                    .map(|m| DisjointBasinCandidate {
                        mask: m,
                        shifted_grid: &shifts[s_idx],
                    })
                    .collect();
                if let Some(dec) = decode_coupled_disjoint_basins_with_context(ctx, &cands) {
                    return Some(dec);
                }
            }
        }

        // 2b. Top-2 positive-gain Multi-Basin Schur Quotient Solve (`[0 | ±1 | 0]` pleats across `1..=81` blocks)!
        let min_pos_gain = if ver.0 > 24 { 2 } else { 1 };
        for &(pos_gain, s_idx, strip_gains) in dir_scores.iter().take(2) {
            if pos_gain >= min_pos_gain {
                let shifted = &shifts[s_idx];
                let dc_nonzero = s_idx < 2;
                let mut masks = vec![vec![0u8; size * size]; n_strips];
                for r in 0..size {
                    for c in 0..size {
                        let in_finder = (r < finder_guard && c < finder_guard)
                            || (r < finder_guard && c + finder_guard >= size)
                            || (r + finder_guard >= size && c < finder_guard);
                        if !in_finder {
                            let strip = if dc_nonzero {
                                (c * n_strips) / size
                            } else {
                                (r * n_strips) / size
                            };
                            masks[strip.min(n_strips - 1)][r * size + c] = 1;
                        }
                    }
                }
                let mut strip_topo = TopologicalConstraintSet::empty();
                for (si, &sg) in strip_gains[..n_strips].iter().enumerate() {
                    if sg <= -2 {
                        strip_topo.pin_zero(si);
                    }
                }
                let strip_ctx = (*ctx).with_topological_code(strip_topo);
                let cands: Vec<DisjointBasinCandidate<'_>> = masks
                    .iter()
                    .map(|m| DisjointBasinCandidate {
                        mask: m,
                        shifted_grid: shifted,
                    })
                    .collect();
                if let Some(dec) = decode_coupled_disjoint_basins_with_context(&strip_ctx, &cands) {
                    return Some(dec);
                }
            }
        }
    }

    None
}

/// Diagnostic report quantifying GASI Interleaved Geometric Observability (`rank(\pi G_joint)`)
/// across all 8 ISO/IEC 18004 data masks (`0..=7`) for a given `(Version, EcLevel, visual_modules)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskObservabilityEntry {
    pub mask: u8,
    /// Coupled multi-block spatial rank across 4 horizontal-shift strips (`0..=4`).
    pub horizontal_slip_rank: u8,
    /// Coupled multi-block spatial rank across 4 vertical-shift strips (`0..=4`).
    pub vertical_slip_rank: u8,
}

/// Evaluates how strongly a synthesized QR matrix (`size * size`, `0/1` visual modules) renders
/// 4 horizontal and 4 vertical disjoint phase basins algebraically observable across its interleaved RS blocks.
pub fn evaluate_matrix_geometric_observability(
    version: Version,
    ec_level: EcLevel,
    mask: u8,
    visual_modules: &[u8],
) -> Option<MaskObservabilityEntry> {
    let size = version.matrix_size();
    if visual_modules.len() < size * size {
        return None;
    }
    let layout = BlockLayout::for_version(version, ec_level);
    let num_blocks = layout.total_blocks;
    let ec_len = layout.ec_per_block;
    let block_m = ec_len * 8;
    let coords = zigzag_data_coords(version);
    if coords.len() < layout.total_codewords * 8 {
        return None;
    }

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

    let measure_axis_rank = |horizontal: bool| -> u8 {
        let mut q_basis = GlobalSpatialQuotientBasis::new(4);
        for bi in 0..num_blocks {
            let (_, tot_len) = layout.block_spec(bi);
            let mut rows_b = vec![[0u64; 2]; block_m];
            let mut any_hit = false;
            for bit_stream_idx in 0..(layout.total_codewords * 8) {
                let sym_idx = bit_stream_idx >> 3;
                let (b_owner, bcol) = stream_to_block[sym_idx];
                if b_owner != bi {
                    continue;
                }
                let (r_u8, c_u8) = coords[bit_stream_idx];
                let r = usize::from(r_u8);
                let c = usize::from(c_u8);
                if (r < 8 && c < 8) || (r < 8 && c + 8 >= size) || (r + 8 >= size && c < 8) {
                    continue;
                }
                let (sr, sc) = if horizontal {
                    (r, c.saturating_sub(1))
                } else {
                    (r.saturating_sub(1), c)
                };
                let base_unmasked = visual_modules[r * size + c] ^ u8::from(mask_bit(mask, r, c));
                let shift_unmasked =
                    visual_modules[sr * size + sc] ^ u8::from(mask_bit(mask, r, c));
                if base_unmasked != shift_unmasked {
                    let strip = if horizontal {
                        (c * 4) / size
                    } else {
                        (r * 4) / size
                    }
                    .min(3);
                    let bit_mask = 1u8 << (7 - (bit_stream_idx & 7));
                    let rs_pos = tot_len - 1 - bcol;
                    xor_bit_syndrome_into_rows128(
                        &mut rows_b,
                        0,
                        ec_len,
                        rs_pos,
                        bit_mask,
                        0,
                        1u64 << strip,
                    );
                    any_hit = true;
                }
            }
            if any_hit {
                for row in &rows_b {
                    q_basis.fold_quotient_row(row[0] & 0xF);
                }
            }
        }
        q_basis.r_g as u8
    };

    Some(MaskObservabilityEntry {
        mask,
        horizontal_slip_rank: measure_axis_rank(true),
        vertical_slip_rank: measure_axis_rank(false),
    })
}
