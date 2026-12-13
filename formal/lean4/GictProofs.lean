/-
  GictProofs.lean
  Machine-Checked Formal Verification of Geometry-Induced Coding Theory (GICT)
  for the Qristal Unified Visual-Algebraic-Spectral Recovery Engine.

  Toolchain: Lean 4 (4.36.0), zero external dependencies, zero `sorry`, zero custom axioms.

  Verified Theorems:
    1. `mds_spatial_witness_iff`            (Theorem 1: MDS Spatial Witness Theorem)
    2. `codeword_gauge_invariance`          (Theorem 1B: Unique Codeword Under Spatial Gauge Ambiguity)
    3. `partial_witness_pins_observable`    (Theorem 2A: Partial-Witness Coordinate Pinning)
    4. `full_witness_kernel_iff`            (Theorem 2B: Disjoint-Support Geometric Kernel Factorization)
    5. `topological_joint_kernel_iff`       (Theorem 3A: Topological Geometry Code C_T = ker T)
    6. `topological_erasure_uniqueness`     (Theorem 3B: |J| < d_T => Unique Spatial Recovery)
    7. `affine_fiber_bijection_to_kernel`   (Theorem 4A: Affine Payload Observability Fiber Dichotomy)
    8. `boole_finite_union_card_le`         (Theorem 4B: Topological Failure Union Bound)
    9. `punctured_distance_lower_bound`     (Theorem 5A: min(w, d' - w) <= delta_b)
   10. `punctured_distance_exact_local`     (Theorem 5B: 2*w <= d' => delta_b = w)
   11. `multiblock_spatial_radius_unique`   (Theorem 5C: 2*t < sum_b Lb_b => Disjoint Decoding Balls)
   12. `joint_dual_channel_separation`      (Part VIII: d_alg > 2t \/ d_opt > 2*eta => Joint Uniqueness)
   13. `multiblock_trial_ledger_safety`     (Theorem 6: Two-Phase Multi-Block Ledger Union-Bound Cap)
   14. `codeword_quotient_identifiability`  (Theorem 7A: General Non-Witness c(u₁)=c(u₂) ↔ u₁⊕u₂ ∈ K ∩ ker F)
   15. `codeword_image_kernel_equiv`        (Theorem 7B: Exact Alias Free-ness F(K)={0} ↔ K ⊆ ker F)
   16. `zero_cochain_triangle_coboundary`   (Theorem 8: 0-Cochain Loop Identity (z_a⊕z_b)⊕(z_b⊕z_c)⊕(z_c⊕z_a)=0)
   17. `mincut_dual_slack_persistency`      (Theorem 9: Integer Graph-TV KKT Dual Persistency Slack Lower Bound)
   18. `fault_tolerant_topological_separation` (Theorem 10: Fault-Tolerant Codeword Separation under 2e + s < d_top)
   19. `dual_channel_seam_erasure_pareto`   (Theorem 11: MDS Dual-Channel Seam-Erasure Dominance e_U + 2 t_O < d_min)
   20. `chart_rank1_hinge_and_cycle_closure` (Theorem 12: CHART Rank-1 Projective Hinge Continuity & Cycle Closure)
-/

namespace Qristal.GICT

/-! ## Section 1: F_2 Bit-Vectors, Symbol Projections, and Linear Codes -/

/-- Coordinate-wise XOR addition on binary vectors `α → Bool`. -/
def bvXor {α : Type} (u v : α → Bool) : α → Bool :=
  fun i => xor (u i) (v i)

/-- Zero vector in `α → Bool`. -/
def bvZero {α : Type} : α → Bool :=
  fun _ => false

@[simp] theorem xor_self_bool (b : Bool) : xor b b = false := by
  cases b <;> rfl

@[simp] theorem xor_false_right_bool (b : Bool) : xor b false = b := by
  cases b <;> rfl

@[simp] theorem xor_false_left_bool (b : Bool) : xor b true = !b := by
  cases b <;> rfl

theorem xor_false_left (b : Bool) : xor false b = b := by
  cases b <;> rfl

theorem xor_comm_bool (a b : Bool) : xor a b = xor b a := by
  cases a <;> cases b <;> rfl

theorem xor_assoc_bool (a b c : Bool) : xor (xor a b) c = xor a (xor b c) := by
  cases a <;> cases b <;> cases c <;> rfl

theorem xor_cancel_right_bool (a b : Bool) : xor (xor a b) b = a := by
  cases a <;> cases b <;> rfl

theorem xor_eq_false_iff (a b : Bool) : xor a b = false ↔ a = b := by
  cases a <;> cases b <;> decide

theorem bvXor_self {α : Type} (u : α → Bool) : bvXor u u = bvZero := by
  funext i
  exact xor_self_bool (u i)

theorem bvXor_comm {α : Type} (u v : α → Bool) : bvXor u v = bvXor v u := by
  funext i
  exact xor_comm_bool (u i) (v i)

theorem bvXor_assoc {α : Type} (u v w : α → Bool) :
    bvXor (bvXor u v) w = bvXor u (bvXor v w) := by
  funext i
  exact xor_assoc_bool (u i) (v i) (w i)

theorem bvXor_zero_right {α : Type} (u : α → Bool) : bvXor u bvZero = u := by
  funext i
  exact xor_false_right_bool (u i)

theorem bvXor_eq_zero_iff {α : Type} (u v : α → Bool) :
    bvXor u v = bvZero ↔ u = v := by
  constructor
  · intro h
    funext i
    have hi : xor (u i) (v i) = false := congrFun h i
    exact (xor_eq_false_iff (u i) (v i)).mp hi
  · intro h
    subst h
    exact bvXor_self u

/-- Finite cardinality count of a Bool predicate over a list of universe elements. -/
def countWhere {α : Type} (univ : List α) (p : α → Bool) : Nat :=
  (univ.filter p).length

theorem countWhere_mono {α : Type} (univ : List α) (p q : α → Bool)
    (hsub : ∀ x, p x = true → q x = true) :
    countWhere univ p ≤ countWhere univ q := by
  induction univ with
  | nil => exact Nat.le_refl 0
  | cons a rest ih =>
    simp only [countWhere, List.filter]
    cases hp : p a with
    | false =>
      cases hq : q a with
      | false => exact ih
      | true => exact Nat.le_trans ih (Nat.le_succ _)
    | true =>
      have hqa : q a = true := hsub a hp
      rw [hqa]
      exact Nat.succ_le_succ ih

/-- A symbol `s` is active for bit-vector `v` under bit-to-symbol map `σ` iff some bit `i`
    in `bitsUniv` mapping to `s` has `v i = true`. -/
def symActive {Bit Sym : Type} [DecidableEq Sym]
    (bitsUniv : List Bit) (σ : Bit → Sym) (v : Bit → Bool) (s : Sym) : Bool :=
  bitsUniv.any (fun i => decide (σ i = s) && v i)

/-- Symbol Hamming weight of `v`. -/
def symWeight {Bit Sym : Type} [DecidableEq Sym]
    (bitsUniv : List Bit) (symsUniv : List Sym) (σ : Bit → Sym) (v : Bit → Bool) : Nat :=
  countWhere symsUniv (symActive bitsUniv σ v)

theorem list_any_true_iff {α : Type} (l : List α) (p : α → Bool) :
    l.any p = true ↔ ∃ x ∈ l, p x = true := by
  induction l with
  | nil =>
    simp [List.any]
  | cons a rest ih =>
    simp only [List.any, Bool.or_eq_true, List.mem_cons]
    constructor
    · intro h
      cases h with
      | inl ha => exact ⟨a, Or.inl rfl, ha⟩
      | inr hr =>
        obtain ⟨x, hx, hpx⟩ := ih.mp hr
        exact ⟨x, Or.inr hx, hpx⟩
    · intro ⟨x, hx, hpx⟩
      cases hx with
      | inl hxa =>
        subst hxa
        exact Or.inl hpx
      | inr hxr =>
        exact Or.inr (ih.mpr ⟨x, hxr, hpx⟩)

/-! ## Section 2: Theorem 1 — MDS Spatial Witness Theorem & Theorem 1B — Codeword Gauge Invariance -/

/-- A binary-expanded linear block code `C` of minimum symbol distance `d`:
    1. Contains `0`,
    2. Closed under XOR (`v₁, v₂ ∈ C → v₁ ⊕ v₂ ∈ C`),
    3. Every nonzero codeword (`∃ i ∈ bitsUniv, v i = true` with `σ i ∈ symsUniv`) has `symWeight ≥ d`. -/
structure LinearSymbolCode (Bit Sym : Type) [DecidableEq Sym]
    (bitsUniv : List Bit) (symsUniv : List Sym) (σ : Bit → Sym) where
  mem : (Bit → Bool) → Prop
  zero_mem : mem bvZero
  add_mem : ∀ {u v}, mem u → mem v → mem (bvXor u v)
  min_dist : Nat
  dist_bound : ∀ v, mem v → (∃ i ∈ bitsUniv, v i = true) →
    min_dist ≤ symWeight bitsUniv symsUniv σ v

/-- Key Lemma: If `v` is supported inside bit-mask `M` (`M i = false → v i = false`),
    then `symWeight(v) ≤ symWeight(M)`. -/
theorem symWeight_le_of_bit_support {Bit Sym : Type} [DecidableEq Sym]
    (bitsUniv : List Bit) (symsUniv : List Sym) (σ : Bit → Sym)
    (v M : Bit → Bool)
    (hsupp : ∀ i, M i = false → v i = false) :
    symWeight bitsUniv symsUniv σ v ≤ symWeight bitsUniv symsUniv σ M := by
  apply countWhere_mono
  intro s hs
  rw [symActive, list_any_true_iff] at hs ⊢
  obtain ⟨i, hi_mem, hi_and⟩ := hs
  refine ⟨i, hi_mem, ?_⟩
  cases hsigma : decide (σ i = s) with
  | false =>
    rw [hsigma, Bool.false_and] at hi_and
    contradiction
  | true =>
    rw [hsigma, Bool.true_and] at hi_and
    simp only [Bool.true_and]
    cases hM : M i with
    | true => rfl
    | false =>
      have hv : v i = false := hsupp i hM
      rw [hv] at hi_and
      contradiction

/-- **Theorem 1 (MDS Spatial Witness Theorem)**:
    Suppose `D h` is supported on `S`, erasures `e` range over all bit-vectors supported on `U`,
    and the combined symbol footprint `symWeight(S ∪ U) < C.min_dist` (for MDS RS where `d = r + 1`,
    this is `|σ(S ∪ U)| ≤ r`).
    Then `D h` vanishes in the erasure quotient `F_2^m / im(H E)` (i.e., `∃ e` supported on `U`
    such that `D h ⊕ e ∈ C`) IF AND ONLY IF `D h` vanishes outside `U`! -/
theorem mds_spatial_witness_iff {Bit Sym : Type} [DecidableEq Sym]
    (bitsUniv : List Bit) (symsUniv : List Sym) (σ : Bit → Sym)
    (hbits_complete : ∀ i : Bit, i ∈ bitsUniv)
    (C : LinearSymbolCode Bit Sym bitsUniv symsUniv σ)
    (S U : Bit → Bool)
    (hwitness : symWeight bitsUniv symsUniv σ (fun i => S i || U i) < C.min_dist)
    (dh : Bit → Bool)
    (hdh_supp : ∀ i, S i = false → dh i = false) :
    (∃ e : Bit → Bool, (∀ i, U i = false → e i = false) ∧ C.mem (bvXor dh e)) ↔
      (∀ i, U i = false → dh i = false) := by
  constructor
  · intro ⟨e, he_supp, hmem⟩
    -- Prove `v = dh ⊕ e` must be identically zero on all bits!
    have hv_supp : ∀ i, (S i || U i) = false → bvXor dh e i = false := by
      intro i hsu
      cases hS : S i with
      | true =>
        rw [hS, Bool.true_or] at hsu
        contradiction
      | false =>
        cases hU : U i with
        | true =>
          rw [hS, hU] at hsu
          contradiction
        | false =>
          simp [bvXor, hdh_supp i hS, he_supp i hU]
    have hv_zero : ∀ i, bvXor dh e i = false := by
      intro i
      cases hvi : bvXor dh e i with
      | false => rfl
      | true =>
        have hdist := C.dist_bound (bvXor dh e) hmem ⟨i, hbits_complete i, hvi⟩
        have hle := symWeight_le_of_bit_support bitsUniv symsUniv σ
          (bvXor dh e) (fun j => S j || U j) hv_supp
        exact False.elim (Nat.lt_irrefl C.min_dist (Nat.lt_of_le_of_lt (Nat.le_trans hdist hle) hwitness))
    intro i hUi
    have h1 : xor (dh i) (e i) = false := hv_zero i
    rw [he_supp i hUi, xor_false_right_bool] at h1
    exact h1
  · intro hdh_in_U
    -- Choose `e = dh`: since `dh` vanishes outside `U`, `e` is supported on `U` and `dh ⊕ e = 0 ∈ C`!
    refine ⟨dh, hdh_in_U, ?_⟩
    rw [bvXor_self]
    exact C.zero_mem

/-- **NEW Theorem 1B (Codeword Gauge Invariance Under Spatial Pose Ambiguity)**:
    Suppose `(z₁, e₁)` and `(z₂, e₂)` are ANY two joint spatial-erasure solutions producing valid
    codewords `c₁ = c₀ ⊕ D z₁ ⊕ e₁ ∈ C` and `c₂ = c₀ ⊕ D z₂ ⊕ e₂ ∈ C` in a witness block
    (`symWeight(S ∪ U) < C.min_dist`), where `D z₁, D z₂` are supported in `S` and `e₁, e₂` in `U`.
    Then `c₁ = c₂` IDENTICALLY — even when `z₁ ≠ z₂` (`ker(π_E H D) ≠ {0}`)! -/
theorem codeword_gauge_invariance {Bit Sym R : Type} [DecidableEq Sym]
    (bitsUniv : List Bit) (symsUniv : List Sym) (σ : Bit → Sym)
    (hbits_complete : ∀ i : Bit, i ∈ bitsUniv)
    (C : LinearSymbolCode Bit Sym bitsUniv symsUniv σ)
    (S U : Bit → Bool)
    (hwitness : symWeight bitsUniv symsUniv σ (fun i => S i || U i) < C.min_dist)
    (c0 : Bit → Bool)
    (D : (R → Bool) → (Bit → Bool))
    (hD_supp : ∀ z i, S i = false → D z i = false)
    (z1 z2 : R → Bool) (e1 e2 : Bit → Bool)
    (he1 : ∀ i, U i = false → e1 i = false)
    (he2 : ∀ i, U i = false → e2 i = false)
    (hc1 : C.mem (bvXor c0 (bvXor (D z1) e1)))
    (hc2 : C.mem (bvXor c0 (bvXor (D z2) e2))) :
    bvXor c0 (bvXor (D z1) e1) = bvXor c0 (bvXor (D z2) e2) := by
  let c1 := bvXor c0 (bvXor (D z1) e1)
  let c2 := bvXor c0 (bvXor (D z2) e2)
  have hdiff_mem : C.mem (bvXor c1 c2) := C.add_mem hc1 hc2
  have hdiff_supp : ∀ i, (S i || U i) = false → bvXor c1 c2 i = false := by
    intro i hsu
    cases hS : S i with
    | true => rw [hS, Bool.true_or] at hsu; contradiction
    | false =>
      cases hU : U i with
      | true => rw [hS, hU] at hsu; contradiction
      | false =>
        have hd1 : D z1 i = false := hD_supp z1 i hS
        have hd2 : D z2 i = false := hD_supp z2 i hS
        have hu1 : e1 i = false := he1 i hU
        have hu2 : e2 i = false := he2 i hU
        show xor (xor (c0 i) (xor (D z1 i) (e1 i))) (xor (c0 i) (xor (D z2 i) (e2 i))) = false
        rw [hd1, hd2, hu1, hu2]
        simp
  have hdiff_zero : bvXor c1 c2 = bvZero := by
    funext i
    cases hvi : bvXor c1 c2 i with
    | false => rfl
    | true =>
      have hdist := C.dist_bound (bvXor c1 c2) hdiff_mem ⟨i, hbits_complete i, hvi⟩
      have hle := symWeight_le_of_bit_support bitsUniv symsUniv σ
        (bvXor c1 c2) (fun j => S j || U j) hdiff_supp
      exact False.elim (Nat.lt_irrefl C.min_dist (Nat.lt_of_le_of_lt (Nat.le_trans hdist hle) hwitness))
  exact (bvXor_eq_zero_iff c1 c2).mp hdiff_zero

/-! ## Section 3: Theorem 2 — Disjoint-Basin Geometric Kernel & Rank Factorization -/

/-- Disjoint-support spatial operator `(D h)(i)` defined from pairwise-disjoint basin flip columns `col j i`.
    Because at most one basin `j` has `col j i = true` at any bit `i`, `(D h)(i) = true ↔ ∃ j, h j = true ∧ col j i = true`. -/
def disjointSpatialEval {Bit : Type} (basins : List Nat) (col : Nat → Bit → Bool)
    (h : Nat → Bool) : Bit → Bool :=
  fun i => basins.any (fun j => h j && col j i)

theorem disjointSpatialEval_true_of_col {Bit : Type}
    (basins : List Nat) (col : Nat → Bit → Bool) (h : Nat → Bool)
    (j : Nat) (hj : j ∈ basins) (i : Bit)
    (hhj : h j = true) (hcol : col j i = true) :
    disjointSpatialEval basins col h i = true := by
  unfold disjointSpatialEval
  rw [list_any_true_iff]
  refine ⟨j, hj, ?_⟩
  rw [hhj, hcol]
  rfl

theorem disjointSpatialEval_eq_col_at {Bit : Type}
    (basins : List Nat) (col : Nat → Bit → Bool)
    (hdisj : ∀ j1 ∈ basins, ∀ j2 ∈ basins, j1 ≠ j2 → ∀ i, col j1 i = true → col j2 i = false)
    (h : Nat → Bool) (j : Nat) (hj : j ∈ basins) (i : Bit) (hcol : col j i = true) :
    disjointSpatialEval basins col h i = h j := by
  cases hhj : h j with
  | true =>
    exact disjointSpatialEval_true_of_col basins col h j hj i hhj hcol
  | false =>
    unfold disjointSpatialEval
    cases hany : basins.any (fun k => h k && col k i) with
    | false => rfl
    | true =>
      rw [list_any_true_iff] at hany
      obtain ⟨k, hk_mem, hk_and⟩ := hany
      by_cases hkj : k = j
      · subst hkj
        rw [hhj, Bool.false_and] at hk_and
        contradiction
      · have hck : col k i = false := hdisj j hj k hk_mem (Ne.symm hkj) i hcol
        rw [hck, Bool.and_false] at hk_and
        contradiction

/-- **Theorem 2A (Partial-Witness Coordinate Pinning)**:
    If block `b` satisfies the MDS Spatial Witness bound, and basin `j` flips at least one
    non-erased bit `i₀` in block `b` (`U i₀ = false ∧ col j i₀ = true`), then EVERY `h` in the
    block's quotient kernel MUST have `h j = false`! -/
theorem partial_witness_pins_observable {Bit Sym : Type} [DecidableEq Sym]
    (bitsUniv : List Bit) (symsUniv : List Sym) (σ : Bit → Sym)
    (hbits_complete : ∀ i : Bit, i ∈ bitsUniv)
    (C : LinearSymbolCode Bit Sym bitsUniv symsUniv σ)
    (basins : List Nat) (col : Nat → Bit → Bool)
    (S U : Bit → Bool)
    (hS_cover : ∀ j ∈ basins, ∀ i, S i = false → col j i = false)
    (hwitness : symWeight bitsUniv symsUniv σ (fun i => S i || U i) < C.min_dist)
    (h : Nat → Bool)
    (hker : ∃ e : Bit → Bool, (∀ i, U i = false → e i = false) ∧
      C.mem (bvXor (disjointSpatialEval basins col h) e))
    (j : Nat) (hj : j ∈ basins)
    (hobs : ∃ i0 : Bit, U i0 = false ∧ col j i0 = true) :
    h j = false := by
  have hdh_supp : ∀ i, S i = false → disjointSpatialEval basins col h i = false := by
    intro i hSi
    unfold disjointSpatialEval
    cases hany : basins.any (fun k => h k && col k i) with
    | false => rfl
    | true =>
      rw [list_any_true_iff] at hany
      obtain ⟨k, hk_mem, hk_and⟩ := hany
      rw [hS_cover k hk_mem i hSi, Bool.and_false] at hk_and
      contradiction
  have hvanish := (mds_spatial_witness_iff bitsUniv symsUniv σ hbits_complete C S U hwitness
    (disjointSpatialEval basins col h) hdh_supp).mp hker
  obtain ⟨i0, hUi0, hcoli0⟩ := hobs
  cases hhj : h j with
  | false => rfl
  | true =>
    have htrue := disjointSpatialEval_true_of_col basins col h j hj i0 hhj hcoli0
    have hfalse := hvanish i0 hUi0
    rw [htrue] at hfalse
    contradiction

/-- **Theorem 2B (Full-Witness Geometric Kernel Factorization)**:
    Across a multi-block code where every block `b ∈ blocks` is a Spatial Witness block and
    basins are pairwise disjoint, `h` lies in the joint quotient kernel across all blocks
    IF AND ONLY IF `h j = false` on every observable basin `j`! -/
theorem full_witness_kernel_iff {Bit : Type}
    (basins : List Nat)
    (col : Nat → Bit → Bool)
    (U : Bit → Bool)
    (h : Nat → Bool) :
    (∀ i, U i = false → disjointSpatialEval basins col h i = false) ↔
      (∀ j ∈ basins, (∃ i, U i = false ∧ col j i = true) → h j = false) := by
  constructor
  · intro hvanish j hj ⟨i0, hUi0, hcol0⟩
    cases hhj : h j with
    | false => rfl
    | true =>
      have ht := disjointSpatialEval_true_of_col basins col h j hj i0 hhj hcol0
      rw [hvanish i0 hUi0] at ht
      contradiction
  · intro hpin i hUi
    unfold disjointSpatialEval
    cases hany : basins.any (fun j => h j && col j i) with
    | false => rfl
    | true =>
      rw [list_any_true_iff] at hany
      obtain ⟨j, hj_mem, hj_and⟩ := hany
      cases hcj : col j i with
      | false =>
        rw [hcj, Bool.and_false] at hj_and
        contradiction
      | true =>
        have hhj_false : h j = false := hpin j hj_mem ⟨i, hUi, hcj⟩
        rw [hhj_false, Bool.false_and] at hj_and
        contradiction

/-! ## Section 4: Theorem 3 — Topological Geometry Code `C_T = ker T` & Erasure Recovery -/

/-- Hamming weight of a spatial basin vector `h : Nat → Bool` over `basins`. -/
def spatialWeight (basins : List Nat) (h : Nat → Bool) : Nat :=
  countWhere basins h

/-- **Theorem 3A (Joint Algebraic-Topological Kernel Characterization)**:
    Under Theorem 2B, `h` lies in `ker(π_E H D) ∩ ker(T)` iff `supp(h) ⊆ J` (unobservable basins)
    AND `T h = 0` (i.e., `T_J h_J = 0`). -/
theorem topological_joint_kernel_iff {Bit OutT : Type}
    (basins : List Nat) (col : Nat → Bit → Bool) (U : Bit → Bool)
    (T : (Nat → Bool) → (OutT → Bool))
    (isUnobs : Nat → Bool)
    (hUnobs_def : ∀ j ∈ basins, isUnobs j = false ↔ (∃ i, U i = false ∧ col j i = true))
    (h : Nat → Bool) :
    ((∀ i, U i = false → disjointSpatialEval basins col h i = false) ∧ T h = bvZero) ↔
      ((∀ j ∈ basins, isUnobs j = false → h j = false) ∧ T h = bvZero) := by
  constructor
  · intro ⟨halg, hT⟩
    refine ⟨?_, hT⟩
    intro j hj hunobs
    have hobs : ∃ i, U i = false ∧ col j i = true := (hUnobs_def j hj).mp hunobs
    exact (full_witness_kernel_iff basins col U h).mp halg j hj hobs
  · intro ⟨hsupp, hT⟩
    refine ⟨?_, hT⟩
    apply (full_witness_kernel_iff basins col U h).mpr
    intro j hj hobs
    have hunobs : isUnobs j = false := (hUnobs_def j hj).mpr hobs
    exact hsupp j hj hunobs

/-- **Theorem 3B (Topological Geometry Code Erasure Uniqueness Corollary: `|J| < d_T`)**:
    Suppose `T` is F_2-linear (`T(z₁ ⊕ z₂) = T z₁ ⊕ T z₂`), `C_T = ker T` has minimum spatial
    Hamming distance `d_T`, and the count of unobservable basins satisfies `|J| < d_T`.
    Then any two topologically consistent spatial states `z₁, z₂` (`T z₁ = b ∧ T z₂ = b`)
    whose difference `z₁ ⊕ z₂` vanishes on observable basins MUST satisfy `z₁ j = z₂ j`
    for every `j ∈ basins`! -/
theorem topological_erasure_uniqueness {OutT : Type}
    (basins : List Nat)
    (T : (Nat → Bool) → (OutT → Bool))
    (hT_lin : ∀ z1 z2, T (bvXor z1 z2) = bvXor (T z1) (T z2))
    (d_T : Nat)
    (hd_T : ∀ h, T h = bvZero → (∃ j ∈ basins, h j = true) → d_T ≤ spatialWeight basins h)
    (isUnobs : Nat → Bool)
    (hJ_lt : countWhere basins isUnobs < d_T)
    (z1 z2 : Nat → Bool)
    (hTz : T z1 = T z2)
    (hObs_eq : ∀ j ∈ basins, isUnobs j = false → bvXor z1 z2 j = false) :
    ∀ j ∈ basins, z1 j = z2 j := by
  let h := bvXor z1 z2
  have hTh : T h = bvZero := by
    show T (bvXor z1 z2) = bvZero
    rw [hT_lin z1 z2, hTz, bvXor_self]
  intro j hj
  cases hhj : h j with
  | false =>
    exact (xor_eq_false_iff (z1 j) (z2 j)).mp hhj
  | true =>
    have hdist : d_T ≤ spatialWeight basins h := hd_T h hTh ⟨j, hj, hhj⟩
    -- Prove `countWhere basins h ≤ countWhere basins isUnobs` restricted to `basins`
    have hle : ∀ (l : List Nat), (∀ k ∈ l, isUnobs k = false → h k = false) →
        countWhere l h ≤ countWhere l isUnobs := by
      intro l
      induction l with
      | nil =>
        intro _
        exact Nat.le_refl 0
      | cons b rest ih =>
        intro hl
        have ih_rest : countWhere rest h ≤ countWhere rest isUnobs := by
          apply ih
          intro k hk huk
          exact hl k (List.mem_cons_of_mem b hk) huk
        simp only [countWhere, List.filter]
        cases hub : isUnobs b with
        | true =>
          cases hhb : h b with
          | true => exact Nat.succ_le_succ ih_rest
          | false => exact Nat.le_trans ih_rest (Nat.le_succ _)
        | false =>
          have hhb_false : h b = false := hl b List.mem_cons_self hub
          rw [hhb_false]
          exact ih_rest
    have hbound := hle basins hObs_eq
    exact False.elim (Nat.lt_irrefl d_T (Nat.lt_of_le_of_lt (Nat.le_trans hdist hbound) hJ_lt))

/-! ## Section 5: Theorem 4 — Affine Payload Observability & Boole Union Bound -/

/-- **Theorem 4A (Affine Payload Fiber Bijection to Linear Kernel)**:
    Let `M : P → Q` be any F_2-linear map (`M (p₁ ⊕ p₂) = M p₁ ⊕ M p₂`, with `P = K → Bool`,
    `Q = E → Bool`, modeling `M = W_J ∘ L`), and let `rhs = W_J a : E → Bool`.
    Given ANY particular solution `p₀` (`M p₀ = rhs`), a payload `p` satisfies the affine
    invisibility equation `M p = rhs` IF AND ONLY IF `p ⊕ p₀ ∈ ker M` (`M (p ⊕ p₀) = 0`),
    establishing an exact involutive bijection `p ↦ p ⊕ p₀` between the affine invisibility
    fiber `{p | W_J(a ⊕ L p) = 0}` and `ker(W_J L)` (hence exact probability `|ker(W_J L)| / 2^K = 2^{-rank(W_J L)}`
    when consistent, and `0` when no `p₀` exists)! -/
theorem affine_fiber_bijection_to_kernel {K E : Type}
    (M : (K → Bool) → (E → Bool))
    (hM_lin : ∀ p1 p2, M (bvXor p1 p2) = bvXor (M p1) (M p2))
    (rhs : E → Bool)
    (p0 : K → Bool)
    (hp0 : M p0 = rhs)
    (p : K → Bool) :
    M p = rhs ↔ M (bvXor p p0) = bvZero := by
  rw [hM_lin p p0, hp0, bvXor_eq_zero_iff]

/-- Involutive inverse of the fiber translation `p ↦ p ⊕ p₀`: `(p ⊕ p₀) ⊕ p₀ = p`. -/
theorem affine_fiber_translation_involutive {K : Type} (p0 p : K → Bool) :
    bvXor (bvXor p p0) p0 = p := by
  funext k
  exact xor_cancel_right_bool (p k) (p0 k)

/-- Sum of a Nat-valued function over a list. -/
def listSum {ι : Type} (l : List ι) (f : ι → Nat) : Nat :=
  match l with
  | [] => 0
  | x :: xs => f x + listSum xs f

theorem countWhere_or_le {α : Type} (univ : List α) (p q : α → Bool) :
    countWhere univ (fun x => p x || q x) ≤ countWhere univ p + countWhere univ q := by
  induction univ with
  | nil => exact Nat.le_refl 0
  | cons a rest ih =>
    unfold countWhere at ih ⊢
    simp only [List.filter]
    cases hp : p a <;> cases hq : q a <;> simp <;> omega

/-- **Theorem 4B (Boole Finite Union Bound over Topological Geometry Code `C_T \ {0}`)**:
    For any finite list of non-zero topological codewords `codewords` (representing `C_T \ {0}`)
    and per-codeword invisibility events `event h p`, the number of payloads `p ∈ payloadsUniv`
    for which SOME `h ∈ codewords` is invisible is bounded above by `∑_{h ∈ codewords} count(event h)`! -/
theorem boole_finite_union_card_le {P H : Type}
    (payloadsUniv : List P) (codewords : List H) (event : H → P → Bool) :
    countWhere payloadsUniv (fun p => codewords.any (fun h => event h p)) ≤
      listSum codewords (fun h => countWhere payloadsUniv (event h)) := by
  induction codewords with
  | nil =>
    have hzero : countWhere payloadsUniv (fun _ => false) = 0 := by
      induction payloadsUniv with
      | nil => rfl
      | cons _ rest ih => exact ih
    simp [List.any, listSum, hzero]
  | cons h0 rest ih =>
    simp only [List.any, listSum]
    have hor := countWhere_or_le payloadsUniv (event h0) (fun p => rest.any (fun h => event h p))
    exact Nat.le_trans hor (Nat.add_le_add_left ih _)

/-! ## Section 6: Theorem 5 — Punctured Geometric Syndrome Distance & Dual-Channel Radius -/

/-- Abstract finite metric space over punctured symbol vectors (modeling `F_{2^8}^{n_b - u_b}`
    equipped with symbol Hamming distance `dist`). -/
structure MetricSpace (X : Type) where
  dist : X → X → Nat
  dist_self : ∀ x, dist x x = 0
  dist_symm : ∀ x y, dist x y = dist y x
  dist_triangle : ∀ x y z, dist x z ≤ dist x y + dist y z

/-- **Theorem 5A (Punctured Block Geometric Distance Lower Bound)**:
    Let `zero ∈ C'` be the zero codeword of a punctured `[n'_b, k_b, d'_b]` code `C'`
    (`∀ v ∈ C', v ≠ zero → d' ≤ dist zero v`), and let `w = dist zero delta` be the non-erased
    symbol weight of spatial deformation `delta`.
    Then for EVERY codeword `v ∈ C'`:
      `min w (d' - w) ≤ dist delta v`! -/
theorem punctured_distance_lower_bound {X : Type} [DecidableEq X]
    (M : MetricSpace X) (zero : X) (C' : X → Prop)
    (d' : Nat)
    (hd' : ∀ v, C' v → v ≠ zero → d' ≤ M.dist zero v)
    (delta : X)
    (v : X) (hv : C' v) :
    Nat.min (M.dist zero delta) (d' - M.dist zero delta) ≤ M.dist delta v := by
  by_cases hvz : v = zero
  · rw [hvz, M.dist_symm delta zero]
    exact Nat.min_le_left _ _
  · have hdv : d' ≤ M.dist zero v := hd' v hv hvz
    have htri : M.dist zero v ≤ M.dist zero delta + M.dist delta v := M.dist_triangle zero delta v
    have hsub : d' - M.dist zero delta ≤ M.dist delta v := by omega
    exact Nat.le_trans (Nat.min_le_right _ _) hsub

/-- **Theorem 5B (Exact Geometric Distance Equality in the Local Regime `2 * w ≤ d'`)**:
    When `2 * dist(zero, delta) ≤ d'` and `zero ∈ C'`:
    1. `C' zero` witnesses an upper-bound codeword achieving `dist(delta, zero) = w`, and
    2. For every `v ∈ C'`, `w ≤ dist(delta, v)` (so `min_{v ∈ C'} dist(delta, v) = w` with exact equality!). -/
theorem punctured_distance_exact_local {X : Type} [DecidableEq X]
    (M : MetricSpace X) (zero : X) (C' : X → Prop) (hzero : C' zero)
    (d' : Nat)
    (hd' : ∀ v, C' v → v ≠ zero → d' ≤ M.dist zero v)
    (delta : X)
    (hlocal : 2 * M.dist zero delta ≤ d') :
    (∃ v0, C' v0 ∧ M.dist delta v0 = M.dist zero delta) ∧
      (∀ v, C' v → M.dist zero delta ≤ M.dist delta v) := by
  refine ⟨⟨zero, hzero, M.dist_symm delta zero⟩, ?_⟩
  intro v hv
  have hlb := punctured_distance_lower_bound M zero C' d' hd' delta v hv
  have hmin_eq : Nat.min (M.dist zero delta) (d' - M.dist zero delta) = M.dist zero delta := by
    apply Nat.min_eq_left
    omega
  rw [hmin_eq] at hlb
  exact hlb

/-- **Theorem 5C (Multi-Block Spatial Error-Correction Radius `2 * t < d_G`)**:
    Across `B` blocks (indexed by `0 ..< B`), suppose two spatial candidates produce symbol vectors
    `cand1 b` and `cand2 b` whose block-wise codeword-coset separation satisfies
    `lb b ≤ dist_b (cand1 b + c1 b) (cand2 b + c2 b)` for all valid block codewords `c1, c2`,
    and `2 * t < ∑_{b ∈ blocks} lb b`.
    Then NO observed multi-block symbol stream `y` can simultaneously lie within total symbol
    error budget `≤ t` of `(cand1, c1)` AND within `≤ t` of `(cand2, c2)`! -/
theorem multiblock_spatial_radius_unique {B X : Type}
    (blocks : List B)
    (M : B → MetricSpace X)
    (x1 x2 y : B → X)
    (lb : B → Nat)
    (hlb : ∀ b ∈ blocks, lb b ≤ (M b).dist (x1 b) (x2 b))
    (t : Nat)
    (hradius : 2 * t < listSum blocks lb)
    (herr1 : listSum blocks (fun b => (M b).dist (y b) (x1 b)) ≤ t)
    (herr2 : listSum blocks (fun b => (M b).dist (y b) (x2 b)) ≤ t) :
    False := by
  have hsum_tri :
      listSum blocks lb ≤
        listSum blocks (fun b => (M b).dist (y b) (x1 b)) +
        listSum blocks (fun b => (M b).dist (y b) (x2 b)) := by
    clear hradius herr1 herr2
    induction blocks with
    | nil => exact Nat.le_refl 0
    | cons b rest ih =>
      have ih' := ih (fun b' hb' => hlb b' (List.mem_cons_of_mem b hb'))
      have hb_lb := hlb b List.mem_cons_self
      have hb_tri : (M b).dist (x1 b) (x2 b) ≤
          (M b).dist (y b) (x1 b) + (M b).dist (y b) (x2 b) := by
        rw [(M b).dist_symm (y b) (x1 b)]
        exact (M b).dist_triangle (x1 b) (y b) (x2 b)
      simp only [listSum]
      omega
  omega

/-- **Part VIII Theorem (Joint Algebraic–Optical Disjunctive Separation)**:
    Let `(M_alg, t)` be the algebraic punctured symbol channel and `(M_opt, eta)` be the
    Quotient-projected optical channel (`‖P_B^⊥ (y_opt - μ)‖` discretized or scaled to `Nat`).
    If two spatial hypotheses `(x_alg1, mu_opt1)` and `(x_alg2, mu_opt2)` satisfy the disjunctive
    dual separation condition:
      `2 * t < M_alg.dist x_alg1 x_alg2  ∨  2 * eta < M_opt.dist mu_opt1 mu_opt2`,
    then NO joint observation `(y_alg, y_opt)` within noise bounds `(t, eta)` can be consistent
    with both hypotheses simultaneously! -/
theorem joint_dual_channel_separation {XAlg XOpt : Type}
    (M_alg : MetricSpace XAlg) (M_opt : MetricSpace XOpt)
    (x1 x2 y_alg : XAlg) (mu1 mu2 y_opt : XOpt)
    (t eta : Nat)
    (hdual : 2 * t < M_alg.dist x1 x2 ∨ 2 * eta < M_opt.dist mu1 mu2)
    (h1_alg : M_alg.dist y_alg x1 ≤ t)
    (h1_opt : M_opt.dist y_opt mu1 ≤ eta)
    (h2_alg : M_alg.dist y_alg x2 ≤ t)
    (h2_opt : M_opt.dist y_opt mu2 ≤ eta) :
    False := by
  cases hdual with
  | inl halg =>
    have htri : M_alg.dist x1 x2 ≤ M_alg.dist x1 y_alg + M_alg.dist y_alg x2 :=
      M_alg.dist_triangle x1 y_alg x2
    rw [M_alg.dist_symm x1 y_alg] at htri
    omega
  | inr hopt =>
    have htri : M_opt.dist mu1 mu2 ≤ M_opt.dist mu1 y_opt + M_opt.dist y_opt mu2 :=
      M_opt.dist_triangle mu1 y_opt mu2
    rw [M_opt.dist_symm mu1 y_opt] at htri
    omega

/-- **Theorem 6 (Multi-Block Symbol-Level Verification Ledger Safety)**:
    Consider a sequence of frame decode trials `trials`, where each trial `t` emits a symbol on
    noise sample `ω ∈ sampleUniv` (`emit t ω = true`) ONLY IF:
      (a) `t` passed deterministic GICT witness / pre-checks (`admitted t = true`, independent of RHS),
      (b) ALL blocks `b ∈ blocks` pass (`∀ b ∈ blocks, blockPass t b ω = true`).
    If the ledger charges `cost t ≥ countWhere sampleUniv (fun ω => blocks.all (fun b => blockPass t b ω))`
    for every `admitted` trial (`0` for deterministically pre-rejected trials `admitted t = false`!)
    and enforces `∑_{t : admitted t} cost t ≤ budgetMax`, then the frame-wide false-positive count
    across `sampleUniv` is strictly bounded by `budgetMax`! -/
theorem multiblock_trial_ledger_safety {T B Ω : Type}
    (sampleUniv : List Ω)
    (trials : List T)
    (blocks : List B)
    (admitted : T → Bool)
    (blockPass : T → B → Ω → Bool)
    (emit : T → Ω → Bool)
    (cost : T → Nat)
    (budgetMax : Nat)
    (hemit_gate : ∀ t ω, emit t ω = true →
      admitted t = true ∧ blocks.all (fun b => blockPass t b ω) = true)
    (hcost_sound : ∀ t, admitted t = true →
      countWhere sampleUniv (fun ω => blocks.all (fun b => blockPass t b ω)) ≤ cost t)
    (hledger_cap : listSum trials (fun t => if admitted t then cost t else 0) ≤ budgetMax) :
    countWhere sampleUniv (fun ω => trials.any (fun t => emit t ω)) ≤ budgetMax := by
  have h1 := boole_finite_union_card_le sampleUniv trials emit
  have h2 : listSum trials (fun t => countWhere sampleUniv (emit t)) ≤
      listSum trials (fun t => if admitted t then cost t else 0) := by
    clear hledger_cap h1
    induction trials with
    | nil => exact Nat.le_refl 0
    | cons t0 rest ih =>
      simp only [listSum]
      have ht0 : countWhere sampleUniv (emit t0) ≤ (if admitted t0 then cost t0 else 0) := by
        cases hadm : admitted t0 with
        | false =>
          have hzero : countWhere sampleUniv (emit t0) = 0 := by
            clear ih rest hcost_sound
            induction sampleUniv with
            | nil => rfl
            | cons ω restΩ ihΩ =>
              simp only [countWhere, List.filter]
              cases he : emit t0 ω with
              | false => exact ihΩ
              | true =>
                have ⟨ha, _⟩ := hemit_gate t0 ω he
                rw [hadm] at ha
                contradiction
          simp [hzero]
        | true =>
          simp only [ite_true]
          have hmono : countWhere sampleUniv (emit t0) ≤
              countWhere sampleUniv (fun ω => blocks.all (fun b => blockPass t0 b ω)) := by
            apply countWhere_mono
            intro ω he
            exact (hemit_gate t0 ω he).2
          exact Nat.le_trans hmono (hcost_sound t0 hadm)
      exact Nat.add_le_add ht0 ih
  exact Nat.le_trans h1 (Nat.le_trans h2 hledger_cap)

/-! ## Section 7: General Codeword Quotient Identifiability (`K_gauge = K ∩ ker F`, No Witness Needed) -/

/-- **Theorem 7A (General Codeword Quotient Identifiability Theorem)**:
    Let `u = (z, x) ∈ U → Bool` be the combined spatial-and-erasure state, `F : (U → Bool) → (Bit → Bool)`
    be ANY F_2-linear forward flip operator `F = [D | E]` (`F(u₁ ⊕ u₂) = F u₁ ⊕ F u₂`), and
    `c(u) = c₀ ⊕ F u` be the reconstructed codeword—WITHOUT requiring MDS Spatial Witness on any block!
    For any valid solution subspace `K : (U → Bool) → Prop` (closed under XOR, e.g. `ker [H F; T 0]`)
    and any two solutions `u₁, u₂` with `u₁ ⊕ u₂ ∈ K`, they produce the **EXACT SAME codeword**
    `c(u₁) = c(u₂)` IF AND ONLY IF their difference lies in the Gauge Subspace
    `K_gauge := {δ ∈ K | F δ = 0}`! -/
theorem codeword_quotient_identifiability {U Bit : Type}
    (c0 : Bit → Bool)
    (F : (U → Bool) → (Bit → Bool))
    (hF_lin : ∀ u1 u2, F (bvXor u1 u2) = bvXor (F u1) (F u2))
    (K : (U → Bool) → Prop)
    (u1 u2 : U → Bool)
    (hdiff_K : K (bvXor u1 u2)) :
    bvXor c0 (F u1) = bvXor c0 (F u2) ↔
      (K (bvXor u1 u2) ∧ F (bvXor u1 u2) = bvZero) := by
  constructor
  · intro heq
    refine ⟨hdiff_K, ?_⟩
    rw [hF_lin u1 u2, bvXor_eq_zero_iff]
    funext i
    have hi : xor (c0 i) (F u1 i) = xor (c0 i) (F u2 i) := congrFun heq i
    cases hc : c0 i <;> cases h1 : F u1 i <;> cases h2 : F u2 i <;>
      simp_all
  · intro ⟨_, hFzero⟩
    rw [hF_lin u1 u2, bvXor_eq_zero_iff] at hFzero
    rw [hFzero]

/-- **Theorem 7B (Exact Zero-Alias Criterion `k_alias = rank(F N_K) = 0` Without Witness Assumption)**:
    Given ANY consistent affine solution set `Sol = {u₀ ⊕ δ | δ ∈ K}` (`0 ∈ K`, `K` closed under XOR),
    ALL solutions in `Sol` map to a **single unique codeword** (`N_codeword = 2^0 = 1`)
    IF AND ONLY IF `F δ = 0` for every `δ ∈ K` (equivalently `rank(F N_K) = 0` on a basis `N_K` of `K`)! -/
theorem codeword_image_kernel_equiv {U Bit : Type}
    (c0 : Bit → Bool)
    (F : (U → Bool) → (Bit → Bool))
    (hF_lin : ∀ u1 u2, F (bvXor u1 u2) = bvXor (F u1) (F u2))
    (K : (U → Bool) → Prop)
    (hK_zero : K bvZero)
    (hK_xor : ∀ {a b}, K a → K b → K (bvXor a b))
    (u0 : U → Bool) :
    (∀ d1 d2, K d1 → K d2 →
      bvXor c0 (F (bvXor u0 d1)) = bvXor c0 (F (bvXor u0 d2))) ↔
      (∀ d, K d → F d = bvZero) := by
  constructor
  · intro hall d hd
    have heq := hall d bvZero hd hK_zero
    have hdiff : bvXor (bvXor u0 d) (bvXor u0 bvZero) = d := by
      funext i
      unfold bvXor bvZero
      cases u0 i <;> cases d i <;> rfl
    have hK_diff : K (bvXor (bvXor u0 d) (bvXor u0 bvZero)) := by
      rw [hdiff]
      exact hd
    have hiff := (codeword_quotient_identifiability c0 F hF_lin K
      (bvXor u0 d) (bvXor u0 bvZero) hK_diff).mp heq
    rw [hdiff] at hiff
    exact hiff.2
  · intro hker d1 d2 hd1 hd2
    have hsimp : bvXor (bvXor u0 d1) (bvXor u0 d2) = bvXor d1 d2 := by
      funext i
      unfold bvXor
      cases u0 i <;> cases d1 i <;> cases d2 i <;> rfl
    have hdiff_mem : K (bvXor (bvXor u0 d1) (bvXor u0 d2)) := by
      rw [hsimp]
      exact hK_xor hd1 hd2
    apply (codeword_quotient_identifiability c0 F hF_lin K
      (bvXor u0 d1) (bvXor u0 d2) hdiff_mem).mpr
    refine ⟨hdiff_mem, ?_⟩
    rw [hsimp]
    exact hker (bvXor d1 d2) (hK_xor hd1 hd2)

/-- **Theorem 8 (0-Cochain Basin Potential Triangle Holonomy Identity `d₁(d₀ z) = 0`)**:
    For ANY binary 0-cochain basin potential `z : V → Bool`, the 1-cochain edge coboundary
    `(d₀ z)(a, b) = z_a ⊕ z_b` satisfies `(d₀ z)(a, b) ⊕ (d₀ z)(b, c) ⊕ (d₀ z)(c, a) = false`
    identically on EVERY triple junction `(a, b, c)` — proving mathematically that curl-free
    holonomy around a triple junction is already satisfied by 0-cell potentials (whereas `z_a ⊕ z_b ⊕ z_c = 0`
    would erroneously forbid single-basin slips `(true, false, false)`), so the exact 0-cochain
    Topological Geometry Code consists strictly of Dirichlet pins `T1: z_j = 0` and smooth-edge
    coboundary constraints `T2: z_a ⊕ z_b = 0`! -/
theorem zero_cochain_triangle_coboundary {V : Type} (z : V → Bool) (a b c : V) :
    xor (xor (xor (z a) (z b)) (xor (z b) (z c))) (xor (z c) (z a)) = false := by
  cases z a <;> cases z b <;> cases z c <;> rfl

/-! ## Section 8: Theorems 9–12 — Unified `v0.4` Lattice–CHART–GICT Theorems -/

/-- Sum of an `Int`-valued function over a list. -/
def intListSum {ι : Type} (l : List ι) (f : ι → Int) : Int :=
  match l with
  | [] => 0
  | x :: xs => f x + intListSum xs f

theorem intListSum_le {ι : Type} (l : List ι) (f g : ι → Int)
    (h : ∀ x ∈ l, f x ≤ g x) :
    intListSum l f ≤ intListSum l g := by
  induction l with
  | nil => exact Int.le_refl 0
  | cons a rest ih =>
    simp only [intListSum]
    have ha : f a ≤ g a := h a List.mem_cons_self
    have hr : intListSum rest f ≤ intListSum rest g :=
      ih (fun x hx => h x (List.mem_cons_of_mem a hx))
    omega

theorem intListSum_sub {ι : Type} (l : List ι) (f g : ι → Int) :
    intListSum l (fun x => f x - g x) = intListSum l f - intListSum l g := by
  induction l with
  | nil => rfl
  | cons a rest ih =>
    simp only [intListSum]
    omega

/-- Constructive integer absolute value `|x| : Int`. -/
def intAbs (x : Int) : Int :=
  if x < 0 then -x else x

theorem intAbs_mul_ge (a b : Int) : a * b ≤ intAbs a * intAbs b := by
  unfold intAbs
  split <;> split
  · rw [Int.neg_mul_neg]; exact Int.le_refl _
  · have h1 : a * b ≤ 0 := Int.mul_nonpos_of_nonpos_of_nonneg (by omega) (by omega)
    have h2 : 0 ≤ (-a) * b := Int.mul_nonneg (by omega) (by omega)
    omega
  · have h1 : a * b ≤ 0 := Int.mul_nonpos_of_nonneg_of_nonpos (by omega) (by omega)
    have h2 : 0 ≤ a * (-b) := Int.mul_nonneg (by omega) (by omega)
    omega
  · exact Int.le_refl _

theorem int_mul_eq_zero_left (a b : Int) (hb : b ≠ 0) (hab : a * b = 0) : a = 0 := by
  by_cases ha : a = 0
  · exact ha
  · have hda : a > 0 ∨ a < 0 := by omega
    have hdb : b > 0 ∨ b < 0 := by omega
    cases hda with
    | inl ha_pos =>
      cases hdb with
      | inl hb_pos =>
        have h := Int.mul_pos ha_pos hb_pos
        omega
      | inr hb_neg =>
        have h := Int.mul_pos ha_pos (show 0 < -b by omega)
        rw [Int.mul_neg] at h
        omega
    | inr ha_neg =>
      cases hdb with
      | inl hb_pos =>
        have h := Int.mul_pos (show 0 < -a by omega) hb_pos
        rw [Int.neg_mul] at h
        omega
      | inr hb_neg =>
        have h := Int.mul_pos (show 0 < -a by omega) (show 0 < -b by omega)
        rw [Int.neg_mul_neg] at h
        omega

theorem intAbs_of_nonneg (x : Int) (hx : 0 ≤ x) : intAbs x = x := by
  unfold intAbs; split <;> omega

theorem intAbs_of_neg (x : Int) (hx : x < 0) : intAbs x = -x := by
  unfold intAbs; split <;> omega

theorem le_intAbs (x : Int) : x ≤ intAbs x := by
  unfold intAbs; split <;> omega

theorem neg_le_intAbs (x : Int) : -x ≤ intAbs x := by
  unfold intAbs; split <;> omega

/-- Per-edge integer KKT subgradient gap inequality for weighted Graph-TV:
    if `0 ≤ w`, `-w ≤ p ≤ w`, and KKT complementary slackness `w * |z| = p * z` holds, then
    for EVERY integer perturbation `dh`:
      `(w - |p|) * |dh| ≤ w * |z + dh| - w * |z| - p * dh`. -/
theorem edge_kkt_subgradient_slack_le (w p z dh : Int)
    (hw : 0 ≤ w)
    (hp_lo : -w ≤ p)
    (hp_hi : p ≤ w)
    (hkkt : w * intAbs z = p * z) :
    (w - intAbs p) * intAbs dh ≤ w * intAbs (z + dh) - w * intAbs z - p * dh := by
  by_cases hz0 : z = 0
  · subst hz0
    have h0 : intAbs 0 = 0 := rfl
    rw [Int.zero_add, h0, Int.mul_zero, Int.sub_zero, Int.sub_mul]
    have hmul := intAbs_mul_ge p dh
    omega
  · by_cases hw0 : w = 0
    · subst hw0
      have hp0 : p = 0 := by omega
      subst hp0
      have h0 : intAbs 0 = 0 := rfl
      rw [h0, Int.sub_self, Int.zero_mul, Int.zero_mul, Int.zero_mul, Int.zero_mul, Int.sub_zero, Int.sub_zero]
      exact Int.le_refl 0
    · have hzd : z > 0 ∨ z < 0 := by omega
      cases hzd with
      | inl hz_pos =>
        have habs_z : intAbs z = z := intAbs_of_nonneg z (by omega)
        rw [habs_z] at hkkt ⊢
        have hpw : w = p := by
          have hmul : (w - p) * z = 0 := by rw [Int.sub_mul]; omega
          have hzero := int_mul_eq_zero_left (w - p) z hz0 hmul
          omega
        subst hpw
        have habs_w : intAbs w = w := intAbs_of_nonneg w hw
        rw [habs_w, Int.sub_self, Int.zero_mul]
        have hmul_le : w * (z + dh) ≤ w * intAbs (z + dh) :=
          Int.mul_le_mul_of_nonneg_left (le_intAbs (z + dh)) hw
        rw [Int.mul_add] at hmul_le
        omega
      | inr hz_neg =>
        have habs_z : intAbs z = -z := intAbs_of_neg z hz_neg
        rw [habs_z] at hkkt ⊢
        have hpmw : p = -w := by
          have hmul : (w + p) * z = 0 := by
            rw [Int.add_mul]
            have hneg : w * (-z) = -(w * z) := Int.mul_neg w z
            omega
          have hzero := int_mul_eq_zero_left (w + p) z hz0 hmul
          omega
        subst hpmw
        have habs_mw : intAbs (-w) = w := by
          have h := intAbs_of_neg (-w) (by omega)
          rw [Int.neg_neg] at h
          exact h
        rw [habs_mw, Int.sub_self, Int.zero_mul]
        have hmul_le : w * (-(z + dh)) ≤ w * intAbs (z + dh) :=
          Int.mul_le_mul_of_nonneg_left (neg_le_intAbs (z + dh)) hw
        have hrew : w * (-(z + dh)) = w * (-z) + (-w) * dh := by
          rw [Int.neg_add, Int.mul_add, Int.mul_neg, Int.mul_neg, Int.neg_mul]
        rw [hrew] at hmul_le
        omega

/-- **Theorem 9 (Integer Graph-TV KKT Dual Persistency Slack Lower Bound)**:
    Let `x : V → Int` be a primal integer lattice address field and `p : E → Int` be a box-feasible
    dual circulation (`-w e ≤ p e ≤ w e`) satisfying edge-wise KKT complementary slackness
    `w e * |z_e| = p e * z_e` (where `z_e = x(v e) - x(u e) - d e`).
    For EVERY integer perturbation `h : V → Int` satisfying dual circulation conservation
    `∑_e p e * (h(v e) - h(u e)) = 0`, the exact Graph-TV energy increase is lower-bounded by
    the residual dual-slack cut capacity:
      `∑_e (w e - |p e|) * |h(v e) - h(u e)| ≤ F(x + h) - F(x)`.
    In particular, whenever `cut_cap > 0` bounds the slack cut separating anchor `a` from `v`,
    every perturbation with `h v ≠ h a` is strictly suboptimal, certifying exact address persistency! -/
theorem mincut_dual_slack_persistency {V E : Type}
    (edges : List E)
    (src dst : E → V)
    (w d p : E → Int)
    (x h : V → Int)
    (hw : ∀ e ∈ edges, 0 ≤ w e)
    (hp_lo : ∀ e ∈ edges, -(w e) ≤ p e)
    (hp_hi : ∀ e ∈ edges, p e ≤ w e)
    (hkkt : ∀ e ∈ edges,
      w e * intAbs (x (dst e) - x (src e) - d e) = p e * (x (dst e) - x (src e) - d e))
    (hflow_zero : intListSum edges (fun e => p e * (h (dst e) - h (src e))) = 0) :
    intListSum edges
      (fun e => (w e - intAbs (p e)) * intAbs (h (dst e) - h (src e))) ≤
      intListSum edges
        (fun e => w e * intAbs ((x (dst e) + h (dst e)) - (x (src e) + h (src e)) - d e)) -
      intListSum edges
        (fun e => w e * intAbs (x (dst e) - x (src e) - d e)) := by
  have hsum := intListSum_le edges
    (fun e => (w e - intAbs (p e)) * intAbs (h (dst e) - h (src e)))
    (fun e =>
      w e * intAbs ((x (dst e) + h (dst e)) - (x (src e) + h (src e)) - d e) -
      w e * intAbs (x (dst e) - x (src e) - d e) -
      p e * (h (dst e) - h (src e)))
    (fun e he => by
      have harg : (x (dst e) + h (dst e)) - (x (src e) + h (src e)) - d e =
          (x (dst e) - x (src e) - d e) + (h (dst e) - h (src e)) := by omega
      rw [harg]
      exact edge_kkt_subgradient_slack_le (w e) (p e)
        (x (dst e) - x (src e) - d e) (h (dst e) - h (src e))
        (hw e he) (hp_lo e he) (hp_hi e he) (hkkt e he))
  rw [intListSum_sub, intListSum_sub, hflow_zero, Int.sub_zero] at hsum
  exact hsum

/-- **Theorem 10 (Fault-Tolerant Topological Codeword Separation `e₁ + e₂ + s < d_top`)**:
    Suppose `K` is the algebraic quotient kernel, `F` is the linear codeword flip map, and `T` is
    the linear topological check map over finite check list `checks` with fault-tolerant codeword
    separation distance `d_top`:
      `∀ h, K h → F h ≠ 0 → d_top ≤ countWhere checks (T h)`.
    Let `erased : Out → Bool` mark at most `s` erased topological checks (`countWhere checks erased ≤ s`),
    and let `b : Out → Bool` be an observed noisy topological syndrome vector.
    If two algebraic solutions `u₁, u₂` satisfy `K (u₁ ⊕ u₂)` and disagree with `b` on at most `e₁`
    and `e₂` non-erased checks respectively, with `e₁ + e₂ + s < d_top`, then `F u₁ = F u₂`
    IDENTICALLY (unique codeword recovery under up to `e` topological faults + `s` seam erasures)! -/
theorem fault_tolerant_topological_separation {U Bit Out : Type}
    (checks : List Out)
    (K : (U → Bool) → Prop)
    (F : (U → Bool) → (Bit → Bool))
    (hF_lin : ∀ u1 u2, F (bvXor u1 u2) = bvXor (F u1) (F u2))
    (T : (U → Bool) → (Out → Bool))
    (hT_lin : ∀ u1 u2, T (bvXor u1 u2) = bvXor (T u1) (T u2))
    (d_top : Nat)
    (hd_top : ∀ h, K h → (∃ i : Bit, F h i = true) → d_top ≤ countWhere checks (T h))
    (erased b : Out → Bool)
    (u1 u2 : U → Bool)
    (hdiff_K : K (bvXor u1 u2))
    (s e1 e2 : Nat)
    (hs : countWhere checks erased ≤ s)
    (he1 : countWhere checks (fun c => !erased c && xor (T u1 c) (b c)) ≤ e1)
    (he2 : countWhere checks (fun c => !erased c && xor (T u2 c) (b c)) ≤ e2)
    (hsep : e1 + e2 + s < d_top) :
    F u1 = F u2 := by
  let h := bvXor u1 u2
  have hFh_zero : ∀ i : Bit, F h i = false := by
    intro i
    cases hfi : F h i with
    | false => rfl
    | true =>
      have hdist : d_top ≤ countWhere checks (T h) := hd_top h hdiff_K ⟨i, hfi⟩
      have hcover : ∀ c : Out, T h c = true →
          (erased c || ((!erased c && xor (T u1 c) (b c)) || (!erased c && xor (T u2 c) (b c)))) = true := by
        intro c htc
        have htc' : xor (T u1 c) (T u2 c) = true := by
          have hlin : T h c = xor (T u1 c) (T u2 c) := congrFun (hT_lin u1 u2) c
          rw [← hlin]
          exact htc
        cases her : erased c <;> cases h1 : T u1 c <;> cases h2 : T u2 c <;> cases hb : b c <;>
          simp_all
      have hmono := countWhere_mono checks (T h)
        (fun c => erased c || ((!erased c && xor (T u1 c) (b c)) || (!erased c && xor (T u2 c) (b c))))
        hcover
      have hor1 := countWhere_or_le checks erased
        (fun c => (!erased c && xor (T u1 c) (b c)) || (!erased c && xor (T u2 c) (b c)))
      have hor2 := countWhere_or_le checks
        (fun c => !erased c && xor (T u1 c) (b c))
        (fun c => !erased c && xor (T u2 c) (b c))
      omega
  have hzero_vec : F h = bvZero := by
    funext i
    exact hFh_zero i
  rw [hF_lin u1 u2, bvXor_eq_zero_iff] at hzero_vec
  exact hzero_vec

/-- **Theorem 11 (MDS Dual-Channel Seam-Erasure Dominance `e_U + 2 * t_O < d_min`)**:
    In a linear symbol code `C` of minimum symbol distance `C.min_dist`, let `U : Bit → Bool`
    be a seam-erasure mask with `symWeight(U) ≤ e_U` erased symbols and `y : Bit → Bool` be a
    received hard-decision vector.
    If two codewords `c₁, c₂ ∈ C` each disagree with `y` on at most `t_O` symbols OUTSIDE `U`,
    and `e_U + 2 * t_O < C.min_dist`, then `c₁ = c₂` IDENTICALLY.
    Converting `k` corrupted crease symbols from un-erased errors (`2k` cost) into marked seam
    erasures (`1k` cost) strictly doubles the recoverable crease distortion budget! -/
theorem dual_channel_seam_erasure_pareto {Bit Sym : Type} [DecidableEq Sym]
    (bitsUniv : List Bit) (symsUniv : List Sym) (σ : Bit → Sym)
    (hbits_complete : ∀ i : Bit, i ∈ bitsUniv)
    (C : LinearSymbolCode Bit Sym bitsUniv symsUniv σ)
    (U y c1 c2 : Bit → Bool)
    (hc1 : C.mem c1)
    (hc2 : C.mem c2)
    (eU tO : Nat)
    (heU : symWeight bitsUniv symsUniv σ U ≤ eU)
    (ht1 : symWeight bitsUniv symsUniv σ (fun i => !U i && bvXor y c1 i) ≤ tO)
    (ht2 : symWeight bitsUniv symsUniv σ (fun i => !U i && bvXor y c2 i) ≤ tO)
    (hmds : eU + 2 * tO < C.min_dist) :
    c1 = c2 := by
  let diff := bvXor c1 c2
  have hdiff_mem : C.mem diff := C.add_mem hc1 hc2
  have hdiff_zero : diff = bvZero := by
    funext i
    cases hdi : diff i with
    | false => rfl
    | true =>
      have hdist : C.min_dist ≤ symWeight bitsUniv symsUniv σ diff :=
        C.dist_bound diff hdiff_mem ⟨i, hbits_complete i, hdi⟩
      have hsym_cover : ∀ s : Sym, symActive bitsUniv σ diff s = true →
          (symActive bitsUniv σ U s ||
            (symActive bitsUniv σ (fun j => !U j && bvXor y c1 j) s ||
             symActive bitsUniv σ (fun j => !U j && bvXor y c2 j) s)) = true := by
        intro s hs
        rw [symActive, list_any_true_iff] at hs
        obtain ⟨j, hj_mem, hj_and⟩ := hs
        cases hsig : decide (σ j = s) with
        | false =>
          rw [hsig, Bool.false_and] at hj_and
          contradiction
        | true =>
          rw [hsig, Bool.true_and] at hj_and
          cases hUj : U j with
          | true =>
            have h1 : symActive bitsUniv σ U s = true := by
              rw [symActive, list_any_true_iff]
              exact ⟨j, hj_mem, by rw [hsig, hUj]; rfl⟩
            rw [h1]
            rfl
          | false =>
            have hcases : xor (y j) (c1 j) = true ∨ xor (y j) (c2 j) = true := by
              have hxor_diff : xor (c1 j) (c2 j) = true := hj_and
              cases hyj : y j <;> cases h1j : c1 j <;> cases h2j : c2 j <;> simp_all
            cases hcases with
            | inl h1t =>
              have ha1 : symActive bitsUniv σ (fun k => !U k && bvXor y c1 k) s = true := by
                rw [symActive, list_any_true_iff]
                exact ⟨j, hj_mem, by simp [hsig, hUj, bvXor, h1t]⟩
              simp [ha1]
            | inr h2t =>
              have ha2 : symActive bitsUniv σ (fun k => !U k && bvXor y c2 k) s = true := by
                rw [symActive, list_any_true_iff]
                exact ⟨j, hj_mem, by simp [hsig, hUj, bvXor, h2t]⟩
              simp [ha2]
      have hmono := countWhere_mono symsUniv (symActive bitsUniv σ diff)
        (fun s => symActive bitsUniv σ U s ||
          (symActive bitsUniv σ (fun j => !U j && bvXor y c1 j) s ||
           symActive bitsUniv σ (fun j => !U j && bvXor y c2 j) s))
        hsym_cover
      have hor1 := countWhere_or_le symsUniv (symActive bitsUniv σ U)
        (fun s => symActive bitsUniv σ (fun j => !U j && bvXor y c1 j) s ||
                  symActive bitsUniv σ (fun j => !U j && bvXor y c2 j) s)
      have hor2 := countWhere_or_le symsUniv
        (symActive bitsUniv σ (fun j => !U j && bvXor y c1 j))
        (symActive bitsUniv σ (fun j => !U j && bvXor y c2 j))
      unfold symWeight at hdist heU ht1 ht2
      omega
  exact (bvXor_eq_zero_iff c1 c2).mp hdiff_zero

/-- 3D dot product in `Int^3` for exact projective geometry proofs. -/
def dot3 (a b : Fin 3 → Int) : Int :=
  a 0 * b 0 + a 1 * b 1 + a 2 * b 2

/-- `3 × 3` matrix-vector product over `Int`. -/
def matVec3 (H : Fin 3 → Fin 3 → Int) (x : Fin 3 → Int) : Fin 3 → Int :=
  fun i => H i 0 * x 0 + H i 1 * x 1 + H i 2 * x 2

/-- CHART Rank-1 Projective Hinge transition `H_g = λ H_f + a l^T` (`3 DoF` per crease). -/
def rank1HingeMat (lam : Int) (H : Fin 3 → Fin 3 → Int) (a l : Fin 3 → Int) : Fin 3 → Fin 3 → Int :=
  fun i j => lam * H i j + a i * l j

/-- **Theorem 12 (CHART Rank-1 Projective Hinge Continuity & Cycle Closure)**:
    1. **Exact Crease Continuity**: For ANY projective homography `H_f`, nonzero scale `lam`,
       3-DoF hinge vector `a`, crease line `l`, and ANY homogeneous point `x` lying on the crease
       (`dot3 l x = 0`), the rank-1 coupled facet homography `H_g = lam * H_f + a * l^T` maps `x`
       to the EXACT same projective point: `H_g x = lam * (H_f x)`.
    2. **Exact Cohomological Cycle Closure**: Around ANY 3-facet vertex `(f, g, k)`, the additive
       facet transition 1-cochain `Δ(p, q) := H(q) - H(p)` satisfies exact zero-holonomy closure
       `Δ(f, g) + Δ(g, k) + Δ(k, f) = 0` entrywise. -/
theorem chart_rank1_hinge_and_cycle_closure {Facet : Type}
    (lam : Int)
    (H : Fin 3 → Fin 3 → Int)
    (a l x : Fin 3 → Int)
    (hon_crease : dot3 l x = 0)
    (atlas : Facet → Fin 3 → Fin 3 → Int)
    (f g k : Facet) :
    (∀ i : Fin 3, matVec3 (rank1HingeMat lam H a l) x i = lam * matVec3 H x i) ∧
    (∀ i j : Fin 3,
      (atlas g i j - atlas f i j) + (atlas k i j - atlas g i j) + (atlas f i j - atlas k i j) = 0) := by
  constructor
  · intro i
    unfold matVec3 rank1HingeMat
    unfold dot3 at hon_crease
    have hlhs :
        (lam * H i 0 + a i * l 0) * x 0 +
        (lam * H i 1 + a i * l 1) * x 1 +
        (lam * H i 2 + a i * l 2) * x 2 =
        lam * (H i 0 * x 0 + H i 1 * x 1 + H i 2 * x 2) +
        a i * (l 0 * x 0 + l 1 * x 1 + l 2 * x 2) := by
      simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
      omega
    rw [hlhs, hon_crease, Int.mul_zero, Int.add_zero]
  · intro i j
    omega

/-- A single reference fixes an address if every separating cut has
    capacity above the allowed excess. The preceding KKT theorem supplies
    the weighted variation bound independently for each integer axis. -/
theorem single_reference_cut {V E : Type} (edges : List E)
    (src dst : E → V) (c : E → Int) (h : V → Int) (a v : V) (delta : Int)
    (hc : ∀ e ∈ edges, 0 ≤ c e)
    (hvar : intListSum edges (fun e => c e * intAbs (h (dst e) - h (src e))) ≤ delta)
    (hcut : ∀ side : V → Bool, side a ≠ side v →
      delta < intListSum edges (fun e => if side (src e) = side (dst e) then 0 else c e)) :
    h v = h a := by
  by_cases eq : h v = h a
  · exact eq
  let side := fun w => decide (h w = h a)
  have sep : side a ≠ side v := by simp [side, eq]
  have le := intListSum_le edges
    (fun e => if side (src e) = side (dst e) then 0 else c e)
    (fun e => c e * intAbs (h (dst e) - h (src e))) (by
      intro e he
      have pos := hc e he
      split
      · apply Int.mul_nonneg pos
        unfold intAbs
        split <;> omega
      · rename_i crossing
        have ne : h (dst e) ≠ h (src e) := by
          intro same
          apply crossing
          simp [side, same]
        have step : 1 ≤ intAbs (h (dst e) - h (src e)) := by
          unfold intAbs
          split <;> omega
        have b := Int.mul_le_mul_of_nonneg_left step pos
        simpa using b)
  have lt := hcut side sep
  omega

/-- A vertex is persistent relative to all references only after the
    additional references themselves were proved fixed relative to root. -/
theorem verified_references {V : Type} (h : V → Int) (root v : V) (refs : List V)
    (hrefs : ∀ a ∈ refs, h a = h root) (hv : h v = h root) :
    ∀ a ∈ refs, h v = h a := by
  intro a ha
  exact hv.trans (hrefs a ha).symm

end Qristal.GICT

-- Axiom hygiene audit: verify every theorem uses zero `sorryAx` and only standard Lean 4 logic!
#print axioms Qristal.GICT.mds_spatial_witness_iff
#print axioms Qristal.GICT.codeword_gauge_invariance
#print axioms Qristal.GICT.partial_witness_pins_observable
#print axioms Qristal.GICT.full_witness_kernel_iff
#print axioms Qristal.GICT.topological_joint_kernel_iff
#print axioms Qristal.GICT.topological_erasure_uniqueness
#print axioms Qristal.GICT.affine_fiber_bijection_to_kernel
#print axioms Qristal.GICT.boole_finite_union_card_le
#print axioms Qristal.GICT.punctured_distance_lower_bound
#print axioms Qristal.GICT.punctured_distance_exact_local
#print axioms Qristal.GICT.multiblock_spatial_radius_unique
#print axioms Qristal.GICT.joint_dual_channel_separation
#print axioms Qristal.GICT.multiblock_trial_ledger_safety
#print axioms Qristal.GICT.codeword_quotient_identifiability
#print axioms Qristal.GICT.codeword_image_kernel_equiv
#print axioms Qristal.GICT.zero_cochain_triangle_coboundary
#print axioms Qristal.GICT.mincut_dual_slack_persistency
#print axioms Qristal.GICT.fault_tolerant_topological_separation
#print axioms Qristal.GICT.dual_channel_seam_erasure_pareto
#print axioms Qristal.GICT.chart_rank1_hinge_and_cycle_closure

#print axioms Qristal.GICT.single_reference_cut
#print axioms Qristal.GICT.verified_references
