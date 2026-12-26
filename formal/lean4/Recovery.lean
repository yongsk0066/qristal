/-
  Exact, finite-model contracts underlying v0.5. No rank oracle or error
  model is postulated. Data for a projection, a coordinate chart or a
  cover are explicit arguments. In particular a term of type Reducer
  must supply both elimination identities. These statements do not
  certify floating point correspondences or observation soundness.
-/
import Std

namespace Qristal.Recovery

abbrev Bits (I : Type) := I → Bool
def zero {I : Type} : Bits I := fun _ => false
def plus {I : Type} (x y : Bits I) : Bits I := fun i => x i ^^ y i
local infixl:65 " ⊹ " => plus

def Linear {I J : Type} (f : Bits I → Bits J) : Prop :=
  ∀ u v, f (u ⊹ v) = f u ⊹ f v

theorem plus_zero {I : Type} (x : Bits I) : x ⊹ zero = x := by
  funext i
  simp [plus, zero]

theorem zero_plus {I : Type} (x : Bits I) : zero ⊹ x = x := by
  funext i
  simp [plus, zero]

theorem plus_self {I : Type} (x : Bits I) : x ⊹ x = zero := by
  funext i
  simp [plus, zero]

theorem plus_assoc {I : Type} (x y z : Bits I) :
    (x ⊹ y) ⊹ z = x ⊹ (y ⊹ z) := by
  funext i
  exact Bool.xor_assoc _ _ _

theorem plus_comm {I : Type} (x y : Bits I) : x ⊹ y = y ⊹ x := by
  funext i
  exact Bool.xor_comm _ _

theorem plus_cancel {I : Type} (x y : Bits I) : (x ⊹ y) ⊹ y = x := by
  rw [plus_assoc, plus_self, plus_zero]

theorem xored_zero {I : Type} (x y : Bits I) : x ⊹ y = zero ↔ x = y := by
  constructor
  · intro h
    calc
      _ = (x ⊹ y) ⊹ y := (plus_cancel x y).symm
      _ = y := by rw [h, zero_plus]
  · rintro rfl
    exact plus_self _

/-- A concrete verification contract for a quotient reducer. Reduction
    adds columns of E, and kills every combination of those columns. -/
structure Reducer {U S : Type} (E : Bits U → Bits S) where
  reduce : Bits S → Bits S
  used : Bits S → Bits U
  change : ∀ s, reduce s = s ⊹ E (used s)
  kills : ∀ x, reduce (E x) = zero
  linear : Linear reduce

theorem quotient_feasibility {U S : Type} {E : Bits U → Bits S}
    (q : Reducer E) (s : Bits S) :
    q.reduce s = zero ↔ ∃ x, E x = s := by
  constructor
  · intro h
    rw [q.change, xored_zero] at h
    exact ⟨q.used s, h.symm⟩
  · rintro ⟨x, rfl⟩
    exact q.kills x

/-- An action contributes a symbol-column combination. Repeated symbols
    are harmless for this implication. Allowing a list of length at most t
    expresses the usual symbol budget when actions include all byte values. -/
def sumActions {A S : Type} (col : A → Bits S) : List A → Bits S
  | [] => zero
  | a :: xs => col a ⊹ sumActions col xs

theorem sum_append {A S : Type} (col : A → Bits S) (l r : List A) :
    sumActions col (l ++ r) = sumActions col l ⊹ sumActions col r := by
  induction l with
  | nil => simp [sumActions, zero_plus]
  | cons a l ih => simp [sumActions, ih, plus_assoc]

theorem linear_sum {A S : Type} (f : Bits S → Bits S) (h : Linear f)
    (col : A → Bits S) (l : List A) :
    f (sumActions col l) = sumActions (fun a => f (col a)) l := by
  induction l with
  | nil =>
    have he := h zero zero
    rw [plus_self, plus_self] at he
    exact he
  | cons a l ih =>
    rw [sumActions, h, ih, sumActions]

theorem fault_tolerant_membership {U S A : Type} {E : Bits U → Bits S}
    (q : Reducer E) (col : A → Bits S) (t : Nat) (s : Bits S) :
    (∃ (l : List A) (x : Bits U), l.length ≤ t ∧ E x = s ⊹ sumActions col l) ↔
    (∃ l : List A, l.length ≤ t ∧
      q.reduce s = sumActions (fun a => q.reduce (col a)) l) := by
  have step (l : List A) :
      (∃ x, E x = s ⊹ sumActions col l) ↔
        q.reduce s = sumActions (fun a => q.reduce (col a)) l := by
    rw [← quotient_feasibility q, q.linear, linear_sum q.reduce q.linear, xored_zero]
  constructor
  · rintro ⟨l, x, h, hx⟩
    exact ⟨l, h, (step l).mp ⟨x, hx⟩⟩
  · rintro ⟨l, h, ht⟩
    obtain ⟨x, hx⟩ := (step l).mpr ht
    exact ⟨l, x, h, hx⟩

structure Witness {U S : Type} (E : Bits U → Bits S) (s : Bits S) where
  row : Bits S → Bool
  add : ∀ u v, row (u ⊹ v) = (row u ^^ row v)
  annihilates : ∀ x, row (E x) = false
  one : row s = true

theorem conflict_witness_sound {U S : Type} {E : Bits U → Bits S}
    {s : Bits S} (w : Witness E s) : ¬ ∃ x, E x = s := by
  rintro ⟨x, hx⟩
  have h := w.annihilates x
  rw [hx, w.one] at h
  contradiction

theorem row_hits_action {U S A : Type} {E : Bits U → Bits S} {s : Bits S}
    (w : Witness E s) (col : A → Bits S) (l : List A)
    (h : w.row (sumActions col l) = true) : ∃ a ∈ l, w.row (col a) = true := by
  induction l with
  | nil =>
    have he := w.add zero zero
    rw [plus_self] at he
    change w.row zero = true at h
    rw [h] at he
    contradiction
  | cons a l ih =>
    cases hv : w.row (col a) with
    | true => exact ⟨a, by simp, hv⟩
    | false =>
      rw [sumActions, w.add, hv, Bool.false_xor] at h
      obtain ⟨b, hb, ht⟩ := ih h
      exact ⟨b, List.mem_cons_of_mem _ hb, ht⟩

/-- A complete branching rule removes one member of the dual support,
    reduces the remaining budget and preserves a representative solution. -/
theorem witness_branching {U S A : Type} {E : Bits U → Bits S} {s : Bits S}
    (w : Witness E s) (col : A → Bits S) (l : List A) (x : Bits U)
    (h : E x = s ⊹ sumActions col l) :
    ∃ a ∈ l, w.row (col a) = true ∧ ∃ r : List A,
      r.length + 1 = l.length ∧ E x = (s ⊹ col a) ⊹ sumActions col r := by
  have h0 := w.annihilates x
  rw [h, w.add, w.one] at h0
  have hit : w.row (sumActions col l) = true := by
    cases hq : w.row (sumActions col l) <;> simp_all
  obtain ⟨a, ha, wa⟩ := row_hits_action w col l hit
  refine ⟨a, ha, wa, ?_⟩
  obtain ⟨u, v, rfl⟩ := List.mem_iff_append.mp ha
  refine ⟨u ++ v, by simp; omega, ?_⟩
  rw [h, sum_append, sumActions, sum_append, ← plus_assoc (sumActions col u),
      plus_comm (sumActions col u) (col a), plus_assoc (col a), plus_assoc]


/-- If a repair at this cost exists, the dual supplies the matching
    lower bound and a necessary subset in the tied tier. -/
theorem bottleneck_tier_hit {U S A : Type} {E : Bits U → Bits S} {s : Bits S}
    (w : Witness E s) (col : A → Bits S) (cost : A → Nat) (t : Nat)
    (lo : ∀ a, cost a < t → w.row (col a) = false)
    (l : List A) (x : Bits U) (h : E x = s ⊹ sumActions col l)
    (hi : ∀ a ∈ l, cost a ≤ t) :
    ∃ a ∈ l, cost a = t ∧ w.row (col a) = true := by
  obtain ⟨a, ha, ht, _⟩ := witness_branching w col l x h
  refine ⟨a, ha, ?_, ht⟩
  apply Nat.le_antisymm (hi a ha)
  apply Nat.le_of_not_lt
  intro hlt
  have he := lo a hlt
  rw [ht] at he
  contradiction

/-- One forward elimination instruction, including the pivot test. -/
def pivot {S : Type} (p : S) (v x : Bits S) : Bits S :=
  if x p then x ⊹ v else x

theorem pivot_linear {S : Type} (p : S) (v : Bits S) : Linear (pivot p v) := by
  intro x y
  funext i
  cases hx : x p <;> cases hy : y p <;>
    simp [pivot, plus, hx, hy] <;>
    cases x i <;> cases y i <;> cases v i <;> decide

/-- The transposed instruction used to lift a row back to the original
    coordinates. The row is a functional, so no representation of a
    matrix or classical finite basis choice is needed. -/
def pull {S : Type} (p : S) (v : Bits S) (r : Bits S → Bool) (x : Bits S) :=
  r x ^^ (x p && r v)

theorem transpose_step {S : Type} (p : S) (v : Bits S) (r : Bits S → Bool)
    (add : ∀ x y, r (x ⊹ y) = (r x ^^ r y)) (x : Bits S) :
    pull p v r x = r (pivot p v x) := by
  cases hx : x p <;> simp [pull, pivot, hx, add]

def eliminate {S : Type} : List (S × Bits S) → Bits S → Bits S
  | [], x => x
  | (p, v) :: ps, x => eliminate ps (pivot p v x)

def reverseRow {S : Type} : List (S × Bits S) → S → Bits S → Bool
  | [], k => fun x => x k
  | (p, v) :: ps, k => pull p v (reverseRow ps k)

theorem eliminate_linear {S : Type} (ps : List (S × Bits S)) :
    Linear (eliminate ps) := by
  induction ps with
  | nil => intro x y; rfl
  | cons z ps ih =>
    obtain ⟨p,v⟩ := z
    intro x y
    simp only [eliminate, pivot_linear p v x y]
    exact ih _ _

theorem reverse_row_exact {S : Type} (ps : List (S × Bits S)) (k : S) (x : Bits S) :
    reverseRow ps k x = eliminate ps x k := by
  induction ps generalizing x with
  | nil => rfl
  | cons z ps ih =>
    obtain ⟨p,v⟩ := z
    have add : ∀ u v, reverseRow ps k (u ⊹ v) = (reverseRow ps k u ^^ reverseRow ps k v) := by
      intro u v
      rw [ih, eliminate_linear ps u v, ih, ih]
      rfl
    rw [reverseRow, transpose_step _ _ _ add, ih]
    rfl

def witness_from_reduction {U S : Type} {E : Bits U → Bits S}
    (ps : List (S × Bits S)) (s : Bits S) (k : S)
    (kill : ∀ x, eliminate ps (E x) = zero) (rhs : eliminate ps s k = true) :
    Witness E s where
  row := reverseRow ps k
  add := by
    intro u v
    rw [reverse_row_exact, eliminate_linear ps u v, reverse_row_exact, reverse_row_exact]
    rfl
  annihilates := by
    intro x
    rw [reverse_row_exact, kill]
    rfl
  one := by rw [reverse_row_exact, rhs]

/-- Filtering each frame before intersecting does not couple the local
    latent variables. Both sides retain a single shared codeword. -/
theorem temporal_affine_elimination {U S T D : Type}
    (E : T → Bits U → Bits S) (q : ∀ t, Reducer (E t))
    (F : T → Bits D → Bits S) (b : T → Bits S) (c : Bits D) :
    (∀ t, ∃ x, E t x = b t ⊹ F t c) ↔
    (∀ t, (q t).reduce (b t) = (q t).reduce (F t c)) := by
  have step (t : T) :
      (∃ x, E t x = b t ⊹ F t c) ↔ (q t).reduce (b t) = (q t).reduce (F t c) := by
    rw [← quotient_feasibility (q t), (q t).linear, xored_zero]
  exact ⟨fun h t => (step t).mp (h t), fun h t => (step t).mpr (h t)⟩

/-- Refining camera samples within a fixed layout. A new mask, basis or
    interleave order has to be modeled by a new H. -/
theorem syndrome_increment {D S : Type} (H : Bits D → Bits S)
    (lin : Linear H) (before after : Bits D) :
    H after = H before ⊹ H (before ⊹ after) := by
  rw [← lin, ← plus_assoc, plus_self, zero_plus]


/-- A transcript of elimination operations stores input coordinates for
    each check-column combination. They can be replayed for any RHS. -/
def transcript {S U : Type} (E : Bits U → Bits S) (ps : List (S × Bits U)) :=
  ps.map (fun z => (z.1, E z.2))

def coefficients {S U : Type} (E : Bits U → Bits S) :
    List (S × Bits U) → Bits S → Bits U
  | [], _ => zero
  | (p, v) :: ps, x =>
    (if x p then v else zero) ⊹ coefficients E ps (pivot p (E v) x)

theorem transcript_sum {S U : Type} (E : Bits U → Bits S) (lin : Linear E)
    (ps : List (S × Bits U)) (x : Bits S) :
    eliminate (transcript E ps) x = x ⊹ E (coefficients E ps x) := by
  have ez := lin zero zero
  rw [plus_self, plus_self] at ez
  induction ps generalizing x with
  | nil => simp [transcript, eliminate, coefficients, ez, plus_zero]
  | cons z ps ih =>
    obtain ⟨p,v⟩ := z
    change eliminate (transcript E ps) (pivot p (E v) x) = _
    rw [ih, coefficients, lin, ← plus_assoc]
    cases hx : x p <;> simp [pivot, hx, ez, plus_zero]

def verified_reducer {U S : Type} (E : Bits U → Bits S) (lin : Linear E)
    (ps : List (S × Bits U))
    (kill : ∀ x, eliminate (transcript E ps) (E x) = zero) : Reducer E where
  reduce := eliminate (transcript E ps)
  used := coefficients E ps
  change := transcript_sum E lin ps
  kills := kill
  linear := eliminate_linear _

/-- No cardinality assumption. Erasing the head from the larger list
    leaves room for the remaining distinct elements. -/
theorem subset_length {X : Type} (l r : List X) (nd : l.Nodup)
    (sub : ∀ v ∈ l, v ∈ r) : l.length ≤ r.length := by
  induction l generalizing r with
  | nil => exact Nat.zero_le _
  | cons x l ih =>
    obtain ⟨hx, hl⟩ := List.nodup_cons.mp nd
    obtain ⟨a, b, rfl⟩ := List.mem_iff_append.mp (sub x (by simp))
    have step : ∀ v ∈ l, v ∈ a ++ b := by
      intro v hv
      have mem := sub v (List.mem_cons_of_mem _ hv)
      have ne : v ≠ x := by rintro rfl; exact hx hv
      simpa [List.mem_append, ne] using mem
    have bound := ih (a ++ b) hl step
    simp at bound ⊢
    omega

theorem injection_bound {m n : Nat} (f : Fin m → Fin n)
    (inj : ∀ i j, f i = f j → i = j) : m ≤ n := by
  have nd (l : List (Fin m)) (h : l.Nodup) : (l.map f).Nodup := by
    induction l with
    | nil => simp
    | cons a l ih =>
      obtain ⟨hm, hn⟩ := List.nodup_cons.mp h
      rw [List.map_cons, List.nodup_cons]
      refine ⟨?_, ih hn⟩
      intro bad
      obtain ⟨i, hi, eq⟩ := List.mem_map.mp bad
      exact hm ((inj i a eq) ▸ hi)
  have h := subset_length _ (List.finRange n)
    (nd _ (List.nodup_finRange m)) (fun x _ => List.mem_finRange x)
  simpa using h

def combine {m n : Nat} (a : Fin m) (b : Fin n) : Fin (m*n) :=
  ⟨m*b.val+a.val, by
    have h := Nat.mul_le_mul_left m b.isLt
    rw [Nat.mul_succ] at h
    omega⟩

def leftIndex {m n : Nat} (hm : 0 < m) (q : Fin (m*n)) : Fin m :=
  ⟨q.val % m, Nat.mod_lt _ hm⟩

def rightIndex {m n : Nat} (hm : 0 < m) (q : Fin (m*n)) : Fin n :=
  ⟨q.val / m, (Nat.div_lt_iff_lt_mul hm).mpr (by rw [Nat.mul_comm n m]; exact q.isLt)⟩

theorem left_inverse {m n : Nat} (hm : 0 < m) (a : Fin m) (b : Fin n) :
    leftIndex hm (combine a b) = a := by
  apply Fin.ext
  exact (Nat.mul_add_mod _ _ _).trans (Nat.mod_eq_of_lt a.isLt)

theorem right_inverse {m n : Nat} (hm : 0 < m) (a : Fin m) (b : Fin n) :
    rightIndex hm (combine a b) = b := by
  apply Fin.ext
  change (m*b.val+a.val)/m = b.val
  rw [Nat.mul_add_div hm, Nat.div_eq_of_lt a.isLt, Nat.add_zero]

theorem combine_inverse {m n : Nat} (hm : 0 < m) (q : Fin (m*n)) :
    combine (leftIndex hm q) (rightIndex hm q) = q := by
  apply Fin.ext
  exact Nat.div_add_mod _ _


/-- Exactly 2^d distinct observed values on a domain. Indices enumerate
    image classes, not parameter settings. A section supplies actual
    representatives, so all uses are constructive. -/
structure Chart {X Y : Type} (domain : X → Prop) (observe : X → Y) (d : Nat) where
  index : X → Fin (2^d)
  rep : Fin (2^d) → X
  valid : ∀ i, domain (rep i)
  back : ∀ i, index (rep i) = i
  classes : ∀ x y, domain x → domain y → (index x = index y ↔ observe x = observe y)

theorem same_chart_size {X Y : Type} {domain : X → Prop} {f : X → Y} {a b : Nat}
    (u : Chart domain f a) (v : Chart domain f b) : a = b := by
  have le {i j : Nat} (p : Chart domain f i) (q : Chart domain f j) : i ≤ j := by
    have bound : 2 ^ i ≤ 2 ^ j := by
      apply injection_bound (fun k => q.index (p.rep k))
      intro k l h
      have h0 := (q.classes _ _ (p.valid k) (p.valid l)).mp h
      have h1 := (p.classes _ _ (p.valid k) (p.valid l)).mpr h0
      simpa only [p.back] using h1
    apply Nat.le_of_not_lt
    intro hlt
    have h0 := Nat.pow_le_pow_right (by decide : 2 > 0) hlt
    have pos : 0 < 2^j := Nat.two_pow_pos _
    change 2 ^ (j+1) ≤ 2 ^ i at h0
    rw [Nat.pow_succ] at h0
    omega
  exact Nat.le_antisymm (le u v) (le v u)

abbrev All {X : Type} := fun _ : X => True
def join {X Y Z : Type} (f : X → Y) (g : X → Z) := fun x => (f x, g x)

/-- A model with observations A and output F. The same argument works
    for arbitrary g with linear A and a supplied translation action,
    but here both maps are the binary maps of the codec. -/
def split_chart {X Y Z : Type} {A : Bits X → Bits Y} {F : Bits X → Bits Z}
    {r k : Nat} {b : Bits Y} (a : Chart All A r)
    (fiber : Chart (fun x => A x = b) F k)
    (lin : Linear A) (out : Linear F) : Chart All (join A F) (r+k) := by
  have hr : 0 < 2^r := Nat.two_pow_pos _
  let base := fiber.rep ⟨0,Nat.two_pow_pos _⟩
  have origin : A base = b := fiber.valid _
  let shift (i : Fin (2^r)) := a.rep i ⊹ base
  let liftX (i : Fin (2^r)) (x : Bits X) := x ⊹ shift i
  let idx (x : Bits X) := a.index x
  have equalA (x y : Bits X) : idx x = idx y ↔ A x = A y :=
    a.classes x y trivial trivial
  have translate (i : Fin (2^r)) (x : Bits X) : A (liftX i x) = A x ⊹ A (a.rep i) ⊹ b := by
    unfold liftX shift
    rw [lin, lin, origin, plus_assoc]
  have norm (x : Bits X) : A (liftX (idx x) x) = b := by
    have eq : A (a.rep (idx x)) = A x := (equalA _ _).mp (a.back _)
    rw [translate, eq, plus_self, zero_plus]
  have restore (i : Fin (2^r)) (j : Fin (2^k)) : idx (liftX i (fiber.rep j)) = i := by
    have hf : A (fiber.rep j) = b := fiber.valid _
    have ha : A (liftX i (fiber.rep j)) = A (a.rep i) := by
      rw [translate, hf, plus_comm b, plus_cancel]
    exact ((equalA _ _).mpr ha).trans (a.back i)
  let code (x : Bits X) := combine (idx x) (fiber.index (liftX (idx x) x))
  let choose (i : Fin (2^r*2^k)) := liftX (leftIndex hr i) (fiber.rep (rightIndex hr i))
  have retraction (i : Fin (2^r * 2^k)) : code (choose i) = i := by
    unfold choose code
    rw [restore]
    unfold liftX
    rw [plus_cancel, fiber.back, combine_inverse]
  have iffcode (x y : Bits X) : code x = code y ↔ join A F x = join A F y := by
    constructor
    · intro h
      have h1 : idx x = idx y := by
        have h1 := congrArg (leftIndex hr) h
        simpa only [code,left_inverse] using h1
      have h2 := congrArg (rightIndex hr) h
      simp only [code,right_inverse] at h2
      have h3 := (fiber.classes _ _ (norm x) (norm y)).mp h2
      unfold liftX at h3
      rw [out x, out y, h1] at h3
      have h4 := congrArg (fun z => z ⊹ F (shift (idx y))) h3
      simp only [plus_cancel] at h4
      exact Prod.ext ((equalA _ _).mp h1) h4
    · intro h
      have h1 := (equalA _ _).mpr (congrArg Prod.fst h)
      have h2 : F x = F y := congrArg Prod.snd h
      have h3 : F (liftX (idx x) x) = F (liftX (idx y) y) := by
        unfold liftX
        rw [out x,out y,h1,h2]
      have h4 := (fiber.classes _ _ (norm x) (norm y)).mpr h3
      unfold code
      rw [h4,h1]
  let card := Nat.pow_add 2 r k
  exact {
    index := fun x => Fin.cast card.symm (code x)
    rep := fun i => choose (Fin.cast card i)
    valid := fun _ => trivial
    back := by intro i; simp [retraction]
    classes := by
      intro x y _ _
      constructor
      · intro eq
        exact (iffcode x y).mp (Fin.ext (congrArg (@Fin.val (2^(r+k))) eq))
      · intro eq
        exact congrArg (Fin.cast card.symm) ((iffcode x y).mpr eq)
  }

theorem affine_codeword_dimension {X Y Z : Type} {A : Bits X → Bits Y}
    {F : Bits X → Bits Z} {r j k : Nat} {b : Bits Y}
    (a : Chart All A r) (stack : Chart All (join A F) j)
    (fiber : Chart (fun x => A x = b) F k) (lin : Linear A) (out : Linear F) :
    j = r + k ∧ k = j - r := by
  have eq := same_chart_size stack (split_chart a fiber lin out)
  exact ⟨eq, by rw [eq, Nat.add_sub_cancel_left]⟩


def stack {X Y Z : Type} (A : Bits X → Bits Y) (L : Bits X → Bits Z) (x : Bits X) :
    Bits (Sum Y Z)
  | Sum.inl i => A x i
  | Sum.inr j => L x j

theorem stack_linear {X Y Z : Type} {A : Bits X → Bits Y} {L : Bits X → Bits Z}
    (ha : Linear A) (hl : Linear L) : Linear (stack A L) := by
  intro u v
  funext k
  cases k <;> simp [stack, ha u v, hl u v, plus]

theorem chart_refinement {X Y : Type} {p q : X → Prop} {F : X → Y} {a b : Nat}
    (u : Chart p F a) (v : Chart q F b) (sub : ∀ x, q x → p x) : b ≤ a := by
  have le : 2 ^ b ≤ 2 ^ a := by
    apply injection_bound (fun i => u.index (v.rep i))
    intro i j h
    have eq := (u.classes _ _ (sub _ (v.valid i)) (sub _ (v.valid j))).mp h
    have h0 := (v.classes _ _ (v.valid i) (v.valid j)).mpr eq
    simpa only [v.back] using h0
  apply Nat.le_of_not_lt
  intro bad
  have h0 := Nat.pow_le_pow_right (by decide : 2 > 0) bad
  have pos : 0 < 2^a := Nat.two_pow_pos _
  change 2 ^ (a+1) ≤ 2 ^ b at h0
  rw [Nat.pow_succ] at h0
  omega

/-- The codomain of A is widened to include L. Report both rank
    increments before subtracting so natural subtraction never hides
    an incorrect negative gain. -/
theorem observation_gain {X Y Z W : Type} {A : Bits X → Bits Y}
    {L : Bits X → Bits W} {F : Bits X → Bits Z} {x : Bits X}
    {r j k r' j' k' : Nat} (lin : Linear A) (extra : Linear L) (out : Linear F)
    (a : Chart All A r) (af : Chart All (join A F) j)
    (al : Chart All (stack A L) r') (alf : Chart All (join (stack A L) F) j')
    (prior : Chart (fun y => A y = A x) F k)
    (post : Chart (fun y => stack A L y = stack A L x) F k') :
    k' ≤ k ∧ (k - k' : Nat) + r + j' = r' + j := by
  have i := (affine_codeword_dimension a af prior lin out).1
  have h := (affine_codeword_dimension al alf post (stack_linear lin extra) out).1
  have ref : k' ≤ k := by
    apply chart_refinement prior post
    intro y eq
    funext z
    exact congrFun eq (Sum.inl z)
  exact ⟨ref, by omega⟩

/-- Forecast for revealing a subset of unknown bits. S selects the bits
    being read, A checks the old unknowns, and restricting A to ker S
    leaves exactly the columns still unknown. The chart on A x = y needs
    a feasible parent. With c independent selected coordinates, k bits
    resolve ambiguity and the other r - r' bits become consistency checks. -/
theorem released_rank_split {X Y Z : Type} {A : Bits X → Bits Y}
    {S : Bits X → Bits Z} {y : Bits Y} {r r' c k : Nat}
    (lin : Linear A) (sel : Linear S)
    (prior : Chart All A r) (selected : Chart All S c)
    (remaining : Chart (fun x => S x = zero) A r')
    (possible : Chart (fun x => A x = y) S k) :
    r' ≤ r ∧ k ≤ c ∧ c = k + (r - r') ∧
      ∀ n : Nat, c + r' ≤ n → n - r = k + (n - c - r') := by
  let rev := split_chart selected remaining sel lin
  let forward : Chart All (join A S) (c + r') := {
    index := rev.index
    rep := rev.rep
    valid := rev.valid
    back := rev.back
    classes := by
      intro x z hx hz
      rw [rev.classes x z hx hz]
      simp only [join, Prod.mk.injEq]
      exact and_comm
  }
  have eq := same_chart_size (split_chart prior possible lin sel) forward
  have le := chart_refinement prior remaining (fun _ _ => trivial)
  refine ⟨le, by omega, by omega, ?_⟩
  intro n bound
  omega

/-- To admit a measured value S t, test the translated syndrome against
    the remaining columns. The dimension forecast alone cannot do this. -/
theorem released_residual {X Y Z : Type} {A : Bits X → Bits Y}
    {S : Bits X → Bits Z} (lin : Linear A) (sel : Linear S)
    (y : Bits Y) (t : Bits X) :
    (∃ x, A x = y ∧ S x = S t) ↔ (∃ z, S z = zero ∧ A z = y ⊹ A t) := by
  constructor
  · rintro ⟨x, hx, hs⟩
    exact ⟨x ⊹ t, by rw [sel, hs, plus_self], by rw [lin, hx]⟩
  · rintro ⟨z, hs, hz⟩
    exact ⟨z ⊹ t, by rw [lin, hz, plus_cancel], by rw [sel, hs, zero_plus]⟩

/-- One wrong known sign can make the old syndrome infeasible even when
    all unknown columns are independent. Correcting that sign changes the
    right-hand side while the column set and its rank stay fixed. -/
theorem independent_columns_infeasible :
    let A : Bits Unit → Bits Bool := fun x i => if i then false else x ()
    Linear A ∧ (∀ x z, A x = A z → x = z) ∧
      (¬ ∃ x, A x = (fun i => i)) ∧ (∃ x, A x = zero) := by
  intro A
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro u v
    funext i
    cases i <;> rfl
  · intro x z h
    funext i
    cases i
    exact congrFun h false
  · rintro ⟨x, h⟩
    have absurd := congrFun h true
    change false = true at absurd
    cases absurd
  · refine ⟨zero, ?_⟩
    funext i
    cases i <;> rfl

/-- Two observations can each have zero marginal information despite
    eliminating the ambiguity together. -/
theorem complementarity :
    (∀ a : Bool, ∃ u v : Bool, (a ^^ u) ≠ (a ^^ v)) ∧
    (∀ b : Bool, ∃ u v : Bool, (u ^^ b) ≠ (v ^^ b)) ∧
    (∀ a b u v : Bool, a = u → b = v → (a ^^ b) = (u ^^ v)) := by
  decide


/- C0 chart gluing. Work entrywise in an exact common integer scale.
   Finite rational data may be cleared of denominators before the test.
   The supplied paths can come from a spanning forest on each component. -/
inductive Walk {V : Type} (edge : V → V → Prop) : V → V → Type where
  | stay (x : V) : Walk edge x x
  | step {x y z : V} (h : edge x y) (tail : Walk edge y z) : Walk edge x z

def followedBy {V : Type} {edge : V → V → Prop} {x y z : V}
    (p : Walk edge x y) (q : Walk edge y z) : Walk edge x z :=
  match p with
  | .stay _ => q
  | .step h r => .step h (followedBy r q)

def walkSum {V : Type} {edge : V → V → Prop} (d : V → V → Int)
    {x y : V} (p : Walk edge x y) : Int :=
  match p with
  | .stay _ => 0
  | @Walk.step _ _ i j _ _ r => d i j + walkSum d r

theorem walk_join {V : Type} {edge : V → V → Prop} (d : V → V → Int)
    {x y z : V} (p : Walk edge x y) (q : Walk edge y z) :
    walkSum d (followedBy p q) = walkSum d p + walkSum d q := by
  induction p with
  | stay => simp [followedBy, walkSum]
  | step h r ih => simp [followedBy, walkSum, ih, Int.add_assoc]

theorem telescoping {V : Type} {edge : V → V → Prop} (d : V → V → Int)
    (H : V → Int) (glue : ∀ i j, edge i j → H j - H i = d i j)
    {x y : V} (p : Walk edge x y) : walkSum d p = H y - H x := by
  induction p with
  | stay => simp [walkSum]
  | step h r ih =>
    rw [walkSum, ih, ← glue _ _ h]
    omega

theorem hinge_cycle_exactness {V : Type} {edge : V → V → Prop}
    (d : V → V → Int) (root : V)
    (out : ∀ i, Walk edge root i) (back : ∀ i, Walk edge i root) :
    (∀ p : Walk edge root root, walkSum d p = 0) ↔
    (∃ H : V → Int, ∀ i j, edge i j → H j - H i = d i j) := by
  constructor
  · intro closed
    refine ⟨fun i => walkSum d (out i), ?_⟩
    intro i j h
    have a := closed (followedBy (out i) (.step h (back j)))
    have b := closed (followedBy (out j) (back j))
    rw [walk_join, walkSum] at a
    rw [walk_join] at b
    change walkSum d (out j) - walkSum d (out i) = d i j
    omega
  · rintro ⟨H, glue⟩ p
    rw [telescoping d H glue]
    omega

def linearTerm (u v : Int) (p : Int × Int × Int) := p.1 * u + p.2.1 * v + p.2.2
def columnSum (rows : List (Int × Int × Int)) (k : (Int × Int × Int) → Int) :=
  (rows.map k).sum

/-- The vector on each row is an oriented hinge covector multiplied
    by its scalar smoothing cofactor. Shared incidence kills the third
    scalar constraint whenever the first two sum to zero. -/
theorem shared_incidence {u v : Int} (rows : List (Int × Int × Int))
    (h : ∀ p ∈ rows, linearTerm u v p = 0) :
    columnSum rows (fun p => p.1) * u + columnSum rows (fun p => p.2.1) * v +
        columnSum rows (fun p => p.2.2) = 0 := by
  induction rows with
  | nil => simp [columnSum]
  | cons z zs ih =>
    have hz := h z (by simp)
    have tail := ih (fun t ht => h t (List.mem_cons_of_mem _ ht))
    unfold linearTerm at hz
    simp only [columnSum, List.map_cons, List.sum_cons, Int.add_mul] at tail ⊢
    omega

theorem incidence_redundancy {u v : Int} (rows : List (Int × Int × Int))
    (h : ∀ p ∈ rows, linearTerm u v p = 0)
    (x : columnSum rows (fun p => p.1) = 0)
    (y : columnSum rows (fun p => p.2.1) = 0) :
    columnSum rows (fun p => p.2.2) = 0 := by
  simpa [x,y] using shared_incidence rows h

/-- An arbitrarily small nonzero incidence defect can collapse the
    nullspace. The coordinates and defect use a common exact scale. -/
theorem displaced_third_line (a b c δ : Int) (h : δ ≠ 0)
    (x : a + c = 0) (y : b + c = 0) (z : c * δ = 0) :
    a = 0 ∧ b = 0 ∧ c = 0 := by
  have hc := (Int.mul_eq_zero.mp z).resolve_right h
  exact ⟨by omega, by omega, hc⟩


/-- At one frozen linearization, T maps residual coefficients into
    projective coordinates. It need not be a projector for the following
    span identity. The regularizer must be transported as well. -/
def inc {G : Type} (a b : G → Int) := fun i => a i + b i
def dec {G : Type} (a b : G → Int) := fun i => a i - b i

theorem residual_rebase {G U S : Type}
    (J : (G → Int) → S → Int)
    (add : ∀ a b i, J (inc a b) i = J a i + J b i)
    (D : U → S → Int) (T : U → G → Int) (a : G → Int) (u : U) :
    inc (J (inc a (T u))) (dec (D u) (J (T u))) = inc (J a) (D u) := by
  funext i
  unfold inc dec
  have h := add a (T u) i
  unfold inc at h
  omega

theorem inc_dec {G : Type} (a b : G → Int) : inc (dec a b) b = a := by
  funext i
  simp only [inc, dec]
  omega

theorem dec_inc {G : Type} (a b : G → Int) : dec (inc a b) b = a := by
  funext i
  simp only [inc, dec]
  omega

/-- Equality of attainable observation and prior pairs, stronger than
    comparing the unregularized spans. This holds on the accepted
    projective coordinate space, not after dropping an extra direction. -/
theorem residual_projection_span {G U S P : Type}
    (J : (G → Int) → S → Int)
    (add : ∀ a b i, J (inc a b) i = J a i + J b i)
    (D : U → S → Int) (T : U → G → Int)
    (prior : (G → Int) → U → P) (z : S → Int) (e : P) :
    (∃ a u, inc (J a) (D u) = z ∧ prior a u = e) ↔
    (∃ b u, inc (J b) (dec (D u) (J (T u))) = z ∧ prior (dec b (T u)) u = e) := by
  constructor
  · rintro ⟨a, u, hz, he⟩
    exact ⟨inc a (T u), u, (residual_rebase J add D T a u).trans hz,
      by rw [dec_inc]; exact he⟩
  · rintro ⟨b, u, hz, he⟩
    refine ⟨dec b (T u), u, ?_, he⟩
    rw [← residual_rebase J add D T, inc_dec]
    exact hz

def Possible {G C : Type} (admitted : G → C → Prop) (c : C) := ∃ g, admitted g c

/-- Soundness is a relation between a physical model and the computed
    outer sets, not the stability of the threshold at a single pixel. -/
structure Cover {G C : Type} (admitted : G → C → Prop) (R : Type) where
  inside : R → G → Prop
  outer : R → C → Prop
  complete : ∀ g c, admitted g c → ∃ j, inside j g
  sound : ∀ g c j, admitted g c → inside j g → outer j c

theorem geometry_cover_certification {G C R : Type} {admitted : G → C → Prop}
    (proof : Cover admitted R) (unique : C)
    (one : ∀ j c, proof.outer j c → c = unique) :
    ∀ c, Possible admitted c → c = unique := by
  rintro c ⟨g, h⟩
  obtain ⟨j, hj⟩ := proof.complete g c h
  exact one j c (proof.sound g c j h hj)

theorem geometry_cover_impossible {G C R : Type} {admitted : G → C → Prop}
    (proof : Cover admitted R) (empty : ∀ j c, ¬ proof.outer j c) :
    ¬ ∃ c, Possible admitted c := by
  rintro ⟨c, g, h⟩
  obtain ⟨j, hj⟩ := proof.complete g c h
  exact empty j c (proof.sound g c j h hj)

theorem geometry_cover_payload {G C R P : Type} {admitted : G → C → Prop}
    (proof : Cover admitted R) (parse : C → Option P) (payload : P)
    (one : ∀ j c, proof.outer j c → parse c = some payload) :
    ∀ c, Possible admitted c → parse c = some payload := by
  rintro c ⟨g, h⟩
  obtain ⟨j, hj⟩ := proof.complete g c h
  exact one j c (proof.sound g c j h hj)

theorem incomplete_search_counterexample :
    (∀ b : Bool, b = false → b = false) ∧ (∃ b : Bool, b ≠ false) := by
  exact ⟨fun _ h => h, true, by decide⟩

theorem sampled_distance_is_upper {X : Type} (cost : X → Nat)
    (global sampled : X) (best : ∀ x, cost global ≤ cost x) :
    cost global ≤ cost sampled := best sampled


/-- Ordered erasure columns in reverse insertion order. An entry is the
    pivot coordinate and the *original* syndrome column, before reduction.
    This finite proof works on arbitrary binary columns. -/
def earlierPivots {S : Type} : List (S × Bits S) → List (S × Bits S)
  | [] => []
  | (p, c) :: tail =>
    let q := earlierPivots tail
    q ++ [(p, eliminate q c)]

def independentPivots {S : Type} : List (S × Bits S) → Prop
  | [] => True
  | (p, c) :: tail =>
      independentPivots tail ∧ eliminate (earlierPivots tail) c p = true

def assemble {S : Type} : List (S × Bits S) → List Bool → Bits S
  | (_, c) :: tail, b :: xs => (if b then c else zero) ⊹ assemble tail xs
  | _, _ => zero

/-- Back substitution does not store the inverse column matrix. Peeling
    an erased variable removes the original column from the RHS. -/
def peel {S : Type} : List (S × Bits S) → Bits S → List Bool × Bits S
  | [], x => ([], x)
  | (p, c) :: tail, x =>
    let b := eliminate (earlierPivots tail) x p
    let y := if b then x ⊹ c else x
    let z := peel tail y
    (b :: z.1, z.2)

theorem eliminate_append {S : Type} (l r : List (S × Bits S)) (x : Bits S) :
    eliminate (l ++ r) x = eliminate r (eliminate l x) := by
  induction l generalizing x with
  | nil => rfl
  | cons v l ih =>
    obtain ⟨p,c⟩ := v
    exact ih (pivot p c x)

theorem choose_last_pivot {S : Type} (q : List (S × Bits S)) (v t : Bits S)
    (ht : eliminate q t = zero) (b : Bool) :
    eliminate q ((if b then v else zero) ⊹ t) = if b then eliminate q v else zero := by
  cases b
  · simpa only [Bool.false_eq_true, ite_false, zero_plus] using ht
  · simp only [ite_true, eliminate_linear q v t, ht, plus_zero]

theorem eliminates_assembled {S : Type} (l : List (S × Bits S))
    (h : independentPivots l) (xs : List Bool) (len : xs.length = l.length) :
    eliminate (earlierPivots l) (assemble l xs) = zero := by
  induction l generalizing xs with
  | nil => cases xs <;> rfl
  | cons v ts ih =>
    obtain ⟨p,c⟩ := v
    cases xs with
    | nil => exact False.elim ((Nat.succ_ne_zero _) len.symm)
    | cons b bs =>
      obtain ⟨ht,hp⟩ := h
      have rest := ih ht bs (Nat.succ.inj len)
      simp only [earlierPivots, assemble, eliminate_append, choose_last_pivot _ _ _ rest]
      cases b <;> simp [eliminate, pivot, hp, zero, plus_self]

theorem peel_inverts {S : Type} (l : List (S × Bits S))
    (h : independentPivots l) (xs : List Bool) (len : xs.length = l.length) :
    peel l (assemble l xs) = (xs, zero) := by
  induction l generalizing xs with
  | nil => cases xs with
    | nil => rfl
    | cons => exact False.elim ((Nat.succ_ne_zero _) len)
  | cons v ts ih =>
    obtain ⟨p,c⟩ := v
    cases xs with
    | nil => exact False.elim ((Nat.succ_ne_zero _) len.symm)
    | cons b bs =>
      obtain ⟨ht,hp⟩ := h
      have rest := eliminates_assembled ts ht bs (Nat.succ.inj len)
      have undo := ih ht bs (Nat.succ.inj len)
      have cancel : (c ⊹ assemble ts bs) ⊹ c = assemble ts bs := by
        rw [plus_comm c, plus_cancel]
      simp only [assemble, peel, choose_last_pivot _ _ _ rest]
      cases b <;> simp [hp, cancel, undo, zero_plus, zero]

theorem peel_sound {S : Type} (l : List (S × Bits S)) (x : Bits S) :
    (peel l x).1.length = l.length ∧ assemble l (peel l x).1 ⊹ (peel l x).2 = x := by
  induction l generalizing x with
  | nil => exact ⟨rfl, zero_plus x⟩
  | cons v ts ih =>
    obtain ⟨p,c⟩ := v
    simp only [peel]
    cases h : eliminate (earlierPivots ts) x p with
    | false =>
      have e := ih x
      simp [assemble, e.1, zero_plus, e.2]
    | true =>
      have e := ih (x ⊹ c)
      simp [assemble, e.1, plus_assoc, e.2, ← plus_assoc c x, plus_comm c x, plus_self, plus_zero]

theorem peel_exact {S : Type} (l : List (S × Bits S))
    (h : independentPivots l) (x : Bits S) :
    (peel l x).2 = zero ↔ ∃ xs : List Bool, xs.length = l.length ∧ assemble l xs = x := by
  constructor
  · intro hz
    obtain ⟨len,eq⟩ := peel_sound l x
    rw [hz, plus_zero] at eq
    exact ⟨_, len, eq⟩
  · rintro ⟨xs, len, rfl⟩
    rw [peel_inverts l h xs len]

theorem peel_unique {S : Type} (l : List (S × Bits S)) (h : independentPivots l)
    (a b : List Bool) (ha : a.length = l.length) (hb : b.length = l.length)
    (eq : assemble l a = assemble l b) : a = b := by
  have p := peel_inverts l h a ha
  rw [eq, peel_inverts l h b hb] at p
  exact (congrArg Prod.fst p).symm


/-- Minimax recovery over nested supports. A parity row witnessing
    infeasibility just below tier t rules out *all* cheaper supports.
    Every solution within t hits this row at cost exactly t, even if
    different solutions use different tied locations. -/
theorem first_tier_hit {U S A : Type} {E : Bits U → Bits S} {s : Bits S}
    (w : Witness E s) (col : A → Bits S) (cost : A → Nat) (t : Nat)
    (cheaper : ∀ a, cost a < t → w.row (col a) = false)
    (u : Bits U) (l : List A) (allowed : ∀ a ∈ l, cost a ≤ t)
    (complete : E u ⊹ sumActions col l = s) :
    ∃ a ∈ l, cost a = t ∧ w.row (col a) = true := by
  have h := (congrArg w.row complete).trans w.one
  rw [w.add, w.annihilates, Bool.false_xor] at h
  obtain ⟨a,mem,yes⟩ := row_hits_action w col l h
  refine ⟨a,mem,?_,yes⟩
  have min : ¬cost a < t := by
    intro low
    rw [cheaper a low] at yes
    contradiction
  exact Nat.le_antisymm (allowed a mem) (Nat.le_of_not_lt min)

/-- A smaller support has a solution only if the precharged envelope does.
    This is pure containment. No syndrome distribution is assumed. -/
theorem nested_charge {U S A : Type} {E : Bits U → Bits S}
    (col : A → Bits S) (cost : A → Nat) (t top : Nat) (le : t ≤ top)
    (s : Bits S) (feasible : ∃ u l, (∀ a ∈ l, cost a ≤ t) ∧
      E u ⊹ sumActions col l = s) :
    ∃ u l, (∀ a ∈ l, cost a ≤ top) ∧ E u ⊹ sumActions col l = s := by
  obtain ⟨u,l,h,eq⟩ := feasible
  exact ⟨u,l,fun a m => Nat.le_trans (h a m) le,eq⟩

/-- A unique cheapest correction need not be the true transmitted word.
    Two different valid words, 00 and 11, both meet the repetition check.
    From 01 we may flip the cheaper coordinate and recover the wrong one. -/
theorem unique_cheapest_counterexample :
    let seen : Bool × Bool := (false, true)
    let trueWord : Bool × Bool := (true, true)
    let cheap : Bool × Bool := (seen.1, !seen.2)
    (cheap.1 = cheap.2) ∧ (trueWord.1 = trueWord.2) ∧ cheap ≠ trueWord ∧
    (∀ x : Bool × Bool, x.1 = seen.1 → x.1 = x.2 → x = cheap) := by
  refine ⟨rfl,rfl,by decide,?_⟩
  rintro ⟨x,y⟩ h eq
  change x = false at h
  change x = y at eq
  rw [← eq, h]
  rfl

/-- Projection through an unobserved assignment family. P combines
    an optional non-injective sketch and the quotient by the changes
    of each half. It need only annihilate these changes. A surviving
    support is not a promise that any discrete assignment uses it. -/
theorem assignment_projection {U S J : Type} {E : Bits U → Bits S}
    (q : Reducer E) (P : Bits S → Bits J) (hP : Linear P)
    (anchor left right error : Bits S)
    (hleft : P (q.reduce left) = zero) (hright : P (q.reduce right) = zero)
    (member : ∃ x, E x = ((anchor ⊹ left) ⊹ right) ⊹ error) :
    P (q.reduce anchor) = P (q.reduce error) := by
  have h := (quotient_feasibility q _).mpr member
  rw [q.linear, xored_zero] at h
  have e := congrArg P h
  rw [q.linear, q.linear, hP, hP, hleft, hright, plus_zero, plus_zero] at e
  exact e

/-- Meeting reduced keys on the same ID is necessary.  This also
    applies to a support obtained by padding with zero impulses. -/
theorem support_projection {U S J : Type} {E : Bits U → Bits S}
    (q : Reducer E) (P : Bits S → Bits J) (hP : Linear P)
    (left right error : Bits S)
    (herr : P (q.reduce error) = zero)
    (member : ∃ x, E x = (left ⊹ right) ⊹ error) :
    P (q.reduce left) = P (q.reduce right) := by
  have h := (quotient_feasibility q _).mpr member
  rw [q.linear, xored_zero] at h
  have e := congrArg P h
  rw [q.linear, hP, herr, xored_zero] at e
  exact e

/-- A shortening with distance at least ec+1 has either the same
    word or more than ec distinct positions witnessing a difference.
    This is the distance assumption, not a proof of RS construction. -/
def Separated {I V : Type} (code : (I → V) → Prop) (ec : Nat) : Prop :=
  ∀ a b, code a → code b → a = b ∨
    ∃ w : List I, w.Nodup ∧ ec < w.length ∧ ∀ i ∈ w, a i ≠ b i

def AgreesOff {I V : Type} (obs word : I → V) (lost errors : List I) : Prop :=
  ∀ i, i ∉ lost → i ∉ errors → word i = obs i

/-- Uniqueness of the correction in one block even when its witness
    uses fewer errors than the allowed radius. Count partial erasures
    only for this sufficient distance test. -/
theorem screened_word_unique {I V : Type} [DecidableEq I]
    {code : (I → V) → Prop} {ec radius : Nat} (sep : Separated code ec)
    (obs a b : I → V) (lost support other : List I)
    (ha : code a) (hb : code b) (hsa : AgreesOff obs a lost support)
    (hsb : AgreesOff obs b lost other)
    (hcount : lost.length + support.length + radius ≤ ec) (budget : other.length ≤ radius) :
    a = b := by
  rcases sep a b ha hb with eq | ⟨w, distinct, far, differ⟩
  · exact eq
  have covered : ∀ i ∈ w, i ∈ (lost ++ support) ++ other := by
    intro i hi
    rw [List.mem_append, List.mem_append]
    rcases Decidable.em (i ∈ lost) with hl | hl
    · exact Or.inl (Or.inl hl)
    rcases Decidable.em (i ∈ support) with hs | hs
    · exact Or.inl (Or.inr hs)
    rcases Decidable.em (i ∈ other) with he | he
    · exact Or.inr he
    exact False.elim (differ i hi ((hsa i hl hs).trans (hsb i hl he).symm))
  have bound := subset_length _ _ distinct covered
  simp only [List.length_append] at bound
  exact False.elim ((Nat.not_lt_of_le (Nat.le_trans (Nat.le_trans bound (Nat.add_le_add_left budget _)) hcount)) far)

/-- The syntax veto is sound on a *fixed* version and block layout.
    No assertions on other formats or observations follow. -/
theorem invalid_syntax_impossible {B I V : Type}
    (admitted : (B → I → V) → Prop)
    (parses : (B → I → V) → Prop)
    (a : B → I → V)
    (single : ∀ b, admitted b → ∀ k, a k = b k)
    (invalid : ¬ parses a) :
    ¬ ∃ b, admitted b ∧ parses b := by
  rintro ⟨b, h, valid⟩
  have eq : a = b := funext (single b h)
  exact invalid (eq.symm ▸ valid)

/-- Long division through the five possible leading terms of the BCH
    remainder. The resulting word includes the QR format mask. -/
def printedFormat (x : Nat) : Nat :=
  let value := x <<< 10
  let rem := [4,3,2,1,0].foldl (fun r j =>
      if r.testBit (10+j) then r ^^^ (0x537 <<< j) else r) value
  (value + rem) ^^^ 0x5412

def printedWords : List Nat := (List.range 32).map printedFormat

def mismatch15 (a b : Nat) : List Nat :=
  (List.range 15).filter (fun i => a.testBit i != b.testBit i)

set_option maxHeartbeats 8000000 in
theorem protected_format_table :
    printedWords.Nodup ∧
    (printedWords.all (fun a => a < 32768 &&
      printedWords.all (fun b => a == b || decide (6 < (mismatch15 a b).length)))) = true := by
  decide +kernel

def printedCode (x : Nat → Bool) : Prop := ∃ a ∈ printedWords, x = a.testBit

theorem format_distance_seven : Separated printedCode 6 := by
  rintro _ _ ⟨a, am, rfl⟩ ⟨b, bm, rfl⟩
  rcases Decidable.em (a = b) with h | h
  · subst b; exact Or.inl rfl
  have table := List.all_eq_true.mp protected_format_table.2 a am
  simp only [Bool.and_eq_true] at table
  have far := List.all_eq_true.mp table.2 b bm
  refine Or.inr ⟨mismatch15 a b, List.Nodup.sublist List.filter_sublist (by decide +kernel : (List.range 15).Nodup), ?_, ?_⟩
  · rw [Bool.or_eq_true] at far
    exact of_decide_eq_true (far.resolve_left (fun hab => h (Nat.eq_of_beq_eq_true hab)))
  · intro i hi
    have ne : ∀ p q : Bool, (p != q) = true → p ≠ q := by decide
    exact ne _ _ (List.mem_filter.mp hi).2

/-- Measured, unpunctured locations must independently corroborate
    the anchor. Only the 15 differing positions matter in the proof. -/
theorem punctured_format_unique (obs a b : Nat → Bool)
    (lost edits other : List Nat) (ha : printedCode a) (hb : printedCode b)
    (hs : AgreesOff obs a lost edits) (ht : AgreesOff obs b lost other)
    (left : 2 * edits.length + lost.length ≤ 6)
    (right : 2 * other.length + lost.length ≤ 6) : a = b :=
  screened_word_unique (radius := other.length) format_distance_seven obs a b
    lost edits other ha hb hs ht (by omega) (by omega)

def formatChoose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _+1 => 0
  | n+1, k+1 => formatChoose n k + formatChoose n (k+1)

def formatMultiplicity : Nat :=
  ((List.range 6).map (fun i =>
    let z := i+1
    2 * formatChoose 15 z * 2^z *
      (((List.range ((6-z)/2 + 1)).map (fun d => formatChoose (15-z) d)).sum)
  )).sum

/-- Support envelope at the old charge for all complete pairs.
    Counts positions, both assignments of unread bits, damaged side
    and visible error locations. No distributional claim follows. -/
theorem punctured_format_charge :
    formatMultiplicity = 1535272 ∧
    1 * 2^28 + 30 * 2^22 + 210 * 2^19 + 910 * 2^15 + formatMultiplicity ≤ 2^29 ∧
    2^28 < 1 * 2^27 + 30 * 2^21 + 210 * 2^18 + 910 * 2^14 + formatMultiplicity := by
  decide +kernel


/-- Mandatory holes e, complete tiers of size p and w, and t unlocked
    outside bits. This bounds the search volume before checking parity.
    It gives no probability under data-dependent sensor selection. -/
theorem two_family_support_charge (e p w t k b : Nat)
    (wide : p ≤ b) (narrow : k + w ≤ b) (price : t ≤ 2^k) :
    2^e * (2^p + t * 2^w) ≤ 2^(e + b.succ) := by
  have small : t * 2^w ≤ 2^b := by
    have bound := Nat.mul_le_mul_right (2^w) price
    rw [← Nat.pow_add] at bound
    exact Nat.le_trans bound (Nat.pow_le_pow_right (by decide) narrow)
  rw [Nat.pow_add, Nat.pow_succ, Nat.mul_two]
  exact Nat.mul_le_mul_left _ (Nat.add_le_add (Nat.pow_le_pow_right (by decide) wide) small)

/-- The exception must match in the full quotient by the narrow tier
    including original erasures. A matching hash is insufficient. -/
theorem one_exception_match {U S : Type} {E : Bits U → Bits S}
    (q : Reducer E) (s h : Bits S) :
    (∃ x, E x ⊹ h = s) ↔ q.reduce s = q.reduce h := by
  have eq : (∃ x, E x ⊹ h = s) ↔ ∃ x, E x = s ⊹ h := by
    constructor
    · rintro ⟨x,hx⟩
      exact ⟨x, by rw [← hx, plus_cancel]⟩
    · rintro ⟨x,hx⟩
      exact ⟨x, by rw [hx, plus_cancel]⟩
  rw [eq, ← quotient_feasibility q, q.linear, xored_zero]

/-- Uniqueness within the second family. Exclusion of the primary family
    is a separate condition. Interruption after a match leaves the
    premise concerning all other columns unproved. -/
theorem one_exception_unique {U S J : Type} {E : Bits U → Bits S}
    (q : Reducer E) (s : Bits S) (col : J → Bits S)
    (independent : ∀ x y, E x = E y → x = y)
    (j : J) (found : q.reduce s = q.reduce (col j))
    (only : ∀ i, q.reduce s = q.reduce (col i) → i = j) :
    ∃ x, E x ⊹ col j = s ∧ ∀ i y, E y ⊹ col i = s → i = j ∧ y = x := by
  obtain ⟨x,hx⟩ := (one_exception_match q s (col j)).mpr found
  refine ⟨x,hx,?_⟩
  intro i y hy
  have hi := only i ((one_exception_match q s (col i)).mp ⟨y,hy⟩)
  refine ⟨hi,independent y x ?_⟩
  rw [hi] at hy
  calc
    _ = (E y ⊹ col j) ⊹ col j := (plus_cancel _ _).symm
    _ = E x := by rw [hy, ← hx, plus_cancel]

/-- Changing signs in the original charged prefix E preserves the
    separating row. This includes any originally erased columns. -/
def exchangedWitness {U S : Type} {E : Bits U → Bits S} {s : Bits S}
    (w : Witness E s) (update : Bits U) : Witness E (s ⊹ E update) where
  row := w.row
  add := w.add
  annihilates := w.annihilates
  one := by rw [w.add, w.one, w.annihilates]; rfl

theorem inside_changes_insufficient {U S : Type} {E : Bits U → Bits S} {s : Bits S}
    (w : Witness E s) (update : Bits U) :
    ¬ ∃ x, E x = s ⊹ E update :=
  conflict_witness_sound (exchangedWitness w update)

/-- Retiring a position can free capacity for a previously excluded
    column. At least one newly reachable column must hit the original
    witness. This does not identify which measurement is wrong. -/
theorem support_exchange_necessary {U S J : Type} {E : Bits U → Bits S} {s : Bits S}
    (w : Witness E s) (update remaining : Bits U) (col : J → Bits S) (added : List J)
    (resolved : E remaining ⊹ sumActions col added = s ⊹ E update) :
    ∃ j ∈ added, w.row (col j) = true := by
  have hit := congrArg w.row resolved
  rw [w.add, w.add, w.annihilates, w.one, w.annihilates, Bool.false_xor] at hit
  exact row_hits_action w col added hit


/-- Fixed supported taps outside a patch and its local neighborhood.
    Bias uses common integer units, 9 * (20 * tap - 13 * localMean).
    Before rounding, the two reliable signs at unit magnitude are
    separated by 40 * halfRange on both sides of 63 * midpoint. -/
def agreesAtLevel {I : Type} (keep : Bits I) (bias : I → Int)
    (mid half : Int) (physical : Bits I) : Prop :=
  ∀ i, keep i = true →
    (bias i - 63 * mid ≤ -(40 * half) → physical i = true) ∧
    (40 * half ≤ bias i - 63 * mid → physical i = false)

/-- For a common interval of midpoints and an upper bound on half-range,
    retain only signs that are forced throughout the interval. -/
def levelKnown {I : Type} (keep : Bits I) (bias : I → Int)
    (lo hi radius : Int) : Bits I :=
  fun i => keep i && decide (bias i - 63 * lo ≤ -(40 * radius) ∨
                               40 * radius ≤ bias i - 63 * hi)

def levelBase {I : Type} (bias : I → Int) (lo radius : Int) : Bits I :=
  fun i => decide (bias i - 63 * lo ≤ -(40 * radius))

def outsideKnown {I : Type} (known update : Bits I) : Bits I :=
  fun i => if known i then false else update i

theorem level_envelope {I : Type} {keep : Bits I} {bias : I → Int}
    {lo mid hi half radius : Int} {c : Bits I}
    (left : lo ≤ mid) (right : mid ≤ hi) (width : half ≤ radius)
    (ok : agreesAtLevel keep bias mid half c) :
    outsideKnown (levelKnown keep bias lo hi radius) (c ⊹ levelBase bias lo radius)
      = c ⊹ levelBase bias lo radius := by
  funext i
  unfold outsideKnown
  split
  · rename_i h
    simp only [levelKnown, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨dark, light⟩ := ok i h.1
    by_cases low : bias i - 63 * lo ≤ -(40 * radius)
    · have placement := dark (by omega)
      simp [plus, levelBase, placement, low]
    · have high := h.2.resolve_left low
      have placement := light (by omega)
      simp [plus, levelBase, placement, low]
  · rfl

/-- H operates on physical signs with the fixed mask folded into target.
    Each interval may have a different separating row. A witness for every
    interval suffices, even without a common witness for their union.
    This only covers the specified erasure model and trusted signs. -/
theorem level_cover_exclusion {I S J : Type} {H : Bits I → Bits S} (linear : Linear H)
    (target : Bits S) (keep : Bits I) (bias : I → Int) (lo hi radius : J → Int)
    (eligible : Int → Int → Prop)
    (cover : ∀ m h, eligible m h → ∃ j, lo j ≤ m ∧ m ≤ hi j ∧ h ≤ radius j)
    (w : ∀ j, Witness
      (fun x => H (outsideKnown (levelKnown keep bias (lo j) (hi j) (radius j)) x))
      (target ⊹ H (levelBase bias (lo j) (radius j)))) :
    ¬ ∃ m h c, eligible m h ∧ agreesAtLevel keep bias m h c ∧ H c = target := by
  rintro ⟨m, h, c, member, ok, code⟩
  obtain ⟨j, left, right, width⟩ := cover m h member
  apply conflict_witness_sound (w j)
  refine ⟨c ⊹ levelBase bias (lo j) (radius j), ?_⟩
  rw [level_envelope left right width ok, linear, code]

end Qristal.Recovery
