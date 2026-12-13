/-
  Signed dual receipts for one integer TV objective, one coordinate.
  The capacities, jumps and graph are fixed. These are mathematical
  integers. A checked flow is needed again after any change of graph.
-/
import Std

namespace Qristal.GraphFace

structure Edge (V : Type) where
  src : V
  dst : V
  jump : Int
  weight : Int
  flow : Int

variable {V : Type}

def pos (a : Int) := if a > 0 then a else 0

def sum (f : Edge V → Int) : List (Edge V) → Int
  | [] => 0
  | e :: es => f e + sum f es

def delta (z : V → Int) (e : Edge V) := z e.dst - z e.src
def residual (z : V → Int) (e : Edge V) := delta z e - e.jump
def shifted (z h : V → Int) := fun i => z i + h i

def price (w r : Int) := w * (pos r + pos (-r))
def gap (w f r : Int) := (w - f) * pos r + (w + f) * pos (-r)

def energy (es : List (Edge V)) (z : V → Int) :=
  sum (fun e => price e.weight (residual z e)) es

def excess (es : List (Edge V)) (z h : V → Int) :=
  sum (fun e => gap e.weight e.flow (residual z e + delta h e)) es

def tight (w f r : Int) :=
  -w ≤ f ∧ f ≤ w ∧ (0 < r → f = w) ∧ (r < 0 → f = -w)

def feasible (es : List (Edge V)) (z : V → Int) :=
  ∀ e ∈ es, tight e.weight e.flow (residual z e)

def balanced (es : List (Edge V)) :=
  ∀ h : V → Int, sum (fun e => e.flow * delta h e) es = 0

theorem decompose (w f r : Int) :
    price w r = gap w f r + f * r := by
  have sign : r = pos r - pos (-r) := by unfold pos; split <;> split <;> omega
  have p : f * r = f * pos r - f * pos (-r) := by
    rw [← Int.mul_sub, ← sign]
  unfold gap price
  rw [Int.mul_add, Int.sub_mul, Int.add_mul, p]
  omega

theorem complementary (w f r : Int) (ht : tight w f r) : gap w f r = 0 := by
  unfold gap pos
  split
  case isTrue h =>
    have hz : ¬(-r > 0) := by omega
    rw [ite_eq_right hz, ht.2.2.1 h]
    simp
  case isFalse =>
    split
    case isTrue _ =>
      rw [ht.2.2.2 (by omega), show w + -w = 0 by omega]
      simp
    case isFalse => simp

theorem change (es : List (Edge V)) (z h : V → Int) (ok : feasible es z) :
    energy es (shifted z h) - energy es z =
      excess es z h + sum (fun e => e.flow * delta h e) es := by
  unfold energy excess
  induction es with
  | nil => simp [sum]
  | cons e es ih =>
    have he := complementary _ _ _ (ok e (by simp))
    have ht := ih (fun i hi => ok i (by simp [hi]))
    have r : residual (shifted z h) e = residual z e + delta h e := by
      unfold residual delta shifted
      omega
    simp only [sum, r]
    rw [decompose, decompose e.weight e.flow (residual z e), he, Int.mul_add e.flow]
    omega

/-- A zero-divergence witness removes the signed linear term globally. -/
theorem exact_gap (es : List (Edge V)) (z h : V → Int)
    (ok : feasible es z) (flow : balanced es) :
    energy es (shifted z h) - energy es z = excess es z h := by
  rw [change es z h ok, flow h, Int.add_zero]

theorem pos_nonneg (a : Int) : 0 ≤ pos a := by unfold pos; split <;> omega

theorem gap_nonneg {w f : Int} (lo : -w ≤ f) (hi : f ≤ w) (r : Int) :
    0 ≤ gap w f r := by
  exact Int.add_nonneg (Int.mul_nonneg (by omega) (pos_nonneg _))
    (Int.mul_nonneg (by omega) (pos_nonneg _))

theorem gap_zero_iff {w f : Int} (lo : -w ≤ f) (hi : f ≤ w) (r : Int) :
    gap w f r = 0 ↔ (f < w → r ≤ 0) ∧ (-w < f → 0 ≤ r) := by
  constructor
  · intro zg
    unfold gap at zg
    constructor
    · intro small
      by_cases hr : 0 < r
      · have p := Int.mul_pos (show 0 < w - f by omega) (show 0 < pos r by simp [pos, hr])
        have q := Int.mul_nonneg (show 0 ≤ w + f by omega) (pos_nonneg (-r))
        omega
      · omega
    · intro large
      by_cases hr : 0 < -r
      · have p := Int.mul_pos (show 0 < w + f by omega) (show 0 < pos (-r) by unfold pos; split <;> omega)
        have q := Int.mul_nonneg (show 0 ≤ w - f by omega) (pos_nonneg r)
        omega
      · omega
  · rintro ⟨left, right⟩
    apply complementary
    refine ⟨lo, hi, ?_, ?_⟩
    · intro positive
      rcases Decidable.em (f < w) with h|h
      · have := left h
        omega
      · omega
    · intro negative
      rcases Decidable.em (-w < f) with h|h
      · have := right h
        omega
      · omega

def obeys (z h : V → Int) (e : Edge V) :=
  (e.flow < e.weight → delta h e ≤ -residual z e) ∧
  (-e.weight < e.flow → -delta h e ≤ residual z e)

theorem face (es : List (Edge V)) (z h : V → Int) (ok : feasible es z) :
    0 ≤ excess es z h ∧ (excess es z h = 0 ↔ ∀ e ∈ es, obeys z h e) := by
  unfold excess
  induction es with
  | nil => exact ⟨Int.le_refl 0, ⟨fun _ e mem => (nomatch mem), fun _ => rfl⟩⟩
  | cons e es ih =>
    obtain ⟨lo, hi, _⟩ := ok e (by simp)
    obtain ⟨t, tt⟩ := ih (fun i hi => ok i (by simp [hi]))
    have p := gap_nonneg lo hi (residual z e + delta h e)
    have pp : gap e.weight e.flow (residual z e + delta h e) = 0 ↔ obeys z h e := by
      rw [gap_zero_iff lo hi]
      unfold obeys
      constructor
      · rintro ⟨f, b⟩
        exact ⟨fun q => by have := f q; omega, fun q => by have := b q; omega⟩
      · rintro ⟨f, b⟩
        exact ⟨fun q => by have := f q; omega, fun q => by have := b q; omega⟩
    simp only [sum, List.forall_mem_cons, ← pp, ← tt]
    refine ⟨Int.add_nonneg p t, ?_⟩
    constructor
    · intro zero
      exact ⟨by omega, by omega⟩
    · rintro ⟨hp, ht⟩
      rw [hp, ht, Int.zero_add]


/-- This is a global minimum only for the objective that issued the receipt. -/
theorem optimal (es : List (Edge V)) (z y : V → Int)
    (ok : feasible es z) (flow : balanced es) : energy es z ≤ energy es y := by
  let h := fun i => y i - z i
  have eq : shifted z h = y := by funext i; unfold shifted h; omega
  have bound := (face es z h ok).1
  rw [← exact_gap es z h ok flow, eq] at bound
  omega

theorem all_minimizers (es : List (Edge V)) (z h : V → Int)
    (ok : feasible es z) (flow : balanced es) :
    energy es (shifted z h) = energy es z ↔ ∀ e ∈ es, obeys z h e := by
  rw [← (face es z h ok).2, ← exact_gap es z h ok flow]
  constructor <;> intro <;> omega

/-- A directed walk from an upper interval endpoint to a lower one.
    Parallel edges each keep their own jump and signed dual. -/
inductive Path (es : List (Edge V)) (z : V → Int) (s : V) : V → Int → Prop
  | start : Path es z s s 0
  | fwd {e : Edge V} {d : Int} :
    Path es z s e.src d → e ∈ es → e.flow < e.weight →
    Path es z s e.dst (d - residual z e)
  | rev {e : Edge V} {d : Int} :
    Path es z s e.dst d → e ∈ es → -e.weight < e.flow →
    Path es z s e.src (d + residual z e)

theorem path_bound {es : List (Edge V)} {z h : V → Int} {s t : V} {length : Int}
    (follow : ∀ e ∈ es, obeys z h e) (path : Path es z s t length) :
    h t - h s ≤ length := by
  induction path with
  | start => omega
  | @fwd e _ _ mem cap ih =>
    have b := (follow e mem).1 cap
    unfold delta at b
    omega
  | @rev e _ _ mem cap ih =>
    have b := (follow e mem).2 cap
    unfold delta at b
    omega

theorem anchor_conflict {es : List (Edge V)} {z h : V → Int} {s t : V}
    {length lo hi : Int} (ok : feasible es z) (flow : balanced es)
    (path : Path es z s t length) (violation : hi + length < lo)
    (a : h s ≤ hi) (b : lo ≤ h t) :
    energy es z < energy es (shifted z h) := by
  have p := optimal es z (shifted z h) ok flow
  by_cases eq : energy es (shifted z h) = energy es z
  · have bound := path_bound ((all_minimizers es z h ok flow).mp eq) path
    omega
  · omega

theorem zero_cycle {es : List (Edge V)} {z h : V → Int} {s t : V}
    (ok : feasible es z) (flow : balanced es)
    (out : Path es z s t 0) (back : Path es z t s 0)
    (minimum : energy es (shifted z h) = energy es z) :
    h t = h s := by
  have follows := (all_minimizers es z h ok flow).mp minimum
  have u := path_bound follows out
  have v := path_bound follows back
  omega

def bit (b : Bool) : Int := if b then 1 else 0
def above (h : V → Int) (t : Int) := fun v => decide (t < h v)
def lift (p : V → Bool) := fun v => bit (p v)

/-- Directional coarea rounding. A positive-price arc has a nonnegative
    integer length. Its violation under a threshold cut is either 0 or 1.
    If 1, the original violation was at least 1. -/
theorem threshold_arc (a b t r : Int) (slack : r ≤ 0) :
    pos (r + (bit (decide (t < b)) - bit (decide (t < a)))) ≤ pos (r + (b - a)) := by
  unfold pos bit
  simp only [decide_eq_true_eq]
  by_cases h : t < b <;> by_cases g : t < a <;> simp only [h, g, ite_true, ite_false] <;> split <;> split <;> omega

theorem threshold_edge (z h : V → Int) (t : Int) (e : Edge V)
    (he : tight e.weight e.flow (residual z e)) :
    gap e.weight e.flow (residual z e + delta (lift (above h t)) e) ≤
    gap e.weight e.flow (residual z e + delta h e) := by
  obtain ⟨lo, hi, fwd, rev⟩ := he
  unfold gap
  apply Int.add_le_add
  · by_cases rr : residual z e ≤ 0
    · exact Int.mul_le_mul_of_nonneg_left (threshold_arc (h e.src) (h e.dst) t _ rr) (by omega)
    · rw [fwd (Int.lt_of_not_ge rr), Int.sub_self, Int.zero_mul, Int.zero_mul]
      exact Int.le_refl _
  · by_cases rr : 0 ≤ residual z e
    · have neg (k : V → Int) : -(residual z e + delta k e) =
          -residual z e + (k e.src - k e.dst) := by unfold delta; omega
      rw [neg, neg h]
      exact Int.mul_le_mul_of_nonneg_left (threshold_arc (h e.dst) (h e.src) t _ (by omega))
        (by omega)
    · rw [rev (Int.lt_of_not_ge rr), show e.weight + -e.weight = 0 by omega, Int.zero_mul, Int.zero_mul]
      exact Int.le_refl _

theorem threshold_sum (es : List (Edge V)) (z h : V → Int) (t : Int)
    (ok : feasible es z) :
    excess es z (lift (above h t)) ≤ excess es z h := by
  unfold excess
  induction es with
  | nil => exact Int.le_refl 0
  | cons e es ih =>
    simp only [sum]
    exact Int.add_le_add (threshold_edge z h t e (ok e (by simp)))
      (ih (fun j hj => ok j (by simp [hj])))

def crossing (z : V → Int) (p : V → Bool) (e : Edge V) : Int :=
  if residual z e = 0 then
    (if p e.src = false ∧ p e.dst = true then e.weight - e.flow else 0) +
    (if p e.src = true ∧ p e.dst = false then e.weight + e.flow else 0)
  else 0

theorem unit_crossing (z : V → Int) (p : V → Bool) (e : Edge V)
    (he : tight e.weight e.flow (residual z e)) :
    gap e.weight e.flow (residual z e + delta (lift p) e) = crossing z p e := by
  have span : -1 ≤ delta (lift p) e ∧ delta (lift p) e ≤ 1 := by
    unfold delta lift bit
    split <;> split <;> constructor <;> omega
  unfold crossing
  by_cases zero : residual z e = 0
  · cases hs : p e.src <;> cases ht : p e.dst <;>
      simp [gap, pos, zero, delta, lift, bit, hs, ht] <;> omega
  · rw [ite_eq_right zero]
    apply complementary
    refine ⟨he.1, he.2.1, ?_, ?_⟩
    · intro pos'
      exact he.2.2.1 (by clear he; omega)
    · intro neg'
      exact he.2.2.2 (by clear he; omega)

theorem cut_cost (es : List (Edge V)) (z : V → Int) (p : V → Bool)
    (ok : feasible es z) :
    excess es z (lift p) = sum (crossing z p) es := by
  unfold excess
  induction es with
  | nil => rfl
  | cons e es ih =>
    simp only [sum]
    rw [unit_crossing z p e (ok _ (by simp)), ih (fun j hj => ok j (by simp [hj]))]

/-- A lower bound for changing a relative address equals the same lower
    bound on separating cuts, in BOTH directions. This is true at every
    threshold. No enumeration of integer labelings or uniqueness of a
    recovered word is assumed. -/
theorem cut_persistency (es : List (Edge V)) (z : V → Int) (s t : V) (k : Int)
    (ok : feasible es z) (flow : balanced es) :
    (∀ h : V → Int, h s ≠ h t → energy es z + k ≤ energy es (shifted z h)) ↔
    (∀ p : V → Bool, p s ≠ p t → k ≤ sum (crossing z p) es) := by
  constructor
  · intro lower p diff
    have sep : lift p s ≠ lift p t := by
      unfold lift bit
      cases hs : p s <;> cases ht : p t <;> simp [hs, ht] at diff ⊢
    have b := lower (lift p) sep
    rw [← cut_cost es z p ok, ← exact_gap es z (lift p) ok flow]
    omega
  · intro cuts h diff
    let level := min (h s) (h t)
    have sep : above h level s ≠ above h level t := by
      unfold above level
      by_cases ord : h s < h t
      · have a : ¬min (h s) (h t) < h s := by omega
        have b : min (h s) (h t) < h t := by omega
        simp only [a, b, decide_false, decide_true, ne_eq, Bool.false_eq_true, not_false_eq_true]
      · have a : min (h s) (h t) < h s := by omega
        have b : ¬min (h s) (h t) < h t := by omega
        simp only [a, b, decide_false, decide_true, ne_eq, Bool.true_eq_false, not_false_eq_true]
    have b := cuts (above h level) sep
    rw [← cut_cost es z _ ok] at b
    have c := threshold_sum es z h level ok
    rw [← exact_gap es z h ok flow] at c
    omega

/-- A cut outside the vertices reachable from s at zero length is a
    zero-cost correction. Reachability is supplied as a checked predicate. -/
theorem reachable_cut {es : List (Edge V)} {z : V → Int} {s : V}
    (ok : feasible es z) (flow : balanced es)
    (reach : V → Bool) (exactly : ∀ v, reach v = true ↔ Path es z s v 0) :
    energy es (shifted z (lift (fun v => !(reach v)))) = energy es z := by
  apply (all_minimizers es z _ ok flow).mpr
  intro e mem
  obtain ⟨_, _, fp, fm⟩ := ok e mem
  constructor
  · intro pf
    have rr : residual z e ≤ 0 := by
      by_cases a : 0 < residual z e
      · have := fp a
        omega
      · omega
    have closed : residual z e = 0 → reach e.src = true → reach e.dst = true := by
      intro zero yes
      apply (exactly _).mpr
      have hop := Path.fwd ((exactly _).mp yes) mem pf
      simpa [zero] using hop
    unfold delta lift bit
    cases hs : reach e.src <;> cases ht : reach e.dst <;>
      simp [hs, ht] at closed ⊢ <;> omega
  · intro pf
    have rr : 0 ≤ residual z e := by
      by_cases a : residual z e < 0
      · have := fm a
        omega
      · omega
    have closed : residual z e = 0 → reach e.dst = true → reach e.src = true := by
      intro zero yes
      apply (exactly _).mpr
      have hop := Path.rev ((exactly _).mp yes) mem pf
      simpa [zero] using hop
    unfold delta lift bit
    cases hs : reach e.src <;> cases ht : reach e.dst <;>
      simp [hs, ht] at closed ⊢ <;> omega

theorem rigidity_iff {es : List (Edge V)} {z : V → Int}
    (s t : V) (ok : feasible es z) (flow : balanced es)
    (reach : V → V → Bool)
    (exactly : ∀ i j, reach i j = true ↔ Path es z i j 0) :
    (∀ h : V → Int, energy es (shifted z h) = energy es z → h s = h t) ↔
    (reach s t = true ∧ reach t s = true) := by
  constructor
  · intro fixed
    have fromS := fixed _ (reachable_cut ok flow (reach s) (exactly s))
    have fromT := fixed _ (reachable_cut ok flow (reach t) (exactly t))
    have rs := (exactly s s).mpr Path.start
    have rt := (exactly t t).mpr Path.start
    constructor
    · cases st : reach s t <;> simp [lift, bit, st, rs] at fromS ⊢
    · cases ts : reach t s <;> simp [lift, bit, ts, rt] at fromT ⊢
  · rintro ⟨u, v⟩ h same
    exact (zero_cycle ok flow ((exactly s t).mp u) ((exactly t s).mp v) same).symm

end Qristal.GraphFace
