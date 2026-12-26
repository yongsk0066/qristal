/-
  Offline comparison of two sets of centers in common integer units.
  A marker and justified link bounds give a disk for a residual. These
  statements assume disk membership and paired physical centers. They do
  not assert observability, visibility or correctness of a fitted model.
-/
import Std

namespace Qristal.Spatial

theorem square (m : Int) : m^2 = m * m := by
  rw [Int.pow_succ, Int.pow_one]

/-- The squared bound can be used without square roots if we keep the
    sign of the upper limit. A negative projection is always admissible. -/
theorem signed_bound {x a : Int} (sign : 0 ≤ a) (bound : x^2 ≤ a^2) : x ≤ a := by
  by_cases h : x ≤ a
  · exact h
  have lt := Int.mul_self_lt_mul_self sign (Int.lt_of_not_ge h)
  simp only [square] at bound
  exact False.elim (Int.not_le.mpr lt bound)

/-- Cauchy inequality in two coordinates for the unknown offset (x,y)
    from a measured residual. -/
theorem projected_error (a b x y radius : Int)
    (inside : x^2 + y^2 ≤ radius^2) :
    (2 * (a*x + b*y))^2 ≤ 4 * radius^2 * (a^2 + b^2) := by
  have identity : (2 * (a*x + b*y))^2 + (2 * (a*y - b*x))^2 =
      4 * (x^2 + y^2) * (a^2 + b^2) := by
    have four (m : Int) : 4 * m = (m + m) + (m + m) := by omega
    simp only [square, four, Int.two_mul, Int.mul_sub, Int.sub_mul, Int.mul_add, Int.add_mul]
    simp only [Int.mul_left_comm, Int.mul_comm]
    omega
  have h : 0 ≤ a^2 + b^2 := Int.add_nonneg (Int.sq_nonneg a) (Int.sq_nonneg b)
  have bound := Int.mul_le_mul_of_nonneg_right
    (Int.mul_le_mul_of_nonneg_left inside (by decide : (0 : Int) ≤ 4)) h
  have nonneg := Int.sq_nonneg (2 * (a*y - b*x))
  exact Int.le_trans (Int.le_trans (Int.le_add_of_nonneg_right nonneg) (Int.le_of_eq identity)) bound

/-- The old-minus-proposed shift is (a,b), the measured residual is
    (u,v), and the true residual is (u+x,v+y). The closed disk, including
    tangency to the bisector, is on the proposed side. -/
theorem paired_center (a b u v x y radius : Int)
    (inside : x^2 + y^2 ≤ radius^2)
    (sign : 0 ≤ a^2 + b^2 - 2 * (a*u + b*v))
    (margin : 4 * radius^2 * (a^2 + b^2) ≤ (a^2 + b^2 - 2 * (a*u + b*v))^2) :
    (u+x)^2 + (v+y)^2 ≤ (u+x-a)^2 + (v+y-b)^2 := by
  have projection := signed_bound sign (Int.le_trans (projected_error a b x y radius inside) margin)
  have identity : (u+x-a)^2 + (v+y-b)^2 = (u+x)^2 + (v+y)^2 +
      (a^2 + b^2 - 2 * (a*u + b*v) - 2 * (a*x + b*y)) := by
    simp only [square, Int.two_mul, Int.mul_sub, Int.sub_mul, Int.mul_add, Int.add_mul]
    simp only [Int.mul_comm]
    omega
  rw [identity]
  exact Int.le_add_of_nonneg_right (Int.sub_nonneg.mpr projection)

/-- A bound for the change in the number of centers strictly beyond
    the chosen radius. "Closed" means the new error is known to be
    within the radius. An unsupported new center is never closed. -/
structure Cell where
  old : Nat
  new : Nat
  far : Bool
  closed : Bool
  safe : Bool

def valid (t : Nat) (p : Cell) : Prop :=
  (p.far = true → t < p.old) ∧ (p.closed = true → p.new ≤ t) ∧
  (p.safe = true → p.new ≤ p.old)

def change (t : Nat) (p : Cell) : Int :=
  (if t < p.new then 1 else 0) - (if t < p.old then 1 else 0)

def charge (p : Cell) : Int :=
  if p.closed then (if p.far then -1 else 0)
  else if p.safe || p.far then 0 else 1

theorem change_bound (t : Nat) (p : Cell) (sound : valid t p) :
    change t p ≤ charge p := by
  unfold valid at sound
  unfold change charge
  cases hf : p.far <;> cases hc : p.closed <;> cases hs : p.safe <;>
    simp [hf, hc, hs] at sound ⊢ <;> (repeat' split) <;> omega

theorem count_nonincrease (t : Nat) (cells : List Cell)
    (sound : ∀ p ∈ cells, valid t p)
    (ok : (cells.map charge).sum ≤ 0) :
    (cells.map (change t)).sum ≤ 0 := by
  suffices (cells.map (change t)).sum ≤ (cells.map charge).sum from Int.le_trans this ok
  clear ok
  induction cells with
  | nil => exact Int.le_refl _
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Int.add_le_add (change_bound t p (sound p List.mem_cons_self))
      (ih fun v h => sound v (List.mem_cons_of_mem p h))

theorem peak_nonincrease {I : Type} (old new : I → Nat) (peak : Nat)
    (lower : ∃ i, peak ≤ old i)
    (test : ∀ i, new i ≤ peak ∨ new i ≤ old i) :
    ∀ i, ∃ j, new i ≤ old j := by
  obtain ⟨j, hj⟩ := lower
  intro i
  rcases test i with h | h
  · exact ⟨j, Nat.le_trans h hj⟩
  · exact ⟨i, h⟩

end Qristal.Spatial
