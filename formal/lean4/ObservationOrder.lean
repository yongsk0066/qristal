/-
  Conditional first-hit guarantees for deterministic experiments.
  A ticket names one distinct verification, including its attempts,
  charges and path when these affect a subsequent decision. The tape
  follows the all-miss continuation. A success is absorbing in this
  particular mode. No assertion about real-time OS scheduling follows.
-/
import Std

namespace Qristal.ObservationOrder

variable {A : Type} {S : Type} {H : Type}

def preserves (small large : List A) :=
  ∀ (p : A → Bool) (a : A), small.find? p = some a → large.find? p = some a

theorem first_hit {small large : List A} (h : small <+: large) :
    preserves small large := by
  obtain ⟨suffix, rfl⟩ := h
  intro p a yes
  rw [List.find?_append, yes]
  rfl

def exclude [DecidableEq A] (x : A) (p : A → Bool) :=
  fun a => if a = x then false else p a

theorem skip_one [DecidableEq A] (x : A) (p : A → Bool) (l : List A)
    (off : x ∉ l) : l.find? (exclude x p) = l.find? p := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    have ne : a ≠ x := by
      intro h
      exact off (List.mem_cons.mpr (.inl h.symm))
    have rest : x ∉ l := fun h => off (List.mem_cons.mpr (.inr h))
    have on : exclude x p a = p a := by simp [exclude, ne]
    rw [List.find?_cons, List.find?_cons, on, ih rest]

/-- The short list must actually be a prefix for a mask-independent
    guarantee. Distinguishing repeated visits by id matters for necessity. -/
theorem prefix_necessary [DecidableEq A] {small large : List A}
    (uniqueShort : small.Nodup) (uniqueLong : large.Nodup)
    (all : preserves small large) : small <+: large := by
  induction small generalizing large with
  | nil => exact ⟨large, rfl⟩
  | cons x xs ih =>
    have first := all (fun _ => true) x (by simp)
    cases large with
    | nil => simp at first
    | cons y ys =>
      have same : y = x := by simpa using first
      subst y
      obtain ⟨lx, l⟩ := List.nodup_cons.mp uniqueShort
      obtain ⟨ly, r⟩ := List.nodup_cons.mp uniqueLong
      apply List.cons_prefix_cons.mpr
      refine ⟨rfl, ih l r ?_⟩
      intro p a h
      have no : exclude x p x = false := by simp [exclude]
      have left : (x :: xs).find? (exclude x p) = some a := by
        rw [List.find?_cons, no, skip_one x p xs lx]
        exact h
      have right := all _ _ left
      rw [List.find?_cons, no, skip_one x p ys ly] at right
      exact right

theorem ticket_characterization [DecidableEq A] {small large : List A}
    (p : small.Nodup) (q : large.Nodup) :
    preserves small large ↔ small <+: large :=
  ⟨prefix_necessary p q, first_hit⟩

/-- Each step sees its current logical contract and the entire carried
    state. A stage can end in the middle of a probe. The caller supplies
    the deterministic continuation, including the real verification debit. -/
def execute (step : S → H → List A × S) (s : S) : List H → List A × S
  | [] => ([], s)
  | h :: hs =>
    let part := step s h
    let rest := execute step part.2 hs
    (part.1 ++ rest.1, rest.2)

theorem continue_once (step : S → H → List A × S) (s : S)
    (prefixes suffix : List H) :
    execute step s (prefixes ++ suffix) =
      let p := execute step s prefixes
      let q := execute step p.2 suffix
      (p.1 ++ q.1, q.2) := by
  induction prefixes generalizing s with
  | nil => simp [execute]
  | cons h hs ih =>
    simp only [List.cons_append, execute, ih, List.append_assoc]

theorem common_contract (step : S → H → List A × S) (s : S)
    (small large : List H) (ext : small <+: large) :
    preserves (execute step s small).1 (execute step s large).1 := by
  obtain ⟨tail, rfl⟩ := ext
  apply first_hit
  rw [continue_once]
  exact ⟨_, rfl⟩

def total (debit : A → Nat) (l : List A) := (l.map debit).sum

theorem ledger_composes (step : S → H → List A × S) (spent : S → Nat) (debit : A → Nat)
    (accounted : ∀ s h, spent (step s h).2 = spent s + total debit (step s h).1)
    (s : S) (stages : List H) :
    spent (execute step s stages).2 = spent s + total debit (execute step s stages).1 := by
  induction stages generalizing s with
  | nil => simp [execute, total]
  | cons h hs ih =>
    simp only [execute, ih, accounted, total, List.map_append, List.sum_append, Nat.add_assoc]

/-- Ordered membership alone is insufficient if a longer-window candidate
    can consume the remaining work before the short fallback commits. -/
def greedy (d : Nat) : List Nat :=
  let a := if d ≥ 1 then [1] else []
  let b := if d ≥ 6 then [2] else []
  let c := if d ≥ 4 + 5 * b.length then [3] else []
  a ++ b ++ c

theorem fallback_inversion :
    (greedy 5).find? (· == 3) = some 3 ∧
    (greedy 8).find? (· == 3) = none ∧
    (greedy 12).find? (· == 3) = some 3 := by decide

theorem same_set_is_insufficient :
    (∀ n : Nat, n ∈ [1, 2] ↔ n ∈ [2, 1]) ∧ ¬ preserves [1, 2] [2, 1] := by
  constructor
  · intro n
    simp [or_comm]
  · intro h
    have bad := h (fun _ => true) 1 (by decide)
    simp at bad

end Qristal.ObservationOrder
