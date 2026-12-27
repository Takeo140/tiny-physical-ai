/-! Core proof for tiny-physical-ai (Lean 4, core only). Scope: arithmetic core invariants as defined here; training and accuracy are empirical and outside the proof. -/
namespace Proof

def clamp (lo hi x : Int) : Int := if x < lo then lo else if hi < x then hi else x
theorem clamp_le (h : lo ≤ hi) : clamp lo hi x ≤ hi := by unfold clamp; by_cases h1 : x < lo <;> by_cases h2 : hi < x <;> simp [h1, h2] <;> omega
theorem le_clamp (h : lo ≤ hi) : lo ≤ clamp lo hi x := by unfold clamp; by_cases h1 : x < lo <;> by_cases h2 : hi < x <;> simp [h1, h2] <;> omega
theorem clamp_idem (h : lo ≤ hi) : clamp lo hi (clamp lo hi x) = clamp lo hi x := by
  have h1 := le_clamp h (x:=x); have h2 := clamp_le h (x:=x); unfold clamp; rw [if_neg (by omega), if_neg (by omega)]

def step (lo hi x u : Int) : Int := clamp lo hi (x + u)
theorem step_bounded (h : lo ≤ hi) : lo ≤ step lo hi x u ∧ step lo hi x u ≤ hi :=
  ⟨le_clamp h, clamp_le h⟩
def rollout (lo hi u : Int) : Nat → Int → Int
  | 0, x => x
  | n+1, x => rollout lo hi u n (step lo hi x u)
theorem rollout_bounded (h : lo ≤ hi) (hx : lo ≤ x ∧ x ≤ hi) :
    lo ≤ rollout lo hi u n x ∧ rollout lo hi u n x ≤ hi := by
  induction n generalizing x with
  | zero => exact hx
  | succ n ih => exact ih (step_bounded h)

end Proof
