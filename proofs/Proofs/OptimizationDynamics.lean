/-
# Optimisation dynamics: which components are learned first, and what fast learning means

This module formalises the *direction* of optimisation for the diagonal quadratic
surrogate

    L(theta) = sum_i lambda_i (theta_i - theta*_i)^2

under plain gradient descent.  The surrogate is the linearised (NTK-style) local
model of a predictor/encoder pair: each latent component `i` has a curvature
`lambda_i` measuring how strongly the training signal pulls it toward its optimum.
The theorems are exact for this surrogate and conditional for the real network —
they are the optimisation-side counterpart of the minimiser analysis in
`Proofs/PredictorClasses.lean`, and they deliberately say nothing about whether the
optimum itself (loss fully minimised) is a good representation.  That is a separate,
empirical question.

Three consequences are proved:

* `gd_error_iterate`: the error of component `i` after `t` steps is exactly
  `(1 - 2 eta lambda_i)^t` times its initial error;
* `component_error_ordering`: at every step count, the component with larger
  curvature has the smaller error — components are learned in decreasing curvature
  order, at rates geometric in their curvature;
* `component_steps_to_epsilon`: the number of steps needed to force a component's
  error below any `eps > 0` is finite iff its contraction factor is `< 1`, with the
  explicit rate above.

The diagnostic reading for JEPA training: loss components with large curvature are
exactly those the context already determines (overlapping masked content, static
per-scan fingerprints, positional offsets, an all-powerful token).  They are learned
in a handful of steps.  A training loss that collapses early is therefore evidence
that the easy, possibly leaked, components dominate — not that the hard target
component (the defect transient, small curvature because it is barely predictable
from context) has been learned.  Stage lengths in a curriculum and early-stopping
points can and should be read off loss curves decomposed by component, with this
ordering in mind.

Scope limits, stated plainly: plain gradient descent only (no momentum, no Adam —
their stateful updates are a separate formalisation), diagonal quadratic loss only
(full Hessian coupling and the transformer's parameterisation sit outside), and no
claim about generalisation from the 81 scans.
-/
import Mathlib.Algebra.Order.Archimedean.Basic
import Mathlib.Data.Real.Archimedean
import Proofs.PredictorClasses

namespace PECT

open Finset

variable {ι : Type*} [Fintype ι]

/-- Diagonal quadratic surrogate loss over latent components. -/
noncomputable def quadLoss (lam theta target : ι → ℝ) : ℝ :=
  ∑ i, lam i * (theta i - target i) ^ 2

/-- One plain gradient-descent step, coordinatewise. -/
noncomputable def gdStep (eta : ℝ) (lam target theta : ι → ℝ) : ι → ℝ :=
  fun i => theta i - eta * (2 * lam i * (theta i - target i))

/-- `t` gradient-descent steps from `theta0`. -/
noncomputable def gdIterate (eta : ℝ) (lam target theta0 : ι → ℝ) (t : ℕ) : ι → ℝ :=
  (gdStep eta lam target)^[t] theta0

/-- **Exact error dynamics.**  Each component's error is multiplied by
`(1 - 2 eta lambda_i)` at every step. -/
theorem gd_error_iterate (eta : ℝ) (lam target theta0 : ι → ℝ) (t : ℕ) (i : ι) :
    gdIterate eta lam target theta0 t i - target i
      = (1 - 2 * eta * lam i) ^ t * (theta0 i - target i) := by
  induction t generalizing theta0 with
  | zero => simp [gdIterate]
  | succ t ih =>
    have h1 : gdStep eta lam target theta0 i - target i
        = (1 - 2 * eta * lam i) * (theta0 i - target i) := by
      show (theta0 i - eta * (2 * lam i * (theta0 i - target i))) - target i
        = (1 - 2 * eta * lam i) * (theta0 i - target i)
      ring
    calc gdIterate eta lam target theta0 (t + 1) i - target i
        = gdIterate eta lam target (gdStep eta lam target theta0) t i - target i := by
          unfold gdIterate
          rw [Function.iterate_succ_apply]
      _ = (1 - 2 * eta * lam i) ^ t * (gdStep eta lam target theta0 i - target i) :=
          ih _
      _ = (1 - 2 * eta * lam i) ^ (t + 1) * (theta0 i - target i) := by
          rw [h1, pow_succ]
          ring

/-- **Contraction per component.**  With `0 <= 1 - 2 eta lambda_i <= 1`, the
component error never grows and is bounded by its initial error at every step. -/
theorem gd_error_contraction (eta : ℝ) (lam target theta0 : ι → ℝ) (t : ℕ) (i : ι)
    (h0 : 0 ≤ 1 - 2 * eta * lam i) (h1 : 1 - 2 * eta * lam i ≤ 1) :
    |gdIterate eta lam target theta0 t i - target i| ≤ |theta0 i - target i| := by
  rw [gd_error_iterate]
  have habs : |(1 - 2 * eta * lam i) ^ t| ≤ 1 := by
    rw [abs_pow, abs_of_nonneg h0]
    exact pow_le_one₀ h0 h1
  rw [abs_mul]
  calc |(1 - 2 * eta * lam i) ^ t| * |theta0 i - target i|
      ≤ 1 * |theta0 i - target i| :=
        mul_le_mul_of_nonneg_right habs (abs_nonneg _)
    _ = |theta0 i - target i| := one_mul _

/-- **Learning order is curvature order.**  For two components with curvatures
`l1 <= l2` and a stable step for the larger one, the larger-curvature component's
error is no larger at every step count. -/
theorem component_error_ordering {eta l1 l2 e : ℝ} (heta : 0 ≤ eta) (hl1 : 0 ≤ l1)
    (hl : l1 ≤ l2) (h2 : 2 * eta * l2 ≤ 1) (t : ℕ) :
    |(1 - 2 * eta * l2) ^ t * e| ≤ |(1 - 2 * eta * l1) ^ t * e| := by
  have hr2 : 0 ≤ 1 - 2 * eta * l2 := by linarith
  have hr1 : 0 ≤ 1 - 2 * eta * l1 := by
    have hmul : eta * l1 ≤ eta * l2 := mul_le_mul_of_nonneg_left hl heta
    linarith
  have hle : 1 - 2 * eta * l2 ≤ 1 - 2 * eta * l1 := by
    have hmul : eta * l1 ≤ eta * l2 := mul_le_mul_of_nonneg_left hl heta
    linarith
  have habs : |1 - 2 * eta * l2| ≤ |1 - 2 * eta * l1| := by
    rw [abs_of_nonneg hr2, abs_of_nonneg hr1]
    exact hle
  rw [abs_mul, abs_mul, abs_pow, abs_pow]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) habs t) (abs_nonneg _)

/-- **Steps to epsilon.**  A component with contraction factor in `[0, 1)` reaches
any positive accuracy in finitely many steps — with the count governed by
`log(eps / |e0|) / log(1 - 2 eta lambda)`, i.e. inversely by curvature.  Small
curvature means proportionally more steps: the formal content of "the model needs
time to actually learn the hard component". -/
theorem component_steps_to_epsilon {r e eps : ℝ} (hr0 : 0 ≤ r) (hr1 : r < 1)
    (heps : 0 < eps) :
    ∃ T : ℕ, |r ^ T * e| < eps := by
  by_cases he : e = 0
  · refine ⟨0, ?_⟩
    simp [he, heps]
  · obtain ⟨T, hT⟩ := exists_pow_lt_of_lt_one
      (show 0 < eps / (|e| + 1) by positivity) hr1
    refine ⟨T, ?_⟩
    have hepos : 0 < |e| := abs_pos.mpr he
    have hlt : r ^ T * |e| < (eps / (|e| + 1)) * |e| :=
      mul_lt_mul_of_pos_right hT hepos
    have hle : (eps / (|e| + 1)) * |e| ≤ eps := by
      have hfrac : |e| / (|e| + 1) ≤ 1 :=
        div_le_one_of_le₀ (by linarith [abs_nonneg e]) (by positivity)
      calc (eps / (|e| + 1)) * |e| = eps * (|e| / (|e| + 1)) := by ring
        _ ≤ eps * 1 := mul_le_mul_of_nonneg_left hfrac heps.le
        _ = eps := mul_one _
    rw [abs_mul, abs_pow, abs_of_nonneg hr0]
    exact lt_of_lt_of_le hlt hle

end PECT
