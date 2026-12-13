/-
# Optimizer specifications: momentum and Adam state machines

This module is the L1 specification layer for the optimizers.  Each update rule is
written exactly as executed (one coordinate; vector parameters apply it pointwise),
and the theorems are the closed forms and reductions of those recurrences:

* `emaRun_const`: an exponential moving average of a constant gradient has the
  geometric closed form — this is the first moment of Adam under constant gradient,
  and (with `g^2` in place of `g`) its second moment;
* `momRun_closed`: the momentum buffer under constant gradient, in the
  division-free form `(1 - mu) * v_t = (1 - mu^t) * g`;
* `momRun_zero_mu`: with `mu = 0` momentum collapses to plain gradient descent;
* `adamStep_zero_beta`: with `beta1 = beta2 = 0` Adam's bias corrections are exact
  after one step and the update is the signed-normalised gradient
  `g / (|g| + eps)` times the step size;
* `adam_denom_pos`: the bias-correction denominators are positive for
  `beta in [0, 1)`, so the corrections are always well-defined divisions;
* `adam_v_nonneg`: from a nonnegative second-moment state, the next state stays
  nonnegative, so its square root is the real one.

Scope limits, stated plainly: these are specifications of the update recurrences,
not convergence proofs.  Convergence of Adam under realistic assumptions is open
in general and is not claimed here; convergence of the dynamics in
`Proofs/OptimizationDynamics.lean` is for plain gradient descent on a quadratic
surrogate.  Weight decay, gradient clipping and learning-rate schedules sit outside
these definitions (they compose with the step without changing state algebra).
-/
import Mathlib.Data.Real.Sqrt
import Proofs.Objective

namespace PECT

/-! ## 1. Exponential moving average -/

/-- EMA of a constant signal `g`, starting from 0. -/
def emaRun (beta g : ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => beta * emaRun beta g t + (1 - beta) * g

/-- **Closed form under constant gradient.** -/
theorem emaRun_const (beta g : ℝ) (t : ℕ) :
    emaRun beta g t = (1 - beta ^ t) * g := by
  induction t with
  | zero => simp [emaRun]
  | succ t ih =>
    show beta * emaRun beta g t + (1 - beta) * g = (1 - beta ^ (t + 1)) * g
    rw [ih, pow_succ]
    ring

/-! ## 2. Momentum buffer -/

/-- Momentum buffer under constant gradient `g`, starting from 0
(`v <- mu * v + g`, the heavy-ball buffer before the parameter step). -/
def momRun (mu g : ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => mu * momRun mu g t + g

/-- **Closed form, division-free.** -/
theorem momRun_closed (mu g : ℝ) (t : ℕ) :
    (1 - mu) * momRun mu g t = (1 - mu ^ t) * g := by
  induction t with
  | zero => simp [momRun]
  | succ t ih =>
    show (1 - mu) * (mu * momRun mu g t + g) = (1 - mu ^ (t + 1)) * g
    have h : mu * ((1 - mu) * momRun mu g t) = mu * ((1 - mu ^ t) * g) :=
      congrArg (fun y => mu * y) ih
    rw [pow_succ]
    linarith [h]

/-- With `mu = 0` the buffer is the gradient itself after the first step:
momentum reduces to plain gradient descent. -/
theorem momRun_zero_mu (g : ℝ) : ∀ t : ℕ, momRun 0 g (t + 1) = g := by
  intro t
  show 0 * momRun 0 g t + g = g
  simp

/-- One momentum parameter step `(theta, v) -> (theta - eta * v', v')`. -/
noncomputable def momentumStep (mu eta theta v g : ℝ) : ℝ × ℝ :=
  (theta - eta * (mu * v + g), mu * v + g)

theorem momentumStep_zero_mu (eta theta v g : ℝ) :
    momentumStep 0 eta theta v g = (theta - eta * g, g) := by
  simp [momentumStep]

/-! ## 3. Adam step -/

/-- One Adam step for a scalar coordinate at step index `t` (0-based), returning
the new `(m, v)` state and the parameter update `delta` (to be added to `theta`).
`eps` is the numerical guard inside the denominator, as implemented. -/
noncomputable def adamStep (beta1 beta2 eta eps : ℝ) (st : ℝ × ℝ) (g : ℝ) (t : ℕ) :
    (ℝ × ℝ) × ℝ :=
  let m' := beta1 * st.1 + (1 - beta1) * g
  let v' := beta2 * st.2 + (1 - beta2) * (g * g)
  let mhat := m' / (1 - beta1 ^ (t + 1))
  let vhat := v' / (1 - beta2 ^ (t + 1))
  ((m', v'), -(eta * (mhat / (Real.sqrt vhat + eps))))

/-- The second-moment state stays nonnegative from a nonnegative state when
`beta2 in [0, 1]`: the square root in the update is then the real square root. -/
theorem adam_v_nonneg {beta2 : ℝ} (hb0 : 0 ≤ beta2) (hb1 : beta2 ≤ 1)
    {v g : ℝ} (hv : 0 ≤ v) :
    0 ≤ beta2 * v + (1 - beta2) * (g * g) := by
  have h1 : 0 ≤ beta2 * v := mul_nonneg hb0 hv
  have h2 : 0 ≤ (1 - beta2) * (g * g) :=
    mul_nonneg (by linarith) (mul_self_nonneg g)
  linarith

/-- Bias-correction denominators are positive for `beta in [0, 1)`. -/
theorem adam_denom_pos {beta : ℝ} (hb0 : 0 ≤ beta) (hb1 : beta < 1) (t : ℕ) :
    0 < 1 - beta ^ (t + 1) := by
  have h : beta ^ (t + 1) < 1 :=
    pow_lt_one₀ hb0 hb1 (Nat.succ_ne_zero t)
  linarith

/-- **Degenerate Adam.**  With `beta1 = beta2 = 0` at step 0 the bias corrections
are exact (`1 - 0^1 = 1`), the state becomes `(g, g^2)`, and the update is the
sign-normalised gradient `g / (|g| + eps)` scaled by `eta` — instantaneous
normalisation, no memory. -/
theorem adamStep_zero_beta (eta eps g : ℝ) (st : ℝ × ℝ) :
    adamStep 0 0 eta eps st g 0
      = ((g, g * g), -(eta * (g / (Real.sqrt (g * g) + eps)))) := by
  simp [adamStep]

/-- **Step bound in the degenerate case.**  With `beta1 = beta2 = 0` and
`eps >= 0`, the parameter update never exceeds the step size: Adam in this limit
is a sign-like normalised step with `|delta| <= |eta|`. -/
theorem adamStep_zero_beta_bound {eta eps : ℝ} (heps : 0 ≤ eps) (g : ℝ) (st : ℝ × ℝ) :
    |(adamStep 0 0 eta eps st g 0).2| ≤ |eta| := by
  rw [adamStep_zero_beta]
  have hsqrt : Real.sqrt (g * g) = |g| := by
    rw [← sq, Real.sqrt_sq_eq_abs]
  rw [hsqrt]
  have hfrac : |g / (|g| + eps)| ≤ 1 := by
    rw [abs_div, abs_of_nonneg (by positivity : (0:ℝ) ≤ |g| + eps)]
    exact div_le_one_of_le₀ (by linarith [abs_nonneg g]) (by positivity)
  calc |-(eta * (g / (|g| + eps)))| = |eta| * |g / (|g| + eps)| := by
        rw [abs_neg, abs_mul]
    _ ≤ |eta| * 1 := mul_le_mul_of_nonneg_left hfrac (abs_nonneg eta)
    _ = |eta| := mul_one _

end PECT
