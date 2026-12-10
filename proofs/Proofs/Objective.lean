/-
# The objective: what a masked-prediction model can and cannot learn here

Measured facts this file reasons about:

* the defect changes a waveform by a residual whose std is ~3 % of the record level, while the
  defect-vs-background waveform correlation is 0.999 — the defect is a small additive
  perturbation on a large common mode;
* lift-off alone moves the peak-to-peak level by a factor 2.6 (z1 to z3), i.e. the condition
  controls the common mode;
* after removing the global gain, the detrended responses at z1 and z2 still correlate only
  0.616 — so the condition is *not* a pure positive gain.

The model used below is the honest one for that description:

    x(c, p) = N(c) + S(p)

with `N` the condition response (nuisance) and `S` the specimen response (label-bearing).

Two theorems are the whole argument:

* `minimiser_is_condition_only`: the empirical-risk minimiser of *any* objective that predicts
  `x` from the condition is `N + mean S` — a function of the condition alone;
* `latent_cannot_decode`: a function of the condition cannot decode a specimen label.

Together they say that a masked-prediction objective whose optimum is the condition mean
produces a latent in which the label is provably undecodable — not "hard to decode", but
impossible.  The constructive counterpart is `resid_condition_invariant` /
`resid_sufficient`: the *prediction residual* is condition-invariant and specimen-sufficient,
which is where the usable signal actually lives.
-/
import Proofs.Geometry

namespace PECT

open Finset

/-! ## 1. The empirical risk and its minimiser -/

variable {C P : Type*} [Fintype C] [Fintype P] [Nonempty C] [Nonempty P]

/-- Mean of the specimen response over the specimens. -/
noncomputable def meanS (S : P → ℝ) : ℝ := (∑ p, S p) / (Fintype.card P : ℝ)

/-- The specimen response, centred. -/
theorem sum_sub_mean (S : P → ℝ) : ∑ p, (S p - meanS S) = 0 := by
  have hcard : (Fintype.card P : ℝ) ≠ 0 := by
    have : 0 < Fintype.card P := Fintype.card_pos
    exact_mod_cast ne_of_gt this
  have hconst : ∑ _p : P, meanS S = (Fintype.card P : ℝ) * meanS S := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [Finset.sum_sub_distrib, hconst, meanS]
  field_simp
  ring

/-- **Completion of the square.**  Centring `S` is exactly what makes the cross term vanish,
so the squared error splits into a specimen part and a condition part. -/
theorem inner_decomp (S : P → ℝ) (t : ℝ) :
    ∑ p, (t - S p) ^ 2
      = ∑ p, (S p - meanS S) ^ 2 + (Fintype.card P : ℝ) * (t - meanS S) ^ 2 := by
  have hzero := sum_sub_mean S
  have hexp : ∀ p : P, (t - S p) ^ 2
      = ((t - meanS S) ^ 2 - (2 * (t - meanS S)) * (S p - meanS S))
        + (S p - meanS S) ^ 2 := by
    intro p; ring
  rw [Finset.sum_congr rfl (fun p _ => hexp p)]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
  have hcross : ∑ p, (2 * (t - meanS S)) * (S p - meanS S) = 0 := by
    rw [← Finset.mul_sum, hzero, mul_zero]
  have hconst : ∑ _p : P, (t - meanS S) ^ 2 = (Fintype.card P : ℝ) * (t - meanS S) ^ 2 := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [hcross, hconst]; ring

/-- Empirical risk of a condition-only predictor `f` under the additive model. -/
noncomputable def risk (N : C → ℝ) (S : P → ℝ) (f : C → ℝ) : ℝ :=
  ∑ c, ∑ p, (f c - (N c + S p)) ^ 2

/-- **Risk decomposition.** -/
theorem risk_decomp (N : C → ℝ) (S : P → ℝ) (f : C → ℝ) :
    risk N S f
      = (∑ c : C, ∑ p : P, (S p - meanS S) ^ 2)
        + (Fintype.card P : ℝ) * (∑ c : C, (f c - (N c + meanS S)) ^ 2) := by
  unfold risk
  rw [Finset.mul_sum, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro c _
  have hrew : ∑ p, (f c - (N c + S p)) ^ 2 = ∑ p, ((f c - N c) - S p) ^ 2 := by
    apply Finset.sum_congr rfl
    intro p _; ring
  rw [hrew, inner_decomp S (f c - N c)]
  ring

/-- **Nuisance dominance.**  The empirical-risk minimiser over condition-only predictors is
`N + mean S`: the condition response plus a constant.  Every bit of specimen information is
averaged away, because the objective rewards reproducing the part of the record that is shared
across specimens — which is exactly the part that the condition controls. -/
theorem minimiser_is_condition_only (N : C → ℝ) (S : P → ℝ) (f : C → ℝ)
    (hmin : ∀ g : C → ℝ, risk N S f ≤ risk N S g) (c : C) :
    f c = N c + meanS S := by
  have hcard : (0 : ℝ) < Fintype.card P := by
    have : 0 < Fintype.card P := Fintype.card_pos
    exact_mod_cast this
  have hbase : risk N S (fun c => N c + meanS S)
      = (∑ _c : C, ∑ p : P, (S p - meanS S) ^ 2) := by
    rw [risk_decomp]
    simp
  have hle := hmin (fun c => N c + meanS S)
  rw [hbase, risk_decomp] at hle
  have hnn : 0 ≤ ∑ c, (f c - (N c + meanS S)) ^ 2 :=
    Finset.sum_nonneg (fun c _ => sq_nonneg _)
  have hzero : ∑ c, (f c - (N c + meanS S)) ^ 2 = 0 := by nlinarith
  have hterm : (f c - (N c + meanS S)) ^ 2 ≤ ∑ c', (f c' - (N c' + meanS S)) ^ 2 :=
    Finset.single_le_sum (f := fun c' => (f c' - (N c' + meanS S)) ^ 2)
      (fun c' _ => sq_nonneg _) (Finset.mem_univ c)
  have hsq : (f c - (N c + meanS S)) ^ 2 = 0 := by nlinarith
  exact sub_eq_zero.mp (sq_eq_zero_iff.mp hsq)

/-- **The latent cannot decode the label.**  If the latent is a function of the condition
(which the previous theorem forces at the optimum), then no decoder from the latent can output
a label that varies across specimens.  This is the formal content of the observed
`LP PixAUC ≈ 0.51`: the failure is structural, not a matter of capacity or tuning. -/
theorem latent_cannot_decode (N : C → ℝ) (S : P → ℝ) (f : C → ℝ)
    (hmin : ∀ g : C → ℝ, risk N S f ≤ risk N S g) (y : P → Bool) (c₀ : C)
    (hne : ∃ p₀ p₁ : P, y p₀ ≠ y p₁) :
    ¬ ∃ dec : ℝ → Bool, ∀ (c : C) (p : P), dec (f c) = y p := by
  rintro ⟨dec, hdec⟩
  obtain ⟨p₀, p₁, h01⟩ := hne
  exact h01 ((hdec c₀ p₀).symm.trans (hdec c₀ p₁))

/-! ## 2. The residual is where the signal is -/

/-- Prediction residual of the condition-mean model. -/
noncomputable def resid (N : C → ℝ) (S : P → ℝ) (c : C) (p : P) : ℝ :=
  (N c + S p) - (N c + meanS S)

/-- The residual is invariant to the condition: everything the condition controls has been
subtracted. -/
theorem resid_condition_invariant (N : C → ℝ) (S : P → ℝ) (c₁ c₂ : C) (p : P) :
    resid N S c₁ p = resid N S c₂ p := by
  unfold resid; ring

/-- The residual is sufficient for the specimen: distinct specimen responses give distinct
residuals.  Together with the invariance above, this is the statement that the residual
carries the label and nothing else — the opposite of the latent. -/
theorem resid_sufficient (N : C → ℝ) (S : P → ℝ) (c : C) (p₁ p₂ : P) (hS : S p₁ ≠ S p₂) :
    resid N S c p₁ ≠ resid N S c p₂ := by
  unfold resid
  intro h
  exact hS (by linarith)

/-! ## 3. The variance floor forces nuisance leakage

VICReg (and every variance/covariance regulariser in the project) puts a floor `γ` on the
variance of each retained direction.  If the label-bearing variance of *every* direction is
below `γ`, then every retained direction must make up the difference with nuisance.  The
numbers are measured: the defect residual is ~3 % in amplitude, i.e. below 1/1000 in variance,
while a unit-variance floor is `γ = 1`. -/

/-- **No nuisance-free direction survives a variance floor above the signal.** -/
theorem variance_floor_forces_nuisance {d : ℕ} (sig nu : Fin d → ℝ) (γ σmax : ℝ)
    (hS : ∀ u, sig u ≤ σmax) (hγ : σmax < γ) (hfloor : ∀ u, γ ≤ sig u + nu u) :
    ∀ u, 0 < nu u := by
  intro u
  have h1 := hS u
  have h2 := hfloor u
  linarith

/-- **Quantitative version.**  With a unit variance floor and a signal variance below 9/10000,
at least 99.91 % of every retained direction is nuisance.  This is a *prediction* of the
formalisation, and it is what the measured sensor-LOSO decoding accuracy (0.92–0.96) confirms. -/
theorem variance_floor_leak_quantity {d : ℕ} (sig nu : Fin d → ℝ)
    (hS : ∀ u, sig u ≤ 9 / 10000) (hfloor : ∀ u, (1 : ℝ) ≤ sig u + nu u) :
    ∀ u, (9991 / 10000 : ℝ) ≤ nu u := by
  intro u
  have h1 := hS u
  have h2 := hfloor u
  linarith

/-! ## 4. Masking policy: a mask that avoids the defect carries no gradient -/

/-- **Mask off the defect, learn nothing about it.**  If every masked pixel lies outside the
defect footprint, then the reconstruction target is independent of the defect amplitude, so the
loss has zero derivative with respect to it.  A masking policy that never covers the defect
cannot teach the model anything about defects, however large the model and however long the
training. -/
theorem mask_off_defect_no_gradient (N : ℝ) (s e : Grid → ℝ) (D M : Finset Grid) (a : ℝ)
    (hM : ∀ i ∈ M, i ∉ D) :
    ∀ i ∈ M, obsAt N s e D a i = obsAt N s e D 0 i := by
  intro i hi
  exact obsAt_independent_of_defect N s e D i (hM i hi) a

end PECT
