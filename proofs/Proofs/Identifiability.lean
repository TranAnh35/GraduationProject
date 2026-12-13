/-
# Identifiability: what pairs, factorials, readouts and factorisations can prove

This module strengthens the pipeline specification at the points where the
design questions actually turn.  Each theorem is paired with the question it
answers; together they are the Lean side of the analysis that must precede
any further experiment.

**Pair attribution.**  For a pair of scans differing in both condition and
specimen, `pair_attribution_impossible` exhibits alternative additive
decompositions agreeing on both observed cells while disagreeing on both
the condition effect and the specimen effect.  A single such pair therefore
cannot teach a model to attribute signal to condition versus specimen;
identification, if any, must come from the factorial structure of the whole
corpus, which the next theorem makes precise.

**Factorial identification.**  `factorial_mean_specimen`: averaging the
additive observation over a balanced condition grid isolates the specimen
component plus the mean condition response, and averaging over specimens
isolates the condition component plus the mean specimen response.  Main
effects are identifiable from a complete factorial design *within the
additive model*; the additive model itself is a hypothesis the data must
support (interaction differences are measurable separately).

**Readout optimality class.**  `linear_readout_affine_invariant_iff`: a
linear readout over probe positions annihilates every affine background
field iff its weights sum to zero and its position-weighted sums vanish in
both coordinates.  Centre-minus-ring satisfies both (proved as
`centerDiff_weights_satisfy`); the ring mean (full128's second half)
violates the first (`ringMean_weights_not_invariant`).  This turns readout
choice from score comparison into a checkable algebraic condition.

**Amplitude/shape factorisation (the lift-off question).**  Lift-off acts,
to first order, as a gain on the transient.  `normalizeByPeak_scale` and
`peak_normalize_recover` show the gain can be *factored out without being
erased*: the pair (peak amplitude, normalised shape) is jointly lossless —
the shape channel is gain-invariant while the amplitude channel retains
exactly the lift-off-dependent scale a sizing readout needs.  Invariance
for detection and retention for quantification are compatible because they
live in different channels of the same factorisation.  `logSlope_gain_invariant`
is the same statement for the decay-rate (log-slope) feature.
-/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Proofs.PipelineSpec

namespace PECT

open Finset

/-! ## 1. A single four-factor pair cannot attribute its difference -/

/-- **Pair attribution is impossible.**  For two cells differing in both
condition and specimen, there are alternative additive decompositions
`(N', S')` producing identical observations on both cells - hence identical
training signal from this pair alone - whose condition difference and
specimen difference both differ from the original. -/
theorem pair_attribution_impossible {C P : Type*} [DecidableEq C] [DecidableEq P]
    {c₁ c₂ : C} {p₁ p₂ : P} (hc : c₁ ≠ c₂) (hp : p₁ ≠ p₂)
    (N : C → ℝ) (S : P → ℝ) (t : ℝ) (ht : t ≠ 0) :
    ∃ N' : C → ℝ, ∃ S' : P → ℝ,
      (N' c₁ + S' p₁ = N c₁ + S p₁) ∧ (N' c₂ + S' p₂ = N c₂ + S p₂)
        ∧ (N' c₁ - N' c₂ ≠ N c₁ - N c₂) ∧ (S' p₁ - S' p₂ ≠ S p₁ - S p₂) := by
  refine ⟨fun c => if c = c₁ then N c + t else if c = c₂ then N c - t else N c,
    fun p => if p = p₁ then S p - t else if p = p₂ then S p + t else S p,
    ?_, ?_, ?_, ?_⟩
  · have h2 : c₂ ≠ c₁ := Ne.symm hc
    simp [h2]
  · have h1 : c₁ ≠ c₂ := hc
    have h2 : c₂ ≠ c₁ := Ne.symm hc
    have hp1 : p₁ ≠ p₂ := hp
    have hp2 : p₂ ≠ p₁ := Ne.symm hp
    simp [h1, h2, hp1, hp2]
  · have h2 : c₂ ≠ c₁ := Ne.symm hc
    simp [h2]
    intro h
    have : (2 : ℝ) * t = 0 := by linarith
    have ht2 : t = 0 := by linarith
    exact ht ht2
  · have hp2 : p₂ ≠ p₁ := Ne.symm hp
    simp [hp2]
    intro h
    have : (2 : ℝ) * t = 0 := by linarith
    have ht2 : t = 0 := by linarith
    exact ht ht2

/-! ## 2. Factorial averaging identifies main effects (inside the additive model) -/

variable {C P : Type*} [Fintype C] [Fintype P] [Nonempty C] [Nonempty P]

/-- Averaging the additive observation over all conditions at a fixed
specimen gives the mean condition response plus that specimen's component:
the specimen effect is identified by the factorial average. -/
theorem factorial_mean_specimen (N : C → ℝ) (S : P → ℝ) (p : P) :
    (∑ c, (N c + S p)) / (Fintype.card C : ℝ) = meanS N + S p := by
  have hcard : (Fintype.card C : ℝ) ≠ 0 := by
    have : 0 < Fintype.card C := Fintype.card_pos
    exact_mod_cast ne_of_gt this
  unfold meanS
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp

/-- Hence the difference of factorial averages at two specimens is exactly
the specimen-component difference: condition contributions cancel by the
balanced design, not by modelling choice. -/
theorem factorial_specimen_diff (N : C → ℝ) (S : P → ℝ) (p₁ p₂ : P) :
    (∑ c, (N c + S p₁)) / (Fintype.card C : ℝ)
      - (∑ c, (N c + S p₂)) / (Fintype.card C : ℝ) = S p₁ - S p₂ := by
  rw [factorial_mean_specimen, factorial_mean_specimen]
  ring

/-! ## 3. Linear readouts: affine invariance characterised -/

/-- **Characterisation.**  A linear readout with weights `w` over positions
`pos` in a finset `R` annihilates every affine field iff the weights sum to
zero and both position-weighted weight sums vanish.  Centre-minus-ring
satisfies all three; the ring mean satisfies none of the normalisation
conventions needed (its weights sum to 1). -/
theorem linear_readout_affine_invariant_iff {ι : Type*} (R : Finset ι)
    (w : ι → ℝ) (pos : ι → ℤ × ℤ) :
    (∀ β a1 a2 : ℝ, ∑ v ∈ R, w v * (β + a1 * (pos v).1 + a2 * (pos v).2) = 0)
      ↔ (∑ v ∈ R, w v) = 0 ∧ (∑ v ∈ R, w v * (pos v).1) = 0
        ∧ (∑ v ∈ R, w v * (pos v).2) = 0 := by
  constructor
  · intro h
    refine ⟨?_, ?_, ?_⟩
    · have hv := h 1 0 0
      simpa using hv
    · have hv := h 0 1 0
      simpa using hv
    · have hv := h 0 0 1
      simpa using hv
  · rintro ⟨h0, h1, h2⟩ β a1 a2
    have hexp : ∀ v ∈ R, w v * (β + a1 * (pos v).1 + a2 * (pos v).2)
        = β * w v + a1 * (w v * (pos v).1) + a2 * (w v * (pos v).2) := by
      intro v _
      ring
    rw [Finset.sum_congr rfl hexp, Finset.sum_add_distrib, Finset.sum_add_distrib,
      ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum, h0, h1, h2]
    simp

/-- The ring-mean weights (constant `1/card` on the ring) do **not** satisfy
the invariance conditions: their weight sum is 1, so a constant background
shift of size `β` passes through the ring mean untouched as a shift of `β`. -/
theorem ringMean_weights_not_invariant {R : Finset (ℤ × ℤ)} (hR : R.Nonempty) :
    ¬ (∀ β a1 a2 : ℝ, ∑ v ∈ R, ((1 : ℝ) / R.card)
        * (β + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) = 0) := by
  intro h
  have hcard : (R.card : ℝ) ≠ 0 := by
    exact_mod_cast (Finset.card_pos.mpr hR).ne'
  have hv := h 1 0 0
  simp only [zero_mul, add_zero, mul_one] at hv
  rw [Finset.sum_const, nsmul_eq_mul, mul_one_div_cancel hcard] at hv
  norm_num at hv

/-- Centre-minus-ring weights (centre weight 1 at offset 0, ring weights
`−1/card` on a symmetric ring not containing 0) satisfy all three invariance
conditions.  The two coordinate sums vanish because the ring is symmetric:
the linear-profile sum over it is zero by `affine_linear_sum_eq_zero`. -/
theorem centerDiff_weights_satisfy {R : Finset (ℤ × ℤ)} (hR : R.Nonempty)
    (hRsym : ∀ v ∈ R, -v ∈ R) (h0R : (0 : ℤ × ℤ) ∉ R) :
    (∑ v ∈ insert 0 R, (if v = 0 then (1:ℝ) else -(1 : ℝ) / R.card)) = 0
    ∧ (∑ v ∈ insert 0 R, (if v = 0 then (1:ℝ) else -(1 : ℝ) / R.card) * (v.1 : ℝ)) = 0
    ∧ (∑ v ∈ insert 0 R, (if v = 0 then (1:ℝ) else -(1 : ℝ) / R.card) * (v.2 : ℝ)) = 0 := by
  have hcard : (R.card : ℝ) ≠ 0 := by
    exact_mod_cast (Finset.card_pos.mpr hR).ne'
  have hsum1 : ∀ α : ℤ × ℤ → ℝ, (∀ v, α (-v) = -(α v)) →
      ∑ v ∈ R, α v = 0 :=
    fun α hα => affine_linear_sum_eq_zero hRsym α hα
  have hw : ∀ v ∈ R, (if v = 0 then (1:ℝ) else -(1 : ℝ) / R.card) = -(1 : ℝ) / R.card := by
    intro v hv
    have hv0 : v ≠ 0 := by
      intro h
      exact h0R (h ▸ hv)
    rw [if_neg hv0]
  have hcoord : ∀ α : ℤ × ℤ → ℝ, (∀ v, α (-v) = -(α v)) → α 0 = 0 →
      (∑ v ∈ insert 0 R, (if v = 0 then (1:ℝ) else -(1 : ℝ) / R.card) * α v) = 0 := by
    intro α hα hα0
    rw [Finset.sum_insert h0R]
    have hterm0 : (if (0 : ℤ × ℤ) = 0 then (1:ℝ) else -(1 : ℝ) / R.card) * α 0 = 0 := by
      rw [if_pos rfl, hα0, mul_zero]
    rw [hterm0, zero_add]
    have hcongr : ∀ v ∈ R, (if v = 0 then (1:ℝ) else -(1 : ℝ) / R.card) * α v
        = (-(1 : ℝ) / R.card) * α v := by
      intro v hv
      rw [hw v hv]
    rw [Finset.sum_congr rfl hcongr, ← Finset.mul_sum,
      affine_linear_sum_eq_zero hRsym α hα, mul_zero]
  refine ⟨?_, hcoord (fun v => (v.1 : ℝ)) (fun v => by simp) (by simp),
    hcoord (fun v => (v.2 : ℝ)) (fun v => by simp) (by simp)⟩
  rw [Finset.sum_insert h0R]
  simp only [if_pos rfl]
  rw [Finset.sum_congr rfl hw, Finset.sum_const, nsmul_eq_mul]
  field_simp
  simp

/-! ## 4. Amplitude/shape factorisation: lift-off factored, not erased -/

/-- Peak normalisation is invariant under positive rescaling of the raw
probe (a pure gain change, the first-order model of a lift-off change). -/
theorem normalizeByPeak_scale {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ)
    {a : ℝ} (ha : 0 < a)
    (hM : 0 < Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|)) :
    normalizeByPeak (fun i => a * x i) = normalizeByPeak x := by
  have hsup : Finset.univ.sup' Finset.univ_nonempty (fun j => |a * x j|)
      = a * Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|) := by
    apply le_antisymm
    · apply Finset.sup'_le
      intro j _
      rw [abs_mul, abs_of_pos ha]
      exact mul_le_mul_of_nonneg_left
        (Finset.le_sup' (fun j => |x j|) (Finset.mem_univ j)) ha.le
    · obtain ⟨j0, _, hj0⟩ := Finset.univ.exists_max_image (fun j => |x j|) Finset.univ_nonempty
      have hj0' : |x j0| = Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|) :=
        le_antisymm (Finset.le_sup' (fun j => |x j|) (Finset.mem_univ j0))
          (Finset.sup'_le _ _ hj0)
      calc a * Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|)
          = |a * x j0| := by rw [← hj0']; rw [abs_mul, abs_of_pos ha]
        _ ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => |a * x j|) :=
            Finset.le_sup' (fun j => |a * x j|) (Finset.mem_univ j0)
  funext i
  unfold normalizeByPeak
  rw [hsup]
  exact mul_div_mul_left _ _ ha.ne'

/-- The factorisation is jointly lossless: peak amplitude times normalised
shape recovers the raw probe exactly (for a nonzero record). -/
theorem peak_normalize_recover {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ)
    (hM : 0 < Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|)) (i : ι) :
    (Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|)) * normalizeByPeak x i = x i := by
  unfold normalizeByPeak
  rw [← mul_div_assoc]
  exact mul_div_cancel_left₀ _ hM.ne'

/-- The (peak, shape) pair determines the waveform: two records with the
same pair are equal.  Lift-off information lives in the retained peak
coordinate; it is factored out of the shape channel, not deleted. -/
theorem peak_normalize_injective {ι : Type*} [Fintype ι] [Nonempty ι]
    {x y : ι → ℝ} (hpeak : Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|)
      = Finset.univ.sup' Finset.univ_nonempty (fun j => |y j|))
    (hM : 0 < Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|))
    (hshape : normalizeByPeak x = normalizeByPeak y) :
    x = y := by
  funext i
  have hy : 0 < Finset.univ.sup' Finset.univ_nonempty (fun j => |y j|) := hpeak ▸ hM
  rw [← peak_normalize_recover x hM i, ← peak_normalize_recover y hy i, hpeak,
    congrFun hshape i]

/-- Decay-rate feature (log-slope between two samples) is gain-invariant:
multiplying the whole transient by `a > 0` leaves the log ratio unchanged,
while the peak amplitude channel still records the gain. -/
theorem logSlope_gain_invariant {a x1 x2 : ℝ} (ha : 0 < a) (hx1 : 0 < x1) (hx2 : 0 < x2) :
    Real.log (a * x1) - Real.log (a * x2) = Real.log x1 - Real.log x2 := by
  rw [Real.log_mul ha.ne' hx1.ne', Real.log_mul ha.ne' hx2.ne']
  ring

end PECT
