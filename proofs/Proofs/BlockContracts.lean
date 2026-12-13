/-
# Block contracts: what each stage of the model provably preserves or destroys

Each theorem below is a *contract* for one architectural block, stated for the
simplest concrete instance of that block and proved completely.  The contracts are
two-sided where the block is two-sided: a normalisation that gains invariance to
per-probe gain provably loses amplitude unless an anchor feature retains it, and the
same theorem family shows the recovery when the anchor is present.

Blocks covered:

* **per-probe rescaling normalisation** (the tokenizer's unit-variance step, modelled
  here by division through a reference probe): invariant to positive rescaling of the
  probe, blind to its absolute amplitude, and exactly invertible when the reference
  amplitude is kept as an anchor feature (section 1);
* **scan-centering** (the scan-centred variance term): subtracting the per-scan-group
  mean annihilates every per-scan constant component — in particular a representation
  that is constant within each scan, however large between scans, centres to zero
  (section 2).  This is the precise sense in which scan-centering cannot reward
  static per-scan content;
* **centre-minus-ring readout**: a spatially uniform (sound) neighbourhood reads
  exactly zero, and a defect added to the centre probe raises the readout by exactly
  the defect amplitude (section 3);
* **cross-condition differences under the additive model**: the difference of two
  scans of the same specimen at two conditions is independent of the specimen, and
  the difference at two specimens under one condition is independent of the condition
  (section 4) — the algebraic basis of background-gated invariance losses;
* **masking by restriction**: a context built by restricting to a subset of probes
  does not depend on probe values outside the subset (section 5).

What is deliberately absent: any claim about optimisation or generalisation of the
trained network.  These contracts constrain the *blocks*; whether training finds the
good point inside them is an empirical question, exactly as `proofs/README.md` states.
-/
import Mathlib.Data.Real.Sqrt
import Proofs.Objective

namespace PECT

open Finset

/-! ## 1. The tokenizer z-score: what it is invariant to, and what it erases

The implemented normalisation (`src/models/tokenizer.py`, per-probe temporal
standardisation) is, for each probe waveform `x` over time samples,

    z[i] = (x[i] - mean(x)) / std(x),   std = population standard deviation,

plus a `1e-6` guard on the denominator and separate anchor features computed from
the raw signal.  The theorems below are about exactly this operator.  Their scope
must be read literally: they say the z-score is unchanged when the *same* probe
waveform is replaced by a positive affine rescaling of itself.  A change of
waveform, sensor or lift-off is not such a rescaling (it changes the waveform
shape), so these theorems certify nothing about cross-condition invariance. -/

/-- Population mean over the samples of one probe. -/
noncomputable def popMean {ι : Type*} [Fintype ι] (x : ι → ℝ) : ℝ :=
  (∑ i, x i) / (Fintype.card ι : ℝ)

/-- Population variance of one probe (the `unbiased=False` convention). -/
noncomputable def popVar {ι : Type*} [Fintype ι] (x : ι → ℝ) : ℝ :=
  (∑ i, (x i - popMean x) ^ 2) / (Fintype.card ι : ℝ)

/-- Population standard deviation of one probe. -/
noncomputable def popStd {ι : Type*} [Fintype ι] (x : ι → ℝ) : ℝ :=
  Real.sqrt (popVar x)

/-- The per-probe z-score (without the implementation's `1e-6` denominator guard,
which changes nothing below except at exactly-constant probes). -/
noncomputable def zscore {ι : Type*} [Fintype ι] (x : ι → ℝ) (i : ι) : ℝ :=
  (x i - popMean x) / popStd x

theorem popMean_affine {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ) (a b : ℝ) :
    popMean (fun i => a * x i + b) = a * popMean x + b := by
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := by
    have : 0 < Fintype.card ι := Fintype.card_pos
    exact_mod_cast ne_of_gt this
  unfold popMean
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ,
    nsmul_eq_mul]
  field_simp

theorem popVar_affine {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ) {a : ℝ}
    (ha : 0 ≤ a) (b : ℝ) :
    popVar (fun i => a * x i + b) = a ^ 2 * popVar x := by
  unfold popVar
  rw [popMean_affine]
  have hterm : ∀ i ∈ (Finset.univ : Finset ι),
      (a * x i + b - (a * popMean x + b)) ^ 2 = a ^ 2 * (x i - popMean x) ^ 2 := by
    intro i _
    ring
  rw [Finset.sum_congr rfl hterm, ← Finset.mul_sum]
  ring

theorem popStd_affine {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ) {a : ℝ}
    (ha : 0 ≤ a) (b : ℝ) :
    popStd (fun i => a * x i + b) = a * popStd x := by
  unfold popStd
  rw [popVar_affine x ha b, Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq ha]

/-- **Affine invariance of the implemented z-score.**  Replacing a probe waveform by
`a·x + b` with `a > 0` (same shape, rescaled and shifted) leaves every z-score
unchanged.  Scope: this is a statement about artificial affine rescaling of one
probe, not about replacing one excitation waveform or sensor by another. -/
theorem zscore_affine {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ) {a : ℝ}
    (ha : 0 < a) (b : ℝ) (i : ι) :
    zscore (fun j => a * x j + b) i = zscore x i := by
  unfold zscore
  rw [popMean_affine, popStd_affine x ha.le b]
  have hnum : a * x i + b - (a * popMean x + b) = a * (x i - popMean x) := by ring
  rw [hnum]
  exact mul_div_mul_left _ _ ha.ne'

/-- **Mean and scale are erased.**  Unless the mean vanishes, the rescaled probe
`2x` has the identical z-score everywhere but a different mean: no decoder reading
only z-scores can recover per-probe level or scale.  This is the precise reason the
tokenizer carries separate anchor features computed from the raw signal. -/
theorem zscore_amplitude_lost {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ)
    (hm : popMean x ≠ 0) :
    ∃ y : ι → ℝ, (∀ i, zscore y i = zscore x i) ∧ popMean y ≠ popMean x := by
  refine ⟨fun i => 2 * x i + 0, fun i => zscore_affine x (by norm_num) 0 i, ?_⟩
  rw [popMean_affine]
  simp only [add_zero]
  intro h
  apply hm
  linarith

/-- **Anchors restore exactly what the z-score erased, when present.**  Given both
the mean and the standard deviation as retained features, the raw probe is recovered
pointwise.  In the implementation this role is played, partially, by the raw-signal
anchors (peak-to-peak range, energy): they retain summaries of level and scale, not
the full waveform. -/
theorem recover_of_zscore {ι : Type*} [Fintype ι] (x : ι → ℝ) (hstd : popStd x ≠ 0) :
    ∀ i, popMean x + popStd x * zscore x i = x i := by
  intro i
  unfold zscore
  rw [← mul_div_assoc, mul_div_cancel_left₀ _ hstd]
  ring

/-! ## 2. Scan-centering annihilates per-scan constant components -/

variable {ι G : Type*} [Fintype ι] [DecidableEq G]

/-- The fibre of samples sharing the same group (scan) as `i`. -/
def scanFiber (g : ι → G) (i : ι) : Finset ι :=
  Finset.univ.filter (fun j => g j = g i)

/-- Mean of `x` over the scan group of `i`. -/
noncomputable def fiberMean (g : ι → G) (x : ι → ℝ) (i : ι) : ℝ :=
  (∑ j ∈ scanFiber g i, x j) / (scanFiber g i).card

/-- Scan-centering: subtract the per-scan-group mean. -/
noncomputable def centered (g : ι → G) (x : ι → ℝ) (i : ι) : ℝ :=
  x i - fiberMean g x i

theorem scanFiber_card_pos (g : ι → G) (i : ι) : 0 < (scanFiber g i).card := by
  rw [Finset.card_pos]
  exact ⟨i, by simp [scanFiber]⟩

/-- **Centering is blind to per-scan constants.**  Adding any function of the scan
index alone — a static offset carried by every sample of the scan, which is exactly
what a specimen fingerprint or a per-scan bias looks like — does not change the
centred representation at all. -/
theorem centered_add_group_const (g : ι → G) (x : ι → ℝ) (a : G → ℝ) (i : ι) :
    centered g (fun j => x j + a (g j)) i = centered g x i := by
  have hcard : ((scanFiber g i).card : ℝ) ≠ 0 := by
    have := scanFiber_card_pos g i
    exact_mod_cast (Nat.pos_iff_ne_zero.mp this)
  have hsum : (∑ j ∈ scanFiber g i, (x j + a (g j)))
      = (∑ j ∈ scanFiber g i, x j) + (scanFiber g i).card * a (g i) := by
    rw [Finset.sum_add_distrib]
    congr 1
    have hconst : ∀ j ∈ scanFiber g i, a (g j) = a (g i) := by
      intro j hj
      have hgj : g j = g i := (Finset.mem_filter.mp hj).2
      rw [hgj]
    rw [Finset.sum_congr rfl hconst, Finset.sum_const, nsmul_eq_mul]
  unfold centered fiberMean
  rw [hsum]
  field_simp
  ring

/-- The scan-centred representation has zero mean in every scan fibre. -/
theorem fiberMean_centered (g : ι → G) (x : ι → ℝ) (i : ι) :
    fiberMean g (centered g x) i = 0 := by
  have hcard : ((scanFiber g i).card : ℝ) ≠ 0 := by
    have := scanFiber_card_pos g i
    exact_mod_cast (Nat.pos_iff_ne_zero.mp this)
  have hfiber : ∀ j ∈ scanFiber g i, fiberMean g x j = fiberMean g x i := by
    intro j hj
    have hgj : g j = g i := (Finset.mem_filter.mp hj).2
    unfold fiberMean scanFiber
    rw [hgj]
  have hsum : ∑ j ∈ scanFiber g i, centered g x j = 0 := by
    have hterm : ∀ j ∈ scanFiber g i, centered g x j = x j - fiberMean g x i := by
      intro j hj
      unfold centered
      rw [hfiber j hj]
    rw [Finset.sum_congr rfl hterm, Finset.sum_sub_distrib, Finset.sum_const]
    unfold fiberMean
    rw [nsmul_eq_mul]
    have hcard' : ((Finset.univ.filter (fun j => g j = g i)).card : ℝ)
        = ((scanFiber g i).card : ℝ) := rfl
    rw [← hcard']
    field_simp
    ring
  unfold fiberMean
  rw [hsum]
  simp

/-- **Centering is a projection (idempotent).**  Centring an already-centred
representation changes nothing: the per-scan-centring operator is a projection
onto the subspace of per-scan zero-mean representations, hence nonexpansive in
the least-squares sense on each fibre — it can only remove the per-scan mean
component, never amplify anything. -/
theorem centered_idempotent (g : ι → G) (x : ι → ℝ) (i : ι) :
    centered g (centered g x) i = centered g x i := by
  have hdef : centered g (centered g x) i
      = centered g x i - fiberMean g (centered g x) i := rfl
  rw [hdef, fiberMean_centered, sub_zero]

/-- A representation constant within each scan centres to exactly zero: scan-centred
variance terms assign it no credit, however much it varies between scans. -/
theorem centered_group_const_eq_zero (g : ι → G) (a : G → ℝ) (i : ι) :
    centered g (fun j => a (g j)) i = 0 := by
  have h := centered_add_group_const g (fun _ => (0 : ℝ)) a i
  simp only [zero_add] at h
  rw [h]
  unfold centered fiberMean
  simp

/-! ## 3. Centre-minus-ring readout: background cancels, defect passes through -/

/-- Centre value minus the mean of the surrounding ring. -/
noncomputable def centerDiff {κ : Type*} [Fintype κ] [Nonempty κ]
    (hc : ℝ) (ring : κ → ℝ) : ℝ :=
  hc - (∑ k, ring k) / (Fintype.card κ : ℝ)

/-- A uniform sound neighbourhood (centre equals the common ring level) reads zero. -/
theorem centerDiff_uniform_sound {κ : Type*} [Fintype κ] [Nonempty κ] (b : ℝ) :
    centerDiff b (fun _ : κ => b) = 0 := by
  have hcard : (Fintype.card κ : ℝ) ≠ 0 := by
    have : 0 < Fintype.card κ := Fintype.card_pos
    exact_mod_cast ne_of_gt this
  have hsum : (∑ _k : κ, b) = (Fintype.card κ : ℝ) * b := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  unfold centerDiff
  rw [hsum]
  field_simp
  ring

/-- A defect of amplitude `δ` added to the centre probe raises the readout by
exactly `δ`, whatever the ring contains: the readout is a clean defect channel. -/
theorem centerDiff_add_defect {κ : Type*} [Fintype κ] [Nonempty κ]
    (hc δ : ℝ) (ring : κ → ℝ) :
    centerDiff (hc + δ) ring = centerDiff hc ring + δ := by
  unfold centerDiff
  ring

/-! ## 4. Cross-condition differences under the additive model -/

variable {C P : Type*} [Fintype C] [Fintype P]

/-- Same specimen, two conditions: the observation difference is the condition
difference alone — the specimen (including its defects) cancels.  This is the
algebraic content of training an invariance term on aligned sound positions. -/
theorem obs_diff_condition_only (N : C → ℝ) (S : P → ℝ) (c₁ c₂ : C) (p : P) :
    (N c₁ + S p) - (N c₂ + S p) = N c₁ - N c₂ := by ring

/-- Same condition, two specimens: the difference is the specimen difference alone —
the condition cancels. -/
theorem obs_diff_specimen_only (N : C → ℝ) (S : P → ℝ) (c : C) (p₁ p₂ : P) :
    (N c + S p₁) - (N c + S p₂) = S p₁ - S p₂ := by ring

/-! ## 5. Masking by restriction depends only on the visible subset -/

/-- Restricting a probe field to a subset of positions (the context mask). -/
def restrictIdx {ι : Type*} (s : Finset ι) (x : ι → ℝ) : s → ℝ :=
  fun i => x i

/-- Restriction to a subset is independent of every value outside it: changing the
masked core cannot change the context encoding's input. -/
theorem restrictIdx_independent_outside {ι : Type*} (s : Finset ι) (x y : ι → ℝ)
    (h : ∀ i ∈ s, x i = y i) :
    restrictIdx s x = restrictIdx s y := by
  funext i
  exact h i i.2

end PECT
