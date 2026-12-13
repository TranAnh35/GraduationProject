/-
# Operator specifications matched to the implementation

This module is the L1 layer of the redesigned formalisation: each definition is the
mathematical operator actually executed in `src/`, and each theorem is a property of
that operator.  These are specification/audit results.  None of them claims that the
operator improves the model — benefit is an empirical question, decided by ablation
on the restricted (zero-shot) protocol, not by anything proved here.

Operators covered, matched to `src/models/tokenizer.py` and
`src/models/cross_condition_jepa.py`:

* polarity alignment by the centre probe's peak sign (the block that handles a
  sensor polarity inversion): flipping the whole patch leaves the aligned patch
  unchanged, under the two properties the implementation's argmax selection has —
  the peak index depends only on absolute values, and every sample is dominated by
  the peak;
* batch scan-centering exactly as `center_by_group` runs it, including the fallback
  to the global batch mean when a scan group in the batch is smaller than
  `min_group_size` (the fallback is load-bearing: without it a single window's own
  mean would erase the spatial variance the regulariser exists to protect);
* the VICReg variance hinge restated in the units the code uses: the hinge acts on
  the standard deviation, so `gamma <= std` is `gamma^2 <= variance` for `gamma >= 0`;
* `relu` facts used by the hinge: monotonicity (hence the hinge is antitone in the
  standard deviation it rewards) and 1-Lipschitz continuity.
-/
import Proofs.BlockContracts

namespace PECT

open Finset

/-! ## 1. Polarity alignment by peak sign -/

/-- Alignment of one probe waveform by the sign of its peak sample: keep the
waveform if the peak is nonnegative, flip it otherwise.  `pk` is the implementation's
argmax-of-absolute-value index selection. -/
noncomputable def alignByPeak {ι : Type*} (pk : (ι → ℝ) → ι) (x : ι → ℝ) : ι → ℝ :=
  if 0 ≤ x (pk x) then x else fun i => -(x i)

/-- **Sign-flip invariance of the alignment.**  If the peak index selected for `-x`
is the same as for `x` (true when selection depends only on absolute values, as
argmax does) and the selected peak dominates every sample, then aligning `-x` gives
exactly aligning `x`: a global polarity inversion of the patch is undone.  Scope:
this is invariance to flipping the sign of the whole waveform; it says nothing about
rotations of waveform shape between different excitations or sensors. -/
theorem alignByPeak_neg {ι : Type*} (pk : (ι → ℝ) → ι)
    (hpk : ∀ x : ι → ℝ, pk (fun i => -(x i)) = pk x)
    (x : ι → ℝ) (hmax : ∀ i, |x i| ≤ |x (pk x)|) :
    alignByPeak pk (fun i => -(x i)) = alignByPeak pk x := by
  unfold alignByPeak
  rw [hpk]
  by_cases hz : x (pk x) = 0
  · have hall : ∀ i, x i = 0 := by
      intro i
      have hi := hmax i
      rw [hz] at hi
      simp at hi
      exact hi
    funext i
    simp [hz, hall i]
  · by_cases h1 : 0 ≤ x (pk x) <;> by_cases h2 : 0 ≤ -(x (pk x))
    · exfalso
      apply hz
      linarith
    · funext i
      simp [h1, h2]
    · funext i
      simp [h1, h2]
    · exfalso
      apply hz
      linarith

/-- Patch-consistent polarity sign: the sign of the centre probe's peak sample,
which is what `src/models/tokenizer.py` computes (`sign_patch` from probe 0)
and then applies to every probe of the patch. -/
noncomputable def patchSign {ι : Type*} (pk : (ι → ℝ) → ι) (x : ι → ℝ) : ℝ :=
  if 0 ≤ x (pk x) then 1 else -1

/-- The patch alignment actually executed in the tokenizer: multiply the whole
patch by the centre probe's `patchSign`. -/
noncomputable def alignPatchByCenter {ι κ : Type*} (pk : (ι → ℝ) → ι) (c0 : κ)
    (X : κ → ι → ℝ) : κ → ι → ℝ :=
  fun k i => patchSign pk (X c0) * X k i

/-- **Patch sign flips under a global polarity inversion.** If the peak index
depends only on absolute values (so `pk (-x) = pk x`) and the centre peak is
nonzero, the patch sign of the flipped patch is the negative of the original
sign. The nonzero hypothesis is load-bearing: with a zero centre peak both
signs are `+1` and the flipped patch is not recovered. -/
theorem patchSign_neg {ι : Type*} (pk : (ι → ℝ) → ι)
    (hpk : ∀ x : ι → ℝ, pk (fun i => -(x i)) = pk x)
    (x : ι → ℝ) (hz : x (pk x) ≠ 0) :
    patchSign pk (fun i => -(x i)) = -patchSign pk x := by
  unfold patchSign
  rw [hpk]
  by_cases h : 0 ≤ x (pk x)
  · have hlt : x (pk x) ≠ 0 := hz
    have hneg : ¬ (0 ≤ -(x (pk x))) := by
      have hpos : 0 < x (pk x) := lt_of_le_of_ne h (Ne.symm hlt)
      linarith
    rw [if_pos h, if_neg hneg]
  · have hnonneg : 0 ≤ -(x (pk x)) := by
      have : x (pk x) < 0 := lt_of_not_ge h
      linarith
    rw [if_neg h, if_pos hnonneg]
    norm_num

/-- **Patch alignment undoes a global polarity inversion.** Under the same
hypotheses as `patchSign_neg`, aligning the flipped patch by its centre-probe
sign reproduces the aligned patch exactly: a whole-patch sign flip (the TMR/Hall
polarity inversion the tokenizer guards against) is removed before any feature
is computed. This is the operator `DualDomainTokenizer` executes; `alignByPeak_neg`
above is the single-waveform special case. -/
theorem alignPatchByCenter_neg {ι κ : Type*} (pk : (ι → ℝ) → ι)
    (hpk : ∀ x : ι → ℝ, pk (fun i => -(x i)) = pk x)
    (c0 : κ) (X : κ → ι → ℝ) (hz : X c0 (pk (X c0)) ≠ 0) :
    alignPatchByCenter pk c0 (fun k i => -(X k i)) = alignPatchByCenter pk c0 X := by
  funext k i
  unfold alignPatchByCenter
  rw [patchSign_neg pk hpk (X c0) hz]
  ring

/-! ## 2. Batch scan-centering with the small-group fallback -/

variable {ι G : Type*} [Fintype ι] [DecidableEq G]

/-- Global batch mean, the fallback centring used for small scan groups. -/
noncomputable def globalMean (x : ι → ℝ) : ℝ :=
  (∑ j, x j) / (Fintype.card ι : ℝ)

/-- Batch scan-centering exactly as `center_by_group` runs it on a batch:
per-scan-group centring when the group in this batch has at least `minSize`
samples, global-mean centring otherwise. -/
noncomputable def batchCenter (g : ι → G) (x : ι → ℝ) (minSize : ℕ) (i : ι) : ℝ :=
  if minSize ≤ (scanFiber g i).card then centered g x i else x i - globalMean x

theorem batchCenter_of_large {g : ι → G} {x : ι → ℝ} {minSize : ℕ} {i : ι}
    (h : minSize ≤ (scanFiber g i).card) :
    batchCenter g x minSize i = centered g x i := by
  unfold batchCenter
  rw [if_pos h]

theorem batchCenter_of_small {g : ι → G} {x : ι → ℝ} {minSize : ℕ} {i : ι}
    (h : (scanFiber g i).card < minSize) :
    batchCenter g x minSize i = x i - globalMean x := by
  unfold batchCenter
  rw [if_neg (by omega)]

/-- When the group is large enough for genuine per-scan centring, the fallback never
fires and the per-scan-constant annihilation of `centered` applies unchanged. -/
theorem batchCenter_add_group_const_large {g : ι → G} {x : ι → ℝ} {minSize : ℕ}
    {i : ι} (h : minSize ≤ (scanFiber g i).card) (a : G → ℝ) :
    batchCenter g (fun j => x j + a (g j)) minSize i
      = batchCenter g x minSize i := by
  rw [batchCenter_of_large h, batchCenter_of_large h, centered_add_group_const]

/-! ## 3. The VICReg hinge in std units -/

theorem popVar_nonneg {ι : Type*} [Fintype ι] (x : ι → ℝ) : 0 ≤ popVar x := by
  unfold popVar
  apply div_nonneg
  · exact Finset.sum_nonneg (fun i _ => sq_nonneg _)
  · exact Nat.cast_nonneg _

/-- **Hinge units.**  For `gamma >= 0`: `gamma <= std(x)` iff `gamma^2 <= var(x)`.
The implemented hinge `relu(gamma - std)` therefore penalises exactly the deficit
of variance below `gamma^2` — the form in which the variance-floor theorems of
`Proofs/Objective.lean` should be read when applied to this code. -/
theorem le_popStd_iff {ι : Type*} [Fintype ι] (x : ι → ℝ) {γ : ℝ} (hγ : 0 ≤ γ) :
    γ ≤ popStd x ↔ γ ^ 2 ≤ popVar x := by
  unfold popStd
  constructor
  · intro h
    have h2 := pow_le_pow_left₀ hγ h 2
    rwa [Real.sq_sqrt (popVar_nonneg x)] at h2
  · intro h
    have h2 := Real.sqrt_le_sqrt h
    rwa [Real.sqrt_sq hγ] at h2

/-! ## 4. ReLU facts used by the hinge -/

/-- Rectified linear unit. -/
noncomputable def reluR (x : ℝ) : ℝ := max x 0

theorem reluR_nonneg (x : ℝ) : 0 ≤ reluR x := le_max_right _ _

theorem reluR_mono : Monotone reluR := by
  intro a b hab
  unfold reluR
  exact max_le_max hab le_rfl

/-- The hinge `relu(gamma - std)` is antitone in the standard deviation: rewarding
more spread never increases the penalty. -/
theorem hinge_antitone (γ : ℝ) {s t : ℝ} (h : s ≤ t) :
    reluR (γ - t) ≤ reluR (γ - s) :=
  reluR_mono (by linarith)

/-- `relu` is 1-Lipschitz: `|relu a - relu b| <= |a - b|`. -/
theorem reluR_lipschitz (a b : ℝ) : |reluR a - reluR b| ≤ |a - b| := by
  unfold reluR
  by_cases ha : 0 ≤ a <;> by_cases hb : 0 ≤ b
  · rw [max_eq_left ha, max_eq_left hb]
  · rw [max_eq_left ha, max_eq_right (le_of_not_ge hb),
      abs_of_nonneg (show (0:ℝ) ≤ a - 0 by linarith),
      abs_of_nonneg (show (0:ℝ) ≤ a - b by linarith)]
    linarith
  · rw [max_eq_right (le_of_not_ge ha), max_eq_left hb,
      abs_of_nonpos (show (0:ℝ) - b ≤ 0 by linarith),
      abs_of_nonpos (show a - b ≤ 0 by linarith)]
    linarith
  · rw [max_eq_right (le_of_not_ge ha), max_eq_right (le_of_not_ge hb)]
    simp [abs_nonneg]

end PECT
