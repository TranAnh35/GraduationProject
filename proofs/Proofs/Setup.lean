/-
# Setup: the measurement design, the measured constants, and the observation model

This file fixes the *objects* the rest of the development reasons about.  Nothing here is
proved about the physics; the physics enters only through named, measured constants, each
annotated with the artifact it comes from.  Every constant below is a *hypothesis of the
formalisation*, not a theorem.

Design (from the TDMS corpus):

* 3 sensors (Hall_Air_Core, Hall_Pot_Core, TMR)
* 3 excitation waveforms (Square, Gaussian, Chirp)
* 3 lift-offs (z1, z2, z3)
* 3 specimens (material plates) — the ground-truth CAD map is attached to the *specimen*

so a scan is indexed by `(condition, specimen)`, 27 x 3 = 81 scans.
-/
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Finset.Max
import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

namespace PECT

/-! ## 1. The factorial design -/

/-- Acquisition conditions: sensor x waveform x lift-off. -/
abbrev Cond := Fin 3 × Fin 3 × Fin 3

/-- Specimens.  The ground truth is a property of the specimen, not of the condition. -/
abbrev Specimen := Fin 3

/-- A scan is indexed by its condition and its specimen. -/
abbrev ScanIdx := Cond × Specimen

@[simp] theorem cond_card : Fintype.card Cond = 27 := by simp [Cond]
@[simp] theorem scan_card : Fintype.card ScanIdx = 81 := by simp [ScanIdx]
@[simp] theorem specimen_card : Fintype.card Specimen = 3 := by simp

/-- 81 scans are 27 conditions applied to 3 specimens. -/
theorem scans_per_specimen : Fintype.card ScanIdx = Fintype.card Cond * Fintype.card Specimen := by
  simp [ScanIdx, Fintype.card_prod]

/-! ## 2. Ground truth factorises through the specimen -/

/-- A ground-truth label map (the `-1` ignore class is dropped; it carries no supervision). -/
abbrev LabelMap := Fin 270 → Fin 270 → Bool

/-- The ground truth attached to a scan, given the per-specimen CAD truth. -/
def gtOf (gt : Specimen → LabelMap) (q : ScanIdx) : LabelMap := gt q.2

theorem gtOf_ignores_condition (gt : Specimen → LabelMap) (c₁ c₂ : Cond) (p : Specimen) :
    gtOf gt (c₁, p) = gtOf gt (c₂, p) := rfl

/-- **A condition-only predictor cannot reproduce the ground truth.**
This is the formal content of "the condition is label-irrelevant": if the two specimens
carry different CAD maps, no map from conditions to label maps can be correct on both.
Consequently the label information *must* be carried by the measured signal, and a
representation that ends up being a function of the condition alone cannot be sufficient. -/
theorem no_condition_only_gt (gt : Specimen → LabelMap) (c : Cond) (p₀ p₁ : Specimen)
    (hne : gt p₀ ≠ gt p₁) :
    ¬ ∃ F : Cond → LabelMap, ∀ q : ScanIdx, F q.1 = gtOf gt q := by
  rintro ⟨F, hF⟩
  have h₀ : F c = gt p₀ := hF (c, p₀)
  have h₁ : F c = gt p₁ := hF (c, p₁)
  exact hne (h₀.symm.trans h₁)

/-- **Only three distinct targets exist among the 81 scans.**
Pigeonhole form: among any four scans, two have the same target, because the target is a
function of the specimen and there are three specimens.  Hence the 81 scans are 27
pseudo-replicates of each of 3 label observations, not 81 independent observations.
(The three per-specimen truths are measured to be pairwise distinct — 905 / 545 / 2105 defect
pixels — so the collapse is not degenerate.) -/
theorem four_scans_share_target (gt : Specimen → LabelMap) (q : Fin 4 → ScanIdx) :
    ∃ i j : Fin 4, i ≠ j ∧ gtOf gt (q i) = gtOf gt (q j) := by
  by_contra h
  push Not at h
  have hinj : Function.Injective (fun i : Fin 4 => (q i).2) := by
    intro i j hij
    by_contra hne
    exact h i j hne (by simp [gtOf, hij])
  have hc := Fintype.card_le_of_injective _ hinj
  simp at hc

/-! ## 3. Measured constants (hypotheses, not theorems) -/

/-- Number of samples in one scan: 300 x 301 acquisition points x 500 time samples. -/
def samplesPerScan : ℕ := 45150000

theorem samplesPerScan_eq : samplesPerScan = 300 * 301 * 500 := by norm_num [samplesPerScan]

/-- Sampling rate of the raw record, in Hz (TDMS header `Freq_Sampling_SizeX_SizeY`). -/
noncomputable def fsHz : ℝ := 100000

/-- Record length in seconds: 500 samples at 100 kHz. -/
theorem record_seconds : 500 / fsHz = 1 / 200 := by norm_num [fsHz]

/-- Grid of acquisition points of one scan. -/
abbrev Grid := Fin 300 × Fin 301

@[simp] theorem grid_card : Fintype.card Grid = 90300 := by simp [Grid]

/-- Measured: the largest ground-truth defect footprint is 2105 px (of 72900 after the 15 px
crop).  The other two specimens have 905 px and 545 px. -/
def maxDefectPixels : ℕ := 2105

/-- The defect footprint never covers the whole scan, so there is always a pixel that sees
background only.  This is the counterexample engine for the 1-pixel input contract. -/
theorem exists_pixel_outside_defect (D : Finset Grid) (hD : D.card ≤ maxDefectPixels) :
    ∃ i : Grid, i ∉ D := by
  by_contra h
  push Not at h
  have hsub : (Finset.univ : Finset Grid) ⊆ D := fun i _ => h i
  have hcard := Finset.card_le_card hsub
  rw [Finset.card_univ, grid_card] at hcard
  have hmax : maxDefectPixels = 2105 := rfl
  omega

/-! ### 4. Additive observation model

The measured facts are: a defect changes a waveform by a residual whose standard deviation is
about 3 % of the record's peak-to-peak level, while the defect-vs-background waveform
correlation is 0.999.  A defect is therefore a *small additive perturbation on a large common
mode*, and the common mode is what the condition controls (lift-off alone changes the
peak-to-peak level by a factor of 2.6 between z1 and z3).  The model below isolates exactly
that structure: `N` is the condition (nuisance) response, `S` the specimen response that
carries the label. -/

/-- Measured: defect residual std relative to the record level. -/
noncomputable def defectResidualFrac : ℝ := 3 / 100

/-- Variance share of the defect-carrying component (amplitude ratio squared). -/
noncomputable def signalVarFrac : ℝ := defectResidualFrac ^ 2

theorem signalVarFrac_lt : signalVarFrac < 1 / 1000 := by
  norm_num [signalVarFrac, defectResidualFrac]

/-- Observed scan value as a function of (condition, specimen). -/
def obs (N : Cond → ℝ) (S : Specimen → ℝ) (q : ScanIdx) : ℝ := N q.1 + S q.2

end PECT
