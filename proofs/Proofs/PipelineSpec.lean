/-
# Pipeline specification: the whole processing chain as one composed operator

This module is the L1 "standard pipeline" layer of the redesigned
formalisation.  Its purpose is comparative: every future change to data
loading, tokenisation or readout can be stated as a change to one stage of
this composition, and the properties proved here (invariance, information
loss bounds) are checked against the composed operator rather than against
isolated fragments.

The pipeline stages, in execution order, with the module that specifies each:

1. **Canonical load** (`src/data/preprocessing.py`): linear resample
   500 -> 128 samples, low-pass, then per-file `global_peak` division.
   Specified in `Proofs/DataProcessing.lean` (any linear resample loses
   information) and `Proofs/Normalization.lean` (per-scan divisors destroy
   absolute amplitude).
2. **Per-probe z-score + anchors** (`src/models/tokenizer.py`): *retired* —
   the current tokenizer (`docs/DESIGN.md` §4.1) is the 129-channel
   sign-aligned waveform token without z-score.  The composed `pipelineNorm`
   operator and its theorems were removed on 2026-12-17; the generic
   z-score facts it relied on remain in `Proofs/BlockContracts.lean` because
   the live `normalizedL1` loss still uses them.
3. **Encoder / predictor / losses**: specified in
   `Proofs/PredictorClasses.lean` (minimisers), `Proofs/LossGuarantees.lean`
   (normalised-L1 invariance) and
   `Proofs/OptimizationDynamics.lean` (learning order).
4. **Readout**: specified in `Proofs/SpatialContrast.lean`
   (centre-minus-ring contrast properties).

What is proved *here* now: the live per-file peak normalisation
(`normalizeByPeak`, matching `waveform_io.normalize_global_peak`) is exactly
scale-invariant and quantitatively stable under approximate rescaling, any
linear stage composition (resample after low-pass, in either order) still has
a nontrivial kernel so no reordering of linear data-loading stages can be
lossless, and specimen transfer is not identifiable from finite specimen
support.
-/
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Proofs.DataProcessing

namespace PECT

open Finset

/-! ## 1. Per-file peak normalisation (the live `global_peak` stage) -/

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Per-file peak normalisation: divide by the maximum absolute sample
(the `global_peak` canonical-load normalisation, one scalar per record).
Scope vs code: `normalize_waveforms_linear` divides by `peak + eps` with
`eps = 1e-8` as a zero-guard. The theorems here are the `eps = 0` statements;
at any nonzero peak the guard changes the result by a relative factor
`eps / peak`, far below every perturbation bound proved in section 1b, and at
an exactly-zero peak both forms are degenerate. -/
noncomputable def normalizeByPeak (x : ι → ℝ) : ι → ℝ :=
  fun i => x i / (Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|))

/-! ## 1b. Stability under approximate rescaling (ε-robustness)

The exact case: `normalizeByPeak` is invariant to positive rescaling
`x -> a*x` (`normalizeByPeak_scale` in `Proofs/Identifiability.lean`); the
composed z-score stage that used to follow it was retired with the old
tokenizer (see the header).  Real rescales (a different lift-off, a
re-acquisition) are only approximately rescaling, so the remaining theorem
quantifies the degradation: it is unconditional given a pointwise bound `δ`
and peak lower bounds. -/

/-- Peaks of pointwise-close waveforms are close: the sup norm is 1-Lipschitz under `max`. -/
theorem sup'_abs_close {x y : ι → ℝ} {δ : ℝ} (h : ∀ i, |y i - x i| ≤ δ) :
    |Finset.univ.sup' Finset.univ_nonempty (fun j => |y j|)
      - Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|)| ≤ δ := by
  have hle1 : Finset.univ.sup' Finset.univ_nonempty (fun j => |y j|)
        ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|) + δ := by
    apply Finset.sup'_le
    intro j _
    calc |y j| ≤ |x j| + |y j - x j| := by
          have := abs_add_le (x j) (y j - x j)
          simpa using this
      _ ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|) + δ :=
          add_le_add (Finset.le_sup' (fun j => |x j|) (Finset.mem_univ j)) (h j)
  have hle2 : Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|)
        ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => |y j|) + δ := by
    apply Finset.sup'_le
    intro j _
    calc |x j| ≤ |y j| + |x j - y j| := by
          have := abs_add_le (y j) (x j - y j)
          simpa using this
      _ ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => |y j|) + δ := by
          rw [abs_sub_comm]
          exact add_le_add (Finset.le_sup' (fun j => |y j|) (Finset.mem_univ j)) (h j)
  rw [abs_le]
  constructor <;> linarith

/-- **Peak normalisation is stable, quantitatively.**  If `y` is pointwise within `δ` of `x`,
both peaks are at least `m > δ` and the `x` peak is at most `M`, then the peak-normalised
probes differ by at most `δ/m + M·δ/(m·(m−δ))`.  At `δ = 0` this is the exact scale invariance
`normalizeByPeak_scale` (`Proofs/Identifiability.lean`). -/
theorem normalizeByPeak_close {x y : ι → ℝ} {δ m M : ℝ}
    (h : ∀ i, |y i - x i| ≤ δ) (hm : 0 < m) (hδm : δ < m)
    (hmx : m ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|))
    (hmy : m ≤ Finset.univ.sup' Finset.univ_nonempty (fun j => |y j|))
    (hM : Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|) ≤ M) (i : ι) :
    |normalizeByPeak y i - normalizeByPeak x i| ≤ δ / m + M * δ / (m * (m - δ)) := by
  set Px := Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|) with hPx
  set Py := Finset.univ.sup' Finset.univ_nonempty (fun j => |y j|) with hPy
  have hδ0 : 0 ≤ δ := le_trans (abs_nonneg _) (h i)
  have hPx0 : 0 < Px := lt_of_lt_of_le hm hmx
  have hPy0 : 0 < Py := lt_of_lt_of_le hm hmy
  have hpeak : |Py - Px| ≤ δ := sup'_abs_close h
  have hPy_ge : m - δ ≤ Py := by
    have := abs_le.mp hpeak
    linarith
  have hident : normalizeByPeak y i - normalizeByPeak x i
      = (y i - x i) / Py + x i * (Px - Py) / (Py * Px) := by
    unfold normalizeByPeak
    rw [← hPx, ← hPy]
    field_simp
    ring
  rw [hident]
  have hxle : |x i| ≤ M :=
    le_trans (Finset.le_sup' (fun j => |x j|) (Finset.mem_univ i)) hM
  have ht1 : |(y i - x i) / Py| ≤ δ / m := by
    rw [abs_div, abs_of_pos hPy0]
    exact div_le_div₀ hδ0 (h i) hm hmy
  have ht2 : |x i * (Px - Py) / (Py * Px)| ≤ M * δ / (m * (m - δ)) := by
    rw [abs_div, abs_mul, abs_mul, abs_of_pos hPy0, abs_of_pos hPx0]
    have hpeak2 : |Px - Py| ≤ δ := by rwa [abs_sub_comm]
    have hnum : |x i| * |Px - Py| ≤ M * δ :=
      mul_le_mul hxle hpeak2 (abs_nonneg _) (le_trans (abs_nonneg _) hxle)
    have hden : m * (m - δ) ≤ Py * Px :=
      mul_le_mul hmy (le_trans (by linarith : m - δ ≤ m) hmx) (by linarith) (le_trans hm.le hmy)
    exact div_le_div₀ (mul_nonneg (le_trans (abs_nonneg _) hxle) hδ0) hnum
      (by positivity) hden
  exact le_trans (abs_add_le _ _) (add_le_add ht1 ht2)

/-! ## 2. Linear stage compositions stay lossy -/

/-- **No ordering of linear data-loading stages is lossless.**  Composing a
500->128 resample with any further linear stage (low-pass at either rate,
in either order) still yields a linear map `R^500 -> R^128`, hence still
has a nontrivial kernel by `linear_resample_kernel_nontrivial`. -/
theorem linear_stage_composition_kernel_nontrivial
    (r : (Fin 500 → ℝ) →ₗ[ℝ] (Fin 128 → ℝ))
    (l : (Fin 128 → ℝ) →ₗ[ℝ] (Fin 128 → ℝ)) :
    ∃ x : Fin 500 → ℝ, x ≠ 0 ∧ (l.comp r) x = 0 :=
  linear_resample_kernel_nontrivial (l.comp r)

/-- The same with the stages in the other order (low-pass at the original
rate first, then resample): still a linear `R^500 -> R^128` map. -/
theorem linear_stage_composition_kernel_nontrivial'
    (l : (Fin 500 → ℝ) →ₗ[ℝ] (Fin 500 → ℝ))
    (r : (Fin 500 → ℝ) →ₗ[ℝ] (Fin 128 → ℝ)) :
    ∃ x : Fin 500 → ℝ, x ≠ 0 ∧ (r.comp l) x = 0 :=
  linear_resample_kernel_nontrivial (r.comp l)

/-! ## 3. Specimen transfer is not identifiable from finite specimen support -/

/-- **No free specimen transfer.**  Given a finite training specimen set and a
new specimen outside it, there exist encoders that agree on every training
specimen yet differ on the new one.  Specimen is a categorical index with no
metric or topology linking it to the training specimens in the data, so
nothing in a training risk that only sees training specimens can distinguish
such a pair: zero-shot *specimen* transfer cannot be guaranteed by training
alone.  Guaranteeing it needs an extra structural assumption — shared defect
physics across specimens (features that do not depend on specimen identity),
synthetic specimens enlarging the support, or a specimen metric the data
does not currently provide.  This is the formal root of the empirically
observed Rivet_v2 chance-level transfer while sensor/waveform/lift-off
transfer (which vary *within* specimens during training) is moderate. -/
theorem specimen_transfer_nonidentifiable {P : Type*} [DecidableEq P] (train : Finset P)
    (pnew : P) (hp : pnew ∉ train) :
    ∃ E₁ E₂ : P → ℝ, (∀ p ∈ train, E₁ p = E₂ p) ∧ E₁ pnew ≠ E₂ pnew := by
  refine ⟨0, fun p => if p = pnew then 1 else 0, ?_, by simp⟩
  intro p hp_mem
  have hne : p ≠ pnew := by
    rintro rfl
    exact hp hp_mem
  simp [hne]

/-- Corollary form: any training objective that depends on the encoder only
through its values on training specimens assigns identical risk to encoders
that disagree arbitrarily on a new specimen — specimen transfer is
unprovable from such an objective alone. -/
theorem specimen_transfer_unprovable_of_finite_support {P : Type*} [DecidableEq P] (train : Finset P)
    (pnew : P) (hp : pnew ∉ train) (risk : (P → ℝ) → ℝ)
    (hrisk : ∀ E₁ E₂ : P → ℝ, (∀ p ∈ train, E₁ p = E₂ p) → risk E₁ = risk E₂) :
    ∃ E₁ E₂ : P → ℝ, risk E₁ = risk E₂ ∧ E₁ pnew ≠ E₂ pnew := by
  obtain ⟨E₁, E₂, hagree, hne⟩ := specimen_transfer_nonidentifiable train pnew hp
  exact ⟨E₁, E₂, hrisk E₁ E₂ hagree, hne⟩

end PECT
