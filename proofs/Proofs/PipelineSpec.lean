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
   sign-aligned waveform token without z-score; the theorems below about
   `pipelineNorm`/`zscore` describe that retired stage and are kept only as
   the record of why it was dropped.  Specified in
   `Proofs/BlockContracts.lean` (affine invariance, amplitude erasure).
3. **Encoder / predictor / losses**: specified in
   `Proofs/PredictorClasses.lean` (minimisers), `Proofs/LossGuarantees.lean`
   (normalised-L1 invariance) and
   `Proofs/OptimizationDynamics.lean` (learning order).
4. **Readout**: specified in `Proofs/SpatialContrast.lean`
   (centre-minus-ring contrast properties).

What is proved *here* is compositional: the end-to-end loader+tokeniser
normalisation (global-peak division followed by z-score) is invariant to
positive affine rescaling of the raw probe — the two stages compose so that
the first removes scale ambiguity in the divisor and the second removes
whatever affine freedom remains — and any linear stage composition
(resample after low-pass, in either order) still has a nontrivial kernel,
so no reordering of linear data-loading stages can be lossless.
-/
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Proofs.DataProcessing

namespace PECT

open Finset

/-! ## 1. Loader + tokeniser normalisation, composed -/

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

/-- The composed loader+tokeniser normalisation of one probe waveform:
peak division followed by z-scoring. -/
noncomputable def pipelineNorm (x : ι → ℝ) : ι → ℝ :=
  zscore (normalizeByPeak x)

/-- **End-to-end affine invariance.**  For `a > 0`, the composed
normalisation is unchanged when the raw probe is affinely rescaled
`x -> a*x + b`: the peak division absorbs the scale into a common factor
and the z-score absorbs whatever affine freedom remains.  Scope: this is
invariance to artificial affine rescaling of one probe waveform.  It says
nothing about equality between different excitation waveforms or sensors,
which are not affine rescalings of each other. -/
theorem pipelineNorm_affine (x : ι → ℝ) {a : ℝ} (ha : 0 < a) (b : ℝ)
    (hM : 0 < Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|))
    (hM' : 0 < Finset.univ.sup' Finset.univ_nonempty (fun j => |a * x j + b|)) :
    pipelineNorm (fun i => a * x i + b) = pipelineNorm x := by
  set M := Finset.univ.sup' Finset.univ_nonempty (fun j => |x j|) with hMdef
  set M' := Finset.univ.sup' Finset.univ_nonempty (fun j => |a * x j + b|) with hM'def
  have hcong : normalizeByPeak (fun i => a * x i + b)
      = fun i => (a * M / M') * normalizeByPeak x i + (b / M') := by
    funext i
    unfold normalizeByPeak
    rw [← hMdef, ← hM'def]
    field_simp [hM.ne', hM'.ne']
  unfold pipelineNorm
  rw [hcong]
  funext i
  exact zscore_affine (normalizeByPeak x) (div_pos (mul_pos ha hM) hM') (b / M') i

/-! ## 1b. Stability under approximate affine rescaling (ε-robustness)

`pipelineNorm_affine` is exact: a probe replaced by an *exact* affine rescaling maps to the
same normalised probe.  Real rescales (a different lift-off, a re-acquisition) are only
approximately affine.  The two theorems below quantify the degradation.  The first is
unconditional given a pointwise bound `δ` and peak lower bounds; the second is conditional on
the z-score stage's own mean/std perturbations `δm`, `δs` staying below the std level `s` —
those two perturbations are measurable on data (see `proofs/PREMISES.md`), and the theorem is
the exact price they exact. -/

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

/-- **Composed stability (conditional).**  Given the peak-normalised probes are pointwise
within `δ` (previous theorem supplies such a δ from raw data), the z-score means within `δm`,
the z-score stds within `δs`, a std floor `s` above `δs`, and centred peak-normalised values
bounded by `L`, the full pipeline outputs differ by at most
`(δ + δm)/(s − δs) + L·δs/(s·(s − δs))`.  The bound blows up exactly as the std floor `s`
approaches the perturbation `δs` — near-constant probes are where approximate affine invariance
actually fails, and the exact theorem is silent there. -/
theorem pipelineNorm_close {x y : ι → ℝ} {δ δm δs s L : ℝ}
    (hδ : 0 ≤ δ) (hδm0 : 0 ≤ δm) (hδs0 : 0 ≤ δs) (hs : 0 < s) (hδs : δs < s)
    (hclose : ∀ i, |normalizeByPeak y i - normalizeByPeak x i| ≤ δ)
    (hmean : |popMean (normalizeByPeak y) - popMean (normalizeByPeak x)| ≤ δm)
    (hstd : |popStd (normalizeByPeak y) - popStd (normalizeByPeak x)| ≤ δs)
    (hsle : s ≤ popStd (normalizeByPeak x))
    (hL : ∀ i, |normalizeByPeak x i - popMean (normalizeByPeak x)| ≤ L) (i : ι) :
    |pipelineNorm y i - pipelineNorm x i|
      ≤ (δ + δm) / (s - δs) + L * δs / (s * (s - δs)) := by
  set nx := normalizeByPeak x with hnx
  set ny := normalizeByPeak y with hny
  set A := popMean nx with hA
  set B := popMean ny with hB
  set sa := popStd nx with hsa
  set sb := popStd ny with hsb
  have hsb_ge : s - δs ≤ sb := by
    have := abs_le.mp hstd
    linarith [hsle]
  have hsb0 : 0 < sb := lt_of_lt_of_le (by linarith) hsb_ge
  have hsa0 : 0 < sa := lt_of_lt_of_le hs hsle
  have hL0 : 0 ≤ L := le_trans (abs_nonneg _) (hL i)
  have hident : pipelineNorm y i - pipelineNorm x i
      = ((ny i - B) - (nx i - A)) / sb + (nx i - A) * (sa - sb) / (sa * sb) := by
    unfold pipelineNorm zscore
    rw [← hnx, ← hny, ← hA, ← hB, ← hsa, ← hsb]
    field_simp
    ring
  rw [hident]
  have ht1 : |((ny i - B) - (nx i - A)) / sb| ≤ (δ + δm) / (s - δs) := by
    rw [abs_div, abs_of_pos hsb0]
    have hnum : |(ny i - B) - (nx i - A)| ≤ δ + δm := by
      have heq : (ny i - B) - (nx i - A) = (ny i - nx i) - (B - A) := by ring
      rw [heq]
      calc |(ny i - nx i) - (B - A)| ≤ |ny i - nx i| + |B - A| := abs_sub _ _
        _ ≤ δ + δm := add_le_add (hclose i) hmean
    exact div_le_div₀ (add_nonneg hδ hδm0) hnum (by linarith) hsb_ge
  have ht2 : |(nx i - A) * (sa - sb) / (sa * sb)| ≤ L * δs / (s * (s - δs)) := by
    rw [abs_div, abs_mul, abs_mul, abs_of_pos hsa0, abs_of_pos hsb0]
    have hstd' : |sa - sb| ≤ δs := by simpa [abs_sub_comm] using hstd
    have hnum : |nx i - A| * |sa - sb| ≤ L * δs :=
      mul_le_mul (hL i) hstd' (abs_nonneg _) hL0
    have hden : s * (s - δs) ≤ sa * sb :=
      mul_le_mul hsle hsb_ge (by linarith) (le_trans hs.le hsle)
    exact div_le_div₀ (mul_nonneg hL0 hδs0) hnum (mul_pos hs (by linarith)) hden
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
