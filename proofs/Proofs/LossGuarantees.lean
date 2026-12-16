/-
# Loss guarantees for the restarted configuration

The prediction loss of the current stack, with the property that justifies
its role stated and proved.  Scope is the finite/sampled definition below —
the same level of abstraction as the rest of the development.

* `normalizedL1`: the probe-wise z-scored prediction loss (`normalized_probe_l1`
  in `src/models/cross_condition_jepa.py`).  Theorem
  `normalizedL1_affine`: it is invariant when both prediction and target are
  transformed by the same positive affine map per probe.  This is the property
  that removes the scale-inflation failure mode observed in training logs:
  when a variance floor drives latent scale up, the raw L1 prediction loss
  grows mechanically (and trips absolute-reconstruction guards), while the
  normalised loss measures only shape mismatch.

The finite-sample SIGReg zero-set results that used to live in §2 were removed
on 2026-12-17 together with the SIGReg regularizer itself (see
`docs/JOURNAL.md`); they are recoverable from commit `388ee83`.
-/
import Proofs.BlockContracts

namespace PECT

open Finset

/-! ## 1. Normalised L1 prediction loss is affine-invariant -/

/-- Probe-wise z-scored L1 distance between prediction and target waveforms
(the `normalized_l1` prediction loss, without the implementation's `1e-6`
denominator guard). -/
noncomputable def normalizedL1 {ι : Type*} [Fintype ι] (p t : ι → ℝ) : ℝ :=
  (∑ i, |zscore p i - zscore t i|) / (Fintype.card ι : ℝ)

/-- **Affine invariance.**  Applying the same positive affine rescaling to both
prediction and target leaves the normalised loss unchanged: it measures shape
mismatch only, never absolute latent scale. -/
theorem normalizedL1_affine {ι : Type*} [Fintype ι] [Nonempty ι] (p t : ι → ℝ)
    {a : ℝ} (ha : 0 < a) (b : ℝ) :
    normalizedL1 (fun i => a * p i + b) (fun i => a * t i + b) = normalizedL1 p t := by
  unfold normalizedL1
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [zscore_affine p ha b i, zscore_affine t ha b i]

end PECT
