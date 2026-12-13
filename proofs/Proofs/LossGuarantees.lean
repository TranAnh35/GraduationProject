/-
# Loss guarantees for the restarted configuration

Two loss components of the redesigned stack, with the properties that justify
their roles stated and proved.  Scope is the finite/sampled definitions below —
the same level of abstraction as the rest of the development.

* `normalizedL1`: the probe-wise z-scored prediction loss.  Theorem
  `normalizedL1_affine`: it is invariant when both prediction and target are
  transformed by the same positive affine map per probe.  This is the property
  that removes the scale-inflation failure mode observed in training logs:
  when a variance floor drives latent scale up, the raw L1 prediction loss
  grows mechanically (and trips absolute-reconstruction guards), while the
  normalised loss measures only shape mismatch.

* `sigregFinite`: SIGReg on a finite sample set, finite direction set and
  finite `t`-grid, through the empirical characteristic function.
  Theorem `sigregFinite_eq_zero_iff`: the term is zero iff every sampled
  empirical characteristic function equals the standard Gaussian one at every
  grid point — the precise finite meaning of "the regularizer is satisfied".
  No claim is made that the Gaussian target is attainable or desirable for a
  given embedding distribution; that is empirical.
-/
import Mathlib.Analysis.Complex.Exponential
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

/-! ## 2. Finite-sample SIGReg: nonnegativity and the zero set -/

variable {ι : Type*} [Fintype ι]

/-- Empirical characteristic function of sample set `z` along direction `w`
at frequency `t`: `(1/N) Σ_k exp(i·t·⟨w, z_k⟩)` over a finite index set. -/
noncomputable def empCF {N : ℕ} (z : Fin N → ι → ℝ) (w : ι → ℝ) (t : ℝ) : ℂ :=
  ((∑ k, Complex.exp (((t * ∑ i, w i * z k i : ℝ) : ℂ) * Complex.I)) / (N : ℂ))

/-- Finite SIGReg: sum over sampled directions and `t`-grid points of the
squared distance between the empirical CF and the standard Gaussian CF. -/
noncomputable def sigregFinite {N S M : ℕ} (z : Fin N → ι → ℝ)
    (W : Fin S → ι → ℝ) (ts : Fin M → ℝ) : ℝ :=
  ∑ j, ∑ m, Complex.normSq (empCF z (W j) (ts m)
    - ((Real.exp (-(ts m) ^ 2 / 2) : ℝ) : ℂ))

theorem sigregFinite_nonneg {N S M : ℕ} (z : Fin N → ι → ℝ)
    (W : Fin S → ι → ℝ) (ts : Fin M → ℝ) :
    0 ≤ sigregFinite z W ts := by
  unfold sigregFinite
  exact Finset.sum_nonneg (fun j _ => Finset.sum_nonneg (fun m _ => Complex.normSq_nonneg _))

/-- **Zero set.**  Finite SIGReg vanishes iff every sampled empirical
characteristic function matches the Gaussian one at every grid point. -/
theorem sigregFinite_eq_zero_iff {N S M : ℕ} (z : Fin N → ι → ℝ)
    (W : Fin S → ι → ℝ) (ts : Fin M → ℝ) :
    sigregFinite z W ts = 0
      ↔ ∀ j m, empCF z (W j) (ts m) = ((Real.exp (-(ts m) ^ 2 / 2) : ℝ) : ℂ) := by
  unfold sigregFinite
  constructor
  · intro h
    have hj := (Finset.sum_eq_zero_iff_of_nonneg
      (s := Finset.univ) (f := fun j => ∑ m, Complex.normSq
        (empCF z (W j) (ts m) - ((Real.exp (-(ts m) ^ 2 / 2) : ℝ) : ℂ)))
      (fun j _ => Finset.sum_nonneg (fun m _ => Complex.normSq_nonneg _))).mp h
    intro j m
    have hm := (Finset.sum_eq_zero_iff_of_nonneg
      (s := Finset.univ) (f := fun m => Complex.normSq
        (empCF z (W j) (ts m) - ((Real.exp (-(ts m) ^ 2 / 2) : ℝ) : ℂ)))
      (fun m _ => Complex.normSq_nonneg _)).mp (hj j (Finset.mem_univ j))
    have h0 := hm m (Finset.mem_univ m)
    rw [Complex.normSq_eq_zero] at h0
    exact sub_eq_zero.mp h0
  · intro h
    apply Finset.sum_eq_zero
    intro j _
    apply Finset.sum_eq_zero
    intro m _
    rw [h j m]
    simp

end PECT
