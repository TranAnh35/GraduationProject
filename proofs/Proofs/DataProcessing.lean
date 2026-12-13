/-
# Data-processing guarantees: resampling to 128 samples and decimation

The canonical loader resamples each 500-sample record to 128 samples by
linear interpolation, then low-pass filters.  Two facts bound what any such
step can promise, proved here:

* **Every linear resample 500 -> 128 loses information.**
  `linear_resample_kernel_nontrivial`: for *any* linear map
  `R^500 -> R^128` there is a nonzero waveform mapped to zero.  This is
  rank-nullity, not a defect of a particular interpolator: no linear scheme
  with 128 outputs can be injective on 500 inputs.  Whether the lost
  components matter for this dataset is empirical (the physical transient
  is concentrated at low frequencies, which is why the loader low-passes),
  but losslessness is mathematically impossible to claim.

* **The loss is exactly the off-grid content for decimation.**
  `decimateEven_not_injective`: subsampling even indices erases signals
  living on odd indices.  `decimateEven_injective_on_even_support`: on
  signals supported on the retained (even) samples, decimation loses
  nothing.  This is the discrete skeleton of the bandlimit condition:
  resampling is safe exactly insofar as the signal has no content where
  the sampler does not look — a property of the *signal*, measurable on
  the data, not of the sampler.

FFT-domain shift invariance (the frequency branch's justification) is the
remaining operator fact in this family; its proof route is the additive
character sum over `ZMod n`, recorded in the roadmap as the next slice
rather than claimed here.
-/
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.LinearAlgebra.Dimension.Constructions
import Proofs.SpatialContrast

namespace PECT

open Finset

/-! ## 1. Any linear 500 -> 128 resample has a nontrivial kernel -/

/-- **Information loss is unavoidable.**  Every linear map from 500 samples
to 128 samples kills some nonzero waveform: rank-nullity leaves nullity at
least 372.  Interpolation choice cannot avoid this; only the *size* of the
nullspace stays fixed, its (data-relevant) content depends on the scheme. -/
theorem linear_resample_kernel_nontrivial
    (f : (Fin 500 → ℝ) →ₗ[ℝ] (Fin 128 → ℝ)) :
    ∃ x : Fin 500 → ℝ, x ≠ 0 ∧ f x = 0 := by
  have hrr := LinearMap.finrank_range_add_finrank_ker f
  have hdom : Module.finrank ℝ (Fin 500 → ℝ) = 500 := by
    rw [Module.finrank_fintype_fun_eq_card]
    simp
  have hrange_le : Module.finrank ℝ (LinearMap.range f) ≤ 128 := by
    have hmono := Submodule.finrank_mono (s := LinearMap.range f) (t := ⊤) le_top
    rw [finrank_top, Module.finrank_fintype_fun_eq_card] at hmono
    simpa using hmono
  have hker_pos : 0 < Module.finrank ℝ (LinearMap.ker f) := by
    rw [hdom] at hrr
    omega
  by_contra hcon
  push_neg at hcon
  have hker0 : LinearMap.ker f = ⊥ := by
    rw [Submodule.eq_bot_iff]
    intro x hx
    have hx0 : x = 0 := by
      by_contra hxne
      exact hcon x hxne (LinearMap.mem_ker.mp hx)
    simp [hx0]
  have : Module.finrank ℝ (LinearMap.ker f) = 0 := by
    rw [hker0]
    exact finrank_bot ℝ (Fin 500 → ℝ)
  omega

/-! ## 2. Decimation: exact loss and exact losslessness conditions -/

/-- Decimation by 2: keep the even-indexed samples. -/
def decimateEven {m : ℕ} (x : Fin (2 * m) → ℝ) : Fin m → ℝ :=
  fun i => x ⟨2 * i.val, by have h := i.isLt; omega⟩

/-- **Decimation erases off-grid content.**  A signal living only on odd
samples decimates to the same thing as the zero signal. -/
theorem decimateEven_not_injective {m : ℕ} (hm : 0 < m) :
    ∃ x y : Fin (2 * m) → ℝ, x ≠ y ∧ decimateEven x = decimateEven y := by
  refine ⟨fun j => if j.val = 1 then 1 else 0, 0, ?_, ?_⟩
  · intro h
    have h1 := congrFun h ⟨1, by omega⟩
    simp at h1
  · funext i
    have hpar : ¬ (2 * i.val = 1) := by omega
    simp [decimateEven, hpar]

/-- **Losslessness on the retained support.**  On signals supported on even
samples, decimation is injective: what the sampler keeps is all there is. -/
theorem decimateEven_injective_on_even_support {m : ℕ} {x y : Fin (2 * m) → ℝ}
    (hx : ∀ j : Fin (2 * m), Odd j.val → x j = 0)
    (hy : ∀ j : Fin (2 * m), Odd j.val → y j = 0)
    (h : decimateEven x = decimateEven y) :
    x = y := by
  funext j
  by_cases hj : Even j.val
  · obtain ⟨k, hk⟩ := hj
    have hjval : j.val = 2 * k := by omega
    have hkm : k < m := by
      have hjlt := j.isLt
      omega
    have h2 := congrFun h ⟨k, hkm⟩
    have hjeq : j = ⟨2 * k, by omega⟩ := Fin.ext hjval
    rw [hjeq]
    simpa [decimateEven] using h2
  · have hodd : Odd j.val := Nat.not_even_iff_odd.mp hj
    rw [hx j hodd, hy j hodd]

end PECT
