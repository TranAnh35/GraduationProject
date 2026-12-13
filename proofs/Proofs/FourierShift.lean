/-
# Fourier shift invariance on the cyclic time axis

The frequency-domain justification for the tokenizer's spectral branch:
circularly shifting a waveform in time changes only the phase of each
discrete Fourier coefficient, never its magnitude.  Formalised here over
`ZMod n` with Mathlib's standard additive character (`ZMod.stdAddChar`), the
discrete Fourier transform is

    F_x(k) = Σ_i x(i) · ψ(k·i)

and the theorems are:

* `dftZ_circShift`: shifting the input by `s` multiplies each coefficient
  by the unit phase `ψ(−k·s)` — a pure phase rotation per frequency;
* `norm_dftZ_circShift`: consequently every coefficient magnitude is
  exactly preserved by circular shifts.

Scope: this is the invariance of the *magnitude spectrum* under circular
time shifts of the sampled waveform.  It does not say the magnitude
spectrum is a sufficient statistic (phase is discarded by construction),
nor that resampling to 128 samples preserves the spectrum (that loss is
`Proofs/DataProcessing.lean`).
-/
import Mathlib.Analysis.SpecialFunctions.Complex.CircleAddChar
import Proofs.TimeAlignment

namespace PECT

open Finset

variable {n : ℕ} [NeZero n]

/-- Discrete Fourier transform on the cyclic group `ZMod n`, via the
standard additive character. -/
noncomputable def dftZ (x : ZMod n → ℂ) (k : ZMod n) : ℂ :=
  ∑ i, x i * ZMod.stdAddChar (k * i)

/-- Additive characters into `ℂ` from a finite cyclic group take unit values:
`ψ(a)^n = ψ(n•a) = ψ(0) = 1`, and a nonnegative real whose `n`-th power is 1
equals 1. -/
theorem norm_ZMod.stdAddChar (a : ZMod n) : ‖ZMod.stdAddChar a‖ = 1 := by
  have hpow : (ZMod.stdAddChar a) ^ n = 1 := by
    have hnsmul : n • a = 0 := by
      rw [nsmul_eq_mul, ZMod.natCast_self, zero_mul]
    have h1 : ZMod.stdAddChar (n • a) = 1 := by
      rw [hnsmul]
      exact AddChar.map_zero_eq_one _
    rwa [AddChar.map_nsmul_eq_pow] at h1
  have hnorm : ‖ZMod.stdAddChar a‖ ^ n = 1 := by
    rw [← norm_pow, hpow]
    simp
  rcases lt_trichotomy ‖ZMod.stdAddChar a‖ 1 with h | h | h
  · have hlt := pow_lt_one₀ (norm_nonneg _) h (NeZero.ne n)
    linarith
  · exact h
  · have hgt := one_lt_pow₀ h (NeZero.ne n)
    linarith

/-- **Shift theorem.**  Circularly shifting the input rotates each Fourier
coefficient by a unit phase. -/
theorem dftZ_circShift (x : ZMod n → ℂ) (s k : ZMod n) :
    dftZ (circShift s x) k = ZMod.stdAddChar (-(k * s)) * dftZ x k := by
  unfold dftZ circShift
  rw [Finset.mul_sum]
  have hreindex : (∑ i, x (i + s) * ZMod.stdAddChar (k * i))
      = ∑ j, x j * ZMod.stdAddChar (k * (j - s)) :=
    Fintype.sum_equiv (Equiv.addRight s) _ _ (fun i => by simp)
  rw [hreindex]
  apply Finset.sum_congr rfl
  intro j _
  have hphase : k * (j - s) = k * j + (-(k * s)) := by ring
  rw [hphase, AddChar.map_add_eq_mul]
  ring

/-- **Magnitude invariance.**  Every DFT coefficient magnitude is invariant
under circular time shifts. -/
theorem norm_dftZ_circShift (x : ZMod n → ℂ) (s k : ZMod n) :
    ‖dftZ (circShift s x) k‖ = ‖dftZ x k‖ := by
  rw [dftZ_circShift, norm_mul, norm_ZMod.stdAddChar, one_mul]

end PECT
