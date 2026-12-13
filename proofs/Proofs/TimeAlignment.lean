/-
# Time alignment by waveform: circular shifts on a cyclic time axis

The diagnostic that motivates this module: on the canonical 128-sample
waveforms, the background gradient peaks at completely different sample
indices per excitation waveform (measured medians: Square ~3, Gaussian ~60,
Chirp ~109).  A feature extractor that preserves absolute time position
therefore presents the same physical transient at unrelated coordinates for
different waveforms, and a readout fitted on Square/Gaussian can be
systematically wrong — even inverted — on Chirp.

Time is modelled here as the cyclic group `ZMod n` (circular shifts wrap
around; this is the natural model for shift-invariant quantities such as
Fourier magnitudes, and the conservative model for alignment, since any
zero-padded linear shift is a circular shift followed by masking).

Contents:

* `circShift`: circular time shift by `s`;
* `gradAbs`: absolute forward-difference magnitude per sample — the quantity
  whose peak defines waveform alignment in the visualisation diagnostics;
* `peakIdx` / `alignToPeak`: the waveform's own gradient peak moved to a
  fixed reference index `r`;
* theorems: the aligned peak sits exactly at `r` (`alignToPeak_peak_at`),
  alignment preserves total mass (`sum_alignToPeak`, hence every
  sum-normalised spectral quantity such as saliency denominators), and the
  gradient profile of a shifted waveform is the shifted gradient profile
  (`gradAbs_circShift`), so alignment moves peaks without changing the
  profile's shape or values.

Scope: this is the operator algebra of alignment.  Whether aligning by the
background peak improves cross-waveform transfer for this dataset is the
empirical question the accompanying diagnostic measures; the formalism
guarantees only that the operator does exactly what its name says.
-/
import Proofs.LossGuarantees

namespace PECT

open Finset

variable {n : ℕ} [NeZero n]

/-- Circular time shift of a waveform on the cyclic time axis. -/
def circShift {α : Type*} (s : ZMod n) (x : ZMod n → α) : ZMod n → α :=
  fun i => x (i + s)

/-- Absolute forward-difference magnitude at each sample (cyclic). -/
def gradAbs (x : ZMod n → ℝ) (i : ZMod n) : ℝ :=
  |x (i + 1) - x i|

/-- The gradient profile of a shifted waveform is the shifted gradient
profile: alignment translates peaks, it does not reshape them. -/
theorem gradAbs_circShift (s : ZMod n) (x : ZMod n → ℝ) (i : ZMod n) :
    gradAbs (circShift s x) i = gradAbs x (i + s) := by
  unfold gradAbs circShift
  have h1 : i + s + 1 = (i + 1) + s := by ring
  rw [h1]

/-- Every finite waveform has a gradient peak index. -/
theorem exists_peak (f : ZMod n → ℝ) : ∃ p : ZMod n, ∀ i, f i ≤ f p := by
  obtain ⟨p, _, hp⟩ := Finset.univ.exists_max_image f (Finset.univ_nonempty)
  exact ⟨p, fun i => hp i (Finset.mem_univ i)⟩

/-- A chosen gradient-peak index of `x` (classical choice from `exists_peak`). -/
noncomputable def peakIdx (x : ZMod n → ℝ) : ZMod n :=
  Classical.choose (exists_peak (gradAbs x))

theorem peakIdx_spec (x : ZMod n → ℝ) (i : ZMod n) :
    gradAbs x i ≤ gradAbs x (peakIdx x) :=
  Classical.choose_spec (exists_peak (gradAbs x)) i

/-- Align a waveform by circularly shifting its gradient peak to the
reference index `r`. -/
noncomputable def alignToPeak (r : ZMod n) (x : ZMod n → ℝ) : ZMod n → ℝ :=
  circShift (peakIdx x - r) x

/-- **Alignment works.**  After alignment, the reference index is a gradient
peak: every other sample's gradient magnitude is at most the value there. -/
theorem alignToPeak_peak_at (r : ZMod n) (x : ZMod n → ℝ) (i : ZMod n) :
    gradAbs (alignToPeak r x) i ≤ gradAbs (alignToPeak r x) r := by
  unfold alignToPeak
  rw [gradAbs_circShift, gradAbs_circShift]
  have hrr : r + (peakIdx x - r) = peakIdx x := by abel
  rw [hrr]
  exact peakIdx_spec x (i + (peakIdx x - r))

/-- Circular shifting preserves total mass (reindexing by translation). -/
theorem sum_circShift (s : ZMod n) (x : ZMod n → ℝ) :
    ∑ i, circShift s x i = ∑ i, x i :=
  Fintype.sum_equiv (Equiv.addRight s) _ _ (fun i => rfl)

/-- Alignment preserves total mass, hence every sum-normalised downstream
quantity (spectral saliency denominators, mean energies) is unchanged by it. -/
theorem sum_alignToPeak (r : ZMod n) (x : ZMod n → ℝ) :
    ∑ i, alignToPeak r x i = ∑ i, x i :=
  sum_circShift _ _

end PECT
