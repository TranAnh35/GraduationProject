/-
# Downstream tasks: the metrics themselves can rank the directions differently

The project evaluates four downstream tasks — pixel segmentation, object detection (AP/FROC),
anomaly detection, and sizing — and the direction ranking is not the same for all four.  That
is not a property of the models; it is a property of the metrics.  Three facts are proved here:

1. `pixel_metric_disagrees_with_detection`: a model that covers the object can have strictly
   worse pixel accuracy than one that does not.  "Better segmentation" and "better detection"
   are different questions.
2. `per_scan_vs_per_pixel`: averaging per scan and averaging per pixel give different numbers
   whenever the scans have different sizes — so `FROC`-style per-scan aggregations and
   pixel-level aggregations cannot be compared.
3. `na_fill_zero_inverts`: replacing an undefined metric (single-class scan) with `0` can
   invert the ranking of two models.  Missing must stay missing — exactly the rule the project
   already enforces in its acceptance spec, now with a proof that the alternative is wrong.

Plus `sizing_readout_blind`, which ties the normalisation result to the sizing task.
-/
import Proofs.Objective
import Proofs.Normalization

namespace PECT

/-! ## 1. Pixel accuracy and object detection can disagree -/

/-- Pixel-level correctness expressed in real arithmetic: `N` pixels, a defect of `g` pixels, of
which `t` are found, with `p` pixels predicted positive in total.  Correct pixels are
`N - p - g + 2t` (wrong ones are the false positives `p - t` and the misses `g - t`). -/
noncomputable def pixelScore (N g t p : ℝ) : ℝ := N - p - g + 2 * t

/-- **The two downstream tasks can rank two models in opposite orders.**
A one-pixel defect.  Model A predicts nothing at all: it misses the single defect pixel and
raises no false alarm, scoring `N - 1` correct pixels out of `N`.  Model B finds the pixel but
also raises two false alarms, scoring `N - 2`.  A wins the pixel metric; only B detects the
object.  "Better segmentation" and "better detection" are different questions, so one direction
ranking is not well defined until the task is fixed. -/
theorem pixel_metric_disagrees_with_detection (N pB : ℝ) (hN : 0 < N) (hpB : 3 ≤ pB) :
    pixelScore N 1 1 pB < pixelScore N 1 0 0 := by
  unfold pixelScore
  norm_num
  linarith

/-! ## 2. Per-scan and per-pixel aggregation differ -/

/-- Scan 1 has 2 pixels with value `a`, scan 2 has 3 pixels with value `b`.  The mean over scans
is `(a+b)/2`, the mean over pixels is `(2a+3b)/5`; they agree only if `a = b`. -/
theorem per_scan_vs_per_pixel (a b : ℝ) (hne : a ≠ b) :
    a / 2 + b / 2 ≠ (2 * a + 3 * b) / 5 := by
  intro h
  have h2 : 5 * (a / 2 + b / 2) = 2 * a + 3 * b := by
    rw [h]; ring
  have h3 : 5 * (a / 2 + b / 2) = (5 * a + 5 * b) / 2 := by ring
  rw [h3] at h2
  field_simp at h2
  exact hne (by linarith)

/-! ## 3. Filling an undefined metric with 0 inverts the ranking -/

/-- A per-scan AUROC vector that uses `0` for "undefined". -/
noncomputable def fillZero (v : Fin 2 → Option ℝ) : ℝ :=
  ((v 0).getD 0 + (v 1).getD 0) / 2

/-- A model that is perfect on the one scan where the task is defined, and undefined on the
other. -/
noncomputable def aucGood : Fin 2 → Option ℝ := fun i => if i = 0 then some 1 else none

/-- A worse model that happens to be defined everywhere. -/
noncomputable def aucBad : Fin 2 → Option ℝ := fun _ => some (3 / 5)

/-- **Filling an undefined metric with `0` is not order-preserving.**  `aucGood` dominates
`aucBad` on every scan where both are defined (`1 ≥ 3/5`), yet the filled-in aggregate says
`0.5 < 0.6`: the better model loses.  A metric that can be undefined must stay undefined, and the
only sound aggregate is over the scans where it is defined. -/
theorem na_fill_zero_inverts :
    (∀ i v, aucGood i = some v → ∃ w, aucBad i = some w ∧ w ≤ v) ∧
      fillZero aucGood < fillZero aucBad := by
  constructor
  · intro i v hv
    refine ⟨3 / 5, rfl, ?_⟩
    by_cases h : i = 0
    · subst h
      simp only [aucGood] at hv
      simp at hv
      linarith
    · simp only [aucGood] at hv
      simp [h] at hv
  · simp [fillZero, aucGood, aucBad]
    norm_num

/-! ## 4. A sizing readout on normalised input cannot see size -/

/-- Any readout (linear probe, regression head, hand rule) applied to per-scan-normalised input
is blind to a positive rescaling of the specimen: there are two *different* scans on which the
readout returns the same number.  So no sizing claim can be supported by a contract that divides
by a per-scan quantity. -/
theorem sizing_readout_blind {ι : Type*} (readout : (ι → ℝ) → ℝ) (x : ι → ℝ) (i₀ : ι)
    (hx : x i₀ ≠ 0) (p : ℝ) (hp : p ≠ 0) (g : ℝ) (hg : 1 < g) :
    ∃ y : ι → ℝ, y ≠ x ∧ readout (fun i => y i / (g * p)) = readout (fun i => x i / p) := by
  obtain ⟨y, hy, hnorm⟩ := per_scan_divisor_loses_amplitude x i₀ hx p hp g hg
  exact ⟨y, hy, by rw [hnorm]⟩

end PECT
