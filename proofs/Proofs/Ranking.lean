/-
# Ranking the four directions by *necessary* conditions

The four input contracts can be compared without running anything, because three of the
requirements are necessary conditions that a contract either satisfies or provably violates:

* A. **Surface coverage** — the contract's input must expose essentially the whole acquisition
  surface, not one pixel of it.  (`CoversSurface`)
* B. **Object resolution** — the sampling unit must not be coarser than the object.  A lattice
  of pitch `p` samples a disc of radius `r` only if `p ≤ 2r`; beyond that the covering radius
  obstruction of `Proofs/Geometry.lean` guarantees a blind position.  (`ResolvesObject`)
* C. **Target resolution** — the evaluation target must be the 270 x 270 ground truth, not a
  pooled grid whose label map is a non-injective image of it.  (`FineTarget`)

Each violation below is a theorem, not an opinion, and a violation is fatal: no objective,
capacity or dataset size can recover what the contract never sampled or never labelled.

What this ranking does **not** say is that `cross_condition` will succeed.  It says that its
input is the only one of the four that is not disqualified *before training*; the empirical
failure of its latent is then explained by `Proofs/Objective.lean`
(`minimiser_is_condition_only`, `latent_cannot_decode`), i.e. by the objective rather than the
input.  Passing these conditions is necessary, not sufficient.
-/
import Proofs.Geometry
import Proofs.Normalization
import Proofs.Downstream

namespace PECT

/-! ## 1. The three necessary conditions -/

/-- Number of acquisition points of one scan. -/
def surfacePoints : ℕ := 90300

/-- Side of the ground-truth label map. -/
def targetSide : ℕ := 270

/-- **A.** The input exposes at least 97 % of the acquisition surface. -/
def CoversSurface (covered : ℕ) : Prop := 97 * surfacePoints ≤ 100 * covered

/-- **B.** The sampling unit is at most one object diameter, so that a covering-radius
obstruction cannot apply. -/
def ResolvesObject (pitch : ℝ) : Prop := pitch ≤ 2 * defectRadius

/-- **C.** The evaluation target has the ground-truth resolution. -/
def FineTarget (side : ℕ) : Prop := side = targetSide

/-- A contract passes when all three conditions hold. -/
def Passes (covered : ℕ) (pitch : ℝ) (side : ℕ) : Prop :=
  CoversSurface covered ∧ ResolvesObject pitch ∧ FineTarget side

/-! ## 2. The four contracts -/

/-- `temporal_1d`: one pixel, per-waveform `peak_early`, pixel-level target. -/
def cTemporal1d : ℕ × ℝ × ℕ := (1, 1, 270)

/-- `spatiotemporal_5x5`: 25 sparse nodes at 67.5 px, per-file `file_peak`, pixel-level target. -/
noncomputable def cSpatio5x5 : ℕ × ℝ × ℕ := (surfacePoints, starPitch, 270)

/-- `spatiotomporal_3d`: dense, 8 px tokens, per-file `min_max`, 30 x 30 target. -/
noncomputable def cSpazio3d : ℕ × ℝ × ℕ := (surfacePoints, token3d, 30)

/-- `cross_condition`: dense 270 x 270 at 1 px, per-file `global_peak`, pixel-level target. -/
noncomputable def cCrossCondition : ℕ × ℝ × ℕ := (surfacePoints, 1, 270)

/-! ## 3. The verdicts -/

/-- **`temporal_1d` is disqualified: it sees one pixel of 90300.**  Everything else about the
direction is irrelevant at object level. -/
theorem temporal1d_fails : ¬ Passes cTemporal1d.1 cTemporal1d.2.1 cTemporal1d.2.2 := by
  intro h
  have hA : CoversSurface cTemporal1d.1 := h.1
  have hc : cTemporal1d.1 = 1 := rfl
  have hs : surfacePoints = 90300 := rfl
  unfold CoversSurface at hA
  rw [hc, hs] at hA
  norm_num at hA

/-- **`spatiotemporal_5x5` is disqualified: pitch 67.5 px is 7.5 object diameters.**  The
covering-radius theorem of `Proofs/Geometry.lean` (`star_blind`) is the sharp form of this. -/
theorem spatio5x5_fails : ¬ Passes cSpatio5x5.1 cSpatio5x5.2.1 cSpatio5x5.2.2 := by
  intro h
  have hB : ResolvesObject cSpatio5x5.2.1 := h.2.1
  unfold ResolvesObject at hB
  have hp : cSpatio5x5.2.1 = 135 / 2 := rfl
  rw [hp] at hB
  norm_num [defectRadius] at hB

/-- **`spatiotomporal_3d` is disqualified on target resolution, not on geometry.**
Its input covers the surface and its token (8 px) is inside one object diameter (9 px), so both
A and B hold; but its 30 x 30 target is a non-injective pooling of the 270 x 270 ground truth
(`pooling_not_injective`), so its numbers are not comparable with the other three directions. -/
theorem spazio3d_fails : ¬ Passes cSpazio3d.1 cSpazio3d.2.1 cSpazio3d.2.2 := by
  intro h
  have hC : FineTarget cSpazio3d.2.2 := h.2.2
  unfold FineTarget at hC
  have hc : cSpazio3d.2.2 = 30 := rfl
  have ht : targetSide = 270 := rfl
  rw [hc, ht] at hC
  norm_num at hC

/-- **`spatiotomporal_3d` passes A and B.**  This is the positive half of its verdict: the
direction is one `crop 270 / patch 9` change away from satisfying all three conditions. -/
theorem spazio3d_geometry_ok :
    CoversSurface cSpazio3d.1 ∧ ResolvesObject cSpazio3d.2.1 := by
  constructor
  · unfold CoversSurface
    have hc : cSpazio3d.1 = 90300 := rfl
    have hs : surfacePoints = 90300 := rfl
    rw [hc, hs]; norm_num
  · unfold ResolvesObject
    have hp : cSpazio3d.2.1 = 8 := rfl
    rw [hp]; norm_num [defectRadius]

/-- **`cross_condition` passes all three conditions.**  Its input is dense 270 x 270 at 1 px
(pitch 1 ≪ 9 px object), it covers the surface, and it evaluates at the ground-truth
resolution.  By the criterion of this file it is the only admissible contract. -/
theorem crossCondition_passes : Passes cCrossCondition.1 cCrossCondition.2.1 cCrossCondition.2.2 := by
  refine ⟨?_, ?_, ?_⟩
  · unfold CoversSurface
    have hc : cCrossCondition.1 = 90300 := rfl
    have hs : surfacePoints = 90300 := rfl
    rw [hc, hs]; norm_num
  · unfold ResolvesObject
    have hp : cCrossCondition.2.1 = 1 := rfl
    rw [hp]; norm_num [defectRadius]
  · unfold FineTarget
    have hc : cCrossCondition.2.2 = 270 := rfl
    have ht : targetSide = 270 := rfl
    rw [hc, ht]

/-- **The ranking, as a single theorem.**  Exactly one of the four contracts survives the three
necessary conditions. -/
theorem only_cross_condition_admissible :
    Passes cCrossCondition.1 cCrossCondition.2.1 cCrossCondition.2.2 ∧
      ¬ Passes cTemporal1d.1 cTemporal1d.2.1 cTemporal1d.2.2 ∧
      ¬ Passes cSpatio5x5.1 cSpatio5x5.2.1 cSpatio5x5.2.2 ∧
      ¬ Passes cSpazio3d.1 cSpazio3d.2.1 cSpazio3d.2.2 :=
  ⟨crossCondition_passes, temporal1d_fails, spatio5x5_fails, spazio3d_fails⟩

end PECT
