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

**Scope warning (added when the geometry was rebound to the current code).**  The four
contracts ranked below are the *legacy* directions.  In particular `cCrossCondition` is the
historical dense 270x270 pitch-1 contract, **not** the current implementation, which extracts
concentric-star patches (radii 2/4/7 px) at centres on a stride-4 lattice.  Section 4 below
states the profile of that current contract separately; `only_cross_condition_admissible`
must not be quoted as a statement about the current model.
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

/-- Legacy dense `cross_condition`: dense 270 x 270 at 1 px, per-file `global_peak`,
pixel-level target.  Historical contract only — the current implementation is
`cCurrentStarPatch` in section 4. -/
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

/-- **The legacy ranking, as a single theorem.**  Exactly one of the four legacy contracts
survives the three necessary conditions.  Scope: the current star-patch implementation is
section 4, not `cCrossCondition`. -/
theorem only_cross_condition_admissible :
    Passes cCrossCondition.1 cCrossCondition.2.1 cCrossCondition.2.2 ∧
      ¬ Passes cTemporal1d.1 cTemporal1d.2.1 cTemporal1d.2.2 ∧
      ¬ Passes cSpatio5x5.1 cSpatio5x5.2.1 cSpatio5x5.2.2 ∧
      ¬ Passes cSpazio3d.1 cSpazio3d.2.1 cSpazio3d.2.2 :=
  ⟨crossCondition_passes, temporal1d_fails, spatio5x5_fails, spazio3d_fails⟩

/-! ## 4. The current contract: star patches on the stride-4 centre lattice

The current implementation reads 25-probe concentric-star patches (radii 2/4/7 px) at centres
forming a square lattice of pitch 4 px over the 270x270 canonical grid: 68 centres per axis,
hence 4624 patch centres per scan.  The old `Passes` triple (surface points, pitch, target
side) does not describe this contract — its first component counted input pixels of a whole
scan, whereas here the per-patch contract is local — so the profile below is stated directly
instead of forcing it through `Passes`. -/

/-- Number of patch centres per scan on the 270 grid at stride 4: `68^2`. -/
def currentPatchCentres : ℕ := 4624

/-- The current contract as a tuple: (patch centres per scan, centre pitch, target side).
The first component is a centre count, **not** a surface-point count. -/
noncomputable def cCurrentStarPatch : ℕ × ℝ × ℕ := (currentPatchCentres, patchStride, 270)

theorem currentPatchCentres_eq : currentPatchCentres = 68 * 68 := by
  norm_num [currentPatchCentres]

/-- **Profile of the current contract.**  (i) The centre pitch resolves the reference
(10 mm) defect by the pitch criterion; (ii) it does **not** resolve the smallest (3 mm) defect
by pitch alone — coverage there, if any, comes from ring probes; (iii) the largest defect
(14 mm) fits one patch span; (iv) the ring radii are the configured (2, 4, 7); (v) the
evaluation target is the fine 270 grid.  No sufficiency for downstream performance is claimed:
these are input-geometry facts only. -/
theorem current_star_patch_profile :
    patchStride ≤ 2 * defectRadius
      ∧ ¬ patchStride ≤ 2 * defectRadiusMinPx
      ∧ defectDiameterMaxPx ≤ currentPatchSpan
      ∧ currentStarR1 = 2 ∧ currentStarR2 = 4 ∧ currentStarR3 = 7
      ∧ FineTarget cCurrentStarPatch.2.2 := by
  refine ⟨by norm_num [patchStride, defectRadius],
    by norm_num [patchStride, defectRadiusMinPx],
    largest_defect_within_patch_span,
    by norm_num [currentStarR1], by norm_num [currentStarR2], by norm_num [currentStarR3],
    by rfl⟩

end PECT
