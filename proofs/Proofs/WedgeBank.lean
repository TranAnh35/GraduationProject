/-
# Wedge mask bank: the exact spatial partition used in training

This module mirrors `get_contiguous_star_masks` in
`src/data/topologies.py` for the configuration actually trained
(`num_target_rays = 3`: 9 target probes, 16 context probes, 16 masks).
Probe indexing follows the concentric star: 0 is the centre, and direction
`d` (CCW order `[0,4,2,6,1,7,3,5]`) contributes probes `1+d` (r1), `9+d`
(r2), `17+d` (r3).  Two families of 8 orientations each: centre in context,
and centre in target with the third ray split (r1, r2 target; r3 context).

The theorems are decidable finite checks over the explicitly constructed
bank: every mask is a genuine partition of the 25 probes (disjoint, covering
all), with the trained cardinalities.  In pipeline terms this is the L1
specification of the masking stage: no probe is ever both context and
target in the same mask (no direct leak of the target probe's own tokens),
and every probe is used exactly once per mask.  Whether the *context* side
carries defect information is the separate identifiability question settled
in `Proofs/SpatialContrast.lean` (`defectField_context_eq_iff`).
-/
import Proofs.SpatialContrast

namespace PECT

/-- Counter-clockwise ray order of the 8 directions in each star ring. -/
def ccwRays : List ℕ := [0, 4, 2, 6, 1, 7, 3, 5]

/-- The three probes (r1, r2, r3) along CCW ray `k`, exactly as in
`ray_probes` of the implementation. -/
def rayProbes (k : ℕ) : List ℕ :=
  let d := ccwRays.getD (k % 8) 0
  [1 + d, 9 + d, 17 + d]

/-- Family A orientations (centre probe in context): 3 full rays target. -/
def wedgeFamilyA (k : ℕ) : List ℕ × List ℕ :=
  ((List.range 3).flatMap (fun s => rayProbes (k + s)),
   0 :: (List.range 5).flatMap (fun s => rayProbes (k + 3 + s)))

/-- Family B orientations (centre probe in target): 2 full rays plus the
r1/r2 part of the third ray target; its r3 probe goes to context. -/
def wedgeFamilyB (k : ℕ) : List ℕ × List ℕ :=
  (0 :: rayProbes k ++ rayProbes (k + 1) ++ [(rayProbes (k + 2)).getD 0 0,
      (rayProbes (k + 2)).getD 1 0],
   (rayProbes (k + 2)).getD 2 0 :: (List.range 5).flatMap (fun s => rayProbes (k + 3 + s)))

/-- The full trained bank: 8 + 8 masks of (target, context) probe lists. -/
def wedgeBank3 : List (List ℕ × List ℕ) :=
  (List.range 8).map wedgeFamilyA ++ (List.range 8).map wedgeFamilyB

/-- **Every trained mask is a partition.**  For all 16 masks: target and
context are disjoint, their union is all 25 probes, with cardinalities
9 (target) and 16 (context).  Decidable finite check over the explicit
bank construction. -/
theorem wedgeBank3_partition :
    ∀ m ∈ wedgeBank3,
      Disjoint (m.1.toFinset) (m.2.toFinset)
        ∧ m.1.toFinset ∪ m.2.toFinset = Finset.range 25
        ∧ m.1.toFinset.card = 9
        ∧ m.2.toFinset.card = 16 := by
  decide

/-- The bank has the trained size: 16 masks. -/
theorem wedgeBank3_length : wedgeBank3.length = 16 := by
  decide

end PECT
