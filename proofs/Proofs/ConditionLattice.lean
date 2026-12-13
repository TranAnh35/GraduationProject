/-
# The condition lattice: splits, pair strata, and interaction differences

Terminology fixed here to remove an ambiguity that has caused confusion:

* a **condition** is one element of `Cond = Fin 3 × Fin 3 × Fin 3`
  (sensor × waveform × lift-off);
* a **scan** is one element of `ScanIdx = Cond × Specimen` — a whole TDMS file;
* nothing in this file is a spatial part of a scan.  The condition of a scan is a
  *label of the whole file*, like an address, not a region inside the image.

The split protocol formalised below is the one the project intends:

* train conditions: sensors {Air, Pot} (indices 0,1), waveforms {Square, Gaussian} (0,1),
  lift-offs {z1, z3} (0,2 — the middle level z2=1 is *not* in train);
* train specimens: {0, 1} (Corrosion, Rivet_v1) — specimen 2 (Rivet_v2) is not in train;
* a small val set is carved out of the train pool;
* test is the complement: every test scan has at least one factor level (or the specimen)
  that never occurs in train.  That disjointness is what "zero-shot" means here, and it is
  a theorem (`protocol_test_forces_unseen`), not a sampling hope.

Pair training is also formalised: the directed pair set over any file set is partitioned
by the number of axes that change (Hamming distance 1, 2, 3).  The strata are a
*partition* — `pair_strata_partition` proves every directed same-specimen pair lies in
exactly one stratum and no pair is dropped by stratifying.  Curriculum by stages
(GD1 → GD2 → GD3) is a sampling policy *over* this partition, nothing more.

Finally, finite differences: for a condition response `N`, the mixed difference on a
rectangle of two axes vanishes for every additive response, and the third difference
vanishes for every additive response.  Nonzero differences are exactly the measurable
signature of interaction between axes — the quantity that decides whether a factorised
(zero-shot-by-composition) treatment of the condition is legitimate.
-/
import Proofs.Objective

namespace PECT

open Finset

/-! ## 1. Distance between conditions: how many axes change -/

/-- One axis contributes 0 when the level is unchanged and 1 otherwise. -/
def axisDist {α : Type*} [DecidableEq α] (a b : α) : ℕ := if a = b then 0 else 1

/-- Hamming distance between two conditions: the number of axes that change. -/
def condDist (a b : Cond) : ℕ :=
  axisDist a.1 b.1 + axisDist a.2.1 b.2.1 + axisDist a.2.2 b.2.2

theorem axisDist_le_one {α : Type*} [DecidableEq α] (a b : α) : axisDist a b ≤ 1 := by
  unfold axisDist; split <;> omega

theorem condDist_le_three (a b : Cond) : condDist a b ≤ 3 := by
  unfold condDist
  have h1 := axisDist_le_one a.1 b.1
  have h2 := axisDist_le_one a.2.1 b.2.1
  have h3 := axisDist_le_one a.2.2 b.2.2
  omega

theorem condDist_eq_zero_iff {a b : Cond} : condDist a b = 0 ↔ a = b := by
  constructor
  · intro h
    have h1 : a.1 = b.1 := by
      by_contra hc
      unfold condDist axisDist at h
      rw [if_neg hc] at h
      omega
    have h2 : a.2.1 = b.2.1 := by
      by_contra hc
      unfold condDist axisDist at h
      rw [if_neg hc] at h
      omega
    have h3 : a.2.2 = b.2.2 := by
      by_contra hc
      unfold condDist axisDist at h
      rw [if_neg hc] at h
      omega
    exact Prod.ext h1 (Prod.ext h2 h3)
  · intro h
    subst h
    simp [condDist, axisDist]

/-- Two distinct conditions on the same specimen differ on at least one axis. -/
theorem condDist_pos_of_ne {a b : Cond} (h : a ≠ b) : 0 < condDist a b := by
  have h0 : condDist a b ≠ 0 := fun hz => h (condDist_eq_zero_iff.mp hz)
  omega

/-! ## 2. The train / val / test split as a partition of the scan set -/

/-- The train pool: product of the train condition set and the train specimen set. -/
def trainPool (conds : Finset Cond) (specs : Finset Specimen) : Finset ScanIdx :=
  conds ×ˢ specs

/-- Test is the complement of the train pool: disjoint by construction, and together
they exhaust every scan. -/
def testPool (conds : Finset Cond) (specs : Finset Specimen) : Finset ScanIdx :=
  Finset.univ \ trainPool conds specs

theorem train_test_disjoint (conds : Finset Cond) (specs : Finset Specimen) :
    Disjoint (trainPool conds specs) (testPool conds specs) := by
  rw [Finset.disjoint_left]
  intro x hx hx2
  simp only [testPool, Finset.mem_sdiff, Finset.mem_univ, true_and] at hx2
  exact hx2 hx

theorem train_union_test (conds : Finset Cond) (specs : Finset Specimen) :
    trainPool conds specs ∪ testPool conds specs = Finset.univ := by
  ext x
  simp [testPool]

/-- Any val set carved out of the train pool is automatically disjoint from test. -/
theorem val_test_disjoint {conds : Finset Cond} {specs : Finset Specimen}
    {V : Finset ScanIdx} (hV : V ⊆ trainPool conds specs) :
    Disjoint V (testPool conds specs) :=
  Disjoint.mono_left hV (train_test_disjoint conds specs)

/-! ## 3. The intended protocol -/

/-- Train condition levels, as indices:
sensor 0,1 = Air,Pot (2 = TMR excluded); waveform 0,1 = Square,Gaussian
(2 = Chirp excluded); lift-off 0,2 = z1,z3 (1 = z2, the middle level, excluded). -/
def protocolTrainConds : Finset Cond :=
  Finset.univ.filter (fun c => c.1 ≠ 2 ∧ c.2.1 ≠ 2 ∧ c.2.2 ≠ 1)

/-- Train specimens 0,1 (Corrosion, Rivet_v1); specimen 2 (Rivet_v2) is test-only. -/
def protocolTrainSpecs : Finset Specimen :=
  Finset.univ.filter (fun s => s ≠ 2)

theorem card_protocolTrainConds : protocolTrainConds.card = 8 := by decide

theorem card_protocolTrainSpecs : protocolTrainSpecs.card = 2 := by decide

/-- The train pool of the intended protocol has 16 scans (8 conditions × 2 specimens);
val is carved out of it and test is everything else (65 scans). -/
theorem card_protocolTrainPool :
    (trainPool protocolTrainConds protocolTrainSpecs).card = 16 := by decide

/-- **Zero-shot, as a theorem.**  Every test scan of the intended protocol carries at
least one factor level — TMR sensor, Chirp waveform, z2 lift-off, or the Rivet_v2
specimen — that never occurs in train.  Test evaluation therefore cannot be passed by
memorising a train condition; any success must come from information that transfers
across the changed axis (or across specimens). -/
theorem protocol_test_forces_unseen {x : ScanIdx}
    (hx : x ∈ testPool protocolTrainConds protocolTrainSpecs) :
    x.1.1 = 2 ∨ x.1.2.1 = 2 ∨ x.1.2.2 = 1 ∨ x.2 = 2 := by
  simp only [testPool, Finset.mem_sdiff, Finset.mem_univ, true_and, trainPool,
    Finset.mem_product, protocolTrainConds, protocolTrainSpecs, Finset.mem_filter] at hx
  push_neg at hx
  by_contra hall
  push_neg at hall
  exact hall.2.2.2 (hx ⟨hall.1, hall.2.1, hall.2.2.1⟩)

/-! ## 4. Directed pairs and their strata by Hamming distance -/

/-- Directed same-specimen pairs over a file set: every ordered pair of distinct files
sharing a specimen.  (Exhaustive pair training uses all of these.) -/
def directedPairs (A : Finset ScanIdx) : Finset (ScanIdx × ScanIdx) :=
  (A ×ˢ A).filter (fun xy => xy.1.2 = xy.2.2 ∧ xy.1 ≠ xy.2)

/-- The stratum of pairs whose conditions differ on exactly `k` axes. -/
def pairStratum (A : Finset ScanIdx) (k : ℕ) : Finset (ScanIdx × ScanIdx) :=
  (directedPairs A).filter (fun xy => condDist xy.1.1 xy.2.1 = k)

theorem mem_directedPairs {A : Finset ScanIdx} {xy : ScanIdx × ScanIdx} :
    xy ∈ directedPairs A ↔ xy.1 ∈ A ∧ xy.2 ∈ A ∧ xy.1.2 = xy.2.2 ∧ xy.1 ≠ xy.2 := by
  simp [directedPairs, and_assoc]

/-- Distinct scans with the same specimen have distinct conditions, hence distance ≥ 1. -/
theorem condDist_pos_of_pair {xy : ScanIdx × ScanIdx}
    (hspec : xy.1.2 = xy.2.2) (hne : xy.1 ≠ xy.2) :
    0 < condDist xy.1.1 xy.2.1 := by
  have hcond : xy.1.1 ≠ xy.2.1 := by
    intro hc
    apply hne
    exact Prod.ext hc hspec
  have h0 := (condDist_eq_zero_iff (a := xy.1.1) (b := xy.2.1)).not.mpr hcond
  omega

/-- **The strata partition the pair set.**  Stratifying by Hamming distance loses
nothing: every directed same-specimen pair changed 1, 2 or 3 axes, so the union of the
three strata is the whole pair set.  A GD1→GD2→GD3 curriculum is a sampling order over
this partition, not a deletion of pairs. -/
theorem pair_strata_partition (A : Finset ScanIdx) :
    directedPairs A = pairStratum A 1 ∪ pairStratum A 2 ∪ pairStratum A 3 := by
  apply Finset.Subset.antisymm
  · intro xy hxy
    have hm := mem_directedPairs.mp hxy
    have hpos : 0 < condDist xy.1.1 xy.2.1 :=
      condDist_pos_of_pair hm.2.2.1 hm.2.2.2
    have hle := condDist_le_three xy.1.1 xy.2.1
    have hcases : condDist xy.1.1 xy.2.1 = 1 ∨ condDist xy.1.1 xy.2.1 = 2
        ∨ condDist xy.1.1 xy.2.1 = 3 := by omega
    have hmem : ∀ k : ℕ, condDist xy.1.1 xy.2.1 = k → xy ∈ pairStratum A k := by
      intro k hk
      unfold pairStratum
      rw [Finset.mem_filter]
      exact ⟨hxy, hk⟩
    rcases hcases with h | h | h
    · exact Finset.mem_union_left _ (Finset.mem_union_left _ (hmem 1 h))
    · exact Finset.mem_union_left _ (Finset.mem_union_right _ (hmem 2 h))
    · exact Finset.mem_union_right _ (hmem 3 h)
  · intro xy hxy
    have hmem : ∀ k : ℕ, xy ∈ pairStratum A k → xy ∈ directedPairs A := by
      intro k hk
      unfold pairStratum at hk
      exact (Finset.mem_filter.mp hk).1
    rcases Finset.mem_union.mp hxy with h | h
    · rcases Finset.mem_union.mp h with h | h
      · exact hmem 1 h
      · exact hmem 2 h
    · exact hmem 3 h

theorem pairStratum_disjoint {A : Finset ScanIdx} {k l : ℕ} (hkl : k ≠ l) :
    Disjoint (pairStratum A k) (pairStratum A l) := by
  rw [Finset.disjoint_left]
  rintro xy h1 h2
  simp only [pairStratum, Finset.mem_filter] at h1 h2
  exact hkl (h1.2.symm.trans h2.2)

/-! ## 5. Finite differences detect interaction between axes -/

/-- Mixed difference on a rectangle of the first two axes, third axis fixed. -/
def mixedDiff12 (N : Cond → ℝ) (a a' b b' c : Fin 3) : ℝ :=
  N (a, b, c) - N (a', b, c) - N (a, b', c) + N (a', b', c)

/-- Third difference: inclusion–exclusion over the eight corners of two levels per axis. -/
def thirdDiff (N : Cond → ℝ) (a a' b b' c c' : Fin 3) : ℝ :=
  N (a, b, c) - N (a', b, c) - N (a, b', c) + N (a', b', c)
    - N (a, b, c') + N (a', b, c') + N (a, b', c') - N (a', b', c')

/-- An additive (factorised) condition response has zero mixed difference on every
rectangle: axis effects do not interact. -/
theorem mixedDiff12_eq_zero_of_additive (φ ψ χ : Fin 3 → ℝ)
    (a a' b b' c : Fin 3) :
    mixedDiff12 (fun x => φ x.1 + ψ x.2.1 + χ x.2.2) a a' b b' c = 0 := by
  simp [mixedDiff12]
  ring

/-- An additive response has zero third difference. -/
theorem thirdDiff_eq_zero_of_additive (φ ψ χ : Fin 3 → ℝ)
    (a a' b b' c c' : Fin 3) :
    thirdDiff (fun x => φ x.1 + ψ x.2.1 + χ x.2.2) a a' b b' c c' = 0 := by
  simp [thirdDiff]
  ring

/-- Mixed difference on a rectangle of axes 1 and 3, second axis fixed. -/
def mixedDiff13 (N : Cond → ℝ) (a a' b c c' : Fin 3) : ℝ :=
  N (a, b, c) - N (a', b, c) - N (a, b, c') + N (a', b, c')

/-- Mixed difference on a rectangle of axes 2 and 3, first axis fixed. -/
def mixedDiff23 (N : Cond → ℝ) (a b b' c c' : Fin 3) : ℝ :=
  N (a, b, c) - N (a, b', c) - N (a, b, c') + N (a, b', c')

/-- **Converse: vanishing mixed differences characterise additivity.**  If every 2-axis
mixed difference of `N` vanishes, then `N` splits as a sum of per-axis effects — explicitly
`N(a,b,c) = N(a,0,0) + (N(0,b,0) − N(0,0,0)) + (N(0,0,c) − N(0,0,0))` — so a factorised
(zero-shot-by-composition) treatment of the condition is legitimate *exactly* when the
measured interactions vanish.  This is the criterion the interaction diagnostic measures
against: nonzero mixed differences are not a nuisance to be normalised away, they are the
certified obstruction. -/
theorem additive_of_mixedDiff_zero (N : Cond → ℝ)
    (h12 : ∀ a a' b b' c : Fin 3, mixedDiff12 N a a' b b' c = 0)
    (h13 : ∀ a a' b c c' : Fin 3, mixedDiff13 N a a' b c c' = 0)
    (h23 : ∀ a b b' c c' : Fin 3, mixedDiff23 N a b b' c c' = 0) :
    ∃ φ ψ χ : Fin 3 → ℝ, ∀ x : Cond, N x = φ x.1 + ψ x.2.1 + χ x.2.2 := by
  refine ⟨fun a => N (a, 0, 0), fun b => N (0, b, 0) - N (0, 0, 0),
    fun c => N (0, 0, c) - N (0, 0, 0), ?_⟩
  intro x
  obtain ⟨a, b, c⟩ := x
  have e13 := h13 a 0 0 c 0
  have e23 := h23 0 b 0 c 0
  have e12 := h12 a 0 b 0 c
  simp only [mixedDiff12, mixedDiff13, mixedDiff23] at e13 e23 e12
  simp only []
  linarith

/-- There are responses with nonzero third difference: a response living on a single
condition (here the (0,0,0) corner) is invisible to any additive model yet detected by
the third difference of its corners.  Nonzero differences are therefore the exact
obstruction to factorised zero-shot transfer across conditions. -/
theorem exists_thirdDiff_ne_zero :
    ∃ N : Cond → ℝ, thirdDiff N 0 1 0 1 0 1 ≠ 0 := by
  refine ⟨fun x => if x = (0, 0, 0) then 1 else 0, ?_⟩
  norm_num [thirdDiff]

/-! ## 6. Staged training: cumulative target sets around a source condition -/

/-- The target conditions reachable from source `a` within stage `k`: conditions
differing from `a` on at most `k` axes.  Stage 1 is the single-axis changes
(lift-off only, waveform only, sensor only); stage 2 *adds* the two-axis changes
while keeping stage 1; stage 3 is everything. -/
def stageTargets (a : Cond) (k : ℕ) : Finset Cond :=
  Finset.univ.filter (fun b => b ≠ a ∧ condDist a b ≤ k)

theorem mem_stageTargets {a b : Cond} {k : ℕ} :
    b ∈ stageTargets a k ↔ b ≠ a ∧ condDist a b ≤ k := by
  simp [stageTargets]

/-- Cumulative by construction: widening the stage only ever adds target
conditions, never removes earlier ones. -/
theorem stageTargets_mono {a : Cond} {k l : ℕ} (h : k ≤ l) :
    stageTargets a k ⊆ stageTargets a l := by
  intro b hb
  rw [mem_stageTargets] at hb ⊢
  exact ⟨hb.1, le_trans hb.2 h⟩

theorem stageTargets_zero (a : Cond) : stageTargets a 0 = ∅ := by
  ext b
  constructor
  · intro hb
    exfalso
    rw [mem_stageTargets] at hb
    exact hb.1 (condDist_eq_zero_iff.mp (Nat.eq_zero_of_le_zero hb.2)).symm
  · intro hb
    simp at hb

/-- Stage 3 reaches every other condition: the full directed pair set. -/
theorem stageTargets_three (a : Cond) :
    stageTargets a 3 = Finset.univ.erase a := by
  ext b
  simp only [mem_stageTargets, Finset.mem_erase, Finset.mem_univ, and_true]
  constructor
  · intro h
    exact h.1
  · intro h
    exact ⟨h, condDist_le_three a b⟩

/-- The cumulative pair set of stage `k` over a file set: directed pairs whose
conditions differ on at most `k` axes. -/
def stagePairs (A : Finset ScanIdx) (k : ℕ) : Finset (ScanIdx × ScanIdx) :=
  (directedPairs A).filter (fun xy => condDist xy.1.1 xy.2.1 ≤ k)

theorem stagePairs_mono {A : Finset ScanIdx} {k l : ℕ} (h : k ≤ l) :
    stagePairs A k ⊆ stagePairs A l := by
  intro xy hxy
  unfold stagePairs at hxy ⊢
  rw [Finset.mem_filter] at hxy ⊢
  exact ⟨hxy.1, le_trans hxy.2 h⟩

/-- Stage 3 is the whole training pair set — nothing is dropped by staging. -/
theorem directedPairs_eq_stagePairs_three (A : Finset ScanIdx) :
    stagePairs A 3 = directedPairs A := by
  unfold stagePairs
  rw [Finset.filter_true_of_mem]
  intro xy _
  exact condDist_le_three _ _

end PECT
