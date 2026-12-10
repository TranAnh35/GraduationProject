/-
# Geometry: can a token ever see the object?

A PECT defect is a disc of diameter 10 mm.  The acquisition grid is 1.111 mm/pixel, so the
defect is 9 px across and its radius is 4.5 px.  A direction's input contract decides which
lattice of points the model is allowed to look at, and the numbers are brutal:

* `temporal_1d`        : one pixel.  Nothing else.
* `spatiotemporal_5x5` : 25 sampled pixels on a 5 x 5 star spanning 270 px, i.e. pitch 67.5 px.
* `spatiotomporal_3d`  : dense 8 x 8 px tokens (a 240 px crop gives 30 x 30 tokens).
* `cross_condition`    : dense 270 x 270, pitch 1 px.

Two questions are decided here, both purely geometrically:

1. *Coverage*: is there always a sampled point inside the defect?  For a lattice of pitch `s`
   and a defect of radius `r`, a cell-centre placement is farther than `r` from every lattice
   point as soon as `r² < s²/2`.  The star lattice has `s = 67.5 = 15 r`, so it misses.
2. *Containment*: does any token contain the whole defect?  A disc of diameter `d` has x-extent
   `d`; no interval of length `p < d` contains it.  The 3D token has `p = 8 < 9 = d`, so the
   object is always split across tokens.

Both failures are input-contract failures: no objective, architecture or amount of data can
recover information the lattice never sampled.
-/
import Proofs.Setup
import Mathlib.Data.Fintype.Basic

namespace PECT

/-! ## 1. Coverage: a coarse lattice provably misses some defect positions -/

/-- For any integer `i`, the half-integer `1/2 - i` is at least `1/2` away from zero. -/
theorem int_half_abs (i : ℤ) : (1 / 2 : ℝ) ≤ |1 / 2 - (i : ℝ)| := by
  by_cases h : i ≤ 0
  · have hi : (i : ℝ) ≤ 0 := by exact_mod_cast h
    rw [abs_of_pos (by linarith : (0 : ℝ) < 1 / 2 - (i : ℝ))]
    linarith
  · push Not at h
    have hi1 : (1 : ℤ) ≤ i := by omega
    have hi : (1 : ℝ) ≤ (i : ℝ) := by exact_mod_cast hi1
    rw [abs_of_neg (by linarith : (1 : ℝ) / 2 - (i : ℝ) < 0)]
    linarith

/-- **Covering-radius impossibility.**  On a square lattice of pitch `s`, a point placed at a
cell centre is at distance `s/√2` from the nearest lattice point.  Hence if the defect radius
satisfies `r² < s²/2`, the cell centre is a defect position that the lattice never samples. -/
theorem lattice_misses_cell_centre (s r : ℝ) (hs : 0 < s) (h : r ^ 2 < s ^ 2 / 2) :
    ¬ ∃ i j : ℤ, (s / 2 - i * s) ^ 2 + (s / 2 - j * s) ^ 2 ≤ r ^ 2 := by
  rintro ⟨i, j, hij⟩
  have hi : s / 2 ≤ |s / 2 - i * s| := by
    have he : s / 2 - i * s = s * (1 / 2 - (i : ℝ)) := by ring
    rw [he, abs_mul, abs_of_pos hs]
    nlinarith [int_half_abs i]
  have hj : s / 2 ≤ |s / 2 - j * s| := by
    have he : s / 2 - j * s = s * (1 / 2 - (j : ℝ)) := by ring
    rw [he, abs_mul, abs_of_pos hs]
    nlinarith [int_half_abs j]
  have h1 : (s / 2) * (s / 2) ≤ (s / 2 - i * s) * (s / 2 - i * s) := by
    have hsq : |s / 2 - i * s| * |s / 2 - i * s| = (s / 2 - i * s) * (s / 2 - i * s) := by
      rw [← abs_mul, abs_mul_self]
    rw [← hsq]
    exact mul_self_le_mul_self (by linarith) hi
  have h2 : (s / 2) * (s / 2) ≤ (s / 2 - j * s) * (s / 2 - j * s) := by
    have hsq : |s / 2 - j * s| * |s / 2 - j * s| = (s / 2 - j * s) * (s / 2 - j * s) := by
      rw [← abs_mul, abs_mul_self]
    rw [← hsq]
    exact mul_self_le_mul_self (by linarith) hj
  nlinarith

/-- Defect radius in pixels: 10 mm diameter at 1.111 mm/px. -/
noncomputable def defectRadius : ℝ := 9 / 2

/-- Defect diameter in pixels. -/
noncomputable def defectDiameter : ℝ := 9

theorem defectDiameter_is_twice_radius : defectDiameter = 2 * defectRadius := by
  norm_num [defectDiameter, defectRadius]

/-- Pitch of the `spatiotemporal_5x5` star: 25 points spanning 270 px. -/
noncomputable def starPitch : ℝ := 135 / 2

/-- The star pitch is exactly **15 defect radii**. -/
theorem starPitch_is_15_radii : starPitch = 15 * defectRadius := by
  norm_num [starPitch, defectRadius]

/-- **The `spatiotemporal_5x5` contract has a hole.**  With pitch 67.5 px and defect radius
4.5 px, there is a defect position (the centre of a lattice cell) that none of the sampled
points sees.  Whatever the model learns, that position is invisible: the contract is not
uniformly sufficient for the detection task, and no amount of data or capacity repairs it. -/
theorem star_blind : ¬ ∃ i j : ℤ,
    (starPitch / 2 - i * starPitch) ^ 2 + (starPitch / 2 - j * starPitch) ^ 2
      ≤ defectRadius ^ 2 := by
  have hs : (0 : ℝ) < starPitch := by norm_num [starPitch]
  refine lattice_misses_cell_centre starPitch defectRadius hs ?_
  norm_num [starPitch, defectRadius]

/-! ## 2. Containment: no token holds the whole object -/

/-- **Extent obstruction.**  A disc of diameter `d` spans `d` in the x-direction, so no token
of side `p < d` can contain it: the object is necessarily split across at least two tokens. -/
theorem extent_exceeds_token (a p c d : ℝ) (hp : 0 < p) (hd : p < d) :
    ¬ ∀ x ∈ Set.Icc (c - d / 2) (c + d / 2), x ∈ Set.Icc a (a + p) := by
  intro h
  have h1 := h (c - d / 2) ⟨by linarith, by linarith⟩
  have h2 := h (c + d / 2) ⟨by linarith, by linarith⟩
  simp only [Set.mem_Icc] at h1 h2
  linarith

/-- Pitch of a `spatiotomporal_3d` token: a 240 px crop at patch 8 gives 30 x 30 tokens. -/
noncomputable def token3d : ℝ := 8

theorem token3d_smaller_than_defect : token3d < defectDiameter := by
  norm_num [token3d, defectDiameter]

/-- **The `spatiotomporal_3d` contract never contains the object.**  Every defect is split
across at least two tokens, and the token is exactly 1 px (1.1 mm) narrower than the defect —
a 9 px patch or a 270 px crop would fix it.  That is why this direction is "admissible but
mis-parameterised" rather than "impossible". -/
theorem token3d_never_contains_defect (a c : ℝ) :
    ¬ ∀ x ∈ Set.Icc (c - defectDiameter / 2) (c + defectDiameter / 2),
        x ∈ Set.Icc a (a + token3d) := by
  have hp : (0 : ℝ) < token3d := by norm_num [token3d]
  exact extent_exceeds_token a token3d c defectDiameter hp token3d_smaller_than_defect

/-! ## 3. The 30 x 30 target is not the 270 x 270 target

`spatiotomporal_3d` evaluates on a 30 x 30 grid while every other direction reports
pixel-level numbers on the 270 x 270 ground truth.  Pooling loses information at the level of
the *label*, not just of the input. -/

/-- The nine fine pixels of one 30 x 30 cell. -/
abbrev CellPix := Fin 9

/-- Coarse label of one cell: positive if any of its nine pixels is positive. -/
def poolCell (f : CellPix → Prop) : Prop := ∃ j, f j

/-- **Pooling is not injective.**  Two different pixel-level label patterns inside a cell give
the same coarse label, so a metric computed on the 30 x 30 grid is not the pixel-level metric
of the 270 x 270 ground truth and cannot be compared with the pixel-level numbers reported for
the other three directions. -/
theorem pooling_not_injective :
    ∃ f₁ f₂ : CellPix → Prop, f₁ ≠ f₂ ∧ (poolCell f₁ ↔ poolCell f₂) := by
  refine ⟨fun j => j = 0, fun j => j = 1, ?_, ?_⟩
  · intro h
    have h1 := congrFun h 0
    simp at h1
  · constructor
    · rintro _; exact ⟨1, rfl⟩
    · rintro _; exact ⟨0, rfl⟩

/-! ## 4. The one-pixel contract is blind at 97 % of the surface -/

/-- Observed value at pixel `i` under the additive model: condition response `N`, background
`s`, defect response `a · e` supported on the footprint `D`. -/
noncomputable def obsAt (N : ℝ) (s e : Grid → ℝ) (D : Finset Grid) (a : ℝ) (i : Grid) : ℝ :=
  N + s i + if i ∈ D then a * e i else 0

/-- Outside the defect footprint the observation does not depend on the defect amplitude at
all: the clean scan and the defective scan are bit-identical at that pixel. -/
theorem obsAt_independent_of_defect (N : ℝ) (s e : Grid → ℝ) (D : Finset Grid) (i : Grid)
    (hi : i ∉ D) (a : ℝ) : obsAt N s e D a i = obsAt N s e D 0 i := by
  simp only [obsAt, if_neg hi, mul_zero]

/-- Consequently any decoder that sees only that pixel is *forced* to give the same answer for
the clean and the defective specimen. -/
theorem pixel_decoder_blind (N : ℝ) (s e : Grid → ℝ) (D : Finset Grid) (i : Grid)
    (hi : i ∉ D) (a : ℝ) (dec : ℝ → Bool) :
    dec (obsAt N s e D a i) = dec (obsAt N s e D 0 i) := by
  rw [obsAt_independent_of_defect N s e D i hi a]

/-- **Quantitative blindness.**  The largest measured footprint is 2105 px out of 90300, so at
least 97 % of pixels are, under the `temporal_1d` contract, incapable of reporting the defect:
a per-pixel detector built on a single waveform can only ever fire on the at most 2.3 % of
pixels inside the footprint. -/
theorem blind_fraction (D : Finset Grid) (hD : D.card ≤ maxDefectPixels) :
    97 * Fintype.card Grid ≤ 100 * (Fintype.card Grid - D.card) := by
  have hc : Fintype.card Grid = 90300 := grid_card
  have hm : maxDefectPixels = 2105 := rfl
  omega

end PECT
