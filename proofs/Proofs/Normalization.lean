/-
# Preprocessing: what each input contract keeps and what it provably destroys

The four implementations do not share a normalisation:

* `temporal_1d`        : per-waveform `peak_early` (divide by the early-window peak)
* `spatiotemporal_5x5` : per-file `file_peak`  (divide by one scalar peak of the record)
* `spatiotomporal_3d`  : per-file `min_max`    (affine map onto [0,1] from the record's own
                                                minimum and maximum)
* `cross_condition`    : per-file `global_peak`

Two group actions act on a record: positive rescaling `x ↦ g·x` (lift-off gain, sensor gain)
and time relabelling `x ↦ x ∘ σ` (phase, arrival time).  The theorems below decide what each
normalisation can and cannot leave behind.

The headline result is a dichotomy, not a ranking: a scalar normalisation that removes a
per-scan gain necessarily destroys absolute amplitude, and a normalisation that preserves
absolute amplitude necessarily leaves the gain in place.  There is no third option.  What
separates the four contracts is therefore *not* amplitude — it is the sampling geometry
(`Proofs/Geometry.lean`) and what the downstream task actually needs.
-/
import Proofs.Setup
import Mathlib.Tactic.FinCases

namespace PECT

/-! ## 1. Extremum laws -/

/-- The maximum of a finite set of reals transforms affinely. -/
theorem affine_image_max (s : Finset ℝ) (hs : s.Nonempty) (g b : ℝ) (hg : 0 < g) :
    (s.image (fun x => g * x + b)).max' (hs.image _) = g * s.max' hs + b := by
  have key : ∀ y ∈ s.image (fun x => g * x + b), y ≤ g * s.max' hs + b := by
    intro y hy
    obtain ⟨x, hx, rfl⟩ := Finset.mem_image.mp hy
    nlinarith [s.le_max' x hx]
  refine le_antisymm (Finset.max'_le _ _ _ key) ?_
  have hmem : g * s.max' hs + b ∈ s.image (fun x => g * x + b) :=
    Finset.mem_image.mpr ⟨s.max' hs, s.max'_mem hs, rfl⟩
  simpa using Finset.le_max' (s.image (fun x => g * x + b)) (g * s.max' hs + b) hmem

/-- The minimum of a finite set of reals transforms affinely. -/
theorem affine_image_min (s : Finset ℝ) (hs : s.Nonempty) (g b : ℝ) (hg : 0 < g) :
    (s.image (fun x => g * x + b)).min' (hs.image _) = g * s.min' hs + b := by
  have key : ∀ y ∈ s.image (fun x => g * x + b), g * s.min' hs + b ≤ y := by
    intro y hy
    obtain ⟨x, hx, rfl⟩ := Finset.mem_image.mp hy
    nlinarith [s.min'_le x hx]
  refine le_antisymm ?_ (Finset.le_min' _ _ _ key)
  have hmem : g * s.min' hs + b ∈ s.image (fun x => g * x + b) :=
    Finset.mem_image.mpr ⟨s.min' hs, s.min'_mem hs, rfl⟩
  simpa using Finset.min'_le (s.image (fun x => g * x + b)) (g * s.min' hs + b) hmem

/-- The maximum of a finite set of reals.  Defined through a `dite` so that the *term* is a
plain function of the set: this keeps rewriting and `funext` usable later. -/
noncomputable def maxOf (s : Finset ℝ) : ℝ := if h : s.Nonempty then s.max' h else 0

/-- The minimum of a finite set of reals. -/
noncomputable def minOf (s : Finset ℝ) : ℝ := if h : s.Nonempty then s.min' h else 0

theorem maxOf_image_affine (s : Finset ℝ) (hs : s.Nonempty) (g b : ℝ) (hg : 0 < g) :
    maxOf (s.image (fun x => g * x + b)) = g * maxOf s + b := by
  have hne : (s.image (fun x => g * x + b)).Nonempty := hs.image _
  unfold maxOf
  rw [dif_pos hne, dif_pos hs]
  exact affine_image_max s hs g b hg

theorem minOf_image_affine (s : Finset ℝ) (hs : s.Nonempty) (g b : ℝ) (hg : 0 < g) :
    minOf (s.image (fun x => g * x + b)) = g * minOf s + b := by
  have hne : (s.image (fun x => g * x + b)).Nonempty := hs.image _
  unfold minOf
  rw [dif_pos hne, dif_pos hs]
  exact affine_image_min s hs g b hg

/-! ## 2. The dichotomy

Any scalar normaliser is a function `N : record → ℝ` (a gain estimate).  Two mutually
exclusive behaviours matter: invariance (`N (g·x) = N x`, gain removed) and covariance
(`N (g·x) = g · N x`, amplitude readable).  Both at once forces `N = 0`. -/

/-- Scaling a finite set of reals scales its maximum. -/
theorem maxOf_image_scale (s : Finset ℝ) (hs : s.Nonempty) (g : ℝ) (hg : 0 < g) :
    maxOf (s.image (fun x => g * x)) = g * maxOf s := by
  simpa using maxOf_image_affine s hs g 0 hg

/-- **No normaliser both removes the gain and keeps the amplitude.** -/
theorem normalisation_dichotomy {n : ℕ} (N : (Fin n → ℝ) → ℝ) (g : ℝ) (hg : g ≠ 1)
    (x : Fin n → ℝ) (hscale : N (fun i => g * x i) = g * N x)
    (hinv : N (fun i => g * x i) = N x) : N x = 0 := by
  rw [hinv] at hscale
  have h : (g - 1) * N x = 0 := by nlinarith
  rcases mul_eq_zero.mp h with h1 | h1
  · exfalso; exact hg (by linarith)
  · exact h1

/-- Dividing a scan by a divisor that tracks the scan makes the scan and any positive
rescaling of it indistinguishable.  This is what every per-scan normalisation in the project
does (`min_max`, `file_peak`, `global_peak`, `peak_early`), and it is why absolute defect
severity cannot be read off a normalised record. -/
theorem per_scan_divisor_loses_amplitude {ι : Type*} (x : ι → ℝ) (i₀ : ι) (hx : x i₀ ≠ 0)
    (p : ℝ) (hp : p ≠ 0) (g : ℝ) (hg : 1 < g) :
    ∃ y : ι → ℝ, y ≠ x ∧ (fun i => y i / (g * p)) = fun i => x i / p := by
  refine ⟨fun i => g * x i, ?_, ?_⟩
  · intro hy
    have h' : g * x i₀ = x i₀ := congrFun hy i₀
    have hzero : (g - 1) * x i₀ = 0 := by nlinarith
    rcases mul_eq_zero.mp hzero with h1 | h1
    · linarith
    · exact hx h1
  · funext i
    have hg0 : g ≠ 0 := by linarith
    field_simp

/-! ## 3. Min-max normalisation (the `spatiotomporal_3d` contract)

`spatiotomporal_3d` normalises every file with `(x - min) / (max - min)`, where `min` and
`max` are taken over the whole 300 x 301 x 500 record and are therefore properties of the very
defect the downstream task must measure.  The model keeps the extrema explicit:
`minmaxOf x m M` is the vector the code produces when the record's extrema are `m` and `M`. -/

/-- Min-max normalisation with the record's own extrema `m < M`. -/
noncomputable def minmaxOf {n : ℕ} (x : Fin n → ℝ) (m M : ℝ) : Fin n → ℝ :=
  fun i => (x i - m) / (M - m)

/-- Min-max normalisation is invariant under the full positive affine group: it quotients out
both the gain and the offset. -/
theorem minmax_affine {n : ℕ} (x : Fin n → ℝ) (m M g b : ℝ) (hg : 0 < g) (h : m ≠ M) :
    minmaxOf (fun i => g * x i + b) (g * m + b) (g * M + b) = minmaxOf x m M := by
  have h1 : M - m ≠ 0 := sub_ne_zero.mpr (Ne.symm h)
  have h2 : g * M + b - (g * m + b) ≠ 0 := by
    have he : g * M + b - (g * m + b) = g * (M - m) := by ring
    rw [he]; exact mul_ne_zero hg.ne' h1
  funext i
  simp only [minmaxOf]
  rw [div_eq_div_iff h2 h1]
  ring

/-- In particular, rescaling a scan leaves its min-max features unchanged. -/
theorem minmax_scale_blind {n : ℕ} (x : Fin n → ℝ) (m M g : ℝ) (hg : 0 < g) (h : m ≠ M) :
    minmaxOf (fun i => g * x i) (g * m) (g * M) = minmaxOf x m M := by
  simpa using minmax_affine x m M g 0 hg h

/-- **Min-max normalisation cannot preserve amplitude.**
Rescaling a scan by any `g > 1` produces a *different* scan with an *identical* feature
vector.  No map out of the normalised features — linear probe, JEPA latent, or sizing head —
can recover the rescaling. -/
theorem minmax_loses_amplitude {n : ℕ} (x : Fin n → ℝ) (i₀ : Fin n) (hx : x i₀ ≠ 0)
    (m M : ℝ) (h : m ≠ M) (g : ℝ) (hg : 1 < g) :
    ∃ y : Fin n → ℝ, y ≠ x ∧ minmaxOf y (g * m) (g * M) = minmaxOf x m M := by
  refine ⟨fun i => g * x i, ?_, minmax_scale_blind x m M g (by linarith) h⟩
  intro hy
  have h' : g * x i₀ = x i₀ := congrFun hy i₀
  have hzero : (g - 1) * x i₀ = 0 := by nlinarith
  rcases mul_eq_zero.mp hzero with h1 | h1
  · linarith
  · exact hx h1

/-- **Min-max normalisation is not local.**  The normalised value at a pixel depends on the
record's maximum, not just on that pixel.  Two records that agree at pixel `i` get different
features at `i` as soon as their maxima differ, so one saturated acquisition point rescales
the whole scan. -/
theorem minmax_nonlocal {n : ℕ} (x y : Fin n → ℝ) (M M' : ℝ) (i : Fin n)
    (hxy : x i = y i) (hx : x i ≠ 0) (hM : M ≠ M') (hM0 : M ≠ 0) (hM'0 : M' ≠ 0) :
    minmaxOf x 0 M i ≠ minmaxOf y 0 M' i := by
  intro h
  simp only [minmaxOf, sub_zero] at h
  rw [hxy] at h
  field_simp at h
  have hprod : y i * (M' - M) = 0 := by nlinarith
  rcases mul_eq_zero.mp hprod with h1 | h1
  · exact hx (hxy.trans h1)
  · exfalso; exact hM (by linarith)

/-! ## 4. Peak normalisation (the `peak_early` / `file_peak` contracts) -/

/-- Peak of `|x|` over a finite index set. -/
noncomputable def peakOn {ι : Type*} (x : ι → ℝ) (W : Finset ι) : ℝ :=
  maxOf (W.image (fun i => |x i|))

/-- The peak is homogeneous of degree one. -/
theorem peakOn_scale {ι : Type*} (x : ι → ℝ) (W : Finset ι) (hW : W.Nonempty) (g : ℝ)
    (hg : 0 < g) : peakOn (fun i => g * x i) W = g * peakOn x W := by
  have himg : W.image (fun i => |g * x i|) = (W.image (fun i => |x i|)).image (fun y => g * y) := by
    rw [Finset.image_image]
    apply Finset.image_congr
    intro i _
    show |g * x i| = g * |x i|
    rw [abs_mul, abs_of_pos hg]
  have hbase : (W.image (fun i => |x i|)).Nonempty := hW.image _
  unfold peakOn
  rw [himg, maxOf_image_scale (W.image (fun i => |x i|)) hbase g hg]

/-- Early-window peak normalisation, as in `temporal_1d`'s `peak_early` mode. -/
noncomputable def peakEarly {ι : Type*} (x : ι → ℝ) (W : Finset ι) : ι → ℝ :=
  fun i => x i / peakOn x W

/-- A defect response that vanishes on the early window does not move the early peak. -/
theorem peakOn_add_of_zero_on {ι : Type*} (x e : ι → ℝ) (W : Finset ι) (hW : W.Nonempty)
    (a g : ℝ) (hg : 0 < g) (he : ∀ i ∈ W, e i = 0) :
    peakOn (fun i => g * x i + a * e i) W = g * peakOn x W := by
  have hfun : ∀ i ∈ W, |g * x i + a * e i| = |g * x i| := by
    intro i hi
    rw [he i hi, mul_zero, add_zero]
  have h1 : W.image (fun i => |g * x i + a * e i|) = W.image (fun i => |g * x i|) :=
    Finset.image_congr hfun
  have h2 : peakOn (fun i => g * x i) W = g * peakOn x W := peakOn_scale x W hW g hg
  have h3 : peakOn (fun i => g * x i + a * e i) W = peakOn (fun i => g * x i) W := by
    unfold peakOn
    rw [h1]
  rw [h3, h2]

/-- **Only the ratio of defect amplitude to liftoff gain is identifiable.**
Write a scan as `g·x + a·e` (gain `g`, defect amplitude `a`, defect shape `e` invisible in the
early window).  The normalised features depend on `(g, a)` only through `a / g`: two different
liftoff/defect-amplitude pairs produce bit-identical inputs.  Every downstream claim of the
form "the model separates liftoff from defect severity" is therefore a claim about `a / g`. -/
theorem peakEarly_decomp {ι : Type*} (x e : ι → ℝ) (W : Finset ι) (hW : W.Nonempty)
    (a g : ℝ) (hg : 0 < g) (he : ∀ i ∈ W, e i = 0) (hP : peakOn x W ≠ 0) :
    peakEarly (fun i => g * x i + a * e i) W
      = fun i => x i / peakOn x W + (a / g) * (e i / peakOn x W) := by
  have hpk := peakOn_add_of_zero_on x e W hW a g hg he
  funext i
  simp only [peakEarly]
  rw [hpk]
  have hg0 : g ≠ 0 := hg.ne'
  field_simp

/-- The identifiability limit, stated as an equality of inputs. -/
theorem liftoff_amplitude_not_identifiable {ι : Type*} (x e : ι → ℝ) (W : Finset ι)
    (hW : W.Nonempty) (a g₁ g₂ : ℝ) (h1 : 0 < g₁) (h2 : 0 < g₂)
    (he : ∀ i ∈ W, e i = 0) (hP : peakOn x W ≠ 0) :
    peakEarly (fun i => g₁ * x i + a * e i) W
      = peakEarly (fun i => g₂ * x i + (a * g₂ / g₁) * e i) W := by
  have hg1 : g₁ ≠ 0 := h1.ne'
  have hg2 : g₂ ≠ 0 := h2.ne'
  rw [peakEarly_decomp x e W hW a g₁ h1 he hP,
    peakEarly_decomp x e W hW (a * g₂ / g₁) g₂ h2 he hP]
  funext i
  field_simp

/-- **The way out.**  The gain is exactly recoverable from any pixel outside the defect
footprint, because the defect is additive and spatially confined.  This is the constructive
counterpart of the previous theorem: a background-anchored gain estimate removes the
condition nuisance exactly, without touching the defect. -/
theorem gain_identifiable_on_background {ι : Type*} (x e : ι → ℝ) (B : Finset ι) (i₀ : ι)
    (hi₀ : i₀ ∈ B) (he : ∀ i ∈ B, e i = 0) (a g : ℝ) (hx : x i₀ ≠ 0) :
    (g * x i₀ + a * e i₀) / x i₀ = g := by
  rw [he i₀ hi₀, mul_zero, add_zero]
  field_simp

/-! ## 5. Time relabelling: the peak-to-peak reduction

Peak-to-peak over the 500 samples is the reduction used by the feature / metric audits.  It is
*permutation invariant*: it does not merely discard a little phase, it is blind to any
relabelling of the time axis, and in particular to a waveform and its time reversal. -/

/-- Peak-to-peak of a record: `max x - min x` over the sampled values. -/
noncomputable def ptp {ι : Type*} [Fintype ι] (x : ι → ℝ) : ℝ :=
  maxOf (Finset.univ.image x) - minOf (Finset.univ.image x)

/-- Peak-to-peak is invariant under every permutation of the time samples. -/
theorem ptp_perm {ι : Type*} [Fintype ι] (x : ι → ℝ) (σ : ι ≃ ι) :
    ptp (x ∘ σ) = ptp x := by
  have h : Finset.univ.image (x ∘ σ) = Finset.univ.image x := by
    ext y
    simp only [Finset.mem_image, Finset.mem_univ, true_and, Function.comp]
    constructor
    · rintro ⟨i, rfl⟩; exact ⟨σ i, rfl⟩
    · rintro ⟨i, rfl⟩; exact ⟨σ.symm i, by simp⟩
  unfold ptp
  rw [h]

/-- The peak-to-peak reduction is not injective: a waveform and its time reversal are distinct
records with the same peak-to-peak map.  Whatever the time-reversal changes — arrival time,
dispersion, the sign of a transient — is destroyed before any model sees it.  (Scope:
`cross_condition` keeps 128 time samples and so escapes this bound; the PTP reduction is what
the CNR / feature audits operate on.) -/
theorem ptp_not_injective : ∃ x y : Fin 2 → ℝ, x ≠ y ∧ ptp x = ptp y := by
  refine ⟨fun i => if i = 0 then 0 else 1, fun i => if i = 0 then 1 else 0, ?_, ?_⟩
  · intro h
    have h0 := congrFun h 0
    simp at h0
  · have hy : (fun i : Fin 2 => if i = 0 then (1 : ℝ) else 0)
        = (fun i : Fin 2 => if i = 0 then (0 : ℝ) else 1) ∘ Equiv.swap 0 1 := by
      funext i; fin_cases i <;> simp
    rw [hy, ptp_perm]

end PECT
