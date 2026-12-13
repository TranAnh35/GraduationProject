/-
# Spatial contrast: why the centre-minus-ring readout separates defect from field

The physical picture this module formalises:

* the background field of a scan (lift-off variation, slow drift during
  acquisition, neighbouring-structure response) varies *smoothly* over space —
  locally it is affine to first order;
* a defect is *localised*: it changes the field at and near its centre but
  (for a ring outside its footprint) not on the surrounding ring.

The centre-minus-ring readout (`h_center - mean(h_ring)` in the model) is
the finite-difference operator that separates the two: the theorems below
show it annihilates every affine spatial field exactly (when the ring is
symmetric, so linear terms cancel in pairs), passes a centre defect through
unchanged, and — the converse direction — that a centre-only (purely
per-point temporal) reading cannot distinguish a centre defect from a
locally raised background, because both give the same centre value while
only the spatial contrast differs.

Scope: spatial offsets live in `ZMod n` products are *not* used here; the
grid is `Z x Z` offsets relative to the centre probe, the ring is a finite
symmetric subset not containing 0 (the r3 ring of the model: 8 probes at
radius 7 px, which is symmetric under negation), and the field is real.
Smoothness beyond affine (curvature of the lift-off field) is not claimed:
for a general field the readout equals defect plus the field's own
centre-minus-ring-mean, which is small exactly when the field is locally
flat — the definition of "smooth" at ring scale.
-/
import Proofs.BlockContracts

namespace PECT

open Finset

/-- Centre value minus ring mean of a spatial field over a finite ring. -/
noncomputable def centerDiffField (f : ℤ × ℤ → ℝ) (R : Finset (ℤ × ℤ)) : ℝ :=
  f 0 - (∑ v ∈ R, f v) / (R.card : ℝ)

/-- The linear part of an affine field sums to zero over a symmetric ring:
negation reindexes the ring onto itself and negates the sum. -/
theorem affine_linear_sum_eq_zero {R : Finset (ℤ × ℤ)}
    (hR : ∀ v ∈ R, -v ∈ R) (α : ℤ × ℤ → ℝ) (hα : ∀ v, α (-v) = -(α v)) :
    ∑ v ∈ R, α v = 0 := by
  have himg : R.image (fun v : ℤ × ℤ => -v) = R := by
    ext v
    constructor
    · intro hv
      obtain ⟨u, hu, huu⟩ := Finset.mem_image.mp hv
      rw [← huu]
      exact hR u hu
    · intro hv
      rw [Finset.mem_image]
      exact ⟨-v, hR v hv, by simp⟩
  have h1 : ∑ v ∈ R, α (-v) = ∑ v ∈ R, α v := by
    have h : ∑ v ∈ R.image (fun v : ℤ × ℤ => -v), α v = ∑ v ∈ R, α (-v) :=
      Finset.sum_image (fun x _ y _ hxy => neg_injective hxy)
    rw [himg] at h
    exact h.symm
  have h2 : ∑ v ∈ R, α (-v) = -(∑ v ∈ R, α v) := by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl (fun v _ => hα v)
  linarith

/-- An affine field has zero centre-minus-ring contrast on a symmetric ring:
a locally linear lift-off/background gradient is exactly invisible to the
readout, at any slope. -/
theorem centerDiffField_affine_eq_zero {R : Finset (ℤ × ℤ)} (hR : R.Nonempty)
    (hRsym : ∀ v ∈ R, -v ∈ R) (β : ℝ) (a1 a2 : ℝ) :
    centerDiffField (fun v => β + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) R = 0 := by
  have hcard : (R.card : ℝ) ≠ 0 := by
    exact_mod_cast (Finset.card_pos.mpr hR).ne'
  have hlin : ∀ v : ℤ × ℤ,
      (a1 * ((-v).1 : ℝ) + a2 * ((-v).2 : ℝ)) = -(a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) := by
    intro v
    simp
    ring
  have hsum0 := affine_linear_sum_eq_zero hRsym
    (fun v => a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) hlin
  unfold centerDiffField
  have hsum : ∑ v ∈ R, (β + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) = (R.card : ℝ) * β := by
    have h1 : ∀ v ∈ R, β + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)
        = β + (a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) := by
      intro v _
      ring
    rw [Finset.sum_congr rfl h1, Finset.sum_add_distrib, hsum0, add_zero,
      Finset.sum_const, nsmul_eq_mul]
  rw [hsum]
  simp [hcard]

/-- **Defect passes through, background cancels.**  An affine background plus a
defect of amplitude `delta` localised at the centre (absent on the ring)
has centre-minus-ring contrast exactly `delta`. -/
theorem centerDiffField_affine_add_center_defect {R : Finset (ℤ × ℤ)} (hR : R.Nonempty)
    (hRsym : ∀ v ∈ R, -v ∈ R) (h0R : (0 : ℤ × ℤ) ∉ R) (β δ a1 a2 : ℝ) :
    centerDiffField
      (fun v => β + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ) + (if v = 0 then δ else 0)) R = δ := by
  have hcard : (R.card : ℝ) ≠ 0 := by
    exact_mod_cast (Finset.card_pos.mpr hR).ne'
  have hlin : ∀ v : ℤ × ℤ,
      (a1 * ((-v).1 : ℝ) + a2 * ((-v).2 : ℝ)) = -(a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) := by
    intro v
    simp
    ring
  have hsum0 := affine_linear_sum_eq_zero hRsym
    (fun v => a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) hlin
  unfold centerDiffField
  have hsum : ∑ v ∈ R, (β + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)
        + (if v = 0 then δ else 0)) = (R.card : ℝ) * β := by
    have h1 : ∀ v ∈ R, β + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ) + (if v = 0 then δ else 0)
        = β + (a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) := by
      intro v hv
      have hv0 : v ≠ 0 := by
        intro h
        exact h0R (h ▸ hv)
      rw [if_neg hv0]
      ring
    rw [Finset.sum_congr rfl h1, Finset.sum_add_distrib, hsum0, add_zero,
      Finset.sum_const, nsmul_eq_mul]
  rw [hsum]
  simp [hcard]

/-- **A centre-only reading cannot separate defect from raised background.**
Two fields with the identical centre value — hence identical for every
purely per-point temporal feature at the centre — have different spatial
contrasts: one is a localised centre defect, the other a uniformly raised
background.  Any readout that ignores spatial surroundings conflates them;
the ring comparison is what separates them. -/
theorem temporal_center_cannot_distinguish {R : Finset (ℤ × ℤ)} (hR : R.Nonempty)
    (h0R : (0 : ℤ × ℤ) ∉ R) {δ : ℝ} (hδ : δ ≠ 0) :
    ∃ f1 f2 : ℤ × ℤ → ℝ,
      f1 0 = f2 0 ∧ centerDiffField f1 R = δ ∧ centerDiffField f2 R = 0 := by
  refine ⟨fun v => if v = 0 then δ else 0, fun _ => δ, ?_, ?_, ?_⟩
  · simp
  · unfold centerDiffField
    have hsum : ∑ v ∈ R, (if v = 0 then δ else (0:ℝ)) = 0 := by
      apply Finset.sum_eq_zero
      intro v hv
      have hv0 : v ≠ 0 := by
        intro h
        exact h0R (h ▸ hv)
      rw [if_neg hv0]
    rw [hsum]
    simp
  · unfold centerDiffField
    have hcard : (R.card : ℝ) ≠ 0 := by
      exact_mod_cast (Finset.card_pos.mpr hR).ne'
    rw [Finset.sum_const, nsmul_eq_mul]
    field_simp
    ring

/-! ## 5. Masking identifiability: spatial support vs temporal response -/

/-- Additive defect field: background plus amplitude `delta` on a defect
support set `D` (the marked footprint of the defect on the probe grid). -/
def defectField (bg : ℤ × ℤ → ℝ) (D : Finset (ℤ × ℤ)) (δ : ℝ) (v : ℤ × ℤ) : ℝ :=
  bg v + (if v ∈ D then δ else 0)

/-- **Spatial masking criterion.**  Two defect amplitudes look identical on a
context set `C` iff either they are equal or `C` avoids the defect support
entirely.  Context probes that intersect the footprint carry the amplitude;
context probes outside it carry none of it. -/
theorem defectField_context_eq_iff {bg : ℤ × ℤ → ℝ} {D C : Finset (ℤ × ℤ)}
    {δ δ' : ℝ} :
    (∀ v ∈ C, defectField bg D δ v = defectField bg D δ' v)
      ↔ δ = δ' ∨ Disjoint C D := by
  constructor
  · intro h
    by_contra hcon
    push_neg at hcon
    obtain ⟨hne, hdisj⟩ := hcon
    rw [Finset.not_disjoint_iff] at hdisj
    obtain ⟨v, hvC, hvD⟩ := hdisj
    have hv := h v hvC
    simp only [defectField, if_pos hvD] at hv
    exact hne (by linarith)
  · rintro (rfl | hdisj)
    · intro v _
      rfl
    · intro v hv
      have hvD : v ∉ D := by
        intro hvD
        exact Finset.disjoint_left.mp hdisj hv hvD
      simp [defectField, if_neg hvD]

/-- **Lower bound for spatial-context prediction of a masked centre defect.**
If the context avoids the defect support and the centre lies inside it, every
predictor depending only on context values makes total error at least the
defect amplitude across the two amplitudes `0` and `delta` — no predictor
can recover a purely localised centre defect from disjoint context. -/
theorem spatial_mask_lower_bound {bg : ℤ × ℤ → ℝ} {D C : Finset (ℤ × ℤ)}
    (hdisj : Disjoint C D) (h0D : (0 : ℤ × ℤ) ∈ D) (δ : ℝ)
    (g : (ℤ × ℤ → ℝ) → ℝ)
    (hg : ∀ f f' : ℤ × ℤ → ℝ, (∀ v ∈ C, f v = f' v) → g f = g f') :
    |δ| ≤ |g (defectField bg D δ) - defectField bg D δ 0|
        + |g (defectField bg D 0) - defectField bg D 0 0| := by
  have hagree : ∀ v ∈ C, defectField bg D δ v = defectField bg D 0 v := by
    intro v hv
    have hvD : v ∉ D := fun hvD => Finset.disjoint_left.mp hdisj hv hvD
    simp [defectField, if_neg hvD]
  have hgeq : g (defectField bg D δ) = g (defectField bg D 0) := hg _ _ hagree
  have h0δ : defectField bg D δ 0 = bg 0 + δ := by simp [defectField, if_pos h0D]
  have h00 : defectField bg D 0 0 = bg 0 := by simp [defectField, if_pos h0D]
  rw [h0δ, h00, hgeq]
  have htri : |(g (defectField bg D 0) - bg 0) - (g (defectField bg D 0) - (bg 0 + δ))|
      ≤ |g (defectField bg D 0) - bg 0| + |g (defectField bg D 0) - (bg 0 + δ)| :=
    abs_sub _ _
  have hId : (g (defectField bg D 0) - bg 0)
      - (g (defectField bg D 0) - (bg 0 + δ)) = δ := by ring
  rw [hId] at htri
  linarith [htri]

/-- **Temporal masking criterion.**  For a waveform model
`x(t) = bg(t) + delta * shape(t)`, the amplitude is identifiable from any
observed time set `S` containing a sample where the defect response shape is
nonzero: agreeing on `S` forces the amplitudes to agree.  Temporal
identifiability is thus a property of where the defect response lives in
time, exactly dual to the spatial support criterion above. -/
theorem temporal_window_identifies {T : Type*} {bg shape : T → ℝ} {S : Finset T}
    {t0 : T} (ht0 : t0 ∈ S) (hshape : shape t0 ≠ 0) {δ δ' : ℝ}
    (h : ∀ t ∈ S, bg t + δ * shape t = bg t + δ' * shape t) :
    δ = δ' := by
  have hv := h t0 ht0
  have hmul : (δ - δ') * shape t0 = 0 := by linarith
  rcases mul_eq_zero.mp hmul with h1 | h2
  · linarith
  · exact absurd h2 hshape

/-! ## 6. Readout comparison: centre-diff vs ring-mean (full128 second half) -/

/-- The ring mean (the second half of the `full128` readout, before the
centre term is subtracted). -/
noncomputable def ringMean (f : ℤ × ℤ → ℝ) (R : Finset (ℤ × ℤ)) : ℝ :=
  (∑ v ∈ R, f v) / (R.card : ℝ)

/-- Centre-minus-ring is linear in the field. -/
theorem centerDiffField_add {R : Finset (ℤ × ℤ)} (hR : R.Nonempty)
    (f1 f2 : ℤ × ℤ → ℝ) :
    centerDiffField (fun v => f1 v + f2 v) R
      = centerDiffField f1 R + centerDiffField f2 R := by
  have hcard : (R.card : ℝ) ≠ 0 := by
    exact_mod_cast (Finset.card_pos.mpr hR).ne'
  unfold centerDiffField
  rw [Finset.sum_add_distrib, add_div]
  ring

/-- **Background-level invariance of centre-diff.**  Adding any constant to
the whole field (a uniform background/lift-off level shift) leaves the
contrast unchanged. -/
theorem centerDiffField_add_const {R : Finset (ℤ × ℤ)} (hR : R.Nonempty)
    (f : ℤ × ℤ → ℝ) (c : ℝ) :
    centerDiffField (fun v => f v + c) R = centerDiffField f R := by
  have h := centerDiffField_add hR f (fun _ => c)
  have hconst : centerDiffField (fun _ => c) R = 0 := by
    unfold centerDiffField
    have hcard : (R.card : ℝ) ≠ 0 := by
      exact_mod_cast (Finset.card_pos.mpr hR).ne'
    rw [Finset.sum_const, nsmul_eq_mul]
    field_simp
    ring
  rw [hconst, add_zero] at h
  exact h

/-- **The ring mean is not background-invariant.**  The same constant shift
moves the ring mean (the full128 second half) by exactly that constant.
Hence, of the two readouts' second halves, only centre-diff isolates the
defect from the background level; the ring mean confounds the two. -/
theorem ringMean_add_const {R : Finset (ℤ × ℤ)} (hR : R.Nonempty)
    (f : ℤ × ℤ → ℝ) (c : ℝ) :
    ringMean (fun v => f v + c) R = ringMean f R + c := by
  have hcard : (R.card : ℝ) ≠ 0 := by
    exact_mod_cast (Finset.card_pos.mpr hR).ne'
  unfold ringMean
  rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul, add_div]
  congr 1
  field_simp

/-! ## 7. Cross-specimen contrast alignment -/

/-- A centre-localised defect field (zero on the ring) has contrast equal to
its centre amplitude, whatever the affine background it sits on. -/
theorem centerDiffField_center_defect {R : Finset (ℤ × ℤ)} (h0R : (0 : ℤ × ℤ) ∉ R)
    (d : ℤ × ℤ → ℝ) {δ : ℝ} (hd0 : d 0 = δ) (hdR : ∀ v ∈ R, d v = 0) :
    centerDiffField d R = δ := by
  unfold centerDiffField
  rw [hd0, Finset.sum_congr rfl (g := fun _ => (0:ℝ)) (fun v hv => hdR v hv)]
  simp

/-- **Cross-specimen alignment soundness.**  Two scans from different
specimens sharing the same centre defect `d` but sitting on different affine
backgrounds (different specimen/lift-off fields) have identical
centre-minus-ring contrast: aligning contrasts aligns defects, and affine
background differences are invisible to the alignment term. -/
theorem cross_specimen_contrast_alignment {R : Finset (ℤ × ℤ)} (hR : R.Nonempty)
    (hRsym : ∀ v ∈ R, -v ∈ R) (h0R : (0 : ℤ × ℤ) ∉ R)
    (β1 β2 a1 a2 a1' a2' : ℝ) (d : ℤ × ℤ → ℝ) {δ : ℝ}
    (hd0 : d 0 = δ) (hdR : ∀ v ∈ R, d v = 0) :
    centerDiffField (fun v => (β1 + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) + d v) R
      = centerDiffField (fun v => (β2 + a1' * (v.1 : ℝ) + a2' * (v.2 : ℝ)) + d v) R := by
  have hdef := centerDiffField_center_defect h0R d hd0 hdR
  rw [centerDiffField_add hR (fun v => β1 + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) d,
    centerDiffField_add hR (fun v => β2 + a1' * (v.1 : ℝ) + a2' * (v.2 : ℝ)) d,
    centerDiffField_affine_eq_zero hR hRsym β1 a1 a2,
    centerDiffField_affine_eq_zero hR hRsym β2 a1' a2', hdef]

/-- **Alignment zero-set.**  For affine backgrounds (arbitrary, possibly
different) and centre defects of amplitudes `δ1`, `δ2`, the two contrasts
are equal iff the amplitudes are equal: the alignment loss is zero exactly
on equal defects, never on unequal ones, regardless of backgrounds. -/
theorem cross_specimen_alignment_iff {R : Finset (ℤ × ℤ)} (hR : R.Nonempty)
    (hRsym : ∀ v ∈ R, -v ∈ R) (h0R : (0 : ℤ × ℤ) ∉ R)
    (β1 β2 a1 a2 a1' a2' δ1 δ2 : ℝ)
    (d1 d2 : ℤ × ℤ → ℝ) (hd1 : d1 0 = δ1) (hd2 : d2 0 = δ2)
    (hd1R : ∀ v ∈ R, d1 v = 0) (hd2R : ∀ v ∈ R, d2 v = 0) :
    centerDiffField (fun v => (β1 + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) + d1 v) R
      = centerDiffField (fun v => (β2 + a1' * (v.1 : ℝ) + a2' * (v.2 : ℝ)) + d2 v) R
      ↔ δ1 = δ2 := by
  have e1 : centerDiffField (fun v => (β1 + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) + d1 v) R = δ1 := by
    rw [centerDiffField_add hR (fun v => β1 + a1 * (v.1 : ℝ) + a2 * (v.2 : ℝ)) d1,
      centerDiffField_affine_eq_zero hR hRsym β1 a1 a2,
      centerDiffField_center_defect h0R d1 hd1 hd1R, zero_add]
  have e2 : centerDiffField (fun v => (β2 + a1' * (v.1 : ℝ) + a2' * (v.2 : ℝ)) + d2 v) R = δ2 := by
    rw [centerDiffField_add hR (fun v => β2 + a1' * (v.1 : ℝ) + a2' * (v.2 : ℝ)) d2,
      centerDiffField_affine_eq_zero hR hRsym β2 a1' a2',
      centerDiffField_center_defect h0R d2 hd2 hd2R, zero_add]
  rw [e1, e2]

end PECT
