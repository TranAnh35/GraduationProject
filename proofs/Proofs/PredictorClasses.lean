/-
# Predictor classes: what the pair-training objective forces the encoder to keep

Pair training predicts the latent of scan B from scan A.  The predictor is discarded at
evaluation — only the encoder survives — so the real question is not the predictor's
risk but what the risk *forces into the encoder*.  There are two predictor classes in
the literature and in this project, and they make opposite demands:

* **Blind predictor** (no information about the target condition B): the prediction
  target varies with B in a way the predictor cannot see.  Under the additive model
  `x(c,p) = N(c) + S(p)`, the risk minimiser is `S(p) + mean N` (section 1): the
  condition-varying part becomes irreducible error, so optimisation pressure through
  the encoder favours keeping exactly the specimen component.  The price is a strictly
  positive risk floor whenever `N` is non-constant (section 2).

* **Conditioned predictor** (given a token `tok(c_B)` about the target condition):
  this is the `c_B` design of the project, and the analogue of action conditioned,
  plan conditioned and text conditioned JEPA predictors in the wider literature
  (text-conditioned JEPA, ICML 2026;
  market-conditioned JEPA, 2026; action-conditioned JEPA world models, 2026).  If the
  token determines `N(c_B)`, zero risk is achievable (section 3) — but section 4 proves
  by an explicit pair of counterexamples that zero conditioned risk does *not* imply
  the encoder is condition-invariant: an encoder that retains the full condition
  component and one that discards it are both perfectly predictable once the predictor
  is told the target condition.  Since the predictor is thrown away at evaluation,
  conditioned training alone cannot certify the encoder; an encoder-side term
  (invariance loss, relative target) is a logical necessity, not a tuning choice.

The blind minimiser is the exact counterpart of `minimiser_is_condition_only` in
`Proofs/Objective.lean`: there the predictor saw only the condition and lost the
specimen; here the predictor sees only the specimen component and loses the condition.
-/
import Proofs.ConditionLattice

namespace PECT

open Finset

variable {C P : Type*} [Fintype C] [Fintype P] [Nonempty C] [Nonempty P]

/-! ## 1. The blind predictor: minimiser keeps the specimen, averages the condition -/

/-- Risk of a blind predictor `g` which inputs only the specimen component `S p`
(its view of scan A carries no information identifying the target condition B). -/
noncomputable def riskBlind (N : C → ℝ) (S : P → ℝ) (g : ℝ → ℝ) : ℝ :=
  ∑ p, ∑ c, (g (S p) - (N c + S p)) ^ 2

/-- Risk decomposition for the blind predictor, by completing the square in the
condition sum (reusing `inner_decomp`). -/
theorem riskBlind_decomp (N : C → ℝ) (S : P → ℝ) (g : ℝ → ℝ) :
    riskBlind N S g
      = (Fintype.card P : ℝ) * (∑ c, (N c - meanS N) ^ 2)
        + (Fintype.card C : ℝ) * (∑ p, (g (S p) - (S p + meanS N)) ^ 2) := by
  unfold riskBlind
  have hterm : ∀ p, (∑ c, (g (S p) - (N c + S p)) ^ 2)
      = (∑ c, (N c - meanS N) ^ 2)
        + (Fintype.card C : ℝ) * (g (S p) - (S p + meanS N)) ^ 2 := by
    intro p
    have hrew : (∑ c, (g (S p) - (N c + S p)) ^ 2)
        = ∑ c, ((g (S p) - S p) - N c) ^ 2 := by
      apply Finset.sum_congr rfl
      intro c _
      ring_nf
    rw [hrew, inner_decomp N (g (S p) - S p)]
    ring
  rw [Finset.sum_congr rfl (fun p _ => hterm p), Finset.sum_add_distrib,
    ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-- **The blind minimiser is `S + mean N`.**  A predictor that cannot see the target
condition optimally outputs the specimen component plus the average condition
response: the varying part of the condition is averaged away, the specimen part is
kept intact. -/
theorem blind_minimiser_eq (N : C → ℝ) (S : P → ℝ) (f : ℝ → ℝ)
    (hmin : ∀ g : ℝ → ℝ, riskBlind N S f ≤ riskBlind N S g) (p : P) :
    f (S p) = S p + meanS N := by
  have hcardP : (0 : ℝ) < Fintype.card P := by
    have : 0 < Fintype.card P := Fintype.card_pos
    exact_mod_cast this
  have hcardC : (0 : ℝ) < Fintype.card C := by
    have : 0 < Fintype.card C := Fintype.card_pos
    exact_mod_cast this
  have hbase : riskBlind N S (fun s => s + meanS N)
      = (Fintype.card P : ℝ) * (∑ c, (N c - meanS N) ^ 2) := by
    rw [riskBlind_decomp]
    simp
  have hle := hmin (fun s => s + meanS N)
  rw [hbase, riskBlind_decomp] at hle
  have hnn : 0 ≤ ∑ p, (f (S p) - (S p + meanS N)) ^ 2 :=
    Finset.sum_nonneg (fun p _ => sq_nonneg _)
  have hzero : ∑ p, (f (S p) - (S p + meanS N)) ^ 2 = 0 := by nlinarith
  have hterm : (f (S p) - (S p + meanS N)) ^ 2
      ≤ ∑ p', (f (S p') - (S p' + meanS N)) ^ 2 :=
    Finset.single_le_sum (f := fun p' => (f (S p') - (S p' + meanS N)) ^ 2)
      (fun p' _ => sq_nonneg _) (Finset.mem_univ p)
  have hsq : (f (S p) - (S p + meanS N)) ^ 2 = 0 := by nlinarith
  have := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq)
  linarith

/-- The blind-optimal output separates specimens: distinct specimen responses give
distinct optimal predictions, so the specimen component survives blind training. -/
theorem blind_output_separates_specimens (N : C → ℝ) (S : P → ℝ) (f : ℝ → ℝ)
    (hmin : ∀ g : ℝ → ℝ, riskBlind N S f ≤ riskBlind N S g) {p₁ p₂ : P}
    (hS : S p₁ ≠ S p₂) :
    f (S p₁) ≠ f (S p₂) := by
  rw [blind_minimiser_eq N S f hmin p₁, blind_minimiser_eq N S f hmin p₂]
  intro h
  exact hS (by linarith)

/-! ## 2. The blind risk floor is positive when the condition matters -/

/-- A non-constant condition response has positive centred-sum-of-squares. -/
theorem sum_sq_sub_mean_pos (N : C → ℝ) (hN : ∃ c₁ c₂ : C, N c₁ ≠ N c₂) :
    0 < ∑ c, (N c - meanS N) ^ 2 := by
  obtain ⟨c₁, c₂, hne⟩ := hN
  by_cases h1 : N c₁ = meanS N
  · have h2 : N c₂ ≠ meanS N := by
      intro hc
      exact hne (h1.trans hc.symm)
    exact Finset.sum_pos' (fun c _ => sq_nonneg (N c - meanS N))
      ⟨c₂, Finset.mem_univ c₂, sq_pos_of_ne_zero (sub_ne_zero.mpr h2)⟩
  · exact Finset.sum_pos' (fun c _ => sq_nonneg (N c - meanS N))
      ⟨c₁, Finset.mem_univ c₁, sq_pos_of_ne_zero (sub_ne_zero.mpr h1)⟩

/-- **Every blind predictor pays the condition variance.**  No blind predictor can
drive pair-training risk to zero when the condition response actually varies.  A low
observed blind risk therefore certifies something about the *data* (the condition barely
matters), not about the model. -/
theorem blind_risk_pos (N : C → ℝ) (S : P → ℝ) (g : ℝ → ℝ)
    (hN : ∃ c₁ c₂ : C, N c₁ ≠ N c₂) :
    0 < riskBlind N S g := by
  have hcardP : (0 : ℝ) < Fintype.card P := by
    have : 0 < Fintype.card P := Fintype.card_pos
    exact_mod_cast this
  have hvar := sum_sq_sub_mean_pos N hN
  have hnn : 0 ≤ ∑ p, (g (S p) - (S p + meanS N)) ^ 2 :=
    Finset.sum_nonneg (fun p _ => sq_nonneg _)
  rw [riskBlind_decomp]
  have hc : (0 : ℝ) ≤ (Fintype.card C : ℝ)
      * (∑ p, (g (S p) - (S p + meanS N)) ^ 2) :=
    mul_nonneg (by positivity) hnn
  nlinarith [mul_pos hcardP hvar]

/-! ## 3. The conditioned predictor can reach zero risk — given a sufficient token -/

/-- Risk of a conditioned predictor `f` receiving the specimen component and a token
`tok c` describing the target condition. -/
noncomputable def riskCond (N : C → ℝ) (S : P → ℝ) (tok : C → ℝ) (f : ℝ → ℝ → ℝ) : ℝ :=
  ∑ p, ∑ c, (f (S p) (tok c) - (N c + S p)) ^ 2

/-- **Sufficiency of a condition token.**  The token `tok` is sufficient for the
condition response `N` when `N` factorises through `tok`: there is a decoder `φ`
reading the response off the token alone.  Equivalently (with classical choice)
`tok` separates at least as much as `N`: `tok c₁ = tok c₂ → N c₁ = N c₂`.
Sufficiency is a property to be *measured* on held-out conditions (can the response
be decoded from the token?), never an architectural given. -/
def TokenSufficient (tok : C → ℝ) (N : C → ℝ) : Prop :=
  ∃ φ : ℝ → ℝ, ∀ c, φ (tok c) = N c

/-- **Zero risk is achievable with a sufficient token.**  Under sufficiency,
`f(s,t) = s + φ(t)` predicts perfectly.  Sufficiency is the exact property a
spectral signature `c_B` would need, and it must be measured, not assumed. -/
theorem conditioned_zero_risk (N : C → ℝ) (S : P → ℝ) (tok : C → ℝ)
    (hsuf : TokenSufficient tok N) :
    ∃ f : ℝ → ℝ → ℝ, riskCond N S tok f = 0 := by
  obtain ⟨φ, hφ⟩ := hsuf
  refine ⟨fun s t => s + φ t, ?_⟩
  unfold riskCond
  apply Finset.sum_eq_zero
  intro p _
  apply Finset.sum_eq_zero
  intro c _
  show (S p + φ (tok c) - (N c + S p)) ^ 2 = 0
  rw [hφ c]
  have hz : S p + N c - (N c + S p) = 0 := by ring
  rw [hz]
  norm_num

/-! ## 4. Zero conditioned risk does not identify a condition-invariant encoder -/

/-- Risk for a general pair encoder `E` (latent `ℝ × ℝ`) with a conditioned predictor. -/
noncomputable def riskEncCond (N : C → ℝ) (S : P → ℝ) (tok : C → ℝ)
    (E : C → P → ℝ × ℝ) (F : (ℝ × ℝ) → ℝ → ℝ) : ℝ :=
  ∑ c, ∑ p, (F (E c p) (tok c) - (N c + S p)) ^ 2

/-- **Non-identifiability counterexample.**  With a sufficient token, both a
condition-invariant encoder (second component constantly 0) and a
condition-retaining encoder (second component `N c`) admit predictors with exactly
zero risk.  Conditioned pair training therefore *cannot by itself* distinguish an
encoder that throws the condition away from one that keeps it whole — yet only the
first kind survives evaluation, where the predictor (and with it the token) is
discarded.  Any claim of encoder invariance under conditioned training needs an
additional encoder-side term; this theorem is the proof that the term is logically
required, not merely helpful. -/
theorem conditioned_optimum_does_not_imply_invariance
    (N : C → ℝ) (S : P → ℝ) (tok : C → ℝ) (p₀ : P)
    (hsuf : TokenSufficient tok N) (hN : ∃ c₁ c₂ : C, N c₁ ≠ N c₂) :
    ∃ E₁ E₂ : C → P → ℝ × ℝ, ∃ F₁ F₂ : (ℝ × ℝ) → ℝ → ℝ,
      riskEncCond N S tok E₁ F₁ = 0
        ∧ riskEncCond N S tok E₂ F₂ = 0
        ∧ (∀ c₁ c₂ p, (E₁ c₁ p).2 = (E₁ c₂ p).2)
        ∧ ¬ (∀ c₁ c₂ p, (E₂ c₁ p).2 = (E₂ c₂ p).2) := by
  obtain ⟨c₁, c₂, hne⟩ := hN
  obtain ⟨φ, hφ⟩ := hsuf
  refine ⟨fun _ p => (S p, 0), fun c p => (S p, N c),
    fun z t => z.1 + φ t, fun z t => z.1 + φ t, ?_, ?_, ?_, ?_⟩
  · unfold riskEncCond
    apply Finset.sum_eq_zero
    intro c _
    apply Finset.sum_eq_zero
    intro p _
    show (S p + φ (tok c) - (N c + S p)) ^ 2 = 0
    rw [hφ c]
    have hz : S p + N c - (N c + S p) = 0 := by ring
    rw [hz]
    norm_num
  · unfold riskEncCond
    apply Finset.sum_eq_zero
    intro c _
    apply Finset.sum_eq_zero
    intro p _
    show (S p + φ (tok c) - (N c + S p)) ^ 2 = 0
    rw [hφ c]
    have hz : S p + N c - (N c + S p) = 0 := by ring
    rw [hz]
    norm_num
  · intro c₁ c₂ p
    rfl
  · push_neg
    exact ⟨c₁, c₂, p₀, hne⟩

/-! ## 5. Staged pair training: the blind minimiser on a restricted target set -/

/-- Mean of the condition response over a finset `B` of target conditions. -/
noncomputable def meanOn (B : Finset C) (N : C → ℝ) : ℝ :=
  (∑ c ∈ B, N c) / (B.card : ℝ)

theorem sum_sub_meanOn {B : Finset C} (hB : B.Nonempty) (N : C → ℝ) :
    ∑ c ∈ B, (N c - meanOn B N) = 0 := by
  have hcard : (B.card : ℝ) ≠ 0 := by
    exact_mod_cast (Finset.card_pos.mpr hB).ne'
  unfold meanOn
  rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul]
  field_simp
  ring

/-- Completion of the square over a finset of target conditions. -/
theorem inner_decompOn {B : Finset C} (hB : B.Nonempty) (N : C → ℝ) (t : ℝ) :
    ∑ c ∈ B, (t - N c) ^ 2
      = (∑ c ∈ B, (N c - meanOn B N) ^ 2)
        + (B.card : ℝ) * (t - meanOn B N) ^ 2 := by
  have hzero := sum_sub_meanOn hB N
  have hexp : ∀ c ∈ B, (t - N c) ^ 2
      = ((t - meanOn B N) ^ 2 - (2 * (t - meanOn B N)) * (N c - meanOn B N))
        + (N c - meanOn B N) ^ 2 := by
    intro c _
    ring
  rw [Finset.sum_congr rfl hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  have hcross : ∑ c ∈ B, (2 * (t - meanOn B N)) * (N c - meanOn B N) = 0 := by
    rw [← Finset.mul_sum, hzero, mul_zero]
  have hconst : ∑ _c ∈ B, (t - meanOn B N) ^ 2
      = (B.card : ℝ) * (t - meanOn B N) ^ 2 := by
    rw [Finset.sum_const, nsmul_eq_mul]
  rw [hcross, hconst]
  ring

/-- Blind-predictor risk when the target condition ranges over a finset `B`
(for staged training: the conditions reachable within the current stage). -/
noncomputable def riskBlindOn (B : Finset C) (N : C → ℝ) (S : P → ℝ) (g : ℝ → ℝ) : ℝ :=
  ∑ p, ∑ c ∈ B, (g (S p) - (N c + S p)) ^ 2

theorem riskBlindOn_decomp {B : Finset C} (hB : B.Nonempty) (N : C → ℝ) (S : P → ℝ)
    (g : ℝ → ℝ) :
    riskBlindOn B N S g
      = (Fintype.card P : ℝ) * (∑ c ∈ B, (N c - meanOn B N) ^ 2)
        + (B.card : ℝ) * (∑ p, (g (S p) - (S p + meanOn B N)) ^ 2) := by
  unfold riskBlindOn
  have hterm : ∀ p, (∑ c ∈ B, (g (S p) - (N c + S p)) ^ 2)
      = (∑ c ∈ B, (N c - meanOn B N) ^ 2)
        + (B.card : ℝ) * (g (S p) - (S p + meanOn B N)) ^ 2 := by
    intro p
    have hrew : (∑ c ∈ B, (g (S p) - (N c + S p)) ^ 2)
        = ∑ c ∈ B, ((g (S p) - S p) - N c) ^ 2 := by
      apply Finset.sum_congr rfl
      intro c _
      ring_nf
    rw [hrew, inner_decompOn hB N (g (S p) - S p)]
    ring
  rw [Finset.sum_congr rfl (fun p _ => hterm p), Finset.sum_add_distrib,
    ← Finset.mul_sum, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-- **The blind minimiser on a staged target set is `S + mean over the stage`.**
Restricting pairs to a stage (e.g. Hamming distance ≤ k from the source) moves
the optimum to the stage mean of the condition response. -/
theorem blindOn_minimiser_eq {B : Finset C} (hB : B.Nonempty) (N : C → ℝ) (S : P → ℝ)
    (f : ℝ → ℝ) (hmin : ∀ g : ℝ → ℝ, riskBlindOn B N S f ≤ riskBlindOn B N S g) (p : P) :
    f (S p) = S p + meanOn B N := by
  have hcardP : (0 : ℝ) < Fintype.card P := by
    have : 0 < Fintype.card P := Fintype.card_pos
    exact_mod_cast this
  have hcardB : (0 : ℝ) < B.card := by
    have : 0 < B.card := Finset.card_pos.mpr hB
    exact_mod_cast this
  have hbase : riskBlindOn B N S (fun s => s + meanOn B N)
      = (Fintype.card P : ℝ) * (∑ c ∈ B, (N c - meanOn B N) ^ 2) := by
    rw [riskBlindOn_decomp hB]
    simp
  have hle := hmin (fun s => s + meanOn B N)
  rw [hbase, riskBlindOn_decomp hB] at hle
  have hnn : 0 ≤ ∑ p, (f (S p) - (S p + meanOn B N)) ^ 2 :=
    Finset.sum_nonneg (fun p _ => sq_nonneg _)
  have hzero : ∑ p, (f (S p) - (S p + meanOn B N)) ^ 2 = 0 := by nlinarith
  have hterm : (f (S p) - (S p + meanOn B N)) ^ 2
      ≤ ∑ p', (f (S p') - (S p' + meanOn B N)) ^ 2 :=
    Finset.single_le_sum (f := fun p' => (f (S p') - (S p' + meanOn B N)) ^ 2)
      (fun p' _ => sq_nonneg _) (Finset.mem_univ p)
  have hsq : (f (S p) - (S p + meanOn B N)) ^ 2 = 0 := by nlinarith
  have := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq)
  linarith

/-- **Stage drift, quantified.**  When training moves from one stage's target set
`B₁` to a larger one `B₂`, the blind optimum moves by exactly the difference of
the stage means — a constant shift of the optimal predictor, while the specimen
component is untouched.  Sequential staged training therefore tracks a drifting
optimum whose drift is measurable from the condition responses alone; cumulative
replay (training on `B₂` after `B₁` with the smaller set retained) makes the
final optimum the full-set mean, at the price of the larger stage's risk floor
throughout. -/
theorem blindOn_minimiser_drift {B₁ B₂ : Finset C} (h₁ : B₁.Nonempty) (h₂ : B₂.Nonempty)
    (N : C → ℝ) (S : P → ℝ) (f₁ f₂ : ℝ → ℝ)
    (hmin₁ : ∀ g : ℝ → ℝ, riskBlindOn B₁ N S f₁ ≤ riskBlindOn B₁ N S g)
    (hmin₂ : ∀ g : ℝ → ℝ, riskBlindOn B₂ N S f₂ ≤ riskBlindOn B₂ N S g) (p : P) :
    f₂ (S p) - f₁ (S p) = meanOn B₂ N - meanOn B₁ N := by
  rw [blindOn_minimiser_eq h₂ N S f₂ hmin₂ p, blindOn_minimiser_eq h₁ N S f₁ hmin₁ p]
  ring

end PECT
