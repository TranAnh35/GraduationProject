/-
# Foundation: one fundamental equation, one variational problem, one composed pipeline

This module is the entry point of the formalisation. Everything else is either

* a concrete instance of the operators defined here (the `L1` specification modules:
  `DataProcessing`, `BlockContracts`, `OperatorSpecs`, `OptimizerSpecs`, `PipelineSpec`,
  `WedgeBank`), or
* an analysis of one consequence of the fundamental problem (`Objective`,
  `PredictorClasses`, `Identifiability`, `SpatialContrast`, `Geometry`, `Ranking`), or
* a metric-level fact about downstream readouts (`Downstream`).

## The fundamental equation

At one probe, the measurement is modelled as

    obs(c, p) = N(c) + S(p) + I(c, p),        |I(c, p)| <= eps

where `c` is the condition (sensor × waveform × lift-off), `p` the specimen, `N` the
condition response, `S` the specimen response carrying the label, and `I` the
condition×specimen interaction. This is the single equation the whole development
reasons from. Its empirical status (eps measured at defect-probe level, currently
*not* small across waveform changes) is ledgered in `proofs/PREMISES.md` (P1); every
theorem below that assumes `BoundedInteraction` inherits that status.

## The fundamental problem

JEPA training is the variational problem of predicting the target-side latent of
scan B from the context latent of scan A. At the scalar reduction used throughout
(`PredictorClasses`), the feasible predictor classes are blind (no target condition),
conditioned (a condition token is given) and factorised (a blind core predictor plus a
separate observation head). Section 3 characterises the optimum of the blind problem
and the non-identifiability of the conditioned problem; the training dynamics on the
curvature spectrum of this problem are in `OptimizationDynamics`, and the optimizer
recurrences that move along it are in `OptimizerSpecs`.

## The composed pipeline

The implemented system is one composition

    run = readout ∘ encode ∘ tokenize ∘ load

(`Pipeline` below). Section 2 proves the composition laws that govern *any* such
chain — separation can only be lost downstream, never created — and what adding an
anchor module to the tokenizer does to separability. Section 4 instantiates this for
the implemented z-score tokenizer: anchors restore exactly the level/scale information
the z-score provably erases. Changing a module, inserting a new one, or reordering
stages is, formally, replacing one factor of the composition; the laws in section 2
say precisely which properties survive such a replacement and which must be re-proved.
-/
import Proofs.PredictorClasses
import Proofs.BlockContracts
import Proofs.OptimizationDynamics

namespace PECT

open Finset

variable {C P ι : Type*} [Fintype C] [Fintype P] [Nonempty C] [Nonempty P]

/-! ## 1. The fundamental equation and its immediate consequences -/

/-- The fundamental observation model at one probe: condition response plus specimen
response plus a bounded interaction. The physics enters only through `N`, `S`, `I`;
nothing here asserts the interaction is small — that is `BoundedInteraction`, an
empirical hypothesis ledgered in `PREMISES.md` (P1). -/
noncomputable def fundObs (N : C → ι → ℝ) (S : P → ι → ℝ) (I : C → P → ι → ℝ)
    (c : C) (p : P) (i : ι) : ℝ :=
  N c i + S p i + I c p i

/-- The interaction is uniformly bounded by `eps` at this probe. -/
def BoundedInteraction (I : C → P → ι → ℝ) (eps : ℝ) : Prop :=
  ∀ c p i, |I c p i| ≤ eps

/-- **Specimen differences are recovered up to the interaction.** At fixed condition,
the observed specimen difference differs from the true specimen difference by the
difference of two interactions, hence by at most `2 * eps`. This is the quantitative
form of every "residual separates specimens" claim downstream: it is exactly as good
as `eps` is small, and with the measured defect-level `eps` (same order as the signal
across waveform changes) it certifies nothing across waveforms. -/
theorem obs_specimen_diff_close (N : C → ι → ℝ) (S : P → ι → ℝ) (I : C → P → ι → ℝ)
    {eps : ℝ} (hI : BoundedInteraction I eps) (c : C) (p₁ p₂ : P) (i : ι) :
    |(fundObs N S I c p₁ i - fundObs N S I c p₂ i) - (S p₁ i - S p₂ i)| ≤ 2 * eps := by
  have h1 := hI c p₁ i
  have h2 := hI c p₂ i
  have heq : (fundObs N S I c p₁ i - fundObs N S I c p₂ i) - (S p₁ i - S p₂ i)
      = I c p₁ i - I c p₂ i := by
    unfold fundObs
    ring
  rw [heq]
  calc |I c p₁ i - I c p₂ i| ≤ |I c p₁ i| + |I c p₂ i| := abs_sub _ _
    _ ≤ eps + eps := add_le_add h1 h2
    _ = 2 * eps := by ring

/-- **Factorial mean decomposition.** Averaging the observation over all conditions
isolates the specimen component plus the mean condition response plus the mean
interaction. With `eps` small this is the identification formula of the factorial
design; its exact form (including the interaction mean) is what `Identifiability`
 builds on. -/
theorem factorial_mean_decomp (N : C → ι → ℝ) (S : P → ι → ℝ) (I : C → P → ι → ℝ)
    (p : P) (i : ι) :
    (∑ c, fundObs N S I c p i) / (Fintype.card C : ℝ)
      = S p i + meanS (fun c => N c i) + meanS (fun c => I c p i) := by
  have hC : (Fintype.card C : ℝ) ≠ 0 := by
    exact_mod_cast (Fintype.card_pos (α := C)).ne'
  unfold fundObs meanS
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, add_div, add_div]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp
  ring

/-- The interaction mean is itself bounded by `eps`: averaging over conditions does
not amplify the interaction. -/
theorem mean_interaction_le (I : C → P → ι → ℝ) {eps : ℝ} (heps : 0 ≤ eps)
    (hI : BoundedInteraction I eps) (p : P) (i : ι) :
    |meanS (fun c => I c p i)| ≤ eps := by
  have hC : (0 : ℝ) < Fintype.card C := by exact_mod_cast Fintype.card_pos
  unfold meanS
  rw [abs_div, abs_of_pos hC]
  rw [div_le_iff₀ hC]
  calc |∑ c, I c p i| ≤ ∑ c, |I c p i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _c : C, eps := Finset.sum_le_sum (fun c _ => hI c p i)
    _ = eps * (Fintype.card C : ℝ) := by
        rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_comm]

/-! ## 2. The composed pipeline: separation laws for any chain of stages -/

/-- The implemented system as one composition: load/tokenize, encode, readout. A
module replacement or insertion is a change of one factor; the theorems below state
which properties are inherited by the composition. -/
structure Pipeline (Raw Tok Lat Out : Type*) where
  tokenize : Raw → Tok
  encode : Tok → Lat
  readout : Lat → Out

/-- The end-to-end map of the pipeline. -/
def Pipeline.run {Raw Tok Lat Out : Type*} (p : Pipeline Raw Tok Lat Out) (x : Raw) : Out :=
  p.readout (p.encode (p.tokenize x))

/-- **Downstream separation requires tokenizer separation.** If the final readout
separates two inputs, every upstream stage must already separate them. Contrapositive:
whatever the tokenizer identifies, no encoder, predictor or readout added afterwards
can ever tell apart — adding modules downstream of a bottleneck cannot recover
information the bottleneck erased. -/
theorem Pipeline.run_separation_requires_tokenizer {Raw Tok Lat Out : Type*}
    (p : Pipeline Raw Tok Lat Out) {x y : Raw} (h : p.run x ≠ p.run y) :
    p.tokenize x ≠ p.tokenize y := by
  intro ht
  apply h
  unfold Pipeline.run
  rw [ht]

/-- **Encoder separation requires tokenizer separation** (same law, one stage up):
an encoder-side diagnostic (linear probe, Mahalanobis, alignment score computed on
latents) can onlycertify specimen information that survived tokenization. -/
theorem Pipeline.encode_separation_requires_tokenizer {Raw Tok Lat Out : Type*}
    (p : Pipeline Raw Tok Lat Out) {x y : Raw}
    (h : p.encode (p.tokenize x) ≠ p.encode (p.tokenize y)) :
    p.tokenize x ≠ p.tokenize y := by
  intro ht
  apply h
  rw [ht]

/-- **Augmenting a tokenizer with an anchor strictly enlarges its separation.**
Replacing `T` by the paired token `(T x, A x)` separates every pair `T` separated,
plus every pair the anchor `A` separates. This is the formal content of "add an
anchor feature": its benefit is exactly the pairs the anchor distinguishes, and it
cannot hurt separability. -/
theorem augTok_ne_of_anchor_ne {α β γ : Type*} (T : α → β) (A : α → γ)
    {x y : α} (h : A x ≠ A y) : (T x, A x) ≠ (T y, A y) := by
  intro ht
  exact h (congrArg Prod.snd ht)

/-- **Separation by the augmented token comes from one of its parts.** Any pair the
augmented tokenizer separates is separated by the base token or by the anchor — so a
downstream gain after adding an anchor is attributable to exactly one of the two, and
ablating the anchor must remove precisely the anchor-separated pairs. -/
theorem augTok_ne_imp {α β γ : Type*} (T : α → β) (A : α → γ) {x y : α}
    (h : (T x, A x) ≠ (T y, A y)) : T x ≠ T y ∨ A x ≠ A y := by
  by_contra hcon
  push_neg at hcon
  exact h (Prod.ext hcon.1 hcon.2)

/-! ## 3. The fundamental variational problem: blind domain, conditioned non-identifiability -/

/-- **The blind problem, solved in closed form.** The predictor `g₀(s) = s + mean N`
is a global minimiser of the blind risk, its value is exactly the condition-variance
floor `|P| · ∑ (N c − mean N)²`, and that floor is positive iff the condition response
varies. This is the optimisation domain of blind JEPA training at the scalar
reduction: the best achievable risk and the predictor achieving it, in one statement.
(`blind_minimiser_eq` in `PredictorClasses` says every minimiser has this form on the
range of `S`; here existence is constructive.) -/
theorem blind_domain_characterization {C P : Type*} [Fintype C] [Fintype P]
    [Nonempty C] [Nonempty P] (N : C → ℝ) (S : P → ℝ) :
    (∀ g : ℝ → ℝ, riskBlind N S (fun s => s + meanS N) ≤ riskBlind N S g)
      ∧ riskBlind N S (fun s => s + meanS N)
        = (Fintype.card P : ℝ) * (∑ c, (N c - meanS N) ^ 2)
      ∧ ((∃ c₁ c₂ : C, N c₁ ≠ N c₂) → 0 < riskBlind N S (fun s => s + meanS N)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro g
    have h0 : riskBlind N S (fun s => s + meanS N)
        = (Fintype.card P : ℝ) * (∑ c, (N c - meanS N) ^ 2) := by
      rw [riskBlind_decomp]
      simp
    rw [h0, riskBlind_decomp]
    have hnn : 0 ≤ ∑ p, (g (S p) - (S p + meanS N)) ^ 2 :=
      Finset.sum_nonneg (fun p _ => sq_nonneg _)
    have hc : (0 : ℝ) ≤ (Fintype.card C : ℝ)
        * (∑ p, (g (S p) - (S p + meanS N)) ^ 2) :=
      mul_nonneg (by positivity) hnn
    linarith
  · rw [riskBlind_decomp]
    simp
  · intro hN
    exact blind_risk_pos N S (fun s => s + meanS N) hN

/-- **The conditioned problem does not identify its encoder.** Given a sufficient
condition token, zero risk is attained both by a condition-invariant encoder and by a
condition-retaining encoder. Hence the conditioned variational problem's solution set
contains encoders of both kinds, and minimising conditioned risk alone cannot select
between them — an encoder-side term is a logical requirement of the problem, not a
regularisation choice. Formal statement is
`conditioned_optimum_does_not_imply_invariance`; this is the same fact packaged as the
solution-set description used to compare architectures. -/
theorem conditioned_solution_set_not_identified {C P : Type*} [Fintype C] [Fintype P]
    [Nonempty C] [Nonempty P] (N : C → ℝ) (S : P → ℝ) (tok : C → ℝ) (p₀ : P)
    (hsuf : TokenSufficient tok N) (hN : ∃ c₁ c₂ : C, N c₁ ≠ N c₂) :
    ∃ E₁ E₂ : C → P → ℝ × ℝ, ∃ F₁ F₂ : (ℝ × ℝ) → ℝ → ℝ,
      riskEncCond N S tok E₁ F₁ = 0
        ∧ riskEncCond N S tok E₂ F₂ = 0
        ∧ (∀ c₁ c₂ p, (E₁ c₁ p).2 = (E₁ c₂ p).2)
        ∧ ¬ (∀ c₁ c₂ p, (E₂ c₁ p).2 = (E₂ c₂ p).2) :=
  conditioned_optimum_does_not_imply_invariance N S tok p₀ hsuf hN

/-! ## 4. The implemented tokenizer as an instance: anchors restore separability -/

/-- The z-score token augmented with its mean and standard deviation as anchors —
the shape of the implemented tokenizer's time branch (shape + retained summaries). -/
noncomputable def zToken {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ) : ι → ℝ × ℝ × ℝ :=
  fun i => (zscore x i, popMean x, popStd x)

/-- **The augmented token is injective where the bare z-score is not.** If the mean
and std are retained and the std is nonzero, the augmented token determines the whole
waveform (`recover_of_zscore`), while the bare z-score provably identifies distinct
probes (`zscore_amplitude_lost`). Adding the anchor module changes the tokenizer's
separation exactly as `augTok_ne_of_anchor_ne` predicts. -/
theorem zToken_determines_waveform {ι : Type*} [Fintype ι] [Nonempty ι]
    (x y : ι → ℝ) (hstd : popStd y ≠ 0) (h : zToken x = zToken y) : x = y := by
  funext i
  have hi := congrFun h i
  have hz : zscore x i = zscore y i := congrArg Prod.fst hi
  have hm : popMean x = popMean y := congrArg (fun t => t.2.1) hi
  have hs : popStd x = popStd y := congrArg (fun t => t.2.2) hi
  calc x i = popMean x + popStd x * zscore x i := (recover_of_zscore x (by
          rw [hs]; exact hstd) i).symm
    _ = popMean y + popStd y * zscore y i := by rw [hm, hs, hz]
    _ = y i := recover_of_zscore y hstd i

/-! ## 5. Optimisation reach: a component the loss does not curve toward is never learned -/

/-- **Zero-curvature components are unreachable.** On the diagonal-quadratic
surrogate of the fundamental problem, if a component has `eta * lambda_i = 0`
(no curvature, or no step size), gradient descent leaves its error exactly at its
initial value forever. Corollary for architecture changes: adding a module or a loss
term only helps the components it actually curves the objective toward; components
outside every loss term's curvature keep their initial (random-initialisation) error
no matter how long training runs. -/
theorem zero_curvature_never_learns {ι : Type*} [Fintype ι]
    (eta : ℝ) (lam target theta0 : ι → ℝ) (i : ι) (h : eta * lam i = 0) (t : ℕ) :
    gdIterate eta lam target theta0 t i - target i = theta0 i - target i := by
  rw [gd_error_iterate]
  have : (1 - 2 * eta * lam i) = 1 := by
    have h2 : eta * lam i = 0 := h
    linarith
  rw [this]
  simp

end PECT
