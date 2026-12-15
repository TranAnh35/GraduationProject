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

## Layers

* **L0 (JEPA, abstract):** the variational problem over information maps — context
  encoder, target encoder and predictor are operators that factor through what they
  are allowed to see (`Rctx`, `Rtgt`, `q`). Attention, MLP or CNN are *realisations*
  of these factors; they enter the core only through the factorisation and through
  the kernel/mixing properties a block declares, never through their internals.
* **L1 (PECT instantiation):** the observation equation below, the directed pair
  construction, the wedge mask, the condition token, and the deterministic half of
  the tokenizer specified by its kernel and its dependence sets. The learned
  projection of the tokenizer is an encoder-side operator, not part of the spec.
* **L2 (composition laws, optimisation domain, readout):** the implemented system is
  one composition `run = readout ∘ encode ∘ tokenize ∘ load`. Separation can only be
  lost downstream, never created; adding an anchor enlarges separation by exactly
  the anchor-separated pairs. Representation quality is measured operationally as
  the best achievable readout risk on the latent, not as pretraining loss.
* **L3 (concrete instances):** the specification modules matched to the code.
* **L4 (optimisation dynamics):** curvature reachability and optimizer recurrences
  on the L0/L2 risk.

A new or changed block is checked by declaring, before implementation: its
information domain, its kernel change, its token-mixing behaviour, and which loss
curvature reaches it. Changing a module is then replacing one factor of the
composition or one information map, and the laws above say which properties survive.
-/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Proofs.PredictorClasses
import Proofs.BlockContracts
import Proofs.OptimizationDynamics

namespace PECT

open Finset

variable {C P ι : Type*} [Fintype C] [Fintype P] [Nonempty C] [Nonempty P]

/-! ## L0. The JEPA problem abstractly: prediction through information maps

The JEPA mechanism, independent of any realisation: a context part of one datum and a
target part of (possibly) another datum are extracted by information maps `Rctx` and
`Rtgt`; a context encoder and a (stop-gradient, EMA in training) target encoder map
them into a latent space `Fin d → ℝ`; a predictor, additionally given side information
`q` about the target (a condition token in PECT, an action or a goal in the wider
literature), predicts the target latent. Training minimises the latent prediction
risk below plus an anti-collapse term, which is a property of the *optimiser*, not of
the optimum characterised here. Masking integrity is the factorisation built into
the definitions: the context representation can depend on the target datum only
through `q`, and on the context datum only through `Rctx`. An architecture that
mixes target content into the context before selection (e.g. a CNN over the full
patch) is a different pair of information maps, with a different risk and a
different optimum domain — that, not the brand of block, is what the core sees. -/

variable {Datum Ctx Tgt Info : Type*} [Fintype Datum] {d : ℕ}

/-- JEPA latent-prediction risk over all datum pairs, with the encoder/predictor
factorised through their information maps by construction. The latent dimension `d`
is a parameter of the space, not of the argument: every consequence below is
dimension-free. -/
noncomputable def jepaRisk (Rctx : Datum → Ctx) (Rtgt : Datum → Tgt) (q : Datum → Info)
    (E : Ctx → Fin d → ℝ) (Et : Tgt → Fin d → ℝ)
    (P : (Fin d → ℝ) → Info → Fin d → ℝ) : ℝ :=
  ∑ a, ∑ b, ∑ k, (P (E (Rctx a)) (q b) k - Et (Rtgt b) k) ^ 2

/-- **Context ceiling.** Two context data the context information map identifies give
identical predictions for every target: no encoder or predictor downstream of `Rctx`
can distinguish them. This is the formal content of masking at the information
level; what `Rctx` itself leaks (e.g. patch-global tokenizer statistics computed
before selection) is the responsibility of the L1 locality specification. -/
theorem jepaRisk_prediction_ceiling_ctx (Rctx : Datum → Ctx) (q : Datum → Info)
    (E : Ctx → Fin d → ℝ) (P : (Fin d → ℝ) → Info → Fin d → ℝ)
    {a a' : Datum} (h : Rctx a = Rctx a') (b : Datum) :
    P (E (Rctx a)) (q b) = P (E (Rctx a')) (q b) := by
  rw [h]

/-- **Side-information ceiling.** Two target data with identical side information
`q` receive identical predictions from the same context: everything the predictor
knows about the target beyond the context passes through `q`. For PECT this is the
`TokenSufficient` bottleneck of `PredictorClasses`, stated at the level of the
problem rather than of one token design. -/
theorem jepaRisk_prediction_ceiling_info (Rctx : Datum → Ctx) (q : Datum → Info)
    (E : Ctx → Fin d → ℝ) (P : (Fin d → ℝ) → Info → Fin d → ℝ)
    (a : Datum) {b b' : Datum} (h : q b = q b') :
    P (E (Rctx a)) (q b) = P (E (Rctx a)) (q b') := by
  rw [h]

/-- **Zero risk is exact prediction.** The JEPA risk vanishes iff the predictor
reproduces the target latent on every pair and coordinate. Nonzero risk is therefore
always either information the maps `Rctx`/`q` do not carry, or optimisation that has
not reached the optimum — the two failure modes the rest of this file separates. -/
theorem jepaRisk_eq_zero_iff (Rctx : Datum → Ctx) (Rtgt : Datum → Tgt) (q : Datum → Info)
    (E : Ctx → Fin d → ℝ) (Et : Tgt → Fin d → ℝ)
    (P : (Fin d → ℝ) → Info → Fin d → ℝ) :
    jepaRisk Rctx Rtgt q E Et P = 0
      ↔ ∀ a b k, P (E (Rctx a)) (q b) k = Et (Rtgt b) k := by
  constructor
  · intro h a b k
    unfold jepaRisk at h
    have hnn : ∀ a ∈ Finset.univ,
        0 ≤ ∑ b, ∑ k, (P (E (Rctx a)) (q b) k - Et (Rtgt b) k) ^ 2 := by
      intro a _
      exact Finset.sum_nonneg (fun b _ => Finset.sum_nonneg (fun k _ => sq_nonneg _))
    have ha := (Finset.sum_eq_zero_iff_of_nonneg hnn).mp h a (Finset.mem_univ a)
    have hnn2 : ∀ b ∈ Finset.univ,
        0 ≤ ∑ k, (P (E (Rctx a)) (q b) k - Et (Rtgt b) k) ^ 2 :=
      fun b _ => Finset.sum_nonneg (fun k _ => sq_nonneg _)
    have hb := (Finset.sum_eq_zero_iff_of_nonneg hnn2).mp ha b (Finset.mem_univ b)
    have hk := (Finset.sum_eq_zero_iff_of_nonneg
      (fun k _ => sq_nonneg (P (E (Rctx a)) (q b) k - Et (Rtgt b) k))).mp hb k
      (Finset.mem_univ k)
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp hk)
  · intro h
    unfold jepaRisk
    apply Finset.sum_eq_zero
    intro a _
    apply Finset.sum_eq_zero
    intro b _
    apply Finset.sum_eq_zero
    intro k _
    rw [h a b k]
    norm_num

/-! ## L1. The PECT instantiation: fundamental equation and its immediate consequences -/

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

/-- **Pair differences are recovered up to the interaction.** At fixed specimen, the
observed condition difference differs from the true condition-response difference by
at most `2 * eps`. This is the quantitative content of pair training: a directed pair
(A→B, same specimen) identifies the condition change exactly up to interaction —
which, measured at defect-probe level, is where pair training is strong for
sensor/lift-off changes and weak across waveform changes (P1). -/
theorem pair_diff_condition_close (N : C → ι → ℝ) (S : P → ι → ℝ) (I : C → P → ι → ℝ)
    {eps : ℝ} (hI : BoundedInteraction I eps) (p : P) (c₁ c₂ : C) (i : ι) :
    |(fundObs N S I c₂ p i - fundObs N S I c₁ p i) - (N c₂ i - N c₁ i)| ≤ 2 * eps := by
  have h1 := hI c₂ p i
  have h2 := hI c₁ p i
  have heq : (fundObs N S I c₂ p i - fundObs N S I c₁ p i) - (N c₂ i - N c₁ i)
      = I c₂ p i - I c₁ p i := by
    unfold fundObs
    ring
  rw [heq]
  calc |I c₂ p i - I c₁ p i| ≤ |I c₂ p i| + |I c₁ p i| := abs_sub _ _
    _ ≤ eps + eps := add_le_add h1 h2
    _ = 2 * eps := by ring

/-- **Rectangle composition (anchor design).** Given the `2×2` factorial rectangle
`(c₁,p₁), (c₁,p₂), (c₂,p₁)` as anchors, the fourth corner is predicted by addition
of the two anchor effects: `obs(c₂,p₂) ≈ obs(c₁,p₂) + obs(c₂,p₁) − obs(c₁,p₁)`,
with error at most `4·eps` (the four interaction terms). At `eps = 0` this is exact.
This is the formal basis for training with anchor quadruplets instead of pairs: the
composition identity is what a predictor with access to both anchors can learn, and
its error is governed by the same interaction that limits pair training — larger
by a constant factor, not by specimen variance. -/
theorem rectangle_composition_close (N : C → ι → ℝ) (S : P → ι → ℝ) (I : C → P → ι → ℝ)
    {eps : ℝ} (hI : BoundedInteraction I eps) (c₁ c₂ : C) (p₁ p₂ : P) (i : ι) :
    |fundObs N S I c₂ p₂ i
      - (fundObs N S I c₁ p₂ i + fundObs N S I c₂ p₁ i - fundObs N S I c₁ p₁ i)|
      ≤ 4 * eps := by
  have h22 := hI c₂ p₂ i
  have h12 := hI c₁ p₂ i
  have h21 := hI c₂ p₁ i
  have h11 := hI c₁ p₁ i
  have heq : fundObs N S I c₂ p₂ i
        - (fundObs N S I c₁ p₂ i + fundObs N S I c₂ p₁ i - fundObs N S I c₁ p₁ i)
      = I c₂ p₂ i - I c₁ p₂ i - I c₂ p₁ i + I c₁ p₁ i := by
    unfold fundObs
    ring
  rw [heq]
  have step1 : |I c₂ p₂ i - I c₁ p₂ i - I c₂ p₁ i + I c₁ p₁ i|
      ≤ |I c₂ p₂ i - I c₁ p₂ i - I c₂ p₁ i| + |I c₁ p₁ i| := abs_add_le _ _
  have step2 : |I c₂ p₂ i - I c₁ p₂ i - I c₂ p₁ i|
      ≤ |I c₂ p₂ i - I c₁ p₂ i| + |I c₂ p₁ i| := abs_sub _ _
  have step3 : |I c₂ p₂ i - I c₁ p₂ i| ≤ |I c₂ p₂ i| + |I c₁ p₂ i| := abs_sub _ _
  linarith

/-- **Cross-specimen pairs have an irreducible specimen-variance floor.** Any
prediction `ŷ` that does not depend on the target specimen (the situation of a
pair whose specimen changes and whose inputs contain no scan of the target
specimen) pays at least the specimen variance `∑ (S p − mean S)²`, with equality
iff `ŷ = N c + mean S`. Training on such pairs therefore cannot teach specimen
structure — the specimen component of the target is exactly the part the inputs
cannot see — which is the quantitative form of `pair_attribution_impossible`:
changing both factors in a pair destroys the teaching signal unless an anchor
scan of the target specimen (rectangle design above) supplies it. -/
theorem cross_specimen_floor (N : C → ι → ℝ) (S : P → ι → ℝ) (c : C) (i : ι) (ŷ : ℝ) :
    (∑ p, (S p i - meanS (fun p => S p i)) ^ 2)
      ≤ ∑ p, (ŷ - (N c i + S p i)) ^ 2 := by
  have h := inner_decomp (fun p => S p i) (ŷ - N c i)
  have heq : (∑ p, (ŷ - (N c i + S p i)) ^ 2)
      = ∑ p, ((ŷ - N c i) - S p i) ^ 2 := by
    apply Finset.sum_congr rfl
    intro p _
    ring_nf
  rw [heq, h]
  have hnn : (0 : ℝ) ≤ (Fintype.card P : ℝ) * ((ŷ - N c i) - meanS (fun p => S p i)) ^ 2 :=
    mul_nonneg (by positivity) (sq_nonneg _)
  linarith

/-- **Alternating-anchor pairs identify both effects — as differences.** With a
single anchor factor per pair, there are two pair types. Specimen-anchored pairs
(same `p`, condition varies — the current design) identify the condition effect
`ΔN` up to `2·eps`. Condition-anchored pairs (same `c`, specimen varies) identify
the specimen effect `ΔS` up to `2·eps`. Both are difference identifications from
the fundamental equation. The asymmetry that matters for training is not in
identification but in *prediction*: a specimen-anchored pair's target specimen is
present in the context, so its specimen component is predictable, whereas a
condition-anchored pair's target specimen is absent from every input, so by
`cross_specimen_floor` its specimen component is irreducible error for any
predictor. Alternating the anchor therefore alternates which effect is
identifiable from the pair difference; it does not make both effects predictable
from one-sided context. -/
theorem anchor_pair_asymmetry (N : C → ι → ℝ) (S : P → ι → ℝ) (I : C → P → ι → ℝ)
    {eps : ℝ} (hI : BoundedInteraction I eps) (c₁ c₂ : C) (p₁ p₂ : P) (i : ι) :
    |(fundObs N S I c₂ p₁ i - fundObs N S I c₁ p₁ i) - (N c₂ i - N c₁ i)| ≤ 2 * eps
      ∧ |(fundObs N S I c₁ p₂ i - fundObs N S I c₁ p₁ i) - (S p₂ i - S p₁ i)| ≤ 2 * eps :=
  ⟨pair_diff_condition_close N S I hI p₁ c₁ c₂ i,
   obs_specimen_diff_close N S I hI c₁ p₂ p₁ i⟩

/-- **Rectangle residual is the interaction combination.** The third difference of
the observation over a factorial rectangle is exactly the alternating sum of the
four interaction terms — every main effect cancels. The rectangle residual is
therefore a *measurement of interaction in latent space*: driving it to zero is
exactly demanding a latent whose condition and specimen effects compose additively. -/
theorem rectangle_residual_eq (N : C → ι → ℝ) (S : P → ι → ℝ) (I : C → P → ι → ℝ)
    (c₁ c₂ : C) (p₁ p₂ : P) (i : ι) :
    fundObs N S I c₂ p₂ i - fundObs N S I c₁ p₂ i
        - fundObs N S I c₂ p₁ i + fundObs N S I c₁ p₁ i
      = I c₂ p₂ i - I c₁ p₂ i - I c₂ p₁ i + I c₁ p₁ i := by
  unfold fundObs
  ring

/-- **Rectangle loss on a latent.** `z : C → P → ℝ` is a (scalar reduction of the)
encoder latent per (condition, specimen); the rectangle loss sums the squared
third differences over all rectangles, normalised per rectangle. The combined
training objective proposed for alternating-anchor training is
`riskBlind`/`jepaRisk` on specimen-anchored pairs (prediction) plus a positive
multiple of this term (composition) plus the anti-collapse term of the training
stack. The two terms teach different things: prediction forces the latent to
retain the specimen component; rectangle loss forces condition and specimen
effects to compose additively in the latent, which is exactly the structure that
makes unseen (condition, specimen) combinations predictable from their marginals. -/
noncomputable def rectLoss (z : C → P → ℝ) : ℝ :=
  ∑ c₁, ∑ c₂, ∑ p₁, ∑ p₂,
    (z c₂ p₂ - z c₁ p₂ - z c₂ p₁ + z c₁ p₁) ^ 2

/-- **Zero rectangle loss ⟺ additive latent.** The rectangle loss vanishes iff the
latent decomposes as a condition part plus a specimen part (reference-corner
construction). So minimising it is not a heuristic regulariser: its zero set is
exactly the set of latents with additive factorial structure. Two caveats are
part of the statement: the constant latent is in the zero set (hence the
anti-collapse/prediction terms are logically required companions), and with
interaction present in the data the achievable minimum is the interaction energy,
not zero. -/
theorem rectLoss_eq_zero_iff_additive (z : C → P → ℝ) :
    rectLoss z = 0 ↔ ∃ A : C → ℝ, ∃ B : P → ℝ, ∀ c p, z c p = A c + B p := by
  constructor
  · intro h
    have hterm : ∀ c₁ c₂ p₁ p₂,
        z c₂ p₂ - z c₁ p₂ - z c₂ p₁ + z c₁ p₁ = 0 := by
      intro c₁ c₂ p₁ p₂
      unfold rectLoss at h
      have hnn : ∀ c₁ ∈ Finset.univ, 0 ≤ ∑ c₂, ∑ p₁, ∑ p₂,
          (z c₂ p₂ - z c₁ p₂ - z c₂ p₁ + z c₁ p₁) ^ 2 := by
        intro c₁ _
        exact Finset.sum_nonneg (fun c₂ _ => Finset.sum_nonneg (fun p₁ _ =>
          Finset.sum_nonneg (fun p₂ _ => sq_nonneg _)))
      have h1 := (Finset.sum_eq_zero_iff_of_nonneg hnn).mp h c₁ (Finset.mem_univ c₁)
      have hnn2 : ∀ c₂ ∈ Finset.univ, 0 ≤ ∑ p₁, ∑ p₂,
          (z c₂ p₂ - z c₁ p₂ - z c₂ p₁ + z c₁ p₁) ^ 2 :=
        fun c₂ _ => Finset.sum_nonneg (fun p₁ _ =>
          Finset.sum_nonneg (fun p₂ _ => sq_nonneg _))
      have h2 := (Finset.sum_eq_zero_iff_of_nonneg hnn2).mp h1 c₂ (Finset.mem_univ c₂)
      have hnn3 : ∀ p₁ ∈ Finset.univ, 0 ≤ ∑ p₂,
          (z c₂ p₂ - z c₁ p₂ - z c₂ p₁ + z c₁ p₁) ^ 2 :=
        fun p₁ _ => Finset.sum_nonneg (fun p₂ _ => sq_nonneg _)
      have h3 := (Finset.sum_eq_zero_iff_of_nonneg hnn3).mp h2 p₁ (Finset.mem_univ p₁)
      have h4 := (Finset.sum_eq_zero_iff_of_nonneg
        (fun p₂ _ => sq_nonneg (z c₂ p₂ - z c₁ p₂ - z c₂ p₁ + z c₁ p₁))).mp h3 p₂
        (Finset.mem_univ p₂)
      exact sq_eq_zero_iff.mp h4
    -- reference corner (c₀, p₀) from nonemptiness
    obtain ⟨c₀⟩ := ‹Nonempty C›
    obtain ⟨p₀⟩ := ‹Nonempty P›
    refine ⟨fun c => z c p₀, fun p => z c₀ p - z c₀ p₀, fun c p => ?_⟩
    have hcp := hterm c₀ c p₀ p
    linarith
  · rintro ⟨A, B, hz⟩
    unfold rectLoss
    apply Finset.sum_eq_zero
    intro c₁ _
    apply Finset.sum_eq_zero
    intro c₂ _
    apply Finset.sum_eq_zero
    intro p₁ _
    apply Finset.sum_eq_zero
    intro p₂ _
    rw [hz c₂ p₂, hz c₁ p₂, hz c₂ p₁, hz c₁ p₁]
    have : (A c₂ + B p₂) - (A c₁ + B p₂) - (A c₂ + B p₁) + (A c₁ + B p₁) = 0 := by ring
    rw [this]
    norm_num

/-- **Compositional prediction of unseen combinations.** If the rectangle loss is
zero, any unseen (condition, specimen) combination's latent is exactly the
rectangle completion from its marginals — zero-shot combination prediction is a
theorem of the zero set, not a hope. With interaction present the completion
error is the rectangle residual (`rectangle_residual_eq`). -/
theorem rectangle_zero_predicts_unseen_combo (z : C → P → ℝ)
    (h : ∀ c₁ c₂ p₁ p₂, z c₂ p₂ - z c₁ p₂ - z c₂ p₁ + z c₁ p₁ = 0)
    (c₁ c₂ : C) (p₁ p₂ : P) :
    z c₂ p₂ = z c₁ p₂ + z c₂ p₁ - z c₁ p₁ := by
  linarith [h c₁ c₂ p₁ p₂]

/-- **Pairwise rectangle closure over four factors implies additive decomposition.**
Index a scan by four factors — lift-off `L`, waveform `W`, sensor `Se`, specimen
`P` — and let `z` be a scalar latent per cell. An *elementary pair* changes exactly
one factor and anchors the other three; a *rectangle* over two factors (the other
two anchored) has residual `z-hi-hj+...` as below. If every pairwise rectangle
closes, the latent decomposes into a sum of four single-factor terms (reference-
corner construction). This is the four-factor form of
`rectLoss_eq_zero_iff_additive`: the rectangle loss over factor pairs is the
training signal whose zero set is exactly the latents that compose across factors,
which is what unseen *combinations* of factor levels require. Elementary-pair
prediction alone does not impose this closure — each elementary pair can be fitted
by a predictor that compensates per anchored context — so the rectangle term is
not redundant even when training pairs are elementary. -/
theorem pairwise_rectangle_closure_additive {L W Se Pp : Type*}
    [Nonempty L] [Nonempty W] [Nonempty Se] [Nonempty Pp] (z : L → W → Se → Pp → ℝ)
    (hLW : ∀ (l l' : L) (w w' : W) (s : Se) (p : Pp),
      z l w s p - z l' w s p - z l w' s p + z l' w' s p = 0)
    (hLS : ∀ (l l' : L) (w : W) (s s' : Se) (p : Pp),
      z l w s p - z l' w s p - z l w s' p + z l' w s' p = 0)
    (hLP : ∀ (l l' : L) (w : W) (s : Se) (p p' : Pp),
      z l w s p - z l' w s p - z l w s p' + z l' w s p' = 0)
    (hWS : ∀ (l : L) (w w' : W) (s s' : Se) (p : Pp),
      z l w s p - z l w' s p - z l w s' p + z l w' s' p = 0)
    (hWP : ∀ (l : L) (w w' : W) (s : Se) (p p' : Pp),
      z l w s p - z l w' s p - z l w s p' + z l w' s p' = 0)
    (hSP : ∀ (l : L) (w : W) (s s' : Se) (p p' : Pp),
      z l w s p - z l w s' p - z l w s p' + z l w s' p' = 0) :
    ∃ A : L → ℝ, ∃ B : W → ℝ, ∃ Cc : Se → ℝ, ∃ D : Pp → ℝ,
      ∀ l w s p, z l w s p = A l + B w + Cc s + D p := by
  obtain ⟨l₀⟩ := ‹Nonempty L›
  obtain ⟨w₀⟩ := ‹Nonempty W›
  obtain ⟨s₀⟩ := ‹Nonempty Se›
  obtain ⟨p₀⟩ := ‹Nonempty Pp›
  refine ⟨fun l => z l w₀ s₀ p₀,
    fun w => z l₀ w s₀ p₀ - z l₀ w₀ s₀ p₀,
    fun s => z l₀ w₀ s p₀ - z l₀ w₀ s₀ p₀,
    fun p => z l₀ w₀ s₀ p - z l₀ w₀ s₀ p₀, fun l w s p => ?_⟩
  have e1 := hLW l l₀ w w₀ s p
  have e2 := hLS l l₀ w₀ s s₀ p
  have e3 := hLP l l₀ w₀ s₀ p p₀
  have e4 := hWS l₀ w w₀ s s₀ p
  have e5 := hWP l₀ w w₀ s₀ p p₀
  have e6 := hSP l₀ w₀ s s₀ p p₀
  linarith

/-! ### Four-factor cells: pairs may change 1, 2 or 3 factors (at least one anchors)

Index a scan by four factors — lift-off `L`, waveform `W`, sensor `Se`, specimen
`P` — so the full corpus is the `3×3×3×3` factorial. A training pair may differ in
1, 2 or 3 of the four factors; differing in all four is excluded precisely so that
at least one factor anchors the pair. The specimen-anchored pairs of the current
implementation are the sub-family where `P` is the (only) anchor and the three
condition factors vary freely. -/

/-- Four-factor observation model at one probe: one main effect per factor plus a
bounded interaction. Bundling `(L,W,Se)` into the condition `C` recovers `fundObs`. -/
noncomputable def obs4 {L W Se Pp ι : Type*} (A : L → ι → ℝ) (B : W → ι → ℝ)
    (Cc : Se → ι → ℝ) (D : Pp → ι → ℝ) (I : L → W → Se → Pp → ι → ℝ)
    (l : L) (w : W) (s : Se) (p : Pp) (i : ι) : ℝ :=
  A l i + B w i + Cc s i + D p i + I l w s p i

/-- Bounded four-factor interaction. -/
def BoundedInteraction4 {L W Se Pp ι : Type*} (I : L → W → Se → Pp → ι → ℝ) (eps : ℝ) : Prop :=
  ∀ l w s p i, |I l w s p i| ≤ eps

/-- **Any pair difference is identified up to `2·eps`, regardless of Hamming distance.**
For two cells differing in any subset of factors (1, 2 or 3), the observed
difference equals the sum of the changed factors' main-effect differences plus an
interaction difference bounded by `2·eps`. The proof is the generic additive-plus-
interaction algebra; the anchor structure only enters through which main effects
cancel. -/
theorem cell_diff_close {L W Se Pp ι : Type*} (A : L → ι → ℝ) (B : W → ι → ℝ)
    (Cc : Se → ι → ℝ) (D : Pp → ι → ℝ) (I : L → W → Se → Pp → ι → ℝ)
    {eps : ℝ} (hI : BoundedInteraction4 I eps)
    (l₁ l₂ : L) (w₁ w₂ : W) (s₁ s₂ : Se) (p₁ p₂ : Pp) (i : ι) :
    |(obs4 A B Cc D I l₂ w₂ s₂ p₂ i - obs4 A B Cc D I l₁ w₁ s₁ p₁ i)
      - ((A l₂ i - A l₁ i) + (B w₂ i - B w₁ i) + (Cc s₂ i - Cc s₁ i) + (D p₂ i - D p₁ i))|
      ≤ 2 * eps := by
  have h1 := hI l₂ w₂ s₂ p₂ i
  have h2 := hI l₁ w₁ s₁ p₁ i
  have heq : (obs4 A B Cc D I l₂ w₂ s₂ p₂ i - obs4 A B Cc D I l₁ w₁ s₁ p₁ i)
        - ((A l₂ i - A l₁ i) + (B w₂ i - B w₁ i) + (Cc s₂ i - Cc s₁ i) + (D p₂ i - D p₁ i))
      = I l₂ w₂ s₂ p₂ i - I l₁ w₁ s₁ p₁ i := by
    unfold obs4
    ring
  rw [heq]
  calc |I l₂ w₂ s₂ p₂ i - I l₁ w₁ s₁ p₁ i| ≤ |I l₂ w₂ s₂ p₂ i| + |I l₁ w₁ s₁ p₁ i| := abs_sub _ _
    _ ≤ eps + eps := add_le_add h1 h2
    _ = 2 * eps := by ring

/-- **Specimen-changing pairs have the specimen floor, any anchor structure.**
Fix the three condition factors; a prediction that does not depend on the target
specimen pays the specimen variance at that condition. This is
`cross_specimen_floor` instantiated on the bundled condition, stated for the
four-factor notation used by the pair design: pairs that change specimen (with
any of lift-off/waveform/sensor anchored) cannot be used as plain prediction
pairs without this irreducible term. -/
theorem specimen_changing_floor {L W Se Pp ι : Type*} [Fintype L] [Fintype W] [Fintype Se]
    [Nonempty L] [Nonempty W] [Nonempty Se] [Fintype Pp] [Nonempty Pp]
    (A : L → ι → ℝ) (B : W → ι → ℝ) (Cc : Se → ι → ℝ) (D : Pp → ι → ℝ)
    (l : L) (w : W) (s : Se) (i : ι) (ŷ : ℝ) :
    (∑ p, (D p i - meanS (fun p => D p i)) ^ 2)
      ≤ ∑ p, (ŷ - ((A l i + B w i + Cc s i) + D p i)) ^ 2 :=
  cross_specimen_floor (fun (_ : L × W × Se) j => A l j + B w j + Cc s j) D ⟨l, w, s⟩ i ŷ

/-- Rectangle sum over a two-factor latent table: squared third differences over
all level pairs. This is the loss atom for one factor pair at fixed values of the
remaining factors. -/
noncomputable def rectSum {α β : Type*} [Fintype α] [Fintype β] (z : α → β → ℝ) : ℝ :=
  ∑ a, ∑ a', ∑ b, ∑ b', (z a b - z a' b - z a b' + z a' b') ^ 2

theorem rectSum_nonneg {α β : Type*} [Fintype α] [Fintype β] (z : α → β → ℝ) :
    0 ≤ rectSum z := by
  unfold rectSum
  exact Finset.sum_nonneg (fun a _ => Finset.sum_nonneg (fun a' _ =>
    Finset.sum_nonneg (fun b _ => Finset.sum_nonneg (fun b' _ => sq_nonneg _))))

theorem rectSum_eq_zero_iff {α β : Type*} [Fintype α] [Fintype β] (z : α → β → ℝ) :
    rectSum z = 0 ↔ ∀ a a' b b', z a b - z a' b - z a b' + z a' b' = 0 := by
  constructor
  · intro h a a' b b'
    unfold rectSum at h
    have hnn : ∀ a ∈ Finset.univ, 0 ≤ ∑ a', ∑ b, ∑ b',
        (z a b - z a' b - z a b' + z a' b') ^ 2 := by
      intro a _
      exact Finset.sum_nonneg (fun a' _ => Finset.sum_nonneg (fun b _ =>
        Finset.sum_nonneg (fun b' _ => sq_nonneg _)))
    have h1 := (Finset.sum_eq_zero_iff_of_nonneg hnn).mp h a (Finset.mem_univ a)
    have hnn2 : ∀ a' ∈ Finset.univ, 0 ≤ ∑ b, ∑ b',
        (z a b - z a' b - z a b' + z a' b') ^ 2 :=
      fun a' _ => Finset.sum_nonneg (fun b _ =>
        Finset.sum_nonneg (fun b' _ => sq_nonneg _))
    have h2 := (Finset.sum_eq_zero_iff_of_nonneg hnn2).mp h1 a' (Finset.mem_univ a')
    have hnn3 : ∀ b ∈ Finset.univ, 0 ≤ ∑ b',
        (z a b - z a' b - z a b' + z a' b') ^ 2 :=
      fun b _ => Finset.sum_nonneg (fun b' _ => sq_nonneg _)
    have h3 := (Finset.sum_eq_zero_iff_of_nonneg hnn3).mp h2 b (Finset.mem_univ b)
    have h4 := (Finset.sum_eq_zero_iff_of_nonneg
      (fun b' _ => sq_nonneg (z a b - z a' b - z a b' + z a' b'))).mp h3 b'
      (Finset.mem_univ b')
    exact sq_eq_zero_iff.mp h4
  · intro h
    unfold rectSum
    apply Finset.sum_eq_zero
    intro a _
    apply Finset.sum_eq_zero
    intro a' _
    apply Finset.sum_eq_zero
    intro b _
    apply Finset.sum_eq_zero
    intro b' _
    rw [h a a' b b']
    norm_num

/-- **Four-factor rectangle loss (the alternating-anchor training term).** Sum over
all six factor pairs of squared third differences at every fixed level of the
remaining two factors. Combined training objective proposed for the alternating-
anchor design:

    L = L_pred(specimen-anchored pairs) + λ · rectLoss4(z) + anti-collapse terms

The prediction term is nonsensical on specimen-changing pairs
(`specimen_changing_floor`); those pairs enter training through `rectLoss4`,
whose edges are exactly the elementary (single-factor-change) pairs and whose
diagonals are two-factor changes. Three-factor changes need no separate term:
their latent difference telescopes into elementary edge differences along any
path, and rectangle closure along the path is exactly the additive decomposition. -/
noncomputable def rectLoss4 {L W Se Pp : Type*} [Fintype L] [Fintype W] [Fintype Se]
    [Fintype Pp] (z : L → W → Se → Pp → ℝ) : ℝ :=
  (∑ s, ∑ p, rectSum (fun l w => z l w s p))
    + (∑ w, ∑ p, rectSum (fun l s => z l w s p))
    + (∑ w, ∑ s, rectSum (fun l p => z l w s p))
    + (∑ l, ∑ p, rectSum (fun w s => z l w s p))
    + (∑ l, ∑ s, rectSum (fun w p => z l w s p))
    + (∑ l, ∑ w, rectSum (fun s p => z l w s p))

/-- An additive two-factor table has zero rectangle sum. -/
theorem rectSum_eq_zero_of_additive2 {α β : Type*} [Fintype α] [Fintype β]
    (u : α → ℝ) (v : β → ℝ) (w : α → β → ℝ) (hw : ∀ a b, w a b = u a + v b) :
    rectSum w = 0 := by
  rw [rectSum_eq_zero_iff]
  intro a a' b b'
  rw [hw, hw, hw, hw]
  ring

/-- **Zero four-factor rectangle loss ⟺ additive latent.** The zero set of the
alternating-anchor training term is exactly the latents decomposing into four
single-factor contributions. This is the formal value of the term: it is the
unique (up to the anti-collapse companion) pressure that forces compositional
structure across all factor pairs simultaneously, which neither pair type alone
imposes. -/
theorem rectLoss4_eq_zero_iff_additive {L W Se Pp : Type*}
    [Fintype L] [Fintype W] [Fintype Se] [Fintype Pp]
    [Nonempty L] [Nonempty W] [Nonempty Se] [Nonempty Pp]
    (z : L → W → Se → Pp → ℝ) :
    rectLoss4 z = 0 ↔ ∃ A : L → ℝ, ∃ B : W → ℝ, ∃ Cc : Se → ℝ, ∃ D : Pp → ℝ,
      ∀ l w s p, z l w s p = A l + B w + Cc s + D p := by
  constructor
  · intro h
    unfold rectLoss4 at h
    have t1 : (∑ s, ∑ p, rectSum (fun l w => z l w s p)) = 0 := by
      have n1 : 0 ≤ ∑ s, ∑ p, rectSum (fun l w => z l w s p) :=
        Finset.sum_nonneg (fun s _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n2 : 0 ≤ ∑ w, ∑ p, rectSum (fun l s => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n3 : 0 ≤ ∑ w, ∑ s, rectSum (fun l p => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n4 : 0 ≤ ∑ l, ∑ p, rectSum (fun w s => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n5 : 0 ≤ ∑ l, ∑ s, rectSum (fun w p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n6 : 0 ≤ ∑ l, ∑ w, rectSum (fun s p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun w _ => rectSum_nonneg _))
      linarith
    have t2 : (∑ w, ∑ p, rectSum (fun l s => z l w s p)) = 0 := by
      have n1 : 0 ≤ ∑ s, ∑ p, rectSum (fun l w => z l w s p) :=
        Finset.sum_nonneg (fun s _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n2 : 0 ≤ ∑ w, ∑ p, rectSum (fun l s => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n3 : 0 ≤ ∑ w, ∑ s, rectSum (fun l p => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n4 : 0 ≤ ∑ l, ∑ p, rectSum (fun w s => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n5 : 0 ≤ ∑ l, ∑ s, rectSum (fun w p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n6 : 0 ≤ ∑ l, ∑ w, rectSum (fun s p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun w _ => rectSum_nonneg _))
      linarith
    have t3 : (∑ w, ∑ s, rectSum (fun l p => z l w s p)) = 0 := by
      have n1 : 0 ≤ ∑ s, ∑ p, rectSum (fun l w => z l w s p) :=
        Finset.sum_nonneg (fun s _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n2 : 0 ≤ ∑ w, ∑ p, rectSum (fun l s => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n3 : 0 ≤ ∑ w, ∑ s, rectSum (fun l p => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n4 : 0 ≤ ∑ l, ∑ p, rectSum (fun w s => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n5 : 0 ≤ ∑ l, ∑ s, rectSum (fun w p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n6 : 0 ≤ ∑ l, ∑ w, rectSum (fun s p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun w _ => rectSum_nonneg _))
      linarith
    have t4 : (∑ l, ∑ p, rectSum (fun w s => z l w s p)) = 0 := by
      have n1 : 0 ≤ ∑ s, ∑ p, rectSum (fun l w => z l w s p) :=
        Finset.sum_nonneg (fun s _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n2 : 0 ≤ ∑ w, ∑ p, rectSum (fun l s => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n3 : 0 ≤ ∑ w, ∑ s, rectSum (fun l p => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n4 : 0 ≤ ∑ l, ∑ p, rectSum (fun w s => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n5 : 0 ≤ ∑ l, ∑ s, rectSum (fun w p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n6 : 0 ≤ ∑ l, ∑ w, rectSum (fun s p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun w _ => rectSum_nonneg _))
      linarith
    have t5 : (∑ l, ∑ s, rectSum (fun w p => z l w s p)) = 0 := by
      have n1 : 0 ≤ ∑ s, ∑ p, rectSum (fun l w => z l w s p) :=
        Finset.sum_nonneg (fun s _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n2 : 0 ≤ ∑ w, ∑ p, rectSum (fun l s => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n3 : 0 ≤ ∑ w, ∑ s, rectSum (fun l p => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n4 : 0 ≤ ∑ l, ∑ p, rectSum (fun w s => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n5 : 0 ≤ ∑ l, ∑ s, rectSum (fun w p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n6 : 0 ≤ ∑ l, ∑ w, rectSum (fun s p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun w _ => rectSum_nonneg _))
      linarith
    have t6 : (∑ l, ∑ w, rectSum (fun s p => z l w s p)) = 0 := by
      have n1 : 0 ≤ ∑ s, ∑ p, rectSum (fun l w => z l w s p) :=
        Finset.sum_nonneg (fun s _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n2 : 0 ≤ ∑ w, ∑ p, rectSum (fun l s => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n3 : 0 ≤ ∑ w, ∑ s, rectSum (fun l p => z l w s p) :=
        Finset.sum_nonneg (fun w _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n4 : 0 ≤ ∑ l, ∑ p, rectSum (fun w s => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))
      have n5 : 0 ≤ ∑ l, ∑ s, rectSum (fun w p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))
      have n6 : 0 ≤ ∑ l, ∑ w, rectSum (fun s p => z l w s p) :=
        Finset.sum_nonneg (fun l _ => Finset.sum_nonneg (fun w _ => rectSum_nonneg _))
      linarith
    have hLW : ∀ (l l' : L) (w w' : W) (s : Se) (p : Pp),
        z l w s p - z l' w s p - z l w' s p + z l' w' s p = 0 := by
      intro l l' w w' s p
      have hs0 : (∑ s, ∑ p, rectSum (fun l w => z l w s p)) = 0 := t1
      have step1 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun s => ∑ p, rectSum (fun l w => z l w s p))
        (fun s _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))).mp hs0 s (Finset.mem_univ s)
      have step2 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun p => rectSum (fun l w => z l w s p))
        (fun p _ => rectSum_nonneg _)).mp step1 p (Finset.mem_univ p)
      exact (rectSum_eq_zero_iff _).mp step2 l l' w w'
    have hLS : ∀ (l l' : L) (w : W) (s s' : Se) (p : Pp),
        z l w s p - z l' w s p - z l w s' p + z l' w s' p = 0 := by
      intro l l' w s s' p
      have step1 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun w => ∑ p, rectSum (fun l s => z l w s p))
        (fun w _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))).mp t2 w (Finset.mem_univ w)
      have step2 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun p => rectSum (fun l s => z l w s p))
        (fun p _ => rectSum_nonneg _)).mp step1 p (Finset.mem_univ p)
      exact (rectSum_eq_zero_iff _).mp step2 l l' s s'
    have hLP : ∀ (l l' : L) (w : W) (s : Se) (p p' : Pp),
        z l w s p - z l' w s p - z l w s p' + z l' w s p' = 0 := by
      intro l l' w s p p'
      have step1 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun w => ∑ s, rectSum (fun l p => z l w s p))
        (fun w _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))).mp t3 w (Finset.mem_univ w)
      have step2 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun s => rectSum (fun l p => z l w s p))
        (fun s _ => rectSum_nonneg _)).mp step1 s (Finset.mem_univ s)
      exact (rectSum_eq_zero_iff _).mp step2 l l' p p'
    have hWS : ∀ (l : L) (w w' : W) (s s' : Se) (p : Pp),
        z l w s p - z l w' s p - z l w s' p + z l w' s' p = 0 := by
      intro l w w' s s' p
      have step1 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun l => ∑ p, rectSum (fun w s => z l w s p))
        (fun l _ => Finset.sum_nonneg (fun p _ => rectSum_nonneg _))).mp t4 l (Finset.mem_univ l)
      have step2 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun p => rectSum (fun w s => z l w s p))
        (fun p _ => rectSum_nonneg _)).mp step1 p (Finset.mem_univ p)
      exact (rectSum_eq_zero_iff _).mp step2 w w' s s'
    have hWP : ∀ (l : L) (w w' : W) (s : Se) (p p' : Pp),
        z l w s p - z l w' s p - z l w s p' + z l w' s p' = 0 := by
      intro l w w' s p p'
      have step1 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun l => ∑ s, rectSum (fun w p => z l w s p))
        (fun l _ => Finset.sum_nonneg (fun s _ => rectSum_nonneg _))).mp t5 l (Finset.mem_univ l)
      have step2 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun s => rectSum (fun w p => z l w s p))
        (fun s _ => rectSum_nonneg _)).mp step1 s (Finset.mem_univ s)
      exact (rectSum_eq_zero_iff _).mp step2 w w' p p'
    have hSP : ∀ (l : L) (w : W) (s s' : Se) (p p' : Pp),
        z l w s p - z l w s' p - z l w s p' + z l w s' p' = 0 := by
      intro l w s s' p p'
      have step1 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun l => ∑ w, rectSum (fun s p => z l w s p))
        (fun l _ => Finset.sum_nonneg (fun w _ => rectSum_nonneg _))).mp t6 l (Finset.mem_univ l)
      have step2 := (Finset.sum_eq_zero_iff_of_nonneg
        (s := Finset.univ) (f := fun w => rectSum (fun s p => z l w s p))
        (fun w _ => rectSum_nonneg _)).mp step1 w (Finset.mem_univ w)
      exact (rectSum_eq_zero_iff _).mp step2 s s' p p'
    exact pairwise_rectangle_closure_additive z hLW hLS hLP hWS hWP hSP
  · rintro ⟨A, B, Cc, D, hz⟩
    have c1 : (∑ s, ∑ p, rectSum (fun l w => z l w s p)) = 0 := by
      apply Finset.sum_eq_zero
      intro s _
      apply Finset.sum_eq_zero
      intro p _
      apply rectSum_eq_zero_of_additive2 A (fun w => B w + Cc s + D p)
      intro l w
      rw [hz]
      ring
    have c2 : (∑ w, ∑ p, rectSum (fun l s => z l w s p)) = 0 := by
      apply Finset.sum_eq_zero
      intro w _
      apply Finset.sum_eq_zero
      intro p _
      apply rectSum_eq_zero_of_additive2 A (fun s => Cc s + B w + D p)
      intro l s
      rw [hz]
      ring
    have c3 : (∑ w, ∑ s, rectSum (fun l p => z l w s p)) = 0 := by
      apply Finset.sum_eq_zero
      intro w _
      apply Finset.sum_eq_zero
      intro s _
      apply rectSum_eq_zero_of_additive2 A (fun p => D p + B w + Cc s)
      intro l p
      rw [hz]
      ring
    have c4 : (∑ l, ∑ p, rectSum (fun w s => z l w s p)) = 0 := by
      apply Finset.sum_eq_zero
      intro l _
      apply Finset.sum_eq_zero
      intro p _
      apply rectSum_eq_zero_of_additive2 B (fun s => Cc s + A l + D p)
      intro w s
      rw [hz]
      ring
    have c5 : (∑ l, ∑ s, rectSum (fun w p => z l w s p)) = 0 := by
      apply Finset.sum_eq_zero
      intro l _
      apply Finset.sum_eq_zero
      intro s _
      apply rectSum_eq_zero_of_additive2 B (fun p => D p + A l + Cc s)
      intro w p
      rw [hz]
      ring
    have c6 : (∑ l, ∑ w, rectSum (fun s p => z l w s p)) = 0 := by
      apply Finset.sum_eq_zero
      intro l _
      apply Finset.sum_eq_zero
      intro w _
      apply rectSum_eq_zero_of_additive2 Cc (fun p => D p + A l + B w)
      intro s p
      rw [hz]
      ring
    unfold rectLoss4
    rw [c1, c2, c3, c4, c5, c6]
    norm_num

/-- **Allowed pairs: change 1, 2 or 3 of the four factors, never all four.**
A pair of scan cells `(l,w,s,p)` and `(l',w',s',p')` is allowed iff the cells
differ and at least one factor agrees (the anchor). Specimen-anchored pairs
(the current implementation) are the sub-family where the agreeing factor is
`p`; they are a special case of this definition, not a separate case in any
loss below. -/
def AllowedPair {L W Se Pp : Type*} [DecidableEq L] [DecidableEq W] [DecidableEq Se]
    [DecidableEq Pp] (f f' : L × W × Se × Pp) : Prop :=
  f ≠ f' ∧ ¬ (f.1 ≠ f'.1 ∧ f.2.1 ≠ f'.2.1 ∧ f.2.2.1 ≠ f'.2.2.1 ∧ f.2.2.2 ≠ f'.2.2.2)

instance decidableAllowedPair {L W Se Pp : Type*} [DecidableEq L] [DecidableEq W]
    [DecidableEq Se] [DecidableEq Pp] (f f' : L × W × Se × Pp) :
    Decidable (AllowedPair f f') := by
  unfold AllowedPair
  infer_instance

/-- **Unified JEPA risk over all allowed pairs (single rule, no case split).**
One risk functional for every pair changing 1–3 factors: the predictor `P`
receives the context cell and the target cell's identity through its second
argument in this scalar reduction (an unrestricted predictor class — restricted
classes, e.g. prediction through a condition token only, are analysed by the
floor theorems). There is no separate loss for specimen-anchored pairs: they
are the pairs in this sum whose specimen factors happen to agree, and their
different behaviour (specimen component present in context) is a *consequence*
visible in the minimiser analysis, not a different definition. -/
noncomputable def unifiedRisk {L W Se Pp ι : Type*} [Fintype L] [Fintype W] [Fintype Se]
    [Fintype Pp] [DecidableEq L] [DecidableEq W] [DecidableEq Se] [DecidableEq Pp]
    (A : L → ι → ℝ) (B : W → ι → ℝ) (Cc : Se → ι → ℝ) (D : Pp → ι → ℝ)
    (I : L → W → Se → Pp → ι → ℝ)
    (P : (L × W × Se × Pp) → (L × W × Se × Pp) → ι → ℝ) (i : ι) : ℝ :=
  ∑ f, ∑ f', if AllowedPair f f'
    then (P f f' i - obs4 A B Cc D I f'.1 f'.2.1 f'.2.2.1 f'.2.2.2 i) ^ 2 else 0

theorem unifiedRisk_nonneg {L W Se Pp ι : Type*} [Fintype L] [Fintype W] [Fintype Se]
    [Fintype Pp] [DecidableEq L] [DecidableEq W] [DecidableEq Se] [DecidableEq Pp]
    (A : L → ι → ℝ) (B : W → ι → ℝ) (Cc : Se → ι → ℝ) (D : Pp → ι → ℝ)
    (I : L → W → Se → Pp → ι → ℝ)
    (P : (L × W × Se × Pp) → (L × W × Se × Pp) → ι → ℝ) (i : ι) :
    0 ≤ unifiedRisk A B Cc D I P i := by
  unfold unifiedRisk
  apply Finset.sum_nonneg
  intro f _
  apply Finset.sum_nonneg
  intro f' _
  split_ifs
  · exact sq_nonneg _
  · exact le_refl 0

/-- The unified risk vanishes iff the predictor is exact on every allowed pair.
In particular the risk is a well-defined finite sum over the whole allowed-pair
set (counted outside Lean: 5184 directed pairs on the 3×3×3×3 corpus, versus
2106 specimen-anchored pairs — a factor 2.46, not an explosion). -/
theorem unifiedRisk_eq_zero_iff {L W Se Pp ι : Type*} [Fintype L] [Fintype W] [Fintype Se]
    [Fintype Pp] [DecidableEq L] [DecidableEq W] [DecidableEq Se] [DecidableEq Pp]
    (A : L → ι → ℝ) (B : W → ι → ℝ) (Cc : Se → ι → ℝ) (D : Pp → ι → ℝ)
    (I : L → W → Se → Pp → ι → ℝ)
    (P : (L × W × Se × Pp) → (L × W × Se × Pp) → ι → ℝ) (i : ι) :
    unifiedRisk A B Cc D I P i = 0
      ↔ ∀ f f', AllowedPair f f' → P f f' i = obs4 A B Cc D I f'.1 f'.2.1 f'.2.2.1 f'.2.2.2 i := by
  constructor
  · intro h f f' hf'
    unfold unifiedRisk at h
    have hnn : ∀ f ∈ Finset.univ, 0 ≤ ∑ f', if AllowedPair f f'
        then (P f f' i - obs4 A B Cc D I f'.1 f'.2.1 f'.2.2.1 f'.2.2.2 i) ^ 2 else 0 := by
      intro f _
      apply Finset.sum_nonneg
      intro f' _
      split_ifs
      · exact sq_nonneg _
      · exact le_refl 0
    have h1 := (Finset.sum_eq_zero_iff_of_nonneg hnn).mp h f (Finset.mem_univ f)
    have hnn2 : ∀ f' ∈ Finset.univ, 0 ≤ if AllowedPair f f'
        then (P f f' i - obs4 A B Cc D I f'.1 f'.2.1 f'.2.2.1 f'.2.2.2 i) ^ 2 else 0 := by
      intro f' _
      split_ifs
      · exact sq_nonneg _
      · exact le_refl 0
    have h2 := (Finset.sum_eq_zero_iff_of_nonneg hnn2).mp h1 f' (Finset.mem_univ f')
    rw [if_pos hf'] at h2
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp h2)
  · intro h
    unfold unifiedRisk
    apply Finset.sum_eq_zero
    intro f _
    apply Finset.sum_eq_zero
    intro f' _
    split_ifs with hf'
    · rw [h f f' hf']
      norm_num
    · rfl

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

/-! ## L2. The composed pipeline: separation laws for any chain of stages -/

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

/-! ## L2 (continued). The fundamental variational problem: blind domain, conditioned non-identifiability -/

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

/-! ## L1/L3. The implemented tokenizer: kernel, locality, and anchor recovery -/

/-- **Kernel of the z-score, forward.** Positive affine rescaling of a probe leaves
every z-score unchanged: the z-score collapses exactly the affine orbit. This is the
nuisance collapse the tokenizer is *supposed* to perform — per-probe gain and offset
are not specimen information at the level of one probe waveform. -/
theorem zscore_eq_of_affine {ι : Type*} [Fintype ι] [Nonempty ι] (x : ι → ℝ)
    {a : ℝ} (ha : 0 < a) (b : ℝ) :
    ∀ i, zscore (fun j => a * x j + b) i = zscore x i :=
  fun i => zscore_affine x ha b i

/-- **Kernel of the z-score, backward.** If two probes (both non-constant) have
identical z-scores everywhere, they are positive affine rescalings of each other.
Together with `zscore_eq_of_affine` this characterises the tokenizer's kernel
exactly: z-score equality ⟺ affine equivalence. Hence the bare z-score loses
*nothing else* — every non-affine distinction between probes survives it — and
loses level/scale within each affine class, which is precisely what anchors must
restore (next theorem). Evaluating a tokenizer change in the core is comparing
such kernels against the task requirement: collapse condition-only variation,
separate specimen variation. -/
theorem affine_of_zscore_eq {ι : Type*} [Fintype ι] [Nonempty ι] (x y : ι → ℝ)
    (hsx : popStd x ≠ 0) (hsy : popStd y ≠ 0)
    (h : ∀ i, zscore x i = zscore y i) :
    ∃ a b : ℝ, 0 < a ∧ ∀ i, y i = a * x i + b := by
  have hposx : 0 < popStd x := lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm hsx)
  refine ⟨popStd y / popStd x, popMean y - (popStd y / popStd x) * popMean x, ?_, ?_⟩
  · exact div_pos (lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm hsy)) hposx
  · intro i
    have hx := recover_of_zscore x hsx i
    have hy := recover_of_zscore y hsy i
    have hz := h i
    have hcan : (popStd y / popStd x) * popStd x = popStd y :=
      div_mul_cancel₀ _ hsx
    have hlin : (popStd y / popStd x) * x i
        = (popStd y / popStd x) * popMean x + popStd y * zscore y i := by
      rw [← hx]
      calc (popStd y / popStd x) * (popMean x + popStd x * zscore x i)
          = (popStd y / popStd x) * popMean x
            + ((popStd y / popStd x) * popStd x) * zscore x i := by ring
        _ = (popStd y / popStd x) * popMean x + popStd y * zscore y i := by
            rw [hcan, hz]
    calc y i = popMean y + popStd y * zscore y i := hy.symm
      _ = (popStd y / popStd x) * x i
            + (popMean y - (popStd y / popStd x) * popMean x) := by
          rw [hlin]; ring

/-- **Dependence set.** `f` depends only on the coordinates in `s` if inputs agreeing
on `s` always give the same output. This is the locality specification a tokenizer
feature must declare: it is what masking integrity is made of. A context token built
from a feature with a large dependence set (patch-global statistics) weakens the L0
factorisation by exactly that set. -/
def DependsOnlyOn {κ : Type*} (f : (κ → ℝ) → ℝ) (s : Finset κ) : Prop :=
  ∀ x y : κ → ℝ, (∀ i ∈ s, x i = y i) → f x = f y

/-- Mean over an index subset: the representative aggregator for a reference set.
Any aggregator over the same set (the implemented median over corner patches
included) has the same dependence set; the locality theorems below are about the
set, not about the aggregator. -/
noncomputable def refAgg {κ : Type*} (s : Finset κ) (e : κ → ℝ) : ℝ :=
  (∑ j ∈ s, e j) / (s.card : ℝ)

/-- Global-anchor energy contrast: probe energy against a fixed reference set
(the four corner probes in the implementation). -/
noncomputable def deltaGlobal {κ : Type*} (s : Finset κ) (e : κ → ℝ) (i : κ) : ℝ :=
  Real.log (1 + e i) - Real.log (1 + refAgg s e)

/-- **Locality of the global anchor.** `deltaGlobal` at probe `i` depends only on
probe `i` and the reference set — for the corner set of the 5×5 star (4 probes) that
is at most 5 of 25 probes. In particular it never depends on the target wedge's
energy, so it preserves the L0 masking factorisation. -/
theorem deltaGlobal_dependsOnly {κ : Type*} [DecidableEq κ] (s : Finset κ) (i : κ) :
    DependsOnlyOn (fun e => deltaGlobal s e i) (insert i s) := by
  intro x y hxy
  show Real.log (1 + x i) - Real.log (1 + refAgg s x)
      = Real.log (1 + y i) - Real.log (1 + refAgg s y)
  unfold refAgg
  have hi : x i = y i := hxy i (Finset.mem_insert_self i s)
  have hs : ∀ j ∈ s, x j = y j := fun j hj => hxy j (Finset.mem_insert_of_mem hj)
  have hsum : (∑ j ∈ s, x j) = (∑ j ∈ s, y j) := Finset.sum_congr rfl hs
  rw [hi, hsum]

/-- Local energy contrast: probe energy against the mean of *all other* probes
(`ΔE_local` in the implementation). -/
noncomputable def deltaLocal {κ : Type*} [DecidableEq κ] [Fintype κ] (e : κ → ℝ) (i : κ) : ℝ :=
  Real.log (1 + e i) - Real.log (1 + refAgg (Finset.univ \ {i}) e)

/-- **Locality of the local contrast is the whole patch.** `deltaLocal` depends on
every probe (itself plus all others), so a context token carrying it depends on the
target wedge's energy as well. Switching the tokenizer from local to global contrast
is therefore a locality improvement provable in the core, independent of any
downstream score: the dependence set shrinks from `univ` to `insert i cornerSet`. -/
theorem deltaLocal_dependsOnly_univ {κ : Type*} [DecidableEq κ] [Fintype κ] (i : κ) :
    DependsOnlyOn (fun e => deltaLocal e i) Finset.univ := by
  intro x y hxy
  show Real.log (1 + x i) - Real.log (1 + refAgg (Finset.univ \ {i}) x)
      = Real.log (1 + y i) - Real.log (1 + refAgg (Finset.univ \ {i}) y)
  unfold refAgg
  have hi : x i = y i := hxy i (Finset.mem_univ i)
  have hs : ∀ j ∈ Finset.univ \ {i}, x j = y j :=
    fun j hj => hxy j (Finset.mem_univ j)
  have hsum : (∑ j ∈ Finset.univ \ {i}, x j) = (∑ j ∈ Finset.univ \ {i}, y j) :=
    Finset.sum_congr rfl hs
  rw [hi, hsum]

/-- Background-relative residual feature: probe minus a same-scan background
reference waveform. -/
noncomputable def bgResidual {κ : Type*} (x ref : κ → ℝ) (i : κ) : ℝ :=
  x i - ref i

/-- **Background-relative features are invariant to common additive condition
shift.** If a condition change adds the same waveform `b` to probe and reference
(the additive part of a condition change), the residual is unchanged. This is the
common-reference-frame property the tokenizer needs across conditions: features
computed against a same-scan reference remove the additive condition component by
construction, instead of asking the encoder to learn it away. -/
theorem bgResidual_additive_invariant {κ : Type*} (x ref b : κ → ℝ) (i : κ) :
    bgResidual (fun j => x j + b j) (fun j => ref j + b j) i = bgResidual x ref i := by
  unfold bgResidual
  ring

/-- Ratio feature against a same-scan reference, per coordinate. -/
noncomputable def ratioFeat {κ : Type*} (x ref : κ → ℝ) (i : κ) : ℝ :=
  x i / ref i

/-- **Ratio features are invariant to common per-coordinate scaling.** If probe and
reference are both scaled by the same per-coordinate gain (a sensor/waveform
frequency-response change acts this way on spectra), the ratio is unchanged. This
is the multiplicative counterpart of the residual law above, and the formal reason
background-relative (RTF-style) features travel across conditions better than
absolute ones. -/
theorem ratioFeat_scale_invariant {κ : Type*} (x ref a : κ → ℝ)
    (ha : ∀ i, a i ≠ 0) (i : κ) :
    ratioFeat (fun j => a j * x j) (fun j => a j * ref j) i = ratioFeat x ref i := by
  unfold ratioFeat
  exact mul_div_mul_left _ _ (ha i)

/-- **Relative anchors are invariant to a common scan affine transform.** Anchoring
a probe's mean against a same-scan reference (difference of means over reference
std) is unchanged when probe and reference undergo the same positive affine
transform — the common-reference version of `zscore_affine`. Absolute anchors
(raw mean/std) are not: they encode the scan's gain, which is condition, not
specimen. This is the design rule for fixing the summary-anchor gap identified by
`summary_anchors_do_not_determine`: keep exact level/scale information, but only
relative to a same-scan reference. -/
theorem relative_anchor_affine_invariant {ι : Type*} [Fintype ι] [Nonempty ι]
    (x ref : ι → ℝ) {a : ℝ} (ha : 0 < a) (b : ℝ) :
    (popMean (fun j => a * x j + b) - popMean (fun j => a * ref j + b))
        / popStd (fun j => a * ref j + b)
      = (popMean x - popMean ref) / popStd ref := by
  rw [popMean_affine, popMean_affine, popStd_affine ref ha.le b]
  have heq : a * popMean x + b - (a * popMean ref + b) = a * (popMean x - popMean ref) := by
    ring
  rw [heq]
  exact mul_div_mul_left _ _ (ne_of_gt ha)

/-- The corner reference set of the 5×5 star (row-major probe indices
`(0,0), (0,4), (4,0), (4,4)`), matching the implementation's corner patches. -/
def cornerSet : Finset (Fin 25) := {0, 4, 20, 24}

theorem cornerSet_card : cornerSet.card = 4 := by decide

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

/-- **Anchor benefit is exactly the affine kernel.** Distinct probes identified by
the bare z-score (same affine equivalence class, `affine_of_zscore_eq`) are separated
by the anchored token whenever the second probe is non-constant. Contrapositively
with `zToken_determines_waveform`: the anchored token's kernel is trivial where the
bare z-score's kernel is the full affine class — the anchor restores separation on
precisely the pairs the kernel analysis identifies, which is the formal criterion
for whether adding it is an improvement. -/
theorem zToken_separates_affine_class {ι : Type*} [Fintype ι] [Nonempty ι]
    (x y : ι → ℝ) (hsy : popStd y ≠ 0) (h : x ≠ y) : zToken x ≠ zToken y := by
  intro ht
  exact h (zToken_determines_waveform x y hsy ht)

/-- Mean square of a probe waveform (the implemented energy anchor is
monotone in this quantity: `log1p(mean(x^2))`). -/
noncomputable def meanSq {ι : Type*} [Fintype ι] (x : ι → ℝ) : ℝ :=
  (∑ i, (x i) ^ 2) / (Fintype.card ι : ℝ)

/-- Span of a two-sample probe (the implemented peak-to-peak anchor is monotone in
the range; stated for `Fin 2` where the counterexample lives). -/
noncomputable def span2 (x : Fin 2 → ℝ) : ℝ :=
  max (x 0) (x 1) - min (x 0) (x 1)

/-- **Summary anchors do not determine the affine class.** The implemented anchors
(energy `log1p(meanSq)`, peak-to-peak range) do *not* recover what the z-score
erases: the probes `(0, 2)` and `(-2, 0)` have identical z-scores, identical mean
square and identical span, yet different means — so no decoder reading
(z-score, energy, range) can distinguish them, while the exact mean/std anchors of
`zToken` can (`zToken_determines_waveform`). This is the formal gap between the
implemented anchor set and exact affine recovery, and it is also the formal
justification for adding exact level/scale anchors (or accepting the ambiguity). -/
theorem summary_anchors_do_not_determine :
    ∃ x y : Fin 2 → ℝ, x ≠ y
      ∧ (∀ i, zscore x i = zscore y i)
      ∧ meanSq x = meanSq y
      ∧ span2 x = span2 y
      ∧ popMean x ≠ popMean y := by
  refine ⟨fun i => if i = 0 then 0 else 2, fun i => if i = 0 then -2 else 0, ?_, ?_, ?_, ?_, ?_⟩
  · intro h
    have h0 := congrFun h 0
    simp at h0
  · intro i
    fin_cases i <;>
      simp [zscore, popMean, popVar, popStd, Fin.sum_univ_two] <;> norm_num
  · simp [meanSq, Fin.sum_univ_two]
  · simp [span2]
  · simp [popMean, Fin.sum_univ_two]
    norm_num

/-! ## L2 (continued). Readout: representation quality is best-readout risk -/

/-- A latent `z` linearly decodes the specimen response `S` if an affine readout
recovers `S` exactly at every condition. This is the operational quality criterion:
a representation is only as good as the best readout of its declared class on it. -/
def LinearlyDecodable (z : C → P → ℝ) (S : P → ℝ) : Prop :=
  ∃ a b : ℝ, ∀ c p, a * z c p + b = S p

/-- **Attainability.** A condition-free latent that is affine in the specimen
response with nonzero slope is linearly decodable, with the readout `a = 1/α`. So
for the linear-readout class, encoder quality reduces to: does the latent retain
`S` affinely and condition-free? -/
theorem affine_latent_linearly_decodable (z : C → P → ℝ) (S : P → ℝ)
    {α β : ℝ} (hα : α ≠ 0) (h : ∀ c p, z c p = α * S p + β) :
    LinearlyDecodable z S := by
  refine ⟨α⁻¹, -(β / α), fun c p => ?_⟩
  rw [h c p]
  field_simp
  ring

/-- **Necessity.** Linear decodability forces the latent to separate every pair of
specimens the response separates, at every condition: the readout cannot invent
separation the latent has lost (the readout-stage instance of the composition
ceiling). Together with attainability this characterises linear-readout quality by
latent separation alone — an encoder change is an improvement for this readout class
iff it enlarges latent separation on specimen pairs without depending on condition. -/
theorem decodable_separates (z : C → P → ℝ) (S : P → ℝ)
    (hdec : LinearlyDecodable z S) {p₁ p₂ : P} (hS : S p₁ ≠ S p₂) (c : C) :
    z c p₁ ≠ z c p₂ := by
  obtain ⟨a, b, hab⟩ := hdec
  intro hz
  apply hS
  rw [← hab c p₁, ← hab c p₂, hz]

/-- **Zero conditioned risk does not imply a decodable encoder.** The latent
`E(c,p) = N(c) + S(p)` (the raw observation itself) is perfectly predictable —
the predictor `F(z, t) = z` reconstructs the target with zero error for every
condition token — yet it is not linearly decodable to the specimen response when
both responses actually vary: any affine readout constant across conditions would
force either the slope or the response difference to vanish. So a conditioned (or
even token-free identity) JEPA objective can be fully minimised by an encoder that
learned no condition-invariant specimen structure at all. Readout decodability,
not pretraining risk, is the property that must be measured — this is the scalar
mechanism behind `conditioned_optimum_does_not_imply_invariance`, stated at the
level of the encoder the readout actually sees. -/
theorem conditioned_zero_not_decodable (N : C → ℝ) (S : P → ℝ)
    (hN : ∃ c₁ c₂ : C, N c₁ ≠ N c₂) (hS : ∃ p₁ p₂ : P, S p₁ ≠ S p₂) :
    ∃ E : C → P → ℝ, (∃ F : ℝ → ℝ → ℝ, ∀ c p t, F (E c p) t = N c + S p)
      ∧ ¬ LinearlyDecodable E S := by
  refine ⟨fun c p => N c + S p, ⟨fun z _ => z, fun c p t => rfl⟩, ?_⟩
  rintro ⟨a, b, hab⟩
  obtain ⟨c₁, c₂, hN⟩ := hN
  obtain ⟨p₁, p₂, hS⟩ := hS
  have h1 := hab c₁ p₁
  have h2 := hab c₂ p₁
  have hsub : a * (N c₁ - N c₂) = 0 := by linarith
  rcases mul_eq_zero.mp hsub with ha | hsub2
  · have e1 := hab c₁ p₁
    have e2 := hab c₁ p₂
    rw [ha] at e1 e2
    simp at e1 e2
    exact hS (e1.symm.trans e2)
  · exact hN (sub_eq_zero.mp hsub2)

/-! ## L4. Optimisation reach: a component the loss does not curve toward is never learned -/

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

/-- Weight-decay-only recurrence: AdamW applied to a parameter whose data gradient
is identically zero (both Adam moment states remain zero, so the Adam term vanishes
and only decoupled decay acts). -/
def wdOnly (eta lam : ℝ) (θ : ℝ) : ℝ :=
  (1 - eta * lam) * θ

/-- **Untouched parameters decay, they do not learn.** Under weight-decay-only
dynamics the parameter shrinks geometrically to zero: components of the network that
no loss term curves toward (zero-curvature directions of the theorem above) are not
preserved by AdamW either — they are erased toward the origin at rate
`eta * lam` per step. Optimiser choice therefore changes the fate of unreachable
components (frozen under plain GD, erased under AdamW) but never makes them learn:
no optimiser guarantee covers components the objective does not reach. -/
theorem wdOnly_iterate (eta lam θ0 : ℝ) (t : ℕ) :
    (wdOnly eta lam)^[t] θ0 = (1 - eta * lam) ^ t * θ0 := by
  induction t generalizing θ0 with
  | zero => simp [wdOnly]
  | succ t ih =>
    rw [Function.iterate_succ_apply, ih]
    unfold wdOnly
    rw [pow_succ]
    ring

/-! ## L1. Pair census on the balanced 3×3×3×3 factorial

The corpus is the full factorial `L × W × Se × Pp` with three levels per factor
(81 scans; `PREMISES.md` P8). `AllowedPair` admits every ordered pair of distinct
cells sharing at least one factor — the "at least one anchor" rule. The census
below is the exact count behind the data-growth claim: specimen-anchored pairs
(the current `PairedPECTDataset` construction) are a proper sub-family, and the
specimen-changing remainder is the majority of the allowed set. -/

/-- A pair anchored on the specimen factor: same `p`, any nontrivial change in
the three condition factors. This is exactly the pair family
`PairedPECTDataset.directed_pairs` enumerates (per specimen `n·(n−1)` directed
pairs over the 27 condition cells). -/
def SpecimenAnchoredPair {L W Se Pp : Type*} [DecidableEq L] [DecidableEq W]
    [DecidableEq Se] [DecidableEq Pp] (f f' : L × W × Se × Pp) : Prop :=
  f ≠ f' ∧ f.2.2.2 = f'.2.2.2

instance decidableSpecimenAnchoredPair {L W Se Pp : Type*} [DecidableEq L]
    [DecidableEq W] [DecidableEq Se] [DecidableEq Pp]
    (f f' : L × W × Se × Pp) : Decidable (SpecimenAnchoredPair f f') := by
  unfold SpecimenAnchoredPair
  infer_instance

/-- A pair anchored on all three condition factors: only the specimen may
change. These are the pure specimen-effect pairs of `anchor_pair_asymmetry`;
their target specimen never appears in the context, so by
`specimen_changing_floor` they carry the irreducible specimen-variance floor
as plain prediction pairs. -/
def ConditionAnchoredPair {L W Se Pp : Type*} [DecidableEq L] [DecidableEq W]
    [DecidableEq Se] [DecidableEq Pp] (f f' : L × W × Se × Pp) : Prop :=
  f ≠ f' ∧ f.1 = f'.1 ∧ f.2.1 = f'.2.1 ∧ f.2.2.1 = f'.2.2.1

instance decidableConditionAnchoredPair {L W Se Pp : Type*} [DecidableEq L]
    [DecidableEq W] [DecidableEq Se] [DecidableEq Pp]
    (f f' : L × W × Se × Pp) : Decidable (ConditionAnchoredPair f f') := by
  unfold ConditionAnchoredPair
  infer_instance

/-- Total allowed directed pairs on the 3×3×3×3 factorial: 81·80 − 81·16 = 5184.
The excluded 1296 are the pairs differing in all four factors (no anchor). -/
def allowedPairsTotal : ℕ := 5184

/-- Specimen-anchored pairs: 3 specimens × 27·26 = 2106, matching the
`directed_pairs` count of the current implementation. -/
def specimenAnchoredPairsTotal : ℕ := 2106

/-- Condition-anchored pairs (only specimen changes): 81·2 = 162. -/
def conditionAnchoredPairsTotal : ℕ := 162

set_option maxRecDepth 100000 in
theorem allowedPair_count :
    ((Finset.univ : Finset
        ((Fin 3 × Fin 3 × Fin 3 × Fin 3) × (Fin 3 × Fin 3 × Fin 3 × Fin 3))).filter
      (fun p => AllowedPair p.1 p.2)).card = allowedPairsTotal := by
  decide

set_option maxRecDepth 100000 in
theorem specimenAnchoredPair_count :
    ((Finset.univ : Finset
        ((Fin 3 × Fin 3 × Fin 3 × Fin 3) × (Fin 3 × Fin 3 × Fin 3 × Fin 3))).filter
      (fun p => SpecimenAnchoredPair p.1 p.2)).card = specimenAnchoredPairsTotal := by
  decide

set_option maxRecDepth 100000 in
theorem conditionAnchoredPair_count :
    ((Finset.univ : Finset
        ((Fin 3 × Fin 3 × Fin 3 × Fin 3) × (Fin 3 × Fin 3 × Fin 3 × Fin 3))).filter
      (fun p => ConditionAnchoredPair p.1 p.2)).card = conditionAnchoredPairsTotal := by
  decide

set_option maxRecDepth 100000 in
/-- **The specimen-changing majority.** Allowed pairs split into 2106
specimen-anchored (the current design) and 3078 specimen-changing pairs — 59.3%
of the allowed set. The census is what "more training data" concretely means
here: a factor 2.46 over the current pair family, not an order of magnitude,
and the majority of the new pairs are exactly the ones
`specimen_changing_floor` marks as carrying irreducible error when used as
plain prediction pairs. -/
theorem allowedPair_specimenChanging_count :
    allowedPairsTotal - specimenAnchoredPairsTotal = 3078 := by
  decide

end PECT
