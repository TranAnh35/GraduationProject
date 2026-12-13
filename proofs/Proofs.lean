/-
# PECT-JEPA: a formal layer for the direction decision

This development does not formalise the physics of pulsed eddy current testing.  It formalises
the *decision* the project has to make with its data, in five steps that match the five
questions the project asks:

| module | question it answers |
|---|---|
| `Proofs/Foundation.lean`   | the fundamental equation `obs = N + S + I`, the composed-pipeline separation laws, the blind optimisation domain, and what adding a stage or an anchor does to separability — start here |
| `Proofs/Setup.lean`         | what the measurement design is, and why the label cannot come from the condition |
| `Proofs/Normalization.lean` | which information each preprocessing contract provably destroys |
| `Proofs/Geometry.lean`      | whether a token can ever see the object at all |
| `Proofs/Objective.lean`     | what a masked-prediction objective can and cannot learn on this data, plus the interaction-robust (ε) versions of its minimiser/residual/variance-floor theorems |
| `Proofs/Downstream.lean`    | which downstream metric answers which question, and how they disagree |
| `Proofs/Ranking.lean`       | which of the four input contracts survives the necessary conditions |
| `Proofs/ConditionLattice.lean` | the train/val/test partition, pair strata by Hamming distance, interaction differences |
| `Proofs/PredictorClasses.lean` | blind vs condition-token-conditioned predictors: what each forces the encoder to keep |
| `Proofs/BlockContracts.lean` | operator identities (audit level; not evidence of architectural benefit) |
| `Proofs/OptimizationDynamics.lean` | gradient-descent dynamics on the diagonal quadratic surrogate: learning order and steps-to-epsilon |
| `Proofs/OperatorSpecs.lean` | implementation-matched operator specs: peak-sign alignment, batch centering with fallback, hinge units, relu |
| `Proofs/OptimizerSpecs.lean` | momentum and Adam state machines: closed forms and degenerate cases (no convergence claim) |
| `Proofs/LossGuarantees.lean` | normalised-L1 affine invariance and the finite SIGReg zero set |
| `Proofs/TimeAlignment.lean` | circular time shifts, per-waveform peak alignment, mass preservation |
| `Proofs/SpatialContrast.lean` | centre-minus-ring readout: affine background cancellation, centre-defect pass-through, temporal-only non-identifiability, masking identifiability criteria |
| `Proofs/DataProcessing.lean` | resampling 500->128 always loses information (rank-nullity); decimation exact loss/losslessness conditions |
| `Proofs/PipelineSpec.lean` | composed loader+tokeniser normalisation affine invariance and its quantitative stability bound; linear stage compositions stay lossy; specimen transfer non-identifiability |
| `Proofs/FourierShift.lean` | DFT magnitude invariance under circular time shifts via additive characters |
| `Proofs/Identifiability.lean` | pair-attribution impossibility, factorial main-effect identification, linear-readout invariance characterisation, amplitude/shape factorisation |
| `Proofs/WedgeBank.lean`     | the exact trained wedge mask bank (16 partitions of the 25 probes) |

The one-line result:

* the label is a function of the specimen, and there are three specimens;
* every normalisation in the project divides by a per-scan quantity, so none can preserve
  absolute amplitude, and the only quantities left are ratios;
* the legacy whole-scan 5x5 star samples at 15 reference radii, so the covering-radius
  obstruction leaves a blind position, and the legacy 3D token is 1 px narrower than the
  reference object, so no token holds it whole; the current star-patch contract (stride-4
  centres, radii 2/4/7 px) instead has a covering radius of `2*sqrt(2)` px — enough for the
  reference defect, not for the smallest (3 mm) one by centres alone (`Proofs/Geometry.lean` §5);
* the risk minimiser of a condition-conditioned predictor is the condition response plus the
  specimen mean, hence a function of the condition alone, hence provably unable to decode a
  specimen label — the observed `LP PixAUC ≈ 0.51`;
* the prediction residual is condition-invariant and specimen-sufficient — where the signal is;
* a variance floor of 1 above a signal variance below 9/10000 forces at least 99.91 % nuisance
  per retained direction — what the measured sensor-LOSO decoding (0.92–0.96) shows;
* of the four legacy contracts only the dense `cross_condition` input satisfies surface
  coverage, object resolution and target resolution, so its empirical failure must be
  attributed to the objective, not to the input; the current star-patch contract's input
  profile is stated separately in `Proofs/Ranking.lean` §4 and is *not* that theorem;
* with a bounded condition×specimen interaction `|I| ≤ ε`, the exact conclusions degrade
  quantitatively, not catastrophically: minimiser shift ≤ ε, excess risk ≤ |C|·|P|·ε²,
  residual condition drift ≤ 4ε, variance-floor leak ≥ 9991/10000 − ε (cross-term);
  measured premise status is ledgered in `proofs/PREMISES.md`.
* the intended split forces every test scan to carry an unseen factor level or the unseen
  specimen (zero-shot as a partition theorem), and the directed pair set is partitioned
  exactly by Hamming distance 1, 2, 3 with nothing dropped;
* a blind predictor's optimum is the specimen component plus the mean condition
  response, and pays a strictly positive floor whenever the condition response varies;
* a condition-token-conditioned predictor can reach zero risk, but two encoders — one
  condition-invariant, one retaining the whole condition component — both do, so
  conditioned training alone cannot certify the encoder that survives evaluation;
* the per-probe z-score is invariant to affine rescaling of the same probe and erases
  per-probe level and scale unless anchors retain them (this says nothing about
  invariance across different waveforms, sensors or lift-offs, which are not affine
  rescalings of one another), scan-centering annihilates every per-scan constant, and
  the centre-minus-ring readout passes a centre defect through exactly.
-/
import Proofs.Foundation
import Proofs.Setup
import Proofs.Normalization
import Proofs.Geometry
import Proofs.Objective
import Proofs.Downstream
import Proofs.Ranking
import Proofs.ConditionLattice
import Proofs.PredictorClasses
import Proofs.BlockContracts
import Proofs.OptimizationDynamics
import Proofs.OperatorSpecs
import Proofs.OptimizerSpecs
import Proofs.LossGuarantees
import Proofs.TimeAlignment
import Proofs.SpatialContrast
import Proofs.DataProcessing
import Proofs.PipelineSpec
import Proofs.FourierShift
import Proofs.Identifiability
import Proofs.WedgeBank
