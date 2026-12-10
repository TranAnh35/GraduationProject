/-
# PECT-JEPA: a formal layer for the direction decision

This development does not formalise the physics of pulsed eddy current testing.  It formalises
the *decision* the project has to make with its data, in five steps that match the five
questions the project asks:

| module | question it answers |
|---|---|
| `Proofs/Setup.lean`         | what the measurement design is, and why the label cannot come from the condition |
| `Proofs/Normalization.lean` | which information each preprocessing contract provably destroys |
| `Proofs/Geometry.lean`      | whether a token can ever see the object at all |
| `Proofs/Objective.lean`     | what a masked-prediction objective can and cannot learn on this data |
| `Proofs/Downstream.lean`    | which downstream metric answers which question, and how they disagree |
| `Proofs/Ranking.lean`       | which of the four input contracts survives the necessary conditions |

The one-line result:

* the label is a function of the specimen, and there are three specimens;
* every normalisation in the project divides by a per-scan quantity, so none can preserve
  absolute amplitude, and the only quantities left are ratios;
* the 5 x 5 star samples at 15 defect radii, so the covering-radius obstruction leaves a blind
  position, and the 3D token is 1 px narrower than the object, so no token holds it whole;
* the risk minimiser of a condition-conditioned predictor is the condition response plus the
  specimen mean, hence a function of the condition alone, hence provably unable to decode a
  specimen label — the observed `LP PixAUC ≈ 0.51`;
* the prediction residual is condition-invariant and specimen-sufficient — where the signal is;
* a variance floor of 1 above a signal variance below 9/10000 forces at least 99.91 % nuisance
  per retained direction — what the measured sensor-LOSO decoding (0.92–0.96) shows;
* of the four contracts only `cross_condition`'s input satisfies surface coverage, object
  resolution and target resolution, so its empirical failure must be attributed to the
  objective, not to the input.
-/
import Proofs.Setup
import Proofs.Normalization
import Proofs.Geometry
import Proofs.Objective
import Proofs.Downstream
import Proofs.Ranking
