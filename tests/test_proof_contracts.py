"""Contracts binding the Lean development in `proofs/` to the Python implementation.

Before this file existed, nothing in the repository compared a theorem with the code
that is supposed to instantiate it: the proofs filtered ideas but never constrained a
function, so a theorem and the implementation could drift apart silently (the v1
`proofs/README.md` did exactly that and nobody noticed).

Each test names its theorem. Two kinds of check:

  * numeric constants - the Lean constants must be the same numbers the code uses,
    so changing `grid_size` (or the canonical 270 px side) fails here instead of
    quietly invalidating `star_blind`;
  * behavioural instances - the code must exhibit the property the theorem states
    (`na_fill_zero_inverts`, `per_scan_divisor_loses_amplitude`,
    `gain_identifiable_on_background`, `pixel_metric_disagrees_with_detection`).
"""

import json
import re
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.waveform_io import normalize_waveforms, normalize_waveforms_linear  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    GroundTruthObject,
    ObjectCandidate,
    compute_confidence_ranked_object_ap,
    evaluate_dense_anomaly,
)

LEAN = REPO / "proofs" / "Proofs"
DEF_RE = r"def\s+{name}\s*:\s*(?:ℝ|ℕ)\s*:=\s*([0-9]+(?:\s*/\s*[0-9]+)?)"

# Theorems this file claims to enforce. A rename or deletion in Lean fails the test.
ENFORCED_THEOREMS = (
    "starPitch_is_15_radii",
    "defectDiameter_is_twice_radius",
    "only_cross_condition_admissible",
    "na_fill_zero_inverts",
    "per_scan_divisor_loses_amplitude",
    "gain_identifiable_on_background",
    "pixel_metric_disagrees_with_detection",
    # Current star-patch contract (Geometry section 5 / Ranking section 4).
    "centre_lattice_within",
    "reference_defect_contains_centre",
    "centre_lattice_misses_smallest",
    "largest_defect_within_patch_span",
    "current_star_patch_profile",
    "wedgeBank3_partition",
    # Epsilon-robust counterparts (interaction / stability).
    "minimiser_with_interaction",
    "interaction_minimiser_close",
    "additive_minimiser_excess_risk_le",
    "residInt_separated",
    "residInt_condition_drift_le",
    "variance_floor_leak_quantity_robust",
    "normalizeByPeak_close",
    "pipelineNorm_close",
    # Tokenizer / pipeline operator contracts (BlockContracts, OperatorSpecs, PipelineSpec).
    # Behavioural mirrors: TestPopulationZScoreContract below (numpy zscore path) and
    # test_model_contract.py::test_patch_polarity_invariance (patchSign/alignPatchByCenter).
    "zscore_affine",
    "zscore_amplitude_lost",
    "recover_of_zscore",
    "alignByPeak_neg",
    "patchSign_neg",
    "alignPatchByCenter_neg",
    "pipelineNorm_affine",
    "normalizeByPeak_scale",
    "peak_normalize_recover",
    "peak_normalize_injective",
    "batchCenter_of_large",
    "batchCenter_of_small",
    "centerDiffField_affine_eq_zero",
    # Loss / training contracts (LossGuarantees, OptimizerSpecs) — spec level,
    # gated by pred_loss_type/sigreg_weight switches in config.
    "normalizedL1_affine",
    "sigregFinite_eq_zero_iff",
    "adamStep_zero_beta",
    # Data / split structure (DataProcessing, ConditionLattice, Identifiability).
    "linear_resample_kernel_nontrivial",
    "pair_strata_partition",
    "protocol_test_forces_unseen",
    "factorial_specimen_diff",
    "additive_of_mixedDiff_zero",
    # Foundation: fundamental equation, composed-pipeline separation laws,
    # blind optimisation domain, anchor recovery, zero-curvature reachability.
    "obs_specimen_diff_close",
    "factorial_mean_decomp",
    "mean_interaction_le",
    "Pipeline.run_separation_requires_tokenizer",
    "Pipeline.encode_separation_requires_tokenizer",
    "augTok_ne_of_anchor_ne",
    "augTok_ne_imp",
    "blind_domain_characterization",
    "conditioned_solution_set_not_identified",
    "zToken_determines_waveform",
    "zero_curvature_never_learns",
    # L0 JEPA problem on information maps + L1 tokenizer kernel/locality + readout.
    "jepaRisk_prediction_ceiling_ctx",
    "jepaRisk_prediction_ceiling_info",
    "jepaRisk_eq_zero_iff",
    "zscore_eq_of_affine",
    "affine_of_zscore_eq",
    "deltaGlobal_dependsOnly",
    "deltaLocal_dependsOnly_univ",
    "cornerSet_card",
    "zToken_separates_affine_class",
    "affine_latent_linearly_decodable",
    "decodable_separates",
    "pair_diff_condition_close",
    "summary_anchors_do_not_determine",
    "conditioned_zero_not_decodable",
    "wdOnly_iterate",
    "rectangle_composition_close",
    "cross_specimen_floor",
    "bgResidual_additive_invariant",
    "ratioFeat_scale_invariant",
    "relative_anchor_affine_invariant",
    "anchor_pair_asymmetry",
    "rectangle_residual_eq",
    "rectLoss_eq_zero_iff_additive",
    "rectangle_zero_predicts_unseen_combo",
    "pairwise_rectangle_closure_additive",
    "cell_diff_close",
    "specimen_changing_floor",
    "rectSum_eq_zero_iff",
    "rectSum_eq_zero_of_additive2",
    "rectLoss4_eq_zero_iff_additive",
    "unifiedRisk_nonneg",
    "unifiedRisk_eq_zero_iff",
    # Pair census on the 3x3x3x3 factorial (Foundation "Pair census" section).
    "allowedPair_count",
    "specimenAnchoredPair_count",
    "conditionAnchoredPair_count",
    "allowedPair_specimenChanging_count",
)


def lean_value(name, filename):
    """Numeric value of `def <name> : ℝ|ℕ := <int or a/b>` in one Lean file."""
    text = (LEAN / filename).read_text(encoding="utf-8")
    match = re.search(DEF_RE.format(name=re.escape(name)), text)
    if match is None:
        raise AssertionError(f"{name} not found in proofs/Proofs/{filename}")
    return Fraction(match.group(1).replace(" ", ""))


class TestLeanConstantsBindCode(unittest.TestCase):
    """`star_blind` and `starPitch_is_15_radii` are only about this dataset geometry."""

    def test_star_pitch_identity_survives_config_changes(self):
        target_side = lean_value("targetSide", "Ranking.lean")
        star_pitch = lean_value("starPitch", "Geometry.lean")
        defect_radius = lean_value("defectRadius", "Geometry.lean")
        defect_diameter = lean_value("defectDiameter", "Geometry.lean")

        grid_size = CrossConditionConfig().grid_size
        self.assertEqual(target_side, 270)
        self.assertEqual(defect_diameter, 2 * defect_radius)
        self.assertEqual(star_pitch, 15 * defect_radius)
        # 25 star probes spanning the canonical 270 px side at grid_size=5.
        self.assertEqual(
            star_pitch, Fraction(target_side, grid_size - 1),
            "Lean star pitch no longer equals the pitch the code samples: "
            "re-derive star_blind for the new grid before trusting it",
        )

    def test_current_star_patch_constants_bind_code(self):
        """patchStride / star radii / defect diameter range are the code's, not free numbers.

        Changing `training.grid_stride` in pipeline.json, the config defaults, or the specimen
        defect diameters must fail here instead of silently invalidating the centre-lattice
        coverage theorems of Geometry section 5.
        """
        config = CrossConditionConfig()
        pipeline = json.loads((REPO / "src" / "configs" / "pipeline.json").read_text(encoding="utf-8"))
        self.assertEqual(lean_value("patchStride", "Geometry.lean"), config.grid_stride)
        self.assertEqual(lean_value("patchStride", "Geometry.lean"), pipeline["training"]["grid_stride"])
        radii = [lean_value(f"currentStarR{i}", "Geometry.lean") for i in (1, 2, 3)]
        self.assertEqual(radii, [Fraction(r) for r in config.star_radii])

        features = json.loads(
            (REPO / "data" / "ground_truth" / "specimen_mask_features.json").read_text(encoding="utf-8")
        )
        diameters_mm = [f["diameter"] for s in features for f in s["features"] if f.get("diameter")]
        # 10 mm == 9 px at the acquisition pitch (Geometry.defectRadius).
        self.assertEqual(
            lean_value("defectDiameterMinPx", "Geometry.lean"),
            Fraction(str(min(diameters_mm))) * Fraction(9, 10),
        )
        self.assertEqual(
            lean_value("defectDiameterMaxPx", "Geometry.lean"),
            Fraction(str(max(diameters_mm))) * Fraction(9, 10),
        )

    def test_every_enforced_theorem_still_exists(self):
        source = "\n".join(p.read_text(encoding="utf-8") for p in sorted(LEAN.glob("*.lean")))
        missing = [name for name in ENFORCED_THEOREMS if f"theorem {name}" not in source]
        self.assertEqual(missing, [], f"theorem(s) gone from proofs/: {missing}")


class TestNaFillZeroInverts(unittest.TestCase):
    """A class-absent slice reports NA, never 0, so it cannot be ranked as a failure."""

    def test_single_class_slice_is_na(self):
        scores = np.linspace(0.0, 1.0, 100).reshape(10, 10)
        result = evaluate_dense_anomaly(scores, np.zeros((10, 10), dtype=int))
        self.assertFalse(result.has_both_classes)
        self.assertIsNone(result.roc_auc)
        self.assertIsNone(result.pr_auc)
        self.assertIsNone(result.average_precision)
        # `ap_chance` is the chance baseline, not an AP value to fill in.
        self.assertEqual(result.ap_chance, 0.0)
        self.assertIsNone(result.to_dict()["pr_auc"], "a JSON table must carry null, not 0.0")

    def test_two_class_slice_reports_a_value(self):
        scores = np.linspace(0.0, 1.0, 100).reshape(10, 10)
        truth = np.zeros((10, 10), dtype=int)
        truth[:5, :] = 1
        result = evaluate_dense_anomaly(scores, truth)
        self.assertTrue(result.has_both_classes)
        self.assertIsNotNone(result.pr_auc)


class TestPerScanDivisorLosesAmplitude(unittest.TestCase):
    """A per-sample divisor erases per-probe gain; a file-wide constant keeps it."""

    def setUp(self):
        rng = np.random.RandomState(3)
        x = rng.randn(4, 128)
        x[0] = 0.1 * rng.randn(128)  # probe 0 is never the global maximum
        self.x = x
        self.scaled = x.copy()
        self.scaled[0] *= 3.0
        self.assertGreater(np.max(np.abs(self.scaled)), np.max(np.abs(self.x)) - 1e-12)

    def test_per_sample_peak_is_invariant_to_probe_gain(self):
        before = normalize_waveforms_linear(self.x, "per_sample_peak")
        after = normalize_waveforms_linear(self.scaled, "per_sample_peak")
        np.testing.assert_allclose(before[0], after[0], atol=1e-5)

    def test_min_max_is_invariant_to_probe_gain(self):
        before = normalize_waveforms_linear(self.x, "min_max")
        after = normalize_waveforms_linear(self.scaled, "min_max")
        np.testing.assert_allclose(before[0], after[0], atol=1e-5)

    def test_file_peak_preserves_probe_amplitude(self):
        before = normalize_waveforms_linear(self.x, "file_peak")
        after = normalize_waveforms_linear(self.scaled, "file_peak")
        self.assertFalse(
            np.allclose(before[0], after[0], atol=1e-6),
            "file_peak must keep the 3x probe contrast (gain_identifiable_on_background)",
        )
        np.testing.assert_allclose(after[0], 3.0 * before[0], atol=1e-5)


class TestPopulationZScoreContract(unittest.TestCase):
    """`zscore_affine` / `zscore_amplitude_lost`: the z-score (population std, as in
    Lean `popVar` and the tokenizer's `correction=0`) is invariant to a positive
    affine rescaling of the same probe and erases its absolute amplitude."""

    def setUp(self):
        rng = np.random.RandomState(7)
        self.x = rng.randn(4, 128) * np.linspace(0.5, 2.0, 4)[:, None] + 3.0

    def test_affine_rescaling_is_invariant(self):
        scaled = 2.5 * self.x + 1.7
        np.testing.assert_allclose(
            normalize_waveforms(scaled, "zscore"),
            normalize_waveforms(self.x, "zscore"),
            atol=1e-5,
        )

    def test_nonaffine_pair_is_separated_by_zscore(self):
        # `affine_of_zscore_eq` (backward kernel): a non-affine pair (here y = x^2
        # elementwise on a shifted probe) must not share the same z-score.
        y = self.x.copy()
        y[1] = (self.x[1] - 3.0) ** 2
        before = normalize_waveforms(self.x, "zscore")[1]
        after = normalize_waveforms(y, "zscore")[1]
        self.assertFalse(np.allclose(before, after, atol=1e-5))

    def test_probe_amplitude_is_erased_by_zscore(self):
        # Doubling one probe's gain (a = 2, b = 0) must vanish under zscore, unlike
        # file_peak (TestPerScanDivisorLosesAmplitude.test_file_peak_preserves_probe_amplitude).
        scaled = self.x.copy()
        scaled[1] *= 2.0
        np.testing.assert_allclose(
            normalize_waveforms(scaled, "zscore")[1],
            normalize_waveforms(self.x, "zscore")[1],
            atol=1e-5,
        )


class TestSummaryAnchorsUndetermined(unittest.TestCase):
    """`summary_anchors_do_not_determine`: probes (0,2) and (-2,0) share z-score,
    mean-square energy and span, but differ in mean — the implemented summary
    anchors cannot distinguish them, exact mean/std anchors can."""

    def test_counterexample_pair(self):
        x = np.array([[0.0, 2.0]])
        y = np.array([[-2.0, 0.0]])
        zx = normalize_waveforms(x, "zscore")
        zy = normalize_waveforms(y, "zscore")
        np.testing.assert_allclose(zx, zy, atol=1e-12)
        self.assertAlmostEqual(float(np.mean(x ** 2)), float(np.mean(y ** 2)), places=12)
        self.assertAlmostEqual(float(x.max() - x.min()), float(y.max() - y.min()), places=12)
        self.assertNotAlmostEqual(float(x.mean()), float(y.mean()), places=6)
        # exact anchors separate them
        self.assertFalse(np.allclose([x.mean(), x.std()], [y.mean(), y.std()]))


class TestCommonReferenceInvariance(unittest.TestCase):
    """`bgResidual_additive_invariant`, `ratioFeat_scale_invariant`,
    `relative_anchor_affine_invariant`: features computed against a same-scan
    background reference are unchanged by common additive shift / per-coordinate
    gain / common affine transform of probe and reference."""

    def setUp(self):
        rng = np.random.RandomState(5)
        self.x = rng.randn(128) + 2.0
        self.ref = rng.randn(128) + 1.0
        self.b = rng.randn(128)

    def test_bg_residual_additive_invariance(self):
        lhs = (self.x + self.b) - (self.ref + self.b)
        rhs = self.x - self.ref
        np.testing.assert_allclose(lhs, rhs, atol=1e-12)

    def test_ratio_feat_scale_invariance(self):
        a = np.abs(np.random.RandomState(6).randn(128)) + 0.5
        np.testing.assert_allclose(
            (a * self.x) / (a * self.ref), self.x / self.ref, atol=1e-12)

    def test_relative_anchor_affine_invariance(self):
        def rel_mean(x, ref):
            return (x.mean() - ref.mean()) / ref.std()
        x2 = 2.5 * self.x + 1.3
        r2 = 2.5 * self.ref + 1.3
        self.assertAlmostEqual(rel_mean(x2, r2), rel_mean(self.x, self.ref), places=12)

    def test_rectangle_composition_exact_under_additivity(self):
        # `rectangle_composition_close` at eps = 0 on a synthetic additive instance
        rng = np.random.RandomState(9)
        N = rng.randn(2, 4)
        S = rng.randn(3, 4)
        obs = lambda c, p: N[c] + S[p]
        pred = obs(0, 1) + obs(1, 0) - obs(0, 0)
        np.testing.assert_allclose(pred, obs(1, 1), atol=1e-12)


class TestTokenizerLocalityContract(unittest.TestCase):
    """`deltaGlobal_dependsOnly` / `deltaLocal_dependsOnly_univ`: the global-anchor
    contrast at probe i depends only on probe i and the corner reference set, while
    the local contrast depends on every other probe (masking integrity)."""

    CORNERS = [0, 4, 20, 24]

    @staticmethod
    def delta_global(e, i):
        return np.log1p(e[i]) - np.log1p(np.mean([e[j] for j in TestTokenizerLocalityContract.CORNERS]))

    @staticmethod
    def delta_local(e, i):
        others = [e[j] for j in range(25) if j != i]
        return np.log1p(e[i]) - np.log1p(np.mean(others))

    def setUp(self):
        rng = np.random.RandomState(3)
        self.e = rng.rand(25) + 0.1

    def test_global_anchor_ignores_noncorner_changes(self):
        e2 = self.e.copy()
        e2[7] *= 5.0  # neither probe 3 nor a corner
        self.assertAlmostEqual(
            self.delta_global(self.e, 3), self.delta_global(e2, 3), places=12)

    def test_local_contrast_reacts_to_other_probes(self):
        e2 = self.e.copy()
        e2[7] *= 5.0
        self.assertNotAlmostEqual(
            self.delta_local(self.e, 3), self.delta_local(e2, 3), places=6)


class TestFoundationBlindDomain(unittest.TestCase):
    """`blind_domain_characterization`: on a finite factorial instance, the blind
    predictor `g0(s) = s + mean(N)` attains the condition-variance floor
    `|P| * sum_c (N c - mean N)^2` and no blind predictor beats it."""

    def test_blind_optimum_and_floor(self):
        rng = np.random.RandomState(11)
        N = rng.randn(5)
        S = rng.randn(3)

        def risk(g):
            return float(sum((g(S[p]) - (N[c] + S[p])) ** 2 for p in range(3) for c in range(5)))

        g0 = lambda s: s + N.mean()
        floor = 3 * float(((N - N.mean()) ** 2).sum())
        self.assertAlmostEqual(risk(g0), floor, places=9)
        for _ in range(20):
            w, b = rng.randn(), rng.randn()
            self.assertLessEqual(risk(g0), risk(lambda s, w=w, b=b: w * s + b) + 1e-9)

    def test_zero_condition_variance_gives_zero_floor(self):
        N = np.full(4, 1.3)
        self.assertAlmostEqual(float(((N - N.mean()) ** 2).sum()), 0.0, places=12)


class TestAllowedPairCensus(unittest.TestCase):
    """`allowedPair_count` / `specimenAnchoredPair_count` /
    `conditionAnchoredPair_count`: on the real 81-file factorial, the number of
    directed pairs with at least one anchored factor (5184), the specimen-
    anchored sub-family the current dataset enumerates (2106) and the pure
    specimen-change pairs (162) must match the Lean census constants."""

    @staticmethod
    def _cells():
        from src.data.split import extract_file_metadata

        files = sorted(
            p for p in (REPO / "data").rglob("*.tdms")
            if not p.name.endswith("_index.tdms")
        )
        cells = set()
        for f in files:
            m = extract_file_metadata(str(f))
            cells.add((m["liftoff"], m["waveform"], m["sensor"], m["specimen"]))
        return cells

    def test_factorial_is_complete_3x3x3x3(self):
        cells = self._cells()
        self.assertEqual(len(cells), 81)
        for i, axis in enumerate(zip(*cells)):
            self.assertEqual(len(set(axis)), 3, f"factor {i} is not balanced")

    def test_pair_counts_match_lean(self):
        cells = sorted(self._cells())
        allowed = anchored = cond_anchored = 0
        for f in cells:
            for g in cells:
                if f == g:
                    continue
                shared = sum(a == b for a, b in zip(f, g))
                if shared == 0:
                    continue
                allowed += 1
                if f[3] == g[3]:
                    anchored += 1
                elif f[:3] == g[:3]:
                    cond_anchored += 1
        self.assertEqual(allowed, int(lean_value("allowedPairsTotal", "Foundation.lean")))
        self.assertEqual(anchored, int(lean_value("specimenAnchoredPairsTotal", "Foundation.lean")))
        self.assertEqual(cond_anchored, int(lean_value("conditionAnchoredPairsTotal", "Foundation.lean")))
        self.assertEqual(
            allowed - anchored,
            int(lean_value("allowedPairsTotal", "Foundation.lean"))
            - int(lean_value("specimenAnchoredPairsTotal", "Foundation.lean")),
        )


class TestPixelMetricDisagreesWithDetection(unittest.TestCase):
    """Pixel AP and object AP can point in opposite directions; never substitute one."""

    def test_small_defect_with_bright_sound_region(self):
        size = 40
        scores = np.zeros((size, size))
        truth = np.zeros((size, size), dtype=int)
        truth[9:12, 9:12] = 1          # 9 defect pixels at the centre
        scores[9:12, 9:12] = 0.3       # ... ranked *below* a large sound region
        scores[25:32, 5:12] = 0.9      # 49 false-positive pixels on sound metal

        pixel = evaluate_dense_anomaly(scores, truth, threshold=0.5)
        self.assertIsNotNone(pixel.pr_auc)
        self.assertLess(pixel.pr_auc, 0.4, "pixel AP should be poor for this ranking")

        candidates = {
            "scan-0": [
                ObjectCandidate(x=10.0, y=10.0, score=0.9),   # the real defect
                ObjectCandidate(x=28.0, y=8.0, score=0.5),    # the bright sound region
            ]
        }
        gts = {"scan-0": [GroundTruthObject(id="d0", x=10.0, y=10.0, radius_px=4.5)]}
        obj = compute_confidence_ranked_object_ap(candidates, gts)
        self.assertEqual(obj["object_ap"], 1.0)
        self.assertGreater(abs(obj["object_ap"] - pixel.pr_auc), 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
