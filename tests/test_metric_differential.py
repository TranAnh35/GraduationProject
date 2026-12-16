"""Differential tests: the hand-written metrics must agree with scikit-learn.

`metrics.py` implements IoU / Dice / precision / recall / max-F1 and the AP-AUC
envelope by hand.  Every headline number in this repository flows through those
functions, so a silent arithmetic drift would corrupt a whole result table while
the rest of the suite stays green.  Here the same numbers are recomputed with
scikit-learn (an independent implementation) on randomised inputs.

Deliberate divergences are asserted, not papered over:
  - on an all-negative slice both IoU and Dice are 1.0 here (vacuous truth) while
    scikit-learn with zero_division=0 reports 0.0; the repository convention wins
    and is pinned below.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, jaccard_score, precision_score, recall_score

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.evaluation.estimator import (  # noqa: E402
    compute_dense_segmentation_metrics,
    compute_max_f1,
    evaluate_dense_anomaly,
)


def reference_metrics(y_true, y_pred):
    return {
        "iou": float(jaccard_score(y_true, y_pred, zero_division=0)),
        "dice": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "fpr": float(
            np.sum((y_pred == 1) & (y_true == 0)) / max(np.sum(y_true == 0), 1)
        ),
    }


class TestSegmentationDifferential(unittest.TestCase):
    def test_matches_sklearn_on_random_masks(self):
        rng = np.random.RandomState(20261209)
        compared = 0
        for _ in range(40):
            n = int(rng.randint(8, 80))
            scores = rng.rand(n)
            truth = (rng.rand(n) < 0.35).astype(int)
            threshold = float(rng.rand())

            got = compute_dense_segmentation_metrics(scores, truth, threshold=threshold)
            pred = (scores >= threshold).astype(int)
            if got["tp"] + got["fp"] + got["fn"] == 0:
                continue  # empty intersection: convention diverges on purpose (below)
            want = reference_metrics(truth, pred)
            compared += 1
            for key in ("iou", "dice", "precision", "recall", "fpr"):
                self.assertAlmostEqual(
                    got[key], want[key], places=4,
                    msg=f"{key}: hand-written {got[key]} vs sklearn {want[key]}",
                )
        self.assertGreater(compared, 20, "too few comparable random cases")

    def test_empty_intersection_convention_is_pinned(self):
        """No predicted and no true positives: IoU/Dice are 1.0 here, 0.0 in sklearn."""
        scores = np.zeros(10)
        truth = np.zeros(10, dtype=int)
        got = compute_dense_segmentation_metrics(scores, truth, threshold=0.5)
        self.assertEqual((got["tp"], got["fp"], got["fn"]), (0, 0, 0))
        self.assertEqual(got["iou"], 1.0)
        self.assertEqual(got["dice"], 1.0)
        self.assertEqual(jaccard_score(truth, (scores >= 0.5).astype(int), zero_division=0), 0.0)

    def test_dense_anomaly_reuses_the_same_segmentation_numbers(self):
        rng = np.random.RandomState(11)
        scores = rng.rand(20, 20)
        truth = (rng.rand(20, 20) < 0.2).astype(int)
        result = evaluate_dense_anomaly(scores, truth, threshold=0.6)
        direct = compute_dense_segmentation_metrics(scores, truth, threshold=0.6)
        for key in ("iou", "dice", "precision", "recall", "fpr"):
            self.assertAlmostEqual(result.to_dict()[key], direct[key], places=6)


class TestMaxF1Differential(unittest.TestCase):
    def _exhaustive_max_f1(self, scores, truth):
        best = 0.0
        for tau in np.unique(scores):
            pred = (scores >= tau).astype(int)
            best = max(best, float(f1_score(truth, pred, zero_division=0)))
        return best

    def test_never_exceeds_the_exhaustive_optimum(self):
        rng = np.random.RandomState(5)
        for _ in range(25):
            n = int(rng.randint(10, 120))
            scores = rng.rand(n)
            truth = (rng.rand(n) < 0.4).astype(int)
            if truth.sum() == 0:
                continue
            hand, threshold = compute_max_f1(scores, truth)
            self.assertIsNotNone(hand)
            self.assertLessEqual(
                hand, self._exhaustive_max_f1(scores, truth) + 1e-12,
                "max-F1 over the percentile grid cannot beat the exhaustive maximum",
            )
            self.assertGreaterEqual(hand, 0.0)
            self.assertLessEqual(hand, 1.0)

    def test_separated_classes_hit_the_optimum(self):
        truth = np.array([0] * 50 + [1] * 50)
        scores = np.concatenate([np.linspace(0.0, 0.4, 50), np.linspace(0.6, 1.0, 50)])
        hand, _ = compute_max_f1(scores, truth)
        self.assertAlmostEqual(hand, 1.0, places=6)
        self.assertAlmostEqual(hand, self._exhaustive_max_f1(scores, truth), places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
