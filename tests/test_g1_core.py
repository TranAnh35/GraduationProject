"""Hợp đồng lõi G1: tokenizer 129 kênh, predictor không c_B, pairs, feature.

Chạy bằng env có torch (env `ndt`); CI không torch chỉ chạy 4 gate nhanh ở
AGENTS.md (gates.yml), file này không nằm trong danh sách đó.
"""
import glob
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from src.configs.config import arm_config  # noqa: E402
from src.data.pairs import build_pairs  # noqa: E402
from src.data.split import split_by_k  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402
from src.models.predictor import CrossConditionPredictor  # noqa: E402
from src.models.tokenizer import LocalContrastTokenizer  # noqa: E402


class TestTokenizer129(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tok = LocalContrastTokenizer()
        self.x = torch.randn(3, 5, 5, 128)

    def test_token_features_129_and_shapes(self):
        feats = self.tok.token_features(self.x)
        self.assertEqual(tuple(feats.shape), (3, 25, 129))
        tokens, pos = self.tok(self.x)
        self.assertEqual(tuple(tokens.shape), (3, 25, 64))
        self.assertEqual(tuple(pos.shape), (3, 25, 64))

    def test_common_positive_scale_invariance(self):
        # Nhân toàn patch với hằng số dương: dấu không đổi, thang ptp(nền) nhân
        # theo, waveform chuẩn hoá và log-biên độ đều bất biến.
        a = self.tok.token_features(self.x)
        b = self.tok.token_features(3.0 * self.x)
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    def test_common_positive_scale_preserves_log_amplitude(self):
        a = self.tok.amplitude_log_ratio(self.x)
        b = self.tok.amplitude_log_ratio(3.0 * self.x)
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)

    def test_polarity_canonicalization_from_patch_background(self):
        # Đảo dấu toàn patch (kiểu TMR ngược cực): dấu theo đỉnh của nền trong
        # patch lật theo, waveform đã chuẩn hoá trùng khớp, token bất biến.
        a = self.tok.token_features(self.x)
        b = self.tok.token_features(-self.x)
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


class TestPredictorNoCondition(unittest.TestCase):
    def test_forward_without_condition_token(self):
        pred = CrossConditionPredictor()
        ctx = torch.randn(2, 16, 64)
        pos = torch.randn(2, 9, 64)
        out = pred(ctx, pos)
        self.assertEqual(tuple(out.shape), (2, 9, 64))
        import inspect
        self.assertNotIn("condition_token", inspect.signature(pred.forward).parameters)


class TestModelArmsAndFeatures(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(4, 5, 5, 128)

    def test_each_arm_forward_backward_finite(self):
        for arm in ("A0", "A1", "A2", "A3", "A4", "C0", "C1"):
            with self.subTest(arm=arm):
                m = CrossConditionJEPA(arm_config(arm, epochs=1))
                out = m(self.x, self.x * 1.1, scan_id=torch.tensor([0, 0, 1, 1]))
                self.assertTrue(torch.isfinite(out["total_loss"]))
                out["total_loss"].backward()

    def test_suff_and_care_only_when_weighted(self):
        m1 = CrossConditionJEPA(arm_config("A1", epochs=1))
        out = m1(self.x, self.x)
        self.assertEqual(float(out["suff_loss"]), 0.0)
        m3 = CrossConditionJEPA(arm_config("A3", suff_weight=0.1, epochs=1))
        self.assertGreater(float(m3(self.x, self.x)["suff_loss"]), 0.0)
        m4 = CrossConditionJEPA(arm_config("A4", epochs=1))
        self.assertGreater(float(m4(self.x, self.x)["care_loss"]), 0.0)

    def test_extract_features_is_center_diff(self):
        m = CrossConditionJEPA(arm_config("A1", epochs=1))
        m.eval()
        with torch.no_grad():
            h = m.encode_all(self.x)
            expected = torch.cat([h[:, 0], h[:, 0] - h[:, 1:].mean(dim=1)], dim=-1)
            got = m.extract_features(self.x)
        torch.testing.assert_close(got, expected)
        self.assertEqual(tuple(got.shape), (4, 128))

    def test_controls_change_target(self):
        m = CrossConditionJEPA(arm_config("A1", epochs=1))
        real = m(self.x, self.x, control="real")["target_signal"]
        const = m(self.x, self.x, control="const")["target_signal"]
        # const: mọi hàng bằng nhau (mean của batch)
        torch.testing.assert_close(const[0], const[1])
        self.assertFalse(torch.allclose(real, const))


class TestPairCensus(unittest.TestCase):
    def test_pool_counts_112_16_96(self):
        files = sorted(glob.glob(str(REPO / "data" / "**" / "*.tdms"), recursive=True))
        files = [f for f in files if not f.endswith("_index.tdms")]
        pool = split_by_k(files)["source_pool"]
        pairs = build_pairs(pool)
        self.assertEqual(len(pairs), 224)
        from collections import Counter
        self.assertEqual(dict(Counter(p["family"] for p in pairs)), {"S": 112, "C": 16, "M": 96})


if __name__ == "__main__":
    unittest.main(verbosity=2)
