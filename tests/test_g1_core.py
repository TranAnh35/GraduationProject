"""Hợp đồng lõi đường rebuild: tokenizer 129 kênh, predictor không c_B, cặp S/C/M.

Chạy bằng env có torch (env `ndt`); CI không torch chỉ chạy 4 gate nhanh ở
AGENTS.md (gates.yml), file này không nằm trong danh sách đó.
"""
import glob
import inspect
import sys
import unittest
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402

from src.configs.config import CrossConditionConfig  # noqa: E402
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
        # Kênh cuối của token_features là log(ptp(x_p)/ptp(b)): cả tử lẫn mẫu
        # đều nhân theo hằng số dương nên tỷ lệ bất biến.
        a = self.tok.token_features(self.x)[..., -1]
        b = self.tok.token_features(3.0 * self.x)[..., -1]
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
        self.assertNotIn("condition_token", inspect.signature(pred.forward).parameters)


class TestModelForwardAndFeatures(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(4, 5, 5, 128)

    def test_forward_backward_finite_default_and_ablation_flags(self):
        for cfg in (
            CrossConditionConfig(epochs=1),
            CrossConditionConfig(epochs=1, use_ema_target=False),
            CrossConditionConfig(epochs=1, use_vicreg=False),
            CrossConditionConfig(epochs=1, use_ema_target=False, use_vicreg=False),
        ):
            with self.subTest(ema=cfg.use_ema_target, vicreg=cfg.use_vicreg):
                m = CrossConditionJEPA(cfg)
                out = m(self.x, self.x * 1.1, scan_id=torch.tensor([0, 0, 1, 1]))
                self.assertTrue(torch.isfinite(out["total_loss"]))
                for key in ("pred_loss", "var_loss", "cov_loss", "vicreg_loss"):
                    self.assertIn(key, out)
                # Các head thử nghiệm (L_suff, CARE) đã bị xoá: không còn key
                self.assertNotIn("suff_loss", out)
                self.assertNotIn("care_loss", out)
                out["total_loss"].backward()

    def test_vicreg_off_zeroes_only_vicreg_terms(self):
        m = CrossConditionJEPA(CrossConditionConfig(epochs=1, use_vicreg=False))
        out = m(self.x, self.x)
        self.assertEqual(float(out["vicreg_loss"]), 0.0)
        self.assertGreater(float(out["pred_loss"]), 0.0)

    def test_forward_has_no_condition_or_control_arguments(self):
        params = inspect.signature(CrossConditionJEPA.forward).parameters
        for gone in ("condition_token", "c_b", "control", "scan_id_b"):
            self.assertNotIn(gone, params)

    def test_ema_target_tracks_only_when_enabled(self):
        m = CrossConditionJEPA(CrossConditionConfig(epochs=1, use_ema_target=True))
        before = [p.detach().clone() for p in m.target_encoder.parameters()]
        with torch.no_grad():
            for p in m.context_encoder.parameters():
                p.add_(0.01)
        m.update_target_encoder(momentum=0.5)
        for p_tgt, p_old in zip(m.target_encoder.parameters(), before):
            self.assertFalse(torch.equal(p_tgt, p_old))

        m2 = CrossConditionJEPA(CrossConditionConfig(epochs=1, use_ema_target=False))
        before2 = [p.detach().clone() for p in m2.target_encoder.parameters()]
        m2.update_target_encoder(momentum=0.5)
        for p_tgt, p_old in zip(m2.target_encoder.parameters(), before2):
            torch.testing.assert_close(p_tgt, p_old)

    def test_extract_features_is_center_diff(self):
        m = CrossConditionJEPA(CrossConditionConfig(epochs=1))
        m.eval()
        with torch.no_grad():
            h = m.encode_all(self.x)
            expected = torch.cat([h[:, 0], h[:, 0] - h[:, 1:].mean(dim=1)], dim=-1)
            got = m.extract_features(self.x)
        torch.testing.assert_close(got, expected)
        self.assertEqual(tuple(got.shape), (4, 128))


class TestPairCensus(unittest.TestCase):
    def test_pool_counts_112_16_96(self):
        files = sorted(glob.glob(str(REPO / "data" / "**" / "*.tdms"), recursive=True))
        files = [f for f in files if not f.endswith("_index.tdms")]
        pool = split_by_k(files)["source_pool"]
        pairs = build_pairs(pool)
        self.assertEqual(len(pairs), 224)
        self.assertEqual(dict(Counter(p["family"] for p in pairs)), {"S": 112, "C": 16, "M": 96})


if __name__ == "__main__":
    unittest.main(verbosity=2)
