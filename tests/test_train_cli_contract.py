"""Hợp đồng CLI cho `src/train.py` đường rebuild (G1).

Thay thế bản cũ (pin các cờ của kiến trúc exp70/c_B đã xoá). Gói này đảm bảo:
1. Mặc định là arm A1 trên toàn bộ pool 16 file (`--fold -1`), không train trên test.
2. Mỗi arm dựng đúng cờ regularizer của PLAN.md mục 5.3; A3 sweep λ_s.
3. Cờ của kiến trúc cũ (`--use_condition_token`, `--tokenizer_arch`, ...) bị
   argparse từ chối, không âm thầm chạy một biến thể khác.
4. `train.py` không còn đường pretrain trên mọi file (`all_files`).
"""
import glob
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch  # noqa: E402,F401  (train.py pulls torch at import time)

from src import train  # noqa: E402
from src.configs.config import arm_config  # noqa: E402
from src.data.split import split_by_k  # noqa: E402


class TestRebuildCLIContract(unittest.TestCase):
    def test_defaults_are_a1_full_pool(self):
        a = train.parse_args([])
        self.assertEqual(a.arm, "A1")
        self.assertEqual(a.control, "real")
        self.assertEqual(a.fold, -1)
        self.assertEqual(a.epochs, 12)
        self.assertIsNone(a.lambda_suff)

    def test_arm_presets_match_plan(self):
        a0 = arm_config("A0")
        self.assertFalse(a0.use_ema_target)
        self.assertFalse(a0.use_vicreg)
        self.assertEqual(a0.sigreg_weight, 0.0)
        self.assertEqual(a0.suff_weight, 0.0)

        a1 = arm_config("A1")
        self.assertTrue(a1.use_ema_target)
        self.assertTrue(a1.use_vicreg)

        a2 = arm_config("A2")
        self.assertFalse(a2.use_ema_target)
        self.assertFalse(a2.use_vicreg)
        self.assertGreater(a2.sigreg_weight, 0.0)

        for lam in (0.03, 0.1, 0.3):
            self.assertEqual(arm_config("A3", suff_weight=lam).suff_weight, lam)
        self.assertGreater(arm_config("A4").care_weight, 0.0)

    def test_deleted_legacy_flags_rejected(self):
        for flag, value in (("--tokenizer_arch", "wiener_rtf"),
                            ("--use_condition_token", "true"),
                            ("--condition_modulation", "adaln"),
                            ("--pretrain_scope", "all_files"),
                            ("--split_mode", "cross_specimen"),
                            ("--inv_weight", "0.1")):
            with self.subTest(flag=flag):
                with self.assertRaises(SystemExit):
                    train.parse_args([flag, value])

    def test_invalid_arm_and_control_rejected(self):
        with self.assertRaises(SystemExit):
            train.parse_args(["--arm", "A9"])
        with self.assertRaises(SystemExit):
            train.parse_args(["--control", "bogus"])

    def test_fold_selection_sizes(self):
        files = sorted(glob.glob(str(REPO / "data" / "**" / "*.tdms"), recursive=True))
        files = [f for f in files if not f.endswith("_index.tdms")]
        pool = split_by_k(files)["source_pool"]
        tr, val = train.select_train_files(pool, -1)
        self.assertEqual((len(tr), len(val)), (16, 0))
        tr, val = train.select_train_files(pool, 0)
        self.assertEqual((len(tr), len(val)), (14, 2))
        self.assertTrue(set(tr).isdisjoint(val))
        with self.assertRaises(ValueError):
            train.select_train_files(pool, 8)

    def test_train_py_has_no_all_files_path(self):
        src = (REPO / "src" / "train.py").read_text(encoding="utf-8")
        self.assertNotIn("pretrain_scope", src)
        self.assertNotIn('"all_files"', src)
        self.assertNotIn("CrossConditionTrainer", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
