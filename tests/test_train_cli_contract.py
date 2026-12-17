"""Hợp đồng CLI cho `src/train.py` — đường chạy duy nhất của rebuild.

Sau cắt tỉa 2026-12-17 (không còn arm/control):
1. Mặc định train theo LOCO fold (`--fold 0`: 14 train / 2 val), không train
   trên file val hay test; `-1` chỉ dùng cho run cuối trên cả pool 16 file.
2. Cờ cơ chế còn lại là `--no-ema` / `--no-vicreg`; mọi cờ của kiến trúc cũ
   (`--arm`, `--control`, `--lambda-suff`, `--tokenizer_arch`, ...) bị argparse
   từ chối, không âm thầm chạy một biến thể khác.
3. `train.py` không còn đường pretrain trên mọi file (`all_files`).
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
from src.data.split import split_by_k  # noqa: E402


class TestRebuildCLIContract(unittest.TestCase):
    def test_defaults_are_full_pool_single_objective(self):
        a = train.parse_args([])
        self.assertEqual(a.epochs, 12)
        self.assertEqual(a.fold, 0)
        self.assertEqual(a.seed, 42)
        self.assertFalse(a.no_ema)
        self.assertFalse(a.no_vicreg)
        # Khái niệm arm/control đã bị xoá cùng các thí nghiệm sinh ra chúng
        for gone in ("arm", "control", "lambda_suff"):
            self.assertFalse(hasattr(a, gone), gone)

    def test_mechanism_flags_map_to_config(self):
        cfg = train.build_config(train.parse_args([]))
        self.assertTrue(cfg.use_ema_target)
        self.assertTrue(cfg.use_vicreg)
        cfg = train.build_config(train.parse_args(["--no-ema", "--no-vicreg"]))
        self.assertFalse(cfg.use_ema_target)
        self.assertFalse(cfg.use_vicreg)

    def test_deleted_legacy_flags_rejected(self):
        for flag, value in (("--arm", "A1"),
                            ("--control", "const"),
                            ("--lambda-suff", "0.1"),
                            ("--tokenizer_arch", "wiener_rtf"),
                            ("--use_condition_token", "true"),
                            ("--condition_modulation", "adaln"),
                            ("--pretrain_scope", "all_files"),
                            ("--split_mode", "cross_specimen"),
                            ("--inv_weight", "0.1")):
            with self.subTest(flag=flag):
                with self.assertRaises(SystemExit):
                    train.parse_args([flag, value])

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
