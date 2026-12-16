"""Split-protocol contract tests for the rebuild path (`split_by_k`).

`split_by_k` là nơi duy nhất định nghĩa miền nguồn và phép chia test theo số
trục lệch k; một thay đổi âm thầm ở đây làm mất giá trị mọi số downstream.
Các test pin trên cây 81-file giả lập đúng naming convention
(3 sensor × 3 waveform × 3 liftoff × 3 specimen):

  source_pool : 16 file (2 mức đầu của mỗi trục)
  test        : 65 file chia k=1..4 -> 32/24/8/1
  LOCO        : 8 fold × (14 train / 2 val) trên source_pool

Cùng pin: fingerprint ổn định dưới đổi thứ tự file, fail cứng khi inventory
thiếu/trùng ô factorial hoặc metadata không parse được.
"""

import os
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data.split import (  # noqa: E402
    AXIS_LEVELS,
    BASE_LEVELS,
    EXPECTED_COUNTS_BY_K,
    extract_file_metadata,
    leave_one_cell_out,
    split_by_k,
)

SENSORS = ["Hall_Air_Core", "Hall_Pot_Core", "TMR"]
SPECIMENS = ["Corrosion", "Rivet_v1", "Rivet_v2"]
WAVEFORMS = ["Square", "Gaussian", "Chirp"]
LIFTOFFS = ["z1", "z2", "z3"]


def synthetic_files():
    files = []
    for spec in SPECIMENS:
        for sensor in SENSORS:
            for wf in WAVEFORMS:
                for z in LIFTOFFS:
                    files.append(f"data/{spec}/{sensor}_{wf}_{z}.tdms")
    return files


class TestSplitByK(unittest.TestCase):
    def setUp(self):
        self.files = synthetic_files()
        self.split = split_by_k(self.files)

    def test_dataset_geometry(self):
        self.assertEqual(len(self.files), 81)
        metas = [extract_file_metadata(f) for f in self.files]
        self.assertEqual({m["sensor"] for m in metas}, set(SENSORS))
        self.assertEqual({m["specimen"] for m in metas}, set(SPECIMENS))
        self.assertEqual({m["waveform"] for m in metas}, set(WAVEFORMS))
        self.assertEqual({m["liftoff"] for m in metas}, set(LIFTOFFS))

    def test_pool_and_test_counts_by_k(self):
        self.assertEqual(len(self.split["source_pool"]), 16)
        for k, expected in EXPECTED_COUNTS_BY_K.items():
            if k == 0:
                continue
            self.assertEqual(len(self.split["test"][f"k={k}"]), expected, f"k={k}")
        self.assertEqual(self.split["counts"]["source_pool"], 16)
        # 16 + 32 + 24 + 8 + 1 = 81, không sót không trùng
        all_test = [f for fps in self.split["test"].values() for f in fps]
        self.assertEqual(len(all_test), 65)
        self.assertEqual(len(set(all_test)), 65)
        self.assertTrue(set(all_test).isdisjoint(self.split["source_pool"]))
        self.assertEqual(set(all_test) | set(self.split["source_pool"]), set(self.files))

    def test_source_pool_is_base_levels(self):
        # Pool = tích Đề-các các mức base: mọi trục của mọi file pool phải
        # nằm trong BASE_LEVELS, và đủ 16 tổ hợp.
        combos = set()
        for fp in self.split["source_pool"]:
            meta = extract_file_metadata(fp)
            for axis in ("sensor", "waveform", "liftoff", "specimen"):
                self.assertIn(meta[axis], BASE_LEVELS[axis], f"{fp} lệch base ở {axis}")
            combos.add(tuple(meta[a] for a in ("sensor", "waveform", "liftoff", "specimen")))
        import itertools
        expected = set(itertools.product(*(BASE_LEVELS[a] for a in
                                          ("sensor", "waveform", "liftoff", "specimen"))))
        self.assertEqual(combos, expected)

    def test_single_axis_groups_have_eight_files_each(self):
        # test_by_single_axis: {tên trục: [file có đúng trục đó lệch base]}
        groups = self.split["test_by_single_axis"]
        self.assertEqual(set(groups), {"sensor", "waveform", "liftoff", "specimen"})
        for axis, fps in groups.items():
            self.assertEqual(len(fps), 8, axis)
            non_base_levels = [lv for lv in AXIS_LEVELS[axis]
                               if lv not in self.split["base_levels"][axis]]
            seen = {extract_file_metadata(f)[axis] for f in fps}
            self.assertEqual(seen, set(non_base_levels), axis)
            # mọi file trong nhóm chỉ lệch đúng một trục
            for f in fps:
                meta = extract_file_metadata(f)
                deviated = [a for a in ("sensor", "waveform", "liftoff", "specimen")
                            if meta[a] not in self.split["base_levels"][a]]
                self.assertEqual(deviated, [axis], f)

    def test_k4_is_single_file_full_shift(self):
        k4 = self.split["test"]["k=4"]
        self.assertEqual(len(k4), 1)
        meta = extract_file_metadata(k4[0])
        for axis in ("sensor", "waveform", "liftoff", "specimen"):
            self.assertNotIn(meta[axis], self.split["base_levels"][axis])

    def test_fingerprint_stable_under_reordering(self):
        a = split_by_k(self.files)
        b = split_by_k(list(reversed(self.files)))
        self.assertEqual(a["fingerprint"], b["fingerprint"])
        self.assertEqual(a["source_pool"], b["source_pool"])

    def test_rejects_missing_cell(self):
        with self.assertRaises(ValueError):
            split_by_k(self.files[:-1])

    def test_rejects_duplicate_cell(self):
        with self.assertRaises(ValueError):
            split_by_k(self.files + [self.files[0]])

    def test_rejects_unparseable_metadata(self):
        bad = self.files[:-1] + ["data/Corrosion/mystery_file.tdms"]
        with self.assertRaises(ValueError):
            split_by_k(bad)

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            split_by_k([])


class TestLeaveOneCellOut(unittest.TestCase):
    def setUp(self):
        self.pool = split_by_k(synthetic_files())["source_pool"]
        self.folds = leave_one_cell_out(self.pool)

    def test_eight_folds_of_14_train_2_val(self):
        self.assertEqual(len(self.folds), 8)
        covered_val = []
        for fold in self.folds:
            self.assertEqual(len(fold["train"]), 14)
            self.assertEqual(len(fold["val"]), 2)
            self.assertTrue(set(fold["train"]).isdisjoint(fold["val"]))
            covered_val.extend(fold["val"])
        # Mỗi file pool làm val đúng một lần; mọi file còn lại đều vào train
        self.assertEqual(sorted(covered_val), sorted(self.pool))

    def test_val_cell_is_unseen_condition_combination(self):
        for fold in self.folds:
            cell = fold["val_cell"]
            self.assertEqual(set(cell), {"sensor", "waveform", "liftoff"})
            train_conditions = {
                (extract_file_metadata(f)["sensor"],
                 extract_file_metadata(f)["waveform"],
                 extract_file_metadata(f)["liftoff"])
                for f in fold["train"]
            }
            self.assertNotIn((cell["sensor"], cell["waveform"], cell["liftoff"]), train_conditions)

    def test_rejects_wrong_pool_size(self):
        with self.assertRaises(ValueError):
            leave_one_cell_out(self.pool[:4])
        with self.assertRaises(ValueError):
            leave_one_cell_out([])


if __name__ == "__main__":
    unittest.main(verbosity=2)
