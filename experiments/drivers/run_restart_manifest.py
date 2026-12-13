"""Restart Step 0: freeze and verify the user's split protocol.

Protocol: base pool = sensors {Hall_Air_Core, Hall_Pot_Core} x waveforms
{Square, Gaussian} x lift-offs {z1, z3} x specimens {Corrosion, Rivet_v1}
(16 files); val = 2 files carved from the pool; train = remaining 14;
test = the other 65 files (every test scan carries an unseen factor level
or the Rivet_v2 specimen). Also counts directed same-specimen pairs by
Hamming distance over the pool and over train, for the staged curriculum.

Usage:
  python experiments/drivers/run_restart_manifest.py --data_dir data \
      --out experiments/restart/step0_manifest.json
"""
from __future__ import annotations

import os as _os
import sys as _sys

_DRIVER_SRC = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "src"
)
if _DRIVER_SRC not in _sys.path:
    _sys.path.insert(0, _DRIVER_SRC)
_REPO = _os.path.dirname(_DRIVER_SRC)
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)

import argparse
import glob
import json
import os
from collections import Counter

from src.data.split import extract_file_metadata, get_canonical_train_val_test_splits


def _hamming(a: dict, b: dict) -> int:
    return sum(1 for k in ("sensor", "waveform", "liftoff") if a[k] != b[k])


def _pair_counts(files: list[str]) -> dict:
    metas = [(f, extract_file_metadata(f)) for f in files]
    counts: Counter = Counter()
    for fa, ma in metas:
        for fb, mb in metas:
            if fa == fb or ma["specimen"] != mb["specimen"]:
                continue
            counts[_hamming(ma, mb)] += 1
    return {str(k): counts.get(k, 0) for k in (1, 2, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="experiments/restart/step0_manifest.json")
    args = ap.parse_args()

    all_files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.tdms"), recursive=True))
    all_files = [f for f in all_files if not f.endswith("_index.tdms") and "checkpoint" not in f]
    assert len(all_files) == 81, f"expected 81 tdms files, got {len(all_files)}"

    # Existing code protocol (val=4) and the user's protocol (val=2).
    splits_default = get_canonical_train_val_test_splits(all_files, split_mode="cross_specimen", seed=42)
    splits_user = get_canonical_train_val_test_splits(
        all_files, split_mode="cross_specimen", seed=42, val_files_count=2
    )

    def check(splits: dict) -> dict:
        tr, va, te = set(splits["train"]), set(splits["val"]), set(splits["test"])
        assert not (tr & va) and not (tr & te) and not (va & te), "split overlap!"
        assert len(tr | va | te) == 81
        return {"train": len(tr), "val": len(va), "test": len(te), "disjoint": True}

    pool = sorted(set(splits_user["train"]) | set(splits_user["val"]))
    result = {
        "default_protocol_val4": check(splits_default),
        "user_protocol_val2": check(splits_user),
        "pool_size": len(pool),
        "pair_counts_pooled16_by_hamming": _pair_counts(pool),
        "pair_counts_train14_by_hamming": _pair_counts(sorted(splits_user["train"])),
        "pair_counts_full81_by_hamming": _pair_counts(all_files),
        "train14": [os.path.basename(p) for p in sorted(splits_user["train"])],
        "val2": [os.path.basename(p) for p in sorted(splits_user["val"])],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
