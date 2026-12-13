"""Restart diagnostic: does per-waveform time alignment help the hybrid features?

Aligns every canonical scan by circularly rolling its time axis so the
corner-background gradient peak lands at a fixed reference index (the Square
median, 3), matching the operator formalised in
``proofs/Proofs/TimeAlignment.lean``.  Compares unaligned vs aligned
``wiener_rtf_hybrid_lam0.001`` hand features on:
  * same-flaw centered cosine alignment (pretest Gate 1C definition),
  * linear-probe PixAUC fit on train12, evaluated on test65 subgroups.

Usage:
  python experiments/drivers/run_restart_align_diag.py \
      --out experiments/restart/align_diag.json
"""
from __future__ import annotations

import os as _os
import sys as _sys

_DRIVERS = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_os.path.dirname(_DRIVERS))
for _p in (_REPO, _os.path.join(_REPO, "src"), _DRIVERS, _os.path.join(_REPO, "scripts", "visualize")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plot_peak_heatmaps import _corner_bg_argmax
from src.data.split import get_canonical_train_val_test_splits
from src.data.topologies import get_spatial_topology_offsets
from src.evaluate import load_ground_truth_masks
from src.evaluation.standard_suite import eval_same_flaw_cross_condition_alignment
from input_physics_pretest import _build_features, _load_all_81_cscans, corner_bg_waveform

REF_PEAK = 3  # Square median background-gradient argmax (measured)


def _lp_test(fmaps, metas, gt_masks, splits, rng):
    def sample(fp, per_class=2000):
        meta = metas[fp]
        gm = gt_masks[meta["specimen"]]
        mask = gm["mask"] if isinstance(gm, dict) else gm
        feat = fmaps[fp]
        flat_f = feat.reshape(-1, feat.shape[-1])
        flat_m = mask.reshape(-1)
        pos = np.flatnonzero(flat_m > 0)
        neg = np.flatnonzero(flat_m == 0)
        rng.shuffle(pos)
        rng.shuffle(neg)
        idx = np.concatenate([pos[:per_class], neg[:per_class]])
        return flat_f[idx], flat_m[idx].astype(int)

    xs, ys = [], []
    for fp in splits["train"]:
        x, y = sample(fp)
        xs.append(x)
        ys.append(y)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
    clf.fit(np.concatenate(xs), np.concatenate(ys))

    out = {}
    groups = {
        "val": ("val", lambda m: True),
        "test_all": ("test", lambda m: True),
        "test_Chirp": ("test", lambda m: m["waveform"] == "Chirp"),
        "test_TMR": ("test", lambda m: m["sensor"] == "TMR"),
        "test_z2": ("test", lambda m: m["liftoff"] == "z2"),
        "test_Rivet_v2": ("test", lambda m: m["specimen"] == "Rivet_v2"),
    }
    cache = {}
    for gname, (split, pred) in groups.items():
        xs2, ys2 = [], []
        for fp in splits[split]:
            if not pred(metas[fp]):
                continue
            if fp not in cache:
                cache[fp] = sample(fp)
            xs2.append(cache[fp][0])
            ys2.append(cache[fp][1])
        if xs2:
            yv = np.concatenate(ys2)
            if len(np.unique(yv)) > 1:
                out[gname] = float(roc_auc_score(yv, clf.predict_proba(np.concatenate(xs2))[:, 1]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="experiments/restart/align_diag.json")
    args = ap.parse_args()

    files, cscans, metas = _load_all_81_cscans(args.data_dir)
    gt = load_ground_truth_masks(args.data_dir)
    cad_configs = {
        spec: (v["config"] if isinstance(v, dict) else None) for spec, v in gt.items()
    }
    splits = get_canonical_train_val_test_splits(files, split_mode="cross_specimen", seed=42)
    offsets = get_spatial_topology_offsets("concentric_star", star_radii=(2, 4, 7), grid_size=5)

    aligned = {}
    for fp, c in cscans.items():
        pk = _corner_bg_argmax(c, 0.04, 24)
        aligned[fp] = np.roll(c, REF_PEAK - pk, axis=-1)

    result = {}
    for name, variant in (("unaligned", cscans), ("aligned", aligned)):
        bg = {fp: corner_bg_waveform(c) for fp, c in variant.items()}
        fmaps = _build_features("wiener_rtf_hybrid_lam0.001", variant, bg, offsets)
        align = eval_same_flaw_cross_condition_alignment(
            fmaps, metas, cad_configs, specimen="Corrosion")
        scalars = {k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                   for k, v in align.items() if isinstance(v, (int, float, str, np.floating))}
        rng = np.random.default_rng(42)
        result[name] = {"alignment": scalars, "lp": _lp_test(fmaps, metas, gt, splits, rng)}
        print(name, json.dumps(result[name], indent=1), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
