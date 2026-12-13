"""Restart final evaluation: encoder-only zero-shot probes for a JEPA checkpoint.

Extracts dense latents for all 81 scans, fits a linear pixel probe on the
code-protocol train split (cross_specimen, seed 42), and reports PixAUC on
val and on test65 stratified by which factor is unseen (sensor TMR,
waveform Chirp, lift-off z2, specimen Rivet_v2). Also reports unsupervised
Mahalanobis AUC (fit on train sound pixels only, zero GT on test).

Usage:
  python experiments/drivers/run_restart_eval.py \
      --checkpoint experiments/restart/final_stage3.pt \
      --out experiments/restart/final_eval.json
"""
from __future__ import annotations

import os as _os
import sys as _sys

_DRIVER_SRC = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "src"
)
for _p in (_DRIVER_SRC, _os.path.dirname(_DRIVER_SRC), _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.configs.config import CrossConditionConfig
from src.data.split import get_canonical_train_val_test_splits
from src.evaluation.cscan_extractor import CScanFeatureExtractor
from src.evaluate import load_ground_truth_masks
from src.models.cross_condition_jepa import CrossConditionJEPA
from input_physics_pretest import _load_all_81_cscans


def _sample_pixels(feat: np.ndarray, mask: np.ndarray, per_class: int, rng: np.random.Generator):
    flat_f = feat.reshape(-1, feat.shape[-1])
    flat_m = mask.reshape(-1)
    pos = np.flatnonzero(flat_m > 0)
    neg = np.flatnonzero(flat_m == 0)
    rng.shuffle(pos)
    rng.shuffle(neg)
    idx = np.concatenate([pos[:per_class], neg[:per_class]])
    return flat_f[idx], flat_m[idx].astype(int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="experiments/restart/final_eval.json")
    ap.add_argument("--tokenizer_arch", default="wiener_rtf_hybrid")
    ap.add_argument("--spatial_pool_mode", default="mean")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CrossConditionConfig(
        tokenizer_arch=args.tokenizer_arch,
        star_radii=(2, 4, 7),
        use_condition_token=False,
        embed_dim=64,
    )
    model = CrossConditionJEPA(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.spatial_pool_mode = args.spatial_pool_mode
    model.eval()
    extractor = CScanFeatureExtractor(model=model, device=device, batch_size=8192, use_amp=True)

    all_files, cscans, metas = _load_all_81_cscans(args.data_dir)
    gt_masks = load_ground_truth_masks(args.data_dir)
    splits = get_canonical_train_val_test_splits(all_files, split_mode="cross_specimen", seed=42)
    split_of = {}
    for name in ("train", "val", "test"):
        for f in splits[name]:
            split_of[f] = name

    rng = np.random.default_rng(42)
    samples = {"train": [], "val": [], "test": []}  # (X, y, meta)
    for fp in all_files:
        meta = metas[fp]
        _gm = gt_masks[meta["specimen"]]
        mask = _gm["mask"] if isinstance(_gm, dict) else _gm
        lat = extractor.extract_full_cscan(cscans[fp])  # [270,270,128]
        x_tr, y_tr = _sample_pixels(lat, mask, per_class=2000, rng=rng)
        samples[split_of[fp]].append((x_tr, y_tr, meta))
        print(f"extracted {os.path.basename(fp)} split={split_of[fp]}", flush=True)

    def stack(split: str):
        xs = np.concatenate([s[0] for s in samples[split]])
        ys = np.concatenate([s[1] for s in samples[split]])
        return xs, ys

    x_tr, y_tr = stack("train")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
    clf.fit(x_tr, y_tr)

    result: dict = {}
    for split in ("val", "test"):
        xs, ys = stack(split)
        if len(np.unique(ys)) > 1:
            result[f"{split}_LP_PixAUC"] = float(roc_auc_score(ys, clf.predict_proba(xs)[:, 1]))

    # Unsupervised Mahalanobis fit on train sound pixels.
    x_sound = x_tr[y_tr == 0]
    mu = x_sound.mean(axis=0)
    cov = np.cov(x_sound.T) + np.eye(x_sound.shape[1]) * 1e-3
    prec = np.linalg.inv(cov)

    def maha(x: np.ndarray) -> np.ndarray:
        d = x - mu
        return np.einsum("ij,jk,ik->i", d, prec, d)

    def unseen(m):
        u = []
        if m["sensor"] == "TMR":
            u.append("TMR")
        if m["waveform"] == "Chirp":
            u.append("Chirp")
        if m["liftoff"] == "z2":
            u.append("z2")
        if m["specimen"] == "Rivet_v2":
            u.append("Rivet_v2")
        return u

    groups = {
        "test_TMR": lambda m: m["sensor"] == "TMR",
        "test_Chirp": lambda m: m["waveform"] == "Chirp",
        "test_z2": lambda m: m["liftoff"] == "z2",
        "test_Rivet_v2": lambda m: m["specimen"] == "Rivet_v2",
        "test_all": lambda m: True,
        # Factor-isolated subsets: exactly one unseen factor (8 scans each).
        "pure_TMR": lambda m: unseen(m) == ["TMR"],
        "pure_Chirp": lambda m: unseen(m) == ["Chirp"],
        "pure_z2": lambda m: unseen(m) == ["z2"],
        "pure_Rivet_v2": lambda m: unseen(m) == ["Rivet_v2"],
        "multi2": lambda m: len(unseen(m)) == 2,
        "multi3plus": lambda m: len(unseen(m)) >= 3,
    }
    for gname, pred in groups.items():
        xs_l, ys_l = [], []
        for x_s, y_s, meta in samples["test"]:
            if pred(meta):
                xs_l.append(x_s)
                ys_l.append(y_s)
        if not xs_l:
            continue
        xs = np.concatenate(xs_l)
        ys = np.concatenate(ys_l)
        if len(np.unique(ys)) > 1:
            result[f"{gname}_LP_PixAUC"] = float(roc_auc_score(ys, clf.predict_proba(xs)[:, 1]))
            result[f"{gname}_Maha_AUC"] = float(roc_auc_score(ys, maha(xs)))

    result["checkpoint"] = args.checkpoint
    result["tokenizer_arch"] = args.tokenizer_arch
    result["spatial_pool_mode"] = args.spatial_pool_mode
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
