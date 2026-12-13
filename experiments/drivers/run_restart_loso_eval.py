"""Leave-one-specimen-out (LOSO) evaluation within the 16-file base pool.

The checkpoint must have been pretrained with the other specimen held out
(--holdout_specimen in src/train.py).  Protocol:
  * fit linear probe + Mahalanobis on sampled pixels of the source
    specimen's 8 base-pool scans (conditions all seen in pretraining);
  * evaluate on the target specimen's 8 base-pool scans (pure specimen
    transfer: sensor/waveform/lift-off all in-pool) and on all 27 target
    scans (adds unseen conditions on top).

Usage:
  python experiments/drivers/run_restart_loso_eval.py \
      --checkpoint <ckpt> --train-specimen Corrosion --target-specimen Rivet_v1 \
      --out experiments/restart/loso_CtoR.json
"""
from __future__ import annotations

import os as _os
import sys as _sys

_DRIVERS = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_os.path.dirname(_DRIVERS))
for _p in (_REPO, _os.path.join(_REPO, "src"), _DRIVERS):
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
from src.evaluation.cscan_extractor import CScanFeatureExtractor
from src.evaluate import load_ground_truth_masks
from src.models.cross_condition_jepa import CrossConditionJEPA
from input_physics_pretest import _load_all_81_cscans


def _is_pool(m) -> bool:
    return m["sensor"] != "TMR" and m["waveform"] != "Chirp" and m["liftoff"] != "z2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--train-specimen", required=True)
    ap.add_argument("--target-specimen", required=True)
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CrossConditionConfig(
        tokenizer_arch="wiener_rtf_hybrid", star_radii=(2, 4, 7),
        use_condition_token=False, embed_dim=64,
    )
    model = CrossConditionJEPA(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.spatial_pool_mode = "center_diff_r3"
    model.eval()
    extractor = CScanFeatureExtractor(model=model, device=device, batch_size=8192, use_amp=True)

    files, cscans, metas = _load_all_81_cscans(args.data_dir)
    gt = load_ground_truth_masks(args.data_dir)
    rng = np.random.default_rng(42)

    def sample(fp):
        meta = metas[fp]
        gm = gt[meta["specimen"]]
        mask = (gm["mask"] if isinstance(gm, dict) else gm).reshape(-1)
        lat = extractor.extract_full_cscan(cscans[fp]).reshape(-1, 128)
        pos = np.flatnonzero(mask > 0)
        neg = np.flatnonzero(mask == 0)
        rng.shuffle(pos)
        rng.shuffle(neg)
        idx = np.concatenate([pos[:2000], neg[:2000]])
        return lat[idx], mask[idx].astype(int)

    src_pool = [f for f in files if metas[f]["specimen"] == args.train_specimen and _is_pool(metas[f])]
    tgt_pool = [f for f in files if metas[f]["specimen"] == args.target_specimen and _is_pool(metas[f])]
    tgt_all = [f for f in files if metas[f]["specimen"] == args.target_specimen]
    assert len(src_pool) == 8 and len(tgt_pool) == 8 and len(tgt_all) == 27, (
        len(src_pool), len(tgt_pool), len(tgt_all))

    xs, ys = [], []
    for fp in src_pool:
        x, y = sample(fp)
        xs.append(x)
        ys.append(y)
        print(f"fit scan {os.path.basename(fp)}", flush=True)
    x_tr = np.concatenate(xs)
    y_tr = np.concatenate(ys)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
    clf.fit(x_tr, y_tr)
    x_sound = x_tr[y_tr == 0]
    mu = x_sound.mean(axis=0)
    cov = np.cov(x_sound.T) + np.eye(x_sound.shape[1]) * 1e-3
    prec = np.linalg.inv(cov)

    def maha(x):
        d = x - mu
        return np.einsum("ij,jk,ik->i", d, prec, d)

    result = {"checkpoint": args.checkpoint,
              "train_specimen": args.train_specimen,
              "target_specimen": args.target_specimen}
    for label, flist in (("target_pool8", tgt_pool), ("target_all27", tgt_all)):
        xs2, ys2 = [], []
        for fp in flist:
            x, y = sample(fp)
            xs2.append(x)
            ys2.append(y)
            print(f"eval scan {os.path.basename(fp)}", flush=True)
        xs2 = np.concatenate(xs2)
        ys2 = np.concatenate(ys2)
        lp = float(roc_auc_score(ys2, clf.predict_proba(xs2)[:, 1]))
        result[f"{label}_LP"] = lp
        result[f"{label}_LP_dirfree"] = max(lp, 1 - lp)
        result[f"{label}_Maha"] = float(roc_auc_score(ys2, maha(xs2)))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
