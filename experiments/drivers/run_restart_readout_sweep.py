"""Restart Phase 2 (revised): readout sweep on a trained checkpoint.

No temporal masking: the spatial-masking task stays.  This driver asks which
readout of the encoder's 25 probe vectors transfers best zero-shot, by
computing several centre-vs-ring contrasts from the same captured encoder
output and probing each with the restart_eval protocol (LP fit on code
train12, Mahalanobis on train sound; val + test65 subgroups).

Variants (h0 = centre probe, rings are probe blocks 1-8 / 9-16 / 17-24):
  full128       [h0, mean(all 24 ring probes)]
  cd_r1/r2/r3   [h0, h0 - mean(ring)]
  cd_all        [h0, h0 - mean(all 24 ring probes)]
  center_only   h0
  context_only  mean(all 24 ring probes)

Usage:
  python experiments/drivers/run_restart_readout_sweep.py \
      --checkpoint experiments/restart/final2_stage3.pt \
      --out experiments/restart/readout_sweep.json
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
from collections import defaultdict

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

VARIANTS = ["full128", "cd_r1", "cd_r2", "cd_r3", "cd_all", "center_only", "context_only"]


def _variants_from_hall(h: np.ndarray) -> dict[str, np.ndarray]:
    """h: [270, 270, 25, D] encoder output per pixel patch."""
    h0 = h[:, :, 0, :]
    r1 = h[:, :, 1:9, :].mean(axis=2)
    r2 = h[:, :, 9:17, :].mean(axis=2)
    r3 = h[:, :, 17:25, :].mean(axis=2)
    rall = h[:, :, 1:25, :].mean(axis=2)
    return {
        "full128": np.concatenate([h0, rall], axis=-1),
        "cd_r1": np.concatenate([h0, h0 - r1], axis=-1),
        "cd_r2": np.concatenate([h0, h0 - r2], axis=-1),
        "cd_r3": np.concatenate([h0, h0 - r3], axis=-1),
        "cd_all": np.concatenate([h0, h0 - rall], axis=-1),
        "center_only": h0,
        "context_only": rall,
    }


def _auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="experiments/restart/final2_stage3.pt")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="experiments/restart/readout_sweep.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CrossConditionConfig(
        tokenizer_arch="wiener_rtf_hybrid", star_radii=(2, 4, 7),
        use_condition_token=False, embed_dim=64,
    )
    model = CrossConditionJEPA(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    files, cscans, metas = _load_all_81_cscans(args.data_dir)
    gt = load_ground_truth_masks(args.data_dir)
    splits = get_canonical_train_val_test_splits(files, split_mode="cross_specimen", seed=42)
    split_of = {}
    for name in ("train", "val", "test"):
        for f in splits[name]:
            split_of[f] = name
    rng = np.random.default_rng(42)
    scan_idx = {}
    for fp in files:
        gm = gt[metas[fp]["specimen"]]
        mask = (gm["mask"] if isinstance(gm, dict) else gm).reshape(-1)
        pos = np.flatnonzero(mask > 0)
        neg = np.flatnonzero(mask == 0)
        rng.shuffle(pos)
        rng.shuffle(neg)
        scan_idx[fp] = (np.concatenate([pos[:2000], neg[:2000]]),
                        np.concatenate([np.ones(min(2000, len(pos)), int),
                                        np.zeros(min(2000, len(neg)), int)]))

    extractor = CScanFeatureExtractor(model=model, device=device, batch_size=8192, use_amp=True)
    cap: list = []
    handle = model.context_encoder.register_forward_hook(
        lambda mod, inp, out: cap.append(out.detach().float().cpu()))

    samples: dict[str, dict[str, list]] = {v: defaultdict(list) for v in VARIANTS}
    for fp in files:
        cap.clear()
        _ = extractor.extract_full_cscan(cscans[fp])  # drives the encoder; output unused
        hall = torch.cat(cap, dim=0).numpy().reshape(270, 270, 25, -1)
        idx, y = scan_idx[fp]
        for vname, fmap in _variants_from_hall(hall).items():
            samples[vname][split_of[fp]].append(
                (fmap.reshape(-1, fmap.shape[-1])[idx], y, metas[fp]))
        print(f"extracted {os.path.basename(fp)}", flush=True)
    handle.remove()

    groups = {
        "test_all": lambda m: True,
        "test_Chirp": lambda m: m["waveform"] == "Chirp",
        "test_TMR": lambda m: m["sensor"] == "TMR",
        "test_z2": lambda m: m["liftoff"] == "z2",
        "test_Rivet_v2": lambda m: m["specimen"] == "Rivet_v2",
    }
    result: dict = {"checkpoint": args.checkpoint, "readouts": {}}
    for vname in VARIANTS:
        def stack(split):
            return (np.concatenate([s[0] for s in samples[vname][split]]),
                    np.concatenate([s[1] for s in samples[vname][split]]))

        x_tr, y_tr = stack("train")
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
        clf.fit(x_tr, y_tr)
        x_sound = x_tr[y_tr == 0]
        mu = x_sound.mean(axis=0)
        cov = np.cov(x_sound.T) + np.eye(x_sound.shape[1]) * 1e-3
        prec = np.linalg.inv(cov)

        def maha(x):
            d = x - mu
            return np.einsum("ij,jk,ik->i", d, prec, d)

        entry: dict = {}
        xs, ys = stack("val")
        entry["val_LP"] = _auc(ys, clf.predict_proba(xs)[:, 1])
        for gname, pred in groups.items():
            xs_l, ys_l = [], []
            for x_s, y_s, meta in samples[vname]["test"]:
                if pred(meta):
                    xs_l.append(x_s)
                    ys_l.append(y_s)
            xs = np.concatenate(xs_l)
            ys = np.concatenate(ys_l)
            lp = _auc(ys, clf.predict_proba(xs)[:, 1])
            entry[f"{gname}_LP"] = lp
            entry[f"{gname}_LP_dirfree"] = max(lp, 1 - lp) if lp is not None else None
            entry[f"{gname}_Maha"] = _auc(ys, maha(xs))
        result["readouts"][vname] = entry
        print(vname, json.dumps(entry), flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
