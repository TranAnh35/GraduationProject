"""Tokenizer information-preservation probe (real canonical scans).

Question: how much specimen/defect information survives each deterministic
feature set of the implemented tokenizer, under a waveform holdout?

Per-probe waveform features (mirroring DualDomainTokenizer 'linear' branch,
without patch-global terms):
  raw          : the 128-sample waveform itself (upper bound)
  zscore       : population z-score only (affine kernel)
  z_summary    : z-score + implemented summary anchors (log energy, log ptp, t_peak)
  z_exact      : z-score + exact mean/std anchors (the Lean zToken)
  z_both       : z-score + summary + exact anchors

Protocol: Hall_Air_Core z1 scans (3 specimens x 3 waveforms). Defect vs
background probe classification, train on Square+Gaussian, test on Chirp
(waveform holdout). Also waveform classification on background probes with
specimen holdout (condition leakage of each feature set).

Usage: python experiments/drivers/run_tokenizer_info_probe.py
Output: experiments/restart/tokenizer_info_probe.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402

MASKS = {
    "Corrosion": REPO / "data/ground_truth/corrosion/corrosion_gt_mask.npy",
    "Rivet_v1": REPO / "data/ground_truth/rivet_v1/rivet_v1_gt_mask.npy",
    "Rivet_v2": REPO / "data/ground_truth/rivet_v2/rivet_v2_gt_mask.npy",
}
SPECIMENS = ["Corrosion", "Rivet_v1", "Rivet_v2"]
SENSORS = ["Hall_Air_Core", "Hall_Pot_Core", "TMR"]
WAVEFORMS = ["Square", "Gauss", "Chirp"]


def meta_of(path: Path):
    parts = path.parts
    sensor = next(s for s in SENSORS if s in parts)
    specimen = next(s for s in SPECIMENS if s in parts)
    waveform = next(w for w in WAVEFORMS if w in parts)
    return sensor, specimen, waveform


def features(x: np.ndarray):
    """x: [N,128] probe waveforms -> dict of feature sets."""
    x = x.astype(np.float64)
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)  # population (numpy default)
    z = (x - mean) / (std + 1e-6)
    # patch-consistent sign simplified to per-probe peak sign (as in tokenizer
    # applied to a patch whose centre probe dominates; here per-probe proxy)
    idx = np.argmax(np.abs(z), axis=1, keepdims=True)
    peak = np.take_along_axis(z, idx, axis=1)
    sign = np.where(peak >= 0, 1.0, -1.0)
    z = z * sign
    xa = x * sign
    t_peak = idx.ravel() / x.shape[1]
    vpp = np.log1p(np.maximum(xa.max(axis=1) - xa.min(axis=1), 0.0))
    energy = np.log1p(np.mean(xa ** 2, axis=1))
    summary = np.column_stack([t_peak, vpp, energy])
    exact = np.column_stack([mean.ravel(), std.ravel()])
    return {
        "raw": x,
        "zscore": z,
        "z_summary": np.hstack([z, summary]),
        "z_exact": np.hstack([z, exact]),
        "z_both": np.hstack([z, summary, exact]),
    }


def auc_score(y_true, prob):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y_true, prob))


def main():
    files = sorted(f for f in (REPO / "data").rglob("*.tdms")
                   if "Hall_Air_Core" in f.parts and "_z1_" in f.name)
    print(f"{len(files)} scans", flush=True)
    rng = np.random.RandomState(0)
    data = {}  # (specimen,waveform) -> dict featname->X, y, waveforms for bg
    for f in files:
        _, specimen, waveform = meta_of(f)
        cs = load_canonical_cscan_from_tdms(str(f))
        mask = np.load(MASKS[specimen])
        d_idx = np.argwhere(mask == 1)
        b_idx = np.argwhere(mask == 0)
        d_sel = d_idx[rng.choice(len(d_idx), size=min(800, len(d_idx)), replace=False)]
        b_sel = b_idx[rng.choice(len(b_idx), size=min(800, len(b_idx)), replace=False)]
        sel = np.vstack([d_sel, b_sel])
        y = np.array([1] * len(d_sel) + [0] * len(b_sel))
        waves = cs[sel[:, 0], sel[:, 1]]
        data[(specimen, waveform)] = (features(waves), y)
        print(f"{specimen} {waveform}: {len(y)} probes", flush=True)

    out = {}
    # defect decode, waveform holdout (train Square+Gauss -> test Chirp)
    for name in ["raw", "zscore", "z_summary", "z_exact", "z_both"]:
        Xtr = np.vstack([data[(s, w)][0][name] for s in SPECIMENS for w in ("Square", "Gauss")])
        ytr = np.concatenate([data[(s, w)][1] for s in SPECIMENS for w in ("Square", "Gauss")])
        Xte = np.vstack([data[(s, "Chirp")][0][name] for s in SPECIMENS])
        yte = np.concatenate([data[(s, "Chirp")][1] for s in SPECIMENS])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
        clf.fit(Xtr, ytr)
        out[f"defect_waveform_holdout_{name}"] = auc_score(yte, clf.predict_proba(Xte)[:, 1])
        out[f"defect_train_{name}"] = auc_score(ytr, clf.predict_proba(Xtr)[:, 1])
        print(name, "train", out[f"defect_train_{name}"], "test", out[f"defect_waveform_holdout_{name}"], flush=True)

    # waveform decode on background probes, specimen holdout (condition leakage)
    for name in ["raw", "zscore", "z_summary", "z_exact", "z_both"]:
        def stack(specs):
            Xs, ys = [], []
            for s in specs:
                for w in WAVEFORMS:
                    X, y = data[(s, w)][0][name], data[(s, w)][1]
                    Xs.append(X[y == 0]); ys += [w] * int((y == 0).sum())
            return np.vstack(Xs), np.array(ys)
        Xtr, ytr = stack(["Corrosion", "Rivet_v1"])
        Xte, yte = stack(["Rivet_v2"])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))
        clf.fit(Xtr, ytr)
        out[f"waveform_leakage_{name}"] = float((clf.predict(Xte) == yte).mean())

    out_path = REPO / "experiments/restart/tokenizer_info_probe.json"
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
