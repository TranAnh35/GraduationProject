"""Anchor-design + common-reference tokenizer probes (real data).

Part 1 (rectangle): on the saved defect-response matrix
(proofs/diagnose_interaction_dr.npz, 81 x 128), measure how well the fourth
corner of a factorial rectangle is predicted by anchor composition
DR(c2,p2) ~ DR(c1,p2) + DR(c2,p1) - DR(c1,p1), versus naive transfer
predictors, grouped by which condition axes change between c1 and c2.

Part 2 (tokenizer): per-probe defect-vs-background linear decode under
waveform holdout (train Square+Gauss -> test Chirp, Hall_Air z1) and sensor
holdout (train Hall_Air -> test Hall_Pot, z1), for feature sets:
  cur_z_summary : z-score + implemented summary anchors (baseline)
  bgres         : (x - bg_median_waveform) / ptp(bg)   [common-reference residual]
  cur_rel       : z-score + anchors relative to the same-scan background
                  (relative mean, log std ratio, log ptp ratio)
  bgres_rel     : bgres waveform + relative anchors

Usage: python experiments/drivers/run_anchor_design_probe.py
Output: experiments/restart/anchor_design_probe.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.data.paired_dataset import corner_median_ref_patch  # noqa: E402
from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402

MASKS = {
    "Corrosion": REPO / "data/ground_truth/corrosion/corrosion_gt_mask.npy",
    "Rivet_v1": REPO / "data/ground_truth/rivet_v1/rivet_v1_gt_mask.npy",
    "Rivet_v2": REPO / "data/ground_truth/rivet_v2/rivet_v2_gt_mask.npy",
}
SPECIMENS = ["Corrosion", "Rivet_v1", "Rivet_v2"]
SENSORS = ["Hall_Air_Core", "Hall_Pot_Core", "TMR"]
WAVEFORMS = ["Square", "Gauss", "Chirp"]
LIFTOFFS = ["z1", "z2", "z3"]


def rectangle_probe():
    z = np.load(REPO / "proofs/diagnose_interaction_dr.npz", allow_pickle=True)
    keys = [str(k) for k in z["keys"]]
    DR = {k: v.astype(np.float64) for k, v in zip(keys, z["DR"])}
    conds = [(s, w, l) for s in SENSORS for w in WAVEFORMS for l in LIFTOFFS]

    def key(c, p):
        return f"{c[0]}|{p}|{c[1]}|{c[2]}"

    def changed_axes(c1, c2):
        axes = []
        if c1[0] != c2[0]:
            axes.append("sensor")
        if c1[1] != c2[1]:
            axes.append("waveform")
        if c1[2] != c2[2]:
            axes.append("liftoff")
        return "+".join(axes) if axes else "none"

    groups = {}
    for c1 in conds:
        for c2 in conds:
            if c1 == c2:
                continue
            g = changed_axes(c1, c2)
            for p1 in SPECIMENS:
                for p2 in SPECIMENS:
                    if p1 == p2:
                        continue
                    actual = DR[key(c2, p2)]
                    denom = np.linalg.norm(actual) + 1e-12
                    rect = DR[key(c1, p2)] + DR[key(c2, p1)] - DR[key(c1, p1)]
                    same_spec = DR[key(c1, p2)]
                    naive = DR[key(c1, p1)]
                    e = groups.setdefault(g, {"rect": [], "same_specimen_transfer": [], "cross_pair_naive": []})
                    e["rect"].append(np.linalg.norm(rect - actual) / denom)
                    e["same_specimen_transfer"].append(np.linalg.norm(same_spec - actual) / denom)
                    e["cross_pair_naive"].append(np.linalg.norm(naive - actual) / denom)
    out = {}
    for g, e in sorted(groups.items()):
        out[g] = {k: float(np.median(v)) for k, v in e.items()} | {"n": len(e["rect"])}
    return out


def probe_features(x, bg):
    """x: [N,128] waveforms of one scan; bg: [128] median corner waveform."""
    x = x.astype(np.float64)
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    z = (x - mean) / (std + 1e-6)
    idx = np.argmax(np.abs(z), axis=1, keepdims=True)
    peak = np.take_along_axis(z, idx, axis=1)
    sign = np.where(peak >= 0, 1.0, -1.0)
    z = z * sign
    xa = x * sign
    bg_mean, bg_std = float(bg.mean()), float(bg.std())
    bg_ptp = float(bg.max() - bg.min()) + 1e-12
    t_peak = idx.ravel() / x.shape[1]
    vpp = np.log1p(np.maximum(xa.max(axis=1) - xa.min(axis=1), 0.0))
    energy = np.log1p(np.mean(xa ** 2, axis=1))
    rel = np.column_stack([
        (mean.ravel() - bg_mean) / (bg_std + 1e-12),
        np.log((std.ravel() + 1e-12) / (bg_std + 1e-12)),
        np.log((xa.max(axis=1) - xa.min(axis=1) + 1e-12) / bg_ptp),
    ])
    bgres = (x - bg[None, :]) / bg_ptp
    summary = np.column_stack([t_peak, vpp, energy])
    return {
        "cur_z_summary": np.hstack([z, summary]),
        "bgres": bgres,
        "cur_rel": np.hstack([z, rel]),
        "bgres_rel": np.hstack([bgres, rel]),
    }


def tokenizer_probe():
    files = sorted(f for f in (REPO / "data").rglob("*.tdms")
                   if ("Hall_Air_Core" in f.parts and ("_z1_" in f.name or "_z3_" in f.name))
                   or ("Hall_Pot_Core" in f.parts and "_z1_" in f.name))
    rng = np.random.RandomState(0)
    data = {}  # (sensor, specimen, waveform, liftoff) -> (feats, y)
    for f in files:
        parts = f.parts
        sensor = next(s for s in SENSORS if s in parts)
        specimen = next(s for s in SPECIMENS if s in parts)
        waveform = next(w for w in WAVEFORMS if w in parts)
        liftoff = "z3" if "_z3_" in f.name else "z1"
        cs = load_canonical_cscan_from_tdms(str(f))
        mask = np.load(MASKS[specimen])
        ref_patch = corner_median_ref_patch(cs)  # [5,5,128]
        bg = np.median(ref_patch.reshape(-1, ref_patch.shape[-1]), axis=0)
        d_idx = np.argwhere(mask == 1)
        b_idx = np.argwhere(mask == 0)
        d_sel = d_idx[rng.choice(len(d_idx), size=min(800, len(d_idx)), replace=False)]
        b_sel = b_idx[rng.choice(len(b_idx), size=min(800, len(b_idx)), replace=False)]
        sel = np.vstack([d_sel, b_sel])
        y = np.array([1] * len(d_sel) + [0] * len(b_sel))
        data[(sensor, specimen, waveform, liftoff)] = (probe_features(cs[sel[:, 0], sel[:, 1]], bg), y)
        print(f"{sensor} {specimen} {waveform} {liftoff}: {len(y)}", flush=True)

    def run(feat, train_keys, test_keys):
        Xtr = np.vstack([data[k][0][feat] for k in train_keys])
        ytr = np.concatenate([data[k][1] for k in train_keys])
        Xte = np.vstack([data[k][0][feat] for k in test_keys])
        yte = np.concatenate([data[k][1] for k in test_keys])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
        clf.fit(Xtr, ytr)
        return float(roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]))

    air_z1 = [k for k in data if k[0] == "Hall_Air_Core" and k[3] == "z1"]
    air_z3 = [k for k in data if k[0] == "Hall_Air_Core" and k[3] == "z3"]
    pot_z1 = [k for k in data if k[0] == "Hall_Pot_Core" and k[3] == "z1"]
    out = {}
    for feat in ["cur_z_summary", "bgres", "cur_rel", "bgres_rel"]:
        out[f"waveform_holdout_{feat}"] = run(
            feat,
            [k for k in air_z1 if k[2] in ("Square", "Gauss")],
            [k for k in air_z1 if k[2] == "Chirp"])
        out[f"sensor_holdout_{feat}"] = run(feat, air_z1, pot_z1)
        out[f"liftoff_holdout_{feat}"] = run(feat, air_z1, air_z3)
    return out


def main():
    out = {"rectangle_dr": rectangle_probe()}
    out["tokenizer"] = tokenizer_probe()
    out_path = REPO / "experiments/restart/anchor_design_probe.json"
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
