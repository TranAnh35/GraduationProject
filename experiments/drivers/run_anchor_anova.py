"""Anchor-pair analysis on the defect-response matrix (81 x 128).

Decomposes DR variation over the balanced 27-condition x 3-specimen factorial
(condition main effect, specimen main effect, interaction/residual), then
measures the two anchor pair types empirically:

  specimen-anchored pair (c1,p)->(c2,p) : transfer error of predicting the
      target response from the source response (condition change to learn).
  condition-anchored pair (c,p1)->(c,p2): transfer error across specimens at
      fixed condition (specimen component unpredictable from the context).

Also reports the best-constant floors: predicting a target response by the
same-condition specimen mean (condition-anchor floor) and by the factorial
additive reconstruction (condition mean + specimen mean - grand mean).

Usage: python experiments/drivers/run_anchor_anova.py
Output: experiments/restart/anchor_anova.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SENSORS = ["Hall_Air_Core", "Hall_Pot_Core", "TMR"]
SPECIMENS = ["Corrosion", "Rivet_v1", "Rivet_v2"]
WAVEFORMS = ["Square", "Gauss", "Chirp"]
LIFTOFFS = ["z1", "z2", "z3"]


def main():
    z = np.load(REPO / "proofs/diagnose_interaction_dr.npz", allow_pickle=True)
    DR = {str(k): v.astype(np.float64) for k, v in zip(z["keys"], z["DR"])}
    conds = [(s, w, l) for s in SENSORS for w in WAVEFORMS for l in LIFTOFFS]

    def key(c, p):
        return f"{c[0]}|{p}|{c[1]}|{c[2]}"

    # tensor [cond27, specimen3, 128]
    T = np.stack([[DR[key(c, p)] for p in SPECIMENS] for c in conds])
    grand = T.mean(axis=(0, 1), keepdims=True)
    cond_mean = T.mean(axis=1, keepdims=True)
    spec_mean = T.mean(axis=0, keepdims=True)
    total = float(((T - grand) ** 2).sum())
    ss_cond = float(((cond_mean - grand) ** 2).sum() * 3)
    ss_spec = float(((spec_mean - grand) ** 2).sum() * 27)
    ss_inter = total - ss_cond - ss_spec

    # condition sub-factorial (3x3x3 over sensor/waveform/liftoff) on cond means
    Cm = cond_mean[:, 0, :]  # [27,128]
    g = Cm.mean(axis=0, keepdims=True)
    ss_c_total = float(((Cm - g) ** 2).sum())
    axes = [SENSORS, WAVEFORMS, LIFTOFFS]
    names = ["sensor", "waveform", "liftoff"]
    sub = {}
    # reshape to [3,3,3,128]
    Ct = Cm.reshape(3, 3, 3, 128)
    for ax in range(3):
        m = Ct.mean(axis=tuple(i for i in range(3) if i != ax), keepdims=True)
        sub[names[ax]] = float(((m - g.reshape(1, 1, 1, 128)) ** 2).sum() * 9) / ss_c_total

    def relerr(pred, actual):
        return float(np.linalg.norm(pred - actual) / (np.linalg.norm(actual) + 1e-12))

    # specimen-anchored transfer (predict DR(c2,p) from DR(c1,p)), by changed axis
    spec_anchor = {}
    for c1 in conds:
        for c2 in conds:
            if c1 == c2:
                continue
            axes_changed = [n for n, a, b in zip(names, c1, c2) if a != b]
            gname = "+".join(axes_changed)
            for p in SPECIMENS:
                spec_anchor.setdefault(gname, []).append(
                    relerr(DR[key(c1, p)], DR[key(c2, p)]))
    # condition-anchored transfer (predict DR(c,p2) from DR(c,p1))
    cond_anchor_errs = []
    for c in conds:
        for p1 in SPECIMENS:
            for p2 in SPECIMENS:
                if p1 != p2:
                    cond_anchor_errs.append(relerr(DR[key(c, p1)], DR[key(c, p2)]))

    out = {
        "ss_shares": {
            "condition_main": ss_cond / total,
            "specimen_main": ss_spec / total,
            "interaction_residual": ss_inter / total,
        },
        "condition_subshares": sub,
        "specimen_anchor_transfer_median_relerr_by_changed_axes": {
            k: float(np.median(v)) for k, v in sorted(spec_anchor.items())},
        "condition_anchor_transfer_median_relerr": float(np.median(cond_anchor_errs)),
        "floors_sqrt_share": {
            "condition_anchor_floor": float(np.sqrt(ss_spec / total)),
            "specimen_anchor_floor": float(np.sqrt(ss_cond / total)),
        },
        "note": "floors_sqrt_share: relative RMS error of the best specimen-blind / condition-blind constant predictors",
    }
    out_path = REPO / "experiments/restart/anchor_anova.json"
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
