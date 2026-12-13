"""Restart Phase 1 diagnostic: where is cross-condition transfer lost?

On a trained checkpoint, probes per representation (hand hybrid features,
tokenizer output, each encoder block, encoder readouts h_center / h_context /
center_diff_r3, full 128-D latent) with a linear probe fit on code-protocol
train12 and Mahalanobis fit on train sound pixels. Reports val/test PixAUC,
direction-flipped AUC, and subgroup (TMR/Chirp/z2/Rivet_v2) values, plus
same-flaw alignment for Corrosion, plus per-stage background-response
statistics (stage means / variances of a scalar background level).

Usage:
  python experiments/drivers/run_restart_phase1_diag.py \
      --checkpoint experiments/restart/final2_stage3.pt \
      --out experiments/restart/phase1_diag.json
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
from src.data.topologies import get_spatial_topology_offsets
from src.evaluation.cscan_extractor import CScanFeatureExtractor
from src.evaluation.standard_suite import eval_same_flaw_cross_condition_alignment
from src.evaluate import load_ground_truth_masks
from src.models.cross_condition_jepa import CrossConditionJEPA
from input_physics_pretest import _build_features, _load_all_81_cscans, corner_bg_waveform


def _auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="experiments/restart/final2_stage3.pt")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="experiments/restart/phase1_diag.json")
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
    cad_configs = {s: (v["config"] if isinstance(v, dict) else None) for s, v in gt.items()}
    splits = get_canonical_train_val_test_splits(files, split_mode="cross_specimen", seed=42)
    split_of = {}
    for name in ("train", "val", "test"):
        for f in splits[name]:
            split_of[f] = name
    offsets = get_spatial_topology_offsets("concentric_star", star_radii=(2, 4, 7), grid_size=5)
    hand = _build_features(
        "wiener_rtf_hybrid_lam0.001", cscans,
        {fp: corner_bg_waveform(c) for fp, c in cscans.items()}, offsets)

    # Per-scan pixel indices (same across representations).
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
                                        np.zeros(min(2000, len(neg)), int)]),
                        mask)

    extractor = CScanFeatureExtractor(model=model, device=device, batch_size=8192, use_amp=True)
    tok_cap: list = []
    blk_cap: list[list] = [[] for _ in model.context_encoder.blocks]
    handles = []
    handles.append(model.tokenizer.register_forward_hook(
        lambda mod, inp, out: tok_cap.append(out[0].detach().float().cpu())))
    for bi, blk in enumerate(model.context_encoder.blocks):
        def _hook(mod, inp, out, bi=bi):
            blk_cap[bi].append(out.detach().float().cpu())
        handles.append(blk.register_forward_hook(_hook))

    rep_names = ["hand_hybrid", "tokenizer_pooled"] + \
        [f"enc_block{i+1}" for i in range(len(blk_cap))] + \
        ["h_center", "h_context", "full128", "center_diff_r3"]
    # samples[rep][split] = list of (X, y, meta); corrosion maps for alignment.
    samples: dict[str, dict[str, list]] = {r: defaultdict(list) for r in rep_names}
    corrosion_maps: dict[str, dict[str, np.ndarray]] = {r: {} for r in
                                                        ("hand_hybrid", "tokenizer_pooled", "full128")}

    def take(rep, fmap, fp):
        idx, y, _mask = scan_idx[fp]
        samples[rep][split_of[fp]].append((fmap.reshape(-1, fmap.shape[-1])[idx], y, metas[fp]))
        if rep in corrosion_maps and metas[fp]["specimen"] == "Corrosion":
            corrosion_maps[rep][fp] = fmap

    for fp in files:
        c = cscans[fp]
        take("hand_hybrid", hand[fp], fp)
        tok_cap.clear()
        for lst in blk_cap:
            lst.clear()
        full = extractor.extract_full_cscan(c)
        tok = torch.cat(tok_cap, dim=0).mean(dim=1).numpy().reshape(270, 270, -1)
        take("tokenizer_pooled", tok, fp)
        for bi, lst in enumerate(blk_cap):
            pooled = torch.cat(lst, dim=0).mean(dim=1).numpy().reshape(270, 270, -1)
            take(f"enc_block{bi+1}", pooled, fp)
        take("h_center", full[:, :, :64], fp)
        take("h_context", full[:, :, 64:], fp)
        take("full128", full, fp)
        print(f"extracted {os.path.basename(fp)}", flush=True)
    for h in handles:
        h.remove()

    # center_diff_r3 readout: second pass with the pool mode switched on the model.
    model.spatial_pool_mode = "center_diff_r3"
    for fp in files:
        full_cd = extractor.extract_full_cscan(cscans[fp])
        take("center_diff_r3", full_cd, fp)
    model.spatial_pool_mode = "mean"

    def stack(rep, split):
        xs = np.concatenate([s[0] for s in samples[rep][split]])
        ys = np.concatenate([s[1] for s in samples[rep][split]])
        return xs, ys

    groups = {
        "test_all": lambda m: True,
        "test_Chirp": lambda m: m["waveform"] == "Chirp",
        "test_TMR": lambda m: m["sensor"] == "TMR",
        "test_z2": lambda m: m["liftoff"] == "z2",
        "test_Rivet_v2": lambda m: m["specimen"] == "Rivet_v2",
    }
    result: dict = {"checkpoint": args.checkpoint, "representations": {}}
    for rep in rep_names:
        x_tr, y_tr = stack(rep, "train")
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
        # val
        xs, ys = stack(rep, "val")
        a = _auc(ys, clf.predict_proba(xs)[:, 1])
        entry["val_LP"] = a
        for gname, pred in groups.items():
            xs_l, ys_l = [], []
            for x_s, y_s, meta in samples[rep]["test"]:
                if pred(meta):
                    xs_l.append(x_s)
                    ys_l.append(y_s)
            if not xs_l:
                continue
            xs = np.concatenate(xs_l)
            ys = np.concatenate(ys_l)
            lp = _auc(ys, clf.predict_proba(xs)[:, 1])
            mh = _auc(ys, maha(xs))
            entry[f"{gname}_LP"] = lp
            entry[f"{gname}_LP_dirfree"] = (max(lp, 1 - lp) if lp is not None else None)
            entry[f"{gname}_Maha"] = mh
        result["representations"][rep] = entry
        print(rep, json.dumps(entry), flush=True)

    result["alignment_corrosion"] = {}
    for rep, fmaps in corrosion_maps.items():
        # alignment function expects maps for all scans of the specimen; others ignored via meta filter.
        r = eval_same_flaw_cross_condition_alignment(fmaps, metas, cad_configs, specimen="Corrosion")
        result["alignment_corrosion"][rep] = {
            k: (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
            for k, v in r.items() if isinstance(v, (int, float, str, np.floating))
        }

    # Stage statistics from a scalar background level per scan.
    level = {}
    for fp in files:
        bg = corner_bg_waveform(cscans[fp])
        level[fp] = float(np.log1p(np.std(bg)))
    pool = sorted(set(splits["train"]) | set(splits["val"]))
    stage_stats = {}
    for label, subset in (("pool16", pool), ("train14_user", None)):
        use_files = subset
        if use_files is None:
            su = get_canonical_train_val_test_splits(
                files, split_mode="cross_specimen", seed=42, val_files_count=2)
            use_files = sorted(su["train"])
        per_k = {}
        for k in (1, 2, 3):
            vars_k, means_k = [], []
            by_spec: dict[str, list[str]] = defaultdict(list)
            for f in use_files:
                by_spec[metas[f]["specimen"]].append(f)
            for spec, fl in by_spec.items():
                for fa in fl:
                    ma = metas[fa]
                    neigh = []
                    for fb in fl:
                        mb = metas[fb]
                        d = sum(1 for kk in ("sensor", "waveform", "liftoff") if ma[kk] != mb[kk])
                        if 1 <= d <= k:
                            neigh.append(level[fb])
                    if neigh:
                        vars_k.append(float(np.var(neigh)))
                        means_k.append(float(np.mean(neigh)))
            per_k[str(k)] = {"mean_of_stage_means": float(np.mean(means_k)),
                             "mean_of_stage_vars": float(np.mean(vars_k))}
        stage_stats[label] = per_k
    result["stage_background_stats"] = stage_stats

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    print("WROTE", args.out)


if __name__ == "__main__":
    main()
