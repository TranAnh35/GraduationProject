"""Pair-design x tokenizer probe: does widening the pair family help or hurt?

Trains CrossConditionJEPA (blind predictor, use_condition_token=False) on the
cross_specimen train split under three pair constructions, all with the
linear_bgres tokenizer:

  spec_anchor   : pairs within the same specimen (current PairedPECTDataset design)
  crossspec_all : every AllowedPair (>=1 of 4 factors shared), specimen-changing
                  pairs included at ALL coordinates
  crossspec_bg  : same pair pool, but specimen-changing pairs restricted to
                  coordinates clean of (dilated) defect in BOTH specimens

Then, with pair design fixed to spec_anchor, swaps the tokenizer:
linear / linear_rel / linear_bgres (linear_bgres+spec_anchor is shared).

Evaluation per checkpoint (same protocol for every run, paired by seed):
  - defect LP PixAUC on val / test_all / pure_* groups (run_restart_eval style)
  - specimen decode probe (multinomial LR, fit on train files -> acc on files
    of seen specimens in val): collapse check for specimen-changing pairs
  - condition decode probes (liftoff / waveform / sensor, fit on train -> val acc)

NOTE: crossspec_bg uses GT defect masks for coordinate gating -- this breaks
the label-free pretraining principle and is a diagnostic upper bound only.

Usage:
  python experiments/drivers/run_pair_tokenizer_probe.py \
      --out experiments/restart/pair_tokenizer_probe.json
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
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
from scipy.ndimage import binary_dilation
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.configs.config import CrossConditionConfig
from src.data.paired_dataset import corner_median_ref_patch
from src.data.split import extract_file_metadata, get_canonical_train_val_test_splits
from src.data.topologies import get_spatial_topology_offsets
from src.evaluate import load_ground_truth_masks
from src.evaluation.cscan_extractor import CScanFeatureExtractor
from src.models.cross_condition_jepa import CrossConditionJEPA
from input_physics_pretest import _load_all_81_cscans

REPO = Path(__file__).resolve().parents[2]

DEFAULT_RUNS = [
    "spec_anchor:linear_bgres",
    "crossspec_all:linear_bgres",
    "crossspec_bg:linear_bgres",
    "spec_anchor:linear",
    "spec_anchor:linear_rel",
]


def _sample_pixels(feat: np.ndarray, mask: np.ndarray, per_class: int, rng: np.random.Generator):
    flat_f = feat.reshape(-1, feat.shape[-1])
    flat_m = mask.reshape(-1)
    pos = np.flatnonzero(flat_m > 0)
    neg = np.flatnonzero(flat_m == 0)
    rng.shuffle(pos)
    rng.shuffle(neg)
    idx = np.concatenate([pos[:per_class], neg[:per_class]])
    return flat_f[idx], flat_m[idx].astype(int)


def build_cells(train_files, cscans, metas):
    """Padded scans + clean-coordinate masks for every train-split file."""
    offsets = get_spatial_topology_offsets("concentric_star", (2, 4, 7), 5)
    pad = int(max(2, np.abs(offsets).max()))
    coords = [(r, c) for r in range(0, 270, 4) for c in range(0, 270, 4)]
    coord_arr = np.asarray(coords)  # [N,2]

    raw_gts = load_ground_truth_masks(str(REPO / "data"))
    dil = {}
    for sp, entry in raw_gts.items():
        m = entry["mask"] if isinstance(entry, dict) else entry
        dil[sp] = binary_dilation(m > 0, iterations=8)  # ~patch footprint radius

    cells = []
    for i, fp in enumerate(sorted(train_files)):
        meta = metas[fp]
        cs = cscans[fp]
        cells.append({
            "fp": fp,
            "specimen": meta["specimen"],
            "liftoff": meta["liftoff"],
            "waveform": meta["waveform"],
            "sensor": meta["sensor"],
            "padded": np.pad(cs, ((pad, pad), (pad, pad), (0, 0)), mode="edge"),
            "ref": corner_median_ref_patch(cs),
            "scan_id": i,
            "clean": ~dil[meta["specimen"]][coord_arr[:, 0], coord_arr[:, 1]],
        })
    return cells, coords, offsets, pad


def _factors_equal(a, b):
    return sum(x == y for x, y in zip(a, b))


def build_pair_pool(cells, variant: str):
    """Directed cell-index pairs (i, j), i != j, sharing >= 1 factor."""
    f = [(c["liftoff"], c["waveform"], c["sensor"], c["specimen"]) for c in cells]
    pool = []
    for i in range(len(cells)):
        for j in range(len(cells)):
            if i == j:
                continue
            same_spec = cells[i]["specimen"] == cells[j]["specimen"]
            if variant == "spec_anchor" and not same_spec:
                continue
            if _factors_equal(f[i], f[j]) < 1:
                continue
            pool.append((i, j))
    return pool


def sample_batches(pool, cells, coords, variant, steps, batch, seed):
    """Pre-generate (i, j, coord_idx) batches. Specimen-changing pairs in
    crossspec_bg draw coords only where BOTH specimens are defect-clean."""
    rng = np.random.RandomState(seed)
    n_coords = len(coords)
    # valid coord indices per unordered specimen pair
    clean_idx = {}
    specimens = sorted({c["specimen"] for c in cells})
    for a_i, pa in enumerate(specimens):
        for pb in specimens[a_i + 1:]:
            ca = next(c["clean"] for c in cells if c["specimen"] == pa)
            cb = next(c["clean"] for c in cells if c["specimen"] == pb)
            clean_idx[(pa, pb)] = np.flatnonzero(ca & cb)

    batches = []
    for _ in range(steps):
        items = []
        for _b in range(batch):
            i, j = pool[rng.randint(len(pool))]
            ci, cj = cells[i], cells[j]
            if variant == "crossspec_bg" and ci["specimen"] != cj["specimen"]:
                key = (ci["specimen"], cj["specimen"])
                if key[0] > key[1]:
                    key = (key[1], key[0])
                vi = clean_idx[key]
                coord = coords[vi[rng.randint(len(vi))]]
            else:
                coord = coords[rng.randint(n_coords)]
            items.append((i, j, coord))
        batches.append(items)
    return batches


def make_patch(cell, coord, offsets, pad):
    r, c = coord[0] + pad, coord[1] + pad
    sr = r + offsets[:, 0]
    sc = c + offsets[:, 1]
    return cell["padded"][sr, sc, :].reshape(5, 5, -1)


def train_one(cells, batches, coords, offsets, pad, pair_variant, arch, steps, seed, out_pt, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = CrossConditionConfig(
        tokenizer_arch=arch,
        use_condition_token=False,
        pred_loss_type="normalized_l1",
        use_ema_target=True,
        seed=seed,
    )
    model = CrossConditionJEPA(cfg).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.1 + 0.9 * max(0.0, 1.0 - t / max(steps, 1)))

    log = []
    for step in range(steps):
        items = batches[step]
        xa = torch.stack([torch.from_numpy(make_patch(cells[i], co, offsets, pad)).float() for i, j, co in items]).to(device)
        xb = torch.stack([torch.from_numpy(make_patch(cells[j], co, offsets, pad)).float() for i, j, co in items]).to(device)
        ra = torch.stack([torch.from_numpy(cells[i]["ref"]).float() for i, j, co in items]).to(device)
        rb = torch.stack([torch.from_numpy(cells[j]["ref"]).float() for i, j, co in items]).to(device)
        sa = torch.tensor([cells[i]["scan_id"] for i, j, co in items], device=device)
        sb = torch.tensor([cells[j]["scan_id"] for i, j, co in items], device=device)
        out = model(xa, xb, rb, ra, scan_id=sa, scan_id_b=sb)
        loss = out["total_loss"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.update_target_encoder(0.996)
        if step % 100 == 0 or step == steps - 1:
            rec = {"step": step, "total": float(loss.detach().cpu()), "pred": float(out["pred_loss"].detach().cpu())}
            log.append(rec)
            print(f"[{pair_variant}:{arch}] {rec}", flush=True)

    out_path = Path(out_pt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "log": log}, out_path)
    return model, cfg, log


def evaluate(model, cfg, arch, all_files, cscans, metas, splits, device, per_class=1000):
    """Dense-latent extraction + linear probes, run_restart_eval style."""
    model.eval()
    model.spatial_pool_mode = "mean"
    extractor = CScanFeatureExtractor(model=model, device=device, batch_size=8192, use_amp=True)

    raw_gts = load_ground_truth_masks(str(REPO / "data"))
    split_of = {}
    for name in ("train", "val", "test"):
        for f in splits[name]:
            split_of[f] = name

    rng = np.random.default_rng(42)
    samples = {"train": [], "val": [], "test": []}
    for fp in all_files:
        meta = metas[fp]
        gm = raw_gts[meta["specimen"]]
        mask = gm["mask"] if isinstance(gm, dict) else gm
        lat = extractor.extract_full_cscan(cscans[fp])
        x_s, y_s = _sample_pixels(lat, mask, per_class=per_class, rng=rng)
        samples[split_of[fp]].append((x_s, y_s, meta))
        print(f"  extracted {Path(fp).name} split={split_of[fp]}", flush=True)

    # Per-file sample counts are uniform (2*per_class), so meta repeats evenly.
    def stack_full(split):
        xs_l, ys_l, meta_l = [], [], []
        for x_s, y_s, meta in samples[split]:
            xs_l.append(x_s)
            ys_l.append(y_s)
            meta_l.extend([meta] * len(y_s))
        return np.concatenate(xs_l), np.concatenate(ys_l), meta_l

    x_tr, y_tr, m_tr = stack_full("train")
    res = {"tokenizer_arch": arch}

    # --- defect LP PixAUC ---
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0))
    clf.fit(x_tr, y_tr)
    for split in ("val", "test"):
        xs, ys, ms = stack_full(split)
        if len(np.unique(ys)) > 1:
            res[f"{split}_LP_PixAUC"] = float(roc_auc_score(ys, clf.predict_proba(xs)[:, 1]))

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
        "pure_TMR": lambda m: unseen(m) == ["TMR"],
        "pure_Chirp": lambda m: unseen(m) == ["Chirp"],
        "pure_z2": lambda m: unseen(m) == ["z2"],
        "pure_Rivet_v2": lambda m: unseen(m) == ["Rivet_v2"],
    }
    xs_t, ys_t, ms_t = stack_full("test")
    for gname, pred in groups.items():
        idx = [k for k, m in enumerate(ms_t) if pred(m)]
        if not idx:
            continue
        xs_g = xs_t[idx]
        ys_g = ys_t[idx]
        if len(np.unique(ys_g)) > 1:
            res[f"{gname}_LP_PixAUC"] = float(roc_auc_score(ys_g, clf.predict_proba(xs_g)[:, 1]))

    # --- specimen decode probe (collapse check) ---
    train_specs = sorted({m["specimen"] for m in m_tr})
    y_spec_tr = np.array([train_specs.index(m["specimen"]) for m in m_tr])
    spec_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))
    spec_clf.fit(x_tr, y_spec_tr)
    # evaluate on val files of seen specimens + train acc
    xs_v, ys_v, ms_v = stack_full("val")
    seen_v = [k for k, m in enumerate(ms_v) if m["specimen"] in train_specs]
    if seen_v:
        res["specimen_probe_val_acc"] = float(
            spec_clf.score(xs_v[seen_v], [train_specs.index(ms_v[k]["specimen"]) for k in seen_v])
        )
    res["specimen_probe_train_acc"] = float(spec_clf.score(x_tr, y_spec_tr))
    res["n_train_specimens"] = len(train_specs)

    # --- condition decode probes (seen levels only; test has unseen levels) ---
    for factor in ("liftoff", "waveform", "sensor"):
        levels = sorted({m[factor] for m in m_tr})
        y_f = np.array([levels.index(m[factor]) for m in m_tr])
        f_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))
        f_clf.fit(x_tr, y_f)
        for split_name, (xs_s, ms_s) in (("val", (xs_v, ms_v)), ("test", (xs_t, ms_t))):
            keep = [k for k, m in enumerate(ms_s) if m[factor] in levels]
            if keep:
                res[f"{factor}_probe_{split_name}_acc"] = float(
                    f_clf.score(xs_s[keep], [levels.index(ms_s[k][factor]) for k in keep])
                )
                res[f"{factor}_probe_{split_name}_n"] = len(keep)

    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out", default="experiments/restart/pair_tokenizer_probe.json")
    ap.add_argument("--runs", default=",".join(DEFAULT_RUNS),
                    help="comma-separated pair_variant:tokenizer_arch list")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--per_class", type=int, default=1000)
    ap.add_argument("--skip_train", action="store_true", help="eval existing checkpoints only")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    print("[probe] loading 81 canonical scans...", flush=True)
    all_files, cscans, metas = _load_all_81_cscans(args.data_dir)
    splits = get_canonical_train_val_test_splits(all_files, split_mode="cross_specimen", seed=42)
    train_files = sorted(splits["train"])
    print(f"[probe] downstream train files: {len(train_files)}; specimens: "
          f"{sorted({metas[f]['specimen'] for f in train_files})}", flush=True)

    # Pretraining is label-free: canonical src/train.py uses EVERY TDMS file
    # (pretrain_scope='all_files'), so the pair pool covers all 3 specimens.
    cells, coords, offsets, pad = build_cells(sorted(all_files), cscans, metas)
    print(f"[probe] cells={len(cells)} coords={len(coords)} pad={pad}", flush=True)

    runs = [r.split(":") for r in args.runs.split(",") if r.strip()]
    results = {}
    ckpt_dir = REPO / "experiments" / "restart"

    for pair_variant, arch in runs:
        tag = f"{pair_variant}_{arch}"
        pt = ckpt_dir / f"probe_{tag}.pt"
        if args.skip_train and pt.exists():
            ck = torch.load(pt, map_location=device, weights_only=False)
            model = CrossConditionJEPA(ck["config"]).to(device)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            cfg = ck["config"]
            log = ck.get("log", [])
        else:
            pool = build_pair_pool(cells, pair_variant)
            n_cross = sum(1 for i, j in pool if cells[i]["specimen"] != cells[j]["specimen"])
            print(f"[probe] {tag}: pair pool={len(pool)} (specimen-changing={n_cross})", flush=True)
            batches = sample_batches(pool, cells, coords, pair_variant, args.steps, args.batch, args.seed)
            model, cfg, log = train_one(
                cells, batches, coords, offsets, pad, pair_variant, arch,
                args.steps, args.seed, pt, device,
            )
        res = evaluate(model, cfg, arch, all_files, cscans, metas, splits, device, per_class=args.per_class)
        res["pair_variant"] = pair_variant
        res["steps"] = args.steps
        res["final_pred_loss"] = log[-1]["pred"] if log else None
        results[tag] = res
        print(f"[probe] {tag} -> {json.dumps(res, default=str)[:600]}", flush=True)

    summary = {
        "runs": args.runs,
        "steps": args.steps,
        "batch": args.batch,
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[probe] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
