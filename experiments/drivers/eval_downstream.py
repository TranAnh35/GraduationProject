"""eval_downstream.py — downstream probe suite trên frozen JEPA latent.

Protocol chuẩn linear probing: encoder ĐÓNG BĂNG, probe đơn giản (Ridge,
LogisticRegression, KNN) train trên latent của file TRAIN fold, chấm trên
latent của file VAL fold (condition combo chưa thấy). Label lấy từ GT mask
(data/ground_truth) — supervised hoàn toàn, khác eval_latent.py vốn là
decodability probe không task.

Tasks:
- `defect_probe_clf`: per-probe binary (probe pixel có defect không),
  feature = latent [D] của từng probe -> AP/AUC. 25 probe = 25 mẫu/patch.
- `defect_probe_reg`: per-probe density regression -> R².
- `defect_patch_presence`: patch-level (patch có chứa defect không),
  feature = patch-mean latent [D] -> AUC; KNN cùng feature.
- `condition_*`: patch-mean latent -> sensor/waveform/liftoff (diagnostic
  xem latent encode gì — KHÔNG phải task mục tiêu, chỉ tham chiếu).

Feature sets so sánh cùng budget:
- `latent`: context encoder của checkpoint (--ckpt)
- `rnd`: encoder ngẫu nhiên cùng config (--rnd)
- `raw`: tín hiệu thô — per-probe time-trace [T] cho probe tasks,
  patch-mean trace [T] cho patch tasks (upper-bound reference)

Mọi đại lượng tất định theo --seed; JSON vào --out-dir.
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
DRIVERS = Path(__file__).resolve().parent
for p in (str(REPO), str(DRIVERS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_latent import _window_sums, load_defect_masks  # noqa: E402
from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.paired_dataset import PairedPECTDataset  # noqa: E402
from src.data.split import leave_one_cell_out, split_by_k  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402

CONDITION_AXES = ["sensor", "waveform", "liftoff"]
DEFECT_WIN = 3


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Downstream probe suite on frozen latent")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--patches-per-file", type=int, default=512)
    p.add_argument("--coord-stride", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rnd", action="store_true")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default=None)
    return p.parse_args(argv)


def file_entries(ds):
    """{file_path: scan entry} duy nhất từ directed_pairs."""
    out = {}
    for sa, sb in ds.directed_pairs:
        out[sa["file_path"]] = sa
        out[sb["file_path"]] = sb
    return out


def extract_patches(entry, coords, ds):
    """Patch [N,5,5,C] của một file tại các toạ độ (r,c) — mirror __getitem__."""
    patches = []
    pad = ds.pad
    for r, c in coords:
        rp, cp = int(r) + pad, int(c) + pad
        sr = rp + ds.offsets[:, 0]
        sc = cp + ds.offsets[:, 1]
        patches.append(entry["padded"][sr, sc, :].reshape(ds.grid_size, ds.grid_size, -1))
    return np.stack(patches)


def probe_defect_labels(coords, offsets, specimen, masks, win=DEFECT_WIN):
    """Density defect [N,25] cho patch tại coords của specimen; None nếu thiếu mask."""
    mask = masks.get(specimen)
    if mask is None:
        return None
    integ = np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    H, W = mask.shape
    out = np.zeros((len(coords), len(offsets)), dtype=np.float64)
    for i, (r, c) in enumerate(coords):
        rr = np.clip(int(r) + offsets[:, 0], 0, H - 1)
        cc = np.clip(int(c) + offsets[:, 1], 0, W - 1)
        sums = _window_sums(integ, rr, cc, win, H, W)
        area = (np.clip(rr + win + 1, 0, H) - np.clip(rr - win, 0, H - 1)) * \
               (np.clip(cc + win + 1, 0, W) - np.clip(cc - win, 0, W - 1))
        out[i] = sums / np.maximum(area, 1.0)
    return out


def collect_features(model, patches, device, bs):
    """Latent [N,25,D] cho mọi patch (no_grad)."""
    outs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(patches), bs):
            x = torch.from_numpy(patches[i:i + bs]).float().to(device)
            outs.append(model.encode_all(x).float().cpu().numpy())
    return np.concatenate(outs)


def eval_binary(ytr, yva, Xtr, Xva, kind):
    """Fit probe trên train, trả metrics trên val."""
    if len(np.unique(ytr)) < 2 or ytr.sum() == 0:
        return {"status": "degenerate_train"}
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s = sc.transform(Xtr), sc.transform(Xva)
    out = {}
    if kind in ("logreg", "both", "all"):
        if len(np.unique(ytr)) >= 2:
            clf = LogisticRegression(max_iter=1000).fit(Xtr_s, ytr)
            pv = clf.predict_proba(Xva_s)[:, 1] if len(clf.classes_) > 1 else clf.predict(Xva_s)
            out["logreg"] = {
                "ap": round(float(average_precision_score(yva, pv)), 4),
                "auc": round(float(roc_auc_score(yva, pv)), 4),
                "frac_pos": round(float(yva.mean()), 4),
                "n_val": int(len(yva)),
            }
    if kind in ("knn", "both", "all"):
        knn = KNeighborsClassifier(n_neighbors=10).fit(Xtr_s, ytr)
        pv = knn.predict_proba(Xva_s)[:, 1]
        out["knn"] = {
            "ap": round(float(average_precision_score(yva, pv)), 4),
            "auc": round(float(roc_auc_score(yva, pv)), 4),
            "frac_pos": round(float(yva.mean()), 4),
            "n_val": int(len(yva)),
        }
    if kind in ("mlp", "all"):
        mlp = MLPClassifier(hidden_layer_sizes=(64,), max_iter=300,
                            early_stopping=True, random_state=0).fit(Xtr_s, ytr)
        pv = mlp.predict_proba(Xva_s)[:, 1]
        out["mlp"] = {
            "ap": round(float(average_precision_score(yva, pv)), 4),
            "auc": round(float(roc_auc_score(yva, pv)), 4),
            "frac_pos": round(float(yva.mean()), 4),
            "n_val": int(len(yva)),
        }
    return out


def eval_regression(ytr, yva, Xtr, Xva):
    sc = StandardScaler().fit(Xtr)
    r = Ridge(alpha=1.0).fit(sc.transform(Xtr), ytr)
    pred = r.predict(sc.transform(Xva))
    ss_res = float(((yva - pred) ** 2).sum())
    ss_tot = float(((yva - yva.mean()) ** 2).sum())
    return {"r2": round(1.0 - ss_res / max(ss_tot, 1e-12), 4)}


def run_suite(feat_tr, feat_va, y_probe_tr, y_probe_va, y_patch_tr, y_patch_va,
              cond_tr, cond_va):
    """feat_*: dict probe->[N*25,Dp] & patch->[N,Dp]; labels tương ứng."""
    res = {}

    # per-probe defect: flatten N*25 mau, feature = latent probe [D]
    Xpr_tr = feat_tr["probe"].reshape(-1, feat_tr["probe"].shape[-1])
    Xpr_va = feat_va["probe"].reshape(-1, feat_va["probe"].shape[-1])
    ypr_tr = y_probe_tr.reshape(-1)
    ypr_va = y_probe_va.reshape(-1)
    keep_tr = np.isfinite(ypr_tr)
    keep_va = np.isfinite(ypr_va)
    res["defect_probe_clf"] = eval_binary(
        (ypr_tr[keep_tr] > 0).astype(int), (ypr_va[keep_va] > 0).astype(int),
        Xpr_tr[keep_tr], Xpr_va[keep_va], "logreg")
    res["defect_probe_reg"] = eval_regression(
        ypr_tr[keep_tr], ypr_va[keep_va], Xpr_tr[keep_tr], Xpr_va[keep_va])

    # patch presence: feature patch-mean
    Xpt_tr, Xpt_va = feat_tr["patch"], feat_va["patch"]
    ypt_tr = (y_patch_tr.max(axis=1) > 0).astype(int)
    ypt_va = (y_patch_va.max(axis=1) > 0).astype(int)
    res["defect_patch_presence"] = eval_binary(ypt_tr, ypt_va, Xpt_tr, Xpt_va, "all")

    # condition classification (diagnostic)
    cond = {}
    for ax in CONDITION_AXES:
        ytr = np.array([m[ax] for m in cond_tr])
        yva = np.array([m[ax] for m in cond_va])
        if len(np.unique(ytr)) < 2:
            cond[ax] = "degenerate"
            continue
        sc = StandardScaler().fit(Xpt_tr)
        clf = LogisticRegression(max_iter=1000).fit(sc.transform(Xpt_tr), ytr)
        cond[ax] = {
            "val_acc": round(float(clf.score(sc.transform(Xpt_va), yva)), 4),
            "chance": round(float(max(np.mean(ytr == c) for c in np.unique(ytr))), 4),
        }
    res["condition_clf"] = cond
    return res


def features_for(model, patches, device, bs, kind):
    """Trả {'probe': [N,25,Dp], 'patch': [N,Dp]} theo feature set."""
    if kind == "raw":
        p = patches.reshape(len(patches), 25, -1)          # [N,25,T]
        return {"probe": p, "patch": p.mean(axis=1)}
    h = collect_features(model, patches, device, bs)        # [N,25,D]
    return {"probe": h, "patch": h.mean(axis=1)}


def collect_split(ds, entries, files, args, device, model, kind):
    """Thu features + labels cho một tập file."""
    rng = np.random.RandomState(args.seed)
    all_coords = ds.coords[:: max(1, args.coord_stride)]
    feats_p, feats_q = [], []
    y_probe_all, y_patch_all, metas_all = [], [], []
    masks = load_defect_masks(REPO)
    for fp in files:
        entry = entries[fp]
        meta = entry["meta"]
        coords = all_coords[rng.choice(len(all_coords),
                                      size=min(args.patches_per_file, len(all_coords)),
                                      replace=False)]
        patches = extract_patches(entry, coords, ds)
        f = features_for(model, patches, device, args.batch_size, kind)
        feats_p.append(f["probe"])
        feats_q.append(f["patch"])
        specimen = meta["specimen"].lower()
        dens = probe_defect_labels(coords, ds.offsets, specimen, masks)
        if dens is None:
            dens = np.full((len(coords), 25), np.nan)
        y_probe_all.append(dens)
        y_patch_all.append(dens)
        metas_all.extend([meta] * len(coords))
    return {
        "probe": np.concatenate(feats_p),
        "patch": np.concatenate(feats_q),
    }, np.concatenate(y_probe_all), metas_all


def main(argv=None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    pool = split_by_k(files)["source_pool"]
    fold = leave_one_cell_out(pool)[args.fold]
    train_set, val_set = set(fold["train"]), set(fold["val"])

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = CrossConditionConfig(**{
        k: v for k, v in ckpt["config"].items()
        if k in CrossConditionConfig.__dataclass_fields__})

    ds = PairedPECTDataset(
        file_paths=pool, grid_stride=cfg.grid_stride, samples_per_epoch=None,
        num_partitions=1, star_radii=tuple(cfg.star_radii), seed=args.seed,
        allowed_file_pairs=None)
    entries = file_entries(ds)
    train_files = [f for f in pool if f in train_set]
    val_files = [f for f in pool if f in val_set]
    print(f"[downstream] fold={args.fold} train_files={len(train_files)} "
          f"val_files={len(val_files)} device={device}", flush=True)

    model = CrossConditionJEPA(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    result = {"ckpt": args.ckpt, "fold": args.fold}
    feature_sets = {"latent": model}
    if args.rnd:
        torch.manual_seed(args.seed)
        feature_sets["rnd"] = CrossConditionJEPA(cfg).to(device)
    feature_sets["raw"] = None  # kind='raw' không cần model

    for name, mdl in feature_sets.items():
        kind = "raw" if name == "raw" else "latent"
        ftr, ytr, mtr = collect_split(ds, entries, train_files, args, device, mdl, kind)
        fva, yva, mva = collect_split(ds, entries, val_files, args, device, mdl, kind)
        result[name] = run_suite(ftr, fva, ytr, yva, ytr, yva, mtr, mva)
        print(f"[downstream] {name} xong", flush=True)

    out_dir = args.out_dir or str(
        Path(args.ckpt).parent.parent.parent / "eval" /
        f"{Path(args.ckpt).parent.name}_downstream")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "downstream.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n=== defect_probe_clf (AP/AUC, chance=prevalence) ===")
    for name in feature_sets:
        e = result[name]["defect_probe_clf"].get("logreg", {})
        print(f"{name:<8} AP={e.get('ap','-'):>7} AUC={e.get('auc','-'):>7}")
    print("=== defect_patch_presence ===")
    for name in feature_sets:
        e = result[name]["defect_patch_presence"]
        lr, kn = e.get("logreg", {}), e.get("knn", {})
        print(f"{name:<8} logreg AP={lr.get('ap','-'):>7} AUC={lr.get('auc','-'):>7} | "
              f"knn AP={kn.get('ap','-'):>7} AUC={kn.get('auc','-'):>7}")
    print(f"[downstream] ghi {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
