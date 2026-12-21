"""eval_test.py — zero-shot test trên 65 file k-axis (mức condition chưa thấy).

Protocol cuối: JEPA train trên 16 file source_pool (--fold -1), downstream
probe (LogReg/MLP/KNN) train trên latent của 16 file đó với label GT mask,
rồi chạy ZERO-SHOT lên test files (TMR/Chirp/z2/Rivet_v2-Mixed — mức chưa
thấy). Đây là phép đo cuối, chạy một lần khi config đã chốt.

So sánh cùng budget: latent (checkpoint) vs rnd (encoder ngẫu nhiên) vs raw
(tín hiệu thô — patch-mean trace). Metrics: defect patch presence AP/AUC,
tổng + breakdown theo k-group (số trục lệch), specimen, và từng trục lệch.
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
DRIVERS = Path(__file__).resolve().parent
for p in (str(REPO), str(DRIVERS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_downstream import (  # noqa: E402
    collect_features, extract_patches, file_entries, probe_defect_labels)
from eval_latent import load_defect_masks  # noqa: E402
from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.paired_dataset import PairedPECTDataset  # noqa: E402
from src.data.split import split_by_k  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Zero-shot k-axis test eval")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--patches-per-file", type=int, default=512)
    p.add_argument("--coord-stride", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rnd", action="store_true", help="thêm encoder ngẫu nhiên + raw")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default=None)
    return p.parse_args(argv)


def collect_file_features(model, entry, coords, ds, device, bs, kind):
    """Patch-mean feature [N,D] + label presence [N] cho một file."""
    patches = extract_patches(entry, coords, ds)
    if kind == "raw":
        feat = patches.reshape(len(patches), 25, -1).mean(axis=1)  # [N,T]
    else:
        h = collect_features(model, patches, device, bs)           # [N,25,D]
        feat = h.mean(axis=1)                                       # [N,D]
    return feat.astype(np.float64)


def fit_probes(Xtr, ytr):
    """Train bộ probe trên train features; trả dict tên -> (scaler, clf)."""
    sc = StandardScaler().fit(Xtr)
    Xs = sc.transform(Xtr)
    probes = {}
    probes["logreg"] = (sc, LogisticRegression(max_iter=1000).fit(Xs, ytr))
    probes["knn"] = (sc, KNeighborsClassifier(n_neighbors=10).fit(Xs, ytr))
    probes["mlp"] = (sc, MLPClassifier(hidden_layer_sizes=(64,), max_iter=300,
                                      early_stopping=True,
                                      random_state=0).fit(Xs, ytr))
    return probes


def predict_probe(probe, X):
    sc, clf = probe
    return clf.predict_proba(sc.transform(X))[:, 1]


def metrics(y, s):
    if len(np.unique(y)) < 2:
        return {"status": "degenerate"}
    return {
        "ap": round(float(average_precision_score(y, s)), 4),
        "auc": round(float(roc_auc_score(y, s)), 4),
        "frac_pos": round(float(y.mean()), 4),
        "n": int(len(y)),
    }


def evaluate_set(probes, X, y, groups):
    """Chấm mọi probe trên một tập (test); breakdown theo group."""
    out = {}
    for name, probe in probes.items():
        s = predict_probe(probe, X)
        entry = {"overall": metrics(y, s)}
        per = {}
        for g in np.unique(groups):
            m = groups == g
            if m.sum() > 20:
                per[str(g)] = metrics(y[m], s[m])
        entry["by_group"] = per
        out[name] = entry
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    split = split_by_k(files)
    pool = split["source_pool"]
    # test files + nhãn nhóm k và trục lệch
    test_files, file_k, file_axis = [], {}, {}
    for kkey, groups in split["test_groups"].items():
        k = int(kkey.split("=")[1])
        for label, fps in groups.items():
            for fp in fps:
                test_files.append(fp)
                file_k[fp] = k
                file_axis[fp] = label
    test_files = sorted(set(test_files))
    print(f"[test] pool={len(pool)} test_files={len(test_files)} device={device}",
          flush=True)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = CrossConditionConfig(**{
        k: v for k, v in ckpt["config"].items()
        if k in CrossConditionConfig.__dataclass_fields__})
    model = CrossConditionJEPA(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    masks = load_defect_masks(REPO)
    coords_all = None

    def file_coords(fp, salt):
        """Toạ độ tất định theo file — mọi feature set thấy cùng patch."""
        r = np.random.RandomState(args.seed + salt)
        return coords_all[r.choice(len(coords_all),
                                   size=min(args.patches_per_file, len(coords_all)),
                                   replace=False)]

    feature_sets = {"latent": (model, "latent")}
    if args.rnd:
        torch.manual_seed(args.seed)
        feature_sets["rnd"] = (CrossConditionJEPA(cfg).to(device), "latent")
        feature_sets["raw"] = (None, "raw")

    result = {"ckpt": args.ckpt, "n_test_files": len(test_files)}
    # dataset chứa cả pool + test (feature extraction không cần pairs)
    ds = PairedPECTDataset(
        file_paths=sorted(set(pool) | set(test_files)),
        grid_stride=cfg.grid_stride, samples_per_epoch=None,
        num_partitions=1, star_radii=tuple(cfg.star_radii), seed=args.seed,
        allowed_file_pairs=None)
    entries = file_entries(ds)
    coords_all = ds.coords[:: max(1, args.coord_stride)]

    for name, (mdl, kind) in feature_sets.items():
        # --- train probes trên 16 file pool
        Xtr_l, Ytr_l = [], []
        for fi, fp in enumerate(pool):
            entry = entries[fp]
            coords = file_coords(fp, fi)
            feat = collect_file_features(mdl, entry, coords, ds, device,
                                         args.batch_size, kind)
            dens = probe_defect_labels(coords, ds.offsets,
                                       entry["meta"]["specimen"].lower(), masks)
            if dens is None:
                continue
            Xtr_l.append(feat)
            Ytr_l.append((dens.max(axis=1) > 0).astype(int))
        Xtr = np.concatenate(Xtr_l)
        Ytr = np.concatenate(Ytr_l)
        probes = fit_probes(Xtr, Ytr)
        del Xtr, Ytr, Xtr_l, Ytr_l

        # --- eval zero-shot trên test files
        Xte_l, Yte_l, Gte_l = [], [], []
        specimen_l = []
        for fi, fp in enumerate(test_files):
            entry = entries[fp]
            coords = file_coords(fp, 1000 + fi)
            feat = collect_file_features(mdl, entry, coords, ds, device,
                                         args.batch_size, kind)
            dens = probe_defect_labels(coords, ds.offsets,
                                       entry["meta"]["specimen"].lower(), masks)
            if dens is None:
                continue
            Xte_l.append(feat)
            Yte_l.append((dens.max(axis=1) > 0).astype(int))
            Gte_l.append(np.array([f"k{file_k[fp]}|{file_axis[fp]}"],
                                  dtype=object).repeat(len(coords)))
            specimen_l.append(np.array(
                [entry["meta"]["specimen"]] * len(coords), dtype=object))
        Xte = np.concatenate(Xte_l)
        Yte = np.concatenate(Yte_l)
        Gte = np.concatenate(Gte_l)
        result[name] = evaluate_set(probes, Xte, Yte, Gte)
        # breakdown theo specimen riêng
        Sp = np.concatenate(specimen_l)
        for pname, entry_res in result[name].items():
            sc, clf = probes[pname]
            s = clf.predict_proba(sc.transform(Xte))[:, 1]
            per_sp = {}
            for sp in np.unique(Sp):
                m = Sp == sp
                per_sp[str(sp)] = metrics(Yte[m], s[m])
            entry_res["by_specimen"] = per_sp
        print(f"[test] {name} xong", flush=True)

    out_dir = args.out_dir or str(
        Path(args.ckpt).parent.parent.parent / "eval" /
        f"{Path(args.ckpt).parent.name}_test")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "test.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("\n=== zero-shot defect patch presence (AP/AUC) ===")
    for name in feature_sets:
        print(f"-- {name} --")
        for pname, entry_res in result[name].items():
            o = entry_res["overall"]
            print(f"  {pname:<8} AP={o['ap']:.3f} AUC={o['auc']:.3f} "
                  f"frac+={o['frac_pos']:.3f} n={o['n']}")
    print(f"[test] ghi {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
