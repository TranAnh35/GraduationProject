"""Bộ đánh giá latent nhiều lớp (PLAN.md mục 6, sửa đổi 2026-12-16).

Chấm lại checkpoint đã train bằng ba lớp độc lập:
1. Động lực huấn luyện: đọc history trong checkpoint (loss từng thành phần,
   độ ổn định đuôi, effective rank).
2. Chẩn đoán latent: amplitude decodability (Ridge R²), condition decodability
   (probe đoán sensor/waveform/liftoff), effective rank, cross-condition
   retrieval cùng toạ độ.
3. Đầu đọc downstream: D1 Mahalanobis, D2 kNN, D3 linear probe có giám sát —
   trên cả feature center_diff. `--random` chấm encoder chưa train (control RND).

Ví dụ:
    python experiments/drivers/eval_latent_suite.py --checkpoint experiments/rebuild/runs/A1_fold0/checkpoint.pt --label A1_e12
    python experiments/drivers/eval_latent_suite.py --checkpoint experiments/rebuild/runs/A1_fold0/checkpoint.pt --label RND --random

Ngưỡng của mọi đầu đọc đều là phân vị 95 của score trên pixel sound của train;
nhãn chỉ được đọc trên train (fit) và val (chấm). Chấm ở stride 2 để chạy đủ
nhanh trên CPU; stride 1 dành cho vòng G3.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics as st
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402
from src.data.split import extract_file_metadata, leave_one_cell_out, split_by_k  # noqa: E402
from src.data.topologies import get_spatial_topology_offsets  # noqa: E402
from src.evaluation.estimator import evaluate_scan  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402

GT_DIRS = {"Corrosion": "corrosion", "Rivet_v1": "rivet_v1", "Rivet_v2": "rivet_v2"}
OUT_DIR = ROOT / "experiments" / "rebuild"
FPR_TARGET = 0.05


def log(m):
    print(f"[suite] {m}", flush=True)


def gt_mask(specimen):
    folder = GT_DIRS[specimen]
    return np.load(ROOT / "data" / "ground_truth" / folder / f"{folder}_gt_mask.npy")


def grid_coords(shape, stride):
    H, W = shape[:2]
    rr, cc = np.meshgrid(np.arange(0, H, stride), np.arange(0, W, stride), indexing="ij")
    return np.stack([rr.reshape(-1), cc.reshape(-1)], axis=1)


def patches_for(cscan, coords, star_radii):
    offsets = get_spatial_topology_offsets("concentric_star", tuple(star_radii), 5)
    pad = int(np.max(np.abs(offsets))) or 1
    padded = np.pad(cscan, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    rr = coords[:, 0:1] + pad + offsets[None, :, 0]
    cc = coords[:, 1:2] + pad + offsets[None, :, 1]
    return padded[rr, cc]  # [N, 25, C]


def encode(model, cscan, coords, star_radii, device, want_center=False, batch=2048):
    out = []
    with torch.no_grad():
        for s in range(0, len(coords), batch):
            p = patches_for(cscan, coords[s:s + batch], star_radii)
            x = torch.from_numpy(np.ascontiguousarray(p.reshape(-1, 5, 5, p.shape[-1]))).to(device)
            if want_center:
                h = model.encode_all(x)[:, 0, :]
            else:
                h = model.extract_features(x)
            out.append(h.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def center_logamp(cscan, coords, star_radii):
    p = patches_for(cscan, coords, star_radii).astype(np.float32)
    b = np.median(p, axis=1)  # [N, C]
    ptp = lambda a: a.max(-1) - a.min(-1)  # noqa: E731
    return np.log(ptp(p[:, 0, :]) / np.maximum(ptp(b), 1e-6) + 1e-6)


def history_report(hist):
    rep = {}
    for k, v in (hist or {}).items():
        if k in ("epoch", "lr", "seconds") or not v:
            continue
        v = [x for x in v if x is not None]
        if not v:
            continue
        tail = v[-max(1, len(v) // 4):]
        rep[k] = {
            "first": float(v[0]), "last": float(v[-1]),
            "tail_mean": float(sum(tail) / len(tail)),
            "tail_std": float(st.pstdev(tail)) if len(tail) > 1 else 0.0,
        }
    return rep


def effective_rank(X):
    Xc = X - X.mean(0)
    cov = (Xc.T @ Xc) / max(1, len(Xc) - 1)
    eig = np.linalg.eigvalsh(cov).clip(min=0)
    return float((eig.sum() ** 2) / max(1e-30, float((eig ** 2).sum())))


def main():
    ap = argparse.ArgumentParser(description="Latent evaluation suite")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--random", action="store_true", help="bỏ qua trọng số checkpoint (control RND)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stride-fit", type=int, default=4)
    ap.add_argument("--stride-eval", type=int, default=2)
    args = ap.parse_args()
    started = time.time()
    device = torch.device(args.device)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg_dict = {k: v for k, v in ck.get("config", {}).items()
                if k in CrossConditionConfig.__dataclass_fields__}
    cfg = CrossConditionConfig(**cfg_dict)
    torch.manual_seed(999 if args.random else 0)
    model = CrossConditionJEPA(cfg)
    if not args.random:
        model.load_state_dict(ck["model_state"])
    model.to(device).eval()

    files = sorted(glob.glob(str(ROOT / "data" / "**" / "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    split = split_by_k(files)
    fold = leave_one_cell_out(split["source_pool"])[args.fold]
    train_files, val_files = list(fold["train"]), list(fold["val"])
    gt_by = {s: gt_mask(s) for s in GT_DIRS}
    cscans = {}
    for p in train_files + val_files:
        cscans[p] = load_canonical_cscan_from_tdms(file_path=p, apply_transforms=True)
    log(f"loaded {len(cscans)} cscans")

    def feats_for(paths, stride):
        blocks, labels, amps, metas = [], [], [], []
        for p in paths:
            meta = extract_file_metadata(p)
            coords = grid_coords(cscans[p].shape, stride)
            blocks.append(encode(model, cscans[p], coords, cfg.star_radii, device))
            labels.append(gt_by[meta["specimen"]][coords[:, 0], coords[:, 1]])
            amps.append(center_logamp(cscans[p], coords, cfg.star_radii))
            metas.extend([meta] * len(coords))
        return (np.concatenate(blocks), np.concatenate(labels),
                np.concatenate(amps), metas)

    Xtr, ytr, atr, mtr = feats_for(train_files, args.stride_fit)
    Xva, yva, ava, mva = feats_for(val_files, args.stride_fit)
    log(f"fit feats {Xtr.shape} val feats {Xva.shape}")

    diag = {"effective_rank_sound": effective_rank(Xtr[ytr == 0])}

    # Amplitude decodability (Ridge, fit train pixel, đo val)
    scaler = StandardScaler().fit(Xtr)
    ridge = Ridge(alpha=1.0).fit(scaler.transform(Xtr), atr)
    diag["amplitude_ridge_r2"] = float(r2_score(ava, ridge.predict(scaler.transform(Xva))))

    # Condition decodability trên pixel sound
    rng = np.random.default_rng(0)
    snd_tr = np.where(ytr == 0)[0]
    snd_va = np.where(yva == 0)[0]
    if len(snd_tr) > 40000:
        snd_tr = rng.choice(snd_tr, 40000, replace=False)
    diag["condition_probe_acc"] = {}
    for axis in ("sensor", "waveform", "liftoff"):
        y_a = np.array([m[axis] for m in mtr])[snd_tr]
        y_b = np.array([m[axis] for m in mva])[snd_va]
        clf = LogisticRegression(max_iter=1000, C=1.0)
        clf.fit(scaler.transform(Xtr[snd_tr]), y_a)
        diag["condition_probe_acc"][axis] = float(clf.score(scaler.transform(Xva[snd_va]), y_b))

    # Cross-condition retrieval cùng toạ độ (cặp train cùng specimen, khác sensor)
    diag["retrieval"] = None
    by_spec: dict[str, list] = {}
    for p in train_files:
        by_spec.setdefault(extract_file_metadata(p)["specimen"], []).append(p)
    for spec, paths in by_spec.items():
        sensors = {extract_file_metadata(p)["sensor"]: p for p in paths}
        if len(sensors) < 2:
            continue
        pa, pb = list(sensors.values())[:2]
        coords = grid_coords(cscans[pa].shape, 16)
        ha = encode(model, cscans[pa], coords, cfg.star_radii, device, want_center=True)
        hb = encode(model, cscans[pb], coords, cfg.star_radii, device, want_center=True)
        ha_n = ha / np.linalg.norm(ha, axis=1, keepdims=True).clip(min=1e-9)
        hb_n = hb / np.linalg.norm(hb, axis=1, keepdims=True).clip(min=1e-9)
        sim = ha_n @ hb_n.T
        top1 = (sim.argmax(1) == np.arange(len(coords)))
        rank = (sim > np.diag(sim)[:, None]).sum(1)
        diag["retrieval"] = {
            "pair": [Path(pa).name, Path(pb).name], "n_coords": int(len(coords)),
            "top1_same_coord": float(top1.mean()), "top5_same_coord": float((rank < 5).mean()),
            "chance_top1": float(1.0 / len(coords)),
        }
        break

    # Đầu đọc D1/D2/D3 trên val stride-eval
    sound_tr = Xtr[ytr == 0]
    mean_s = sound_tr.mean(0)
    Xc = sound_tr - mean_s
    cov = (Xc.T @ Xc) / max(1, len(Xc) - 1) + np.eye(Xtr.shape[1]) * (
        1e-3 * float(np.mean(np.var(sound_tr, axis=0))) + 1e-6)
    prec = np.linalg.pinv(cov)

    def maha(X):
        D = (X - mean_s).astype(np.float64)
        return np.einsum("ij,jk,ik->i", D, prec, D).astype(np.float32)

    ref_idx = rng.choice(len(sound_tr), min(20000, len(sound_tr)), replace=False)
    ref = sound_tr[ref_idx]
    ref_mean, ref_std = ref.mean(0), ref.std(0).clip(min=1e-6)
    knn = NearestNeighbors(n_neighbors=11).fit((ref - ref_mean) / ref_std)

    def knn_score(X):
        d, _ = knn.kneighbors((X - ref_mean) / ref_std)
        return d[:, :10].mean(1)

    probe = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
    probe.fit(scaler.transform(Xtr), (ytr == 1).astype(int))

    def probe_score(X):
        return probe.predict_proba(scaler.transform(X))[:, 1]

    scorers = {"D1_maha": maha, "D2_knn": knn_score, "D3_linear": probe_score}
    thresholds = {name: float(np.quantile(fn(Xtr[ytr == 0]), 1 - FPR_TARGET))
                  for name, fn in scorers.items()}

    records = []
    for p in val_files:
        meta = extract_file_metadata(p)
        coords = grid_coords(cscans[p].shape, args.stride_eval)
        X = encode(model, cscans[p], coords, cfg.star_radii, device)
        gt_sub = gt_by[meta["specimen"]][coords[:, 0], coords[:, 1]].reshape(
            int(math.ceil(cscans[p].shape[0] / args.stride_eval)),
            int(math.ceil(cscans[p].shape[1] / args.stride_eval)))
        for name, fn in scorers.items():
            smap = fn(X).reshape(gt_sub.shape)
            records.append(evaluate_scan(
                smap, gt_sub, thresholds[name],
                scan_id=Path(p).name, specimen=meta["specimen"],
                method=f"{args.label}:{name}", k=0, axes=f"fold{args.fold}_s{args.stride_eval}"))

    report = {
        "label": args.label, "random_control": bool(args.random),
        "checkpoint": str(Path(args.checkpoint).resolve().relative_to(ROOT)).replace("\\", "/"),
        "fold": args.fold, "device": args.device,
        "stride_fit": args.stride_fit, "stride_eval": args.stride_eval,
        "history": {} if args.random else history_report(ck.get("history", {})),
        "diagnostics": diag,
        "thresholds": thresholds,
        "downstream": [r.to_dict() for r in records],
        "elapsed_sec": round(time.time() - started, 1),
    }
    out = OUT_DIR / f"latent_suite_{args.label}_fold{args.fold}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log(f"eff_rank={diag['effective_rank_sound']:.1f} amp_R2={diag['amplitude_ridge_r2']:.3f} "
        f"retrieval={diag.get('retrieval')}")
    for name in scorers:
        rows = [r for r in records if r.method.endswith(name)]
        aps = [r.ap for r in rows if r.ap is not None]
        aucs = [r.auc for r in rows if r.auc is not None]
        log(f"{args.label}:{name} AP={np.mean(aps):.4f} AUC={np.mean(aucs):.4f} (n={len(rows)})")
    log(f"đã ghi {out}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
