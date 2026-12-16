"""G1: chạy 7 arm + 2 control trên cùng ngân sách, chấm trên val LOCO.

    python experiments/drivers/run_g1_arms.py                     # 9 run đầy đủ
    python experiments/drivers/run_g1_arms.py --only A1,A3_lam0.1 # chạy một phần
    python experiments/drivers/run_g1_arms.py --epochs 1 --samples-per-epoch 1024 --max-steps-per-epoch 2  # smoke

Chọn arm bằng AP trên val (fold 0 của `leave_one_cell_out`: train 14 file,
val 2 file). Test k=1 chỉ chấm khi có `--score-test-k1` và không dùng để chọn
arm. Output: `experiments/rebuild/g1_arms.json`, `G1.md`, checkpoint từng run
trong `experiments/rebuild/runs/<label>_fold<k>/`.

S1 (latent): dense feature `[h_center, h_center - mean(ring)]`, Mahalanobis fit
trên pixel sound của train, ngưỡng = phân vị 95 của score trên pixel sound
train (cùng chính sách với G0, `src/evaluation/baselines.py:threshold_from_sound`
áp cho score B1/B2; S1 tự tính phân vị tương đương cho khoảng cách Mahalanobis).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.configs.config import arm_config  # noqa: E402
from src.data.paired_dataset import PairedPECTDataset  # noqa: E402
from src.data.pairs import build_pairs, pairs_to_file_tuples  # noqa: E402
from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402
from src.data.split import extract_file_metadata, leave_one_cell_out, split_by_k  # noqa: E402
from src.data.topologies import get_spatial_topology_offsets  # noqa: E402
from src.evaluation.baselines import filtered_ptp, robust_z, threshold_from_sound  # noqa: E402
from src.evaluation.estimator import evaluate_scan, summarise  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402
from src.pipeline.trainer import RebuildTrainer  # noqa: E402

GT_DIRS = {"Corrosion": "corrosion", "Rivet_v1": "rivet_v1", "Rivet_v2": "rivet_v2"}
OUT_DIR = ROOT / "experiments" / "rebuild"

RUN_SPECS = [
    ("A0", dict(arm="A0")),
    ("A1", dict(arm="A1")),
    ("A2", dict(arm="A2")),
    ("A3_lam0.03", dict(arm="A3", suff_weight=0.03)),
    ("A3_lam0.1", dict(arm="A3", suff_weight=0.1)),
    ("A3_lam0.3", dict(arm="A3", suff_weight=0.3)),
    ("A4", dict(arm="A4")),
    ("A1_const", dict(arm="A1", control="const")),
    ("A1_shuf", dict(arm="A1", control="shuf")),
]


def log(msg: str) -> None:
    try:
        print(f"[g1] {msg}", flush=True)
    except UnicodeEncodeError:
        print(f"[g1] {msg.encode('ascii', 'replace').decode('ascii')}", flush=True)


def gt_mask(specimen: str) -> np.ndarray:
    folder = GT_DIRS[specimen]
    return np.load(ROOT / "data" / "ground_truth" / folder / f"{folder}_gt_mask.npy")


def load_cscans(paths) -> dict:
    out = {}
    for i, p in enumerate(paths, 1):
        out[p] = load_canonical_cscan_from_tdms(file_path=p, apply_transforms=True)
        if i % 10 == 0 or i == len(paths):
            log(f"load cscan {i}/{len(paths)}")
    return out


def extract_dense_features(model, cscan: np.ndarray, star_radii, coords, device, batch: int = 4096):
    offsets = get_spatial_topology_offsets("concentric_star", tuple(star_radii), 5)
    pad = int(np.max(np.abs(offsets))) or 1
    padded = np.pad(cscan, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    feats = np.empty((len(coords), 128), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for s in range(0, len(coords), batch):
            chunk = coords[s:s + batch]
            rr = chunk[:, 0:1] + pad + offsets[None, :, 0]
            cc = chunk[:, 1:2] + pad + offsets[None, :, 1]
            patches = padded[rr, cc]  # [n, 25, C]
            x = torch.from_numpy(np.ascontiguousarray(patches.reshape(-1, 5, 5, patches.shape[-1]))).to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                f = model.extract_features(x)
            feats[s:s + len(chunk)] = f.float().cpu().numpy()
    return feats


def fit_mahalanobis(X: np.ndarray):
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / max(1, len(Xc) - 1) + np.eye(X.shape[1]) * (1e-3 * float(np.mean(np.var(X, axis=0))) + 1e-6)
    precision = np.linalg.pinv(cov)
    return mean, precision


def maha_scores(X: np.ndarray, mean, precision) -> np.ndarray:
    Xc = (X - mean).astype(np.float64)
    return np.einsum("ij,jk,ik->i", Xc, precision, Xc).astype(np.float32)


def grid_coords(cscan, stride: int):
    H, W = cscan.shape[:2]
    rr, cc = np.meshgrid(np.arange(0, H, stride), np.arange(0, W, stride), indexing="ij")
    return np.stack([rr.reshape(-1), cc.reshape(-1)], axis=1)


def score_with_model(model, cscans, gt_by_specimen, train_files, star_radii, device,
                     eval_files, method_label, eval_labels=None):
    stride = 4
    sound_feats = []
    for p in train_files:
        meta = extract_file_metadata(p)
        coords = grid_coords(cscans[p], stride)
        feats = extract_dense_features(model, cscans[p], star_radii, coords, device)
        gt = gt_by_specimen[meta["specimen"]]
        sound = gt[coords[:, 0], coords[:, 1]] == 0
        sound_feats.append(feats[sound])
    X = np.concatenate(sound_feats, axis=0)
    mean, precision = fit_mahalanobis(X)
    threshold = float(np.quantile(maha_scores(X, mean, precision), 0.95))
    records = []
    for p in eval_files:
        meta = extract_file_metadata(p)
        coords_all = grid_coords(cscans[p], 1)
        feats = extract_dense_features(model, cscans[p], star_radii, coords_all, device)
        score_map = maha_scores(feats, mean, precision).reshape(cscans[p].shape[:2])
        k_val, axes_val = (eval_labels or {}).get(p, (0, "val_fold"))
        records.append(evaluate_scan(
            score_map, gt_by_specimen[meta["specimen"]], threshold,
            scan_id=f"eval:{Path(p).name}", specimen=meta["specimen"],
            method=method_label, k=k_val, axes=axes_val))
    return records, threshold


def score_physical_baselines(cscans, gt_by_specimen, train_files, val_files):
    def bmaps(p):
        raw = filtered_ptp(cscans[p])
        from src.data.background import median_background_2d
        return robust_z(raw), robust_z(raw - median_background_2d(raw))

    train_maps = {p: bmaps(p) for p in train_files}
    gt_of = lambda p: gt_by_specimen[extract_file_metadata(p)["specimen"]]  # noqa: E731
    thr = [threshold_from_sound([train_maps[p][i] for p in train_files],
                                 [gt_of(p) for p in train_files], fpr=0.05) for i in (0, 1)]
    records = []
    for p in val_files:
        meta = extract_file_metadata(p)
        for label, i in (("B1", 0), ("B2", 1)):
            records.append(evaluate_scan(
                train_maps[p][i] if p in train_maps else bmaps(p)[i], gt_of(p), thr[i],
                scan_id=f"eval:{Path(p).name}", specimen=meta["specimen"],
                method=label, k=0, axes="val_fold"))
    return records


def fmt_ci(block, digits=3):
    if block.get("mean") is None:
        return "—"
    m = f"{block['mean']:.{digits}f}"
    if block.get("lo") is None:
        return m
    return f"{m} [{block['lo']:.{digits}f}, {block['hi']:.{digits}f}]"


def write_markdown(report, path: Path):
    lines = ["# G1 — Arm JEPA + control (val LOCO fold 0)", ""]
    m = report["meta"]
    lines.append(f"- Thời điểm: {m['timestamp']} · git `{m['git'].get('branch')}` @ `{m['git'].get('commit')}`")
    lines.append(f"- Fold: train {len(report['fold']['train'])} file / val {len(report['fold']['val'])} file; "
                 f"epochs={m['epochs']}, seed={m['seed']}")
    lines.append(f"- Split fingerprint: `{report['split_fingerprint'][:16]}`")
    lines.append("")
    lines.append("## Val (S1 Mahalanobis, chọn arm bằng cột AP)")
    lines.append("")
    lines.append("| Run | AP | AP/chance | AUC | POD | FPR | suff (cuối) | care (cuối) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, rows in report["val_by_run"].items():
        fin = report["runs"][label]["final"]
        lines.append(f"| {label} | {fmt_ci(rows['ap'])} | {fmt_ci(rows['ap_ratio'])} | "
                     f"{fmt_ci(rows['auc'])} | {fmt_ci(rows['pod'])} | {fmt_ci(rows['fpr'])} | "
                     f"{fin['suff_loss'] if fin['suff_loss'] is not None else '—'} | "
                     f"{fin['care_loss'] if fin['care_loss'] is not None else '—'} |")
    for label in ("B1", "B2"):
        if label in report.get("baselines_val", {}):
            rows = report["baselines_val"][label]
            lines.append(f"| {label} (vật lý) | {fmt_ci(rows['ap'])} | {fmt_ci(rows['ap_ratio'])} | "
                         f"{fmt_ci(rows['auc'])} | {fmt_ci(rows['pod'])} | {fmt_ci(rows['fpr'])} | — | — |")
    lines.append("")
    v = report["verdict"]
    lines.append("## Kết luận gate")
    lines.append("")
    lines.append(f"- Arm thật tốt nhất theo val AP: **{v['best_real']}** "
                 f"(AP {v['best_real_ap']:.4f} so với A1 {v['a1_ap']:.4f}, C-const {v['const_ap']:.4f}).")
    lines.append(f"- Thắng A1: {v['beats_a1']} · Thắng C-const: {v['beats_const']}")
    if v.get("note"):
        lines.append(f"- Ghi chú: {v['note']}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    log(f"đã ghi {path}")


def git_info():
    try:
        return {"commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip(),
                "branch": subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True).strip(),
                "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())}
    except Exception as exc:
        return {"error": str(exc)}


def main():
    ap = argparse.ArgumentParser(description="G1 arms")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only", default=None, help="danh sách label cách nhau dấu phẩy")
    ap.add_argument("--samples-per-epoch", type=int, default=None)
    ap.add_argument("--max-steps-per-epoch", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--score-test-k1", action="store_true", help="chấm thêm test k=1 (không dùng chọn arm)")
    ap.add_argument("--tag", default="", help="hậu tố tên file output, ví dụ _fold1.._fold7")
    args = ap.parse_args()
    started = time.time()
    device = torch.device(args.device)

    files = sorted(glob.glob(str(ROOT / "data" / "**" / "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    split = split_by_k(files)
    folds = leave_one_cell_out(split["source_pool"])
    fold = folds[args.fold]
    train_files, val_files = list(fold["train"]), list(fold["val"])
    pairs_all = build_pairs(split["source_pool"])
    allowed = pairs_to_file_tuples([p for p in pairs_all if p["family"] == "S"
                                    and p["a"] in train_files and p["b"] in train_files])
    log(f"fold {args.fold}: train {len(train_files)} val {len(val_files)} S pairs {len(allowed)}")

    gt_by_specimen = {s: gt_mask(s) for s in GT_DIRS}
    cscans = load_cscans(train_files + val_files)
    test_k1_paths = [p for fs in split["test_groups"].get("k=1", {}).values() for p in fs] if args.score_test_k1 else []
    if test_k1_paths:
        for p in test_k1_paths:
            if p not in cscans:
                cscans[p] = load_canonical_cscan_from_tdms(file_path=p, apply_transforms=True)

    want = [l for l, _ in RUN_SPECS if args.only is None or l in args.only.split(",")]
    specs = {l: kw for l, kw in RUN_SPECS}

    dataset = PairedPECTDataset(
        file_paths=train_files, grid_stride=4, samples_per_epoch=args.samples_per_epoch,
        num_partitions=10, star_radii=(2, 4, 7), seed=args.seed, allowed_file_pairs=allowed)

    json_path = OUT_DIR / f"g1_arms{args.tag}.json"
    report = {"runs": {}, "val_by_run": {}, "baselines_val": {}, "test_k1_by_run": {}}
    if json_path.is_file() and args.only:
        try:
            old = json.loads(json_path.read_text(encoding="utf-8"))
            report.update({k: old.get(k, {}) for k in report})
        except Exception:
            pass

    for label in want:
        kw = specs[label]
        log(f"run {label}: {kw}")
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        cfg = arm_config(seed=args.seed, epochs=args.epochs,
                         samples_per_epoch=args.samples_per_epoch, **kw)
        model = CrossConditionJEPA(cfg)
        out_dir = OUT_DIR / "runs" / f"{label}_fold{args.fold}{args.tag}"
        trainer = RebuildTrainer(model, cfg, device=device)
        result = trainer.train(dataset, out_dir=str(out_dir), epochs=args.epochs,
                               max_steps_per_epoch=args.max_steps_per_epoch)
        records, threshold = score_with_model(
            model, cscans, gt_by_specimen, train_files, tuple(cfg.star_radii), device,
            val_files, label)
        report["runs"][label] = {
            "arm": cfg.arm, "control": cfg.control, "suff_weight": cfg.suff_weight,
            "final": result["manifest"]["final"], "threshold": threshold,
            "seconds": round(time.time() - started, 1)}
        report["val_by_run"][label] = summarise(records)
        report["runs"][label]["val_per_file"] = [r.to_dict() for r in records]
        if test_k1_paths:
            k1_labels = {}
            for grp, fs in split["test_groups"]["k=1"].items():
                for p in fs:
                    k1_labels[p] = (1, grp)
            trec, _ = score_with_model(
                model, cscans, gt_by_specimen, train_files, tuple(cfg.star_radii), device,
                test_k1_paths, label, eval_labels=k1_labels)
            by_axis: dict = defaultdict(list)
            for r in trec:
                by_axis[r.axes].append(r)
            report["test_k1_by_run"][label] = {
                axis: summarise(rows) for axis, rows in sorted(by_axis.items())}
            report["runs"][label]["test_k1_per_file"] = [r.to_dict() for r in trec]
        log(f"run {label} xong: val AP={report['val_by_run'][label]['ap']['mean']} "
            f"threshold={threshold:.4f}")

    base_records = score_physical_baselines(cscans, gt_by_specimen, train_files, val_files)
    for label in ("B1", "B2"):
        report["baselines_val"][label] = summarise([r for r in base_records if r.method == label])

    def mean_ap(label):
        v = report["val_by_run"].get(label, {}).get("ap", {}).get("mean")
        return float(v) if v is not None else float("-inf")

    real_labels = [l for l in want if not l.endswith(("_const", "_shuf"))]
    best = max(real_labels, key=mean_ap) if real_labels else None
    report["verdict"] = {
        "best_real": best,
        "best_real_ap": mean_ap(best) if best else None,
        "a1_ap": mean_ap("A1"),
        "const_ap": mean_ap("A1_const"),
        "beats_a1": bool(best and mean_ap(best) > mean_ap("A1")),
        "beats_const": bool(best and mean_ap(best) > mean_ap("A1_const")),
        "note": ("chỉ một fold val (2 file) — thắng/thua ở mức này là tín hiệu chọn arm, "
                 "không phải kết luận tổng quát; bảng k đầy đủ ở G3."),
    }
    report["meta"] = {
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "git": git_info(), "epochs": args.epochs, "seed": args.seed,
        "elapsed_sec": round(time.time() - started, 1),
        "run_path": "restart:src/train.py (`experiments/drivers/run_g1_arms.py`)",
    }
    report["split_fingerprint"] = split["fingerprint"]
    report["fold"] = {"index": args.fold, "val_cell": fold["val_cell"],
                      "train": train_files, "val": val_files, "n_s_pairs": len(allowed)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    write_markdown(report, OUT_DIR / f"G1{args.tag}.md")
    log(f"xong sau {report['meta']['elapsed_sec']}s -> {json_path}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
