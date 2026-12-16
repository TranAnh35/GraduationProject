"""G0: baseline vật lý trên bảng k. Không model, không huấn luyện.

Chạy:

    python experiments/drivers/run_g0_baselines.py            # đầy đủ 81 file
    python experiments/drivers/run_g0_baselines.py --limit 3  # smoke test

Sản phẩm:

    experiments/rebuild/g0_baselines.json
    experiments/rebuild/G0.md
    experiments/rebuild/cache/*.npz          (score map, gitignored)

Đường chạy: restart (`src/train.py`). Driver này không đụng canonical pipeline.

Ngưỡng: fit trên **pixel sound của 16 file source pool** (phân vị `1 - FPR`), áp nguyên
sang test. Biến thể `scanq` (phân vị trên chính scan test) chỉ để đo độ nhạy của ngưỡng,
không phải kết quả chính.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.background import median_background_2d  # noqa: E402
from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402
from src.data.split import extract_file_metadata, split_by_k  # noqa: E402
from src.evaluation.baselines import (  # noqa: E402
    coordinate_prior_maps,
    filtered_ptp,
    prior_for,
    robust_z,
    threshold_from_sound,
)
from src.evaluation.estimator import ScanEvaluation, evaluate_scan, summarise  # noqa: E402

GT_DIRS = {"Corrosion": "corrosion", "Rivet_v1": "rivet_v1", "Rivet_v2": "rivet_v2"}
FPR_TARGET = 0.05
CACHE_VERSION = "g0-v1"
OUT_DIR = ROOT / "experiments" / "rebuild"
CACHE_DIR = OUT_DIR / "cache"
METHODS = ("b1", "b2", "b3")


def log(message: str) -> None:
    try:
        print(f"[g0] {message}", flush=True)
    except UnicodeEncodeError:
        # Console Windows mặc định cp1252: ghi ASCII thay vì chết giữa run.
        print(f"[g0] {message.encode('ascii', 'replace').decode('ascii')}", flush=True)


def discover_files() -> list[str]:
    files = sorted(glob.glob(str(ROOT / "data" / "**" / "*.tdms"), recursive=True))
    if not files:
        raise SystemExit("Không tìm thấy file .tdms nào dưới data/")
    return files


def relpath(path: str) -> str:
    return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")


def gt_mask(specimen: str) -> np.ndarray:
    folder = GT_DIRS.get(specimen)
    if folder is None:
        raise KeyError(f"Không có GT cho specimen {specimen!r}")
    path = ROOT / "data" / "ground_truth" / folder / f"{folder}_gt_mask.npy"
    return np.load(path)


def cached_filtered_ptp(path: str, cache_dir: Path, use_cache: bool = True) -> np.ndarray:
    """`filtered_ptp` có cache theo (đường dẫn, size, mtime, phiên bản)."""
    stat = Path(path).stat()
    key = hashlib.sha1(
        f"{relpath(path)}|{stat.st_size}|{stat.st_mtime_ns}|{CACHE_VERSION}".encode("utf-8")
    ).hexdigest()[:24]
    cache_path = cache_dir / f"{key}.npz"
    if use_cache and cache_path.is_file():
        return np.load(cache_path)["filtered_ptp"]

    cscan = load_canonical_cscan_from_tdms(path)
    score = filtered_ptp(cscan)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, filtered_ptp=score)
    return score


def file_axis_labels(split: dict) -> dict[str, tuple[int, str]]:
    """file -> (k, nhãn trục). Nguồn duy nhất là `split_by_k`, không suy lại."""
    labels: dict[str, tuple[int, str]] = {}
    for k_label, groups in split["test_groups"].items():
        k = int(k_label.split("=")[1])
        for axes_label, files in groups.items():
            for path in files:
                labels[path] = (k, axes_label)
    return labels


def git_revision() -> dict:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        )
        return {"commit": commit, "branch": branch, "dirty": dirty}
    except Exception as exc:  # git không có mặt thì vẫn ghi được kết quả
        return {"commit": None, "branch": None, "dirty": None, "error": str(exc)}


def build_records(
    pool: list[str],
    test: list[str],
    labels: dict[str, tuple[int, str]],
    cache_dir: Path,
    use_cache: bool,
) -> tuple[list[ScanEvaluation], dict]:
    """Chấm B1/B2/B3 trên source pool + test. Trả records và ngưỡng đã dùng."""
    pool_scores: dict[str, np.ndarray] = {}
    pool_gt: dict[str, np.ndarray] = {}
    for path in pool:
        raw = cached_filtered_ptp(path, cache_dir, use_cache)
        pool_scores[path] = robust_z(raw)
        pool_gt[path] = gt_mask(extract_file_metadata(path)["specimen"])

    b1_threshold = threshold_from_sound(
        [pool_scores[p] for p in pool], [pool_gt[p] for p in pool], fpr=FPR_TARGET
    )

    # B2 dùng cùng raw score đã cache; không cache thêm.
    b2_scores = {}
    for path in pool:
        raw = cached_filtered_ptp(path, cache_dir, use_cache)
        b2_scores[path] = robust_z(raw - median_background_2d(raw))
    b2_threshold = threshold_from_sound(
        [b2_scores[p] for p in pool], [pool_gt[p] for p in pool], fpr=FPR_TARGET
    )

    gt_by_specimen: dict[str, list[np.ndarray]] = {}
    for path in pool:
        specimen = extract_file_metadata(path)["specimen"]
        gt_by_specimen.setdefault(specimen, []).append(pool_gt[path])
    priors = coordinate_prior_maps(gt_by_specimen)
    b3_threshold = threshold_from_sound(
        [prior_for(priors, extract_file_metadata(p)["specimen"]) for p in pool],
        [pool_gt[p] for p in pool],
        fpr=FPR_TARGET,
    )
    thresholds = {
        "policy": "train_sound_quantile",
        "fpr_target": FPR_TARGET,
        "b1": round(b1_threshold, 6),
        "b2": round(b2_threshold, 6),
        "b3": round(b3_threshold, 6),
    }
    log(f"ngưỡng train-sound q{100 * (1 - FPR_TARGET):.0f}: {thresholds}")

    records: list[ScanEvaluation] = []
    for scope, files in (("source_pool", pool), ("test", test)):
        for index, path in enumerate(files, start=1):
            meta = extract_file_metadata(path)
            gt = gt_mask(meta["specimen"])
            k, axes = labels.get(path, (0, ""))
            raw = cached_filtered_ptp(path, cache_dir, use_cache)
            b1 = robust_z(raw)
            b2 = robust_z(raw - median_background_2d(raw))
            scan_id = f"{scope}:{relpath(path)}"

            for method, score, threshold in (
                ("b1", b1, b1_threshold),
                ("b2", b2, b2_threshold),
                ("b3", prior_for(priors, meta["specimen"]), b3_threshold),
            ):
                records.append(
                    evaluate_scan(
                        score,
                        gt,
                        threshold,
                        scan_id=scan_id,
                        specimen=meta["specimen"],
                        method=method,
                        k=k,
                        axes=axes,
                    )
                )
            # Biến thể ngưỡng: phân vị trên chính scan (transductive, label-free).
            for method, score in (("b1_scanq", b1), ("b2_scanq", b2)):
                records.append(
                    evaluate_scan(
                        score,
                        gt,
                        float(np.quantile(score, 1.0 - FPR_TARGET)),
                        scan_id=scan_id,
                        specimen=meta["specimen"],
                        method=method,
                        k=k,
                        axes=axes,
                    )
                )
            if index % 10 == 0 or index == len(files):
                log(f"{scope}: {index}/{len(files)} file")

    return records, thresholds


def aggregate(records: list[ScanEvaluation], methods: tuple[str, ...], key) -> dict:
    out: dict[str, dict] = {}
    for method in methods:
        groups: dict[str, list[ScanEvaluation]] = defaultdict(list)
        for record in records:
            if record.method != method:
                continue
            groups[key(record)].append(record)
        out[method] = {str(name): summarise(rows) for name, rows in sorted(groups.items())}
    return out


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def fmt_ci(block: dict, digits: int = 3) -> str:
    mean, lo, hi = block.get("mean"), block.get("lo"), block.get("hi")
    if mean is None:
        return "—"
    if lo is None or hi is None:
        return fmt(mean, digits)
    return f"{fmt(mean, digits)} [{fmt(lo, digits)}, {fmt(hi, digits)}]"


def write_markdown(report: dict, path: Path) -> None:
    meta = report["meta"]
    counts = report["split"]["counts"]
    lines: list[str] = []
    lines.append("# G0 — Baseline vật lý theo bảng k")
    lines.append("")
    lines.append(f"- Thời điểm: {meta['timestamp']}")
    lines.append(f"- Git: `{meta['git']['branch']}` @ `{meta['git']['commit']}`"
                 f"{' (dirty)' if meta['git'].get('dirty') else ''}")
    lines.append(f"- Split fingerprint: `{report['split']['fingerprint'][:16]}`")
    lines.append(f"- Số file: source pool {counts['source_pool']}, test "
                 + ", ".join(f"{k} {v}" for k, v in counts.items() if k != "source_pool"))
    lines.append(f"- Ngưỡng: {report['thresholds']['policy']}, FPR mục tiêu "
                 f"{report['thresholds']['fpr_target']:.2f}")
    lines.append("")
    lines.append("## Bảng chính (test, ngưỡng fit trên train-sound)")
    lines.append("")
    lines.append("| Method | k | n | AP | AP/chance | AUC | POD | FPR | IoU |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for method in ("b1", "b2"):
        for k_label, block in report["by_k"][method].items():
            n = block["n_scans"]
            lines.append(
                f"| {method} | {k_label} | {n} | {fmt_ci(block['ap'])} | "
                f"{fmt_ci(block['ap_ratio'])} | {fmt_ci(block['auc'])} | "
                f"{fmt_ci(block['pod'])} | {fmt_ci(block['fpr'])} | {fmt_ci(block['iou'])} |"
            )
    lines.append("")
    lines.append("## B1/B2 theo specimen (test) — kiểm tra đảo cực")
    lines.append("")
    lines.append("`AUC` âm hơn 0.5 nghĩa là score nghịch dấu với defect. `AUC định hướng` = "
                 "mean(max(AUC, 1-AUC)): mức trần nếu biết trước dấu cho từng specimen.")
    lines.append("")
    lines.append("| Method | Specimen | n | AP | AUC | AUC định hướng |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for method in ("b1", "b2"):
        for specimen, block in report["by_specimen"][method].items():
            oriented = report["polarity"][method].get(specimen, {}).get("mean_oriented")
            lines.append(
                f"| {method} | {specimen} | {block['n_scans']} | {fmt_ci(block['ap'])} | "
                f"{fmt_ci(block['auc'])} | {fmt(oriented)} |"
            )
    lines.append("")
    lines.append("## k=1, tách theo từng trục")
    lines.append("")
    lines.append("| Method | Trục | n | AP | AP/chance | AUC | POD | FPR |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for method in ("b1", "b2"):
        for axes_label, block in report["by_k1_axis"][method].items():
            lines.append(
                f"| {method} | {axes_label} | {block['n_scans']} | {fmt_ci(block['ap'])} | "
                f"{fmt_ci(block['ap_ratio'])} | {fmt_ci(block['auc'])} | "
                f"{fmt_ci(block['pod'])} | {fmt_ci(block['fpr'])} |"
            )
    lines.append("")
    lines.append("## B3 — prior toạ độ (chỉ AP/AUC; n_eff = số specimen, không phải số file)")
    lines.append("")
    lines.append("| Specimen | n file | AP | AP/chance | AUC |")
    lines.append("|---|---:|---:|---:|---:|")
    for specimen, block in report["b3_by_specimen"].items():
        lines.append(
            f"| {specimen} | {block['n_scans']} | {fmt(block['ap']['mean'])} | "
            f"{fmt(block['ap_ratio']['mean'])} | {fmt(block['auc']['mean'])} |"
        )
    lines.append("")
    lines.append("## Độ nhạy của ngưỡng")
    lines.append("")
    lines.append("| Method | Ngưỡng | POD | FPR |")
    lines.append("|---|---|---:|---:|")
    for method in ("b1", "b2", "b1_scanq", "b2_scanq"):
        block = report["threshold_variants"][method]
        lines.append(f"| {method} | {block['policy']} | {fmt_ci(block['pod'])} | "
                     f"{fmt_ci(block['fpr'])} |")
    lines.append("")
    lines.append("## Source pool (chẩn đoán, không phải kết quả test)")
    lines.append("")
    lines.append("| Method | n | AP | AUC | POD | FPR |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for method in METHODS:
        block = report["by_source_pool"][method]["source_pool"]
        lines.append(f"| {method} | {block['n_scans']} | {fmt_ci(block['ap'])} | "
                     f"{fmt_ci(block['auc'])} | {fmt_ci(block['pod'])} | {fmt_ci(block['fpr'])} |")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"đã ghi {relpath(str(path))}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="G0 baseline vật lý")
    parser.add_argument("--limit", type=int, default=0,
                        help="chỉ chạy N file test đầu tiên (smoke test)")
    parser.add_argument("--no-cache", action="store_true", help="bỏ qua cache score map")
    args = parser.parse_args()

    started = time.time()
    files = discover_files()
    split = split_by_k(files)
    labels = file_axis_labels(split)
    pool, test = split["source_pool"], [f for fs in split["test"].values() for f in fs]
    if args.limit:
        test = test[: args.limit]
        labels = {p: labels[p] for p in test}
        for k_label in list(split["test"]):
            split["test"][k_label] = [p for p in split["test"][k_label] if p in labels]
        split["test"] = {k: v for k, v in split["test"].items() if v}

    log(f"{len(files)} file, source pool {len(pool)}, test {len(test)}")
    log(f"counts {split['counts']}")

    records, thresholds = build_records(pool, test, labels, CACHE_DIR, not args.no_cache)
    test_records = [r for r in records if r.scan_id.startswith("test:")]
    pool_records = [r for r in records if r.scan_id.startswith("source_pool:")]

    by_k = aggregate(test_records, METHODS, lambda r: f"k={r.k}")
    by_k1_axis = aggregate(
        [r for r in test_records if r.k == 1], METHODS, lambda r: r.axes
    )
    by_k2_pair = aggregate(
        [r for r in test_records if r.k == 2], METHODS, lambda r: r.axes
    )
    by_specimen = aggregate(test_records, ("b1", "b2"), lambda r: r.specimen)

    polarity: dict[str, dict] = {}
    for method in ("b1", "b2"):
        groups: dict[str, list[float]] = defaultdict(list)
        for record in test_records:
            if record.method == method and record.auc is not None:
                groups[record.specimen].append(record.auc)
        polarity[method] = {
            specimen: {
                "n": len(values),
                "mean_auc": round(float(np.mean(values)), 4),
                "mean_oriented": round(float(np.mean([max(a, 1.0 - a) for a in values])), 4),
            }
            for specimen, values in sorted(groups.items())
        }

    b3_groups: dict[str, list[ScanEvaluation]] = defaultdict(list)
    for record in test_records:
        if record.method == "b3":
            b3_groups[record.specimen].append(record)
    b3_by_specimen = {name: summarise(rows) for name, rows in sorted(b3_groups.items())}

    threshold_variants = {}
    for method, policy in (
        ("b1", "train_sound_quantile"),
        ("b2", "train_sound_quantile"),
        ("b1_scanq", "scan_quantile"),
        ("b2_scanq", "scan_quantile"),
    ):
        rows = [r for r in test_records if r.method == method]
        threshold_variants[method] = {"policy": policy, **{
            field: summarise(rows)[field] for field in ("pod", "fpr")
        }}

    report = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "elapsed_sec": round(time.time() - started, 1),
            "git": git_revision(),
            "script": "experiments/drivers/run_g0_baselines.py",
            "run_path": "restart:src/train.py",
            "limit": args.limit or None,
        },
        "split": {
            "protocol": split["protocol"],
            "base_levels": split["base_levels"],
            "counts": split["counts"],
            "fingerprint": split["fingerprint"],
            "test_by_single_axis": {k: len(v) for k, v in split["test_by_single_axis"].items()},
            "test_by_specimen": {k: len(v) for k, v in split["test_by_specimen"].items()},
        },
        "thresholds": thresholds,
        "by_k": by_k,
        "by_k1_axis": by_k1_axis,
        "by_k2_pair": by_k2_pair,
        "by_specimen": by_specimen,
        "polarity": polarity,
        "by_source_pool": aggregate(pool_records, METHODS, lambda r: "source_pool"),
        "threshold_variants": threshold_variants,
        "b3_by_specimen": b3_by_specimen,
        "per_file": [r.to_dict() for r in test_records],
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "g0_baselines.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"đã ghi {relpath(str(json_path))}")
    write_markdown(report, OUT_DIR / "G0.md")
    log(f"xong sau {report['meta']['elapsed_sec']}s")


if __name__ == "__main__":
    main()
