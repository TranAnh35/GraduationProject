"""
Generate inventory.json, provenance.json, and checksums.sha256 for WO-20261027-03 (R3) artifacts.
Includes all artifacts: bundles, manifests, metrics CSV, summaries, audits, and feature cache files.
"""

import os
import sys
import json
import glob
import hashlib
import platform
import argparse
import subprocess

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.utils.manifest_utils import (
    compute_sha256,
    get_git_info,
    normalize_rel_path,
)


def get_environment_info():
    import numpy as np
    import torch
    import sklearn
    import scipy
    return {
        "os": platform.platform(),
        "python_version": sys.version,
        "executable": sys.executable,
        "torch_version": torch.__version__,
        "sklearn_version": sklearn.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def generate_inventory_and_checksums(wo_dir: str, work_order_tag: str = "WO-20261027-03"):
    os.makedirs(wo_dir, exist_ok=True)
    all_files = []
    checksums = {}
    categorized = {
        "manifests": [],
        "readout_bundles": [],
        "summaries": [],
        "metrics_csv": [],
        "audits": [],
        "feature_cache": [],
        "other": [],
    }

    for root, dirs, files in os.walk(wo_dir):
        for f in files:
            if f in ("inventory.json", "provenance.json", "checksums.sha256"):
                continue
            full_path = os.path.join(root, f)
            rel_path = os.path.relpath(full_path, wo_dir).replace("\\", "/")
            sha = compute_sha256(full_path)
            size_bytes = os.path.getsize(full_path)
            checksums[rel_path] = sha

            record = {
                "path": rel_path,
                "sha256": sha,
                "size_bytes": size_bytes,
            }
            all_files.append(record)

            # Categorize
            if "manifest" in f:
                categorized["manifests"].append(record)
            elif f.endswith(".joblib"):
                categorized["readout_bundles"].append(record)
            elif "summary" in f and f.endswith(".json"):
                categorized["summaries"].append(record)
            elif f.endswith(".csv"):
                categorized["metrics_csv"].append(record)
            elif "audit" in f or "audits" in rel_path:
                categorized["audits"].append(record)
            elif "feature_cache" in rel_path or f.endswith(".npy"):
                categorized["feature_cache"].append(record)
            else:
                categorized["other"].append(record)

    all_files.sort(key=lambda x: x["path"])

    # 1. Write checksums.sha256
    chk_path = os.path.join(wo_dir, "checksums.sha256")
    with open(chk_path, "w", encoding="utf-8") as f:
        for item in all_files:
            f.write(f"{item['sha256']}  {item['path']}\n")
    print(f"[OK] Wrote {len(all_files)} checksums to: {chk_path}")

    # 2. Write inventory.json
    inv_path = os.path.join(wo_dir, "inventory.json")
    with open(inv_path, "w", encoding="utf-8") as f:
        json.dump({
            "work_order": work_order_tag,
            "total_artifacts": len(all_files),
            "counts_by_category": {k: len(v) for k, v in categorized.items()},
            "artifacts_by_category": categorized,
            "artifacts_flat": all_files,
        }, f, indent=2)
    print(f"[OK] Wrote structured inventory to: {inv_path}")

    # 3. Write provenance.json and code_snapshot.diff
    git_info = get_git_info(ROOT_DIR)
    git_diff_summary = None
    git_diff_full = ""
    try:
        env = os.environ.copy()
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        env["GIT_CONFIG_GLOBAL"] = "NUL" if sys.platform == "win32" else "/dev/null"
        git_diff_summary = subprocess.check_output(
            ["git", "diff", "--stat"], cwd=ROOT_DIR, env=env, stderr=subprocess.DEVNULL
        ).decode("utf-8", errors="ignore").strip()
        git_diff_full = subprocess.check_output(
            ["git", "diff"], cwd=ROOT_DIR, env=env, stderr=subprocess.DEVNULL
        ).decode("utf-8", errors="ignore")
    except Exception:
        git_diff_summary = "unable_to_obtain"

    diff_path = os.path.join(wo_dir, "code_snapshot.diff")
    with open(diff_path, "w", encoding="utf-8") as f:
        f.write(git_diff_full)
    print(f"[OK] Wrote full code snapshot diff to: {diff_path}")

    # Canonical transform and GT checksums
    transform_csv = os.path.join(ROOT_DIR, "data", "ground_truth", "raw_tdms_rotate_crop.csv")
    csv_sha = compute_sha256(transform_csv) if os.path.isfile(transform_csv) else "missing"

    gt_checksums = {}
    for p in glob.glob(os.path.join(ROOT_DIR, "data", "ground_truth", "**", "*"), recursive=True):
        if os.path.isfile(p):
            rel = os.path.relpath(p, ROOT_DIR).replace("\\", "/")
            gt_checksums[rel] = compute_sha256(p)

    prov = {
        "work_order": work_order_tag,
        "description": "WO-20261028-01 Canonical Registration, Strict Model Identity & Replay",
        "environment": get_environment_info(),
        "git": {
            **git_info,
            "diff_stat": git_diff_summary,
            "code_snapshot_file": "code_snapshot.diff",
        },
        "ground_truth_and_registration": {
            "transform_csv_path": "data/ground_truth/raw_tdms_rotate_crop.csv",
            "transform_csv_sha256": csv_sha,
            "gt_checksums": gt_checksums,
        },
        "protocol_contract": {
            "split_mode": "cross_condition",
            "train_val_test_counts": [18, 6, 57],
            "evaluation_metric": "transductive_probe_transfer",
            "seeds": [42, 43, 44],
            "representations": [
                "Raw waveform 130D",
                "FFT log1p(abs(rFFT)) 64D",
                "JEPA exp71a 128D",
                "Random JEPA 128D",
            ],
            "validity_contract": "GT: 1=Defect, 0=Background, -1=Ignore. Discard -1 before scoring/selection.",
            "sizing_contract": "Ridge on log1p(CAD defect diameters mm). Pixel-weighted and object-weighted controls.",
            "registration_contract": "Strict fail-closed canonical coordinate transform independently of CWD.",
        },
    }
    prov_path = os.path.join(wo_dir, "provenance.json")
    with open(prov_path, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)
    print(f"[OK] Wrote provenance to: {prov_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wo_dir", type=str, default=os.path.join(ROOT_DIR, "src", "experiments", "wo_20261028_registration"))
    parser.add_argument("--tag", type=str, default="WO-20261028-01")
    args = parser.parse_args()
    generate_inventory_and_checksums(args.wo_dir, args.tag)
