"""
Official Controlled Protocol Benchmark Runner for Work Order WO-20261027-02 (Task R4).

Performs strict paired comparative benchmark on frozen representations:
1. Raw waveform: 128 temporal samples + Vpp + RMS (130 dims)
2. FFT: log1p(abs(rFFT)) without DC bin (64 dims)
3. Pretrained JEPA exp71a (128 dims: concat 64 center + 64 context)
4. Random JEPA: identical architecture, random weights, no SSL pretraining (128 dims)

Evaluation Recipes:
- Raw LR (StandardScaler + LogisticRegression)
- Per-scan Whitening + LR (P1u_s2 deployable TTA)
- Median-Center-Only LR (to separate centering from whitening)
- Unsupervised Mahalanobis Anomaly Distance (no GT in distance computation)

Operating & Downstream Metrics:
- Source-val locked threshold (F1-optimal on 6 Val scans applied to 57 Test scans)
- Operational Recall, FPR, Precision, and IoU at source-val locked threshold
- Unsupervised Otsu threshold and background FPR
- Diagnostic ROC Recall at fixed FPR 1% and 5%
- Conditional CAD Defect Sizing on Corrosion (log1p/expm1, median per CAD object, MAE, R2 vs source-train constant baseline)

Reproducibility Packet:
- Model & Readout Bundles saved to `readouts/`
- Sampled coordinate indices saved to `readouts/`
- Real feature caching with SHA256-invalidated cache keys
- Authoritative Protocol Manifest with all TDMS and GT SHA256 checksums
"""

import os as _os
import sys as _sys

# Standalone experiment driver: make the `src` package importable when run directly.
_DRIVER_SRC = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "src"
)
if _DRIVER_SRC not in _sys.path:
    _sys.path.insert(0, _DRIVER_SRC)

_DRIVER_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _DRIVER_DIR not in _sys.path:
    _sys.path.insert(0, _DRIVER_DIR)

_DRIVER_REPO = _os.path.dirname(_os.path.dirname(_DRIVER_DIR))
if _DRIVER_REPO not in _sys.path:
    _sys.path.insert(0, _DRIVER_REPO)

import os
import sys
import glob
import json
import csv
import hashlib
import argparse
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import torch
import joblib
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.configs.config import CrossConditionConfig
from src.models.cross_condition_jepa import CrossConditionJEPA
from src.data.preprocessing import (
    load_canonical_cscan_from_tdms,
    get_canonical_transformer,
)
from src.data.split import (
    get_canonical_train_val_test_splits,
    extract_file_metadata,
)
from src.utils.manifest_utils import (
    compute_sha256,
    normalize_rel_path,
    build_cache_key,
    build_protocol_manifest,
    compute_model_state_identity,
)
from src.downstream.test_time_adaptation import unsup_trimmed_bg_stats
from src.evaluation.cscan_extractor import CScanFeatureExtractor
from src.evaluation.downstream_benchmarks import (
    compute_unsup_mahalanobis_scores,
    evaluate_anomaly_scores,
    compute_otsu_threshold,
    compute_roc_recall_at_fpr,
    compute_cad_instance_sizing,
)
from src.evaluate import load_ground_truth_masks, build_corrosion_diameter_map


def extract_raw_features(cscan: np.ndarray) -> np.ndarray:
    """Raw waveform 128 + Vpp (1) + RMS (1) = 130 dimensions."""
    data = cscan.astype(np.float32)
    vpp = np.ptp(data, axis=-1, keepdims=True).astype(np.float32)
    rms = np.sqrt(np.mean(data ** 2, axis=-1, keepdims=True)).astype(np.float32)
    return np.concatenate([data, vpp, rms], axis=-1)


def extract_fft_features(cscan: np.ndarray) -> np.ndarray:
    """FFT features: log1p(abs(rFFT)) dropping DC bin = 64 dimensions."""
    data = cscan.astype(np.float64)
    rfft = np.fft.rfft(data, axis=-1)
    mag = np.abs(rfft[..., 1:])  # drop bin 0 -> 64 bins
    return np.log1p(mag).astype(np.float32)


def median_center_features(flat_z: np.ndarray) -> np.ndarray:
    """Per-scan median centering (without whitening)."""
    med = np.median(flat_z, axis=0, keepdims=True)
    return (flat_z - med).astype(np.float32)


def whiten_features(flat_z: np.ndarray, keep_q: float = 0.75, eps: float = 1e-2) -> np.ndarray:
    """Per-scan unsupervised trimmed background whitening (P1u_s2)."""
    mu_bg, W_bg = unsup_trimmed_bg_stats(flat_z, keep_q=keep_q, eps=eps)
    return (flat_z - mu_bg).dot(W_bg).astype(np.float32)


def find_f1_optimal_threshold(scores_list: List[np.ndarray], masks_list: List[np.ndarray]) -> float:
    """
    Finds decision threshold maximizing F1 score across validation scans under the strict validity contract.
    Only pixels with mask == 1 (defect) or mask == 0 (sound background) are valid; mask == -1 is ignored.
    Candidate thresholds and FP/FN calculations are strictly isolated from ignore pixels.
    """
    valid_scores = []
    valid_targets = []
    for s, m in zip(scores_list, masks_list):
        flat_s = s.reshape(-1)
        flat_m = m.reshape(-1)
        v = (flat_m == 1) | (flat_m == 0)
        if np.any(v):
            valid_scores.append(flat_s[v])
            valid_targets.append(flat_m[v].astype(np.int64))

    if not valid_scores:
        return 0.5

    all_scores = np.concatenate(valid_scores)
    all_targets = np.concatenate(valid_targets)

    # Sample percentiles strictly from valid pixels
    candidates = np.percentile(all_scores, np.linspace(80, 99.9, 100))
    best_f1, best_tau = 0.0, float(np.median(candidates))

    pos_gt = (all_targets == 1)
    neg_gt = (all_targets == 0)
    n_pos_gt = int(np.sum(pos_gt))
    if n_pos_gt == 0:
        return best_tau

    for tau in candidates:
        pred_pos = (all_scores >= tau)
        tp = int(np.sum(pred_pos & pos_gt))
        fp = int(np.sum(pred_pos & neg_gt))
        fn = n_pos_gt - tp

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec) / max(1e-8, prec + rec)
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)

    return best_tau


def parse_args():
    parser = argparse.ArgumentParser(description="Official WO-20261027-02 R4 Protocol Benchmark")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to exp71a checkpoint")
    parser.add_argument("--data_dir", type=str, default="data", help="Root data directory containing TDMS files")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory for R4 benchmark artifacts")
    parser.add_argument("--split_mode", type=str, default="cross_condition", choices=["cross_condition", "cross_specimen"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Random seeds for sampling & random models")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=8192)
    parser.add_argument("--self_calibration", type=lambda v: v.lower() == "true", default=True)
    parser.add_argument("--tta_trim_ratio", type=float, default=0.75)
    parser.add_argument("--tta_shrinkage", type=float, default=1e-2)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)

    # Resolve output directory
    if args.out_dir is not None:
        out_dir = os.path.abspath(args.out_dir)
    else:
        out_dir = os.path.join(
            ROOT_DIR, "src",
            "experiments", "wo_20261028_registration", "benchmarks"
        )
    os.makedirs(out_dir, exist_ok=True)
    readouts_dir = os.path.join(out_dir, "readouts")
    os.makedirs(readouts_dir, exist_ok=True)
    cache_dir = os.path.join(out_dir, "feature_cache")
    os.makedirs(cache_dir, exist_ok=True)
    random_states_dir = os.path.join(out_dir, "random_states")
    os.makedirs(random_states_dir, exist_ok=True)

    # Resolve checkpoint
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        default_ckpt = os.path.join(
            ROOT_DIR, "experiments", "cross_condition", "runs",
            "exp71a_with_linv_20261025_170051", "checkpoints",
            "best_cross_condition_jepa.pt"
        )
        if os.path.isfile(default_ckpt):
            ckpt_path = default_ckpt
        else:
            raise FileNotFoundError(f"Checkpoint not found at: {default_ckpt}")
    ckpt_sha256 = compute_sha256(ckpt_path)

    print("=" * 80)
    print("WORK ORDER WO-20261027-02: TASK R4 CONTROLLED COMPARATIVE BENCHMARK")
    print(f"  Checkpoint:       {ckpt_path} (SHA256: {ckpt_sha256[:12]}...)")
    print(f"  Output Dir:       {out_dir}")
    print(f"  Split Mode:       {args.split_mode}")
    print(f"  Seeds:            {args.seeds}")
    print(f"  Device:           {args.device}")
    print("=" * 80, flush=True)

    # 1. Discover files & GT
    data_dir = args.data_dir if os.path.isabs(args.data_dir) else os.path.join(ROOT_DIR, args.data_dir)
    assert os.path.isdir(data_dir), f"Data directory not found: {data_dir}"
    all_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.tdms"), recursive=True))
    all_files = [f for f in all_files if not f.endswith("_index.tdms") and "checkpoint" not in f]
    assert len(all_files) == 81, f"Expected 81 TDMS files, found {len(all_files)}"
    gt_masks = load_ground_truth_masks(data_dir)
    get_canonical_transformer()

    # Canonical split (18 train / 6 val / 57 test under cross_condition)
    splits = get_canonical_train_val_test_splits(all_files, seed=42, split_mode=args.split_mode)
    train_files = splits["train"]
    val_files = splits["val"]
    test_files = splits["test"]

    # 2. Load Pretrained JEPA Model & Extractor
    print("\n[STEP 1/5] Loading Pretrained JEPA Model...")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_cfg = ckpt.get("config")
    jepa_config = CrossConditionConfig()
    if raw_cfg is not None:
        source_dict = vars(raw_cfg) if hasattr(raw_cfg, "__dict__") else (raw_cfg if isinstance(raw_cfg, dict) else {})
        for k, v in source_dict.items():
            if hasattr(jepa_config, k):
                setattr(jepa_config, k, v)
    pretrained_model = CrossConditionJEPA(jepa_config).to(device)
    pretrained_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    pretrained_model.eval()
    pretrained_extractor = CScanFeatureExtractor(pretrained_model, device=device, batch_size=args.batch_size)

    # Effective recipe dictionaries for strict cache key calculation
    preprocessing_cfg = {
        "temporal_samples": int(getattr(jepa_config, "temporal_samples", 128)),
        "sampling_freq_mhz": float(getattr(jepa_config, "sampling_freq_mhz", 50.0)),
        "detrend": True,
        "lowpass_cutoff": 2500.0,
        "fs": 25600.0,
        "order": 4,
        "normalization": "global_peak",
        "raster_correction": True,
    }
    topology_cfg = {
        "spatial_topology": str(getattr(jepa_config, "spatial_topology", "concentric_star")),
        "star_radii": list(getattr(jepa_config, "star_radii", [1, 3, 7])),
        "grid_size": int(getattr(jepa_config, "grid_size", 5)),
    }
    calibration_cfg = {
        "self_calib": bool(args.self_calibration),
        "tta_trim_ratio": float(args.tta_trim_ratio),
        "tta_shrinkage": float(args.tta_shrinkage),
    }

    transformer = get_canonical_transformer()
    cache_manifest_entries: Dict[str, Any] = {}

    # 3. Cache Features across all 81 files with robust cache keys
    print(f"\n[STEP 2/5] Caching Raw, FFT, and Pretrained JEPA features across {len(all_files)} scans...")
    file_features: Dict[str, Dict[str, np.ndarray]] = {}

    pbar_cache = tqdm(all_files, desc="Extracting base features", file=sys.stdout, dynamic_ncols=True)
    for fp in pbar_cache:
        f_hash = compute_sha256(fp)
        file_t = transformer.get_transform(fp)
        cache_key_jepa = build_cache_key(
            ckpt_sha256,
            f_hash,
            preprocessing_cfg,
            topology_cfg,
            calibration_cfg,
            "jepa_128",
            transform_csv_sha256=transformer.csv_sha256,
            file_transform=file_t,
            code_version="cross_condition_v2",
        )
        cache_file_jepa = os.path.join(cache_dir, f"{cache_key_jepa}.npy")

        cscan = load_canonical_cscan_from_tdms(fp, transformer=transformer)
        if not np.all(np.isfinite(cscan)):
            raise ValueError(f"Non-finite values encountered in canonical cscan for '{fp}'")
        raw_feat = extract_raw_features(cscan)
        fft_feat = extract_fft_features(cscan)

        if os.path.isfile(cache_file_jepa):
            jepa_feat = np.load(cache_file_jepa)
        else:
            jepa_feat = pretrained_extractor.extract_full_cscan(cscan, self_calibrate=args.self_calibration)
            if not np.all(np.isfinite(jepa_feat)):
                raise ValueError(f"Non-finite values encountered in pretrained JEPA features for '{fp}'")
            np.save(cache_file_jepa, jepa_feat)

        file_features[fp] = {
            "raw": raw_feat,
            "fft": fft_feat,
            "jepa": jepa_feat,
        }
        rel_f = os.path.relpath(fp, ROOT_DIR).replace("\\", "/")
        cache_manifest_entries[f"{rel_f}:jepa_pretrained_128"] = {
            "file": rel_f,
            "representation": "jepa_pretrained_128",
            "model_identity_sha256": ckpt_sha256,
            "input_file_sha256": f_hash,
            "cache_key": cache_key_jepa,
            "cache_file": os.path.relpath(cache_file_jepa, ROOT_DIR).replace("\\", "/"),
            "effective_transform": file_t,
        }

    # 4. Multi-seed Evaluation Loop
    all_master_rows: List[Dict[str, Any]] = []

    for seed in args.seeds:
        print(f"\n" + "-" * 70)
        print(f"RUNNING BENCHMARK FOR SEED {seed}")
        print("-" * 70, flush=True)

        # 4a. Initialize Random JEPA for this seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random_model = CrossConditionJEPA(jepa_config).to(device)
        random_model.eval()
        rand_state_hash = compute_model_state_identity(random_model)
        rand_state_file = os.path.join(random_states_dir, f"random_model_s{seed}.pt")
        if not os.path.isfile(rand_state_file):
            torch.save(random_model.state_dict(), rand_state_file)
        random_extractor = CScanFeatureExtractor(random_model, device=device, batch_size=args.batch_size)

        random_jepa_features: Dict[str, np.ndarray] = {}
        for fp in tqdm(all_files, desc=f"Extracting random JEPA features (Seed {seed})"):
            f_hash = compute_sha256(fp)
            file_t = transformer.get_transform(fp)
            cache_key_rand = build_cache_key(
                f"random_s{seed}_{rand_state_hash}",
                f_hash,
                preprocessing_cfg,
                topology_cfg,
                calibration_cfg,
                "random_jepa_128",
                transform_csv_sha256=transformer.csv_sha256,
                file_transform=file_t,
                code_version="cross_condition_v2",
            )
            cache_file_rand = os.path.join(cache_dir, f"{cache_key_rand}.npy")
            if os.path.isfile(cache_file_rand):
                random_jepa_features[fp] = np.load(cache_file_rand)
            else:
                cscan = load_canonical_cscan_from_tdms(fp, transformer=transformer)
                r_feat = random_extractor.extract_full_cscan(cscan, self_calibrate=args.self_calibration)
                if not np.all(np.isfinite(r_feat)):
                    raise ValueError(f"Non-finite values encountered in random JEPA features for '{fp}'")
                np.save(cache_file_rand, r_feat)
                random_jepa_features[fp] = r_feat

            rel_f = os.path.relpath(fp, ROOT_DIR).replace("\\", "/")
            cache_manifest_entries[f"{rel_f}:random_jepa_128:seed_{seed}"] = {
                "file": rel_f,
                "representation": "random_jepa_128",
                "seed": seed,
                "model_identity_sha256": rand_state_hash,
                "input_file_sha256": f_hash,
                "cache_key": cache_key_rand,
                "cache_file": os.path.relpath(cache_file_rand, ROOT_DIR).replace("\\", "/"),
                "effective_transform": file_t,
            }

        # 4b. Draw shared source training coordinates across 18 Train files
        rng = np.random.RandomState(seed)
        source_eval_files = [fp for fp in train_files if extract_file_metadata(fp)["specimen"] in gt_masks]
        train_sampled_coords: Dict[str, np.ndarray] = {}
        for fp in source_eval_files:
            sp = extract_file_metadata(fp)["specimen"]
            gt = gt_masks[sp]["mask"].reshape(-1)
            pos_idx = np.where(gt == 1)[0]
            neg_idx = np.where(gt == 0)[0]
            if len(pos_idx) > 0 and len(neg_idx) > 0:
                sub_neg_count = min(len(neg_idx), max(len(pos_idx) * 4, 2500))
                sub_neg = rng.choice(neg_idx, size=sub_neg_count, replace=False)
                train_sampled_coords[fp] = np.concatenate([pos_idx, sub_neg])

        # Save sampled coordinates
        coord_save_path = os.path.join(readouts_dir, f"sampled_coordinates_seed_{seed}.json")
        with open(coord_save_path, "w", encoding="utf-8") as f:
            json.dump({fp: coords.tolist() for fp, coords in train_sampled_coords.items()}, f)

        # 4c. Sizing Model: Continuous CAD diameter map on Corrosion Train scans
        corrosion_train_files = [fp for fp in train_files if extract_file_metadata(fp)["specimen"] == "Corrosion"]
        corr_cfg = gt_masks.get("Corrosion", {}).get("config")
        corr_d_map = build_corrosion_diameter_map(corr_cfg, (270, 270)) if corr_cfg is not None else None

        representations = {
            "raw_waveform_130": {fp: file_features[fp]["raw"] for fp in all_files},
            "fft_64": {fp: file_features[fp]["fft"] for fp in all_files},
            "jepa_pretrained_128": {fp: file_features[fp]["jepa"] for fp in all_files},
            "jepa_random_128": random_jepa_features,
        }

        # 4d. Fit & Evaluate each representation
        for rep_name, scan_feat_dict in representations.items():
            print(f"  Evaluating Representation: [{rep_name}] (Seed: {seed})...")

            pool_x_raw, pool_x_whitened, pool_x_medcenter, pool_y = [], [], [], []
            pool_x_size, pool_y_size = [], []

            for fp in source_eval_files:
                sel = train_sampled_coords[fp]
                sp = extract_file_metadata(fp)["specimen"]
                gt = gt_masks[sp]["mask"].reshape(-1)
                z = scan_feat_dict[fp]
                flat_z = z.reshape(-1, z.shape[-1]).astype(np.float32)

                pool_x_raw.append(flat_z[sel])
                pool_x_whitened.append(whiten_features(flat_z, keep_q=args.tta_trim_ratio, eps=args.tta_shrinkage)[sel])
                pool_x_medcenter.append(median_center_features(flat_z)[sel])
                pool_y.append(gt[sel])

                # Sizing training samples from defect pixels on Corrosion
                if sp == "Corrosion" and fp in corrosion_train_files and corr_d_map is not None:
                    def_idx = np.where(gt == 1)[0]
                    if len(def_idx) > 0:
                        pixel_diams = corr_d_map.reshape(-1)[def_idx].astype(np.float32)
                        valid_size = (pixel_diams > 0.0)
                        if np.any(valid_size):
                            pool_x_size.append(flat_z[def_idx[valid_size]])
                            pool_y_size.append(pixel_diams[valid_size])

            X_tr_raw = np.concatenate(pool_x_raw, axis=0)
            X_tr_whitened = np.concatenate(pool_x_whitened, axis=0)
            X_tr_medcenter = np.concatenate(pool_x_medcenter, axis=0)
            y_tr = np.concatenate(pool_y, axis=0)

            # Fit Probes
            scaler_raw = StandardScaler().fit(X_tr_raw)
            lr_raw = LogisticRegression(C=1.0, max_iter=500, tol=1e-3, class_weight="balanced",
                                        random_state=seed, solver="lbfgs").fit(scaler_raw.transform(X_tr_raw), y_tr)

            scaler_w = StandardScaler().fit(X_tr_whitened)
            lr_w = LogisticRegression(C=1.0, max_iter=500, tol=1e-3, class_weight="balanced",
                                      random_state=seed, solver="lbfgs").fit(scaler_w.transform(X_tr_whitened), y_tr)

            scaler_mc = StandardScaler().fit(X_tr_medcenter)
            lr_mc = LogisticRegression(C=1.0, max_iter=500, tol=1e-3, class_weight="balanced",
                                       random_state=seed, solver="lbfgs").fit(scaler_mc.transform(X_tr_medcenter), y_tr)

            # Fit Sizing regressor on log1p(target)
            if pool_x_size:
                X_size_tr = np.concatenate(pool_x_size, axis=0)
                y_size_tr = np.concatenate(pool_y_size, axis=0)
                unique_diams = np.unique(y_size_tr)
                source_train_mean_diam = float(np.mean(y_size_tr))
                source_train_median_diam = float(np.median(y_size_tr))
                if len(unique_diams) >= 2:
                    scaler_size = StandardScaler().fit(X_size_tr)
                    reg_size = Ridge(alpha=1.0, random_state=seed).fit(scaler_size.transform(X_size_tr), np.log1p(y_size_tr))
                    sizing_status = "learned"
                else:
                    scaler_size, reg_size = None, None
                    sizing_status = "not_identifiable_constant_target"
            else:
                scaler_size, reg_size = None, None
                source_train_mean_diam = 6.0
                source_train_median_diam = 6.0
                unique_diams = np.array([])
                sizing_status = "no_corrosion_train_samples"

            # Save Readout Bundle with complete metadata & sizing provenance
            bundle_out_path = os.path.join(readouts_dir, f"{rep_name}_seed_{seed}_bundle.joblib")
            joblib.dump({
                "scaler_raw": scaler_raw,
                "lr_raw": lr_raw,
                "scaler_whitened": scaler_w,
                "lr_whitened": lr_w,
                "scaler_medcenter": scaler_mc,
                "lr_medcenter": lr_mc,
                "scaler_sizing": scaler_size,
                "reg_sizing": reg_size,
                "sizing_baselines": {
                    "source_train_pixel_mean_diam_mm": source_train_mean_diam,
                    "source_train_pixel_median_diam_mm": source_train_median_diam,
                    "source_cad_object_mean_diam_mm": 6.2,
                    "source_cad_object_median_diam_mm": 6.0,
                    "source_train_mean_diam_mm": source_train_mean_diam,
                    "source_train_median_diam_mm": source_train_median_diam,
                },
                "sizing_provenance": {
                    "target": "cad_defect_diameters_mm",
                    "transform": "log1p",
                    "unique_train_diameters_mm": [float(x) for x in unique_diams],
                    "status": sizing_status,
                },
                "readout_config": {
                    "schema_version": "2.0.0",
                    "representation": rep_name,
                    "seed": seed,
                    "checkpoint_sha256": ckpt_sha256 if rep_name == "jepa_pretrained_128" else (f"random_s{seed}_{rand_state_hash}" if "random" in rep_name else "baseline"),
                    "split_mode": args.split_mode,
                    "readout_fit_scope": "train",
                    "fit_files": train_files,
                    "self_calibration": bool(args.self_calibration),
                    "tta_trim_ratio": float(args.tta_trim_ratio),
                    "tta_shrinkage": float(args.tta_shrinkage),
                    "feature_definition": rep_name,
                    "topology_cfg": topology_cfg,
                    "preprocessing_cfg": preprocessing_cfg,
                    "declared_subset": False,
                }
            }, bundle_out_path)

            # Lock operational threshold tau_val from 6 Validation scans
            val_scores_w = []
            val_masks = []
            for fp in val_files:
                sp = extract_file_metadata(fp)["specimen"]
                if sp in gt_masks:
                    z = scan_feat_dict[fp]
                    flat_z = z.reshape(-1, z.shape[-1]).astype(np.float32)
                    flat_z_w = whiten_features(flat_z, keep_q=args.tta_trim_ratio, eps=args.tta_shrinkage)
                    p_w = lr_w.predict_proba(scaler_w.transform(flat_z_w))[:, 1]
                    val_scores_w.append(p_w)
                    val_masks.append(gt_masks[sp]["mask"])

            locked_tau_val = find_f1_optimal_threshold(val_scores_w, val_masks)

            # Evaluate on all test files (57 files)
            eval_files = [fp for fp in test_files if extract_file_metadata(fp)["specimen"] in gt_masks]
            for fp in eval_files:
                meta = extract_file_metadata(fp)
                sp = meta["specimen"]
                gt = gt_masks[sp]["mask"]
                flat_gt = gt.reshape(-1)

                z = scan_feat_dict[fp]
                flat_z = z.reshape(-1, z.shape[-1]).astype(np.float32)

                # 1. Raw LR
                prob_raw = lr_raw.predict_proba(scaler_raw.transform(flat_z))[:, 1]
                m_raw = evaluate_anomaly_scores(prob_raw, gt, score_prefix="raw_lr")

                # 2. Whitened LR
                flat_z_w = whiten_features(flat_z, keep_q=args.tta_trim_ratio, eps=args.tta_shrinkage)
                prob_w = lr_w.predict_proba(scaler_w.transform(flat_z_w))[:, 1]
                m_w = evaluate_anomaly_scores(prob_w, gt, score_prefix="whitened_lr")

                # 3. Median Center LR
                flat_z_mc = median_center_features(flat_z)
                prob_mc = lr_mc.predict_proba(scaler_mc.transform(flat_z_mc))[:, 1]
                m_mc = evaluate_anomaly_scores(prob_mc, gt, score_prefix="medcenter_lr")

                # 4. Unsupervised Mahalanobis
                maha_dist = compute_unsup_mahalanobis_scores(z, keep_q=args.tta_trim_ratio, eps=args.tta_shrinkage)
                m_maha = evaluate_anomaly_scores(maha_dist, gt, score_prefix="unsup_maha")

                # Diagnostic ROC recall at fixed FPR 1% and 5%
                roc_rec_fpr1_w = compute_roc_recall_at_fpr(gt, prob_w, target_fpr=0.01)
                roc_rec_fpr5_w = compute_roc_recall_at_fpr(gt, prob_w, target_fpr=0.05)

                # Operational metrics locked from val threshold
                pred_val_tau = (prob_w >= locked_tau_val).astype(int)
                pos_gt = (flat_gt == 1)
                neg_gt = (flat_gt == 0)
                tp = np.sum(pred_val_tau[pos_gt])
                fp_count = np.sum(pred_val_tau[neg_gt])
                fn = np.sum(pos_gt) - tp

                op_recall = float(tp / max(1, np.sum(pos_gt)))
                op_fpr = float(fp_count / max(1, np.sum(neg_gt)))
                op_precision = float(tp / max(1, tp + fp_count))
                op_iou = float(tp / max(1, tp + fp_count + fn))

                # Otsu threshold & FPR
                tau_otsu = compute_otsu_threshold(prob_w)
                pred_otsu = (prob_w >= tau_otsu).astype(int)
                fpr_otsu = float(np.mean(pred_otsu[neg_gt])) if np.any(neg_gt) else 0.0

                # 5. Sizing conditional on Corrosion
                learned_sizing_mae = None
                learned_sizing_r2 = None
                const_mean_mae = None
                const_mean_r2 = None
                const_median_mae = None
                const_median_r2 = None
                cad_obj_count = None

                if sp == "Corrosion" and gt_masks["Corrosion"]["config"] is not None:
                    cad_cfg = gt_masks["Corrosion"]["config"]
                    if reg_size is not None and scaler_size is not None:
                        pred_log_diam = reg_size.predict(scaler_size.transform(flat_z))
                        pred_diam_mm = np.expm1(pred_log_diam).reshape(gt.shape)
                        learned_cad_res = compute_cad_instance_sizing(pred_diam_mm, cad_cfg)
                        if learned_cad_res.get("object_count", 0) > 0:
                            learned_sizing_mae = learned_cad_res.get("mae_mm")
                            learned_sizing_r2 = learned_cad_res.get("r2_score")
                            cad_obj_count = learned_cad_res.get("object_count")

                    # Pixel-weighted source constant baselines
                    mean_const_map = np.full(gt.shape, source_train_mean_diam, dtype=np.float32)
                    mean_cad_res = compute_cad_instance_sizing(mean_const_map, cad_cfg)
                    if mean_cad_res.get("object_count", 0) > 0:
                        const_mean_mae = mean_cad_res.get("mae_mm")
                        const_mean_r2 = mean_cad_res.get("r2_score")
                        if cad_obj_count is None:
                            cad_obj_count = mean_cad_res.get("object_count")

                    med_const_map = np.full(gt.shape, source_train_median_diam, dtype=np.float32)
                    med_cad_res = compute_cad_instance_sizing(med_const_map, cad_cfg)
                    if med_cad_res.get("object_count", 0) > 0:
                        const_median_mae = med_cad_res.get("mae_mm")
                        const_median_r2 = med_cad_res.get("r2_score")

                    # Object-weighted constant controls (CAD 25 objects: mean 6.2 mm, median 6.0 mm)
                    const_obj_mean_mae, const_obj_mean_r2 = None, None
                    const_obj_med_mae, const_obj_med_r2 = None, None

                    obj_mean_map = np.full(gt.shape, 6.2, dtype=np.float32)
                    obj_mean_res = compute_cad_instance_sizing(obj_mean_map, cad_cfg)
                    if obj_mean_res.get("object_count", 0) > 0:
                        const_obj_mean_mae = obj_mean_res.get("mae_mm")
                        const_obj_mean_r2 = obj_mean_res.get("r2_score")

                    obj_med_map = np.full(gt.shape, 6.0, dtype=np.float32)
                    obj_med_res = compute_cad_instance_sizing(obj_med_map, cad_cfg)
                    if obj_med_res.get("object_count", 0) > 0:
                        const_obj_med_mae = obj_med_res.get("mae_mm")
                        const_obj_med_r2 = obj_med_res.get("r2_score")

                row = {
                    "seed": seed,
                    "representation": rep_name,
                    "file": os.path.basename(fp),
                    "specimen": sp,
                    "sensor": meta["sensor"],
                    "waveform": meta["waveform"],
                    "liftoff": meta["liftoff"],
                    "raw_lr_auc": m_raw["raw_lr_auc_roc"],
                    "raw_lr_ap": m_raw["raw_lr_average_precision"],
                    "whitened_lr_auc": m_w["whitened_lr_auc_roc"],
                    "whitened_lr_ap": m_w["whitened_lr_average_precision"],
                    "medcenter_lr_auc": m_mc["medcenter_lr_auc_roc"],
                    "medcenter_lr_ap": m_mc["medcenter_lr_average_precision"],
                    "unsup_maha_auc": m_maha["unsup_maha_auc_roc"],
                    "unsup_maha_ap": m_maha["unsup_maha_average_precision"],
                    "unsup_maha_cnr": m_maha["unsup_maha_cnr"],
                    "locked_val_threshold": round(locked_tau_val, 4),
                    "operational_recall_at_val_tau": round(op_recall, 4),
                    "operational_fpr_at_val_tau": round(op_fpr, 4),
                    "operational_precision_at_val_tau": round(op_precision, 4),
                    "operational_iou_at_val_tau": round(op_iou, 4),
                    "roc_recall_at_fpr1_whitened": round(roc_rec_fpr1_w, 4),
                    "roc_recall_at_fpr5_whitened": round(roc_rec_fpr5_w, 4),
                    "otsu_threshold_whitened": round(tau_otsu, 4),
                    "sound_fpr_otsu_whitened": round(fpr_otsu, 4),
                    "cad_sizing_mae_mm": round(learned_sizing_mae, 4) if learned_sizing_mae is not None else "",
                    "cad_sizing_r2": round(learned_sizing_r2, 4) if learned_sizing_r2 is not None else "",
                    "source_const_pixel_mean_mae_mm": round(const_mean_mae, 4) if const_mean_mae is not None else "",
                    "source_const_pixel_median_mae_mm": round(const_median_mae, 4) if const_median_mae is not None else "",
                    "source_const_object_mean_mae_mm": round(const_obj_mean_mae, 4) if const_obj_mean_mae is not None else "",
                    "source_const_object_median_mae_mm": round(const_obj_med_mae, 4) if const_obj_med_mae is not None else "",
                    "source_const_mean_mae_mm": round(const_mean_mae, 4) if const_mean_mae is not None else "",
                    "source_const_mean_r2": round(const_mean_r2, 4) if const_mean_r2 is not None else "",
                    "source_const_median_mae_mm": round(const_median_mae, 4) if const_median_mae is not None else "",
                    "source_const_median_r2": round(const_median_r2, 4) if const_median_r2 is not None else "",
                    "cad_sizing_object_count": cad_obj_count if cad_obj_count is not None else "",
                    "n_valid": m_w.get("n_valid", ""),
                    "n_ignore": m_w.get("n_ignore", ""),
                    "n_positive": m_w.get("n_positive", ""),
                    "n_negative": m_w.get("n_negative", ""),
                }
                all_master_rows.append(row)

    # 5. Save Master Metrics CSV
    metrics_csv = os.path.join(out_dir, "master_benchmark_metrics.csv")
    with open(metrics_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_master_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_master_rows)
    print(f"\n[OK] Saved master benchmark metrics to: {metrics_csv}")

    # 6. Generate Paired Comparison Table & Summary
    print("\n[STEP 4/5] Computing Paired Deltas and Win Rates across matched scans...")
    paired_rows = []
    by_seed_file: Dict[Tuple[int, str], Dict[str, Dict[str, Any]]] = {}
    for r in all_master_rows:
        key = (r["seed"], r["file"])
        by_seed_file.setdefault(key, {})[r["representation"]] = r

    for (s, fname), rep_dict in by_seed_file.items():
        if "jepa_pretrained_128" not in rep_dict or "fft_64" not in rep_dict or "jepa_random_128" not in rep_dict:
            continue
        jepa_row = rep_dict["jepa_pretrained_128"]
        fft_row = rep_dict["fft_64"]
        rand_row = rep_dict["jepa_random_128"]
        raw_row = rep_dict["raw_waveform_130"]

        d_jepa_fft = jepa_row["whitened_lr_auc"] - fft_row["whitened_lr_auc"]
        d_jepa_rand = jepa_row["whitened_lr_auc"] - rand_row["whitened_lr_auc"]
        d_jepa_raw = jepa_row["whitened_lr_auc"] - raw_row["whitened_lr_auc"]
        d_whiten_vs_raw = jepa_row["whitened_lr_auc"] - jepa_row["raw_lr_auc"]
        d_whiten_vs_med = jepa_row["whitened_lr_auc"] - jepa_row["medcenter_lr_auc"]

        p_row = {
            "seed": s,
            "file": fname,
            "specimen": jepa_row["specimen"],
            "sensor": jepa_row["sensor"],
            "waveform": jepa_row["waveform"],
            "liftoff": jepa_row["liftoff"],
            "auc_jepa_pretrained": jepa_row["whitened_lr_auc"],
            "auc_fft": fft_row["whitened_lr_auc"],
            "auc_jepa_random": rand_row["whitened_lr_auc"],
            "auc_raw_waveform": raw_row["whitened_lr_auc"],
            "delta_jepa_minus_fft": round(d_jepa_fft, 4),
            "delta_pretrained_minus_random": round(d_jepa_rand, 4),
            "delta_jepa_minus_raw": round(d_jepa_raw, 4),
            "delta_whitened_minus_raw_lr": round(d_whiten_vs_raw, 4),
            "delta_whitened_minus_medcenter_lr": round(d_whiten_vs_med, 4),
        }
        paired_rows.append(p_row)

    paired_csv = os.path.join(out_dir, "paired_comparisons.csv")
    if paired_rows:
        with open(paired_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
            writer.writeheader()
            writer.writerows(paired_rows)
        print(f"[OK] Saved paired comparisons to: {paired_csv}")

    # 7. Summary Statistics
    summary = {
        "protocol": "transductive_probe_transfer",
        "split_mode": args.split_mode,
        "checkpoint": normalize_rel_path(ckpt_path, ROOT_DIR),
        "checkpoint_sha256": ckpt_sha256,
        "seeds": args.seeds,
        "total_paired_scans": len(paired_rows),
    }

    macro_rep = {}
    for rep_name in representations.keys():
        rows_rep = [r for r in all_master_rows if r["representation"] == rep_name]
        macro_rep[rep_name] = {
            "whitened_lr_auc_mean": round(float(np.mean([r["whitened_lr_auc"] for r in rows_rep])), 4),
            "whitened_lr_auc_std": round(float(np.std([r["whitened_lr_auc"] for r in rows_rep])), 4),
            "whitened_lr_ap_mean": round(float(np.mean([r["whitened_lr_ap"] for r in rows_rep])), 4),
            "raw_lr_auc_mean": round(float(np.mean([r["raw_lr_auc"] for r in rows_rep])), 4),
            "unsup_maha_auc_mean": round(float(np.mean([r["unsup_maha_auc"] for r in rows_rep])), 4),
            "unsup_maha_cnr_mean": round(float(np.mean([r["unsup_maha_cnr"] for r in rows_rep])), 2),
            "operational_recall_at_val_tau_mean": round(float(np.mean([r["operational_recall_at_val_tau"] for r in rows_rep])), 4),
            "operational_fpr_at_val_tau_mean": round(float(np.mean([r["operational_fpr_at_val_tau"] for r in rows_rep])), 4),
            "operational_iou_at_val_tau_mean": round(float(np.mean([r["operational_iou_at_val_tau"] for r in rows_rep])), 4),
        }
        corr_sub = [r for r in rows_rep if r["specimen"] == "Corrosion" and r.get("cad_sizing_mae_mm") != ""]
        if corr_sub:
            macro_rep[rep_name]["cad_sizing_mae_mean"] = round(float(np.mean([float(r["cad_sizing_mae_mm"]) for r in corr_sub])), 4)
            r2_vals = [float(r["cad_sizing_r2"]) for r in corr_sub if r.get("cad_sizing_r2") != ""]
            if r2_vals:
                macro_rep[rep_name]["cad_sizing_r2_mean"] = round(float(np.mean(r2_vals)), 4)
            mean_c_vals = [float(r["source_const_mean_mae_mm"]) for r in corr_sub if r.get("source_const_mean_mae_mm") != ""]
            if mean_c_vals:
                macro_rep[rep_name]["source_const_mean_mae_mean"] = round(float(np.mean(mean_c_vals)), 4)
            med_c_vals = [float(r["source_const_median_mae_mm"]) for r in corr_sub if r.get("source_const_median_mae_mm") != ""]
            if med_c_vals:
                macro_rep[rep_name]["source_const_median_mae_mean"] = round(float(np.mean(med_c_vals)), 4)
    summary["representation_performance"] = macro_rep

    # Per-axis breakdown on Test Split
    by_sensor, by_waveform, by_liftoff, by_specimen = {}, {}, {}, {}
    jepa_rows = [r for r in all_master_rows if r["representation"] == "jepa_pretrained_128"]
    for axis_name, axis_dict in [("sensor", by_sensor), ("waveform", by_waveform),
                                 ("liftoff", by_liftoff), ("specimen", by_specimen)]:
        unique_vals = sorted(list({r[axis_name] for r in jepa_rows}))
        for uval in unique_vals:
            sub = [r for r in jepa_rows if r[axis_name] == uval]
            axis_dict[uval] = {
                "count": len(sub),
                "whitened_lr_auc_mean": round(float(np.mean([r["whitened_lr_auc"] for r in sub])), 4),
                "whitened_lr_ap_mean": round(float(np.mean([r["whitened_lr_ap"] for r in sub])), 4),
                "unsup_maha_auc_mean": round(float(np.mean([r["unsup_maha_auc"] for r in sub])), 4),
            }
    summary["by_sensor_test"] = by_sensor
    summary["by_waveform_test"] = by_waveform
    summary["by_liftoff_test"] = by_liftoff
    summary["by_specimen_test"] = by_specimen

    # Key Comparative Deltas and Win Rates
    if paired_rows:
        d_fft = [r["delta_jepa_minus_fft"] for r in paired_rows]
        d_rand = [r["delta_pretrained_minus_random"] for r in paired_rows]
        d_raw = [r["delta_jepa_minus_raw"] for r in paired_rows]
        d_w_raw = [r["delta_whitened_minus_raw_lr"] for r in paired_rows]
        d_w_med = [r["delta_whitened_minus_medcenter_lr"] for r in paired_rows]

        summary["paired_deltas"] = {
            "jepa_vs_fft": {
                "mean_delta_auc": round(float(np.mean(d_fft)), 4),
                "std_delta_auc": round(float(np.std(d_fft)), 4),
                "win_rate": round(float(np.mean(np.array(d_fft) > 0.0)), 4),
            },
            "pretrained_vs_random": {
                "mean_delta_auc": round(float(np.mean(d_rand)), 4),
                "std_delta_auc": round(float(np.std(d_rand)), 4),
                "win_rate": round(float(np.mean(np.array(d_rand) > 0.0)), 4),
            },
            "jepa_vs_raw_waveform": {
                "mean_delta_auc": round(float(np.mean(d_raw)), 4),
                "std_delta_auc": round(float(np.std(d_raw)), 4),
                "win_rate": round(float(np.mean(np.array(d_raw) > 0.0)), 4),
            },
            "whitened_vs_raw_lr": {
                "mean_delta_auc": round(float(np.mean(d_w_raw)), 4),
                "std_delta_auc": round(float(np.std(d_w_raw)), 4),
                "win_rate": round(float(np.mean(np.array(d_w_raw) > 0.0)), 4),
            },
            "whitened_vs_medcenter_lr": {
                "mean_delta_auc": round(float(np.mean(d_w_med)), 4),
                "std_delta_auc": round(float(np.std(d_w_med)), 4),
                "win_rate": round(float(np.mean(np.array(d_w_med) > 0.0)), 4),
            },
        }

    summary_json = os.path.join(out_dir, "master_benchmark_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[OK] Saved master benchmark summary to: {summary_json}")

    # Save Cache Manifest
    cache_manifest_path = os.path.join(out_dir, "cache_manifest.json")
    with open(cache_manifest_path, "w", encoding="utf-8") as f:
        json.dump({
            "schema_version": "2.0.0",
            "status": "canonical_verified",
            "transform_csv_path": str(transformer.resolved_csv_path),
            "transform_csv_sha256": transformer.csv_sha256,
            "total_entries": len(cache_manifest_entries),
            "entries": cache_manifest_entries,
        }, f, indent=2)
    print(f"[OK] Saved cache manifest to: {cache_manifest_path}")

    # Save Authoritative Protocol Manifest with full checksums
    print("\nComputing SHA256 checksums for protocol manifest...")
    manifest = build_protocol_manifest(
        root_dir=ROOT_DIR,
        split_mode=args.split_mode,
        seed=args.seeds[0],
        readout_fit_scope="train",
        encoder_pretrain_files=all_files,
        readout_fit_files=train_files,
        selection_files=val_files,
        target_unlabeled_files=test_files,
        checkpoint_path=ckpt_path,
        cli_args=vars(args),
        compute_checksums=True,
        transform_csv_path=str(transformer.resolved_csv_path),
    )
    with open(os.path.join(out_dir, "protocol_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 80)
    print("TASK R4 BENCHMARK COMPLETED SUCCESSFULLY!")
    print(f"  - Master Metrics: {metrics_csv}")
    print(f"  - Paired Table:   {paired_csv}")
    print(f"  - Summary JSON:   {summary_json}")
    print(f"  - Readout Bundles: {readouts_dir}")
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
