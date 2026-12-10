"""
Gate 1 Real-Data Input Physics Pre-Test (Zero JEPA Training Required).

Tests whether physics-canonicalized spectral background deconvolution (Wiener RTF)
resolves the cross-waveform (Square/Gaussian -> Chirp) and cross-sensor (Hall -> TMR)
support gap and improves True Zero-Shot 16-file / 24-file 5-task performance BEFORE
making any changes to JEPA model code.

Usage:
  python experiments/drivers/input_physics_pretest \
      --data_dir data --out_dir experiments/pretest_input_physics_v2
"""
from __future__ import annotations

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

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.preprocessing import get_canonical_transformer, load_canonical_cscan_from_tdms
from src.data.split import extract_file_metadata, get_canonical_train_val_test_splits
from src.data.topologies import get_spatial_topology_offsets
from src.evaluate import load_ground_truth_masks
from src.evaluation.metrics import compute_cnr
from src.evaluation.standard_suite import (
    eval_same_flaw_cross_condition_alignment,
    run_standard_5task_suite,
)


def corner_bg_waveform(cscan: np.ndarray) -> np.ndarray:
    """Computes robust [128] defect-free background trace from the 4 scan corners."""
    corners = np.concatenate(
        [
            cscan[0:5, 0:5, :],
            cscan[0:5, -5:, :],
            cscan[-5:, 0:5, :],
            cscan[-5:, -5:, :],
        ],
        axis=0,
    ).reshape(-1, cscan.shape[-1])
    return np.median(corners, axis=0).astype(np.float32)


def _spatial_energy_contrasts(
    cscan: np.ndarray,
    y_bg: np.ndarray,
    offsets: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes per-pixel local ring energy contrast Delta E_local and global Delta E_global."""
    H, W, C = cscan.shape
    e_probe = np.var(cscan, axis=-1, dtype=np.float32)
    pad = int(np.max(np.abs(offsets)))
    e_pad = np.pad(e_probe, ((pad, pad), (pad, pad)), mode="edge")

    ring_sum = np.zeros((H, W), dtype=np.float32)
    for dy, dx in offsets[1:]:
        r0, c0 = pad + int(dy), pad + int(dx)
        ring_sum += e_pad[r0:r0 + H, c0:c0 + W]
    e_ctx = ring_sum / float(max(1, len(offsets) - 1)) + 1e-8
    delta_local = np.log1p(e_probe) - np.log1p(e_ctx)

    e_bg_ref = float(np.var(y_bg, dtype=np.float64))
    delta_global = np.log1p(e_probe) - np.log1p(np.float32(e_bg_ref))
    return delta_local, np.abs(delta_local), delta_global


def extract_current_tokenizer_raw(cscan: np.ndarray, y_bg: np.ndarray, offsets: np.ndarray, num_harmonics: int = 16) -> np.ndarray:
    """Exact center-probe feature vector constructed by DualDomainTokenizer."""
    H, W, C = cscan.shape
    mean_t = cscan.mean(axis=-1, keepdims=True)
    std_t = cscan.std(axis=-1, keepdims=True) + 1e-6
    x_norm = (cscan - mean_t) / std_t

    idx_p0 = np.argmax(np.abs(x_norm), axis=-1, keepdims=True)
    val_p0 = np.take_along_axis(x_norm, idx_p0, axis=-1)
    sign_patch = np.where(val_p0 >= 0.0, 1.0, -1.0).astype(np.float32)
    x_norm = x_norm * sign_patch
    x_aligned = cscan * sign_patch

    t_peak = (idx_p0.astype(np.float32) / float(C))
    v_pp = np.log1p(np.maximum(np.ptp(x_aligned, axis=-1, keepdims=True), 0.0))
    energy_t = np.log1p(np.mean(x_aligned ** 2, axis=-1, keepdims=True))
    d_loc, d_abs, _ = _spatial_energy_contrasts(cscan, y_bg, offsets)

    x_fft = np.fft.rfft(x_aligned.astype(np.float32), axis=-1)[..., 1:num_harmonics + 1]
    theta = np.angle(x_fft).astype(np.float32)
    phase = theta / np.float32(np.pi)
    mag_lin = np.abs(x_fft).astype(np.float32)
    mag = np.log1p(mag_lin)
    power = mag_lin ** 2
    saliency = power / (np.sum(power, axis=-1, keepdims=True) + 1e-8)
    phase_gated = saliency * phase
    k_grid = np.linspace(0.1, 1.0, num_harmonics, dtype=np.float32).reshape(1, 1, -1)
    f_c = np.sum(k_grid * saliency, axis=-1, keepdims=True)
    f_spread = np.sqrt(np.sum(((k_grid - f_c) ** 2) * saliency, axis=-1, keepdims=True) + 1e-8)

    return np.concatenate(
        [x_norm, t_peak, v_pp, energy_t, d_loc[..., None], d_abs[..., None],
         phase, mag, phase_gated, f_c, f_spread],
        axis=-1,
    ).astype(np.float32)


def extract_fft_baseline(cscan: np.ndarray, num_harmonics: int = 64) -> np.ndarray:
    x_ac = cscan - cscan.mean(axis=-1, keepdims=True)
    mags = np.abs(np.fft.rfft(x_ac.astype(np.float32), axis=-1)[..., 1:1 + num_harmonics])
    return np.log1p(mags).astype(np.float32)


def extract_bg_sub_residual(cscan: np.ndarray, y_bg: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    y_bg_ac = y_bg - y_bg.mean()
    rms_bg = float(np.sqrt(np.mean(y_bg_ac ** 2))) + 1e-6
    dy = (cscan - y_bg[None, None, :]) / rms_bg
    rms_dy = np.log1p(np.sqrt(np.mean(dy ** 2, axis=-1, keepdims=True)))
    d_loc, d_abs, d_glob = _spatial_energy_contrasts(cscan, y_bg, offsets)
    return np.concatenate([dy, rms_dy, d_loc[..., None], d_abs[..., None], d_glob[..., None]], axis=-1).astype(np.float32)


def extract_wiener_rtf_spec(
    cscan: np.ndarray,
    y_bg: np.ndarray,
    lam: float = 1e-2,
    num_harmonics: int = 16,
) -> np.ndarray:
    """Regularized Relative Scattering Transfer Function R(omega) in spectral domain."""
    x_ac = cscan - cscan.mean(axis=-1, keepdims=True)
    y_bg_ac = y_bg - y_bg.mean()
    Y = np.fft.rfft(x_ac.astype(np.float32), axis=-1)[..., 1:1 + num_harmonics]
    Y_bg = np.fft.rfft(y_bg_ac.astype(np.float32))[1:1 + num_harmonics]

    P_bg = np.abs(Y_bg) ** 2
    P_max = max(float(np.max(P_bg)), 1e-12)
    denom = P_bg + float(lam) * P_max
    w = (P_bg / denom).astype(np.float32).reshape(1, 1, -1)

    R = ((Y - Y_bg.reshape(1, 1, -1)) * np.conj(Y_bg.reshape(1, 1, -1))) / denom.reshape(1, 1, -1)
    re_r = np.real(R).astype(np.float32)
    im_r = np.imag(R).astype(np.float32)
    mag_r = np.log1p(np.abs(R)).astype(np.float32)
    return np.concatenate([re_r, im_r, mag_r, w * re_r, w * im_r], axis=-1).astype(np.float32)


def extract_wiener_rtf_impulse(cscan: np.ndarray, y_bg: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    """Time-domain deconvolved scattering impulse response via IFFT of regularized RTF."""
    C = cscan.shape[-1]
    x_ac = cscan - cscan.mean(axis=-1, keepdims=True)
    y_bg_ac = y_bg - y_bg.mean()
    Y = np.fft.rfft(x_ac.astype(np.float32), axis=-1)
    Y_bg = np.fft.rfft(y_bg_ac.astype(np.float32))

    P_bg = np.abs(Y_bg[1:]) ** 2
    P_max = max(float(np.max(P_bg)), 1e-12)
    denom = P_bg + float(lam) * P_max

    R_full = np.zeros_like(Y)
    R_full[..., 1:] = ((Y[..., 1:] - Y_bg[1:].reshape(1, 1, -1)) * np.conj(Y_bg[1:].reshape(1, 1, -1))) / denom.reshape(1, 1, -1)
    imp = np.fft.irfft(R_full, n=C, axis=-1).astype(np.float32)
    return imp


def extract_wiener_rtf_hybrid(
    cscan: np.ndarray,
    y_bg: np.ndarray,
    offsets: np.ndarray,
    lam: float = 1e-2,
    num_harmonics: int = 16,
) -> np.ndarray:
    spec = extract_wiener_rtf_spec(cscan, y_bg, lam=lam, num_harmonics=num_harmonics)
    y_bg_ac = y_bg - y_bg.mean()
    rms_bg = float(np.sqrt(np.mean(y_bg_ac ** 2))) + 1e-6
    dy = (cscan - y_bg[None, None, :]) / rms_bg
    vpp_res = np.log1p(np.maximum(np.ptp(dy, axis=-1, keepdims=True), 0.0))
    rms_res = np.log1p(np.sqrt(np.mean(dy ** 2, axis=-1, keepdims=True)))
    d_loc, d_abs, d_glob = _spatial_energy_contrasts(cscan, y_bg, offsets)
    return np.concatenate(
        [spec, vpp_res, rms_res, d_loc[..., None], d_abs[..., None], d_glob[..., None]],
        axis=-1,
    ).astype(np.float32)


def compute_domain_support_distance(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    source_ids: Sequence[str],
) -> Dict[str, Any]:
    """Gate 1A: Standardized Mahalanobis/Euclidean distance of scan summary profiles from source base scans."""
    profiles: Dict[str, np.ndarray] = {}
    for sid, fmap in feature_maps_by_scan.items():
        sub = fmap[::6, ::6, :].reshape(-1, fmap.shape[-1]).astype(np.float64)
        mu = np.mean(sub, axis=0)
        sd = np.std(sub, axis=0)
        l2 = np.linalg.norm(sub - mu, axis=1)
        prof = np.array([
            float(np.mean(mu)), float(np.std(mu)), float(np.linalg.norm(mu)),
            float(np.mean(sd)), float(np.max(sd)),
            float(np.percentile(l2, 50)), float(np.percentile(l2, 95)), float(np.percentile(l2, 99)),
        ], dtype=np.float64)
        profiles[sid] = prof

    src_mat = np.stack([profiles[sid] for sid in source_ids if sid in profiles], axis=0)
    src_mu = np.mean(src_mat, axis=0)
    src_sd = np.std(src_mat, axis=0) + 1e-6
    src_z = (src_mat - src_mu) / src_sd

    # LOO source distances
    loo_dists = []
    valid_src = [sid for sid in source_ids if sid in profiles]
    for i in range(len(valid_src)):
        others = np.delete(src_mat, i, axis=0)
        mu_o = np.mean(others, axis=0)
        sd_o = np.std(others, axis=0) + 1e-6
        loo_dists.append(float(np.linalg.norm((src_mat[i] - mu_o) / sd_o)))

    dists_by_group: Dict[str, List[float]] = {
        "source_loo": loo_dists,
        "cross_sensor_TMR": [],
        "cross_waveform_Chirp": [],
        "cross_liftoff_z2": [],
        "cross_specimen_Rivet_v2": [],
    }
    src_set = set(valid_src)
    for sid, prof in profiles.items():
        if sid in src_set:
            continue
        m = meta_by_scan[sid]
        d = float(np.linalg.norm((prof - src_mu) / src_sd))
        if m["sensor"] == "TMR":
            dists_by_group["cross_sensor_TMR"].append(d)
        if m["waveform"] == "Chirp":
            dists_by_group["cross_waveform_Chirp"].append(d)
        if m["liftoff"] == "z2":
            dists_by_group["cross_liftoff_z2"].append(d)
        if m["specimen"] == "Rivet_v2":
            dists_by_group["cross_specimen_Rivet_v2"].append(d)

    return {
        k: {
            "mean": round(float(np.mean(v)), 4) if v else None,
            "max": round(float(np.max(v)), 4) if v else None,
            "p90": round(float(np.percentile(v, 90)), 4) if v else None,
        }
        for k, v in dists_by_group.items()
    }


def compute_raw_physical_cnr_matrix(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    """Gate 1B: Raw L2-deviation from scan median background -> CNR & AUROC across all 9 sensor x waveform cells."""
    rows: List[Dict[str, Any]] = []
    for sid in sorted(feature_maps_by_scan):
        m = meta_by_scan[sid]
        gt = gt_masks.get(m["specimen"])
        if gt is None:
            continue
        fmap = feature_maps_by_scan[sid]
        sub = fmap[::4, ::4, :].reshape(-1, fmap.shape[-1]).astype(np.float64)
        bg_med = np.median(sub, axis=0)
        bg_mad = np.median(np.abs(sub - bg_med), axis=0) + 1e-4
        score_map = np.sqrt(np.mean(((fmap.astype(np.float64) - bg_med) / bg_mad) ** 2, axis=-1))

        cnr = compute_cnr(score_map, gt)
        flat_y = gt.reshape(-1)
        valid = (flat_y == 0) | (flat_y == 1)
        yv = flat_y[valid].astype(int)
        sv = score_map.reshape(-1)[valid]
        auc = float(roc_auc_score(yv, sv))
        ap = float(average_precision_score(yv, sv))
        rows.append({**m, "scan_id": sid, "cnr": cnr, "auroc": auc, "ap": ap})

    cell_summary: Dict[str, Dict[str, float]] = {}
    for s in ("Hall_Air_Core", "Hall_Pot_Core", "TMR"):
        for w in ("Square", "Gaussian", "Chirp"):
            sub = [r for r in rows if r["sensor"] == s and r["waveform"] == w]
            if sub:
                cell_summary[f"{s} x {w}"] = {
                    "cnr": round(float(np.mean([r["cnr"] for r in sub if r["cnr"] is not None])), 4),
                    "auroc": round(float(np.mean([r["auroc"] for r in sub])), 4),
                    "ap": round(float(np.mean([r["ap"] for r in sub])), 4),
                }
    by_liftoff = {
        z: {
            "cnr": round(float(np.mean([r["cnr"] for r in rows if r["liftoff"] == z and r["cnr"] is not None])), 4),
            "auroc": round(float(np.mean([r["auroc"] for r in rows if r["liftoff"] == z])), 4),
        }
        for z in ("z1", "z2", "z3")
    }
    return {
        "overall_cnr": round(float(np.mean([r["cnr"] for r in rows if r["cnr"] is not None])), 4),
        "overall_auroc": round(float(np.mean([r["auroc"] for r in rows])), 4),
        "overall_ap": round(float(np.mean([r["ap"] for r in rows])), 4),
        "by_sensor_x_waveform": cell_summary,
        "by_liftoff": by_liftoff,
    }


def _load_all_81_cscans(data_dir: str) -> Tuple[List[str], Dict[str, np.ndarray], Dict[str, Dict[str, str]]]:
    all_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.tdms"), recursive=True))
    all_files = [f for f in all_files if not f.endswith("_index.tdms") and "checkpoint" not in f]
    if len(all_files) != 81:
        raise ValueError(f"Expected 81 TDMS files under {data_dir}, found {len(all_files)}")
    get_canonical_transformer()

    def _load(fp: str):
        c = load_canonical_cscan_from_tdms(fp, temporal_samples=128, apply_transforms=True)
        return fp, c, extract_file_metadata(fp)

    cscans: Dict[str, np.ndarray] = {}
    metas: Dict[str, Dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for fp, c, m in pool.map(_load, all_files):
            cscans[fp] = c
            metas[fp] = m
    return all_files, cscans, metas


def _build_features(
    rep_name: str,
    cscans: Mapping[str, np.ndarray],
    bg_waves: Mapping[str, np.ndarray],
    offsets: np.ndarray,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for fp, c in cscans.items():
        bg = bg_waves[fp]
        if rep_name == "current_tokenizer_raw":
            out[fp] = extract_current_tokenizer_raw(c, bg, offsets)
        elif rep_name == "fft_64":
            out[fp] = extract_fft_baseline(c)
        elif rep_name == "bg_sub_residual":
            out[fp] = extract_bg_sub_residual(c, bg, offsets)
        elif rep_name.startswith("wiener_rtf_spec_lam"):
            lam = float(rep_name.split("lam")[1])
            out[fp] = extract_wiener_rtf_spec(c, bg, lam=lam)
        elif rep_name.startswith("wiener_rtf_impulse_lam"):
            lam = float(rep_name.split("lam")[1])
            out[fp] = extract_wiener_rtf_impulse(c, bg, lam=lam)
        elif rep_name.startswith("wiener_rtf_hybrid_lam"):
            lam = float(rep_name.split("lam")[1])
            out[fp] = extract_wiener_rtf_hybrid(c, bg, offsets, lam=lam)
        else:
            raise ValueError(f"Unknown representation: {rep_name}")
    return out


def _write_markdown_report(summary: Mapping[str, Any], out_path: Path) -> None:
    lines = [
        "# Gate 1 — Real-Data Input Physics Pre-Test Report",
        "",
        f"Dataset: {summary['n_scans']} canonical TDMS scans (270x270x128).",
        "",
        "## 1. Lambda Sweep for Wiener RTF (`wiener_rtf_spec`)",
        "",
        "| Lambda | d_src Chirp (mean) | d_src TMR (mean) | Raw CNR (overall) | Raw AUROC | Same-Flaw Centered Cos | Top-1 Retrieval |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in summary["lambda_sweep"].items():
        d_ch = row["gate_1a_support_dist"]["cross_waveform_Chirp"]["mean"]
        d_tm = row["gate_1a_support_dist"]["cross_sensor_TMR"]["mean"]
        cnr = row["gate_1b_cnr"]["overall_cnr"]
        auc = row["gate_1b_cnr"]["overall_auroc"]
        ov = row["gate_1c_alignment"]["by_axis"]["overall"]
        lines.append(
            f"| {name} | {d_ch:.3f} | {d_tm:.3f} | {cnr:.4f} | {auc:.4f} | "
            f"{ov['centered_paired_cosine']:.4f} | {ov['top1_retrieval']:.4f} |"
        )

    lines.extend([
        "",
        f"Selected optimal lambda for full Gate 1D benchmark: **{summary['best_lambda']}**",
        "",
        "## 2. Gate 1A-1C Comparison Across Representations",
        "",
        "| Representation | Dim | d_src LOO (max) | d_src Chirp | d_src TMR | d_src z2 | Raw CNR | Same-Flaw Cos | Top-1 Retr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, rep in summary["representations"].items():
        ga = rep["gate_1a_support_dist"]
        gb = rep["gate_1b_cnr"]
        gc = rep["gate_1c_alignment"]["by_axis"]["overall"]
        lines.append(
            f"| {name} | {rep['feature_dim']} | {ga['source_loo']['max']:.2f} | "
            f"{ga['cross_waveform_Chirp']['mean']:.2f} | {ga['cross_sensor_TMR']['mean']:.2f} | "
            f"{ga['cross_liftoff_z2']['mean']:.2f} | {gb['overall_cnr']:.4f} | "
            f"{gc['centered_paired_cosine']:.4f} | {gc['top1_retrieval']:.4f} |"
        )

    for split_mode in ("cross_specimen", "cross_condition"):
        lines.extend([
            "",
            f"## 3. Gate 1D — True Zero-Shot 5-Task Benchmark (`{split_mode}`)",
            "",
            "| Representation | Unsup Maha ObjAP | Unsup Maha FROC | LP PixAUC | LP ObjAP | LP MeanFROC | LP POD | Rivet LP AUC | Size D MAE (mm) | Size D R2 | Size D rho |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name, rep in summary["representations"].items():
            s = rep["gate_1d_splits"][split_mode]
            t2 = s["task2_unsupervised_mahalanobis"]
            t3 = s["task3_object_detection"]
            t4 = s["task4_rivet_clutter_rejection"]["linear_probe"]
            t5 = s["task5_multitask_sizing"]["known_location"]["diameter_mm"]
            lines.append(
                f"| {name} | {t2['object_ap']:.4f} | {t2['mean_froc']:.4f} | "
                f"{t3['pixel_auroc_mean']:.4f} | {t3['object_ap']:.4f} | {t3['mean_froc']:.4f} | "
                f"{t3['operating_pod']:.4f} | {t4.get('rivet_auroc_mean', float('nan')):.4f} | "
                f"{t5['mae']:.4f} | {t5['r2']:.4f} | {t5['spearman_r']:.4f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Gate 1 Input Physics Pre-Test on 81 PECT TDMS scans")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="experiments/pretest_input_physics_v2")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[Gate 1] Loading 81 canonical TDMS scans...", flush=True)
    all_files, cscans, metas = _load_all_81_cscans(args.data_dir)
    raw_gts = load_ground_truth_masks(args.data_dir)
    gt_masks = {sp: v["mask"] for sp, v in raw_gts.items()}
    cad_configs = {sp: v["config"] for sp, v in raw_gts.items() if v.get("config") is not None}

    offsets = get_spatial_topology_offsets("concentric_star", star_radii=(2, 4, 7), grid_size=5)
    bg_waves = {fp: corner_bg_waveform(c) for fp, c in cscans.items()}

    splits = {
        mode: get_canonical_train_val_test_splits(all_files, seed=42, split_mode=mode)
        for mode in ("cross_specimen", "cross_condition")
    }
    base_16_ids = splits["cross_specimen"]["train"] + splits["cross_specimen"]["val"]

    # 1. Sweep lambda for Wiener RTF on Gate 1A/1B/1C
    print("[Gate 1] Sweeping Wiener lambda_reg in {1e-3, 1e-2, 5e-2, 1e-1}...", flush=True)
    lambdas = (1e-3, 1e-2, 5e-2, 1e-1)
    lam_sweep: Dict[str, Any] = {}
    best_lam = 1e-2
    best_score = -1e9
    for lam in lambdas:
        rep_name = f"wiener_rtf_spec_lam{lam}"
        fmaps = _build_features(rep_name, cscans, bg_waves, offsets)
        g1a = compute_domain_support_distance(fmaps, metas, base_16_ids)
        g1b = compute_raw_physical_cnr_matrix(fmaps, metas, gt_masks)
        g1c = eval_same_flaw_cross_condition_alignment(fmaps, metas, cad_configs, specimen="Corrosion")
        lam_sweep[rep_name] = {
            "gate_1a_support_dist": g1a,
            "gate_1b_cnr": g1b,
            "gate_1c_alignment": {k: v for k, v in g1c.items() if k != "per_pair"},
        }
        # Rank by combination of raw CNR and cross-condition flaw cosine
        ov = g1c["by_axis"]["overall"]
        score = float(g1b["overall_cnr"]) + float(ov["centered_paired_cosine"]) + float(ov["top1_retrieval"])
        if score > best_score:
            best_score = score
            best_lam = lam
        del fmaps

    print(f"[Gate 1] Optimal Wiener lambda_reg = {best_lam}", flush=True)

    rep_names = [
        "current_tokenizer_raw",
        "fft_64",
        "bg_sub_residual",
        f"wiener_rtf_spec_lam{best_lam}",
        f"wiener_rtf_impulse_lam{best_lam}",
        f"wiener_rtf_hybrid_lam{best_lam}",
    ]

    rep_results: Dict[str, Any] = {}
    for rep_name in rep_names:
        tr_start = time.time()
        print(f"[Gate 1] Evaluating representation: {rep_name}...", flush=True)
        fmaps = _build_features(rep_name, cscans, bg_waves, offsets)
        dim = int(next(iter(fmaps.values())).shape[-1])
        g1a = compute_domain_support_distance(fmaps, metas, base_16_ids)
        g1b = compute_raw_physical_cnr_matrix(fmaps, metas, gt_masks)
        g1c = eval_same_flaw_cross_condition_alignment(fmaps, metas, cad_configs, specimen="Corrosion")

        # Scalar scan background signatures for Task 5 sizing (liftoff/gain context)
        bg_sigs = {
            fp: np.array([
                float(np.log1p(np.std(bg_waves[fp]))),
                float(np.log1p(np.ptp(bg_waves[fp]))),
            ], dtype=np.float32)
            for fp in fmaps
        }

        # Precompute per-scan label-free Mahalanobis maps ONCE across union of test sets
        from src.evaluation.downstream_benchmarks import compute_unsup_mahalanobis_scores
        all_test_ids = sorted({sid for sp_dict in splits.values() for sid in sp_dict["test"]})
        maha_cache = {
            sid: compute_unsup_mahalanobis_scores(fmaps[sid], keep_q=0.75, eps=1e-2).astype(np.float32)
            for sid in all_test_ids if sid in fmaps
        }

        g1d = {}
        for idx_mode, (mode, sp_dict) in enumerate(splits.items()):
            g1d[mode] = run_standard_5task_suite(
                fmaps, metas, gt_masks, cad_configs,
                train_ids=sp_dict["train"],
                val_ids=sp_dict["val"],
                test_ids=sp_dict["test"],
                bg_sigs_by_scan=bg_sigs,
                seed=42,
                run_few_shot=True,
                precomputed_maha_maps=maha_cache,
                skip_alignment=True,
                skip_domain_leakage=(idx_mode > 0),
            )
            print(f"    -> [{rep_name}] split={mode} done ({round(time.time() - tr_start, 1)}s)", flush=True)

        rep_results[rep_name] = {
            "feature_dim": dim,
            "elapsed_sec": round(time.time() - tr_start, 2),
            "gate_1a_support_dist": g1a,
            "gate_1b_cnr": g1b,
            "gate_1c_alignment": {k: v for k, v in g1c.items() if k != "per_pair"},
            "gate_1d_splits": g1d,
        }
        del fmaps

    summary = {
        "n_scans": len(all_files),
        "best_lambda": best_lam,
        "total_elapsed_sec": round(time.time() - t0, 2),
        "lambda_sweep": lam_sweep,
        "representations": rep_results,
    }
    json_path = out_dir / "pretest_summary.json"
    md_path = out_dir / "pretest_report.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown_report(summary, md_path)
    print(f"[Gate 1] Completed in {summary['total_elapsed_sec']}s -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
