"""
Zero-Retraining Diagnostic & Label-Free Estimator Benchmark for Unsupervised Mahalanobis.

Evaluates directly on the two saved epoch-30 Gate 2B checkpoints
(`opt1h_wiener_hybrid_16f` and `opt1h_plus_opt3_16f`) across the 65 unseen
`cross_specimen` test scans:
  - Part A: Root-cause audit of `maha_128_eps0.01` (`cov_sound` eigenspectrum,
    border vs interior peak share, flaw vs interior vs border score quantiles).
  - Part B: Benchmark of 15 strictly label-free unsupervised anomaly estimators
    (0% GT leakage) across PixAUC, PixAP, CNR, ObjAP, MeanFROC, Rivet AUC, and
    OOD slices (`TMR`, `Chirp`, `Rivet_v2`).

Usage:
  python experiments/drivers/diagnose_unsup_maha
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
import gc
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from src.data.paired_dataset import corner_median_ref_patch
from src.data.preprocessing import get_canonical_transformer, load_canonical_cscan_from_tdms
from src.data.split import extract_file_metadata, get_canonical_train_val_test_splits
from src.data.topologies import ConcentricStarTopology
from src.downstream.test_time_adaptation import unsup_trimmed_bg_stats
from src.evaluate import load_ground_truth_masks
from src.models.cross_condition_jepa import CrossConditionJEPA
from src.evaluation.downstream_benchmarks import compute_unsup_mahalanobis_scores
from src.evaluation.standard_suite import (
    eval_rivet_clutter_rejection,
    eval_unsupervised_mahalanobis_task,
    extract_unthresholded_candidates,
)


def _load_test_cscans(
    data_dir: str,
    seed: int = 42,
) -> Tuple[List[str], Dict[str, np.ndarray], Dict[str, Dict[str, str]]]:
    all_files = sorted(glob.glob(os.path.join(data_dir, "**", "*.tdms"), recursive=True))
    all_files = [f for f in all_files if not f.endswith("_index.tdms") and "checkpoint" not in f]
    splits = get_canonical_train_val_test_splits(all_files, split_mode="cross_specimen", seed=seed)
    test_ids = list(splits["test"])
    get_canonical_transformer()

    def _load(fp: str):
        return fp, load_canonical_cscan_from_tdms(fp, temporal_samples=128, apply_transforms=True), extract_file_metadata(fp)

    cscans: Dict[str, np.ndarray] = {}
    metas: Dict[str, Dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for fp, c, m in pool.map(_load, test_ids):
            cscans[fp] = c
            metas[fp] = m
    return test_ids, cscans, metas


@torch.no_grad()
def _extract_hc_and_hdiff(
    ckpt_path: str,
    cscans: Mapping[str, np.ndarray],
    device: torch.device,
    batch_size: int = 8192,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = CrossConditionJEPA(cfg).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    topo = ConcentricStarTopology(star_radii=tuple(cfg.star_radii))
    offsets = topo.offsets
    pad = int(np.max(np.abs(offsets)))
    use_ref = str(getattr(cfg, "tokenizer_arch", "linear")).startswith("wiener_rtf") or bool(
        getattr(cfg, "decondition_encoder_with_ca", False)
    )
    use_amp = bool(getattr(cfg, "mixed_precision", True)) and device.type == "cuda"

    hc_by_scan: Dict[str, np.ndarray] = {}
    hdiff_by_scan: Dict[str, np.ndarray] = {}
    for fp, cscan in cscans.items():
        H, W, C = cscan.shape
        padded = np.pad(cscan, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        rr, cc = np.meshgrid(np.arange(H) + pad, np.arange(W) + pad, indexing="ij")
        r_idx = rr.reshape(-1, 1) + offsets[None, :, 0]
        c_idx = cc.reshape(-1, 1) + offsets[None, :, 1]
        patches = padded[r_idx, c_idx].reshape(-1, 5, 5, C)
        ref_single = torch.from_numpy(corner_median_ref_patch(cscan)).to(device) if use_ref else None

        hc_chunks, hd_chunks = [], []
        for i in range(0, patches.shape[0], batch_size):
            xb = torch.from_numpy(patches[i:i + batch_size]).to(device, non_blocking=True)
            rb = ref_single.unsqueeze(0).expand(xb.shape[0], -1, -1, -1) if ref_single is not None else None
            with torch.amp.autocast("cuda", enabled=use_amp):
                toks, pos = model.tokenizer(xb, ref_patch=rb)
                hall = model.context_encoder(toks, pos)
            hc = hall[:, 0, :].float()
            hr3 = hall[:, 17:, :].mean(dim=1).float()
            hc_chunks.append(hc.cpu().numpy())
            hd_chunks.append((hc - hr3).cpu().numpy())

        hc_by_scan[fp] = np.concatenate(hc_chunks, axis=0).reshape(H, W, -1).astype(np.float32)
        hdiff_by_scan[fp] = np.concatenate(hd_chunks, axis=0).reshape(H, W, -1).astype(np.float32)

    del model, ckpt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hc_by_scan, hdiff_by_scan


def _trimmed_mu_cov(z_map: np.ndarray, keep_q: float = 0.75) -> Tuple[np.ndarray, np.ndarray]:
    D = z_map.shape[-1]
    zv = np.nan_to_num(z_map.reshape(-1, D).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    med = np.median(zv, axis=0, keepdims=True)
    mad = np.median(np.abs(zv - med), axis=0, keepdims=True) + 1e-6
    d2 = np.mean(((zv - med) / mad) ** 2, axis=1)
    cut = float(np.quantile(d2, np.clip(keep_q, 0.1, 0.99)))
    subset = zv[d2 <= cut]
    if len(subset) < D + 2:
        subset = zv
    mu = np.mean(subset, axis=0)
    cov = np.cov(subset, rowvar=False)
    return mu, cov


def _maha_from_mu_cov(
    z_map: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    eps: float | None = None,
    lw_alpha: float | None = None,
) -> np.ndarray:
    H, W, D = z_map.shape
    zv = np.nan_to_num(z_map.reshape(-1, D).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if lw_alpha is not None:
        tr_scale = max(float(np.trace(cov)) / float(D), 1e-12)
        cov_reg = (1.0 - lw_alpha) * cov + lw_alpha * tr_scale * np.eye(D, dtype=np.float64)
    else:
        e = 1e-2 if eps is None else float(eps)
        cov_reg = cov + e * np.eye(D, dtype=np.float64)
    vals, vecs = np.linalg.eigh(cov_reg)
    vals = np.clip(vals, 1e-8, None)
    W_mat = (vecs / np.sqrt(vals)) @ vecs.T
    whitened = (zv - mu) @ W_mat
    dist = np.linalg.norm(whitened, axis=-1)
    return np.nan_to_num(dist, nan=0.0, posinf=0.0, neginf=0.0).reshape(H, W).astype(np.float32)


def _audit_baseline_maha(
    hc_by_scan: Mapping[str, np.ndarray],
    hdiff_by_scan: Mapping[str, np.ndarray],
    metas: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    test_ids: List[str],
    border_margin: int = 12,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    eig_mins, eig_p10s, eig_meds, eig_p90s, eig_maxs = [], [], [], [], []
    cond_raws, cond_effs = [], []
    border_fracs_50, border_fracs_10 = [], []
    flaw_meds, flaw_p95s, int_meds, int_p95s, brd_meds, brd_p95s = [], [], [], [], [], []
    baseline_maps: Dict[str, np.ndarray] = {}

    for sid in test_ids:
        z128 = np.concatenate([hc_by_scan[sid], hdiff_by_scan[sid]], axis=-1)
        H, W, _ = z128.shape
        _, cov = _trimmed_mu_cov(z128, keep_q=0.75)
        eigs = np.sort(np.maximum(np.linalg.eigvalsh(cov), 0.0))
        eig_mins.append(float(eigs[0]))
        eig_p10s.append(float(np.percentile(eigs, 10)))
        eig_meds.append(float(np.median(eigs)))
        eig_p90s.append(float(np.percentile(eigs, 90)))
        eig_maxs.append(float(eigs[-1]))
        cond_raws.append(float(eigs[-1] / max(eigs[0], 1e-12)))
        cond_effs.append(float((eigs[-1] + 1e-2) / (eigs[0] + 1e-2)))

        smap = compute_unsup_mahalanobis_scores(z128, keep_q=0.75, eps=1e-2).astype(np.float32)
        baseline_maps[sid] = smap

        cands = extract_unthresholded_candidates(smap, min_separation_px=10, top_k=50, scan_id=sid)
        if cands:
            is_brd = [
                (c.x < border_margin or c.x >= W - border_margin or c.y < border_margin or c.y >= H - border_margin)
                for c in cands
            ]
            border_fracs_50.append(float(np.mean(is_brd)))
            border_fracs_10.append(float(np.mean(is_brd[:min(10, len(is_brd))])))

        sp = metas[sid]["specimen"]
        gt = gt_masks.get(sp)
        if gt is not None:
            rr, cc = np.mgrid[0:H, 0:W]
            brd_mask = (rr < border_margin) | (rr >= H - border_margin) | (cc < border_margin) | (cc >= W - border_margin)
            flaw_px = smap[gt == 1]
            int_px = smap[(gt == 0) & (~brd_mask)]
            brd_px = smap[(gt == 0) & brd_mask]
            if flaw_px.size:
                flaw_meds.append(float(np.median(flaw_px)))
                flaw_p95s.append(float(np.percentile(flaw_px, 95)))
            if int_px.size:
                int_meds.append(float(np.median(int_px)))
                int_p95s.append(float(np.percentile(int_px, 95)))
            if brd_px.size:
                brd_meds.append(float(np.median(brd_px)))
                brd_p95s.append(float(np.percentile(brd_px, 95)))

    return {
        "n_scans": len(test_ids),
        "border_margin_px": border_margin,
        "cov_eig_min_mean": round(float(np.mean(eig_mins)), 6),
        "cov_eig_p10_mean": round(float(np.mean(eig_p10s)), 6),
        "cov_eig_median_mean": round(float(np.mean(eig_meds)), 6),
        "cov_eig_p90_mean": round(float(np.mean(eig_p90s)), 6),
        "cov_eig_max_mean": round(float(np.mean(eig_maxs)), 6),
        "cov_cond_raw_median": round(float(np.median(cond_raws)), 2),
        "cov_cond_eps001_median": round(float(np.median(cond_effs)), 2),
        "top50_border_peak_frac": round(float(np.mean(border_fracs_50)), 4),
        "top10_border_peak_frac": round(float(np.mean(border_fracs_10)), 4),
        "score_gt_flaw_median": round(float(np.mean(flaw_meds)), 4),
        "score_gt_flaw_p95": round(float(np.mean(flaw_p95s)), 4),
        "score_gt_interior_median": round(float(np.mean(int_meds)), 4),
        "score_gt_interior_p95": round(float(np.mean(int_p95s)), 4),
        "score_gt_border_median": round(float(np.mean(brd_meds)), 4),
        "score_gt_border_p95": round(float(np.mean(brd_p95s)), 4),
    }, baseline_maps


def _build_all_estimator_maps(
    hc_by_scan: Mapping[str, np.ndarray],
    hdiff_by_scan: Mapping[str, np.ndarray],
    test_ids: List[str],
    baseline_maps: Mapping[str, np.ndarray],
) -> Dict[str, Dict[str, np.ndarray]]:
    est_names = [
        "maha_128_eps0.01",
        "maha_128_eps0.1",
        "maha_128_eps0.5",
        "maha_128_eps2.0",
        "maha_128_lw0.5",
        "l2_128_centered",
        "diff_only_l2",
        "diff_only_maha_eps0.1",
        "diff_only_maha_eps0.5",
        "diff_only_maha_lw0.5",
        "detrend_hc_l2",
        "detrend_hc_maha_lw0.5",
        "diff_only_l2_smooth",
        "detrend_hc_l2_smooth",
        "detrend_128_lw0.5_smooth",
    ]
    maps: Dict[str, Dict[str, np.ndarray]] = {n: {} for n in est_names}

    for sid in test_ids:
        hc = hc_by_scan[sid]
        hd = hdiff_by_scan[sid]
        z128 = np.concatenate([hc, hd], axis=-1)

        # 1-6: 128D estimators (reusing trimmed mu/cov across shrinkage settings)
        mu128, cov128 = _trimmed_mu_cov(z128, keep_q=0.75)
        maps["maha_128_eps0.01"][sid] = baseline_maps[sid]
        maps["maha_128_eps0.1"][sid] = _maha_from_mu_cov(z128, mu128, cov128, eps=0.1)
        maps["maha_128_eps0.5"][sid] = _maha_from_mu_cov(z128, mu128, cov128, eps=0.5)
        maps["maha_128_eps2.0"][sid] = _maha_from_mu_cov(z128, mu128, cov128, eps=2.0)
        maps["maha_128_lw0.5"][sid] = _maha_from_mu_cov(z128, mu128, cov128, lw_alpha=0.5)
        maps["l2_128_centered"][sid] = np.linalg.norm(z128.astype(np.float64) - mu128, axis=-1).astype(np.float32)

        # 7-10 & 13: diff-only estimators
        diff_l2 = np.linalg.norm(hd.astype(np.float64), axis=-1).astype(np.float32)
        maps["diff_only_l2"][sid] = diff_l2
        maps["diff_only_l2_smooth"][sid] = gaussian_filter(diff_l2, sigma=1.5, mode="reflect").astype(np.float32)
        mu_d, cov_d = _trimmed_mu_cov(hd, keep_q=0.75)
        maps["diff_only_maha_eps0.1"][sid] = _maha_from_mu_cov(hd, mu_d, cov_d, eps=0.1)
        maps["diff_only_maha_eps0.5"][sid] = _maha_from_mu_cov(hd, mu_d, cov_d, eps=0.5)
        maps["diff_only_maha_lw0.5"][sid] = _maha_from_mu_cov(hd, mu_d, cov_d, lw_alpha=0.5)

        # 11-12 & 14-15: spatially detrended h_center (removes slow lift-off / edge tilt)
        hc_det = hc - gaussian_filter(hc, sigma=(12.0, 12.0, 0.0), mode="reflect")
        det_l2 = np.linalg.norm(hc_det.astype(np.float64), axis=-1).astype(np.float32)
        maps["detrend_hc_l2"][sid] = det_l2
        maps["detrend_hc_l2_smooth"][sid] = gaussian_filter(det_l2, sigma=1.5, mode="reflect").astype(np.float32)
        mu_hc, cov_hc = _trimmed_mu_cov(hc_det, keep_q=0.75)
        maps["detrend_hc_maha_lw0.5"][sid] = _maha_from_mu_cov(hc_det, mu_hc, cov_hc, lw_alpha=0.5)

        z_det128 = np.concatenate([hc_det, hd], axis=-1)
        mu_dt128, cov_dt128 = _trimmed_mu_cov(z_det128, keep_q=0.75)
        dt128_map = _maha_from_mu_cov(z_det128, mu_dt128, cov_dt128, lw_alpha=0.5)
        maps["detrend_128_lw0.5_smooth"][sid] = gaussian_filter(dt128_map, sigma=1.5, mode="reflect").astype(np.float32)

    return maps


def _evaluate_estimator_suite(
    score_maps_by_est: Mapping[str, Mapping[str, np.ndarray]],
    hc_by_scan: Mapping[str, np.ndarray],
    metas: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    cad_configs: Mapping[str, Mapping[str, Any]],
    test_ids: List[str],
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    rivet_cfg = cad_configs["Rivet_v2"]
    for est_name, smaps in score_maps_by_est.items():
        t2 = eval_unsupervised_mahalanobis_task(
            hc_by_scan,
            metas,
            gt_masks,
            cad_configs,
            test_ids,
            precomputed_score_maps=smaps,
        )
        t4 = eval_rivet_clutter_rejection(smaps, metas, rivet_cfg, test_ids)
        by_ax = t2.get("by_axis", {})
        results[est_name] = {
            "pixel_auroc_mean": t2["pixel_auroc_mean"],
            "pixel_ap_mean": t2["pixel_ap_mean"],
            "cnr_mean": t2["cnr_mean"],
            "object_ap": t2["object_ap"],
            "mean_froc": t2["mean_froc"],
            "rivet_auroc_mean": t4.get("rivet_auroc_mean"),
            "rivet_ap_mean": t4.get("rivet_ap_mean"),
            "tmr_pix_auc": by_ax.get("sensor", {}).get("TMR", {}).get("pixel_auroc"),
            "chirp_pix_auc": by_ax.get("waveform", {}).get("Chirp", {}).get("pixel_auroc"),
            "rivet_v2_pix_auc": by_ax.get("specimen", {}).get("Rivet_v2", {}).get("pixel_auroc"),
            "corrosion_pix_auc": by_ax.get("specimen", {}).get("Corrosion", {}).get("pixel_auroc"),
        }
        print(
            f"  [{est_name:24s}] PixAUC={t2['pixel_auroc_mean']:.4f} PixAP={t2['pixel_ap_mean']:.4f} "
            f"CNR={t2['cnr_mean']:.4f} ObjAP={t2['object_ap']:.4f} FROC={t2['mean_froc']:.4f} "
            f"RivetAUC={t4.get('rivet_auroc_mean', float('nan')):.4f}",
            flush=True,
        )
    return results


def _write_report(summary: Mapping[str, Any], out_path: Path) -> None:
    lines = [
        "# Unsupervised Mahalanobis Root-Cause Audit & Label-Free Estimator Benchmark",
        "",
        "- **Evaluated Checkpoints**: Gate 2B epoch-30 (`opt1h_wiener_hybrid_16f` and `opt1h_plus_opt3_16f`)",
        "- **Evaluation Set**: 65 unseen `cross_specimen` test scans (0% GT leakage across all estimators)",
        "- **Reference Bars**: Gate 1 No-JEPA `wiener_rtf_hybrid` (`ObjAP=0.0885`, `MeanFROC=0.0113`, `RivetAUC=0.6457`); Gate 2C Pass Target (`ObjAP > 0.1200`)",
        "",
        "## 1. Part A — Baseline `maha_128_eps0.01` Root-Cause Audit",
        "",
        "| Checkpoint | Cov Eig (Min / P10 / Med / P90 / Max) | Cond Raw / Eff (`eps=0.01`) | Top-10 / Top-50 Border Peak Share (<12px) | GT=1 Flaw (Med / P95) | GT=0 Interior (Med / P95) | GT=0 Border (Med / P95) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name, arm in summary["arms"].items():
        a = arm["part_a_audit"]
        lines.append(
            f"| `{arm_name}` | "
            f"{a['cov_eig_min_mean']:.5f} / {a['cov_eig_p10_mean']:.5f} / {a['cov_eig_median_mean']:.4f} / {a['cov_eig_p90_mean']:.4f} / {a['cov_eig_max_mean']:.4f} | "
            f"{a['cov_cond_raw_median']:.1f} / {a['cov_cond_eps001_median']:.1f} | "
            f"{a['top10_border_peak_frac']:.3f} / {a['top50_border_peak_frac']:.3f} | "
            f"{a['score_gt_flaw_median']:.2f} / {a['score_gt_flaw_p95']:.2f} | "
            f"{a['score_gt_interior_median']:.2f} / {a['score_gt_interior_p95']:.2f} | "
            f"{a['score_gt_border_median']:.2f} / {a['score_gt_border_p95']:.2f} |"
        )

    for arm_name, arm in summary["arms"].items():
        lines.extend([
            "",
            f"## 2. Part B — Label-Free Unsupervised Estimators: `{arm_name}`",
            "",
            "| Estimator | PixAUC | PixAP | CNR | ObjAP | MeanFROC | Rivet AUC | TMR PixAUC | Chirp PixAUC | Rivet_v2 PixAUC | Corrosion PixAUC |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for est_name, r in arm["part_b_estimators"].items():
            def _f(v):
                return f"{v:.4f}" if v is not None else "n/a"
            lines.append(
                f"| `{est_name}` | {_f(r['pixel_auroc_mean'])} | {_f(r['pixel_ap_mean'])} | {_f(r['cnr_mean'])} | "
                f"**{_f(r['object_ap'])}** | {_f(r['mean_froc'])} | {_f(r['rivet_auroc_mean'])} | "
                f"{_f(r['tmr_pix_auc'])} | {_f(r['chirp_pix_auc'])} | {_f(r['rivet_v2_pix_auc'])} | {_f(r['corrosion_pix_auc'])} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsupervised Mahalanobis Diagnostic on Gate 2B Checkpoints")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--gate2b_dir", type=str, default="experiments/gate2b_wiener_hybrid_16f")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gate2b_dir = Path(args.gate2b_dir)

    print(f"[UnsupMahaDiag] Device={device}, loading 65 unseen test TDMS scans...", flush=True)
    test_ids, cscans, metas = _load_test_cscans(args.data_dir, seed=args.seed)
    raw_gts = load_ground_truth_masks(args.data_dir)
    gt_masks = {sp: v["mask"] for sp, v in raw_gts.items()}
    cad_configs = {sp: v["config"] for sp, v in raw_gts.items() if v.get("config") is not None}

    arms_out: Dict[str, Any] = {}
    for arm_name in ("opt1h_wiener_hybrid_16f", "opt1h_plus_opt3_16f"):
        ckpt_path = gate2b_dir / arm_name / "checkpoints" / "latest_cross_condition_jepa.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        print(f"\n=== Diagnosing {arm_name} ({ckpt_path}) ===", flush=True)
        hc_by_scan, hdiff_by_scan = _extract_hc_and_hdiff(str(ckpt_path), cscans, device=device)

        part_a, baseline_maps = _audit_baseline_maha(hc_by_scan, hdiff_by_scan, metas, gt_masks, test_ids)
        print(f"  [Part A Audit] {part_a}", flush=True)

        score_maps_by_est = _build_all_estimator_maps(hc_by_scan, hdiff_by_scan, test_ids, baseline_maps)
        part_b = _evaluate_estimator_suite(score_maps_by_est, hc_by_scan, metas, gt_masks, cad_configs, test_ids)

        arms_out[arm_name] = {
            "checkpoint": str(ckpt_path),
            "part_a_audit": part_a,
            "part_b_estimators": part_b,
        }
        del hc_by_scan, hdiff_by_scan, baseline_maps, score_maps_by_est
        gc.collect()

    summary = {
        "n_test_scans": len(test_ids),
        "elapsed_sec": round(time.time() - t0, 2),
        "arms": arms_out,
    }
    json_path = gate2b_dir / "unsup_maha_diag.json"
    md_path = gate2b_dir / "unsup_maha_report.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_report(summary, md_path)
    print(f"\n[UnsupMahaDiag] Completed in {summary['elapsed_sec']}s -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
