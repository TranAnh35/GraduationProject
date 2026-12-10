"""
Step 1 Causal Controls & Root-Cause Diagnostics (16-File Source-Only, FM38-Fixed).

Runs 4 controlled arms on cross_specimen source_only (12 train + 4 val = 16 files;
65 unseen test scans including Rivet_v2, TMR, Chirp, z2) under identical budgets
with FM38 pair-stratified subsampling verified across all directed pairs:
  - ctrl0_random_init_16f        : 0-epoch random-init wiener_rtf_hybrid + center_diff_r3
  - ctrl1_same_scan_jepa_16f     : 30-epoch A -> A same-scan masked JEPA (no c_B, inv=0)
  - arm2_opt1h_cross_cond_16f    : 30-epoch A -> B cross-condition + c_B predictor + L_inv
  - arm3_opt1h_opt3_factorized_16f : 30-epoch A -> B + factorized observation head

Evaluates:
  - Standardized 5-Task Suite across center_diff_r3 (primary), h_center, mean
  - Clean unsupervised detrend_hc_l2_smooth alongside raw Mahalanobis
  - Diagnosis A: Rivet_v2 3-region structural clutter anatomy (plate_bg / sound_rivet / corroded_rivet)
  - Diagnosis B: Subspace decomposition (tokenizer z_t/z_e/z_f, encoder h_center/h_diff_r3, PCA top-k)

Usage:
  python experiments/drivers/run_step1_causal_controls \
      --data_dir data --out_dir experiments/step1_causal_controls_16f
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
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from src.configs.config import CrossConditionConfig
from src.data.paired_dataset import PairedPECTDataset, corner_median_ref_patch
from src.data.split import get_canonical_train_val_test_splits
from src.data.topologies import ConcentricStarTopology
from src.evaluate import load_ground_truth_masks
from src.models.cross_condition_jepa import CrossConditionJEPA
from src.pipeline.pretraining.trainer import CrossConditionTrainer
from src.utils.logger import CrossConditionLogger
from src.evaluation.cscan_extractor import CScanFeatureExtractor
from input_physics_pretest import _load_all_81_cscans, corner_bg_waveform
from run_gate2_micro_ablation import (
    _check_projector_grads,
    _check_r2d_invariance,
    _evaluate_gates,
    _hist_at_epoch,
    _load_gate1_refs,
    _set_seed,
)
from run_gate2b_wiener_hybrid import _extract_multi_readout_81_scans, _load_gate2_refs
from src.evaluation.standard_suite import (
    _fit_and_score_linear_probe,
    eval_domain_leakage_vs_flaw_probe,
    eval_rivet_clutter_rejection,
    eval_same_flaw_cross_condition_alignment,
    eval_unsupervised_mahalanobis_task,
    parse_rivet_v2_clutter_objects,
    run_standard_5task_suite,
)


def _compute_detrend_hc_l2_smooth_maps(
    hc_by_scan: Mapping[str, np.ndarray],
    scan_ids: Sequence[str],
    sigma_bg: float = 12.0,
    sigma_smooth: float = 1.5,
) -> Dict[str, np.ndarray]:
    """Computes label-free spatially detrended h_center L2 score maps."""
    out: Dict[str, np.ndarray] = {}
    for sid in scan_ids:
        hc = hc_by_scan[sid].astype(np.float32)
        hc_det = hc - gaussian_filter(hc, sigma=(sigma_bg, sigma_bg, 0.0), mode="reflect")
        det_l2 = np.linalg.norm(hc_det.astype(np.float64), axis=-1).astype(np.float32)
        out[sid] = gaussian_filter(det_l2, sigma=sigma_smooth, mode="reflect").astype(np.float32)
    return out


def _eval_detrend_unsupervised(
    detrend_maps: Mapping[str, np.ndarray],
    hc_by_scan: Mapping[str, np.ndarray],
    metas: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    cad_configs: Mapping[str, Mapping[str, Any]],
    test_ids: Sequence[str],
) -> Dict[str, Any]:
    t2 = eval_unsupervised_mahalanobis_task(
        hc_by_scan,
        metas,
        gt_masks,
        cad_configs,
        test_ids,
        precomputed_score_maps=detrend_maps,
    )
    rivet_cfg = cad_configs.get("Rivet_v2")
    t4 = (
        eval_rivet_clutter_rejection(detrend_maps, metas, rivet_cfg, test_ids)
        if rivet_cfg is not None else {"status": "NA"}
    )
    by_ax = t2.get("by_axis", {})
    return {
        "pixel_auroc_mean": t2.get("pixel_auroc_mean"),
        "pixel_ap_mean": t2.get("pixel_ap_mean"),
        "cnr_mean": t2.get("cnr_mean"),
        "object_ap": t2.get("object_ap"),
        "mean_froc": t2.get("mean_froc"),
        "rivet_auroc_mean": t4.get("rivet_auroc_mean"),
        "rivet_ap_mean": t4.get("rivet_ap_mean"),
        "tmr_pix_auc": by_ax.get("sensor", {}).get("TMR", {}).get("pixel_auroc"),
        "chirp_pix_auc": by_ax.get("waveform", {}).get("Chirp", {}).get("pixel_auroc"),
        "corrosion_pix_auc": by_ax.get("specimen", {}).get("Corrosion", {}).get("pixel_auroc"),
        "rivet_v2_pix_auc": by_ax.get("specimen", {}).get("Rivet_v2", {}).get("pixel_auroc"),
    }


def _diagnose_rivet_v2_anatomy(
    center_diff_maps: Mapping[str, np.ndarray],
    detrend_maps: Mapping[str, np.ndarray],
    metas: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    cad_configs: Mapping[str, Mapping[str, Any]],
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    seed: int = 42,
    rivet_radius: float = 6.0,
    bg_excl_radius: float = 10.0,
    border_margin: int = 12,
) -> Dict[str, Any]:
    """Diagnosis A: Disentangles plate_bg, sound_rivet, and corroded_rivet on Rivet_v2."""
    rivet_cfg = cad_configs.get("Rivet_v2")
    if rivet_cfg is None:
        return {"status": "NA", "reason": "missing_rivet_v2_cad"}
    rivet_test_ids = [sid for sid in test_ids if metas.get(sid, {}).get("specimen") == "Rivet_v2"]
    if not rivet_test_ids:
        return {"status": "NA", "reason": "no_rivet_v2_test_scans"}

    lp_res = _fit_and_score_linear_probe(
        center_diff_maps, metas, gt_masks, train_ids, rivet_test_ids, seed=seed,
    )
    lp_maps = lp_res["prob_maps"]

    corroded, sound_rivets = parse_rivet_v2_clutter_objects(rivet_cfg)
    H, W = 270, 270
    rr, cc = np.mgrid[0:H, 0:W]

    def _min_dist_mask(objs: Sequence[Mapping[str, Any]]) -> np.ndarray:
        dmin = np.full((H, W), np.inf, dtype=np.float64)
        for obj in objs:
            d = np.hypot(rr - float(obj["y"]), cc - float(obj["x"]))
            dmin = np.minimum(dmin, d)
        return dmin

    d_corr = _min_dist_mask(corroded)
    d_sound = _min_dist_mask(sound_rivets)
    d_all = np.minimum(d_corr, d_sound)

    border_mask = (
        (rr < border_margin) | (rr >= H - border_margin)
        | (cc < border_margin) | (cc >= W - border_margin)
    )
    mask_plate_bg = (d_all > bg_excl_radius) & (~border_mask)
    mask_sound = d_sound <= rivet_radius
    mask_corr = (d_corr <= rivet_radius) & (~mask_sound)

    def _summarize_maps(score_maps: Mapping[str, np.ndarray]) -> Dict[str, Any]:
        stats = {
            reg: {"mean": [], "median": [], "p90": []}
            for reg in ("plate_bg", "sound_rivet", "corroded_rivet")
        }
        aucs = {
            "corroded_vs_plate_bg": [],
            "sound_rivet_vs_plate_bg": [],
            "corroded_vs_sound_rivet": [],
        }
        reg_masks = {
            "plate_bg": mask_plate_bg,
            "sound_rivet": mask_sound,
            "corroded_rivet": mask_corr,
        }
        for sid in rivet_test_ids:
            smap = score_maps[sid].astype(np.float64)
            vals = {k: smap[m] for k, m in reg_masks.items()}
            for k, v in vals.items():
                stats[k]["mean"].append(float(np.mean(v)))
                stats[k]["median"].append(float(np.median(v)))
                stats[k]["p90"].append(float(np.percentile(v, 90)))

            def _pair_auc(pos_v: np.ndarray, neg_v: np.ndarray) -> float:
                y = np.concatenate([np.ones(len(pos_v), dtype=int), np.zeros(len(neg_v), dtype=int)])
                s = np.concatenate([pos_v, neg_v])
                return float(roc_auc_score(y, s))

            aucs["corroded_vs_plate_bg"].append(_pair_auc(vals["corroded_rivet"], vals["plate_bg"]))
            aucs["sound_rivet_vs_plate_bg"].append(_pair_auc(vals["sound_rivet"], vals["plate_bg"]))
            aucs["corroded_vs_sound_rivet"].append(_pair_auc(vals["corroded_rivet"], vals["sound_rivet"]))

        return {
            "regions": {
                reg: {m_name: round(float(np.mean(m_vals)), 4) for m_name, m_vals in m_dict.items()}
                for reg, m_dict in stats.items()
            },
            "pair_auroc": {k: round(float(np.mean(v)), 4) for k, v in aucs.items()},
        }

    return {
        "status": "PASS",
        "n_scans": len(rivet_test_ids),
        "n_pixels": {
            "plate_bg": int(mask_plate_bg.sum()),
            "sound_rivet": int(mask_sound.sum()),
            "corroded_rivet": int(mask_corr.sum()),
        },
        "linear_probe": _summarize_maps(lp_maps),
        "detrend_hc_l2_smooth": _summarize_maps(detrend_maps),
    }


@torch.no_grad()
def _extract_tokenizer_subspaces_81_scans(
    model: CrossConditionJEPA,
    cscans: Mapping[str, np.ndarray],
    device: torch.device,
    use_amp: bool,
    batch_size: int = 8192,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Extracts center-probe tokenizer subspaces (z_t, z_e, z_f, tok_full) via forward hooks."""
    model.eval()
    tok = model.tokenizer
    if getattr(tok, "time_sub_norm", None) is None:
        return {}

    captured: Dict[str, torch.Tensor] = {}

    def _hook(name: str):
        def fn(_mod, _inp, out):
            captured[name] = out[:, 0, :].detach().float()
        return fn

    handles = [
        tok.time_sub_norm.register_forward_hook(_hook("tok_z_t")),
        tok.energy_sub_norm.register_forward_hook(_hook("tok_z_e")),
        tok.freq_sub_norm.register_forward_hook(_hook("tok_z_f")),
    ]
    topo = ConcentricStarTopology(star_radii=tuple(model.config.star_radii))
    offsets = topo.offsets
    pad = int(np.max(np.abs(offsets)))
    use_ref = str(getattr(model.config, "tokenizer_arch", "linear")).startswith("wiener_rtf")

    subspaces: Dict[str, Dict[str, np.ndarray]] = {
        "tok_z_t": {},
        "tok_z_e": {},
        "tok_z_f": {},
        "tok_full": {},
    }
    try:
        for fp, cscan in cscans.items():
            H, W, C = cscan.shape
            padded = np.pad(cscan, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
            rr, cc = np.meshgrid(np.arange(H) + pad, np.arange(W) + pad, indexing="ij")
            r_idx = rr.reshape(-1, 1) + offsets[None, :, 0]
            c_idx = cc.reshape(-1, 1) + offsets[None, :, 1]
            patches = padded[r_idx, c_idx].reshape(-1, 5, 5, C)
            ref_single = torch.from_numpy(corner_median_ref_patch(cscan)).to(device) if use_ref else None

            chunks = {k: [] for k in subspaces}
            for i in range(0, patches.shape[0], batch_size):
                xb = torch.from_numpy(patches[i:i + batch_size]).to(device, non_blocking=True)
                rb = ref_single.unsqueeze(0).expand(xb.shape[0], -1, -1, -1) if ref_single is not None else None
                captured.clear()
                with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                    toks, _ = tok(xb, ref_patch=rb)
                chunks["tok_z_t"].append(captured["tok_z_t"].cpu().numpy())
                chunks["tok_z_e"].append(captured["tok_z_e"].cpu().numpy())
                chunks["tok_z_f"].append(captured["tok_z_f"].cpu().numpy())
                chunks["tok_full"].append(toks[:, 0, :].float().cpu().numpy())

            for k in subspaces:
                subspaces[k][fp] = np.concatenate(chunks[k], axis=0).reshape(H, W, -1).astype(np.float32)
    finally:
        for h in handles:
            h.remove()
    return subspaces


def _diagnose_subspace_decomposition(
    tok_subspaces: Mapping[str, Mapping[str, np.ndarray]],
    hc_by_scan: Mapping[str, np.ndarray],
    center_diff_by_scan: Mapping[str, np.ndarray],
    metas: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    cad_configs: Mapping[str, Mapping[str, Any]],
    pretrain_ids: Sequence[str],
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    seed: int = 42,
) -> Dict[str, Any]:
    """Diagnosis B: Subspace leakage, Same-Flaw alignment, and unsupervised PCA top-k sweep."""
    reps: Dict[str, Mapping[str, np.ndarray]] = {}
    for k in ("tok_z_t", "tok_z_e", "tok_z_f", "tok_full"):
        if k in tok_subspaces and tok_subspaces[k]:
            reps[k] = tok_subspaces[k]
    h_diff_maps = {sid: fmap[:, :, 64:] for sid, fmap in center_diff_by_scan.items()}
    reps["h_center"] = hc_by_scan
    reps["h_diff_r3"] = h_diff_maps
    reps["center_diff_r3"] = center_diff_by_scan

    subspace_rows: Dict[str, Any] = {}
    for rep_name, rmap in reps.items():
        align = eval_same_flaw_cross_condition_alignment(rmap, metas, cad_configs, specimen="Corrosion")
        leak_res = eval_domain_leakage_vs_flaw_probe(rmap, metas, gt_masks, train_ids, test_ids, seed=seed)
        by_ax = align.get("by_axis", {})
        leak = leak_res.get("domain_leakage_loso_specimen", {})
        subspace_rows[rep_name] = {
            "dim": int(next(iter(rmap.values())).shape[-1]),
            "sensor_leak": leak.get("sensor_balanced_acc"),
            "waveform_leak": leak.get("waveform_balanced_acc"),
            "liftoff_leak": leak.get("liftoff_balanced_acc"),
            "flaw_pix_auroc": leak_res.get("flaw_separability_test", {}).get("pixel_auroc_mean"),
            "same_flaw_cos_overall": by_ax.get("overall", {}).get("centered_paired_cosine"),
            "same_flaw_cos_sensor": by_ax.get("cross_sensor", {}).get("centered_paired_cosine"),
            "same_flaw_cos_waveform": by_ax.get("cross_waveform", {}).get("centered_paired_cosine"),
            "same_flaw_cos_liftoff": by_ax.get("cross_liftoff", {}).get("centered_paired_cosine"),
            "top1_retrieval": by_ax.get("overall", {}).get("top1_retrieval"),
            "top5_retrieval": by_ax.get("overall", {}).get("top5_retrieval"),
        }

    # Unsupervised PCA top-k sweep fitted ONLY on 16 source_only pretrain_ids
    src_feats = np.concatenate(
        [hc_by_scan[sid][::4, ::4, :].reshape(-1, hc_by_scan[sid].shape[-1]) for sid in pretrain_ids if sid in hc_by_scan],
        axis=0,
    ).astype(np.float64)
    D = src_feats.shape[1]
    pca = PCA(n_components=D, random_state=seed)
    pca.fit(src_feats)
    cum_var = np.cumsum(pca.explained_variance_ratio_)

    corr_scans = {
        sid: hc_by_scan[sid] for sid in hc_by_scan if metas.get(sid, {}).get("specimen") == "Corrosion"
    }
    corr_proj = {
        sid: pca.transform(fmap.reshape(-1, D).astype(np.float64)).reshape(fmap.shape[0], fmap.shape[1], D).astype(np.float32)
        for sid, fmap in corr_scans.items()
    }

    pca_sweep: Dict[str, Any] = {}
    for k in (4, 8, 16, 32, 64):
        if k > D:
            continue
        sub_maps = {sid: fmap[:, :, :k] for sid, fmap in corr_proj.items()}
        align_k = eval_same_flaw_cross_condition_alignment(sub_maps, metas, cad_configs, specimen="Corrosion")
        by_ax = align_k.get("by_axis", {})
        pca_sweep[str(k)] = {
            "k": k,
            "explained_var_cum": round(float(cum_var[k - 1]), 4),
            "same_flaw_cos_overall": by_ax.get("overall", {}).get("centered_paired_cosine"),
            "same_flaw_cos_sensor": by_ax.get("cross_sensor", {}).get("centered_paired_cosine"),
            "same_flaw_cos_waveform": by_ax.get("cross_waveform", {}).get("centered_paired_cosine"),
            "same_flaw_cos_liftoff": by_ax.get("cross_liftoff", {}).get("centered_paired_cosine"),
            "top1_retrieval": by_ax.get("overall", {}).get("top1_retrieval"),
            "top5_retrieval": by_ax.get("overall", {}).get("top5_retrieval"),
        }

    return {"subspaces": subspace_rows, "pca_topk_h_center": pca_sweep}


def _write_step1_report(summary: Mapping[str, Any], out_path: Path) -> None:
    lines = [
        "# Step 1 — Causal Controls & Root-Cause Diagnostics (16-File `cross_specimen` Source-Only, FM38-Fixed)",
        "",
        f"- **Split**: `cross_specimen` (`train={summary['counts']['train']}`, `val={summary['counts']['val']}`, `test={summary['counts']['test']}`)",
        f"- **Pretrain Pool (`source_only`)**: {summary['counts']['pretrain']} base-domain files (`Corrosion` & `Rivet_v1`, `Hall_Air_Core` & `Hall_Pot_Core`, `Square` & `Gaussian`, `z1` & `z3`)",
        f"- **Excluded from Pretraining (100% True Zero-Shot Test)**: `Rivet_v2`, `TMR`, `Chirp`, `z2` ({summary['counts']['test']} scans)",
        f"- **Shared Budget**: {summary['epochs']} epochs (0 ep for `ctrl0`), `seed={summary['seed']}`, `grid_stride={summary['grid_stride']}`, `samples_per_epoch={summary['samples_per_epoch']}`, `batch_size={summary['batch_size']}`, `inv_weight={summary['inv_weight']}` (ramp ep 8..16)",
        "",
        "## 1. Training Trajectory & Dataset Pair Coverage (`FM38` Verification)",
        "",
        "| Arm | Pair Mode | Ep1 Unique Pairs Seen | Ep5 Loss / Pred | Ep5 R_eff | Ep5 SndVar | Ep5 ValAUC | Final Loss / Pred / Inv | Final R_eff | Final SndVar | Final ValAUC | R2d ConstVar | Gate 2A |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm_name, arm in summary["arms"].items():
        cov = arm.get("dataset_coverage", {})
        cov_str = f"{cov.get('unique_pairs_ep1', 0)}/{cov.get('total_pairs', 0)}"
        e5 = arm.get("epoch5") or {}
        ef = arm.get("epoch_final") or {}
        r2d = arm.get("r2d", {})
        v = arm.get("verdict", {})
        is_zero = int(arm.get("trained_epochs", 0)) == 0
        e5_s = "0-ep | - | - | - | -" if is_zero else (
            f"{e5.get('total_loss', 0.0):.4f} / {e5.get('pred_loss', 0.0):.4f} | "
            f"{e5.get('effective_rank', 0.0):.1f}D | {e5.get('val_sound_var', 0.0):.4f} | {e5.get('val_auc', 0.0):.4f}"
        )
        ef_s = "- | - | - | -" if is_zero else (
            f"{ef.get('total_loss', 0.0):.4f} / {ef.get('pred_loss', 0.0):.4f} / {ef.get('inv_loss', 0.0):.4f} | "
            f"{ef.get('effective_rank', 0.0):.1f}D | {ef.get('val_sound_var', 0.0):.4f} | {ef.get('val_auc', 0.0):.4f}"
        )
        gate_s = "0-EP" if is_zero else f"**{v.get('gate2a', 'NA')}**"
        lines.append(
            f"| `{arm_name}` | `{arm.get('pair_mode', '')}` | {cov_str} | {e5_s} | {ef_s} | "
            f"{r2d.get('r2d_const_spatial_var', float('nan')):.2e} | {gate_s} |"
        )

    lines.extend([
        "",
        "## 2. Causal Comparison on 65 Unseen Test Scans (`center_diff_r3` + `detrend_hc_l2_smooth`)",
        "",
        "| Model / Arm | Leak Sens / Wave / Lift | Same-Flaw Cos (All / Sens / Wave / Lift) | Top-1 / Top-5 | Maha ObjAP / FROC | Detrend-L2 PixAUC / ObjAP / FROC / Rivet | LP PixAUC / ObjAP / FROC / POD | Rivet LP AUC | Size D MAE / R2 / rho | Depth MAE / R2 / rho |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    def _row(label: str, s: Mapping[str, Any], det: Optional[Mapping[str, Any]]) -> str:
        t1 = s.get("task1_representation_geometry", {})
        t1_l = t1.get("domain_leakage_and_flaw_probe", {}).get("domain_leakage_loso_specimen", {})
        t1_axes = t1.get("cross_condition_alignment", {}).get("by_axis", {})
        t1_ov = t1_axes.get("overall", {})
        t2 = s.get("task2_unsupervised_mahalanobis", {})
        t3 = s.get("task3_object_detection", {})
        t4_l = s.get("task4_rivet_clutter_rejection", {}).get("linear_probe", {})
        t5d = s.get("task5_multitask_sizing", {}).get("known_location", {}).get("diameter_mm", {})
        t5p = s.get("task5_multitask_sizing", {}).get("known_location", {}).get("depth_mm", {})
        det_s = (
            f"{det.get('pixel_auroc_mean', float('nan')):.4f} / {det.get('object_ap', float('nan')):.4f} / "
            f"{det.get('mean_froc', float('nan')):.4f} / {det.get('rivet_auroc_mean', float('nan')):.4f}"
            if det else "n/a"
        )
        return (
            f"| {label} | "
            f"{t1_l.get('sensor_balanced_acc', float('nan')):.3f} / "
            f"{t1_l.get('waveform_balanced_acc', float('nan')):.3f} / "
            f"{t1_l.get('liftoff_balanced_acc', float('nan')):.3f} | "
            f"{t1_ov.get('centered_paired_cosine', float('nan')):.4f} ("
            f"{t1_axes.get('cross_sensor', {}).get('centered_paired_cosine', float('nan')):.3f} / "
            f"{t1_axes.get('cross_waveform', {}).get('centered_paired_cosine', float('nan')):.3f} / "
            f"{t1_axes.get('cross_liftoff', {}).get('centered_paired_cosine', float('nan')):.3f}) | "
            f"{t1_ov.get('top1_retrieval', float('nan')):.4f} / {t1_ov.get('top5_retrieval', float('nan')):.4f} | "
            f"{t2.get('object_ap', float('nan')):.4f} / {t2.get('mean_froc', float('nan')):.4f} | "
            f"{det_s} | "
            f"{t3.get('pixel_auroc_mean', float('nan')):.4f} / {t3.get('object_ap', float('nan')):.4f} / "
            f"{t3.get('mean_froc', float('nan')):.4f} / {t3.get('operating_pod', float('nan')):.4f} | "
            f"{t4_l.get('rivet_auroc_mean', float('nan')):.4f} | "
            f"{t5d.get('mae', float('nan')):.4f} / {t5d.get('r2', float('nan')):+.4f} / {t5d.get('spearman_r', float('nan')):+.4f} | "
            f"{t5p.get('mae', float('nan')):.4f} / {t5p.get('r2', float('nan')):+.4f} / {t5p.get('spearman_r', float('nan')):+.4f} |"
        )

    for g1_name, g1_rep in _load_gate1_refs().items():
        s_g1 = dict(g1_rep.get("gate_1d_splits", {}).get("cross_specimen", {}))
        if "task1_representation_geometry" in s_g1 and not s_g1["task1_representation_geometry"].get("cross_condition_alignment"):
            s_g1["task1_representation_geometry"] = dict(s_g1["task1_representation_geometry"])
            s_g1["task1_representation_geometry"]["cross_condition_alignment"] = g1_rep.get("gate_1c_alignment", {})
        lines.append(_row(f"`[Gate1 No-JEPA] {g1_name}`", s_g1, None))

    for rname, rarm in _load_gate2_refs().items():
        if rname == "opt0_baseline_16f":
            lines.append(_row("`[Gate2 FM38] opt0_baseline_16f`", rarm["suite_cross_specimen"], None))

    g2b_path = Path("experiments/gate2b_wiener_hybrid_16f/gate2b_summary.json")
    if g2b_path.exists():
        try:
            g2b = json.loads(g2b_path.read_text(encoding="utf-8")).get("arms", {})
            for rname, rarm in g2b.items():
                lines.append(_row(f"`[Gate2B FM38] {rname}`", rarm["suite_cross_specimen"], None))
        except Exception:
            pass

    for arm_name, arm in summary["arms"].items():
        lines.append(_row(f"`{arm_name}`", arm["suite_cross_specimen"], arm.get("detrend_hc_l2_smooth")))

    lines.extend([
        "",
        "## 3. OOD Slice Breakdown (`LP PixAUC` on `center_diff_r3` & Readout Comparison)",
        "",
        "| Arm | Sensor (`Hall_Air` / `Hall_Pot` / `TMR`) | Waveform (`Square` / `Gaussian` / `Chirp`) | Specimen (`Corrosion` / `Rivet_v1` / `Rivet_v2`) | Liftoff (`z1` / `z2` / `z3`) | `h_center` LP ObjAP / SizeD R2 / Depth R2 | `mean` LP ObjAP / SizeD R2 / Depth R2 | Elapsed (s) |",
        "|---|---|---|---|---|---:|---:|---:|",
    ])
    for arm_name, arm in summary["arms"].items():
        s = arm["suite_cross_specimen"]
        ax = s["task3_object_detection"]["by_axis"]
        bs, bw, bsp, bl = ax.get("sensor", {}), ax.get("waveform", {}), ax.get("specimen", {}), ax.get("liftoff", {})
        hc_ro = arm["readout_ablations"]["h_center"]
        mn_ro = arm["readout_ablations"]["mean"]

        def _px(d, k):
            return f"{d[k]['pixel_auroc']:.4f}" if k in d else "n/a"

        def _ro_s(ro):
            return (
                f"{ro['task3_object_detection']['object_ap']:.4f} / "
                f"{ro['task5_multitask_sizing']['known_location']['diameter_mm']['r2']:+.4f} / "
                f"{ro['task5_multitask_sizing']['known_location']['depth_mm']['r2']:+.4f}"
            )

        lines.append(
            f"| `{arm_name}` | "
            f"{_px(bs, 'Hall_Air_Core')} / {_px(bs, 'Hall_Pot_Core')} / {_px(bs, 'TMR')} | "
            f"{_px(bw, 'Square')} / {_px(bw, 'Gaussian')} / {_px(bw, 'Chirp')} | "
            f"{_px(bsp, 'Corrosion')} / {_px(bsp, 'Rivet_v1')} / {_px(bsp, 'Rivet_v2')} | "
            f"{_px(bl, 'z1')} / {_px(bl, 'z2')} / {_px(bl, 'z3')} | "
            f"{_ro_s(hc_ro)} | {_ro_s(mn_ro)} | {arm['elapsed_sec']:.1f} |"
        )

    lines.extend([
        "",
        "## 4. Diagnosis A — `Rivet_v2` Structural Clutter Anatomy (27 Test Scans)",
        "",
        "| Arm | Scorer | Plate Bg (Mean / Med / P90) | Sound Rivet (Mean / Med / P90) | Corroded Rivet (Mean / Med / P90) | AUC Corroded vs Bg | AUC Sound Rivet vs Bg | AUC Corroded vs Sound Rivet |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for arm_name, arm in summary["arms"].items():
        da = arm.get("diagnosis_a_rivet_v2", {})
        for scorer in ("linear_probe", "detrend_hc_l2_smooth"):
            sc = da.get(scorer, {})
            rg = sc.get("regions", {})
            pa = sc.get("pair_auroc", {})
            if not rg:
                continue
            lines.append(
                f"| `{arm_name}` | `{scorer}` | "
                f"{rg['plate_bg']['mean']:.4f} / {rg['plate_bg']['median']:.4f} / {rg['plate_bg']['p90']:.4f} | "
                f"{rg['sound_rivet']['mean']:.4f} / {rg['sound_rivet']['median']:.4f} / {rg['sound_rivet']['p90']:.4f} | "
                f"{rg['corroded_rivet']['mean']:.4f} / {rg['corroded_rivet']['median']:.4f} / {rg['corroded_rivet']['p90']:.4f} | "
                f"{pa['corroded_vs_plate_bg']:.4f} | {pa['sound_rivet_vs_plate_bg']:.4f} | {pa['corroded_vs_sound_rivet']:.4f} |"
            )

    lines.extend([
        "",
        "## 5. Diagnosis B — Subspace Decomposition & Unsupervised PCA Top-k (`arm3` & Controls)",
        "",
        "### 5.1 Tokenizer Subspaces vs Encoder Outputs (Leakage & Same-Flaw Cos)",
        "",
        "| Arm | Subspace (Dim) | Leak Sens / Wave / Lift | Flaw PixAUC | Same-Flaw Cos (All / Sens / Wave / Lift) | Top-1 / Top-5 |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for arm_name, arm in summary["arms"].items():
        subs = arm.get("diagnosis_b_subspaces", {}).get("subspaces", {})
        for sname, row in subs.items():
            lines.append(
                f"| `{arm_name}` | `{sname}` ({row['dim']}D) | "
                f"{row['sensor_leak']:.3f} / {row['waveform_leak']:.3f} / {row['liftoff_leak']:.3f} | "
                f"{row['flaw_pix_auroc']:.4f} | "
                f"{row['same_flaw_cos_overall']:.4f} ({row['same_flaw_cos_sensor']:.3f} / "
                f"{row['same_flaw_cos_waveform']:.3f} / {row['same_flaw_cos_liftoff']:.3f}) | "
                f"{row['top1_retrieval']:.4f} / {row['top5_retrieval']:.4f} |"
            )

    lines.extend([
        "",
        "### 5.2 Unsupervised PCA Top-k Sweep on `h_center` (Fitted Strictly on 16 Source Scans)",
        "",
        "| Arm | k | Explained Var (Cum) | Same-Flaw Cos (All / Sens / Wave / Lift) | Top-1 / Top-5 |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm_name, arm in summary["arms"].items():
        sweep = arm.get("diagnosis_b_subspaces", {}).get("pca_topk_h_center", {})
        for k_str, row in sweep.items():
            lines.append(
                f"| `{arm_name}` | {row['k']} | {row['explained_var_cum']:.4f} | "
                f"{row['same_flaw_cos_overall']:.4f} ({row['same_flaw_cos_sensor']:.3f} / "
                f"{row['same_flaw_cos_waveform']:.3f} / {row['same_flaw_cos_liftoff']:.3f}) | "
                f"{row['top1_retrieval']:.4f} / {row['top5_retrieval']:.4f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1 Causal Controls & Root-Cause Diagnostics (16-File Source-Only)")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="experiments/step1_causal_controls_16f")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--samples_per_epoch", type=int, default=16384)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--grid_stride", type=int, default=2)
    parser.add_argument("--inv_weight", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--report_only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "step1_summary.json"
    md_path = out_dir / "step1_report.md"

    if args.report_only:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
        _write_step1_report(summary, md_path)
        print(f"[Step 1] Regenerated report -> {md_path}", flush=True)
        return

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Step 1] Device={device}, loading 81 canonical TDMS scans...", flush=True)
    all_files, cscans, metas = _load_all_81_cscans(args.data_dir)
    raw_gts = load_ground_truth_masks(args.data_dir)
    gt_masks = {sp: v["mask"] for sp, v in raw_gts.items()}
    cad_configs = {sp: v["config"] for sp, v in raw_gts.items() if v.get("config") is not None}

    splits = get_canonical_train_val_test_splits(all_files, split_mode="cross_specimen", seed=args.seed)
    pretrain_files = sorted(set(list(splits["train"]) + list(splits["val"])))
    print(
        f"[Step 1] Splits: train={len(splits['train'])}, val={len(splits['val'])}, "
        f"test={len(splits['test'])}, pretrain(source_only)={len(pretrain_files)}",
        flush=True,
    )

    val_scans = []
    for tdms_p in splits["val"]:
        spec = metas[tdms_p]["specimen"]
        if spec in gt_masks:
            val_scans.append({
                "cscan": cscans[tdms_p],
                "gt_mask": gt_masks[spec],
                "name": os.path.basename(tdms_p),
            })

    bg_waves = {fp: corner_bg_waveform(c) for fp, c in cscans.items()}
    bg_sigs = {
        fp: np.array([
            float(np.log1p(np.std(bg_waves[fp]))),
            float(np.log1p(np.ptp(bg_waves[fp]))),
        ], dtype=np.float32)
        for fp in cscans
    }

    arm_specs: List[Tuple[str, str, int, Dict[str, Any]]] = [
        (
            "ctrl0_random_init_16f",
            "none",
            0,
            dict(
                tokenizer_arch="wiener_rtf_hybrid",
                wiener_rtf_lam=1e-3,
                spatial_pool_mode="center_diff_r3",
                use_condition_token=True,
                factorized_obs_target=True,
                obs_target_weight=0.25,
                inv_weight=args.inv_weight,
            ),
        ),
        (
            "ctrl1_same_scan_jepa_16f",
            "self_pairs",
            args.epochs,
            dict(
                tokenizer_arch="wiener_rtf_hybrid",
                wiener_rtf_lam=1e-3,
                spatial_pool_mode="center_diff_r3",
                use_condition_token=False,
                factorized_obs_target=False,
                inv_weight=0.0,
            ),
        ),
        (
            "arm2_opt1h_cross_cond_16f",
            "cross_pairs",
            args.epochs,
            dict(
                tokenizer_arch="wiener_rtf_hybrid",
                wiener_rtf_lam=1e-3,
                spatial_pool_mode="center_diff_r3",
                use_condition_token=True,
                factorized_obs_target=False,
                inv_weight=args.inv_weight,
            ),
        ),
        (
            "arm3_opt1h_opt3_factorized_16f",
            "cross_pairs",
            args.epochs,
            dict(
                tokenizer_arch="wiener_rtf_hybrid",
                wiener_rtf_lam=1e-3,
                spatial_pool_mode="center_diff_r3",
                use_condition_token=True,
                factorized_obs_target=True,
                obs_target_weight=0.25,
                inv_weight=args.inv_weight,
            ),
        ),
    ]

    arm_results: Dict[str, Any] = {}
    if args.skip_existing and json_path.exists():
        try:
            prev = json.loads(json_path.read_text(encoding="utf-8"))
            arm_results.update(prev.get("arms", {}))
            print(f"[Step 1] Loaded existing arms: {list(arm_results.keys())}", flush=True)
        except Exception:
            pass

    sample_cscan = cscans[splits["val"][0]]
    ds_cache: Dict[str, PairedPECTDataset] = {}

    def _get_dataset(mode: str) -> PairedPECTDataset:
        if mode not in ds_cache:
            # Release alternate dataset mode first so RAM holds only one dataset at a time
            for k in list(ds_cache.keys()):
                del ds_cache[k]
            gc.collect()
            ds_cache[mode] = PairedPECTDataset(
                file_paths=pretrain_files,
                grid_stride=args.grid_stride,
                samples_per_epoch=args.samples_per_epoch,
                num_partitions=10,
                star_radii=(2, 4, 7),
                transform_csv="data/ground_truth/raw_tdms_rotate_crop.csv",
                seed=args.seed,
                self_pairs=(mode == "self_pairs"),
            )
        return ds_cache[mode]

    for arm_name, pair_mode, arm_epochs, overrides in arm_specs:
        if args.skip_existing and arm_name in arm_results:
            print(f"[Step 1] Skipping already-completed arm: {arm_name}", flush=True)
            continue

        t_arm = time.time()
        print(f"\n========== [Step 1] Running Arm: {arm_name} (pair_mode={pair_mode}, epochs={arm_epochs}) ==========", flush=True)
        _set_seed(args.seed)

        run_dir = str(out_dir / arm_name)
        cfg_kwargs = dict(
            exp_name=arm_name,
            add_timestamp=False,
            epochs=max(1, arm_epochs),
            warmup_epochs=5,
            early_stopping_patience=0,
            diverge_patience=0,
            eval_val_every=1,
            best_reff_floor_ratio=0.5,
            split_mode="cross_specimen",
            pretrain_scope="source_only",
            batch_size=args.batch_size,
            grid_stride=args.grid_stride,
            star_radii=(2, 4, 7),
            num_partitions=10,
            samples_per_epoch=args.samples_per_epoch,
            lr=1e-3,
            min_lr=1e-5,
            weight_decay=1e-4,
            embed_dim=64,
            continuous_pos_embed=True,
            contiguous_masking=True,
            scan_centered_inv=True,
            scan_centered_vicreg=True,
            use_condition_token=True,
            condition_modulation="cross_attention",
            inv_weight=args.inv_weight,
            inv_cosine=True,
            inv_predictor=True,
            inv_trim_q=0.75,
            inv_start_epoch=8,
            inv_ramp_epochs=8,
            pred_loss_type="normalized_l1",
            anti_hijack_ratio=0.0,
            data_dir=args.data_dir,
            transform_csv="data/ground_truth/raw_tdms_rotate_crop.csv",
            exp_dir=run_dir,
            checkpoint_dir=os.path.join(run_dir, "checkpoints"),
            eval_dir=os.path.join(run_dir, "evaluation_results"),
            visualizations_dir=os.path.join(run_dir, "visualizations"),
        )
        cfg_kwargs.update(overrides)
        cfg = CrossConditionConfig(**cfg_kwargs)

        if arm_epochs == 0:
            model = CrossConditionJEPA(cfg).to(device).eval()
            os.makedirs(cfg.checkpoint_dir, exist_ok=True)
            eval_ckpt = os.path.join(cfg.checkpoint_dir, "init_model.pt")
            torch.save({"epoch": 0, "config": cfg, "model_state_dict": model.state_dict()}, eval_ckpt)
            best_ckpt = eval_ckpt
            history: Dict[str, Any] = {}
            grad_info: Dict[str, Any] = {}
            cov_info = {"unique_pairs_ep1": 0, "total_pairs": 0, "coords_per_pair": 0}
        else:
            dataset = _get_dataset(pair_mode)
            dataset.set_epoch(1)
            uniq_p = (
                len(set((dataset.active_indices // dataset.coords_per_pair).tolist()))
                if dataset.active_indices is not None
                else len(dataset.directed_pairs)
            )
            cov_info = {
                "unique_pairs_ep1": int(uniq_p),
                "total_pairs": int(len(dataset.directed_pairs)),
                "coords_per_pair": int(dataset.coords_per_pair),
            }
            print(
                f"[{arm_name}] FM38 check: unique_pairs_ep1={cov_info['unique_pairs_ep1']}/{cov_info['total_pairs']}",
                flush=True,
            )

            logger = CrossConditionLogger(run_dir=run_dir, run_name=arm_name, config=cfg)
            trainer = CrossConditionTrainer(config=cfg, device=device, logger=logger, val_scans=val_scans)
            best_ckpt = trainer.train(dataset=dataset, epochs=arm_epochs)

            latest_ckpt = os.path.join(cfg.checkpoint_dir, "latest_cross_condition_jepa.pt")
            eval_ckpt = latest_ckpt if os.path.exists(latest_ckpt) else best_ckpt
            ckpt_data = torch.load(eval_ckpt, map_location=device, weights_only=False)
            trainer.model.load_state_dict(ckpt_data["model_state_dict"], strict=True)
            trainer.model.eval()
            model = trainer.model
            history = trainer.history
            grad_info = _check_projector_grads(model, dataset, device, cfg.mixed_precision)
            del trainer, ckpt_data

        extractor = CScanFeatureExtractor(
            model=model,
            device=device,
            batch_size=8192,
            use_amp=cfg.mixed_precision,
        )
        r2d_info = _check_r2d_invariance(model, extractor, sample_cscan)

        print(f"[{arm_name}] Extracting multi-readout & tokenizer subspaces across 81 scans...", flush=True)
        readouts = _extract_multi_readout_81_scans(
            model, cscans, device=device, use_amp=cfg.mixed_precision, batch_size=8192
        )
        tok_subspaces = _extract_tokenizer_subspaces_81_scans(
            model, cscans, device=device, use_amp=cfg.mixed_precision, batch_size=8192
        )

        suite_primary = run_standard_5task_suite(
            readouts["center_diff_r3"],
            metas,
            gt_masks,
            cad_configs,
            train_ids=splits["train"],
            val_ids=splits["val"],
            test_ids=splits["test"],
            bg_sigs_by_scan=bg_sigs,
            seed=args.seed,
            run_few_shot=True,
            skip_alignment=False,
            skip_domain_leakage=False,
        )

        readout_ablations: Dict[str, Any] = {}
        for ro_name in ("h_center", "mean"):
            readout_ablations[ro_name] = run_standard_5task_suite(
                readouts[ro_name],
                metas,
                gt_masks,
                cad_configs,
                train_ids=splits["train"],
                val_ids=splits["val"],
                test_ids=splits["test"],
                bg_sigs_by_scan=bg_sigs,
                seed=args.seed,
                run_few_shot=False,
                skip_alignment=True,
                skip_domain_leakage=True,
            )

        detrend_maps = _compute_detrend_hc_l2_smooth_maps(readouts["h_center"], splits["test"])
        detrend_summary = _eval_detrend_unsupervised(
            detrend_maps, readouts["h_center"], metas, gt_masks, cad_configs, splits["test"]
        )

        diag_a = _diagnose_rivet_v2_anatomy(
            readouts["center_diff_r3"],
            detrend_maps,
            metas,
            gt_masks,
            cad_configs,
            train_ids=splits["train"],
            test_ids=splits["test"],
            seed=args.seed,
        )
        diag_b = _diagnose_subspace_decomposition(
            tok_subspaces,
            readouts["h_center"],
            readouts["center_diff_r3"],
            metas,
            gt_masks,
            cad_configs,
            pretrain_ids=pretrain_files,
            train_ids=splits["train"],
            test_ids=splits["test"],
            seed=args.seed,
        )

        ep5 = _hist_at_epoch(history, min(5, arm_epochs)) if arm_epochs > 0 else {}
        ep_final = _hist_at_epoch(history, arm_epochs) if arm_epochs > 0 else {}
        arm_payload: Dict[str, Any] = {
            "pair_mode": pair_mode,
            "trained_epochs": arm_epochs,
            "dataset_coverage": cov_info,
            "overrides": overrides,
            "eval_checkpoint": eval_ckpt,
            "best_checkpoint": best_ckpt,
            "elapsed_sec": round(time.time() - t_arm, 2),
            "epoch5": ep5,
            "epoch_final": ep_final,
            "history": history,
            "grads": grad_info,
            "r2d": r2d_info,
            "suite_cross_specimen": suite_primary,
            "readout_ablations": readout_ablations,
            "detrend_hc_l2_smooth": detrend_summary,
            "diagnosis_a_rivet_v2": diag_a,
            "diagnosis_b_subspaces": diag_b,
        }
        arm_payload["verdict"] = _evaluate_gates(arm_payload)
        arm_results[arm_name] = arm_payload

        v = arm_payload["verdict"]
        print(
            f"[{arm_name}] Done in {arm_payload['elapsed_sec']}s | "
            f"LP ObjAP={v['lp_obj_ap']:.4f} DetrendObjAP={detrend_summary['object_ap']:.4f} "
            f"SizeR2={v['size_d_r2']:+.4f} SameFlawCos={v['same_flaw_cos']:.4f}",
            flush=True,
        )

        summary_partial = {
            "split_mode": "cross_specimen",
            "pretrain_scope": "source_only",
            "epochs": args.epochs,
            "grid_stride": args.grid_stride,
            "samples_per_epoch": args.samples_per_epoch,
            "batch_size": args.batch_size,
            "inv_weight": args.inv_weight,
            "seed": args.seed,
            "total_elapsed_sec": round(time.time() - t_all, 2),
            "counts": {
                "all": len(all_files),
                "pretrain": len(pretrain_files),
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "test": len(splits["test"]),
            },
            "arms": arm_results,
        }
        json_path.write_text(json.dumps(summary_partial, indent=2, default=str), encoding="utf-8")

        del readouts, tok_subspaces, detrend_maps, extractor, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_final = {
        "split_mode": "cross_specimen",
        "pretrain_scope": "source_only",
        "epochs": args.epochs,
        "grid_stride": args.grid_stride,
        "samples_per_epoch": args.samples_per_epoch,
        "batch_size": args.batch_size,
        "inv_weight": args.inv_weight,
        "seed": args.seed,
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "counts": {
            "all": len(all_files),
            "pretrain": len(pretrain_files),
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
        },
        "arms": arm_results,
    }
    json_path.write_text(json.dumps(summary_final, indent=2, default=str), encoding="utf-8")
    _write_step1_report(summary_final, md_path)
    print(f"\n[Step 1] All 4 arms & diagnostics finished in {summary_final['total_elapsed_sec']}s -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
