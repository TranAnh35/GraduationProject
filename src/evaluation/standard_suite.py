"""
Standardized 5-Task Downstream Evaluation Suite for Cross-Condition PECT-JEPA.

Implements the audited physics-consistent evaluation protocol:
  Task 1: Representation Geometry & Physical Invariance Probes
          (same-flaw cross-condition alignment/retrieval, specimen-disjoint domain leakage,
          and few-shot label efficiency).
  Task 2: Unsupervised Anomaly Detection (label-free per-scan trimmed Mahalanobis,
          Object AP, FROC, CNR, pixel AUROC/AP).
  Task 3: Object-Level Defect Detection, Localization & Lift-Off PSF FWHM Diagnostics
          (source-fitted frozen Linear Probe, val-calibrated operating threshold,
          Object AP, FROC, localization error, Diameter x Depth POD, PSF FWHM by liftoff).
  Task 4: Structural Clutter Rejection on Rivet_v2 (6 sound rivets vs 25 corroded rivets).
  Task 5: Physics-Consistent Multi-Task Flaw Sizing on Corrosion (Diameter, Depth, Volume)
          using fixed multi-ring radial descriptors (no GT diameter ROI leakage) for both
          Known-Location and End-to-End Detect-then-Size evaluation.

Deliberately excludes deprecated / confounded metrics (Otsu pixel IoU, 7-method neural UDA,
TTA-LP directional whitening, and Shannon entropy TTA).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data.split import extract_file_metadata
from .downstream_benchmarks import compute_unsup_mahalanobis_scores
from .metrics import (
    GroundTruthObject,
    ObjectCandidate,
    compute_cnr,
    compute_confidence_ranked_object_ap,
    compute_froc_curve,
    compute_size_success_curve,
    evaluate_hurdle_sizing,
    extract_objects_from_mask,
    match_objects_hungarian,
    parse_cad_objects,
)


DEFAULT_FROC_MILESTONES: Tuple[float, ...] = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
DEFAULT_MULTIRING_BANDS: Tuple[Tuple[float, float], ...] = (
    (0.0, 2.0),
    (2.0, 5.0),
    (5.0, 9.0),
    (9.0, 14.0),
)
CAD_TRAIN_JITTERS: Tuple[Tuple[int, int], ...] = (
    (0, 0), (3, 0), (-3, 0), (0, 3), (0, -3),
)


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def _safe_mean(vals: Iterable[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.mean(clean)) if clean else None


def _safe_std(vals: Iterable[Optional[float]]) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return float(np.std(clean)) if clean else None


def compute_detrend_l2_score_maps(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    scan_ids: Sequence[str],
    sigma_bg: float = 12.0,
    sigma_smooth: float = 1.5,
) -> Dict[str, np.ndarray]:
    """Computes label-free spatially detrended L2 anomaly score maps (0% GT leakage)."""
    out: Dict[str, np.ndarray] = {}
    for sid in scan_ids:
        if sid not in feature_maps_by_scan:
            continue
        hc = np.asarray(feature_maps_by_scan[sid], dtype=np.float32)
        hc_det = hc - ndi.gaussian_filter(hc, sigma=(sigma_bg, sigma_bg, 0.0), mode="reflect")
        det_l2 = np.linalg.norm(hc_det.astype(np.float64), axis=-1).astype(np.float32)
        out[sid] = (
            ndi.gaussian_filter(det_l2, sigma=sigma_smooth, mode="reflect").astype(np.float32)
            if sigma_smooth > 0
            else det_l2
        )
    return out


def _otsu_threshold_1d(values: np.ndarray, n_bins: int = 256) -> float:
    """Computes 1D Otsu threshold using pure NumPy (0% GT leakage)."""
    vals = np.asarray(values, dtype=np.float64).reshape(-1)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.5
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    if vmax - vmin < 1e-12:
        return float(np.median(vals))

    hist, bin_edges = np.histogram(vals, bins=int(n_bins), range=(vmin, vmax))
    hist = hist.astype(np.float64)
    total = float(np.sum(hist))
    if total <= 0.0:
        return float(np.median(vals))

    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w1 = np.cumsum(hist)
    w2 = total - w1
    m1_num = np.cumsum(hist * bin_centers)
    total_mean_num = m1_num[-1]
    m2_num = total_mean_num - m1_num

    valid = (w1[:-1] > 0.0) & (w2[:-1] > 0.0)
    if not np.any(valid):
        return float(np.median(vals))

    m1 = m1_num[:-1][valid] / w1[:-1][valid]
    m2 = m2_num[:-1][valid] / w2[:-1][valid]
    between = w1[:-1][valid] * w2[:-1][valid] * ((m1 - m2) ** 2)
    max_b = float(np.max(between))
    valid_centers = bin_centers[:-1][valid]
    return float(np.mean(valid_centers[between >= max_b - 1e-12]))


def parse_rivet_v2_clutter_objects(
    rivet_v2_config: Mapping[str, Any],
    scan_id: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Splits Rivet_v2 CAD features into 25 corroded rivets and 6 sound ('rivet only') rivets."""
    corroded: List[Dict[str, Any]] = []
    sound_rivets: List[Dict[str, Any]] = []
    for feat in rivet_v2_config.get("features", []):
        kind = str(feat.get("kind", "")).strip().lower()
        x = float(feat["x"])
        y = float(feat["y"])
        entry = {
            "id": str(feat.get("id", "")),
            "kind": kind,
            "x": x,
            "y": y,
            "corrosionX": float(feat["corrosionX"]) if feat.get("corrosionX") is not None else x,
            "corrosionY": float(feat["corrosionY"]) if feat.get("corrosionY") is not None else y,
            "diameter": float(feat["diameter"]) if feat.get("diameter") is not None else None,
            "depth": float(feat["depth"]) if feat.get("depth") is not None else None,
            "scan_id": scan_id,
        }
        if kind == "rivet only" or (entry["depth"] is None and "only" in kind):
            sound_rivets.append(entry)
        elif (entry["depth"] is not None and entry["depth"] > 0.0) or ("corrosion" in kind and "only" not in kind):
            corroded.append(entry)
    return corroded, sound_rivets


def parse_corrosion_multitask_objects(corr_config: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Extracts physical Corrosion defects with Diameter (mm), Depth (mm), and Volume (mm^3)."""
    objs: List[Dict[str, Any]] = []
    for feat in corr_config.get("features", []):
        if str(feat.get("kind", "corrosion")).strip().lower() != "corrosion":
            continue
        dia = float(feat.get("diameter") or 0.0)
        depth = float(feat.get("depth") or 0.0)
        vol = feat.get("volume")
        vol_val = float(vol) if vol is not None else float(math.pi * ((dia / 2.0) ** 2) * depth)
        if dia <= 0.0 or depth <= 0.0 or vol_val <= 0.0:
            continue
        objs.append({
            "id": f"Corrosion:cad:{int(feat['id']):04d}",
            "raw_id": int(feat["id"]),
            "x": float(feat["x"]),
            "y": float(feat["y"]),
            "diameter_mm": dia,
            "depth_mm": depth,
            "volume_mm3": vol_val,
        })
    return objs


def extract_unthresholded_candidates(
    score_map: np.ndarray,
    min_separation_px: int = 10,
    top_k: int = 50,
    smooth_sigma: float = 0.7,
    scan_id: Optional[str] = None,
    border_margin_px: int = 0,
) -> List[ObjectCandidate]:
    """Extracts unthresholded local-maxima candidates ranked descending by score.

    No threshold filter is applied here so Object AP and FROC are never confounded
    by candidate retention cutoffs. Optional `border_margin_px > 0` excludes
    reflection-padded edge artifacts uniformly across all models (0% GT leakage).
    """
    scores = np.asarray(score_map, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError(f"Expected 2D score_map, got shape {scores.shape}")
    if not np.isfinite(scores).all():
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

    smooth = ndi.gaussian_filter(scores, sigma=smooth_sigma) if smooth_sigma > 0 else scores
    if float(np.ptp(smooth)) < 1e-12:
        return []

    width = max(3, int(min_separation_px) // 2 * 2 + 1)
    is_max = smooth == ndi.maximum_filter(smooth, size=width, mode="nearest")
    rr, cc = np.where(is_max)
    if len(rr) == 0:
        return []

    m = int(max(0, border_margin_px))
    if m > 0:
        H, W = scores.shape
        keep = (rr >= m) & (rr < H - m) & (cc >= m) & (cc < W - m)
        rr = rr[keep]
        cc = cc[keep]
        if len(rr) == 0:
            return []

    vals = smooth[rr, cc]
    order = np.argsort(-vals, kind="stable")
    if top_k is not None and top_k > 0:
        order = order[: int(top_k)]

    rad = float(max(2.0, min_separation_px / 2.0))
    candidates: List[ObjectCandidate] = []
    for idx in order:
        r, c = int(rr[idx]), int(cc[idx])
        candidates.append(
            ObjectCandidate(
                x=float(c),
                y=float(r),
                score=float(vals[idx]),
                radius_px=rad,
                bbox=(max(0, int(r - rad)), max(0, int(c - rad)), int(r + rad + 1), int(c + rad + 1)),
                area_px=float(math.pi * (rad ** 2)),
                scan_id=scan_id,
            )
        )
    return candidates


def _gt_objects_for_scan(
    specimen: str,
    gt_mask: np.ndarray,
    cad_configs: Mapping[str, Mapping[str, Any]],
    scan_id: str,
) -> List[GroundTruthObject]:
    cfg = cad_configs.get(specimen)
    if cfg is not None:
        objs = parse_cad_objects(dict(cfg), scan_id=scan_id)
        if objs:
            return objs
    return extract_objects_from_mask(gt_mask, min_area_px=1, scan_id=scan_id)


def _mean_3x3_at_points(feature_map: np.ndarray, coords_xy: Sequence[Tuple[float, float]]) -> np.ndarray:
    H, W, D = feature_map.shape
    out = np.zeros((len(coords_xy), D), dtype=np.float64)
    for i, (x, y) in enumerate(coords_xy):
        cx, cy = int(round(x)), int(round(y))
        r0, r1 = max(0, cy - 1), min(H, cy + 2)
        c0, c1 = max(0, cx - 1), min(W, cx + 2)
        out[i] = np.mean(feature_map[r0:r1, c0:c1, :], axis=(0, 1), dtype=np.float64)
    return out


def _sound_anchor_coords(
    cad_cfg: Mapping[str, Any],
    grid_shape: Tuple[int, int] = (270, 270),
    min_dist_px: float = 25.0,
) -> List[Tuple[float, float]]:
    """Generates deterministic sound-metal anchor coordinates far from all CAD features."""
    flaws = [
        (float(f["x"]), float(f["y"]))
        for f in cad_cfg.get("features", [])
        if f.get("x") is not None and f.get("y") is not None
    ]
    anchors: List[Tuple[float, float]] = []
    for y in range(20, grid_shape[0] - 19, 30):
        for x in range(20, grid_shape[1] - 19, 30):
            if all(math.hypot(x - fx, y - fy) >= min_dist_px for fx, fy in flaws):
                anchors.append((float(x), float(y)))
            if len(anchors) >= 25:
                return anchors
    return anchors


# ==============================================================================
# Task 1: Representation Geometry & Physical Invariance Probes
# ==============================================================================

def eval_same_flaw_cross_condition_alignment(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    cad_configs: Mapping[str, Mapping[str, Any]],
    specimen: str = "Corrosion",
    ref_conditions: Tuple[str, str, str] = ("Hall_Pot_Core", "Square", "z1"),
) -> Dict[str, Any]:
    """Measures paired alignment & Top-1/Top-5 retrieval of identical CAD flaws across conditions."""
    cfg = cad_configs.get(specimen)
    if cfg is None:
        return {"status": "NA", "reason": f"missing_cad_config_{specimen}"}
    flaws = parse_cad_objects(dict(cfg), scan_id=specimen)
    if len(flaws) < 2:
        return {"status": "NA", "reason": "insufficient_cad_flaws"}

    flaw_xy = [(f.x, f.y) for f in flaws]
    sound_xy = _sound_anchor_coords(cfg)

    spec_scans = [
        sid for sid, m in meta_by_scan.items()
        if sid in feature_maps_by_scan and m.get("specimen") == specimen
    ]
    if len(spec_scans) < 2:
        return {"status": "NA", "reason": "insufficient_specimen_scans"}

    # Pick reference scan (prefer ref_conditions if available)
    ref_sid = None
    for sid in sorted(spec_scans):
        m = meta_by_scan[sid]
        if (m.get("sensor"), m.get("waveform"), m.get("liftoff")) == ref_conditions:
            ref_sid = sid
            break
    if ref_sid is None:
        ref_sid = sorted(spec_scans)[0]

    ref_meta = meta_by_scan[ref_sid]
    ref_map = feature_maps_by_scan[ref_sid]
    ref_flaw_raw = _mean_3x3_at_points(ref_map, flaw_xy)
    ref_snd_raw = _mean_3x3_at_points(ref_map, sound_xy) if sound_xy else np.zeros((1, ref_map.shape[-1]))
    ref_bg_mu = np.mean(ref_snd_raw, axis=0, keepdims=True)
    ref_flaw_cent = ref_flaw_raw - ref_bg_mu

    def _norm_rows(arr: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(n, 1e-12)

    ref_raw_u = _norm_rows(ref_flaw_raw)
    ref_cent_u = _norm_rows(ref_flaw_cent)

    pair_rows: List[Dict[str, Any]] = []
    for tgt_sid in sorted(spec_scans):
        if tgt_sid == ref_sid:
            continue
        tgt_meta = meta_by_scan[tgt_sid]
        tgt_map = feature_maps_by_scan[tgt_sid]
        tgt_flaw_raw = _mean_3x3_at_points(tgt_map, flaw_xy)
        tgt_snd_raw = _mean_3x3_at_points(tgt_map, sound_xy) if sound_xy else np.zeros((1, tgt_map.shape[-1]))
        tgt_bg_mu = np.mean(tgt_snd_raw, axis=0, keepdims=True)
        tgt_flaw_cent = tgt_flaw_raw - tgt_bg_mu
        tgt_snd_cent = tgt_snd_raw - tgt_bg_mu

        tgt_raw_u = _norm_rows(tgt_flaw_raw)
        tgt_cent_u = _norm_rows(tgt_flaw_cent)
        tgt_snd_cent_u = _norm_rows(tgt_snd_cent)

        raw_cos_mat = ref_raw_u @ tgt_raw_u.T
        cent_cos_mat = ref_cent_u @ tgt_cent_u.T
        flaw_to_snd_cos = ref_cent_u @ tgt_snd_cent_u.T

        raw_diag = float(np.mean(np.diag(raw_cos_mat)))
        cent_diag = float(np.mean(np.diag(cent_cos_mat)))
        margin = float(cent_diag - np.mean(flaw_to_snd_cos))

        # Top-1 and Top-5 retrieval over the N CAD flaws
        ranks = np.argsort(-cent_cos_mat, axis=1)
        n_flaws = len(flaws)
        top1 = float(np.mean([ranks[i, 0] == i for i in range(n_flaws)]))
        top5 = float(np.mean([i in ranks[i, :min(5, n_flaws)] for i in range(n_flaws)]))

        diff_sensor = tgt_meta["sensor"] != ref_meta["sensor"]
        diff_wave = tgt_meta["waveform"] != ref_meta["waveform"]
        diff_lift = tgt_meta["liftoff"] != ref_meta["liftoff"]
        n_diffs = int(diff_sensor) + int(diff_wave) + int(diff_lift)
        if n_diffs == 1 and diff_sensor:
            shift_axis = "cross_sensor"
        elif n_diffs == 1 and diff_wave:
            shift_axis = "cross_waveform"
        elif n_diffs == 1 and diff_lift:
            shift_axis = "cross_liftoff"
        else:
            shift_axis = "compound"

        pair_rows.append({
            "ref_scan": ref_sid,
            "tgt_scan": tgt_sid,
            "shift_axis": shift_axis,
            "tgt_sensor": tgt_meta["sensor"],
            "tgt_waveform": tgt_meta["waveform"],
            "tgt_liftoff": tgt_meta["liftoff"],
            "raw_paired_cosine": round(raw_diag, 4),
            "centered_paired_cosine": round(cent_diag, 4),
            "flaw_vs_sound_margin": round(margin, 4),
            "top1_retrieval": round(top1, 4),
            "top5_retrieval": round(top5, 4),
        })

    by_axis: Dict[str, Dict[str, Optional[float]]] = {}
    for axis in ("cross_sensor", "cross_waveform", "cross_liftoff", "compound", "overall"):
        sub = pair_rows if axis == "overall" else [r for r in pair_rows if r["shift_axis"] == axis]
        if sub:
            by_axis[axis] = {
                "n_pairs": len(sub),
                "raw_paired_cosine": round(float(np.mean([r["raw_paired_cosine"] for r in sub])), 4),
                "centered_paired_cosine": round(float(np.mean([r["centered_paired_cosine"] for r in sub])), 4),
                "flaw_vs_sound_margin": round(float(np.mean([r["flaw_vs_sound_margin"] for r in sub])), 4),
                "top1_retrieval": round(float(np.mean([r["top1_retrieval"] for r in sub])), 4),
                "top5_retrieval": round(float(np.mean([r["top5_retrieval"] for r in sub])), 4),
            }
    return {
        "status": "PASS",
        "specimen": specimen,
        "ref_scan": ref_sid,
        "ref_condition": dict(ref_meta),
        "by_axis": by_axis,
        "per_pair": pair_rows,
    }


def eval_domain_leakage_vs_flaw_probe(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    samples_per_scan: int = 120,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluates specimen-disjoint domain leakage (sensor/waveform/liftoff) on sound pixels
    alongside cross-condition binary flaw separability (AUROC/AP).
    """
    rng = np.random.RandomState(seed)
    X_dom: List[np.ndarray] = []
    meta_dom: List[Mapping[str, str]] = []
    spec_groups: List[str] = []

    for sid in sorted(feature_maps_by_scan):
        meta = meta_by_scan.get(sid)
        if not meta:
            continue
        sp = meta["specimen"]
        gt = gt_masks.get(sp)
        if gt is None:
            continue
        flat_gt = gt.reshape(-1)
        snd_idx = np.where(flat_gt == 0)[0]
        if len(snd_idx) == 0:
            continue
        take = min(samples_per_scan, len(snd_idx))
        chosen = rng.choice(snd_idx, size=take, replace=False)
        flat_z = feature_maps_by_scan[sid].reshape(-1, feature_maps_by_scan[sid].shape[-1])
        X_dom.append(flat_z[chosen].astype(np.float64))
        meta_dom.extend([meta] * take)
        spec_groups.extend([sp] * take)

    leakage: Dict[str, Optional[float]] = {}
    if X_dom and len(set(spec_groups)) >= 2:
        X_all = np.concatenate(X_dom, axis=0)
        groups = np.asarray(spec_groups)
        unique_specs = sorted(set(spec_groups))
        for factor in ("sensor", "waveform", "liftoff"):
            y_fac = np.asarray([m[factor] for m in meta_dom])
            if len(np.unique(y_fac)) < 2:
                leakage[f"{factor}_balanced_acc"] = None
                continue
            preds = np.empty_like(y_fac)
            valid_mask = np.zeros(len(y_fac), dtype=bool)
            for held_sp in unique_specs:
                te_mask = groups == held_sp
                tr_mask = ~te_mask
                if len(np.unique(y_fac[tr_mask])) < 2 or not np.any(te_mask):
                    continue
                pipe = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=1.0, max_iter=150, tol=1e-2, class_weight="balanced", random_state=seed),
                )
                pipe.fit(X_all[tr_mask], y_fac[tr_mask])
                preds[te_mask] = pipe.predict(X_all[te_mask])
                valid_mask[te_mask] = True
            leakage[f"{factor}_balanced_acc"] = (
                round(float(balanced_accuracy_score(y_fac[valid_mask], preds[valid_mask])), 4)
                if np.any(valid_mask) else None
            )
    else:
        leakage = {"sensor_balanced_acc": None, "waveform_balanced_acc": None, "liftoff_balanced_acc": None}

    # Flaw separability using train_ids -> test_ids
    flaw_probe = _fit_and_score_linear_probe(
        feature_maps_by_scan, meta_by_scan, gt_masks, train_ids, test_ids, seed=seed,
    )
    return {
        "status": "PASS",
        "domain_leakage_loso_specimen": leakage,
        "flaw_separability_test": {
            "pixel_auroc_mean": flaw_probe["pixel_auroc_mean"],
            "pixel_ap_mean": flaw_probe["pixel_ap_mean"],
            "n_test_scans": flaw_probe["n_test_scans"],
        },
    }


def _sample_train_pool(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    scan_ids: Sequence[str],
    seed: int,
    max_neg_ratio: int = 4,
    min_neg_per_scan: int = 2500,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for sid in sorted(scan_ids):
        if sid not in feature_maps_by_scan or sid not in meta_by_scan:
            continue
        sp = meta_by_scan[sid]["specimen"]
        gt = gt_masks.get(sp)
        if gt is None:
            continue
        flat_z = feature_maps_by_scan[sid].reshape(-1, feature_maps_by_scan[sid].shape[-1])
        flat_y = gt.reshape(-1)
        pos_idx = np.where(flat_y == 1)[0]
        neg_idx = np.where(flat_y == 0)[0]
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            continue
        n_neg = min(len(neg_idx), max(len(pos_idx) * max_neg_ratio, min_neg_per_scan))
        sub_neg = rng.choice(neg_idx, size=n_neg, replace=False)
        sel = np.concatenate([pos_idx, sub_neg])
        xs.append(flat_z[sel].astype(np.float64))
        ys.append(flat_y[sel].astype(np.int64))
    if not xs:
        raise ValueError("No valid labeled pixels found in training scan IDs.")
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def _fit_and_score_linear_probe(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    train_ids: Sequence[str],
    eval_ids: Sequence[str],
    seed: int = 42,
) -> Dict[str, Any]:
    X_tr, y_tr = _sample_train_pool(feature_maps_by_scan, meta_by_scan, gt_masks, train_ids, seed=seed)
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=250, tol=1e-2, class_weight="balanced", random_state=seed, solver="lbfgs"),
    )
    pipe.fit(X_tr, y_tr)

    aucs: List[float] = []
    aps: List[float] = []
    prob_maps: Dict[str, np.ndarray] = {}
    for sid in eval_ids:
        if sid not in feature_maps_by_scan or sid not in meta_by_scan:
            continue
        sp = meta_by_scan[sid]["specimen"]
        gt = gt_masks.get(sp)
        if gt is None:
            continue
        z = feature_maps_by_scan[sid]
        H, W, D = z.shape
        probs = pipe.predict_proba(z.reshape(-1, D).astype(np.float64))[:, 1].reshape(H, W).astype(np.float32)
        prob_maps[sid] = probs

        flat_y = gt.reshape(-1)
        valid = (flat_y == 0) | (flat_y == 1)
        yv = flat_y[valid].astype(int)
        pv = probs.reshape(-1)[valid]
        if len(np.unique(yv)) >= 2:
            aucs.append(float(roc_auc_score(yv, pv)))
            aps.append(float(average_precision_score(yv, pv)))

    return {
        "pipeline": pipe,
        "prob_maps": prob_maps,
        "pixel_auroc_mean": round(float(np.mean(aucs)), 4) if aucs else None,
        "pixel_ap_mean": round(float(np.mean(aps)), 4) if aps else None,
        "n_test_scans": len(aucs),
    }


def eval_few_shot_label_efficiency(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    cad_configs: Mapping[str, Mapping[str, Any]],
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    shot_counts: Sequence[int] = (1, 3, 6),
    seeds: Sequence[int] = (42, 43, 44),
    border_margin_px: int = 0,
) -> Dict[str, Any]:
    """Evaluates frozen Linear Probe sample efficiency using k source scans."""
    valid_train = [sid for sid in sorted(train_ids) if sid in feature_maps_by_scan and sid in meta_by_scan]
    by_spec: Dict[str, List[str]] = {}
    for sid in valid_train:
        by_spec.setdefault(meta_by_scan[sid]["specimen"], []).append(sid)

    gt_objs_by_scan: Dict[str, List[GroundTruthObject]] = {}
    for sid in test_ids:
        if sid in meta_by_scan and meta_by_scan[sid]["specimen"] in gt_masks:
            sp = meta_by_scan[sid]["specimen"]
            gt_objs_by_scan[sid] = _gt_objects_for_scan(sp, gt_masks[sp], cad_configs, sid)

    results_by_shot: Dict[str, Any] = {}
    for k in shot_counts:
        if k > len(valid_train):
            continue
        seed_rows: List[Dict[str, Any]] = []
        for s in seeds:
            rng = np.random.RandomState(s + int(k) * 100)
            chosen: List[str] = []
            specs = sorted(by_spec)
            if k >= len(specs):
                per_spec = k // len(specs)
                rem = k % len(specs)
                for idx, sp in enumerate(specs):
                    pool = sorted(by_spec[sp])
                    n_take = min(len(pool), per_spec + (1 if idx < rem else 0))
                    chosen.extend(rng.choice(pool, size=n_take, replace=False).tolist())
            else:
                chosen = rng.choice(valid_train, size=k, replace=False).tolist()

            scored = _fit_and_score_linear_probe(
                feature_maps_by_scan, meta_by_scan, gt_masks, chosen, test_ids, seed=s,
            )
            cands = {
                sid: extract_unthresholded_candidates(
                    pmap, min_separation_px=10, top_k=50, scan_id=sid, border_margin_px=border_margin_px,
                )
                for sid, pmap in scored["prob_maps"].items()
            }
            obj_ap = compute_confidence_ranked_object_ap(
                cands, {sid: gt_objs_by_scan[sid] for sid in cands if sid in gt_objs_by_scan},
                tolerance_distance=15.0,
            )["object_ap"]
            froc = compute_froc_curve(
                cands, {sid: gt_objs_by_scan[sid] for sid in cands if sid in gt_objs_by_scan},
                milestones=DEFAULT_FROC_MILESTONES, tolerance_distance=15.0, n_thresholds=25,
            ).mean_froc_score
            seed_rows.append({
                "seed": s,
                "train_scans": chosen,
                "pixel_auroc": scored["pixel_auroc_mean"],
                "pixel_ap": scored["pixel_ap_mean"],
                "object_ap": obj_ap,
                "mean_froc": froc,
            })

        results_by_shot[str(k)] = {
            "k_scans": k,
            "pixel_auroc_mean": round(float(np.mean([r["pixel_auroc"] for r in seed_rows])), 4),
            "pixel_ap_mean": round(float(np.mean([r["pixel_ap"] for r in seed_rows])), 4),
            "object_ap_mean": round(float(np.mean([r["object_ap"] for r in seed_rows])), 4),
            "mean_froc_mean": round(float(np.mean([r["mean_froc"] for r in seed_rows])), 4),
            "seeds": seed_rows,
        }
    return {"status": "PASS", "by_shot": results_by_shot}


# ==============================================================================
# Task 2: Unsupervised Anomaly Detection (Label-Free Mahalanobis)
# ==============================================================================

def eval_unsupervised_mahalanobis_task(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    cad_configs: Mapping[str, Mapping[str, Any]],
    scan_ids: Sequence[str],
    keep_q: float = 0.75,
    eps: float = 1e-2,
    min_separation_px: int = 10,
    precomputed_score_maps: Optional[Mapping[str, np.ndarray]] = None,
    border_margin_px: int = 0,
) -> Dict[str, Any]:
    """Label-free per-scan trimmed Mahalanobis AD with Object AP, FROC, CNR, Pixel AUROC/AP."""
    score_maps: Dict[str, np.ndarray] = {}
    cands_by_scan: Dict[str, List[ObjectCandidate]] = {}
    gt_objs_by_scan: Dict[str, List[GroundTruthObject]] = {}
    per_scan: List[Dict[str, Any]] = []

    for sid in scan_ids:
        if sid not in feature_maps_by_scan or sid not in meta_by_scan:
            continue
        meta = meta_by_scan[sid]
        sp = meta["specimen"]
        gt = gt_masks.get(sp)
        if gt is None:
            continue

        if precomputed_score_maps is not None and sid in precomputed_score_maps:
            maha_map = precomputed_score_maps[sid]
        else:
            z = feature_maps_by_scan[sid]
            maha_map = compute_unsup_mahalanobis_scores(z, keep_q=keep_q, eps=eps).astype(np.float32)
        score_maps[sid] = maha_map
        cands_by_scan[sid] = extract_unthresholded_candidates(
            maha_map,
            min_separation_px=min_separation_px,
            top_k=50,
            scan_id=sid,
            border_margin_px=border_margin_px,
        )
        gt_objs_by_scan[sid] = _gt_objects_for_scan(sp, gt, cad_configs, sid)

        flat_y = gt.reshape(-1)
        valid = (flat_y == 0) | (flat_y == 1)
        yv = flat_y[valid].astype(int)
        sv = maha_map.reshape(-1)[valid]
        auc = float(roc_auc_score(yv, sv)) if len(np.unique(yv)) >= 2 else None
        ap = float(average_precision_score(yv, sv)) if len(np.unique(yv)) >= 2 else None
        cnr = compute_cnr(maha_map, gt)
        per_scan.append({
            "scan_id": sid,
            **{k: meta[k] for k in ("sensor", "waveform", "liftoff", "specimen")},
            "pixel_auroc": round(auc, 4) if auc is not None else None,
            "pixel_ap": round(ap, 4) if ap is not None else None,
            "cnr": round(cnr, 4) if cnr is not None else None,
        })

    if not per_scan:
        return {"status": "NA", "reason": "no_valid_scans"}

    obj_ap_res = compute_confidence_ranked_object_ap(
        cands_by_scan, gt_objs_by_scan, tolerance_distance=15.0,
    )
    froc_res = compute_froc_curve(
        cands_by_scan, gt_objs_by_scan, milestones=DEFAULT_FROC_MILESTONES,
        tolerance_distance=15.0, n_thresholds=40,
    )

    return {
        "status": "PASS",
        "n_scans": len(per_scan),
        "pixel_auroc_mean": round(_safe_mean(r["pixel_auroc"] for r in per_scan) or 0.0, 4),
        "pixel_ap_mean": round(_safe_mean(r["pixel_ap"] for r in per_scan) or 0.0, 4),
        "cnr_mean": round(_safe_mean(r["cnr"] for r in per_scan) or 0.0, 4),
        "object_ap": obj_ap_res["object_ap"],
        "mean_froc": froc_res.mean_froc_score,
        "froc_sensitivities": froc_res.sensitivities,
        "by_axis": _aggregate_scan_rows_by_axis(per_scan, ("pixel_auroc", "pixel_ap", "cnr")),
        "per_scan": per_scan,
        "score_maps": score_maps,
        "candidates_by_scan": cands_by_scan,
    }


# ==============================================================================
# Task 3: Object-Level Defect Detection, Localization & Lift-Off PSF FWHM
# ==============================================================================

def measure_psf_fwhm(
    score_map: np.ndarray,
    gt_objects: Sequence[GroundTruthObject],
    max_radius_px: int = 15,
) -> Optional[float]:
    """Estimates mean defect response FWHM radius (px) around GT centers."""
    H, W = score_map.shape
    rr, cc = np.mgrid[0:H, 0:W]
    radii: List[float] = []
    for obj in gt_objects:
        r0 = max(0, int(round(obj.y)) - max_radius_px)
        r1 = min(H, int(round(obj.y)) + max_radius_px + 1)
        c0 = max(0, int(round(obj.x)) - max_radius_px)
        c1 = min(W, int(round(obj.x)) + max_radius_px + 1)
        if r1 <= r0 or c1 <= c0:
            continue
        dist = np.hypot(rr[r0:r1, c0:c1] - obj.y, cc[r0:r1, c0:c1] - obj.x)
        sub = score_map[r0:r1, c0:c1]
        ring_vals = np.zeros(max_radius_px + 1, dtype=np.float64)
        for rad in range(max_radius_px + 1):
            mask = (dist >= rad - 0.5) & (dist < rad + 0.5)
            ring_vals[rad] = float(np.mean(sub[mask])) if np.any(mask) else ring_vals[max(0, rad - 1)]
        bg = float(np.mean(ring_vals[max(1, max_radius_px - 2):]))
        peak = float(np.max(ring_vals[:3]))
        if peak <= bg + 1e-8:
            continue
        half = bg + 0.5 * (peak - bg)
        fwhm_r = float(max_radius_px)
        for rad in range(1, max_radius_px + 1):
            if ring_vals[rad] <= half:
                prev_v = ring_vals[rad - 1]
                cur_v = ring_vals[rad]
                frac = (prev_v - half) / max(prev_v - cur_v, 1e-12)
                fwhm_r = float((rad - 1) + np.clip(frac, 0.0, 1.0))
                break
        radii.append(fwhm_r)
    return round(float(np.mean(radii)), 4) if radii else None


def _calibrate_val_threshold(
    val_cands: Mapping[str, Sequence[ObjectCandidate]],
    val_gts: Mapping[str, Sequence[GroundTruthObject]],
    target_fp_per_scan: float = 1.0,
) -> Dict[str, Any]:
    """Selects operating threshold strictly on validation scans (highest sens <= target FP/scan or max object F1)."""
    all_scores = sorted({c.score for cands in val_cands.values() for c in cands}, reverse=True)
    if not all_scores or not val_gts:
        return {"threshold": 0.5, "val_fp_per_scan": 0.0, "val_recall": 0.0, "val_object_f1": 0.0}

    grid = np.percentile(all_scores, np.linspace(5.0, 99.5, 40))
    n_val = len(val_gts)
    total_gt = sum(len(g) for g in val_gts.values())
    best_f1 = -1.0
    best_row = {"threshold": 0.5, "val_fp_per_scan": 0.0, "val_recall": 0.0, "val_object_f1": 0.0}
    best_under_fp_rec = -1.0
    best_under_fp_row: Optional[Dict[str, Any]] = None

    for th in np.unique(grid):
        tp, fp = 0, 0
        for sid, gts in val_gts.items():
            active = [c for c in val_cands.get(sid, []) if c.score >= th]
            m = match_objects_hungarian(active, gts, tolerance_distance=15.0)
            tp += m.tp
            fp += m.fp
        rec = tp / max(total_gt, 1)
        prec = tp / max(tp + fp, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fp_rate = fp / max(n_val, 1)
        row = {
            "threshold": round(float(th), 6),
            "val_fp_per_scan": round(float(fp_rate), 4),
            "val_recall": round(float(rec), 4),
            "val_object_f1": round(float(f1), 4),
        }
        if fp_rate <= target_fp_per_scan and rec > best_under_fp_rec:
            best_under_fp_rec = rec
            best_under_fp_row = row
        if f1 > best_f1:
            best_f1 = f1
            best_row = row

    return best_under_fp_row if best_under_fp_row is not None and best_under_fp_rec > 0 else best_row


def eval_object_detection_task(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    cad_configs: Mapping[str, Mapping[str, Any]],
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    test_ids: Sequence[str],
    seed: int = 42,
    min_separation_px: int = 10,
    border_margin_px: int = 0,
) -> Dict[str, Any]:
    """Fits source Linear Probe, calibrates threshold on val, evaluates Object AP / FROC / POD / PSF FWHM."""
    eval_all = list(dict.fromkeys([*val_ids, *test_ids]))
    scored = _fit_and_score_linear_probe(
        feature_maps_by_scan, meta_by_scan, gt_masks, train_ids, eval_all, seed=seed,
    )
    prob_maps = scored["prob_maps"]

    cands_all: Dict[str, List[ObjectCandidate]] = {}
    gts_all: Dict[str, List[GroundTruthObject]] = {}
    for sid, pmap in prob_maps.items():
        sp = meta_by_scan[sid]["specimen"]
        cands_all[sid] = extract_unthresholded_candidates(
            pmap,
            min_separation_px=min_separation_px,
            top_k=50,
            scan_id=sid,
            border_margin_px=border_margin_px,
        )
        gts_all[sid] = _gt_objects_for_scan(sp, gt_masks[sp], cad_configs, sid)

    val_cands = {sid: cands_all[sid] for sid in val_ids if sid in cands_all}
    val_gts = {sid: gts_all[sid] for sid in val_ids if sid in gts_all}
    cal = _calibrate_val_threshold(val_cands, val_gts, target_fp_per_scan=1.0)
    op_th = float(cal["threshold"])

    test_cands = {sid: cands_all[sid] for sid in test_ids if sid in cands_all}
    test_gts = {sid: gts_all[sid] for sid in test_ids if sid in gts_all}
    if not test_cands:
        return {"status": "NA", "reason": "no_test_scans"}

    obj_ap_res = compute_confidence_ranked_object_ap(test_cands, test_gts, tolerance_distance=15.0)
    froc_res = compute_froc_curve(
        test_cands, test_gts, milestones=DEFAULT_FROC_MILESTONES,
        tolerance_distance=15.0, n_thresholds=40,
    )

    per_scan: List[Dict[str, Any]] = []
    corrosion_cell_hits: Dict[str, List[int]] = {}
    for sid in sorted(test_cands):
        meta = meta_by_scan[sid]
        pmap = prob_maps[sid]
        gt = gt_masks[meta["specimen"]]
        active = [c for c in test_cands[sid] if c.score >= op_th]
        m = match_objects_hungarian(active, test_gts[sid], tolerance_distance=15.0)
        otsu_th = _otsu_threshold_1d(pmap)
        active_otsu = [c for c in test_cands[sid] if c.score >= otsu_th]
        m_otsu = match_objects_hungarian(active_otsu, test_gts[sid], tolerance_distance=15.0)
        fwhm_r = measure_psf_fwhm(pmap, test_gts[sid])
        cnr = compute_cnr(pmap, gt)

        flat_y = gt.reshape(-1)
        valid = (flat_y == 0) | (flat_y == 1)
        yv = flat_y[valid].astype(int)
        pv = pmap.reshape(-1)[valid]
        auc = float(roc_auc_score(yv, pv)) if len(np.unique(yv)) >= 2 else None
        ap = float(average_precision_score(yv, pv)) if len(np.unique(yv)) >= 2 else None

        per_scan.append({
            "scan_id": sid,
            **{k: meta[k] for k in ("sensor", "waveform", "liftoff", "specimen")},
            "pixel_auroc": round(auc, 4) if auc is not None else None,
            "pixel_ap": round(ap, 4) if ap is not None else None,
            "cnr": round(cnr, 4) if cnr is not None else None,
            "object_recall": m.recall,
            "object_precision": m.precision,
            "object_f1": m.f1,
            "false_alarms": m.fp,
            "mean_loc_err_px": m.mean_localization_error,
            "otsu_threshold": round(float(otsu_th), 6),
            "otsu_object_recall": m_otsu.recall,
            "otsu_object_precision": m_otsu.precision,
            "otsu_object_f1": m_otsu.f1,
            "otsu_false_alarms": m_otsu.fp,
            "otsu_mean_loc_err_px": m_otsu.mean_localization_error,
            "psf_fwhm_radius_px": fwhm_r,
        })

        if meta["specimen"] == "Corrosion":
            matched_gt_set = set(m.matched_gt_indices)
            for idx_gt, gt_obj in enumerate(test_gts[sid]):
                if gt_obj.diameter_mm is not None and gt_obj.depth is not None:
                    key = f"D{gt_obj.diameter_mm:g}_d{gt_obj.depth:g}"
                    corrosion_cell_hits.setdefault(key, []).append(1 if idx_gt in matched_gt_set else 0)

    pod_by_size_depth = {
        k: round(float(np.mean(v)), 4) for k, v in sorted(corrosion_cell_hits.items())
    }

    return {
        "status": "PASS",
        "n_test_scans": len(per_scan),
        "val_calibration": cal,
        "pixel_auroc_mean": round(_safe_mean(r["pixel_auroc"] for r in per_scan) or 0.0, 4),
        "pixel_ap_mean": round(_safe_mean(r["pixel_ap"] for r in per_scan) or 0.0, 4),
        "cnr_mean": round(_safe_mean(r["cnr"] for r in per_scan) or 0.0, 4),
        "object_ap": obj_ap_res["object_ap"],
        "mean_froc": froc_res.mean_froc_score,
        "froc_sensitivities": froc_res.sensitivities,
        "operating_pod": round(_safe_mean(r["object_recall"] for r in per_scan) or 0.0, 4),
        "operating_fp_per_scan": round(_safe_mean(r["false_alarms"] for r in per_scan) or 0.0, 4),
        "mean_loc_err_px": round(_safe_mean(r["mean_loc_err_px"] for r in per_scan) or 0.0, 4),
        "operating_pod_otsu": round(_safe_mean(r["otsu_object_recall"] for r in per_scan) or 0.0, 4),
        "operating_fp_per_scan_otsu": round(_safe_mean(r["otsu_false_alarms"] for r in per_scan) or 0.0, 4),
        "operating_f1_otsu": round(_safe_mean(r["otsu_object_f1"] for r in per_scan) or 0.0, 4),
        "mean_loc_err_px_otsu": round(_safe_mean(r["otsu_mean_loc_err_px"] for r in per_scan) or 0.0, 4),
        "psf_fwhm_by_liftoff": {
            z: round(_safe_mean(r["psf_fwhm_radius_px"] for r in per_scan if r["liftoff"] == z) or 0.0, 4)
            for z in ("z1", "z2", "z3")
            if any(r["liftoff"] == z for r in per_scan)
        },
        "pod_corrosion_diam_depth": pod_by_size_depth,
        "by_axis": _aggregate_scan_rows_by_axis(
            per_scan, ("pixel_auroc", "pixel_ap", "object_recall", "false_alarms", "psf_fwhm_radius_px")
        ),
        "per_scan": per_scan,
        "prob_maps": prob_maps,
        "candidates_by_scan": cands_all,
    }


# ==============================================================================
# Task 4: Structural Clutter Rejection (Rivet_v2: 6 Sound vs 25 Corroded)
# ==============================================================================

def eval_rivet_clutter_rejection(
    score_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    rivet_v2_config: Mapping[str, Any],
    scan_ids: Sequence[str],
    roi_radius: int = 6,
) -> Dict[str, Any]:
    """Evaluates discrimination between the 25 corroded rivets and 6 sound rivets on Rivet_v2."""
    corroded, sound_rivets = parse_rivet_v2_clutter_objects(rivet_v2_config)
    if not corroded or not sound_rivets:
        return {"status": "NA", "reason": "missing_sound_or_corroded_rivets"}

    all_objs = [(obj, 1) for obj in corroded] + [(obj, 0) for obj in sound_rivets]
    per_scan: List[Dict[str, Any]] = []
    pooled_scores: List[float] = []
    pooled_labels: List[int] = []

    for sid in sorted(scan_ids):
        if sid not in score_maps_by_scan:
            continue
        meta = meta_by_scan.get(sid, {})
        if meta.get("specimen") != "Rivet_v2":
            continue
        smap = score_maps_by_scan[sid]
        H, W = smap.shape
        rr, cc = np.mgrid[0:H, 0:W]

        scan_scores: List[float] = []
        scan_labels: List[int] = []
        for obj, lbl in all_objs:
            cx, cy = obj["x"], obj["y"]
            r0, r1 = max(0, int(round(cy)) - roi_radius), min(H, int(round(cy)) + roi_radius + 1)
            c0, c1 = max(0, int(round(cx)) - roi_radius), min(W, int(round(cx)) + roi_radius + 1)
            dist = np.hypot(rr[r0:r1, c0:c1] - cy, cc[r0:r1, c0:c1] - cx)
            roi = smap[r0:r1, c0:c1][dist <= roi_radius]
            val = float(np.max(roi)) if roi.size else float(smap[int(round(cy)), int(round(cx))])
            scan_scores.append(val)
            scan_labels.append(lbl)

        y_arr = np.asarray(scan_labels, dtype=int)
        s_arr = np.asarray(scan_scores, dtype=np.float64)
        auroc = float(roc_auc_score(y_arr, s_arr))
        ap = float(average_precision_score(y_arr, s_arr))

        pos_s = np.sort(s_arr[y_arr == 1])[::-1]
        neg_s = s_arr[y_arr == 0]
        # Threshold achieving >= 80% / 90% corroded-rivet recall
        th80 = float(pos_s[max(0, int(math.ceil(0.8 * len(pos_s))) - 1)])
        th90 = float(pos_s[max(0, int(math.ceil(0.9 * len(pos_s))) - 1)])
        far80 = float(np.mean(neg_s >= th80))
        far90 = float(np.mean(neg_s >= th90))

        per_scan.append({
            "scan_id": sid,
            **{k: meta.get(k, "") for k in ("sensor", "waveform", "liftoff")},
            "rivet_auroc": round(auroc, 4),
            "rivet_ap": round(ap, 4),
            "sound_rivet_far_at_pod80": round(far80, 4),
            "sound_rivet_far_at_pod90": round(far90, 4),
        })
        pooled_scores.extend(scan_scores)
        pooled_labels.extend(scan_labels)

    if not per_scan:
        return {"status": "NA", "reason": "no_rivet_v2_scans"}

    return {
        "status": "PASS",
        "n_scans": len(per_scan),
        "n_corroded_per_scan": len(corroded),
        "n_sound_rivets_per_scan": len(sound_rivets),
        "rivet_auroc_mean": round(_safe_mean(r["rivet_auroc"] for r in per_scan) or 0.0, 4),
        "rivet_ap_mean": round(_safe_mean(r["rivet_ap"] for r in per_scan) or 0.0, 4),
        "sound_rivet_far_at_pod80_mean": round(_safe_mean(r["sound_rivet_far_at_pod80"] for r in per_scan) or 0.0, 4),
        "sound_rivet_far_at_pod90_mean": round(_safe_mean(r["sound_rivet_far_at_pod90"] for r in per_scan) or 0.0, 4),
        "pooled_rivet_auroc": round(float(roc_auc_score(pooled_labels, pooled_scores)), 4),
        "per_scan": per_scan,
    }


# ==============================================================================
# Task 5: Physics-Consistent Multi-Task Flaw Sizing (Corrosion: D, d, V)
# ==============================================================================

def extract_multiring_descriptor(
    feature_map: np.ndarray,
    x: float,
    y: float,
    rings: Sequence[Tuple[float, float]] = DEFAULT_MULTIRING_BANDS,
    bg_signature: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extracts fixed concentric-annulus mean descriptors around (x, y) without using true diameter."""
    H, W, D = feature_map.shape
    max_r = int(math.ceil(max(r_out for _, r_out in rings)))
    r0 = max(0, int(round(y)) - max_r)
    r1 = min(H, int(round(y)) + max_r + 1)
    c0 = max(0, int(round(x)) - max_r)
    c1 = min(W, int(round(x)) + max_r + 1)
    rr, cc = np.mgrid[r0:r1, c0:c1]
    dist = np.hypot(rr - y, cc - x)
    patch = feature_map[r0:r1, c0:c1, :]

    parts: List[np.ndarray] = []
    for r_in, r_out in rings:
        mask = (dist >= r_in) & (dist < r_out)
        if np.any(mask):
            parts.append(np.mean(patch[mask], axis=0, dtype=np.float64))
        else:
            parts.append(np.asarray(feature_map[min(H - 1, max(0, int(round(y)))),
                                                 min(W - 1, max(0, int(round(x)))), :], dtype=np.float64))
    if bg_signature is not None:
        parts.append(np.asarray(bg_signature, dtype=np.float64).reshape(-1))
    return np.concatenate(parts, axis=0)


def _fit_ridge_groupcv_log1p(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 500.0),
) -> Tuple[Any, float]:
    y_log = np.log1p(np.maximum(y.astype(np.float64), 0.0))
    n_groups = len(set(groups.tolist()))
    folds = list(GroupKFold(n_splits=min(5, n_groups)).split(X, y_log, groups=groups))
    best_alpha = float(alphas[0])
    best_mae = float("inf")
    for alpha in alphas:
        pred_mm = np.full(len(y), np.nan, dtype=np.float64)
        for tr, va in folds:
            est = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha)))
            est.fit(X[tr], y_log[tr])
            pred_mm[va] = np.maximum(1e-4, np.expm1(est.predict(X[va])))
        mae = float(np.mean(np.abs(pred_mm - y)))
        if mae < best_mae:
            best_mae = mae
            best_alpha = float(alpha)

    final_est = make_pipeline(StandardScaler(), Ridge(alpha=best_alpha))
    final_est.fit(X, y_log)
    return final_est, best_alpha


def _regression_summary(y_true: np.ndarray, y_pred: np.ndarray, source_median: float) -> Dict[str, Any]:
    if len(y_true) == 0:
        return {"mae": None, "rmse": None, "r2": None, "spearman_r": None, "pearson_r": None, "const_median_mae": None}
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    const_mae = float(np.mean(np.abs(y_true - source_median)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 and np.ptp(y_true) > 1e-8 else None
    sp_r = None
    pe_r = None
    if len(y_true) >= 3 and np.ptp(y_true) > 1e-8 and np.ptp(y_pred) > 1e-8:
        sr = spearmanr(y_true, y_pred).statistic
        pr = pearsonr(y_true, y_pred).statistic
        sp_r = round(float(sr), 4) if np.isfinite(sr) else None
        pe_r = round(float(pr), 4) if np.isfinite(pr) else None
    return {
        "n_evaluated": int(len(y_true)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4) if r2 is not None else None,
        "spearman_r": sp_r,
        "pearson_r": pe_r,
        "const_median_mae": round(const_mae, 4),
    }


def eval_multitask_sizing(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    corr_config: Mapping[str, Any],
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    candidates_by_scan: Optional[Mapping[str, Sequence[ObjectCandidate]]] = None,
    operating_threshold: float = 0.5,
    bg_sigs_by_scan: Optional[Mapping[str, np.ndarray]] = None,
    rings: Sequence[Tuple[float, float]] = DEFAULT_MULTIRING_BANDS,
    center_by_bg: bool = True,
) -> Dict[str, Any]:
    """Multi-task Corrosion sizing for Diameter (mm), Depth (mm), Volume (mm^3) via multi-ring descriptors."""
    objs = parse_corrosion_multitask_objects(corr_config)
    if len(objs) < 5:
        return {"status": "NA", "reason": "insufficient_corrosion_objects"}

    train_corr = [
        sid for sid in sorted(train_ids)
        if sid in feature_maps_by_scan and meta_by_scan.get(sid, {}).get("specimen") == "Corrosion"
    ]
    test_corr = [
        sid for sid in sorted(test_ids)
        if sid in feature_maps_by_scan and meta_by_scan.get(sid, {}).get("specimen") == "Corrosion"
    ]
    if not train_corr or not test_corr:
        return {"status": "NA", "reason": "missing_corrosion_train_or_test_scans"}

    # Unsupervised per-scan background mean subtraction removes condition-level DC
    # offsets so Ridge predictions do not saturate clipping bounds on unseen shifts.
    bg_mean_by_scan: Dict[str, np.ndarray] = {}
    if center_by_bg:
        for sid in [*train_corr, *test_corr]:
            fmap = feature_maps_by_scan[sid]
            sub = fmap[::4, ::4, :].reshape(-1, fmap.shape[-1]).astype(np.float64)
            med = np.median(sub, axis=0, keepdims=True)
            mad = np.median(np.abs(sub - med), axis=0, keepdims=True) + 1e-6
            d2 = np.mean(((sub - med) / mad) ** 2, axis=1)
            cut = float(np.quantile(d2, 0.75))
            bg_mean_by_scan[sid] = np.mean(sub[d2 <= cut], axis=0).astype(np.float32)

    def _get_fmap(sid: str) -> np.ndarray:
        fmap = feature_maps_by_scan[sid]
        if center_by_bg and sid in bg_mean_by_scan:
            return fmap - bg_mean_by_scan[sid]
        return fmap

    X_tr_list: List[np.ndarray] = []
    y_tr_dict: Dict[str, List[float]] = {"diameter_mm": [], "depth_mm": [], "volume_mm3": []}
    grp_list: List[str] = []
    for sid in train_corr:
        fmap = _get_fmap(sid)
        bg = bg_sigs_by_scan.get(sid) if bg_sigs_by_scan else None
        for obj in objs:
            for dx, dy in CAD_TRAIN_JITTERS:
                px, py = obj["x"] + dx, obj["y"] + dy
                if not (0 <= px < 270 and 0 <= py < 270):
                    continue
                X_tr_list.append(extract_multiring_descriptor(fmap, px, py, rings=rings, bg_signature=bg))
                y_tr_dict["diameter_mm"].append(obj["diameter_mm"])
                y_tr_dict["depth_mm"].append(obj["depth_mm"])
                y_tr_dict["volume_mm3"].append(obj["volume_mm3"])
                grp_list.append(obj["id"])

    X_tr = np.stack(X_tr_list, axis=0)
    groups = np.asarray(grp_list)

    models: Dict[str, Any] = {}
    alphas: Dict[str, float] = {}
    src_medians: Dict[str, float] = {}
    src_bounds: Dict[str, Tuple[float, float]] = {}
    for target_key in ("diameter_mm", "depth_mm", "volume_mm3"):
        y_arr = np.asarray(y_tr_dict[target_key], dtype=np.float64)
        est, alpha = _fit_ridge_groupcv_log1p(X_tr, y_arr, groups)
        models[target_key] = est
        alphas[target_key] = alpha
        src_medians[target_key] = float(np.median(y_arr))
        src_bounds[target_key] = (float(np.min(y_arr)), float(np.max(y_arr)))

    # 1. Known-location evaluation on all test Corrosion scans
    known_true: Dict[str, List[float]] = {"diameter_mm": [], "depth_mm": [], "volume_mm3": []}
    known_pred: Dict[str, List[float]] = {"diameter_mm": [], "depth_mm": [], "volume_mm3": []}
    per_scan_known_dia_r2: List[Optional[float]] = []

    for sid in test_corr:
        fmap = _get_fmap(sid)
        bg = bg_sigs_by_scan.get(sid) if bg_sigs_by_scan else None
        X_te = np.stack([extract_multiring_descriptor(fmap, o["x"], o["y"], rings=rings, bg_signature=bg) for o in objs])
        scan_preds: Dict[str, np.ndarray] = {}
        for target_key in ("diameter_mm", "depth_mm", "volume_mm3"):
            raw = np.expm1(models[target_key].predict(X_te))
            lo, hi = src_bounds[target_key]
            pred = np.clip(raw, lo, hi)
            scan_preds[target_key] = pred
            known_true[target_key].extend([o[target_key] for o in objs])
            known_pred[target_key].extend(pred.tolist())
        per_scan_known_dia_r2.append(
            float(r2_score([o["diameter_mm"] for o in objs], scan_preds["diameter_mm"]))
        )

    known_summary = {
        k: _regression_summary(np.asarray(known_true[k]), np.asarray(known_pred[k]), src_medians[k])
        for k in ("diameter_mm", "depth_mm", "volume_mm3")
    }
    known_summary["diameter_per_scan_r2_mean"] = round(_safe_mean(per_scan_known_dia_r2) or 0.0, 4)

    # 2. End-to-End detect-then-size evaluation (if candidates provided)
    e2e_summary: Optional[Dict[str, Any]] = None
    if candidates_by_scan is not None:
        gt_cad = [
            GroundTruthObject(id=o["id"], x=o["x"], y=o["y"], diameter_mm=o["diameter_mm"],
                              radius_px=max(2.0, o["diameter_mm"] / 2.0), depth=o["depth_mm"], scan_id="Corrosion")
            for o in objs
        ]
        all_true_d: List[float] = []
        all_pred_d: List[Optional[float]] = []
        all_det: List[bool] = []
        det_true: Dict[str, List[float]] = {"diameter_mm": [], "depth_mm": [], "volume_mm3": []}
        det_pred: Dict[str, List[float]] = {"diameter_mm": [], "depth_mm": [], "volume_mm3": []}

        for sid in test_corr:
            fmap = _get_fmap(sid)
            bg = bg_sigs_by_scan.get(sid) if bg_sigs_by_scan else None
            active = [c for c in candidates_by_scan.get(sid, []) if c.score >= operating_threshold]
            m = match_objects_hungarian(active, gt_cad, tolerance_distance=15.0)
            gt_to_pred = {gt_i: pred_i for pred_i, gt_i, _ in m.pairs}
            for gt_i, obj in enumerate(objs):
                all_true_d.append(obj["diameter_mm"])
                if gt_i in gt_to_pred:
                    cand = active[gt_to_pred[gt_i]]
                    desc = extract_multiring_descriptor(fmap, cand.x, cand.y, rings=rings, bg_signature=bg).reshape(1, -1)
                    preds_i = {}
                    for target_key in ("diameter_mm", "depth_mm", "volume_mm3"):
                        lo, hi = src_bounds[target_key]
                        val = float(np.clip(np.expm1(models[target_key].predict(desc))[0], lo, hi))
                        preds_i[target_key] = val
                        det_true[target_key].append(obj[target_key])
                        det_pred[target_key].append(val)
                    all_pred_d.append(preds_i["diameter_mm"])
                    all_det.append(True)
                else:
                    all_pred_d.append(None)
                    all_det.append(False)

        hurdle_d = evaluate_hurdle_sizing(all_true_d, all_pred_d, is_detected=all_det,
                                          baseline_median=src_medians["diameter_mm"])
        ssc_d = compute_size_success_curve(all_true_d, all_pred_d, is_detected=all_det,
                                           deltas=(0.5, 1.0, 2.0))
        e2e_summary = {
            "detection_rate": ssc_d.detection_rate,
            "n_total_gt": ssc_d.n_total_gt_defects,
            "n_detected": ssc_d.n_detected_defects,
            "end_to_end_success_rates_mm": ssc_d.end_to_end_success_rates,
            "detected_only_success_rates_mm": ssc_d.detected_only_success_rates,
            "diameter_hurdle": hurdle_d.to_dict(),
            "detected_only_targets": {
                k: _regression_summary(np.asarray(det_true[k]), np.asarray(det_pred[k]), src_medians[k])
                for k in ("diameter_mm", "depth_mm", "volume_mm3")
            },
        }

    return {
        "status": "PASS",
        "n_train_scans": len(train_corr),
        "n_test_scans": len(test_corr),
        "selected_alphas": alphas,
        "known_location": known_summary,
        "end_to_end": e2e_summary,
    }


def _aggregate_scan_rows_by_axis(
    rows: Sequence[Mapping[str, Any]],
    metric_keys: Sequence[str],
) -> Dict[str, Dict[str, Dict[str, Optional[float]]]]:
    out: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    for axis in ("sensor", "waveform", "liftoff", "specimen"):
        levels = sorted({str(r.get(axis, "")) for r in rows if r.get(axis)})
        out[axis] = {}
        for lvl in levels:
            sub = [r for r in rows if str(r.get(axis, "")) == lvl]
            entry: Dict[str, Optional[float]] = {"n_scans": len(sub)}
            for mk in metric_keys:
                m_val = _safe_mean(r.get(mk) for r in sub)
                entry[mk] = round(m_val, 4) if m_val is not None else None
            out[axis][lvl] = entry
    return out


def run_standard_5task_suite(
    feature_maps_by_scan: Mapping[str, np.ndarray],
    meta_by_scan: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    cad_configs: Mapping[str, Mapping[str, Any]],
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    test_ids: Sequence[str],
    bg_sigs_by_scan: Optional[Mapping[str, np.ndarray]] = None,
    seed: int = 42,
    run_few_shot: bool = True,
    precomputed_maha_maps: Optional[Mapping[str, np.ndarray]] = None,
    skip_alignment: bool = False,
    skip_domain_leakage: bool = False,
    border_margin_px: int = 0,
    hc_maps_by_scan: Optional[Mapping[str, np.ndarray]] = None,
    include_detrend_l2: bool = False,
) -> Dict[str, Any]:
    """Runs all 5 standardized PECT downstream tasks on a dictionary of [270, 270, D] feature maps."""
    t1_align = (
        {"status": "SEE_GATE_1C"} if skip_alignment
        else eval_same_flaw_cross_condition_alignment(
            feature_maps_by_scan, meta_by_scan, cad_configs, specimen="Corrosion",
        )
    )
    t1_leak = (
        {"status": "SHARED_ACROSS_SPLITS"} if skip_domain_leakage
        else eval_domain_leakage_vs_flaw_probe(
            feature_maps_by_scan, meta_by_scan, gt_masks, train_ids, test_ids, seed=seed,
        )
    )
    t1_few = (
        eval_few_shot_label_efficiency(
            feature_maps_by_scan, meta_by_scan, gt_masks, cad_configs, train_ids, test_ids,
            shot_counts=(1, 3, 6), seeds=(seed,), border_margin_px=border_margin_px,
        )
        if run_few_shot else {"status": "SKIPPED"}
    )
    t2_maha = eval_unsupervised_mahalanobis_task(
        feature_maps_by_scan, meta_by_scan, gt_masks, cad_configs, test_ids,
        precomputed_score_maps=precomputed_maha_maps,
        border_margin_px=border_margin_px,
    )
    t3_det = eval_object_detection_task(
        feature_maps_by_scan, meta_by_scan, gt_masks, cad_configs,
        train_ids, val_ids, test_ids, seed=seed,
        border_margin_px=border_margin_px,
    )

    rivet_cfg = cad_configs.get("Rivet_v2")
    t4_rivet_lp = (
        eval_rivet_clutter_rejection(t3_det["prob_maps"], meta_by_scan, rivet_cfg, test_ids)
        if rivet_cfg is not None and "prob_maps" in t3_det else {"status": "NA"}
    )
    t4_rivet_maha = (
        eval_rivet_clutter_rejection(t2_maha["score_maps"], meta_by_scan, rivet_cfg, test_ids)
        if rivet_cfg is not None and "score_maps" in t2_maha else {"status": "NA"}
    )

    t2_detrend_clean: Optional[Dict[str, Any]] = None
    t4_rivet_detrend: Optional[Dict[str, Any]] = None
    if include_detrend_l2:
        src_hc = hc_maps_by_scan if hc_maps_by_scan is not None else feature_maps_by_scan
        detrend_maps = compute_detrend_l2_score_maps(src_hc, test_ids)
        t2_detrend = eval_unsupervised_mahalanobis_task(
            src_hc, meta_by_scan, gt_masks, cad_configs, test_ids,
            precomputed_score_maps=detrend_maps,
            border_margin_px=border_margin_px,
        )
        t2_detrend_clean = {k: v for k, v in t2_detrend.items() if k not in ("score_maps", "candidates_by_scan")}
        t4_rivet_detrend = (
            eval_rivet_clutter_rejection(detrend_maps, meta_by_scan, rivet_cfg, test_ids)
            if rivet_cfg is not None else {"status": "NA"}
        )

    corr_cfg = cad_configs.get("Corrosion")
    op_th = float(t3_det.get("val_calibration", {}).get("threshold", 0.5))
    t5_size = (
        eval_multitask_sizing(
            feature_maps_by_scan, meta_by_scan, corr_cfg, train_ids, test_ids,
            candidates_by_scan=t3_det.get("candidates_by_scan"),
            operating_threshold=op_th,
            bg_sigs_by_scan=bg_sigs_by_scan,
        )
        if corr_cfg is not None else {"status": "NA"}
    )

    # Strip dense numpy maps from serialized summary dict
    t2_clean = {k: v for k, v in t2_maha.items() if k not in ("score_maps", "candidates_by_scan")}
    t3_clean = {k: v for k, v in t3_det.items() if k not in ("prob_maps", "candidates_by_scan")}

    t4_bundle: Dict[str, Any] = {
        "linear_probe": {k: v for k, v in t4_rivet_lp.items() if k != "per_scan"},
        "mahalanobis": {k: v for k, v in t4_rivet_maha.items() if k != "per_scan"},
    }
    if t4_rivet_detrend is not None:
        t4_bundle["detrend_l2"] = {k: v for k, v in t4_rivet_detrend.items() if k != "per_scan"}

    out: Dict[str, Any] = {
        "task1_representation_geometry": {
            "cross_condition_alignment": {k: v for k, v in t1_align.items() if k != "per_pair"},
            "domain_leakage_and_flaw_probe": t1_leak,
            "few_shot_label_efficiency": t1_few,
        },
        "task2_unsupervised_mahalanobis": t2_clean,
        "task3_object_detection": t3_clean,
        "task4_rivet_clutter_rejection": t4_bundle,
        "task5_multitask_sizing": t5_size,
    }
    if t2_detrend_clean is not None:
        out["task2_unsupervised_detrend_l2"] = t2_detrend_clean
    return out
