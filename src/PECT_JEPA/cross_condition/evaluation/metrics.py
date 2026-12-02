"""Pure Evaluation Metrics, FROC & Object Hungarian Matching Suite.

Authoritative Implementation for Milestone M5 (WORK_ORDER §6.2, §10.8, §13.4).
Strictly adheres to:
1. Pure Evaluator Invariant:
   - Module is completely self-contained and operates exclusively on discrete NumPy / PyTorch arrays.
   - Absolutely NO imports or instantiations of `torch.optim`, `loss.backward()`, or `trainer`.
2. Anomaly Detection Metrics:
   - ROC-AUC, PR-AUC (Average Precision), Max-F1 with optimal threshold calibration.
   - Contrast-to-Noise Ratio (CNR = |mu_def - mu_snd| / sqrt(0.5*(var_def + var_snd))).
   - Boundary Segmentation IoU (Jaccard Index) and Dice coefficient with safe zero-denominator handling.
3. Free-Response ROC (FROC):
   - Computes defect detection rate (Sensitivity / True Positive Fraction) against False Positives Per Scan (FP/scan).
   - Interpolates Sensitivity at standard operating milestones: [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0].
   - Computes composite Mean FROC Score across all 7 milestones.
4. Object-Level Metrics with Hungarian Bipartite Matching:
   - Groups neighboring defect pixels into candidates / connected components or extracts local maxima.
   - 1-to-1 matching between predicted objects and ground-truth objects via scipy.optimize.linear_sum_assignment.
   - Confidence-ranked Object AP (Pascal VOC / COCO style continuous envelope) on stable candidate ordering.
5. Hurdle Sizing Metrics (Bất biến V15 & Denominator Audit):
   - Sizing R^2, MAE (mm), RMSE (mm), and Pearson correlation evaluated EXCLUSIVELY on continuous flaws (y > 0 mm).
   - Zero-Placeholder Prohibition: Strictly forbids assigning 0.0 mm to sound metal or non-corrosion flaws.
   - Denominator Audit: Preserves total sample count, isolates ignore pixels (-1/NaN), handles edge cases (0% or 100% positive) safely.
6. Size-Success Curves:
   - Evaluates end-to-end and detected-only sizing success rates under tolerance thresholds |y - y_hat| <= delta
     for delta in [0.1, 0.2, 0.5, 1.0, 2.0] mm.
   - Missed defects are penalised as failures in the true denominator without synthetic zero placeholders.
"""
from __future__ import annotations

from src.PECT_JEPA.cross_condition.pipeline.progress import progress

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
from collections.abc import Mapping
from os import PathLike
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


# ==============================================================================
# 0. Pure Evaluator Contract Assertions
# ==============================================================================

def assert_pure_evaluator_object(obj: Any) -> None:
    """Reject optimizer/trainer state, update methods, and autograd tensors recursively."""
    seen: set[int] = set()
    forbidden_state = {"optimizer", "trainer"}
    forbidden_methods = {"zero_grad", "step", "backward"}

    def visit(value: Any, path: str) -> None:
        if value is None or isinstance(value, (str, bytes, int, float, bool, PathLike)):
            return
        value_id = id(value)
        if value_id in seen:
            return
        seen.add(value_id)

        cls = type(value)
        module_name = getattr(cls, "__module__", "")
        class_name = getattr(cls, "__name__", "").lower()
        if module_name.startswith("torch.optim") or "trainer" in class_name:
            raise TypeError(
                f"Pure Evaluator Invariant Violated: trainable object at '{path}' "
                f"({module_name}.{cls.__name__}) is not evaluation data."
            )

        for attr in forbidden_state:
            if hasattr(value, attr) and getattr(value, attr) is not None:
                raise TypeError(
                    f"Pure Evaluator Invariant Violated: non-empty '{path}.{attr}' state "
                    "is not allowed during evaluation."
                )
        for attr in forbidden_methods:
            method = getattr(value, attr, None)
            if callable(method):
                raise TypeError(
                    f"Pure Evaluator Invariant Violated: callable '{path}.{attr}()' "
                    "is not allowed during evaluation."
                )

        # Torch tensors expose grad_fn without importing torch in this pure module.
        if getattr(value, "grad_fn", None) is not None:
            raise TypeError(
                f"Pure Evaluator Invariant Violated: autograd tensor at '{path}' "
                "must be detached before scoring."
            )

        if isinstance(value, Mapping):
            for key, child in value.items():
                key_name = str(key).strip().lower()
                child_path = f"{path}.{key_name}"
                if key_name in forbidden_state and child is not None:
                    raise TypeError(
                        f"Pure Evaluator Invariant Violated: non-empty state at '{child_path}'."
                    )
                visit(child, child_path)
            return
        if isinstance(value, (list, tuple, set, frozenset)):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")
            return

        # Traverse plain objects and dataclasses only; avoid introspecting extension
        # objects that may expose large or cyclic implementation internals.
        try:
            attributes = vars(value)
        except TypeError:
            return
        for name, child in attributes.items():
            if name.lower() in forbidden_state and child is not None:
                raise TypeError(
                    f"Pure Evaluator Invariant Violated: non-empty state at '{path}.{name}'."
                )
            visit(child, f"{path}.{name}")

    visit(obj, "input")


# ==============================================================================
# 1. Enums and Structured Data Models
# ==============================================================================

class MetricScope(str, Enum):
    """Categorical scope of evaluated metrics."""
    PIXEL = "pixel"
    OBJECT = "object"
    SIZING = "sizing"
    SCAN = "scan"


@dataclass
class ObjectCandidate:
    """Individual predicted defect candidate extracted from continuous score maps."""
    x: float
    y: float
    score: float
    radius_px: float = 2.0
    bbox: Optional[Tuple[int, int, int, int]] = None  # (r0, c0, r1, c1)
    area_px: float = 1.0
    scan_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GroundTruthObject:
    """Individual physical defect object from CAD metadata or ground-truth segmentation masks."""
    id: str
    x: float
    y: float
    diameter_mm: Optional[float] = None
    radius_px: float = 2.0
    depth: Optional[float] = None
    kind: str = "corrosion"
    bbox: Optional[Tuple[int, int, int, int]] = None  # (r0, c0, r1, c1)
    area_px: float = 1.0
    scan_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ObjectMatchResult:
    """Results of Hungarian 1-to-1 bipartite matching between candidates and GT objects."""
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    pairs: List[Tuple[int, int, float]]  # (pred_idx, gt_idx, distance_or_cost)
    matched_pred_indices: List[int]
    matched_gt_indices: List[int]
    unmatched_pred_indices: List[int]
    unmatched_gt_indices: List[int]
    mean_localization_error: Optional[float]
    max_localization_error: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DenseEvaluationResult:
    """Dense pixel-level anomaly detection and segmentation metrics."""
    roc_auc: Optional[float]
    pr_auc: Optional[float]
    average_precision: Optional[float]
    ap_chance: float
    max_f1: Optional[float]
    max_f1_threshold: Optional[float]
    cnr: Optional[float]
    iou: Optional[float]
    dice: Optional[float]
    precision: Optional[float]
    recall: Optional[float]
    fpr: Optional[float]
    n_total: int
    n_valid: int
    n_ignore: int
    n_positive: int
    n_negative: int
    has_both_classes: bool
    threshold: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FROCCurveResult:
    """Free-Response ROC (FROC) performance metrics across standard operating milestones."""
    milestones: List[float]  # [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    sensitivities: Dict[float, float]
    mean_froc_score: float
    curve_fp_per_scan: List[float]
    curve_sensitivity: List[float]
    curve_thresholds: List[float]
    n_scans: int
    n_total_gt_objects: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HurdleSizingResult:
    """Continuous physical sizing evaluation strictly on positive defect flaws (y > 0 mm)."""
    mae_mm: Optional[float]
    rmse_mm: Optional[float]
    r2_score: Optional[float]
    pearson_r: Optional[float]
    baseline_const_mae_mm: Optional[float]
    beats_baseline: Optional[bool]
    n_evaluated: int
    n_total_defects: int
    n_missed: int
    coverage: float
    clipping_fraction: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SizeSuccessCurveResult:
    """Defect sizing success rates evaluated across variable error tolerance thresholds."""
    deltas_mm: List[float]
    end_to_end_success_rates: Dict[float, float]
    detected_only_success_rates: Dict[float, float]
    n_total_gt_defects: int
    n_detected_defects: int
    n_missed_defects: int
    detection_rate: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ==============================================================================
# 2. Mathematical Calibration Utilities (Zero GT Label Access)
# ==============================================================================

def compute_otsu_threshold(values: Union[np.ndarray, Sequence[float]], n_bins: int = 256) -> float:
    """Computes Otsu's optimal threshold maximizing inter-class variance on continuous scores.
    
    Zero-label guarantee: accepts ONLY 1D score array without ground-truth labels.
    """
    vals = np.asarray(values).reshape(-1).astype(np.float64)
    vals = vals[~np.isnan(vals)]
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 0.5
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    if vmax <= vmin + 1e-7:
        return vmin

    counts, bin_edges = np.histogram(vals, bins=n_bins, range=(vmin, vmax))
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    total = float(np.sum(counts))
    if total == 0:
        return float((vmin + vmax) / 2.0)

    p = counts / total
    omega = np.cumsum(p)
    mu = np.cumsum(p * bin_centers)
    mu_t = mu[-1]

    denom = omega * (1.0 - omega)
    valid = denom > 1e-10
    sigma_b_sq = np.zeros_like(omega)
    sigma_b_sq[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]

    best_idx = int(np.argmax(sigma_b_sq))
    return float(bin_centers[best_idx])


def compute_percentile_thresholds(
    values: Union[np.ndarray, Sequence[float]],
    percentiles: Sequence[float] = (95.0, 99.0, 99.5),
) -> Dict[str, float]:
    """Computes empirical percentile thresholds on continuous scores without labels."""
    vals = np.asarray(values).reshape(-1).astype(np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return {f"p{int(p) if p.is_integer() else p}": 0.5 for p in percentiles}
    res: Dict[str, float] = {}
    for p in percentiles:
        p_val = float(np.percentile(vals, p))
        key = f"p{int(p)}" if float(p).is_integer() else f"p_{p}"
        res[key] = p_val
    return res


# ==============================================================================
# 3. Dense Pixel-Level Anomaly Detection & Segmentation Metrics
# ==============================================================================

def compute_cnr(
    scores: np.ndarray,
    ground_truth: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> Optional[float]:
    """Computes Contrast-to-Noise Ratio (CNR):
    
        CNR = |mean_def - mean_snd| / sqrt(0.5 * (var_def + var_snd) + eps)
    
    Returns None if either defect or sound metal class has 0 samples.
    """
    flat_s = np.asarray(scores).reshape(-1).astype(np.float64)
    flat_y = np.asarray(ground_truth).reshape(-1)

    is_valid = (flat_y == 1) | (flat_y == 0)
    is_valid = is_valid & np.isfinite(flat_s)
    if valid_mask is not None:
        is_valid = is_valid & (np.asarray(valid_mask).reshape(-1).astype(bool))

    if not np.any(is_valid):
        return None

    y_v = flat_y[is_valid]
    s_v = flat_s[is_valid]

    s_def = s_v[y_v == 1]
    s_snd = s_v[y_v == 0]

    if len(s_def) == 0 or len(s_snd) == 0:
        return None

    mu_d = float(np.mean(s_def))
    mu_s = float(np.mean(s_snd))
    var_d = float(np.var(s_def))
    var_s = float(np.var(s_snd))

    denom = math.sqrt(0.5 * (var_d + var_s) + eps)
    if denom <= 0.0:
        return 0.0
    return float(abs(mu_d - mu_s) / denom)


def compute_max_f1(
    scores: np.ndarray,
    ground_truth: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    n_thresholds: int = 100,
) -> Tuple[Optional[float], Optional[float]]:
    """Calculates maximum achievable F1 score across candidate decision thresholds.
    
    Returns:
        (max_f1, optimal_threshold) or (None, None) if no valid positive labels exist.
    """
    flat_s = np.asarray(scores).reshape(-1).astype(np.float64)
    flat_y = np.asarray(ground_truth).reshape(-1)

    is_valid = (flat_y == 1) | (flat_y == 0)
    is_valid = is_valid & np.isfinite(flat_s)
    if valid_mask is not None:
        is_valid = is_valid & (np.asarray(valid_mask).reshape(-1).astype(bool))

    if not np.any(is_valid):
        return None, None

    y_v = flat_y[is_valid].astype(int)
    s_v = flat_s[is_valid]

    n_pos = int(np.sum(y_v == 1))
    if n_pos == 0:
        return 0.0, float(np.median(s_v))

    # Evaluate thresholds from percentiles
    candidates = np.percentile(s_v, np.linspace(0.1, 99.9, n_thresholds))
    best_f1 = -1.0
    best_tau = float(candidates[0])

    pos_mask = (y_v == 1)
    neg_mask = (y_v == 0)

    for tau in candidates:
        pred_pos = (s_v >= tau)
        tp = int(np.sum(pred_pos & pos_mask))
        fp = int(np.sum(pred_pos & neg_mask))
        fn = n_pos - tp

        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)

    return float(best_f1), float(best_tau)


def compute_dense_segmentation_metrics(
    scores: np.ndarray,
    ground_truth: np.ndarray,
    threshold: float = 0.5,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Evaluates discrete binary segmentation metrics (IoU, Dice, Precision, Recall, FPR).
    
    Safe Denominator Audit: Handles all-sound or all-defect masks gracefully without ZeroDivisionError.
    """
    flat_s = np.asarray(scores).reshape(-1).astype(np.float64)
    flat_y = np.asarray(ground_truth).reshape(-1)

    is_valid = (flat_y == 1) | (flat_y == 0)
    is_valid = is_valid & np.isfinite(flat_s)
    if valid_mask is not None:
        is_valid = is_valid & (np.asarray(valid_mask).reshape(-1).astype(bool))

    if not np.any(is_valid):
        return {
            "iou": None, "dice": None, "precision": None, "recall": None, "fpr": None,
            "tp": 0, "fp": 0, "fn": 0, "tn": 0,
        }

    y_v = flat_y[is_valid].astype(int)
    pred_v = (flat_s[is_valid] >= threshold).astype(int)

    tp = int(np.sum((y_v == 1) & (pred_v == 1)))
    fp = int(np.sum((y_v == 0) & (pred_v == 1)))
    fn = int(np.sum((y_v == 1) & (pred_v == 0)))
    tn = int(np.sum((y_v == 0) & (pred_v == 0)))

    # IoU: TP / (TP + FP + FN)
    iou_denom = tp + fp + fn
    if iou_denom == 0:
        iou = 1.0 if (tp == 0 and fp == 0 and fn == 0) else 0.0
    else:
        iou = float(tp / iou_denom)

    # Dice: 2*TP / (2*TP + FP + FN)
    dice_denom = 2 * tp + fp + fn
    if dice_denom == 0:
        dice = 1.0 if (tp == 0 and fp == 0 and fn == 0) else 0.0
    else:
        dice = float((2.0 * tp) / dice_denom)

    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "fpr": round(fpr, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def evaluate_dense_anomaly(
    scores: np.ndarray,
    ground_truth: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    threshold: Optional[float] = None,
    n_bins: int = 256,
) -> DenseEvaluationResult:
    """Comprehensive Pure Evaluator for Pixel-Level Anomaly Detection & Dense Segmentation.
    
    Guarantees:
    - Pure Evaluator Invariant: Zero trainer/optimizer imports or calls.
    - Denominator Audit:
      Total pixels = N_valid + N_ignore.
      Ignore labels (-1 or NaN) filtered prior to AUROC/PR.
      Safely outputs None when classes are singular (0% or 100% positive) without throwing NaN.
    """
    flat_s = np.asarray(scores).reshape(-1).astype(np.float64)
    flat_y = np.asarray(ground_truth).reshape(-1)

    n_total = len(flat_y)

    is_valid = (flat_y == 1) | (flat_y == 0)
    is_valid = is_valid & np.isfinite(flat_s)
    if valid_mask is not None:
        is_valid = is_valid & (np.asarray(valid_mask).reshape(-1).astype(bool))

    n_valid = int(np.sum(is_valid))
    n_ignore = int(n_total - n_valid)

    if n_valid == 0:
        return DenseEvaluationResult(
            roc_auc=None, pr_auc=None, average_precision=None, ap_chance=0.0,
            max_f1=None, max_f1_threshold=None, cnr=None, iou=None, dice=None,
            precision=None, recall=None, fpr=None, n_total=n_total, n_valid=0,
            n_ignore=n_ignore, n_positive=0, n_negative=0, has_both_classes=False,
            threshold=threshold,
        )

    y_eval = flat_y[is_valid].astype(np.int64)
    s_eval = flat_s[is_valid]

    n_pos = int(np.sum(y_eval == 1))
    n_neg = int(np.sum(y_eval == 0))
    has_both = (n_pos > 0) and (n_neg > 0)
    ap_chance = float(n_pos / n_valid)

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    if has_both:
        try:
            roc_auc = round(float(roc_auc_score(y_eval, s_eval)), 4)
        except Exception:
            roc_auc = None
        try:
            pr_auc = round(float(average_precision_score(y_eval, s_eval)), 4)
        except Exception:
            pr_auc = None
    cnr = compute_cnr(s_eval, y_eval)
    if cnr is not None:
        cnr = round(cnr, 3)

    max_f1, max_f1_th = compute_max_f1(s_eval, y_eval)
    if max_f1 is not None:
        max_f1 = round(max_f1, 4)
    if max_f1_th is not None:
        max_f1_th = round(max_f1_th, 4)

    # Resolve decision threshold (explicit or Otsu)
    eval_th = float(threshold) if threshold is not None else compute_otsu_threshold(s_eval, n_bins=n_bins)
    seg_metrics = compute_dense_segmentation_metrics(s_eval, y_eval, threshold=eval_th)

    return DenseEvaluationResult(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        average_precision=pr_auc,
        ap_chance=round(ap_chance, 4),
        max_f1=max_f1,
        max_f1_threshold=max_f1_th,
        cnr=cnr,
        iou=seg_metrics["iou"],
        dice=seg_metrics["dice"],
        precision=seg_metrics["precision"],
        recall=seg_metrics["recall"],
        fpr=seg_metrics["fpr"],
        n_total=n_total,
        n_valid=n_valid,
        n_ignore=n_ignore,
        n_positive=n_pos,
        n_negative=n_neg,
        has_both_classes=has_both,
        threshold=round(eval_th, 4),
    )


# ==============================================================================
# 4. Object Candidate Extraction & Ground-Truth Parsers
# ==============================================================================

def extract_candidates_from_scores(
    score_map: np.ndarray,
    threshold: Optional[float] = None,
    min_separation_px: int = 7,
    max_candidates: Optional[int] = None,
    stride: int = 1,
    scan_id: Optional[str] = None,
) -> List[ObjectCandidate]:
    """Extracts local-maxima candidate detections from continuous 2D anomaly score maps.
    
    Invariant: Evaluates scores only. No ground-truth CAD or test label leakage.
    """
    scores = np.asarray(score_map, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError(f"extract_candidates_from_scores requires 2D map, got shape {scores.shape}")

    smooth = ndi.gaussian_filter(scores, sigma=0.7)
    ptp = float(np.ptp(smooth))
    if ptp < 1e-12:
        return []

    th = float(threshold) if threshold is not None else compute_otsu_threshold(smooth)
    width = max(3, int(min_separation_px / stride) // 2 * 2 + 1)

    # Local maxima filter
    is_max = (smooth == ndi.maximum_filter(smooth, size=width, mode="nearest"))
    keep = is_max & (smooth >= th)

    rr, cc = np.where(keep)
    if len(rr) == 0:
        return []

    vals = smooth[rr, cc]
    order = np.argsort(-vals, kind="stable")
    if max_candidates is not None:
        order = order[:max_candidates]

    candidates: List[ObjectCandidate] = []
    rad = float(max(2.0, min_separation_px / 2.0))
    for idx in order:
        r, c = int(rr[idx]), int(cc[idx])
        sc = float(vals[idx])
        cand = ObjectCandidate(
            x=float(c * stride),
            y=float(r * stride),
            score=sc,
            radius_px=rad,
            bbox=(max(0, int(r - rad)), max(0, int(c - rad)), int(r + rad + 1), int(c + rad + 1)),
            area_px=float(math.pi * (rad ** 2)),
            scan_id=scan_id,
        )
        candidates.append(cand)

    return candidates


def extract_objects_from_mask(
    mask: np.ndarray,
    min_area_px: int = 1,
    scan_id: Optional[str] = None,
) -> List[GroundTruthObject]:
    """Extracts connected components from 2D binary defect mask as discrete ground-truth objects."""
    bin_mask = (np.asarray(mask) > 0).astype(np.uint8)
    if bin_mask.ndim != 2:
        raise ValueError(f"extract_objects_from_mask requires 2D mask, got shape {bin_mask.shape}")

    labeled, num_features = ndi.label(bin_mask, structure=np.ones((3, 3), dtype=np.uint8))
    if num_features == 0:
        return []

    objects: List[GroundTruthObject] = []
    for label_idx in range(1, num_features + 1):
        pts_r, pts_c = np.where(labeled == label_idx)
        area = len(pts_r)
        if area < min_area_px:
            continue

        cy = float(np.mean(pts_r))
        cx = float(np.mean(pts_c))
        r0, r1 = int(np.min(pts_r)), int(np.max(pts_r) + 1)
        c0, c1 = int(np.min(pts_c)), int(np.max(pts_c) + 1)

        equiv_rad = max(1.0, math.sqrt(area / math.pi))
        obj = GroundTruthObject(
            id=f"{scan_id or 'scan'}_comp_{label_idx}",
            x=cx,
            y=cy,
            diameter_mm=float(2.0 * equiv_rad),  # proxy equivalent diameter in pixels
            radius_px=equiv_rad,
            depth=1.0,
            kind="corrosion",
            bbox=(r0, c0, r1, c1),
            area_px=float(area),
            scan_id=scan_id,
        )
        objects.append(obj)

    return objects


def parse_cad_objects(cad_config: Dict[str, Any], scan_id: Optional[str] = None) -> List[GroundTruthObject]:
    """Parses standardized CAD metadata JSON features into GroundTruthObject instances."""
    objects: List[GroundTruthObject] = []
    if not cad_config or "features" not in cad_config:
        return objects

    for feat in cad_config.get("features", []):
        depth = feat.get("depth")
        kind = str(feat.get("kind", "")).lower()

        if depth is not None:
            try:
                is_positive = float(depth) > 0.0
            except (ValueError, TypeError):
                is_positive = False
        else:
            is_positive = ("corrosion" in kind or "defect" in kind) and ("only" not in kind)

        dia = float(feat.get("diameter") or 0.0)
        if not is_positive or dia <= 0.0:
            continue

        cx = feat.get("corrosionX")
        cy = feat.get("corrosionY")
        if cx is None or cy is None:
            cx, cy = feat.get("x"), feat.get("y")

        if cx is not None and cy is not None:
            rad_px = max(2.0, dia / 2.0)
            obj = GroundTruthObject(
                id=str(feat.get("id", f"flaw_{len(objects)+1}")),
                x=float(cx),
                y=float(cy),
                diameter_mm=dia,
                radius_px=rad_px,
                depth=float(depth) if depth is not None else None,
                kind=kind,
                scan_id=scan_id,
            )
            objects.append(obj)

    return objects



# ==============================================================================
# 5. Hungarian Bipartite Matching (1-to-1 Assignment)
# ==============================================================================

def compute_bbox_iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    """Computes Intersection-over-Union (IoU) between two bounding boxes (r0, c0, r1, c1)."""
    r0 = max(box1[0], box2[0])
    c0 = max(box1[1], box2[1])
    r1 = min(box1[2], box2[2])
    c1 = min(box1[3], box2[3])

    inter_w = max(0, c1 - c0)
    inter_h = max(0, r1 - r0)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - inter_area
    return float(inter_area / union_area) if union_area > 0 else 0.0


def match_objects_hungarian(
    candidates: Sequence[ObjectCandidate],
    ground_truths: Sequence[GroundTruthObject],
    tolerance_distance: float = 15.0,
    iou_threshold: Optional[float] = None,
) -> ObjectMatchResult:
    """Computes exact 1-to-1 bipartite matching using Hungarian algorithm (scipy.optimize.linear_sum_assignment).
    
    Guarantees:
    - Maximal-cardinality valid pairing within spatial tolerance distance (or bounding box IoU).
    - Prevents double-counting: one predicted candidate matches at most one ground-truth object.
    - Accurately tracks True Positives, False Positives (alarms), and False Negatives (misses).
    """
    n_pred = len(candidates)
    n_gt = len(ground_truths)

    if n_pred == 0 or n_gt == 0:
        return ObjectMatchResult(
            tp=0,
            fp=n_pred,
            fn=n_gt,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            pairs=[],
            matched_pred_indices=[],
            matched_gt_indices=[],
            unmatched_pred_indices=list(range(n_pred)),
            unmatched_gt_indices=list(range(n_gt)),
            mean_localization_error=None,
            max_localization_error=None,
        )

    # Cost Matrix Construction
    large_penalty = 1e6
    cost_matrix = np.full((n_pred, n_gt), large_penalty, dtype=np.float64)
    dist_matrix = np.zeros((n_pred, n_gt), dtype=np.float64)

    for i, p in enumerate(candidates):
        for j, g in enumerate(ground_truths):
            d = math.hypot(p.x - g.x, p.y - g.y)
            dist_matrix[i, j] = d

            if iou_threshold is not None and p.bbox is not None and g.bbox is not None:
                iou = compute_bbox_iou(p.bbox, g.bbox)
                if iou >= iou_threshold:
                    cost_matrix[i, j] = 1.0 - iou
            else:
                effective_tol = max(tolerance_distance, g.radius_px + 2.0)
                if d <= effective_tol:
                    cost_matrix[i, j] = d

    # Solve optimal linear sum assignment
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    pairs: List[Tuple[int, int, float]] = []
    matched_pred: List[int] = []
    matched_gt: List[int] = []

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] < 1e5:  # Valid matched assignment
            pairs.append((int(r), int(c), float(dist_matrix[r, c])))
            matched_pred.append(int(r))
            matched_gt.append(int(c))

    tp = len(pairs)
    fp = n_pred - tp
    fn = n_gt - tp

    prec = float(tp / n_pred) if n_pred > 0 else 0.0
    rec = float(tp / n_gt) if n_gt > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    errors = [p[2] for p in pairs]
    mean_err = float(np.mean(errors)) if errors else None
    max_err = float(np.max(errors)) if errors else None

    unmatched_pred = [i for i in range(n_pred) if i not in matched_pred]
    unmatched_gt = [j for j in range(n_gt) if j not in matched_gt]

    return ObjectMatchResult(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        pairs=pairs,
        matched_pred_indices=matched_pred,
        matched_gt_indices=matched_gt,
        unmatched_pred_indices=unmatched_pred,
        unmatched_gt_indices=unmatched_gt,
        mean_localization_error=round(mean_err, 4) if mean_err is not None else None,
        max_localization_error=round(max_err, 4) if max_err is not None else None,
    )


# ==============================================================================
# 6. Confidence-Ranked Object AP (All-Point Precision-Recall Protocol)
# ==============================================================================

def compute_confidence_ranked_object_ap(
    candidates_by_scan: Dict[str, Sequence[ObjectCandidate]],
    ground_truths_by_scan: Dict[str, Sequence[GroundTruthObject]],
    tolerance_distance: float = 15.0,
    iou_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Computes confidence-ranked Object Average Precision (Object AP).
    
    Enforces the protocol from WORK_ORDER §8 & DA_RESEARCH_PROTOCOL_MASTER_V2 §6.3:
    - Maintains a single globally ordered candidate list ranked strictly by score.
    - Prevents threshold-dependent matching instability.
    - Evaluates cumulative precision-recall curve with VOC 2010+ continuous interpolation envelope.
    """
    # 1. Flatten all candidates with their associated scan_id
    all_candidates: List[Tuple[str, ObjectCandidate]] = []
    for s_id, cands in candidates_by_scan.items():
        for c in cands:
            all_candidates.append((s_id, c))

    # 2. Count total ground truth objects
    total_gt = sum(len(gts) for gts in ground_truths_by_scan.values())
    if total_gt == 0:
        return {
            "object_ap": 0.0,
            "total_gt": 0,
            "total_candidates": len(all_candidates),
            "precision_curve": [],
            "recall_curve": [],
            "f1_max": 0.0,
        }

    if len(all_candidates) == 0:
        return {
            "object_ap": 0.0,
            "total_gt": total_gt,
            "total_candidates": 0,
            "precision_curve": [],
            "recall_curve": [],
            "f1_max": 0.0,
        }

    # 3. Sort candidates globally by score descending
    all_candidates.sort(key=lambda item: item[1].score, reverse=True)

    # 4. Track matching state per scan
    matched_gt: Dict[str, set] = {s_id: set() for s_id in ground_truths_by_scan}

    tp_flags = np.zeros(len(all_candidates), dtype=np.int32)
    fp_flags = np.zeros(len(all_candidates), dtype=np.int32)

    for i, (s_id, cand) in enumerate(all_candidates):
        gts = ground_truths_by_scan.get(s_id, [])
        best_gt_idx = -1
        best_dist = 1e9

        for j, gt in enumerate(gts):
            d = math.hypot(cand.x - gt.x, cand.y - gt.y)
            eff_tol = max(tolerance_distance, gt.radius_px + 2.0)
            if d <= eff_tol:
                if d < best_dist:
                    best_dist = d
                    best_gt_idx = j

        if best_gt_idx >= 0 and best_gt_idx not in matched_gt[s_id]:
            tp_flags[i] = 1
            matched_gt[s_id].add(best_gt_idx)
        else:
            fp_flags[i] = 1

    # 5. Cumulative PR curve
    cum_tp = np.cumsum(tp_flags)
    cum_fp = np.cumsum(fp_flags)

    recalls = cum_tp / float(total_gt)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-10)

    # 6. Continuous Interpolated AP (All-Point VOC 2010+ Envelope)
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = max(mpre[k], mpre[k + 1])

    # Find points where recall changes
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    f1_curve = (2.0 * precisions * recalls) / np.maximum(precisions + recalls, 1e-10)
    f1_max = float(np.max(f1_curve)) if len(f1_curve) > 0 else 0.0

    return {
        "object_ap": round(ap, 4),
        "total_gt": total_gt,
        "total_candidates": len(all_candidates),
        "f1_max": round(f1_max, 4),
        "precision_curve": [round(float(p), 4) for p in precisions],
        "recall_curve": [round(float(r), 4) for r in recalls],
    }


# ==============================================================================
# 7. Free-Response ROC (FROC) Curve Computation
# ==============================================================================

def compute_froc_curve(
    candidates_or_scores_by_scan: Dict[str, Any],
    ground_truths_by_scan: Dict[str, Sequence[GroundTruthObject]],
    milestones: Sequence[float] = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
    tolerance_distance: float = 15.0,
    n_thresholds: int = 100,
) -> FROCCurveResult:
    """Computes authoritative FROC Curve (Sensitivity vs False Positives Per Scan).
    
    Standard Operating Milestones:
    [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0] FP/scan.
    
    Returns:
        FROCCurveResult containing interpolated sensitivities at standard milestones and Mean FROC Score.
    """
    n_scans = len(ground_truths_by_scan)
    total_gt = sum(len(gts) for gts in ground_truths_by_scan.values())

    if n_scans == 0 or total_gt == 0:
        return FROCCurveResult(
            milestones=list(milestones),
            sensitivities={m: 0.0 for m in milestones},
            mean_froc_score=0.0,
            curve_fp_per_scan=[0.0],
            curve_sensitivity=[0.0],
            curve_thresholds=[0.5],
            n_scans=n_scans,
            n_total_gt_objects=total_gt,
        )

    # 1. Resolve candidates per scan
    cands_by_scan: Dict[str, List[ObjectCandidate]] = {}
    all_scores: List[float] = []

    for s_id, item in candidates_or_scores_by_scan.items():
        if isinstance(item, (np.ndarray, list)) and hasattr(item, "ndim") and item.ndim == 2:
            # 2D continuous score map
            cands = extract_candidates_from_scores(item, threshold=None, min_separation_px=7, scan_id=s_id)
            cands_by_scan[s_id] = cands
        elif isinstance(item, Sequence):
            # Already extracted ObjectCandidate list
            cands_by_scan[s_id] = list(item)
        else:
            cands_by_scan[s_id] = []

        for c in cands_by_scan[s_id]:
            all_scores.append(c.score)

    if len(all_scores) == 0:
        return FROCCurveResult(
            milestones=list(milestones),
            sensitivities={m: 0.0 for m in milestones},
            mean_froc_score=0.0,
            curve_fp_per_scan=[0.0],
            curve_sensitivity=[0.0],
            curve_thresholds=[0.5],
            n_scans=n_scans,
            n_total_gt_objects=total_gt,
        )

    # 2. Sweep across candidate thresholds
    thresholds = np.percentile(all_scores, np.linspace(0.0, 100.0, n_thresholds))
    thresholds = sorted(list(set(thresholds)), reverse=True)  # high to low threshold

    fp_per_scan_list: List[float] = []
    sens_list: List[float] = []

    for th in progress(thresholds,desc="Dataset FROC",unit="threshold"):
        total_tp = 0
        total_fp = 0

        for s_id, gts in ground_truths_by_scan.items():
            active_cands = [c for c in cands_by_scan.get(s_id, []) if c.score >= th]
            match_res = match_objects_hungarian(active_cands, gts, tolerance_distance=tolerance_distance)
            total_tp += match_res.tp
            total_fp += match_res.fp

        sens = float(total_tp / total_gt)
        fp_rate = float(total_fp / n_scans)

        fp_per_scan_list.append(fp_rate)
        sens_list.append(sens)

    # 3. Interpolate sensitivity at standard milestones
    sens_at_milestones: Dict[float, float] = {}
    fp_arr = np.array(fp_per_scan_list, dtype=np.float64)
    sens_arr = np.array(sens_list, dtype=np.float64)

    # Ensure monotonic sensitivity as FP increases
    for m in milestones:
        # Find points on the curve with FP/scan <= milestone
        eligible = fp_arr <= m
        if np.any(eligible):
            s_val = float(np.max(sens_arr[eligible]))
        else:
            s_val = 0.0
        sens_at_milestones[m] = round(s_val, 4)

    mean_froc = float(np.mean(list(sens_at_milestones.values())))

    return FROCCurveResult(
        milestones=list(milestones),
        sensitivities=sens_at_milestones,
        mean_froc_score=round(mean_froc, 4),
        curve_fp_per_scan=[round(float(f), 4) for f in fp_per_scan_list],
        curve_sensitivity=[round(float(s), 4) for s in sens_list],
        curve_thresholds=[round(float(t), 4) for t in thresholds],
        n_scans=n_scans,
        n_total_gt_objects=total_gt,
    )


# ==============================================================================
# 8. Hurdle Sizing Evaluator (Bất biến V15 & Zero-Placeholder Prohibition)
# ==============================================================================

def evaluate_hurdle_sizing(
    y_true_mm: Union[np.ndarray, Sequence[float]],
    y_pred_mm: Union[np.ndarray, Sequence[Optional[float]]],
    is_detected: Optional[Union[np.ndarray, Sequence[bool]]] = None,
    baseline_median: Optional[float] = None,
    strict_zero_check: bool = True,
) -> HurdleSizingResult:
    """Evaluates continuous defect sizing performance under the Hurdle Invariant (V15).
    
    Guarantees:
    - Zero-Placeholder Invariant (V15): Sizing metrics are computed EXCLUSIVELY on continuous flaws (y > 0 mm).
      Strictly forbids fake 0.0 mm placeholders; fails closed or filters them cleanly.
    - Honest Baseline Comparison: Evaluates against constant median-source predictor.
    - Denominator Preservation: Retains total number of target flaws to evaluate true coverage.
    """
    yt = np.asarray(y_true_mm, dtype=np.float64)
    yp = np.asarray(y_pred_mm)
    if len(yt) != len(yp):
        raise ValueError(
            f"Sizing truth/prediction length mismatch: {len(yt)} != {len(yp)}."
        )

    defect_mask = np.isfinite(yt) & (yt > 0.0)
    defect_indices = np.flatnonzero(defect_mask)
    n_total = int(defect_indices.size)

    # Strict Zero-Placeholder Negative Check (matches test_anti_zero_placeholder_evaluator_negative)
    if strict_zero_check:
        for val in yp:
            if val is not None and not np.isnan(val) and float(val) == 0.0:
                raise ValueError(
                    "Zero-placeholder averaging detected in sizing evaluator! "
                    "Predictions for sound regions or non-corrosion flaws must be None/NA, NEVER 0.0 mm."
                )

    # Filter positive defects with valid predictions
    valid_idx = []
    for i in defect_indices:
        if yp[i] is not None:
            try:
                p_val = float(yp[i])
                if np.isfinite(p_val) and p_val > 0.0:
                    valid_idx.append(i)
            except (ValueError, TypeError):
                continue

    n_eval = len(valid_idx)
    n_missed = n_total - n_eval
    coverage = float(n_eval / n_total) if n_total > 0 else 0.0

    if n_eval == 0:
        return HurdleSizingResult(
            mae_mm=None,
            rmse_mm=None,
            r2_score=None,
            pearson_r=None,
            baseline_const_mae_mm=None,
            beats_baseline=None,
            n_evaluated=0,
            n_total_defects=n_total,
            n_missed=n_missed,
            coverage=0.0,
            clipping_fraction=0.0,
        )

    y_true_clean = yt[valid_idx]
    y_pred_clean = yp[valid_idx].astype(np.float64)

    errors = np.abs(y_true_clean - y_pred_clean)
    mae = float(np.mean(errors))
    rmse = float(np.sqrt(np.mean((y_true_clean - y_pred_clean) ** 2)))

    # R^2 calculation
    ss_tot = float(np.sum((y_true_clean - np.mean(y_true_clean)) ** 2))
    ss_res = float(np.sum((y_true_clean - y_pred_clean) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if (ss_tot > 1e-8 and n_eval >= 2) else None

    # Pearson correlation
    pr_r: Optional[float] = None
    if n_eval >= 2 and np.ptp(y_true_clean) > 1e-6 and np.ptp(y_pred_clean) > 1e-6:
        try:
            r_val, _ = pearsonr(y_true_clean, y_pred_clean)
            pr_r = float(r_val) if np.isfinite(r_val) else None
        except Exception:
            pr_r = None

    # Baseline comparisons must use a source-derived value. Computing the
    # median from y_true_clean would leak evaluation labels into the baseline.
    baseline_mae: Optional[float] = None
    beats_baseline: Optional[bool] = None
    if baseline_median is not None:
        const_pred = float(baseline_median)
        if not np.isfinite(const_pred) or const_pred <= 0.0:
            raise ValueError("baseline_median must be a finite positive source-derived diameter in mm.")
        baseline_mae = float(np.mean(np.abs(y_true_clean - const_pred)))
        beats_baseline = bool(mae < baseline_mae and (r2 is not None and r2 > 0.0))

    return HurdleSizingResult(
        mae_mm=round(mae, 4),
        rmse_mm=round(rmse, 4),
        r2_score=round(r2, 4) if r2 is not None else None,
        pearson_r=round(pr_r, 4) if pr_r is not None else None,
        baseline_const_mae_mm=round(baseline_mae, 4) if baseline_mae is not None else None,
        beats_baseline=beats_baseline,
        n_evaluated=n_eval,
        n_total_defects=n_total,
        n_missed=n_missed,
        coverage=round(coverage, 4),
        clipping_fraction=0.0,
    )


# ==============================================================================
# 9. Size-Success Curves Evaluator
# ==============================================================================

def compute_size_success_curve(
    y_true_mm: Union[np.ndarray, Sequence[float]],
    y_pred_mm: Union[np.ndarray, Sequence[Optional[float]]],
    is_detected: Union[np.ndarray, Sequence[bool]],
    deltas: Sequence[float] = (0.1, 0.2, 0.5, 1.0, 2.0),
) -> SizeSuccessCurveResult:
    """Evaluates Size-Success Curves under variable error tolerances delta in [0.1, 0.2, 0.5, 1.0, 2.0] mm.
    
    Mathematical Protocol (WORK_ORDER §7.4 & §13.4 V17):
    - End-to-end success: A defect is successful iff it is DETECTED AND |y - y_hat| <= delta.
    - Denominator Audit: Missed defects are scored as 0/failures in the TRUE TOTAL GT DEFECTS denominator.
      Strictly forbids imputing fake 0.0 mm sizes.
    - Detected-only success: Evaluated conditionally on detected defects to isolate regressor capability.
    """
    yt = np.asarray(y_true_mm, dtype=np.float64)
    yp = np.asarray(y_pred_mm)
    det = np.asarray(is_detected, dtype=bool)

    if len(yt) != len(yp) or len(yt) != len(det):
        raise ValueError("Size-success truth, prediction, and detection arrays must have equal lengths.")
    if np.any(~np.isfinite(yt)) or np.any(yt <= 0.0):
        raise ValueError("Size-success ground-truth diameters must be finite positive defect sizes in mm.")
    for i, prediction in enumerate(yp):
        if not det[i] or prediction is None:
            continue
        try:
            value = float(prediction)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value == 0.0:
            raise ValueError(
                "Zero-placeholder sizing prediction detected for a detected defect; "
                "0.0 mm cannot count as a size-success result."
            )

    n_total_gt = len(yt)
    n_detected = int(np.sum(det))
    n_missed = n_total_gt - n_detected
    det_rate = float(n_detected / n_total_gt) if n_total_gt > 0 else 0.0

    end_to_end_rates: Dict[float, float] = {}
    detected_only_rates: Dict[float, float] = {}

    for delta in deltas:
        d = float(delta)
        n_e2e_success = 0
        n_det_success = 0

        for i in range(n_total_gt):
            if det[i] and yp[i] is not None:
                try:
                    val = float(yp[i])
                    if np.isfinite(val):
                        err = abs(yt[i] - val)
                        if err <= d:
                            n_e2e_success += 1
                            n_det_success += 1
                except (ValueError, TypeError):
                    pass

        e2e_rate = float(n_e2e_success / n_total_gt) if n_total_gt > 0 else 0.0
        det_only_rate = float(n_det_success / n_detected) if n_detected > 0 else 0.0

        end_to_end_rates[d] = round(e2e_rate, 4)
        detected_only_rates[d] = round(det_only_rate, 4)

    return SizeSuccessCurveResult(
        deltas_mm=list(deltas),
        end_to_end_success_rates=end_to_end_rates,
        detected_only_success_rates=detected_only_rates,
        n_total_gt_defects=n_total_gt,
        n_detected_defects=n_detected,
        n_missed_defects=n_missed,
        detection_rate=round(det_rate, 4),
    )


# ==============================================================================
# 10. Breakdown Slicing across Experimental Dimensions
# ==============================================================================

def slice_metrics_by_condition(
    scan_metrics: Sequence[Dict[str, Any]],
    metadata_list: Sequence[Dict[str, Any]],
    slice_keys: Sequence[str] = ("waveform", "sensor", "liftoff", "specimen"),
) -> Dict[str, Dict[str, Any]]:
    """Partitions and summarizes evaluation metrics across acquisition slices.
    
    Slices:
    - Waveform: Square, Gaussian, Chirp
    - Sensor: Hall Air, Hall Pot, TMR
    - Lift-off: z1, z2, z3
    - Specimen: Corrosion, Rivet_v1, Rivet_v2
    """
    if len(scan_metrics) != len(metadata_list):
        raise ValueError(
            f"Length mismatch: {len(scan_metrics)} metrics vs {len(metadata_list)} metadata rows."
        )

    grouped_results: Dict[str, Dict[str, List[float]]] = {}

    for key in slice_keys:
        grouped_results[key] = {}

    metric_names = [
        "roc_auc", "pr_auc", "max_f1", "cnr", "iou", "dice",
        "object_recall", "mae_mm", "r2_score"
    ]

    for metrics, meta in zip(scan_metrics, metadata_list):
        for key in slice_keys:
            val = str(meta.get(key, "UNKNOWN")).strip()
            if val not in grouped_results[key]:
                grouped_results[key][val] = {m: [] for m in metric_names}

            for m_name in metric_names:
                m_val = metrics.get(m_name)
                if m_val is not None and np.isfinite(m_val):
                    grouped_results[key][val][m_name].append(float(m_val))

    # Aggregate summaries (mean, std, count)
    summary: Dict[str, Dict[str, Any]] = {}
    for key, categories in grouped_results.items():
        summary[key] = {}
        for cat, val_dict in categories.items():
            cat_summary = {}
            for m_name, vals in val_dict.items():
                if len(vals) > 0:
                    cat_summary[f"{m_name}_mean"] = round(float(np.mean(vals)), 4)
                    cat_summary[f"{m_name}_std"] = round(float(np.std(vals)), 4)
                    cat_summary[f"{m_name}_count"] = len(vals)
                else:
                    cat_summary[f"{m_name}_mean"] = None
                    cat_summary[f"{m_name}_std"] = None
                    cat_summary[f"{m_name}_count"] = 0
            summary[key][cat] = cat_summary

    return summary


# ==============================================================================
# 11. PureEvaluator High-Level Interface
# ==============================================================================

class PureEvaluator:
    """Unified High-Level Pure Evaluator for Milestone M5.
    
    Guarantees:
    - 100% Stateless & Pure: Completely detached from trainers, models, and optimizers.
    - Direct integration with Stage S10 (Evaluation) and Stage S11 (Report).
    """

    @staticmethod
    def evaluate_scan(
        score_map: np.ndarray,
        ground_truth_mask: np.ndarray,
        cad_objects: Optional[Sequence[GroundTruthObject]] = None,
        valid_mask: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        tolerance_px: float = 15.0,
        scan_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluates dense anomaly detection, segmentation, and object-level metrics for a single C-scan."""
        # 1. Dense metrics
        dense_res = evaluate_dense_anomaly(
            scores=score_map,
            ground_truth=ground_truth_mask,
            valid_mask=valid_mask,
            threshold=threshold,
        )

        # 2. Extract candidate detections
        th = threshold if threshold is not None else (dense_res.threshold or 0.5)
        candidates = extract_candidates_from_scores(
            score_map=score_map,
            threshold=th,
            min_separation_px=7,
            scan_id=scan_id,
        )

        # 3. Ground-truth objects
        gt_objs: List[GroundTruthObject] = []
        if cad_objects is not None and len(cad_objects) > 0:
            gt_objs = list(cad_objects)
        else:
            gt_objs = extract_objects_from_mask(ground_truth_mask, min_area_px=1, scan_id=scan_id)

        # 4. Hungarian matching
        match_res = match_objects_hungarian(
            candidates=candidates,
            ground_truths=gt_objs,
            tolerance_distance=tolerance_px,
        )

        return {
            "scan_id": scan_id,
            "dense": dense_res.to_dict(),
            "candidates_count": len(candidates),
            "gt_objects_count": len(gt_objs),
            "object_match": match_res.to_dict(),
            "roc_auc": dense_res.roc_auc,
            "pr_auc": dense_res.pr_auc,
            "max_f1": dense_res.max_f1,
            "cnr": dense_res.cnr,
            "iou": dense_res.iou,
            "dice": dense_res.dice,
            "object_recall": match_res.recall,
            "object_precision": match_res.precision,
            "object_f1": match_res.f1,
            "false_alarms": match_res.fp,
            "missed_objects": match_res.fn,
            "mean_localization_error": match_res.mean_localization_error,
        }

    @staticmethod
    def evaluate_dataset_froc(
        score_maps_by_scan: Dict[str, np.ndarray],
        cad_objects_by_scan: Dict[str, Sequence[GroundTruthObject]],
        milestones: Sequence[float] = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
        tolerance_px: float = 15.0,
    ) -> FROCCurveResult:
        """Computes FROC across an entire evaluation dataset."""
        return compute_froc_curve(
            candidates_or_scores_by_scan=score_maps_by_scan,
            ground_truths_by_scan=cad_objects_by_scan,
            milestones=milestones,
            tolerance_distance=tolerance_px,
        )

    @staticmethod
    def evaluate_sizing(
        y_true_mm: Sequence[float],
        y_pred_mm: Sequence[Optional[float]],
        is_detected: Optional[Sequence[bool]] = None,
        baseline_median: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Evaluates Hurdle continuous sizing and size-success curves."""
        sz_res = evaluate_hurdle_sizing(
            y_true_mm=y_true_mm,
            y_pred_mm=y_pred_mm,
            is_detected=is_detected,
            baseline_median=baseline_median,
        )

        det_flags = is_detected if is_detected is not None else [
            (p is not None and np.isfinite(p) and p > 0.0) for p in y_pred_mm
        ]

        sc_res = compute_size_success_curve(
            y_true_mm=y_true_mm,
            y_pred_mm=y_pred_mm,
            is_detected=det_flags,
        )

        return {
            "sizing_metrics": sz_res.to_dict(),
            "size_success_curves": sc_res.to_dict(),
        }


# Stable public names referenced by the V3 work order and earlier handoffs.
# Keep the canonical implementations above as the single source of behavior.
compute_anomaly_detection_metrics = evaluate_dense_anomaly
compute_hurdle_sizing_metrics = evaluate_hurdle_sizing
compute_size_success_curves = compute_size_success_curve


def compute_object_ap_froc(
    candidates_by_scan: Dict[str, Sequence[ObjectCandidate]],
    ground_truths_by_scan: Dict[str, Sequence[GroundTruthObject]],
    tolerance_distance: float = 15.0,
    iou_threshold: Optional[float] = None,
    milestones: Sequence[float] = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
    n_thresholds: int = 100,
) -> Dict[str, Any]:
    """Compatibility API returning the canonical object AP and FROC results."""
    object_ap = compute_confidence_ranked_object_ap(
        candidates_by_scan=candidates_by_scan,
        ground_truths_by_scan=ground_truths_by_scan,
        tolerance_distance=tolerance_distance,
        iou_threshold=iou_threshold,
    )
    froc = compute_froc_curve(
        candidates_or_scores_by_scan=candidates_by_scan,
        ground_truths_by_scan=ground_truths_by_scan,
        milestones=milestones,
        tolerance_distance=tolerance_distance,
        n_thresholds=n_thresholds,
    )
    return {"object_ap": object_ap, "froc": froc}
