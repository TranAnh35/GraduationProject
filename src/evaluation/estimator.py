"""Evaluator duy nhất cho PECT: metric dense theo pixel.

Hợp đồng:

1. **Pure evaluator.** Chỉ nhận numpy array; không import `torch`, không optimizer,
   không trainer. Một file test độc lập có thể chạy module này mà không cần model.
2. **Không tự chọn ngưỡng.** Ngưỡng do protocol quyết định: phân vị `1 - FPR` của score
   trên pixel sound của train. Otsu bị loại (`docs/DESIGN.md` phụ lục A.2): histogram bị nền
   chi phối (99.5%) nên không lưỡng đỉnh, và Otsu trên scan calibration có defect làm
   lớp foreground bị nhiễm.
3. **Nhãn ignore.** GT `-1` hoặc NaN bị loại trước mọi phép tính; `n_ignore` được báo lại.
4. **AP chuẩn hoá.** `ap` là average precision trên nhãn thật, `ap_chance` là prevalence;
   `ap_ratio = ap / ap_chance` là con số so sánh được giữa các specimen có prevalence
   khác nhau (0.75% / 1.24% / 2.89%).

Ngưỡng Otsu, object AP, FROC và sizing đã bị xoá khỏi evaluator: không nằm trong câu hỏi
của G0 và không có baseline nào để so.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

# Số lần resample cho khoảng tin cậy. Cố định seed để bảng tái lập được.
BOOTSTRAP_ROUNDS = 1000
BOOTSTRAP_SEED = 0


@dataclass
class DenseEvaluationResult:
    """Kết quả dense trên một scan."""

    roc_auc: Optional[float]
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
    threshold: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_percentile_thresholds(
    values: Union[np.ndarray, Sequence[float]],
    percentiles: Sequence[float] = (95.0, 99.0, 99.5),
) -> Dict[str, float]:
    """Tính ngưỡng phân vị trên score, không dùng nhãn."""
    vals = np.asarray(values).reshape(-1).astype(np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return {f"p{int(p) if float(p).is_integer() else p}": 0.5 for p in percentiles}
    res: Dict[str, float] = {}
    for p in percentiles:
        p_val = float(np.percentile(vals, p))
        key = f"p{int(p)}" if float(p).is_integer() else f"p_{p}"
        res[key] = p_val
    return res


def compute_cnr(
    scores: np.ndarray,
    ground_truth: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> Optional[float]:
    """Contrast-to-noise ratio giữa lớp defect và lớp sound.

    `CNR = |mean_def - mean_snd| / sqrt(0.5 * (var_def + var_snd) + eps)`.
    Trả `None` nếu một trong hai lớp rỗng.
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
    """F1 lớn nhất trên lưới phân vị của score.

    Trả `(max_f1, threshold)` hoặc `(None, None)` nếu không có nhãn dương hợp lệ.
    Không dùng để chọn ngưỡng vận hành: ngưỡng do protocol ấn định (xem docstring module).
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

    candidates = np.percentile(s_v, np.linspace(0.1, 99.9, n_thresholds))
    best_f1 = -1.0
    best_tau = float(candidates[0])

    pos_mask = y_v == 1
    neg_mask = y_v == 0

    for tau in candidates:
        pred_pos = s_v >= tau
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
    """Metric nhị phân tại một ngưỡng cho trước (IoU, Dice, precision, recall, FPR).

    Quy ước zero-denominator: nếu không có TP, FP, FN nào thì IoU = Dice = 1.0
    (đồng nhất với "không có gì để sai"), khác sklearn `zero_division=0`. Quy ước
    này bị pin bởi `tests/test_metric_differential.py`.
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

    iou_denom = tp + fp + fn
    if iou_denom == 0:
        iou = 1.0 if (tp == 0 and fp == 0 and fn == 0) else 0.0
    else:
        iou = float(tp / iou_denom)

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
    threshold: float,
    valid_mask: Optional[np.ndarray] = None,
) -> DenseEvaluationResult:
    """Chấm một scan dense tại ngưỡng `threshold`.

    `threshold` là bắt buộc: evaluator không được tự chọn ngưỡng từ chính dữ liệu
    đang chấm (xem docstring module).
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
            roc_auc=None, average_precision=None, ap_chance=0.0,
            max_f1=None, max_f1_threshold=None, cnr=None, iou=None, dice=None,
            precision=None, recall=None, fpr=None, n_total=n_total, n_valid=0,
            n_ignore=n_ignore, n_positive=0, n_negative=0, has_both_classes=False,
            threshold=float(threshold),
        )

    y_eval = flat_y[is_valid].astype(np.int64)
    s_eval = flat_s[is_valid]

    n_pos = int(np.sum(y_eval == 1))
    n_neg = int(np.sum(y_eval == 0))
    has_both = (n_pos > 0) and (n_neg > 0)
    ap_chance = float(n_pos / n_valid)

    roc_auc: Optional[float] = None
    ap: Optional[float] = None
    if has_both:
        try:
            roc_auc = round(float(roc_auc_score(y_eval, s_eval)), 4)
        except Exception:
            roc_auc = None
        try:
            ap = round(float(average_precision_score(y_eval, s_eval)), 4)
        except Exception:
            ap = None

    cnr = compute_cnr(s_eval, y_eval)
    if cnr is not None:
        cnr = round(cnr, 3)

    max_f1, max_f1_th = compute_max_f1(s_eval, y_eval)
    if max_f1 is not None:
        max_f1 = round(max_f1, 4)
    if max_f1_th is not None:
        max_f1_th = round(max_f1_th, 4)

    seg_metrics = compute_dense_segmentation_metrics(
        s_eval, y_eval, threshold=float(threshold)
    )

    return DenseEvaluationResult(
        roc_auc=roc_auc,
        average_precision=ap,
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
        threshold=float(threshold),
    )


@dataclass(frozen=True)
class ScanEvaluation:
    """Một dòng của bảng kết quả: một scan × một score map × một ngưỡng."""

    scan_id: str
    specimen: str
    method: str
    k: int
    axes: str
    ap: Optional[float]
    ap_chance: float
    ap_ratio: Optional[float]
    auc: Optional[float]
    pod: Optional[float]
    fpr: Optional[float]
    iou: Optional[float]
    dice: Optional[float]
    threshold: float
    n_positive: int
    n_valid: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_scan(
    scores: np.ndarray,
    ground_truth: np.ndarray,
    threshold: float,
    *,
    scan_id: str = "",
    specimen: str = "",
    method: str = "",
    k: int = 0,
    axes: str = "",
) -> ScanEvaluation:
    """Chấm một scan và trả về đúng các cột dùng trong báo cáo.

    `pod` là recall tại ngưỡng (xác suất phát hiện pixel defect), `fpr` là tỉ lệ báo
    nhầm trên pixel sound. Hai cột này chỉ có nghĩa khi ngưỡng được fit trên train.
    """
    result = evaluate_dense_anomaly(scores, ground_truth, threshold=threshold)
    ap = result.average_precision
    chance = result.ap_chance
    ap_ratio = round(ap / chance, 4) if (ap is not None and chance > 0) else None
    return ScanEvaluation(
        scan_id=scan_id,
        specimen=specimen,
        method=method,
        k=int(k),
        axes=axes,
        ap=ap,
        ap_chance=chance,
        ap_ratio=ap_ratio,
        auc=result.roc_auc,
        pod=result.recall,
        fpr=result.fpr,
        iou=result.iou,
        dice=result.dice,
        threshold=float(threshold),
        n_positive=result.n_positive,
        n_valid=result.n_valid,
    )


def bootstrap_ci(
    values: Sequence[Optional[float]],
    *,
    rounds: int = BOOTSTRAP_ROUNDS,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Trung bình + khoảng tin cậy percentile trên các file (đơn vị độc lập là scan)."""
    clean = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if clean.size == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    if clean.size == 1:
        return {"n": 1, "mean": float(clean[0]), "lo": None, "hi": None}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, clean.size, size=(rounds, clean.size))
    means = clean[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "n": int(clean.size),
        "mean": float(clean.mean()),
        "lo": float(lo),
        "hi": float(hi),
    }


SUMMARY_FIELDS = ("ap", "ap_ratio", "auc", "pod", "fpr", "iou")


def summarise(records: Sequence[ScanEvaluation]) -> Dict[str, Any]:
    """Gộp nhiều scan thành một dòng bảng, kèm CI cho từng metric."""
    out: Dict[str, Any] = {"n_scans": len(records)}
    for field in SUMMARY_FIELDS:
        out[field] = bootstrap_ci([getattr(r, field) for r in records])
    return out
