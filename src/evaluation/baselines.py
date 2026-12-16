"""Baseline vật lý cho PECT, không học từ nhãn.

Ba baseline, theo `docs/DESIGN.md` §6.4:

| Mã | Định nghĩa | Trả lời |
|---|---|---|
| B1 | `filtered_ptp`: lọc thông thấp zero-phase + trừ offset đầu + peak-to-peak | chuẩn NDT hiện có |
| B2 | `filtered_ptp - median_background_2d` | "trừ nền" đã đủ chưa |
| B3 | tần suất defect của train theo specimen, làm mịn Gaussian | mô hình có nhớ layout không |

B1/B2 tính trên từng pixel của C-scan `[H, W, T]`, không cần model. B3 chỉ dùng nhãn
**train**; với specimen chưa thấy (Rivet_v2) nó dùng prior gộp của train, và đó chính là
phép thử "học layout" chứ không phải một baseline công bằng.

Tham số lọc lấy đúng giá trị cũ (`src/evaluation/raw_signal_features.py:56-58`) để B1 là
baseline tái lập được, không phải một biến thể mới.
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import butter, sosfiltfilt

from src.data.background import median_background_2d

LPF_CUTOFF = 0.15
LPF_ORDER = 2
PRIOR_SIGMA_PX = 5.0


def filter_cscan_waveforms(
    cscan: np.ndarray,
    cutoff: float = LPF_CUTOFF,
    order: int = LPF_ORDER,
    subtract_baseline: bool = True,
) -> np.ndarray:
    """Lọc Butterworth zero-phase dọc trục thời gian, trừ offset DC đầu.

    `cscan`: `[H, W, T]`. Trừ `cscan[..., 0:1]` trước và sau lọc để bỏ offset của bộ
    thu, không bỏ biên độ tương đối (defect là thay đổi biên độ, xem `docs/DESIGN.md` K1).
    """
    H, W, T = np.asarray(cscan).shape
    data = np.asarray(cscan, dtype=np.float32)

    if subtract_baseline:
        data = data - data[:, :, :1]

    sos = butter(order, cutoff, btype="lowpass", output="sos")
    flat = data.reshape(-1, T)
    filtered = sosfiltfilt(sos, flat, axis=-1).reshape(H, W, T)

    if subtract_baseline:
        filtered = filtered - filtered[:, :, :1]

    return filtered.astype(np.float32)


def filtered_ptp(cscan: np.ndarray) -> np.ndarray:
    """Baseline B1: peak-to-peak của waveform đã lọc, `[H, W]`."""
    filt = filter_cscan_waveforms(cscan)
    return np.ptp(filt, axis=-1).astype(np.float32)


def raw_ptp(cscan: np.ndarray) -> np.ndarray:
    """Peak-to-peak thô, chỉ dùng để so và để chẩn đoán."""
    return np.ptp(np.asarray(cscan), axis=-1).astype(np.float32)


def robust_z(score: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Chuẩn hoá theo trung vị/MAD của chính scan (label-free, đơn điệu).

    Đơn điệu nên không đổi AP/AUC trong một scan; chỉ làm ngưỡng fit trên train
    chuyển được sang scan khác.
    """
    arr = np.asarray(score, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad
    if scale <= eps:
        scale = float(np.std(arr))
    if scale <= eps:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - med) / scale).astype(np.float32)


def b1_filtered_ptp(cscan: np.ndarray, normalise: bool = True) -> np.ndarray:
    """Score baseline B1."""
    score = filtered_ptp(cscan)
    return robust_z(score) if normalise else score


def b2_local_contrast(
    cscan: np.ndarray,
    window: int = 15,
    normalise: bool = True,
) -> np.ndarray:
    """Score baseline B2: B1 trừ nền trung vị không gian."""
    score = filtered_ptp(cscan)
    score = score - median_background_2d(score, size=window)
    return robust_z(score) if normalise else score


def _defect_frequency(masks: Sequence[np.ndarray]) -> np.ndarray:
    """Tần suất pixel defect trên các mask, bỏ qua nhãn ignore `-1`."""
    if not masks:
        raise ValueError("cần ít nhất một mask để dựng prior")
    shape = np.asarray(masks[0]).shape
    acc = np.zeros(shape, dtype=np.float64)
    for mask in masks:
        arr = np.asarray(mask)
        if arr.shape != shape:
            raise ValueError(f"mask shape {arr.shape} khác {shape}")
        acc += (arr == 1).astype(np.float64)
    return acc / float(len(masks))


def coordinate_prior_maps(
    gt_by_specimen: Mapping[str, Sequence[np.ndarray]],
    sigma_px: float = PRIOR_SIGMA_PX,
) -> Dict[str, object]:
    """B3: prior toạ độ theo specimen, làm mịn Gaussian.

    Trả `{"by_specimen": {specimen: [H, W]}, "pooled": [H, W]}`. `pooled` là trung bình
    của các prior đã có, dùng cho specimen chưa thấy.
    """
    if sigma_px <= 0:
        raise ValueError("sigma_px phải > 0")
    by_specimen: Dict[str, np.ndarray] = {}
    for specimen, masks in gt_by_specimen.items():
        freq = _defect_frequency(masks)
        by_specimen[specimen] = ndi.gaussian_filter(freq, sigma=sigma_px, mode="nearest").astype(np.float32)
    if not by_specimen:
        raise ValueError("gt_by_specimen rỗng")
    pooled = np.mean(np.stack(list(by_specimen.values()), axis=0), axis=0).astype(np.float32)
    return {"by_specimen": by_specimen, "pooled": pooled}


def prior_for(priors: Mapping[str, object], specimen: str) -> np.ndarray:
    """Prior của specimen nếu có, ngược lại prior gộp (specimen chưa thấy)."""
    by_specimen = priors["by_specimen"]
    assert isinstance(by_specimen, dict)
    return by_specimen.get(specimen, priors["pooled"])  # type: ignore[return-value]


def extract_all_raw_heatmaps(
    cscan: np.ndarray,
    lpf_cutoff: float = LPF_CUTOFF,
    lpf_order: int = LPF_ORDER,
) -> Dict[str, np.ndarray]:
    """Hai heatmap gốc: `ptp` thô và `filtered_ptp` (B1). Dùng cho chẩn đoán/plot."""
    filt = filter_cscan_waveforms(cscan, cutoff=lpf_cutoff, order=lpf_order, subtract_baseline=True)
    return {
        "ptp": np.ptp(np.asarray(cscan), axis=-1).astype(np.float32),
        "filtered_ptp": np.ptp(filt, axis=-1).astype(np.float32),
    }


def threshold_from_sound(
    scores: Iterable[np.ndarray],
    sound_masks: Iterable[np.ndarray],
    fpr: float = 0.05,
) -> float:
    """Ngưỡng = phân vị `1 - fpr` của score trên pixel sound của train.

    Chỉ dùng cho baseline không học (B1/B2). Nhãn chỉ được đọc ở đây, trên train.
    """
    if not 0.0 < fpr < 1.0:
        raise ValueError(f"fpr phải trong (0, 1), nhận {fpr}")
    pooled = []
    for score, mask in zip(scores, sound_masks):
        arr = np.asarray(score)
        sound = np.asarray(mask) == 0
        pooled.append(arr[sound])
    if not pooled:
        raise ValueError("không có score nào để fit ngưỡng")
    values = np.concatenate(pooled)
    if values.size == 0:
        raise ValueError("không có pixel sound nào để fit ngưỡng")
    return float(np.quantile(values, 1.0 - fpr))
