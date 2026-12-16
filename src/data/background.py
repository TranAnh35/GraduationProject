"""Ước lượng nền cục bộ cho C-scan PECT.

Hai mức, dùng cho hai việc khác nhau:

1. `local_background` / `local_contrast` — mức **waveform**: tại mỗi pixel, nền là
   trung vị 25 probe của topology sao đồng tâm (bán kính 1/3/7 px). Đây là phép trừ
   nền dùng trong token (G1). Trung vị bền với defect: defect lớn nhất chiếm 2.9% diện
   tích specimen, nên trong 25 probe gần như luôn có đa số là sound.
2. `median_background_2d` — mức **score map**: trung vị không gian trên ảnh ptp, dùng
   cho baseline B2 ở G0. Cùng thang không gian với sao (đường kính 15 px).

Không có tham số nào học từ nhãn: cả hai phép đều label-free.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy import ndimage as ndi

# Bán kính topology sao đồng tâm, đơn vị pixel (khớp `src/data/topologies.py:46`).
STAR_RADII: Tuple[int, int, int] = (1, 3, 7)

# Cửa sổ trung vị cho score map: đường kính ngoài của sao (2 * 7 + 1).
SCORE_WINDOW_PX = 2 * max(STAR_RADII) + 1


def star_offsets(radii: Tuple[int, int, int] = STAR_RADII) -> np.ndarray:
    """25 offset (dr, dc) của topology sao: tâm + 3 vòng × 8 hướng."""
    offsets = [(0, 0)]
    for r in radii:
        offsets.extend([
            (r, 0), (-r, 0), (0, r), (0, -r),
            (r, r), (r, -r), (-r, r), (-r, -r),
        ])
    out = np.asarray(offsets, dtype=np.int64)
    if out.shape != (25, 2):
        raise AssertionError(f"star topology phải có 25 offset, nhận {out.shape}")
    return out


def _validate_cscan(cscan: np.ndarray) -> np.ndarray:
    arr = np.asarray(cscan)
    if arr.ndim != 3:
        raise ValueError(f"cscan phải là [H, W, T], nhận shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("cscan chứa NaN/Inf; nền cục bộ không xác định")
    return arr.astype(np.float32, copy=False)


def local_background(
    cscan: np.ndarray,
    offsets: Optional[np.ndarray] = None,
    block_rows: int = 32,
) -> np.ndarray:
    """Trung vị 25 probe tại mỗi pixel → `[H, W, T]`.

    Chạy theo block hàng để không cấp phát `[25, H, W, T]` (933 MB ở 270×270×128).
    """
    arr = _validate_cscan(cscan)
    offs = star_offsets() if offsets is None else np.asarray(offsets, dtype=np.int64)
    if offs.shape != (25, 2):
        raise ValueError(f"offsets phải là [25, 2], nhận {offs.shape}")
    if block_rows < 1:
        raise ValueError("block_rows phải >= 1")

    H, W, T = arr.shape
    pad = int(np.max(np.abs(offs))) or 1
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    cols = np.arange(W)[None, :] + pad

    out = np.empty_like(arr)
    for start in range(0, H, block_rows):
        end = min(start + block_rows, H)
        rows = np.arange(start, end)[:, None] + pad
        stack = np.stack(
            [padded[rows + dr, cols + dc] for dr, dc in offs],
            axis=0,
        )
        out[start:end] = np.median(stack, axis=0)
    return out


def local_contrast(
    cscan: np.ndarray,
    offsets: Optional[np.ndarray] = None,
    block_rows: int = 32,
) -> np.ndarray:
    """`cscan - local_background(cscan)` — phần dư sau khi bỏ nền cục bộ."""
    arr = _validate_cscan(cscan)
    return arr - local_background(arr, offsets=offsets, block_rows=block_rows)


def median_background_2d(score: np.ndarray, size: int = SCORE_WINDOW_PX) -> np.ndarray:
    """Trung vị không gian của một score map 2D, biên phản xạ."""
    arr = np.asarray(score)
    if arr.ndim != 2:
        raise ValueError(f"score phải là [H, W], nhận shape {arr.shape}")
    if size % 2 == 0 or size < 3:
        raise ValueError(f"size phải là số lẻ >= 3, nhận {size}")
    return ndi.median_filter(arr.astype(np.float32), size=size, mode="reflect")
