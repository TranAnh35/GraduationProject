"""Preprocessing canonical cho đường rebuild: TDMS -> C-scan [270, 270, 128].

Pipeline duy nhất (theo đúng thứ tự code chạy):
    read_tdms_1d_waveforms -> linear_time_resample(128)
    -> lowpass Butterworth 2500Hz/25600Hz/order4 -> normalize_global_peak
    -> reshape [300,300,128] -> transform_cscan (rotate/flip/crop theo CSV)

Transform hình học đọc từ `data/ground_truth/raw_tdms_rotate_crop.csv`:
rotate 90°k, flip_lr/flip_ud, crop viền (mặc định 15px từ dòng `__global__`).
Match file->dòng CSV theo 3 mức: basename -> timestamp `YYYYMMDD_HHMMSS` ->
stem (basename bỏ timestamp; cần cho file có timestamp trong CSV bị ghi sai,
vd `hall_aircore_mixed_..._z3` — CSV ghi `20260125_215815` ≈ timestamp z1+3s
trong khi file thật là `20260126_094628`). Không match được -> ValueError
(fail-closed, giống hành vi cũ).

`preprocess_file` là contract public cho mọi caller (train dataset, đo
premise, downstream sau này) — không caller nào được tự lắp lại pipeline.
"""

import csv
import os
import re
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .waveform_io import (
    apply_lowpass_filter,
    linear_time_resample,
    normalize_global_peak,
    read_tdms_1d_waveforms,
)

DEFAULT_TRANSFORM_CSV = "data/ground_truth/raw_tdms_rotate_crop.csv"
_TIMESTAMP_RE = re.compile(r"(\d{8})_(\d{6})")
_STEM_RE = re.compile(r"_\d{8}_\d{6}(\.tdms)?$")


def _stem_of(basename: str) -> str:
    """Tên file bỏ đuôi `.tdms` và timestamp `YYYYMMDD_HHMMSS` cuối cùng."""
    return _STEM_RE.sub("", basename.removesuffix(".tdms"))


def resolve_transform_csv_path(csv_path: Optional[str] = None) -> Path:
    """Đường dẫn CSV transform: tham số tường minh -> env -> mặc định trong repo."""
    if csv_path:
        p = Path(csv_path)
        if p.is_file():
            return p.resolve()
        repo = Path(__file__).resolve().parents[2] / csv_path
        if repo.is_file():
            return repo.resolve()
        raise FileNotFoundError(f"Transform CSV không tồn tại: {csv_path}")

    env_path = os.environ.get("PECT_TRANSFORM_CSV")
    if env_path and Path(env_path).is_file():
        return Path(env_path).resolve()

    default = Path(__file__).resolve().parents[2] / DEFAULT_TRANSFORM_CSV
    if default.is_file():
        return default
    raise FileNotFoundError(
        f"Không tìm thấy {DEFAULT_TRANSFORM_CSV}; truyền transform_csv tường minh."
    )


def load_transform_table(csv_path: Optional[str] = None) -> Dict[str, Dict]:
    """Đọc CSV thành bảng tra cứu.

    Trả `{"by_name": {basename: params}, "by_timestamp": {ts: basename},
    "by_stem": {stem: [basename]}}`. Dòng `__global__` cung cấp crop mặc định
    cho các dòng thiếu field crop.
    """
    path = resolve_transform_csv_path(csv_path)
    default_crop = {"crop_top": 15, "crop_bottom": 15, "crop_left": 15, "crop_right": 15}
    by_name: Dict[str, Dict] = {}
    by_timestamp: Dict[str, str] = {}
    by_stem: Dict[str, list] = {}

    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            src = (row.get("source") or "").strip()
            if not src:
                continue
            if src == "__global__":
                for k in default_crop:
                    if row.get(k):
                        default_crop[k] = int(row[k])
                continue

            base = os.path.basename(src.replace("\\", "/"))
            by_name[base] = {
                "rotation_deg": int(row["rotation_deg"]) if row.get("rotation_deg") else 0,
                "flip_lr": int(row["flip_lr"]) if row.get("flip_lr") else 0,
                "flip_ud": int(row["flip_ud"]) if row.get("flip_ud") else 0,
                "crop_top": int(row["crop_top"]) if row.get("crop_top") else default_crop["crop_top"],
                "crop_bottom": int(row["crop_bottom"]) if row.get("crop_bottom") else default_crop["crop_bottom"],
                "crop_left": int(row["crop_left"]) if row.get("crop_left") else default_crop["crop_left"],
                "crop_right": int(row["crop_right"]) if row.get("crop_right") else default_crop["crop_right"],
                "source_key": src,
            }
            m = _TIMESTAMP_RE.search(base)
            if m:
                by_timestamp.setdefault(m.group(0), base)
            by_stem.setdefault(_stem_of(base), []).append(base)

    return {"by_name": by_name, "by_timestamp": by_timestamp, "by_stem": by_stem}


_TRANSFORM_TABLE: Optional[Dict[str, Dict]] = None


def get_transform_table(
    csv_path: Optional[str] = None, reset: bool = False
) -> Dict[str, Dict]:
    """Bảng transform dùng chung (cache) — dataset/driver không parse CSV lặp lại."""
    global _TRANSFORM_TABLE
    if _TRANSFORM_TABLE is None or reset:
        _TRANSFORM_TABLE = load_transform_table(csv_path)
    return _TRANSFORM_TABLE


def match_transform(file_path: str, table: Dict[str, Dict]) -> Dict:
    """Tra transform cho một file TDMS: basename -> timestamp -> stem.

    Trả bản copy của params kèm `match_strategy`/`source_key`. Không khớp ->
    ValueError (fail-closed: transform sai làm mất giá trị mọi đo lường sau đó).
    """
    base = os.path.basename(file_path.replace("\\", "/"))
    if base in table["by_name"]:
        t = dict(table["by_name"][base])
        t["match_strategy"] = "basename"
        return t

    m = _TIMESTAMP_RE.search(base)
    if m:
        hit = table["by_timestamp"].get(m.group(0))
        if hit is not None:
            t = dict(table["by_name"][hit])
            t["match_strategy"] = "timestamp"
            return t

    stem_hits = table["by_stem"].get(_stem_of(base), [])
    if len(stem_hits) == 1:
        t = dict(table["by_name"][stem_hits[0]])
        t["match_strategy"] = "stem"
        return t
    if len(stem_hits) > 1:
        raise ValueError(
            f"Stem '{_stem_of(base)}' khớp {len(stem_hits)} dòng CSV "
            f"cho '{file_path}': {stem_hits} — cần timestamp để phân biệt."
        )

    raise ValueError(
        f"Không có transform trong CSV cho '{file_path}' (basename='{base}'). "
        "Bổ sung dòng vào raw_tdms_rotate_crop.csv thay vì bỏ qua file."
    )


def transform_cscan(cscan: np.ndarray, params: Dict) -> np.ndarray:
    """Áp rotate/flip/crop lên C-scan [H, W, C] -> [270, 270, C] float32."""
    img = cscan.copy()
    k = (int(params["rotation_deg"]) // 90) % 4
    if k > 0:
        img = np.rot90(img, k=k, axes=(0, 1))
    if params["flip_lr"]:
        img = np.flip(img, axis=1)
    if params["flip_ud"]:
        img = np.flip(img, axis=0)
    sY, sX = img.shape[:2]
    cropped = img[
        params["crop_top"] : sY - params["crop_bottom"],
        params["crop_left"] : sX - params["crop_right"],
    ]
    return np.ascontiguousarray(cropped, dtype=np.float32)


def preprocess_file(
    file_path: str,
    temporal_samples: int = 128,
    transform_csv: Optional[str] = None,
    transform_table: Optional[Dict[str, Dict]] = None,
) -> np.ndarray:
    """Contract preprocessing public: TDMS -> C-scan canonical [270, 270, 128].

    Mọi caller (PairedPECTDataset, đo premise, inference/downstream sau này)
    phải đi qua hàm này để train/val/test/infer dùng chung một pipeline.
    """
    table = transform_table or get_transform_table(transform_csv)
    params = match_transform(file_path, table)

    raw = read_tdms_1d_waveforms(file_path, target_time_samples=500, raster_correction=True)
    resampled = linear_time_resample(raw, n_out=temporal_samples)
    lowpassed = apply_lowpass_filter(resampled, cutoff_hz=2500.0, fs=25600.0, order=4)
    normed = normalize_global_peak(lowpassed)

    grid_300 = normed[: 300 * 300].reshape(300, 300, temporal_samples)
    return transform_cscan(grid_300, params)
