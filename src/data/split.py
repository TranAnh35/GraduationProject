"""Metadata parsing và split k-axis (đường rebuild, duy nhất còn lại sau cắt tỉa 2026-12-17).

Luật: factorial đầy đủ 81 file = 3 sensor × 3 waveform × 3 liftoff × 3 specimen.
Miền nguồn cố định: sensor ∈ {Hall_Air_Core, Hall_Pot_Core}, waveform ∈
{Square, Gaussian}, liftoff ∈ {z1, z3}, specimen ∈ {Corrosion, Rivet_v1}
(16 file). `split_by_k` trả `source_pool` (16 file) và test (65 file) chia
theo số trục lệch k=1..4 (32/24/8/1); nó không chia source pool. Chọn siêu
tham số dùng `leave_one_cell_out(source_pool)`: 8 fold × (14 train / 2 val),
mỗi val là một ô condition chưa thấy. Train cuối cùng dùng cả 16 file.
Các protocol cũ (`cross_specimen`/`cross_condition` dạng train/val/test
riêng, shift files) đã bị xoá cùng các driver sinh ra chúng.
"""

import hashlib
import itertools
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Gốc repo: src/data/split.py -> parents[2]. Dùng cho fingerprint ổn định.
_REPO_ROOT = Path(__file__).resolve().parents[2]

# Thứ tự trục cố định: dùng cho tên nhóm, fingerprint và bảng báo cáo.
AXIS_ORDER: Tuple[str, ...] = ("sensor", "waveform", "liftoff", "specimen")

# Toàn bộ mức của factorial 81 = 3 × 3 × 3 × 3. Pin tường minh để lỗi metadata
# (một file lạc) làm split fail thay vì âm thầm tạo một ô mới.
AXIS_LEVELS: Dict[str, Tuple[str, ...]] = {
    "sensor": ("Hall_Air_Core", "Hall_Pot_Core", "TMR"),
    "waveform": ("Square", "Gaussian", "Chirp"),
    "liftoff": ("z1", "z2", "z3"),
    "specimen": ("Corrosion", "Rivet_v1", "Rivet_v2"),
}

# Miền nguồn duy nhất của đường rebuild.
BASE_LEVELS: Dict[str, Tuple[str, ...]] = {
    "sensor": ("Hall_Air_Core", "Hall_Pot_Core"),
    "waveform": ("Square", "Gaussian"),
    "liftoff": ("z1", "z3"),
    "specimen": ("Corrosion", "Rivet_v1"),
}

# Số file kỳ vọng theo k: 0=source_pool, rồi 32/24/8/1 (tổng 81).
EXPECTED_COUNTS_BY_K: Dict[int, int] = {0: 16, 1: 32, 2: 24, 3: 8, 4: 1}


def extract_file_metadata(file_path: str) -> Dict[str, str]:
    """Trích sensor, specimen, waveform, liftoff từ đường dẫn file TDMS."""
    p = file_path.replace("\\", "/")

    sensor = "unknown"
    if "Hall_Air_Core" in p or "HallAirCore" in p:
        sensor = "Hall_Air_Core"
    elif "Hall_Pot_Core" in p or "HallPotCore" in p:
        sensor = "Hall_Pot_Core"
    elif "TMR" in p:
        sensor = "TMR"

    specimen = "unknown"
    if "Corrosion" in p:
        specimen = "Corrosion"
    elif "Rivet_v1" in p or "/Rivet/" in p:
        specimen = "Rivet_v1"
    elif "Rivet_v2" in p or "Mixed" in p:
        specimen = "Rivet_v2"

    waveform = "unknown"
    p_lower = p.lower()
    if "chirp" in p_lower:
        waveform = "Chirp"
    elif "gauss" in p_lower:
        waveform = "Gaussian"
    elif "square" in p_lower:
        waveform = "Square"

    liftoff = "unknown"
    if "_z1" in p_lower or "z1mm" in p_lower or "z1_" in p_lower:
        liftoff = "z1"
    elif "_z2" in p_lower or "z2mm" in p_lower or "z2_" in p_lower:
        liftoff = "z2"
    elif "_z3" in p_lower or "z3mm" in p_lower or "z3_" in p_lower:
        liftoff = "z3"

    return {
        "file_path": file_path,
        "sensor": sensor,
        "specimen": specimen,
        "waveform": waveform,
        "liftoff": liftoff,
    }


def _normalise_path(path: str) -> str:
    """Đường dẫn tương đối repo, dạng POSIX; fingerprint không phụ thuộc chỗ checkout."""
    candidate = Path(path)
    try:
        candidate = candidate.resolve().relative_to(_REPO_ROOT)
    except (ValueError, OSError):
        pass
    return candidate.as_posix()


def _path_fingerprint(paths: Sequence[str]) -> str:
    """sha256 trên danh sách đường dẫn đã chuẩn hoá; phát hiện membership drift."""
    digest = hashlib.sha256()
    for path in sorted(_normalise_path(p) for p in paths):
        digest.update(path.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def split_by_k(file_list: Sequence[str]) -> Dict[str, object]:
    """Chia 81 file thành `source_pool` (16) và test theo số trục lệch k (32/24/8/1).

    Kiểm tra cứng: đủ 4 trường metadata thuộc `AXIS_LEVELS`, tập ô quan sát
    được == tích Đề-các 3×3×3×3, số file theo k khớp `EXPECTED_COUNTS_BY_K`.
    Trả dict JSON-friendly; `fingerprint` là sha256 của toàn bộ membership.
    """
    if not file_list:
        raise ValueError("file_list rỗng")

    cells: Dict[Tuple[str, ...], str] = {}
    for fp in file_list:
        meta = extract_file_metadata(fp)
        unknown = {axis: meta[axis] for axis in AXIS_ORDER if meta[axis] not in AXIS_LEVELS[axis]}
        if unknown:
            raise ValueError(f"Metadata không hợp lệ cho {fp}: {unknown}")
        key = tuple(meta[axis] for axis in AXIS_ORDER)
        if key in cells:
            raise ValueError(f"Ô factorial trùng {key}: {cells[key]} và {fp}")
        cells[key] = fp

    expected = set(itertools.product(*(AXIS_LEVELS[axis] for axis in AXIS_ORDER)))
    observed = set(cells)
    if observed != expected:
        raise ValueError(
            "Inventory không đúng factorial 81 ô: "
            f"thiếu={len(expected - observed)}, thừa={len(observed - expected)}"
        )

    source_pool: List[str] = []
    groups: Dict[int, Dict[str, List[str]]] = OrderedDict()
    for key, fp in cells.items():
        axes = tuple(
            axis for axis, value in zip(AXIS_ORDER, key) if value not in BASE_LEVELS[axis]
        )
        if not axes:
            source_pool.append(fp)
            continue
        groups.setdefault(len(axes), {}).setdefault("+".join(axes), []).append(fp)

    counts: Dict[str, int] = {"source_pool": len(source_pool)}
    for k in sorted(groups):
        counts[f"k={k}"] = sum(len(fps) for fps in groups[k].values())

    got_by_k = {0: len(source_pool)}
    for k in EXPECTED_COUNTS_BY_K:
        if k:
            got_by_k[k] = sum(len(fps) for fps in groups.get(k, {}).values())
    if got_by_k != EXPECTED_COUNTS_BY_K:
        raise AssertionError(
            f"Số file theo k lệch kỳ vọng: {got_by_k} != {EXPECTED_COUNTS_BY_K}"
        )

    test_by_specimen: Dict[str, List[str]] = {}
    for k in groups:
        for fps in groups[k].values():
            for fp in fps:
                specimen = extract_file_metadata(fp)["specimen"]
                test_by_specimen.setdefault(specimen, []).append(fp)

    return {
        "protocol": "k_axis_holdout",
        "axis_order": list(AXIS_ORDER),
        "base_levels": {axis: list(levels) for axis, levels in BASE_LEVELS.items()},
        "n_files": len(cells),
        "source_pool": sorted(source_pool),
        "test": {
            f"k={k}": sorted(fp for fps in groups[k].values() for fp in fps)
            for k in sorted(groups)
        },
        "test_groups": {
            f"k={k}": {label: sorted(fps) for label, fps in sorted(groups[k].items())}
            for k in sorted(groups)
        },
        "test_by_single_axis": {
            label: sorted(fps) for label, fps in sorted(groups.get(1, {}).items())
        },
        "test_by_specimen": {
            specimen: sorted(fps) for specimen, fps in sorted(test_by_specimen.items())
        },
        "counts": counts,
        "fingerprint": _path_fingerprint(list(file_list)),
    }


def leave_one_cell_out(source_pool: Sequence[str]) -> List[Dict[str, object]]:
    """8 fold trên source pool: mỗi fold giữ 1 ô `(sensor, waveform, liftoff)` = 2 file.

    Val có tổ hợp condition chưa thấy nhưng mọi mức của mọi trục đều đã thấy. Dùng cho
    early stop và chọn siêu tham số; không chạm test.
    """
    if not source_pool:
        raise ValueError("source_pool rỗng")

    cells: Dict[Tuple[str, str, str], List[str]] = {}
    for fp in source_pool:
        meta = extract_file_metadata(fp)
        cell = (meta["sensor"], meta["waveform"], meta["liftoff"])
        cells.setdefault(cell, []).append(fp)

    if len(cells) != 8:
        raise ValueError(f"source pool phải có đúng 8 ô condition, nhận {len(cells)}")

    folds: List[Dict[str, object]] = []
    for index, cell in enumerate(sorted(cells)):
        val = sorted(cells[cell])
        train = sorted(
            fp for other, fps in cells.items() if other != cell for fp in fps
        )
        if len(val) != 2 or len(train) != 14:
            raise AssertionError(
                f"Fold {index} phải là 14 train / 2 val, nhận {len(train)} / {len(val)}"
            )
        folds.append(
            {
                "fold": index,
                "val_cell": dict(zip(("sensor", "waveform", "liftoff"), cell)),
                "train": train,
                "val": val,
                "val_fingerprint": _path_fingerprint(val),
            }
        )
    return folds
