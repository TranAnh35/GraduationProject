"""
Dataset splitting protocols and metadata parsing for PECT TDMS files.

Hai lớp split, không trộn lẫn:

A. Split **theo condition** (hàm cũ, `get_canonical_train_val_test_splits`): chia 81 file
   thành Train/Val/Test theo một `split_mode`. Đây là split của đường canonical cũ.

B. Split **theo số trục lệch k** (`split_by_k`, `leave_one_cell_out`): giữ nguyên một
   source pool 16 file (2 specimen × 2 sensor × 2 waveform × 2 liftoff) và chia 65 file
   còn lại theo số trục nằm ngoài miền nguồn. Đây là split của đường rebuild.

`split_by_k` KHÔNG chia source pool: nó trả `source_pool` (16 file) và `test` (65 file,
chia k=1..4). Chọn siêu tham số dùng `leave_one_cell_out(source_pool)`; train cuối cùng
dùng cả 16 file.

Hai protocol cũ (selected by `split_mode`):

1. 'cross_specimen' (legacy, default for backward compatibility):
   Base Domain = Sensor in [Hall_Air_Core, Hall_Pot_Core], Waveform in
   [Square, Gaussian], Liftoff in [z1, z3], Specimen in [Corrosion, Rivet_v1]
   -> 16 files (12 Train / 4 Val); the remaining 65 files are Test
   (TMR sensor, Chirp waveform, z2 liftoff, Rivet_v2 specimen).

2. 'cross_condition' (adaptation to the measurement condition):
   Base Domain additionally contains Rivet_v2 base-condition scans, i.e.
   2 sensors x 3 specimens x 2 waveforms x 2 liftoffs = 24 files.
   Train/Val is stratified by specimen: 6 Train + 2 Val per specimen
   (18 Train / 6 Val); the remaining 57 files are Test (TMR, Chirp or z2 on
   all three specimens). Both protocols are deterministic given `seed`.
"""

import hashlib
import itertools
import random
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

SPLIT_MODES = ("cross_specimen", "cross_condition")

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

# Số file kỳ vọng theo k cho từng split_mode, đã kiểm bằng mã hoá 2×2×2×2 / 3×3×3.
_EXPECTED_COUNTS: Dict[str, Dict[int, int]] = {
    "cross_specimen": {0: 16, 1: 32, 2: 24, 3: 8, 4: 1},
    "cross_condition": {0: 24, 1: 36, 2: 18, 3: 3},
}


# Specimens that belong to the source (Base) Domain under each protocol.
_BASE_SPECIMENS = {
    "cross_specimen": ("Corrosion", "Rivet_v1"),
    "cross_condition": ("Corrosion", "Rivet_v1", "Rivet_v2"),
}
_BASE_SENSORS = ("Hall_Air_Core", "Hall_Pot_Core")
_BASE_WAVEFORMS = ("Square", "Gaussian")
_BASE_LIFTOFFS = ("z1", "z3")

# Val files per specimen under the stratified 'cross_condition' protocol.
_VAL_PER_SPECIMEN = 2


@dataclass
class ConditionMetadata:
    file_path: str
    sensor: str
    specimen: str
    waveform: str
    liftoff: str


def check_split_mode(split_mode: str) -> str:
    """Validates a split-mode name so a typo cannot silently change the protocol."""
    if split_mode not in SPLIT_MODES:
        raise ValueError(f"Unknown split_mode '{split_mode}'; expected one of {SPLIT_MODES}.")
    return split_mode


def extract_file_metadata(file_path: str) -> Dict[str, str]:
    """
    Extracts sensor, specimen, waveform, and lift-off metadata from file path.
    """
    p = file_path.replace("\\", "/")

    # Sensor
    sensor = "unknown"
    if "Hall_Air_Core" in p or "HallAirCore" in p:
        sensor = "Hall_Air_Core"
    elif "Hall_Pot_Core" in p or "HallPotCore" in p:
        sensor = "Hall_Pot_Core"
    elif "TMR" in p:
        sensor = "TMR"

    # Specimen
    specimen = "unknown"
    if "Corrosion" in p:
        specimen = "Corrosion"
    elif "Rivet_v1" in p or "/Rivet/" in p:
        specimen = "Rivet_v1"
    elif "Rivet_v2" in p or "Mixed" in p:
        specimen = "Rivet_v2"

    # Waveform
    waveform = "unknown"
    p_lower = p.lower()
    if "chirp" in p_lower:
        waveform = "Chirp"
    elif "gauss" in p_lower:
        waveform = "Gaussian"
    elif "square" in p_lower:
        waveform = "Square"

    # Liftoff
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


def get_dataset_condition_metadata(file_path: str) -> ConditionMetadata:
    meta = extract_file_metadata(file_path)
    return ConditionMetadata(**meta)


def is_base_domain_file(meta: Dict[str, str], split_mode: str = "cross_specimen") -> bool:
    """
    Checks whether a file belongs to the Base (source) Domain.

    'cross_specimen' : Hall sensor, Square/Gaussian, z1/z3, Corrosion or Rivet_v1 (16 files).
    'cross_condition': same measurement conditions but all three specimens (24 files).
    """
    specimens = _BASE_SPECIMENS[check_split_mode(split_mode)]
    return (
        meta["sensor"] in _BASE_SENSORS and
        meta["waveform"] in _BASE_WAVEFORMS and
        meta["liftoff"] in _BASE_LIFTOFFS and
        meta["specimen"] in specimens
    )


def filter_base_domain_files(file_list: List[str], split_mode: str = "cross_specimen") -> List[str]:
    """Filters a list of file paths down to the Base Domain of the given protocol."""
    return [fp for fp in file_list if is_base_domain_file(extract_file_metadata(fp), split_mode)]


def _stratified_train_val(
    base_files: List[str],
    seed: int,
    val_per_specimen: int,
) -> Tuple[List[str], List[str]]:
    """Splits Base files into Train/Val keeping the specimen ratio identical.

    Each specimen contributes exactly `val_per_specimen` files to Val; the rest
    go to Train, so Train and Val have the same 1:1:1 specimen composition.
    Shuffling is seeded per specimen, hence deterministic and independent of the
    file ordering produced by glob().
    """
    by_specimen: Dict[str, List[str]] = {}
    for fp in base_files:
        by_specimen.setdefault(extract_file_metadata(fp)["specimen"], []).append(fp)

    train_files: List[str] = []
    val_files: List[str] = []
    for specimen in sorted(by_specimen):
        group = sorted(by_specimen[specimen])
        if len(group) <= val_per_specimen:
            raise ValueError(
                f"Specimen '{specimen}' has only {len(group)} Base-Domain file(s); "
                f"cannot hold out {val_per_specimen} for Val and keep at least one for Train."
            )
        random.Random(f"{seed}:{specimen}").shuffle(group)
        val_files.extend(group[:val_per_specimen])
        train_files.extend(group[val_per_specimen:])
    return sorted(train_files), sorted(val_files)


def get_canonical_train_val_test_splits(
    file_list: List[str],
    val_files_count: int = 4,
    seed: int = 42,
    split_mode: str = "cross_specimen",
    val_files_per_specimen: int = _VAL_PER_SPECIMEN,
) -> Dict[str, List[str]]:
    """
    Partitions the full TDMS dataset into deterministic Train/Val/Test splits.

    'cross_specimen': Base Domain (16 files) -> Train (12) / Val (`val_files_count`=4);
                      every non-Base file (TMR, Chirp, z2, Rivet_v2) -> Test (65).
    'cross_condition': Base Domain (24 files) -> Train (18) / Val (6), stratified by
                      specimen (`val_files_per_specimen`=2 each); every file with TMR,
                      Chirp or z2 on any specimen -> Test (57). `val_files_count` is
                      ignored in this mode because Val size is fixed per specimen.

    Returns:
        {"train": [...], "val": [...], "test": [...]} (all lists sorted).
    """
    check_split_mode(split_mode)
    base_files: List[str] = []
    test_files: List[str] = []
    for fp in file_list:
        if is_base_domain_file(extract_file_metadata(fp), split_mode):
            base_files.append(fp)
        else:
            test_files.append(fp)

    if split_mode == "cross_condition":
        train_files, val_files = _stratified_train_val(base_files, seed, val_files_per_specimen)
    else:
        rng = random.Random(seed)
        shuffled_base = sorted(base_files)
        rng.shuffle(shuffled_base)
        n_val = min(val_files_count, len(shuffled_base) // 4)
        val_files = sorted(shuffled_base[:n_val])
        train_files = sorted(shuffled_base[n_val:])

    return {
        "train": train_files,
        "val": val_files,
        "test": sorted(test_files),
    }


def get_canonical_shift_files(
    file_list: List[str],
    shift_mode: str,
    split_mode: str = "cross_specimen",
) -> Tuple[List[str], List[str]]:
    """
    Partitions files for a controlled single-variable domain adaptation scenario:
    - Source Domain: the entire Base Domain of `split_mode` (train + val).
    - Target Domain: expands ONLY one single condition, keeping the other three
      at their Base-Domain values:
      * 'cross_sensor':   Sensor == 'TMR'
      * 'cross_waveform': Waveform == 'Chirp'
      * 'cross_liftoff':  Liftoff == 'z2'
      * 'cross_specimen': Specimen == 'Rivet_v2' (only meaningful under
        split_mode='cross_specimen'; Rivet_v2 is part of the source domain
        under 'cross_condition').
    """
    check_split_mode(split_mode)
    if shift_mode == "cross_specimen" and split_mode == "cross_condition":
        raise ValueError(
            "shift_mode='cross_specimen' requires the legacy split_mode='cross_specimen'; "
            "under split_mode='cross_condition' Rivet_v2 is part of the source domain."
        )

    source_files = filter_base_domain_files(file_list, split_mode)
    source_set = set(source_files)

    target_files = []
    for fp in file_list:
        if fp in source_set:
            continue
        meta = extract_file_metadata(fp)
        s, w, z, sp = meta["sensor"], meta["waveform"], meta["liftoff"], meta["specimen"]
        if shift_mode == "cross_sensor":
            if s == "TMR" and w in _BASE_WAVEFORMS and z in _BASE_LIFTOFFS and sp in _BASE_SPECIMENS[split_mode]:
                target_files.append(fp)
        elif shift_mode == "cross_waveform":
            if w == "Chirp" and s in _BASE_SENSORS and z in _BASE_LIFTOFFS and sp in _BASE_SPECIMENS[split_mode]:
                target_files.append(fp)
        elif shift_mode == "cross_specimen":
            if sp == "Rivet_v2" and s in _BASE_SENSORS and w in _BASE_WAVEFORMS and z in _BASE_LIFTOFFS:
                target_files.append(fp)
        elif shift_mode == "cross_liftoff":
            if z == "z2" and s in _BASE_SENSORS and w in _BASE_WAVEFORMS and sp in _BASE_SPECIMENS[split_mode]:
                target_files.append(fp)

    return sorted(source_files), sorted(target_files)

def base_levels(split_mode: str = "cross_specimen") -> Dict[str, Tuple[str, ...]]:
    """Mức của miền nguồn cho từng trục, theo `split_mode`."""
    check_split_mode(split_mode)
    return {
        "sensor": _BASE_SENSORS,
        "waveform": _BASE_WAVEFORMS,
        "liftoff": _BASE_LIFTOFFS,
        "specimen": _BASE_SPECIMENS[split_mode],
    }


def deviating_axes(meta: Dict[str, str], split_mode: str = "cross_specimen") -> Tuple[str, ...]:
    """Các trục của `meta` nằm ngoài miền nguồn, theo `AXIS_ORDER`."""
    base = base_levels(split_mode)
    return tuple(axis for axis in AXIS_ORDER if meta[axis] not in base[axis])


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


def split_by_k(
    file_list: Sequence[str],
    split_mode: str = "cross_specimen",
) -> Dict[str, object]:
    """Chia 81 file thành `source_pool` và test theo số trục lệch k.

    Kiểm tra cứng, theo thứ tự:

    1. Mỗi file có đủ 4 trường metadata và mọi mức thuộc `AXIS_LEVELS`.
    2. Tập ô factorial quan sát được == tích Đề-các 3×3×3×3 (không thiếu, không thừa).
    3. Số file theo k khớp `_EXPECTED_COUNTS[split_mode]`.

    Trả về dict JSON-friendly; `fingerprint` là sha256 của toàn bộ membership.
    """
    check_split_mode(split_mode)
    if not file_list:
        raise ValueError("file_list rỗng")

    base = base_levels(split_mode)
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
            axis for axis, value in zip(AXIS_ORDER, key) if value not in base[axis]
        )
        if not axes:
            source_pool.append(fp)
            continue
        groups.setdefault(len(axes), {}).setdefault("+".join(axes), []).append(fp)

    counts: Dict[str, int] = {"source_pool": len(source_pool)}
    for k in sorted(groups):
        counts[f"k={k}"] = sum(len(fps) for fps in groups[k].values())

    expected_counts = _EXPECTED_COUNTS[split_mode]
    got_by_k = {0: len(source_pool)}
    for k in expected_counts:
        if k:
            got_by_k[k] = sum(len(fps) for fps in groups.get(k, {}).values())
    if got_by_k != expected_counts:
        raise AssertionError(
            f"Số file theo k lệch kỳ vọng cho {split_mode}: {got_by_k} != {expected_counts}"
        )

    test_by_specimen: Dict[str, List[str]] = {}
    for k in groups:
        for fps in groups[k].values():
            for fp in fps:
                specimen = extract_file_metadata(fp)["specimen"]
                test_by_specimen.setdefault(specimen, []).append(fp)

    return {
        "protocol": f"k_axis_holdout:{split_mode}",
        "axis_order": list(AXIS_ORDER),
        "base_levels": {axis: list(levels) for axis, levels in base.items()},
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
