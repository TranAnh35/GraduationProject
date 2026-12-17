"""Cặp huấn luyện theo luật allowed-pair (docs/PROTOCOL.md mục 1.2).

Luật: cặp có hướng của hai file phân biệt, giữ ít nhất một trong bốn nhân tố
(sensor, waveform, liftoff, specimen). Họ cặp:

| Họ | Định nghĩa | Số cặp trên pool 16 file |
|---|---|---|
| S | cùng specimen, đổi condition | 112 |
| C | cùng condition, đổi specimen | 16 |
| M | đổi cả specimen và condition | 96 |

Tổng 224. Đường rebuild train trên **cả 3 họ** (quyết định 2026-12-17):
mọi cặp có hướng có cả hai file thuộc tập train của fold đều vào
`allowed_file_pairs`; `PairedPECTDataset` dựng cặp trực tiếp từ danh sách
này nên cặp xuyên specimen (C/M) hoạt động như cặp cùng specimen.

`build_pairs` tự kiểm tra số lượng cho pool 16 file của `cross_specimen` và
fail cứng khi inventory lệch — một file lạc không được âm thầm tạo cặp mới.
"""
from __future__ import annotations

import itertools
from collections import Counter
from typing import Dict, List, Mapping, Sequence

from .split import AXIS_ORDER, extract_file_metadata

CONDITION_AXES = ("sensor", "waveform", "liftoff")
EXPECTED_POOL_COUNTS = {"S": 112, "C": 16, "M": 96}


def pair_family(meta_a: Mapping[str, str], meta_b: Mapping[str, str]) -> str:
    if meta_a["specimen"] == meta_b["specimen"]:
        return "S"
    if all(meta_a[k] == meta_b[k] for k in CONDITION_AXES):
        return "C"
    return "M"


def build_pairs(file_paths: Sequence[str], *, check_pool: bool = True) -> List[Dict[str, object]]:
    """Mọi cặp có hướng được phép trong `file_paths`, đã sắp xếp xác định."""
    metas = {fp: extract_file_metadata(fp) for fp in file_paths}
    pairs: List[Dict[str, object]] = []
    for a, b in itertools.permutations(sorted(file_paths), 2):
        ma, mb = metas[a], metas[b]
        shared = [axis for axis in AXIS_ORDER if ma[axis] == mb[axis]]
        if not shared:
            continue  # đổi cả bốn nhân tố: ngoài luật allowed-pair
        changed = [axis for axis in AXIS_ORDER if ma[axis] != mb[axis]]
        pairs.append({
            "a": a,
            "b": b,
            "family": pair_family(ma, mb),
            "changed_axes": changed,
            "shared_axes": shared,
        })
    if check_pool:
        counts = Counter(p["family"] for p in pairs)
        if dict(counts) != EXPECTED_POOL_COUNTS:
            raise AssertionError(
                f"Cặp pool lệch kỳ vọng {EXPECTED_POOL_COUNTS}, nhận {dict(counts)}; "
                "inventory file rất có thể đã đổi, cập nhật docs/PROTOCOL.md mục 1.2 trước"
            )
    return pairs


def pairs_to_file_tuples(pairs: Sequence[Mapping[str, object]]) -> List[tuple]:
    return [(p["a"], p["b"]) for p in pairs]
