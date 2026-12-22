"""Topology sao đồng tâm 25 probe và ngân hàng mask wedge cho PECT.

Chỉ giữ đúng cấu hình đường sống: concentric star với radii (2, 4, 7) và
mask 3 ray (9 target / 16 context). Nhánh 5 ray, fallback dense 5x5 và
class `ConcentricStarTopology` không có caller đã bị xoá ngày 2026-12-17.
"""

from typing import Tuple

import numpy as np


def get_spatial_topology_offsets(
    topology: str = "concentric_star",
    star_radii: Tuple[int, int, int] = (2, 4, 7),
    grid_size: int = 5,
) -> np.ndarray:
    """Offset không gian [25, 2] của sao đồng tâm: tâm + 3 ring × 8 hướng."""
    if topology != "concentric_star":
        raise ValueError(f"topology={topology!r} không tồn tại; chọn 'concentric_star'")
    offsets = [(0, 0)]
    for r in star_radii:
        ring = [
            (r, 0), (-r, 0), (0, r), (0, -r),
            (r, r), (r, -r), (-r, r), (-r, -r),
        ]
        offsets.extend(ring)
    return np.array(offsets, dtype=np.int64)


def get_contiguous_star_masks(
    star_radii: Tuple[int, int, int] = (2, 4, 7),
    num_target_rays: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """16 partition liên tục, không bao quanh, trên sao 25 probe.

    `num_target_rays` = r ∈ {2,3,4}: mỗi partition có 3r probe target
    (r tia liên tiếp × 3 ring) và 25-3r probe context. r=3 là canonical
    (9 target / 16 context); r=2 dễ hơn (6/19), r=4 khó hơn (12/13).
    """
    r = int(num_target_rays)
    if r not in (2, 3, 4):
        raise ValueError(f"num_target_rays={num_target_rays!r} không được hỗ trợ; chọn 2|3|4")
    # Thứ tự ngược chiều kim đồng hồ của 8 ray cục bộ trong mỗi ring:
    # 0:(r,0) 4:(r,r) 2:(0,r) 6:(-r,r) 1:(-r,0) 7:(-r,-r) 3:(0,-r) 5:(r,-r)
    ccw_rays = [0, 4, 2, 6, 1, 7, 3, 5]

    def ray_probes(ccw_idx: int) -> Tuple[int, int, int]:
        d = ccw_rays[ccw_idx % 8]
        return (1 + d, 9 + d, 17 + d)  # (r1, r2, r3)

    target_list = []
    context_list = []
    all_set = set(range(25))

    # Family A (8 orientations): tâm 0 thuộc context
    for k in range(8):
        tgt = []
        for step in range(r):
            tgt.extend(ray_probes(k + step))
        ctx = [0]
        for step in range(r, 8):
            ctx.extend(ray_probes(k + step))
        assert len(tgt) == 3 * r and len(ctx) == 25 - 3 * r
        assert (set(tgt) | set(ctx)) == all_set and not (set(tgt) & set(ctx))
        target_list.append(tgt)
        context_list.append(ctx)

    # Family B (8 orientations): tâm 0 thuộc target
    for k in range(8):
        tgt = [0]
        for step in range(r - 1):
            tgt.extend(ray_probes(k + step))
        last_ray = ray_probes(k + r - 1)
        tgt.extend(last_ray[:2])
        ctx = [last_ray[2]]
        for step in range(r, 8):
            ctx.extend(ray_probes(k + step))
        assert len(tgt) == 3 * r and len(ctx) == 25 - 3 * r
        assert (set(tgt) | set(ctx)) == all_set and not (set(tgt) & set(ctx))
        target_list.append(tgt)
        context_list.append(ctx)

    return np.array(target_list, dtype=np.int64), np.array(context_list, dtype=np.int64)
