"""Cấu hình đường rebuild (G1).

Một config duy nhất cho model + trainer. Các trường cũ của
`CrossConditionConfig` (nhánh tokenizer, c_B, obs head, L_inv...) đã bị xoá cùng
kiến trúc cũ ở G1; chỉ giữ các hằng số mà Lean/test đang pin: `grid_size`,
`grid_stride`, `star_radii` (`tests/test_proof_contracts.py` đối chiếu với
`proofs/Proofs/Geometry.lean`).

Arm là nguồn sự thật của regularizer (PLAN.md mục 5.3):

| Arm | EMA | VICReg | SIGReg | L_suff | CARE |
|---|---|---|---|---|---|
| A0 | không | không | không | không | không |
| A1 | có | có | không | không | không |
| A2 | không | không | có | không | không |
| A3 | có | có | không | λ_s ∈ {0.03, 0.1, 0.3} | không |
| A4 | có | có | không | không | có |

`arm_config()` dựng config từ arm; các cờ rời rạc vẫn sửa trực tiếp được cho
control (C-const/C-shuf đi đường `control`, không phải arm).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

# Chỉ còn một nhánh tokenizer (PLAN.md D4). Giữ tên hằng số để lỗi gõ tên cũ
# fail ngay ở __post_init__ thay vì âm thầm chạy một biến thể khác.
TOKENIZER_ARCHITECTURES = frozenset({"local_contrast"})
SPATIAL_POOL_MODES = frozenset({"center_diff"})  # [h_center, h_center - mean(ring)]

ARMS = ("A0", "A1", "A2", "A3", "A4", "C0", "C1")
CONTROLS = ("real", "const", "shuf")


@dataclass
class CrossConditionConfig:
    exp_name: str = "rebuild_jepa"
    seed: int = 42

    # Kiến trúc (PLAN.md mục 4.2)
    embed_dim: int = 64
    encoder_depth: int = 4
    encoder_heads: int = 4
    predictor_depth: int = 2
    predictor_heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.0

    # Topology sao đồng tâm 25 probe. `star_radii`/`grid_size`/`grid_stride`
    # là hằng số được pin bởi Lean + test, đổi phải sửa cả ba nơi.
    spatial_topology: str = "concentric_star"
    star_radii: Tuple[int, int, int] = (2, 4, 7)
    grid_size: int = 5
    grid_stride: int = 4
    temporal_samples: int = 128

    # Tokenizer một nhánh (PLAN.md mục 4.1); pool_mode cố định center_diff.
    tokenizer_arch: str = "local_contrast"
    spatial_pool_mode: str = "center_diff"

    # Masking wedge liên tục không bao quanh (9 target / 16 context)
    num_target_rays: int = 3

    # Objective (PLAN.md mục 5)
    pred_loss_type: str = "normalized_l1"
    use_ema_target: bool = True
    ema_momentum_start: float = 0.996
    ema_momentum_end: float = 0.999
    use_vicreg: bool = True
    var_weight: float = 0.5
    cov_weight: float = 0.2
    var_gamma: float = 1.0
    scan_centered_vicreg: bool = True
    sigreg_weight: float = 0.0
    sigreg_num_slices: int = 256
    sigreg_t_max: float = 3.0
    sigreg_t_steps: int = 17
    suff_weight: float = 0.0    # λ_s của L_suff (A3 sweep {0.03, 0.1, 0.3})
    bt_weight: float = 0.0      # trọng số redundancy-reduction xuyên condition (arm C0/C1)
    bt_lambda: float = 0.005    # hệ số hạng ngoài đường chéo của Barlow Twins
    bt_mode: str = "full"       # "full" | "offdiag" (chỉ anti-collapse, không ép alignment)
    care_weight: float = 0.0    # trọng số BCE của CARE-PECT (A4)
    arm: str = "A1"
    control: str = "real"       # real | const | shuf (C-const / C-shuf)

    # Huấn luyện
    epochs: int = 12
    batch_size: int = 256
    num_partitions: int = 10
    samples_per_epoch: Optional[int] = None
    lr: float = 4e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    mixed_precision: bool = True
    warmup_epochs: int = 1

    # Đường dẫn (giữ để driver cũ/editor còn tham chiếu không vỡ import)
    data_dir: str = "data"
    transform_csv: str = "data/ground_truth/raw_tdms_rotate_crop.csv"
    # Giữ nguyên tên các trường split cũ cho test hợp đồng còn lại; đường
    # rebuild dùng `split_by_k` trong src/data/split.py, không dùng các trường này.
    split_mode: str = "cross_specimen"

    def __post_init__(self) -> None:
        if self.tokenizer_arch not in TOKENIZER_ARCHITECTURES:
            raise ValueError(
                f"tokenizer_arch={self.tokenizer_arch!r} không tồn tại ở G1; "
                f"chỉ còn {sorted(TOKENIZER_ARCHITECTURES)}"
            )
        if self.spatial_pool_mode not in SPATIAL_POOL_MODES:
            raise ValueError(
                f"spatial_pool_mode={self.spatial_pool_mode!r} không tồn tại ở G1; "
                f"chỉ còn {sorted(SPATIAL_POOL_MODES)}"
            )
        if self.arm not in ARMS:
            raise ValueError(f"arm={self.arm!r} không hợp lệ; chọn một trong {ARMS}")
        if self.control not in CONTROLS:
            raise ValueError(f"control={self.control!r} không hợp lệ; chọn một trong {CONTROLS}")
        if self.suff_weight < 0 or self.care_weight < 0 or self.sigreg_weight < 0 or self.bt_weight < 0:
            raise ValueError("trọng số loss không được âm")
        if self.bt_mode not in ("full", "offdiag"):
            raise ValueError(f"bt_mode={self.bt_mode!r} không hợp lệ; chọn full|offdiag")


def arm_config(
    arm: str,
    *,
    seed: int = 42,
    suff_weight: Optional[float] = None,
    bt_weight: Optional[float] = None,
    control: str = "real",
    **overrides,
) -> CrossConditionConfig:
    """Config của một arm theo bảng PLAN.md mục 5.3.

    A3 nhận `suff_weight` (mặc định 0.1, điểm giữa của sweep D13); các arm khác
    bỏ qua tham số này trừ khi nó khác 0 một cách tường minh.
    """
    if arm not in ARMS:
        raise ValueError(f"arm={arm!r} không hợp lệ; chọn một trong {ARMS}")
    common: Dict[str, object] = {"arm": arm, "seed": int(seed), "control": control}
    if arm == "A0":        # stop-grad only: không EMA, không regularizer
        common.update(use_ema_target=False, use_vicreg=False)
    elif arm == "A1":      # EMA + VICReg hiện tại
        common.update(use_ema_target=True, use_vicreg=True)
    elif arm == "A2":      # SIGReg thay EMA + VICReg
        common.update(use_ema_target=False, use_vicreg=False, sigreg_weight=1.0)
    elif arm == "A3":      # A1 + L_suff
        common.update(
            use_ema_target=True, use_vicreg=True,
            suff_weight=0.1 if suff_weight is None else float(suff_weight),
        )
    elif arm == "A4":      # A1 + CARE-PECT
        common.update(use_ema_target=True, use_vicreg=True, care_weight=1.0)
    elif arm == "C0":      # A0 + redundancy-reduction chỉ ngoài đường chéo (anti-collapse thuần)
        common.update(use_ema_target=False, use_vicreg=False, bt_mode="offdiag",
                      bt_weight=0.005 if bt_weight is None else float(bt_weight))
    elif arm == "C1":      # A0 + Barlow Twins đầy đủ trên cặp cùng toạ độ
        common.update(use_ema_target=False, use_vicreg=False, bt_mode="full",
                      bt_weight=0.005 if bt_weight is None else float(bt_weight))
    common.update(overrides)
    return CrossConditionConfig(**common)  # type: ignore[arg-type]
