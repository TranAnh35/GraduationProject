"""Cấu hình duy nhất của đường rebuild (sau cắt tỉa 2026-12-17).

Không còn khái niệm "arm": các preset A0-A4/C0/C1, control const/shuf,
L_suff, CARE, SIGReg và Barlow-Twins đã bị xoá cùng các thí nghiệm sinh ra
chúng (nhật ký `docs/JOURNAL.md`). Cấu hình hiện tại chỉ gồm kiến trúc + các cờ cơ chế
tối thiểu của objective còn lại (EMA target, VICReg) để phục vụ chẩn đoán
sụp đổ biểu diễn. `grid_stride`/`star_radii` là hằng số hình học được
`tests/test_g1_core.py` đối chiếu với `proofs/Proofs/Geometry.lean`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class CrossConditionConfig:
    seed: int = 42

    # Kiến trúc
    embed_dim: int = 64
    encoder_depth: int = 4
    encoder_heads: int = 4
    predictor_depth: int = 2
    predictor_heads: int = 4
    mlp_ratio: float = 4.0
    dropout: float = 0.0

    # Topology sao đồng tâm 25 probe (hằng số hình học, xem docstring module)
    spatial_topology: str = "concentric_star"
    star_radii: Tuple[int, int, int] = (2, 4, 7)
    grid_size: int = 5
    grid_stride: int = 4
    temporal_samples: int = 128

    # Tokenizer: cau truc projector 129->embed_dim tren 129 kenh canonical.
    # linear = Linear(129,D) (canonical);
    # mlp    = Linear(129,256)->GELU->Linear(256,D) (projection sau hon);
    # conv   = temporal conv stem tren 128 mau song + nhanh log_amp rieng.
    # Ca ba giu nguyen token_features (129 kenh, bat bien scale/cuc tinh).
    tokenizer_type: str = "linear"  # linear | mlp | conv

    # Masking wedge liên tục không bao quanh: r tia target x 3 ring
    # (r=3 canonical 9 target / 16 context; r=2 -> 6/19, r=4 -> 12/13)
    num_target_rays: int = 3

    # Objective còn lại: masked latent prediction + VICReg trên latent context
    # l1 = L1 thô (default từ 2026-12-17: giữ gradient biên độ, thoái hoá ít
    # hơn normalized_l1 ~30-40% trên ablation S-only 30ep — xem JOURNAL);
    # normalized_l1 = z-score từng probe, bất biến scale (arm chẩn đoán).
    pred_loss_type: str = "l1"  # l1 | normalized_l1
    use_ema_target: bool = True
    ema_momentum_start: float = 0.996
    ema_momentum_end: float = 0.999
    use_vicreg: bool = True
    var_weight: float = 0.5
    cov_weight: float = 0.2
    var_gamma: float = 0.5
    scan_centered_vicreg: bool = True
    # Aux decode loss: head nho predict 3 dai luong vat ly per-probe tu latent
    # context (Giu kenh vat ly ma JEPA objective co the loai bo).
    # 0.0 = tat (canonical). Ablation 2026-12-17: log_amp residual R2
    # trained 0.01 vs RND 0.53 -> kenh bi huy, aux loss duoc bien minh.
    aux_decode_weight: float = 0.0
    # Trong so rieng tung kenh aux (log_amp_rel_bg, log_resid_energy,
    # log_peak_rel_bg); mac dinh deu nhau. Dung de nhan kenh defect-
    # sensitive (log_resid_energy) khi can — van self-supervised vi
    # target tinh tu input, khong dung label.
    aux_channel_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)

    # Huấn luyện
    epochs: int = 12
    batch_size: int = 256
    num_partitions: int = 10
    samples_per_epoch: int | None = None
    lr: float = 4e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    mixed_precision: bool = True
    warmup_epochs: int = 1

    def __post_init__(self) -> None:
        if self.spatial_topology != "concentric_star":
            raise ValueError(f"spatial_topology={self.spatial_topology!r} không tồn tại; chọn 'concentric_star'")
        if self.pred_loss_type not in ("normalized_l1", "l1"):
            raise ValueError(f"pred_loss_type={self.pred_loss_type!r} không hợp lệ; chọn normalized_l1|l1")
        if self.tokenizer_type not in ("linear", "mlp", "conv"):
            raise ValueError(f"tokenizer_type={self.tokenizer_type!r} không hợp lệ; chọn linear|mlp|conv")
        if self.num_target_rays not in (2, 3, 4):
            raise ValueError(f"num_target_rays={self.num_target_rays!r} không hợp lệ; chọn 2|3|4")
        if self.var_weight < 0 or self.cov_weight < 0 or self.aux_decode_weight < 0:
            raise ValueError("trọng số loss phụ không được âm")
        if len(self.aux_channel_weights) != 3 or any(w < 0 for w in self.aux_channel_weights):
            raise ValueError("aux_channel_weights phải có đúng 3 giá trị không âm")
