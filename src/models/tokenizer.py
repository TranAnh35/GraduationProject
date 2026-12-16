"""Tokenizer một nhánh cho đường rebuild (PLAN.md mục 4.1, D4) — KHÔNG trừ nền.

Token tại mỗi probe là waveform gốc đã chuẩn hoá thang:

```
b       = median(25 waveform)                  # nền của chính patch, chỉ để đo thang và dấu
tok_p   = [ s * x_p / ptp(b) ,  log(ptp(x_p) / ptp(b)) ]   # 129 kênh
```

`s` là dấu chung của patch: dấu của đỉnh trội trong waveform nền `b`
(TMR ngược cực tính so với Hall — cosine nền −0.911…−1.00 ở audit waveform).

Quyết định bỏ residual (2026-12-16): trừ nền median rồi đưa phần dư vào model
biến toàn bộ dữ liệu về một hệ quy chiếu nhiễu duy nhất và vứt bỏ hình thái
nền — tức chữ ký regime của sensor/waveform/liftoff. Model khi đó học manifold
của phần dư chứ không học dữ liệu PECT. Tokenizer này giữ nguyên hình thái nền
trong 128 kênh sóng; phép chuẩn hoá duy nhất là chia thang chung `ptp(b)` của
cả patch (giữ thông tin biên độ tương đối của defect so với nền, không xoá như
z-score từng probe — `zscore_amplitude_lost`).

Đầu ra là token đã chiếu xuống `embed_dim` cộng embedding vị trí liên tục.
`amplitude_log_ratio()` trả đúng kênh biên độ (dùng làm mục tiêu của `L_suff`
và nhãn của CARE-PECT) để head phụ không phải tự suy lại từ waveform thô.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

try:
    from ..configs.config import CrossConditionConfig
    from ..data.topologies import get_spatial_topology_offsets
except ImportError:  # Allow legacy top-level ``models.tokenizer`` imports.
    from configs.config import CrossConditionConfig
    from data.topologies import get_spatial_topology_offsets

EPS = 1e-6


def patch_background(x_flat: torch.Tensor) -> torch.Tensor:
    """Nền cục bộ `b`: trung vị 25 probe theo trục probe -> [B, 1, C]."""
    return torch.median(x_flat.float(), dim=1, keepdim=True).values


def ptp(x: torch.Tensor) -> torch.Tensor:
    """Peak-to-peak theo trục thời gian, giữ nguyên chiều."""
    return x.amax(dim=-1, keepdim=True) - x.amin(dim=-1, keepdim=True)


def amplitude_log_ratio(x_flat: torch.Tensor) -> torch.Tensor:
    """`log(ptp(x_p) / ptp(b))` -> [B, 25, 1]. Bất biến với phép nhân vô hướng dương chung."""
    xf = x_flat.float()
    b = patch_background(xf)
    return torch.log(ptp(xf) / ptp(b).clamp_min(EPS) + EPS)


class LocalContrastTokenizer(nn.Module):
    """Một nhánh: waveform gốc chuẩn hoá thang theo nền trong patch + kênh biên độ.

    Input `[B, 5, 5, C]` (thứ tự 25 probe là thứ tự của
    `get_spatial_topology_offsets`, probe 0 là tâm) -> tokens `[B, 25, D]`,
    pos `[B, 25, D]`. Không trừ nền, không nhận metadata: mọi thứ tokenizer
    dùng (nền median trong patch để đo dấu và thang) đều nằm trong patch.
    """

    def __init__(self, config: Optional[CrossConditionConfig] = None):
        super().__init__()
        if config is None:
            config = CrossConditionConfig()
        self.config = config
        self.num_tokens = 25
        self.temporal_samples = int(config.temporal_samples)
        self.embed_dim = int(config.embed_dim)
        self.input_dim = self.temporal_samples + 1  # 128 phần dư + 1 biên độ = 129

        self.input_proj = nn.Linear(self.input_dim, self.embed_dim)
        self.norm = nn.LayerNorm(self.embed_dim)
        self.drop = nn.Dropout(config.dropout)

        offsets = get_spatial_topology_offsets(
            topology=getattr(config, "spatial_topology", "concentric_star"),
            star_radii=tuple(getattr(config, "star_radii", (2, 4, 7))),
            grid_size=getattr(config, "grid_size", 5),
        )
        if len(offsets) != self.num_tokens:
            raise ValueError(f"topology phải cho 25 probe, nhận {len(offsets)}")
        max_r = float(max(1.0, float(abs(offsets).max())))
        self.register_buffer(
            "norm_coords",
            torch.tensor(offsets, dtype=torch.float32).unsqueeze(0) / max_r,
            persistent=False,
        )
        self.pos_mlp = nn.Sequential(
            nn.Linear(2, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )
        nn.init.trunc_normal_(self.pos_mlp[0].weight, std=0.02)
        nn.init.zeros_(self.pos_mlp[0].bias)
        nn.init.trunc_normal_(self.pos_mlp[2].weight, std=0.02)
        nn.init.zeros_(self.pos_mlp[2].bias)

    def token_features(self, x: torch.Tensor) -> torch.Tensor:
        """129 kênh thô cho `[B, 5, 5, C]` (hoặc `[B, 25, C]`): waveform gốc đã căn dấu theo nền và chuẩn hoá thang + log-biên độ."""
        if x.ndim == 4:
            B, H, W, C = x.shape
            if H * W != self.num_tokens:
                raise ValueError(f"patch phải chứa 25 probe, nhận {H}x{W}")
            x_flat = x.reshape(B, self.num_tokens, C)
        elif x.ndim == 3:
            x_flat = x
        else:
            raise ValueError(f"tokenizer nhận [B,5,5,C] hoặc [B,25,C], nhận shape {tuple(x.shape)}")
        if x_flat.shape[-1] != self.temporal_samples:
            raise ValueError(
                f"mỗi probe phải có {self.temporal_samples} mẫu, nhận {x_flat.shape[-1]}"
            )

        xf = x_flat.float()
        b = patch_background(xf)  # [B, 1, C] nền trong patch: chỉ dùng đo dấu và thang
        # Dấu chung của patch từ đỉnh trội của waveform nền (không dùng nhãn,
        # không cần thông tin ngoài patch): xử lý TMR ngược cực tính.
        peak_idx = torch.argmax(torch.abs(b), dim=-1, keepdim=True)
        peak_val = torch.gather(b, -1, peak_idx)
        sign = torch.where(peak_val >= 0, torch.ones_like(peak_val), -torch.ones_like(peak_val))
        scale = ptp(b).clamp_min(EPS)
        wave = (xf * sign) / scale  # waveform gốc đã chuẩn hoá thang, GIỮ nguyên nền/hình thái
        log_amp = torch.log(ptp(xf) / scale + EPS)  # [B, 25, 1]
        feats = torch.cat([wave, log_amp], dim=-1)
        return feats.to(x_flat.dtype)

    def amplitude_log_ratio(self, x: torch.Tensor) -> torch.Tensor:
        """Kênh biên độ cho `[B, 5, 5, C]`/`[B, 25, C]` -> [B, 25, 1]."""
        if x.ndim == 4:
            x_flat = x.reshape(x.shape[0], 25, x.shape[-1])
        else:
            x_flat = x
        return amplitude_log_ratio(x_flat)

    def forward(self, x: torch.Tensor, **_ignored) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.token_features(x)
        tokens = self.drop(self.norm(self.input_proj(feats)))
        coords = self.norm_coords.to(dtype=tokens.dtype, device=tokens.device)
        pos = self.pos_mlp(coords).expand(tokens.shape[0], -1, -1)
        return tokens, pos


# Tên cũ để caller chưa di trú vẫn import được.
DualDomainTokenizer = LocalContrastTokenizer
