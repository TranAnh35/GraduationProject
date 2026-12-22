"""Tokenizer một nhánh cho đường rebuild (docs/DESIGN.md mục 4.1) — KHÔNG trừ nền.

Token tại mỗi probe là waveform gốc đã chuẩn hoá thang:

```
b       = median(25 waveform)                  # nền của chính patch, chỉ để đo thang và dấu
tok_p   = [ s * x_p / ptp(b) ,  log(ptp(x_p) / ptp(b)) ]   # 129 kênh
```

`s` là dấu chung của patch: dấu của đỉnh trội trong waveform nền `b`
(TMR ngược cực tính so với Hall — cosine nền −0.911…−1.00 ở audit waveform).
Quyết định bỏ residual và giữ tokenizer này được giữ nguyên sau cắt tỉa
2026-12-17; token giữ hình thái nền trong 128 kênh sóng, phép chuẩn hoá duy
nhất là chia thang chung `ptp(b)` của cả patch.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from ..data.topologies import get_spatial_topology_offsets

EPS = 1e-6


class ConvStemProjector(nn.Module):
    """Projector temporal-conv cho tokenizer_type='conv'.

    Nhận feats [B,25,129] (128 kenh song chuan hoa + 1 kenh log_amp):
    - nhanh song: [B*25,1,128] -> conv1d -> conv1d -> flatten -> Linear -> D
      (giu dinh vi thoi gian qua flatten, khong pool);
    - nhanh bien do: log_amp [B,25,1] -> Linear -> D, cong vao nhanh song.
    """

    def __init__(self, temporal_samples: int, embed_dim: int):
        super().__init__()
        self.temporal_samples = int(temporal_samples)
        self.embed_dim = int(embed_dim)
        self.wave_branch = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=9, stride=4, padding=4),
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=4, padding=2),
            nn.GELU(),
        )
        # chieu dai sau 2 conv: L1=(T+8-9)//4+1, L2=(L1+4-5)//4+1
        l1 = (self.temporal_samples + 8 - 9) // 4 + 1
        l2 = (l1 + 4 - 5) // 4 + 1
        self.wave_proj = nn.Linear(64 * l2, embed_dim)
        self.amp_proj = nn.Linear(1, embed_dim)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        B, N, F = feats.shape
        wave = feats[..., : self.temporal_samples]          # [B,N,T]
        amp = feats[..., self.temporal_samples:]            # [B,N,1]
        w = wave.reshape(B * N, 1, self.temporal_samples)
        h = self.wave_branch(w)                             # [B*N,64,L]
        h = self.wave_proj(h.flatten(1)).view(B, N, self.embed_dim)
        a = self.amp_proj(amp.float())
        return h + a.to(h.dtype)


class MLPProjector(nn.Module):
    """Projector nhieu lop cho tokenizer_type='mlp': 129 -> 256 -> 128 -> D."""

    def __init__(self, input_dim: int, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, embed_dim),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats)


def patch_background(x_flat: torch.Tensor) -> torch.Tensor:
    """Nền cục bộ `b`: trung vị 25 probe theo trục probe -> [B, 1, C]."""
    return torch.median(x_flat.float(), dim=1, keepdim=True).values


def ptp(x: torch.Tensor) -> torch.Tensor:
    """Peak-to-peak theo trục thời gian, giữ nguyên chiều."""
    return x.amax(dim=-1, keepdim=True) - x.amin(dim=-1, keepdim=True)


class LocalContrastTokenizer(nn.Module):
    """Waveform gốc chuẩn hoá thang theo nền trong patch + kênh log-biên độ.

    Input `[B, 5, 5, C]` (probe 0 là tâm) -> tokens `[B, 25, D]`, pos `[B, 25, D]`.
    Không trừ nền, không nhận metadata.
    """

    def __init__(self, config=None):
        super().__init__()
        from ..configs.config import CrossConditionConfig

        if config is None:
            config = CrossConditionConfig()
        self.config = config
        self.num_tokens = 25
        self.temporal_samples = int(config.temporal_samples)
        self.embed_dim = int(config.embed_dim)
        self.input_dim = self.temporal_samples + 1  # 128 sóng + 1 biên độ = 129

        ttype = getattr(config, "tokenizer_type", "linear")
        if ttype == "conv":
            self.input_proj = ConvStemProjector(self.temporal_samples,
                                                self.embed_dim)
        elif ttype == "mlp":
            self.input_proj = MLPProjector(self.input_dim, self.embed_dim)
        else:
            self.input_proj = nn.Linear(self.input_dim, self.embed_dim)
        self.norm = nn.LayerNorm(self.embed_dim)
        self.drop = nn.Dropout(config.dropout)

        offsets = get_spatial_topology_offsets(
            topology=config.spatial_topology,
            star_radii=tuple(config.star_radii),
            grid_size=config.grid_size,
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
        """129 kênh thô cho `[B, 5, 5, C]`: sóng đã căn dấu + chuẩn hoá thang + log-biên độ."""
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
        b = patch_background(xf)
        peak_idx = torch.argmax(torch.abs(b), dim=-1, keepdim=True)
        peak_val = torch.gather(b, -1, peak_idx)
        sign = torch.where(peak_val >= 0, torch.ones_like(peak_val), -torch.ones_like(peak_val))
        scale = ptp(b).clamp_min(EPS)
        wave = (xf * sign) / scale
        log_amp = torch.log(ptp(xf) / scale + EPS)  # [B, 25, 1]
        feats = torch.cat([wave, log_amp], dim=-1)
        return feats.to(x_flat.dtype)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.token_features(x)
        tokens = self.drop(self.norm(self.input_proj(feats)))
        coords = self.norm_coords.to(dtype=tokens.dtype, device=tokens.device)
        pos = self.pos_mlp(coords).expand(tokens.shape[0], -1, -1)
        return tokens, pos
