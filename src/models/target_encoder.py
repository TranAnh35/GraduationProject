"""Target encoder (EMA teacher) cho đường rebuild.

Cùng kiến trúc với context encoder, không nhận gradient; trọng số được EMA từ
context encoder sau mỗi step khi `config.use_ema_target` bật. Khi EMA tắt,
model dùng chính context encoder đã detach làm target (stop-grad thuần) —
cờ `--no-ema` của `src/train.py` phục vụ chẩn đoán sụp đổ biểu diễn.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .context_encoder import ContextEncoder

from ..configs.config import CrossConditionConfig


class TargetEncoder(nn.Module):
    def __init__(self, config: Optional[CrossConditionConfig] = None):
        super().__init__()
        self.encoder = ContextEncoder(config)
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update_ema(self, context_encoder: nn.Module, momentum: float = 0.996):
        """theta_tgt = momentum * theta_tgt + (1 - momentum) * theta_ctx."""
        for p_tgt, p_ctx in zip(self.encoder.parameters(), context_encoder.parameters()):
            p_tgt.data.mul_(momentum).add_(p_ctx.data, alpha=1.0 - momentum)

    def forward(self, tokens: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.encoder(tokens, pos)
