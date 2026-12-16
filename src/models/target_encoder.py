"""Target encoder (EMA teacher) cho đường rebuild.

Cùng kiến trúc với context encoder, không nhận gradient; trọng số được EMA từ
context encoder sau mỗi step khi arm bật EMA (A1/A3/A4). Khi EMA tắt (A0/A2),
model dùng chính context encoder đã detach làm target (stop-grad thuần).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .context_encoder import ContextEncoder

try:
    from ..configs.config import CrossConditionConfig
except ImportError:  # Allow legacy top-level ``models.target_encoder`` imports.
    from configs.config import CrossConditionConfig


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

    def forward(self, tokens: torch.Tensor, pos: torch.Tensor, **_ignored) -> torch.Tensor:
        return self.encoder(tokens, pos)
