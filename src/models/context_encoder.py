"""Context encoder cho đường rebuild (PLAN.md mục 4.2).

Bốn Transformer block Pre-LN trên token đã cộng embedding vị trí liên tục.
Không có `cond_scale`/FiLM: encoder không nhận condition hay metadata (D3) —
điều kiện đo được đã nằm trong nền cục bộ của token.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .attention import TransformerBlock

try:
    from ..configs.config import CrossConditionConfig
except ImportError:  # Allow legacy top-level ``models.context_encoder`` imports.
    from configs.config import CrossConditionConfig


class ContextEncoder(nn.Module):
    """Input: tokens [B, N, D], pos [B, N, D] -> H [B, N, D]."""

    def __init__(self, config: Optional[CrossConditionConfig] = None):
        super().__init__()
        if config is None:
            config = CrossConditionConfig()
        self.config = config
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=config.embed_dim,
                num_heads=config.encoder_heads,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout,
            )
            for _ in range(config.encoder_depth)
        ])
        self.norm = nn.LayerNorm(config.embed_dim)

    def forward(self, tokens: torch.Tensor, pos: torch.Tensor, **_ignored) -> torch.Tensor:
        h = tokens + pos
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)
