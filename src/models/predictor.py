"""Predictor cho đường rebuild: không có condition token (PLAN.md D1).

`c_B` bị loại khỏi predictor vì conditioning làm nghiệm của encoder không duy
nhất (`conditioned_solution_set_not_identified`, `Foundation.lean:1291-1308` —
số liệu kiểm chứng ở `PLAN.md` mục 2, quyết định D1). Bất biến phải nằm ở token
(D2), không học ở predictor. Predictor chỉ còn self-attention giữa các query
target và cross-attention tới latent context của condition A.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .attention import MLP, MultiheadCrossAttention, MultiheadSelfAttention

try:
    from ..configs.config import CrossConditionConfig
except ImportError:  # Allow legacy top-level ``models.predictor`` imports.
    from configs.config import CrossConditionConfig


class PredictorBlock(nn.Module):
    """Self-attention + cross-attention tới context + MLP. Không AdaLN, không c_B."""

    def __init__(
        self,
        embed_dim: int = 64,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm_self = nn.LayerNorm(embed_dim)
        self.self_attn = MultiheadSelfAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        self.norm_cross_q = nn.LayerNorm(embed_dim)
        self.norm_cross_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = MultiheadCrossAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        self.norm_mlp = nn.LayerNorm(embed_dim)
        self.mlp = MLP(in_features=embed_dim, hidden_features=int(embed_dim * mlp_ratio), dropout=dropout)

    def forward(self, target_queries: torch.Tensor, H_context: torch.Tensor) -> torch.Tensor:
        q = target_queries + self.self_attn(self.norm_self(target_queries))
        q = q + self.cross_attn(query=self.norm_cross_q(q), key_value=self.norm_cross_kv(H_context))
        q = q + self.mlp(self.norm_mlp(q))
        return q


class CrossConditionPredictor(nn.Module):
    """Dự đoán latent target từ latent context và vị trí target.

    Input: `H_context` [B, N_ctx, D], `target_pos` [B, N_tgt, D].
    Output: `H_pred` [B, N_tgt, D]. Không nhận condition token, không nhận metadata.
    """

    def __init__(self, config: Optional[CrossConditionConfig] = None):
        super().__init__()
        if config is None:
            config = CrossConditionConfig()
        self.config = config
        self.mask_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        # Chiếu riêng vị trí target để gradient của predictor không làm nhiễu
        # pos_mlp của tokenizer (giữ nguyên cơ chế cũ vốn không liên quan c_B).
        self.target_pos_proj = nn.Linear(config.embed_dim, config.embed_dim)
        nn.init.eye_(self.target_pos_proj.weight)
        nn.init.zeros_(self.target_pos_proj.bias)
        self.blocks = nn.ModuleList([
            PredictorBlock(
                embed_dim=config.embed_dim,
                num_heads=config.predictor_heads,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout,
            )
            for _ in range(config.predictor_depth)
        ])
        self.norm = nn.LayerNorm(config.embed_dim)

    def forward(self, H_context: torch.Tensor, target_pos: torch.Tensor) -> torch.Tensor:
        B, N_tgt, _D = target_pos.shape
        queries = self.mask_token.expand(B, N_tgt, -1) + self.target_pos_proj(target_pos.detach())
        q = queries
        for blk in self.blocks:
            q = blk(target_queries=q, H_context=H_context)
        return self.norm(q)
