"""
Context Encoder for Cross-Condition PECT-JEPA.
Encodes visible context probes from Condition A using Pre-LN Transformer blocks.
"""

from typing import Optional
from typing import Optional
import torch
from typing import Optional
import torch.nn as nn
from .attention import TransformerBlock
try:
    from ..configs.config import CrossConditionConfig
except ImportError:  # Allow legacy top-level ``models.context_encoder`` imports.
    from configs.config import CrossConditionConfig


class ContextEncoder(nn.Module):
    """
    Context Encoder processing visible outer context probes.
    Input: context_tokens [B, N_ctx, D], context_pos [B, N_ctx, D]
    Output: H_ctx [B, N_ctx, D]
    """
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

    def forward(
        self,
        context_tokens: torch.Tensor,
        context_pos: torch.Tensor,
        cond_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            context_tokens: [B, N_ctx, D]
            context_pos: [B, N_ctx, D]
            cond_scale: optional [B, 1, D] pure multiplicative scale gating
                (Option 2 c_A deconditioning; zero additive bias preserves R2d=0).
        Returns:
            H_ctx: [B, N_ctx, D]
        """
        h = context_tokens + context_pos
        if cond_scale is not None:
            h = h * cond_scale
        for blk in self.blocks:
            h = blk(h)
        if cond_scale is not None:
            h = h * cond_scale
        return self.norm(h)
