"""Legacy Inference JEPA Wrapper for PECT.

Houses only:
- tokenizer: LegacyDualDomainTokenizer (10 tensor keys)
- context_encoder: ContextEncoder (50 tensor keys)

Excludes training-only and dead modules:
- predictor (57 keys)
- target_encoder (50 keys)
- cond_proj (4 keys)
- spec_cond_proj (4 keys)
- zc_cond_head (4 keys)
- inv_head (4 keys)

Ensures:
- Exact 60 keys loaded with strict=True
- extract_features output shape [B, 128]
- Full compatibility with the frozen JEPA contract (V08, V09)
"""
from __future__ import annotations

import hashlib
from typing import Optional, Union, Dict
import torch
import torch.nn as nn

try:
    from ...configs.config import CrossConditionConfig
    from ..context_encoder import ContextEncoder
    from .legacy_tokenizer import LegacyDualDomainTokenizer
except (ImportError, ValueError):
    from src.configs.config import CrossConditionConfig
    from src.models.context_encoder import ContextEncoder
    from src.models.legacy_inference.legacy_tokenizer import (
        LegacyDualDomainTokenizer,
    )


class LegacyInferenceJEPA(nn.Module):
    """Inference-only JEPA model for historical checkpoints (exp60, exp64a, exp64b, exp64c).

    Extracts unified downstream representation [h_center, mean(h_context)] in R^128.
    """

    def __init__(
        self,
        config: Optional[CrossConditionConfig] = None,
        time_input_dim: int = 131,
    ):
        super().__init__()
        if config is None:
            config = CrossConditionConfig()
        self.config = config
        self.time_input_dim = int(time_input_dim)

        self.tokenizer = LegacyDualDomainTokenizer(config, time_input_dim=self.time_input_dim)
        self.context_encoder = ContextEncoder(config)

    @torch.no_grad()
    def extract_features(
        self,
        x: torch.Tensor,
        bg_ref_energy: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Extracts the unified downstream representation [h_center, mean(h_context)] [B, 2*D] = [B, 128].

        Args:
            x: [B, 5, 5, C] raw 5x5 C-scan patch with C=128 temporal samples.
            bg_ref_energy: Optional background energy reference (ignored for legacy models).

        Returns:
            Representation tensor of shape [B, 128].
        """
        tokens, pos = self.tokenizer(x, bg_ref_energy=bg_ref_energy)
        h_all = self.context_encoder(tokens, pos)  # [B, 25, D]
        h_center = h_all[:, 0, :]                   # [B, D=64]
        h_context = h_all[:, 1:, :].mean(dim=1)     # [B, D=64]
        return torch.cat([h_center, h_context], dim=-1)  # [B, 128]

    def freeze(self) -> "LegacyInferenceJEPA":
        """Freezes all model parameters and switches to eval mode."""
        self.eval()
        for param in self.parameters():
            param.requires_grad = False
        return self

    def get_parameter_fingerprint(self) -> str:
        """Computes a SHA256 hex digest over all model parameters and buffers in deterministic order."""
        hasher = hashlib.sha256()
        for name, param in sorted(self.named_parameters()):
            hasher.update(name.encode("utf-8"))
            hasher.update(param.detach().cpu().contiguous().numpy().tobytes())
        for name, buffer in sorted(self.named_buffers()):
            hasher.update(name.encode("utf-8"))
            hasher.update(buffer.detach().cpu().contiguous().numpy().tobytes())
        return hasher.hexdigest()


__all__ = ["LegacyInferenceJEPA"]
