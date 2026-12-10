"""Legacy Dual-Domain Tokenizer for historical PECT-JEPA checkpoints (exp60, exp64).

Provides exact numerical parity with:
- exp60: time_input_dim=131 (128 normalized temporal samples + 3 transient physical anchors:
         t_peak, V_pp, energy_t).
- exp64: time_input_dim=133 (128 normalized temporal samples + 5 transient/spatial anchors:
         t_peak, V_pp, energy_t, rel_energy, |rel_energy| + center-probe polarity alignment).

Contains exactly 10 tensor keys in state_dict:
- tokenizer.time_proj.weight
- tokenizer.time_proj.bias
- tokenizer.freq_proj.weight
- tokenizer.freq_proj.bias
- tokenizer.norm.weight
- tokenizer.norm.bias
- tokenizer.pos_mlp.0.weight
- tokenizer.pos_mlp.0.bias
- tokenizer.pos_mlp.2.weight
- tokenizer.pos_mlp.2.bias
"""
from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ...configs.config import CrossConditionConfig
    from ...data.topologies import get_spatial_topology_offsets
except (ImportError, ValueError):
    from src.configs.config import CrossConditionConfig
    from src.data.topologies import get_spatial_topology_offsets


class LegacyDualDomainTokenizer(nn.Module):
    """Continuous Dual-Domain Tokenizer for 25-probe concentric star topology.

    Used for legacy inference without modern architectural changes (e.g. multiscale conv,
    global_bg_energy_anchor, or spec_cond_proj).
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

        self.num_tokens = 25
        self.temporal_samples = getattr(config, "temporal_samples", 128)
        self.embed_dim = getattr(config, "embed_dim", 64)
        self.num_harmonics = min(getattr(config, "num_harmonics", 16), self.temporal_samples // 2)
        self.time_dim = self.embed_dim // 2
        self.freq_dim = self.embed_dim - self.time_dim
        self.time_input_dim = int(time_input_dim)

        if self.time_input_dim not in (131, 133):
            raise ValueError(
                f"LegacyDualDomainTokenizer supports time_input_dim in (131, 133), got {time_input_dim}"
            )

        # 1. Time branch projection
        self.time_proj = nn.Linear(self.time_input_dim, self.time_dim)

        # 2. Spectral branch projection (3 * K + 2: phase, log_mag, phase_gated, centroid, spread)
        freq_input_dim = self.num_harmonics * 3 + 2
        self.freq_proj = nn.Linear(freq_input_dim, self.freq_dim)

        # 3. Layer normalization and dropout
        self.norm = nn.LayerNorm(self.embed_dim)
        self.drop = nn.Dropout(getattr(config, "dropout", 0.0))

        # 4. Continuous 2D positional embedding for the 25 star probes
        offsets = get_spatial_topology_offsets(
            topology=getattr(config, "spatial_topology", "concentric_star"),
            star_radii=tuple(getattr(config, "star_radii", (2, 4, 7))),
            grid_size=getattr(config, "grid_size", 5),
        )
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

        # 5. Precomputed spectral-moment frequency grid
        k_grid = torch.linspace(0.1, 1.0, self.num_harmonics, dtype=torch.float32).view(1, 1, -1)
        self.register_buffer("k_grid", k_grid, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        bg_ref_energy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for continuous dual-domain tokenization.

        Args:
            x: [B, 5, 5, C] raw 5x5 C-scan patch with C=128 temporal samples.
            bg_ref_energy: Ignored in legacy inference (kept for API signature compatibility).

        Returns:
            tokens: [B, 25, D] fused dual-domain tokens.
            pos:    [B, 25, D] spatial positional embeddings.
        """
        if x.ndim == 3:
            x = x.unsqueeze(0)
        B, H, W, C = x.shape
        assert H == 5 and W == 5, f"Expected 5x5 patch, got {H}x{W}"
        assert C == self.temporal_samples, f"Expected {self.temporal_samples} channels, got {C}"

        x_flat = x.reshape(B, self.num_tokens, C)
        mean_t = x_flat.mean(dim=-1, keepdim=True)
        std_t = x_flat.std(dim=-1, keepdim=True) + 1e-6
        x_norm = (x_flat - mean_t) / std_t

        if self.time_input_dim == 131:
            # exp60 legacy formulation: 3 scalar features
            t_peak = torch.argmax(torch.abs(x_norm), dim=-1, keepdim=True).float() / float(C)
            v_max = x_flat.max(dim=-1, keepdim=True).values
            v_min = x_flat.min(dim=-1, keepdim=True).values
            v_pp = torch.log1p(torch.clamp(v_max - v_min, min=0.0))
            energy_t = torch.log1p(torch.mean(x_flat ** 2, dim=-1, keepdim=True))

            time_feat = torch.cat([x_norm, t_peak, v_pp, energy_t], dim=-1)
            x_fp32 = x_flat.float()

        else:  # time_input_dim == 133 (exp64 formulation)
            # Patch-consistent polarity alignment from center probe 0
            idx_p0 = torch.argmax(torch.abs(x_norm[:, 0:1, :]), dim=-1, keepdim=True)
            val_p0 = torch.gather(x_norm[:, 0:1, :], -1, idx_p0)
            sign_patch = torch.where(val_p0 >= 0, torch.ones_like(val_p0), -torch.ones_like(val_p0))
            x_norm = x_norm * sign_patch
            x_aligned = x_flat * sign_patch

            t_peak = torch.argmax(torch.abs(x_norm), dim=-1, keepdim=True).float() / float(C)
            v_max = x_aligned.max(dim=-1, keepdim=True).values
            v_min = x_aligned.min(dim=-1, keepdim=True).values
            v_pp = torch.log1p(torch.clamp(v_max - v_min, min=0.0))
            energy_t = torch.log1p(torch.mean(x_aligned ** 2, dim=-1, keepdim=True))

            e_probe = std_t ** 2
            e_context = e_probe[:, 1:, :].mean(dim=1, keepdim=True) + 1e-8
            rel_energy = torch.log1p(e_probe) - torch.log1p(e_context)
            abs_rel_energy = torch.abs(rel_energy)

            time_feat = torch.cat([x_norm, t_peak, v_pp, energy_t, rel_energy, abs_rel_energy], dim=-1)
            x_fp32 = x_aligned.float()

        z_time = self.time_proj(time_feat)  # [B, 25, time_dim]

        # Spectral domain branch
        x_fft = torch.fft.rfft(x_fp32, dim=-1)
        x_harmonics = x_fft[..., 1:self.num_harmonics + 1]  # Exclude DC bin 0

        phase = torch.angle(x_harmonics) / torch.pi
        mag_linear = torch.abs(x_harmonics)
        mag = torch.log1p(mag_linear)

        power = mag_linear ** 2
        saliency = power / (torch.sum(power, dim=-1, keepdim=True) + 1e-8)
        phase_gated = saliency * phase

        k_idx = self.k_grid.to(dtype=saliency.dtype, device=saliency.device)
        f_c = torch.sum(k_idx * saliency, dim=-1, keepdim=True)
        f_spread = torch.sqrt(torch.sum(((k_idx - f_c) ** 2) * saliency, dim=-1, keepdim=True) + 1e-8)

        spectral_feat = torch.cat([phase, mag, phase_gated, f_c, f_spread], dim=-1).to(x_flat.dtype)
        z_freq = self.freq_proj(spectral_feat)  # [B, 25, freq_dim]

        # Dual-domain fusion
        z_fused = torch.cat([z_time, z_freq], dim=-1)
        tokens = self.drop(self.norm(z_fused))
        coords = self.norm_coords.to(dtype=tokens.dtype, device=tokens.device)
        pos = self.pos_mlp(coords).expand(B, -1, -1)
        return tokens, pos


__all__ = ["LegacyDualDomainTokenizer"]
