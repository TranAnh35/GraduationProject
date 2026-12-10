"""Direct Raw PECT UDA Models & Architectures.

Provides:
- DirectRawEncoder: Raw signal [B, 25, 128] or [B, 5, 5, 128] -> Feature representation h in R^128.
- DetectionHead: residual classifier, or the original compact head for legacy weights.
- DomainDiscriminator / CDANConditioningHead: architecture-matched domain classifiers.
- DirectUDAModel: Unified module container for Direct PECT UDA.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union
import torch
import torch.nn as nn

try:
    from ...configs.config import CrossConditionConfig
except ImportError:  # Allow legacy top-level ``uda.models`` imports.
    from configs.config import CrossConditionConfig


class TemporalResidualBlock(nn.Module):
    """Residual convolutions over time, without minibatch running statistics."""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, 5, stride=stride, padding=2, bias=False)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 5, padding=2, bias=False)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.skip = (nn.Identity() if in_channels == out_channels and stride == 1 else
                     nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.norm2(self.conv2(self.act(self.norm1(self.conv1(x)))))
        return self.act(self.skip(x) + residual)


class PECTResidualBackbone(nn.Module):
    """Time-resolved patch, center/contrast and spectral branches, independent of JEPA.

    Flattening the downsampled temporal axis preserves its ordering. No fixed
    time slices or global temporal mean/max replace the waveform (FM11/FM36).
    """
    def __init__(self):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Conv1d(25, 64, 7, padding=3, bias=False), nn.GroupNorm(8, 64), nn.GELU(),
            TemporalResidualBlock(64, 64), TemporalResidualBlock(64, 128, 2),
            TemporalResidualBlock(128, 128), TemporalResidualBlock(128, 256, 2),
            TemporalResidualBlock(256, 256),
        )
        self.temporal_projection = nn.Sequential(nn.Flatten(), nn.Linear(256 * 32, 128), nn.LayerNorm(128), nn.GELU())
        self.center = nn.Sequential(
            nn.Conv1d(2, 32, 7, padding=3, bias=False), nn.GroupNorm(8, 32), nn.GELU(),
            TemporalResidualBlock(32, 64, 2), TemporalResidualBlock(64, 64, 2),
            nn.Flatten(), nn.Linear(64 * 32, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.spectral = nn.Sequential(
            nn.Linear(3 * 65 * 3, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Linear(256, 128), nn.LayerNorm(128),
        )

    def forward(self, probes: torch.Tensor) -> torch.Tensor:
        # [B,25,128]: channels encode probe identity; convolutions follow time.
        center, context = probes[:, 0], probes[:, 1:].mean(dim=1)
        contrast = center - context
        center_features = self.center(torch.stack((center, contrast), dim=1))
        spectrum = torch.fft.rfft(torch.stack((center, context, contrast), dim=1), dim=-1, norm="ortho")
        magnitude = spectrum.abs()
        spectral_input = torch.stack((torch.log1p(magnitude), spectrum.real / magnitude.clamp_min(1e-6),
                                      spectrum.imag / magnitude.clamp_min(1e-6)), dim=-1).flatten(1)
        return self.fusion(torch.cat((self.temporal_projection(self.temporal(probes)), center_features,
                                      self.spectral(spectral_input)), dim=-1))


class NormalizedResidualBlock(nn.Module):
    """The same trainable feature block for raw-input and frozen-JEPA models."""
    def __init__(self, dimension: int = 128, hidden_dim: int = 512, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.fc1 = nn.Linear(dimension, hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dimension)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.fc2(self.dropout(self.act(self.fc1(self.norm(h)))))


class MatchedResidualBackbone(nn.Sequential):
    """Identical 4-block, width-512 feature network after each input projection.

    Raw signals and JEPA latents have different input widths. Only their linear
    input projections differ; no convolution/Fourier branch is exclusive to raw.
    """
    def __init__(self):
        super().__init__(*[NormalizedResidualBlock() for _ in range(4)])


class DirectRawEncoder(nn.Module):
    """Direct Raw PECT Encoder processing 25-probe concentric star signals.
    
    Input: raw signal [B, 25, 128] or [B, 5, 5, 128].
    Output: feature representation in R^128.

    Matched residual MLP, or earlier independent CNNs for loading old weights.
    No JEPA modules are registered here.
    """
    def __init__(self, config: Optional[CrossConditionConfig] = None, architecture: str = "legacy"):
        super().__init__()
        if config is None:
            config = CrossConditionConfig()
        self.config = config
        if architecture not in {"legacy", "pect_resnet", "matched_mlp"}:
            raise ValueError(f"Unknown Direct architecture: {architecture}")
        self.architecture = architecture
        
        # Keep old tensor keys for existing checkpoints.
        if architecture == "matched_mlp":
            # Build the common blocks BEFORE the shape-specific projection so
            # equal seeds give exactly the same backbone/head initialization.
            self.backbone = MatchedResidualBackbone()
            self.input_projection = nn.Linear(25 * 128, 128)
        else:
            self.backbone = PECTResidualBackbone() if architecture == "pect_resnet" else nn.Sequential(
                nn.Conv1d(128, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(64), nn.GELU(),
                nn.Conv1d(64, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(128), nn.GELU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            )
        self.out_dim = 128

    def forward_features(
        self,
        x: torch.Tensor,
        bg_ref_energy: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Autograd feature extraction path.
        
        Args:
            x: Raw signal tensor [B, 25, 128] or [B, 5, 5, 128].
            bg_ref_energy: Optional background energy reference.
        Returns:
            h: Pooled feature tensor [B, 128] with autograd graph intact.
        """
        # Support both [B, 25, 128] and [B, 5, 5, 128]
        if x.ndim == 3 and x.shape[1] == 25:
            x_patch = x.view(-1, 5, 5, x.shape[-1])
        elif x.ndim == 4 and x.shape[1] == 5 and x.shape[2] == 5:
            x_patch = x
        else:
            raise ValueError(
                f"DirectRawEncoder expected [B, 25, 128] or [B, 5, 5, 128], got {tuple(x.shape)}"
            )

        probes = x_patch.reshape(-1, 25, x_patch.shape[-1])
        if probes.shape[-1] != 128:
            raise ValueError("Direct PECT requires exactly 128 temporal samples per probe.")
        if self.architecture == "matched_mlp":
            return self.backbone(self.input_projection(probes.flatten(1)))
        if self.architecture == "pect_resnet":
            return self.backbone(probes)
        sequence = probes.transpose(1, 2).contiguous()
        return self.backbone(sequence)

    def forward(
        self,
        x: torch.Tensor,
        bg_ref_energy: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward_features(x, bg_ref_energy=bg_ref_energy)


class DetectionHead(nn.Module):
    """Native defect detection head with head-input LayerNorm for affine TTA support."""
    def __init__(self, in_features: int = 128, hidden_dim: int = 64, num_classes: int = 2,
                 architecture: str = "legacy"):
        super().__init__()
        self.norm = nn.LayerNorm(in_features)  # Key for affine TTA without layer insertion
        self.architecture = architecture
        if architecture in {"pect_resnet", "matched_mlp"}:
            self.fc1 = nn.Linear(in_features, 256)
            self.hidden_norm = nn.LayerNorm(256)
            self.fc_mid = nn.Linear(256, in_features)
            self.out_norm = nn.LayerNorm(in_features)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(in_features, num_classes)
            return
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.architecture in {"pect_resnet", "matched_mlp"}:
            z = self.norm(h)
            return self.fc2(self.out_norm(z + self.fc_mid(self.act(self.hidden_norm(self.fc1(z))))))
        # h: [B, 128] -> logits: [B, 2]
        return self.fc2(self.act(self.fc1(self.norm(h))))


class DomainDiscriminator(nn.Module):
    """Domain discriminator head for DANN (source=0 vs target=1)."""
    def __init__(self, in_features: int = 128, hidden_dim: int = 64, num_domains: int = 2,
                 architecture: str = "legacy"):
        super().__init__()
        self.architecture = architecture
        if architecture in {"pect_resnet", "matched_mlp"}:
            self.net = nn.Sequential(nn.LayerNorm(in_features), nn.Linear(in_features, 256), nn.GELU(),
                                     nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, num_domains))
            return
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, num_domains)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.architecture in {"pect_resnet", "matched_mlp"}:
            return self.net(h)
        # h: [B, 128] -> domain_logits: [B, 2]
        return self.fc2(self.act(self.fc1(h)))


class CDANConditioningHead(nn.Module):
    r"""Domain discriminator head for CDAN conditioned on multilinear tensor p \otimes h."""
    def __init__(self, in_features: int = 256, hidden_dim: int = 64, num_domains: int = 2,
                 architecture: str = "legacy"):
        super().__init__()
        self.in_features = in_features
        self.architecture = architecture
        if architecture in {"pect_resnet", "matched_mlp"}:
            self.net = nn.Sequential(nn.LayerNorm(in_features), nn.Linear(in_features, 256), nn.GELU(),
                                     nn.LayerNorm(256), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, num_domains))
            return
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, num_domains)

    def forward(self, cond_tensor: torch.Tensor) -> torch.Tensor:
        if self.architecture in {"pect_resnet", "matched_mlp"}:
            if cond_tensor.shape[-1] != self.in_features:
                raise ValueError(f"CDAN requires the {self.in_features}D multilinear product.")
            return self.net(cond_tensor)
        # cond_tensor: [B, 256] -> domain_logits: [B, 2]
        if cond_tensor.shape[-1] != self.fc1.in_features:
            raise ValueError(
                f"CDANConditioningHead expected input dim {self.fc1.in_features} (from Kronecker product p (x) h), "
                f"got {cond_tensor.shape[-1]}. Note: naive concatenation (128+2=130) is strictly rejected!"
            )
        return self.fc2(self.act(self.fc1(cond_tensor)))


class DirectUDAModel(nn.Module):
    """Unified container integrating DirectRawEncoder and Task/Domain heads."""
    def __init__(
        self,
        config: Optional[CrossConditionConfig] = None,
        algorithm: str = "erm",
        architecture: str = "legacy",
    ):
        super().__init__()
        self.algorithm = algorithm.lower()
        self.architecture = architecture
        if architecture != "matched_mlp":
            self.encoder = DirectRawEncoder(config, architecture=architecture)
        self.detection_head = DetectionHead(in_features=128, hidden_dim=64, num_classes=2, architecture=architecture)
        
        if self.algorithm == "dann":
            self.domain_head: Optional[nn.Module] = DomainDiscriminator(
                in_features=128, hidden_dim=64, num_domains=2, architecture=architecture
            )
        else:
            self.domain_head = None

        if self.algorithm in ("cdan", "cdan_multilinear"):
            self.cdan_head: Optional[nn.Module] = CDANConditioningHead(
                in_features=256, hidden_dim=64, num_domains=2, architecture=architecture
            )
        else:
            self.cdan_head = None

        if architecture == "matched_mlp":
            # Heads then shared backbone then input projection: same creation
            # order as LatentFeatureUDAModel, independent of input width.
            self.encoder = DirectRawEncoder(config, architecture=architecture)

    def forward_features(
        self,
        x: torch.Tensor,
        bg_ref_energy: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.encoder.forward_features(x, bg_ref_energy=bg_ref_energy)

    def forward(
        self,
        x: torch.Tensor,
        bg_ref_energy: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.forward_features(x, bg_ref_energy=bg_ref_energy)
        return self.detection_head(h)
