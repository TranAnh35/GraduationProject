"""Residual latent adapter and task/domain heads; JEPA remains external and frozen."""
from __future__ import annotations
from typing import Dict, Optional, Union
import torch
from torch import nn
try:
    from ..pipeline.model_types import AlgorithmType, LatentAdapterConfig
    from ..models.adaptation.models import (DetectionHead, DomainDiscriminator, CDANConditioningHead,
                              NormalizedResidualBlock, MatchedResidualBackbone)
    from ..models.adaptation.methods import gradient_reversal, multilinear_conditioning, compute_entropy_weights
except ImportError:
    from pipeline.model_types import AlgorithmType, LatentAdapterConfig
    from models.adaptation.models import (DetectionHead, DomainDiscriminator, CDANConditioningHead,
                            NormalizedResidualBlock, MatchedResidualBackbone)
    from models.adaptation.methods import gradient_reversal, multilinear_conditioning, compute_entropy_weights

TaskHead = DetectionHead
DomainHead = DomainDiscriminator
CDANDomainHead = CDANConditioningHead

class ResidualAdapter(nn.Module):
    """Residual Feature Adapter g_psi(h) = h + Linear(64, 128)(GELU(Linear(128, 64)(h))).
    
    Initializes last linear layer weights and biases to zero, ensuring an exact
    identity mapping g_psi(h) = h at initialization.
    """
    def __init__(
        self,
        in_dim: int = 128,
        hidden_dim: int = 64,
        out_dim: int = 128,
        dropout: float = 0.1,
        zero_init_last: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim

        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, out_dim)

        if zero_init_last:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connection: g_psi(h) = h + residual."""
        residual = self.fc2(self.dropout(self.act(self.fc1(h))))
        return h + residual



NormalizedResidualAdapter = NormalizedResidualBlock


class LatentFeatureUDAModel(nn.Module):
    """Integrated Adapter and Heads Model for Latent UDA on Frozen JEPA.
    
    STRICT CONTRACT:
    Does NOT register JEPA as a submodule. All parameters belong strictly to
    the adapter, task head, and domain head.
    """
    def __init__(
        self,
        adapter_config: Optional[LatentAdapterConfig] = None,
        algorithm: Union[str, AlgorithmType] = AlgorithmType.A1_ERM,
    ):
        super().__init__()
        if adapter_config is None:
            adapter_config = LatentAdapterConfig()
        adapter_config.validate()

        self.adapter_config = adapter_config
        self.architecture = adapter_config.architecture
        self.algorithm = (
            AlgorithmType.from_str(algorithm)
            if isinstance(algorithm, (str, AlgorithmType))
            else algorithm
        )

        if self.architecture == "pect_resnet":
            self.adapter = nn.Sequential(*[
                NormalizedResidualAdapter(adapter_config.input_dim, adapter_config.hidden_dim, adapter_config.dropout)
                for _ in range(adapter_config.depth)
            ])
        elif self.architecture != "matched_mlp":
            self.adapter = ResidualAdapter(
                in_dim=adapter_config.input_dim, hidden_dim=adapter_config.hidden_dim,
                out_dim=adapter_config.output_dim, dropout=adapter_config.dropout,
                zero_init_last=adapter_config.zero_init_last,
            )
        self.task_head = TaskHead(in_features=adapter_config.output_dim, hidden_dim=64, num_classes=2,
                                 architecture=self.architecture)
        # Compatibility alias
        self.detection_head = self.task_head

        if self.algorithm == AlgorithmType.A3_DANN:
            self.domain_head: Optional[nn.Module] = DomainHead(
                in_features=adapter_config.output_dim, hidden_dim=64, num_domains=2, architecture=self.architecture
            )
        else:
            self.domain_head = None

        if self.algorithm == AlgorithmType.A4_CDAN_MULTILINEAR:
            self.cdan_head: Optional[nn.Module] = CDANDomainHead(
                in_features=adapter_config.output_dim * 2, hidden_dim=64, num_domains=2, architecture=self.architecture
            )
        else:
            self.cdan_head = None

        if self.architecture == "matched_mlp":
            # Same heads/backbone and RNG order as Direct. The input layer is
            # linear in both branches; only its input width differs (128/3200).
            self.adapter = MatchedResidualBackbone()
            self.input_projection = nn.Linear(128, 128)
            nn.init.eye_(self.input_projection.weight)
            nn.init.zeros_(self.input_projection.bias)

    def adapt(self, h: torch.Tensor) -> torch.Tensor:
        """Adapts representations through residual projection."""
        if self.architecture == "matched_mlp":
            h = self.input_projection(h)
        return self.adapter(h)

    def forward_features(self, h: torch.Tensor) -> torch.Tensor:
        """Alias for adapt matching DirectRawEncoder API."""
        return self.adapt(h)

    def forward(
        self,
        h: torch.Tensor,
        alpha_grl: float = 1.0,
        return_dict: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward pass across adapter, task head, and domain discriminator."""
        z = self.adapt(h)
        task_logits = self.task_head(z)

        if not return_dict:
            return task_logits

        out: Dict[str, torch.Tensor] = {"features": z, "task_logits": task_logits}

        if self.algorithm == AlgorithmType.A3_DANN and self.domain_head is not None:
            z_rev = gradient_reversal(z, lambda_=alpha_grl)
            domain_logits = self.domain_head(z_rev)
            out["domain_logits"] = domain_logits

        elif self.algorithm == AlgorithmType.A4_CDAN_MULTILINEAR and self.cdan_head is not None:
            probs = torch.softmax(task_logits, dim=-1)
            multilinear_repr = multilinear_conditioning(z, probs, detach_probs=True)
            pz_rev = gradient_reversal(multilinear_repr, lambda_=alpha_grl)
            domain_logits = self.cdan_head(pz_rev)
            entropy_weights = compute_entropy_weights(probs)
            out["domain_logits"] = domain_logits
            out["entropy_weights"] = entropy_weights

        return out

