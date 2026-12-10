"""UDA Methods, Mathematical Operations, and Autograd Objectives.

Provides:
- GradientReversalFunction & gradient_reversal: GRL autograd with single lambda scaling.
- compute_unbiased_covariance & coral_loss: Deep CORAL sample covariance distance (1 / (4*d^2)).
- multilinear_conditioning & compute_entropy_weights: CDAN p (x) h in R^256 and certainty weights.
- Loss computation engines: ERM, Deep CORAL, DANN, CDAN-multilinear.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Gradient Reversal Layer (Criterion V10)
# ==============================================================================

class GradientReversalFunction(torch.autograd.Function):
    """Gradient Reversal Layer (GRL).
    
    Forward:
        Identity mapping: f(x) = x.
    Backward:
        Inverts and scales incoming gradients: grad_x = -lambda * grad_y.
        CRITICAL: Single lambda scaling occurs strictly here.
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        return -ctx.lambda_ * grad_output, None


def gradient_reversal(x: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
    """Applies GRL with scaling factor lambda_."""
    return GradientReversalFunction.apply(x, lambda_)


# Backward compatibility alias
grad_reverse = gradient_reversal


# ==============================================================================
# 2. Covariance & CORAL Loss (Criterion V12)
# ==============================================================================

def compute_unbiased_covariance(features: torch.Tensor) -> torch.Tensor:
    """Computes unbiased sample covariance matrix using denominator (n - 1).
    
    Handles singular and singleton batches (n <= 1) safely by returning zeros [d, d],
    preventing ZeroDivisionError and NaN.
    """
    n, d = features.shape
    if n <= 1:
        return torch.zeros((d, d), device=features.device, dtype=features.dtype)
    mean = torch.mean(features, dim=0, keepdim=True)
    centered = features - mean
    cov = torch.matmul(centered.t(), centered) / float(n - 1)
    return cov


# Backward compatibility alias
compute_covariance = compute_unbiased_covariance


def coral_loss(source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
    """Computes Deep CORAL loss:
    
    L_coral = (1 / (4 * d^2)) * sum_{i,j} (C_{S,ij} - C_{T,ij})^2
    
    CRITICAL NUMERICAL STABILITY (V12):
    Calculates the sum of squared differences directly. Does NOT call
    `torch.norm()**2` which computes sqrt(u)**2, avoiding the 1 / (2*sqrt(0)) = Inf
    singularity when C_S == C_T.
    """
    d = source_features.size(1)
    cov_s = compute_unbiased_covariance(source_features)
    cov_t = compute_unbiased_covariance(target_features)
    diff = cov_s - cov_t
    frobenius_sq = torch.sum(diff * diff)
    return frobenius_sq / (4.0 * float(d * d))


# ==============================================================================
# 3. CDAN Multilinear Conditioning & Entropy Weights (Criterion V13)
# ==============================================================================

def multilinear_conditioning(
    features: torch.Tensor,
    softmax_probs: torch.Tensor,
    detach_probs: bool = True,
) -> torch.Tensor:
    """Computes multilinear conditioning tensor Kronecker product p \\otimes h in R^{B x 256}.
    
    Args:
        features: Feature representations [B, 128].
        softmax_probs: Softmax class probabilities [B, 2].
        detach_probs: If True, detaches probabilities to prevent adversarial gradients
                      from destabilizing the task classifier calibration (Criterion V13).
    Returns:
        Tensor of shape [B, 256].
    """
    if features.ndim != 2 or softmax_probs.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors, got features {features.shape}, probs {softmax_probs.shape}"
        )
    B, d = features.shape
    B_p, num_classes = softmax_probs.shape
    if B != B_p:
        raise ValueError(f"Batch size mismatch: features {B} vs probs {B_p}")
    if d != 128 or num_classes != 2:
        raise ValueError(f"Expected d=128 and num_classes=2, got d={d}, num_classes={num_classes}")

    p = softmax_probs.detach() if detach_probs else softmax_probs
    # Outer product per batch item: [B, 2, 1] @ [B, 1, 128] -> [B, 2, 128] -> flatten [B, 256]
    outer = torch.bmm(p.unsqueeze(2), features.unsqueeze(1))
    return outer.reshape(B, num_classes * d)


# Backward compatibility alias
compute_cdan_multilinear = multilinear_conditioning


def compute_entropy_weights(
    softmax_probs: torch.Tensor,
    eps: float = 1e-6,
    normalize_batch: bool = True,
) -> torch.Tensor:
    """Computes CDAN entropy conditioning weights: w(H) = 1 + exp(-H(p))."""
    entropy = -torch.sum(softmax_probs * torch.log(softmax_probs + eps), dim=-1)
    weights = 1.0 + torch.exp(-entropy)
    if normalize_batch and weights.numel() > 0:
        mean_w = torch.mean(weights)
        if mean_w > 0:
            weights = weights / mean_w
    return weights


# ==============================================================================
# 4. Step Loss Computation Functions (ERM, CORAL, DANN, CDAN)
# ==============================================================================

def compute_erm_step(
    model: nn.Module,
    source_x: torch.Tensor,
    source_y: torch.Tensor,
    class_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Computes empirical risk minimization (supervised CE) step."""
    if hasattr(model, "forward_features"):
        h_s = model.forward_features(source_x)
        logits_s = model.detection_head(h_s) if hasattr(model, "detection_head") else model(h_s)
    else:
        logits_s = model(source_x)

    loss_cls = F.cross_entropy(logits_s, source_y, weight=class_weights)
    return loss_cls, {"loss_cls": float(loss_cls.item()), "total_loss": float(loss_cls.item())}


def _target_features(model,target_x,isolate_rng=False,rng_seed=None):
    if not isolate_rng:return model.forward_features(target_x)
    devices=[target_x.device.index if target_x.device.index is not None else torch.cuda.current_device()] if target_x.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        if rng_seed is not None:
            torch.random.default_generator.manual_seed(int(rng_seed))
            if target_x.is_cuda:
                with torch.cuda.device(target_x.device):
                    torch.cuda.manual_seed(int(rng_seed))
        return model.forward_features(target_x)


def compute_coral_step(
    model: nn.Module,
    source_x: torch.Tensor,
    source_y: torch.Tensor,
    target_x: torch.Tensor,
    da_coeff: float = 0.01,
    class_weights: Optional[torch.Tensor] = None,
    isolate_target_rng: bool = False,
    target_rng_seed: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Computes Deep CORAL step."""
    h_s = model.forward_features(source_x)
    logits_s = model.detection_head(h_s) if hasattr(model, "detection_head") else model(h_s)
    loss_cls = F.cross_entropy(logits_s, source_y, weight=class_weights)

    h_t = _target_features(model,target_x,isolate_target_rng,target_rng_seed)
    loss_coral = coral_loss(h_s, h_t)
    total_loss = loss_cls + float(da_coeff) * loss_coral

    return total_loss, {
        "loss_cls": float(loss_cls.item()),
        "loss_coral": float(loss_coral.item()),
        "total_loss": float(total_loss.item()),
    }


def compute_dann_step(
    model: nn.Module,
    source_x: torch.Tensor,
    source_y: torch.Tensor,
    target_x: torch.Tensor,
    da_coeff: float = 0.01,
    class_weights: Optional[torch.Tensor] = None,
    isolate_target_rng: bool = False,
    target_rng_seed: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Computes DANN adversarial domain alignment step.
    
    CRITICAL CONTRACT (V10):
    Gradient scaling by lambda is handled strictly inside GRL.
    The domain loss is NOT multiplied by da_coeff in total_loss!
    """
    h_s = model.forward_features(source_x)
    logits_s = model.detection_head(h_s) if hasattr(model, "detection_head") else model(h_s)
    loss_cls = F.cross_entropy(logits_s, source_y, weight=class_weights)

    h_t = _target_features(model,target_x,isolate_target_rng,target_rng_seed)
    h_all = torch.cat([h_s, h_t], dim=0)
    domain_labels = torch.cat([
        torch.zeros(h_s.size(0), dtype=torch.long, device=h_s.device),
        torch.ones(h_t.size(0), dtype=torch.long, device=h_t.device),
    ], dim=0)

    # GRL applies -da_coeff to incoming gradients into encoder
    h_rev = gradient_reversal(h_all, lambda_=da_coeff)
    domain_logits = model.domain_head(h_rev)
    loss_domain = F.cross_entropy(domain_logits, domain_labels)

    # total_loss = loss_cls + loss_domain (NO da_coeff * loss_domain!)
    total_loss = loss_cls + loss_domain
    return total_loss, {
        "loss_cls": float(loss_cls.item()),
        "loss_domain": float(loss_domain.item()),
        "total_loss": float(total_loss.item()),
    }


def compute_cdan_step(
    model: nn.Module,
    source_x: torch.Tensor,
    source_y: torch.Tensor,
    target_x: torch.Tensor,
    da_coeff: float = 0.01,
    class_weights: Optional[torch.Tensor] = None,
    detach_probs: bool = True,
    isolate_target_rng: bool = False,
    target_rng_seed: Optional[int] = None,
    entropy_conditioning: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    r"""Computes CDAN multilinear conditional alignment step with entropy weighting.
    
    CRITICAL CONTRACTS (V10, V13):
    - Uses multilinear conditioning p \otimes h in R^{B x 256}.
    - GRL applies -da_coeff scaling to encoder.
    - Domain loss is NOT multiplied by da_coeff in total_loss!
    """
    h_s = model.forward_features(source_x)
    logits_s = model.detection_head(h_s) if hasattr(model, "detection_head") else model(h_s)
    loss_cls = F.cross_entropy(logits_s, source_y, weight=class_weights)
    probs_s = F.softmax(logits_s, dim=-1)

    h_t = _target_features(model,target_x,isolate_target_rng,target_rng_seed)
    logits_t = model.detection_head(h_t) if hasattr(model, "detection_head") else model(h_t)
    probs_t = F.softmax(logits_t, dim=-1)

    T_s = multilinear_conditioning(h_s, probs_s, detach_probs=detach_probs)
    T_t = multilinear_conditioning(h_t, probs_t, detach_probs=detach_probs)
    T_all = torch.cat([T_s, T_t], dim=0)

    domain_labels = torch.cat([
        torch.zeros(T_s.size(0), dtype=torch.long, device=T_s.device),
        torch.ones(T_t.size(0), dtype=torch.long, device=T_t.device),
    ], dim=0)

    T_rev = gradient_reversal(T_all, lambda_=da_coeff)
    cdan_head = model.cdan_head if hasattr(model, "cdan_head") else model.domain_head
    domain_logits = cdan_head(T_rev)
    loss_domain_raw = F.cross_entropy(domain_logits, domain_labels, reduction="none")
    if entropy_conditioning:
        probs_all = torch.cat([probs_s, probs_t], dim=0)
        entropy_weights = compute_entropy_weights(probs_all, normalize_batch=True)
        loss_domain = torch.mean(entropy_weights * loss_domain_raw)
    else:
        loss_domain = loss_domain_raw.mean()

    total_loss = loss_cls + loss_domain
    return total_loss, {
        "loss_cls": float(loss_cls.item()),
        "loss_domain": float(loss_domain.item()),
        "total_loss": float(total_loss.item()),
    }
