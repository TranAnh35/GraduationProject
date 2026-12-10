"""Entropy TTA on downstream normalization; the pretrained JEPA stays external."""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn


def prepare_entropy_tta(model: nn.Module, learning_rate: float) -> torch.optim.Optimizer:
    """Adapt legacy head affine, or normalization across the upgraded downstream model."""
    if learning_rate <= 0:
        raise ValueError("TTA learning_rate must be positive.")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    head = getattr(model, "task_head", None) or getattr(model, "detection_head", None)
    norm = getattr(head, "norm", None)
    if not isinstance(norm, nn.LayerNorm):
        raise TypeError("Entropy TTA requires a downstream task-head LayerNorm.")
    norms = [norm]
    if getattr(model, "architecture", "legacy") in {"pect_resnet", "matched_mlp"}:
        norms = [module for name, module in model.named_modules()
                 if isinstance(module, (nn.LayerNorm, nn.GroupNorm))
                 and not name.startswith(("domain_head", "cdan_head"))]
    parameters = []
    for module in norms:
        for parameter in (module.weight, module.bias):
            if parameter is not None:
                parameter.requires_grad_(True)
                parameters.append(parameter)
    optimizer = torch.optim.Adam(parameters, lr=float(learning_rate))
    return optimizer


def reset_entropy_tta(
    model: nn.Module, source_state: dict[str, torch.Tensor], learning_rate: float,
) -> torch.optim.Optimizer:
    """Reset an episodic scan to source-only weights and a fresh optimizer."""
    model.load_state_dict(source_state, strict=True)
    optimizer = prepare_entropy_tta(model, learning_rate)
    if optimizer.state:
        raise AssertionError("Episodic TTA optimizer must start with empty Adam state.")
    return optimizer


def entropy_update(model: nn.Module, optimizer: torch.optim.Optimizer, batches: Iterable[torch.Tensor]) -> float:
    """Perform one entropy update over unlabeled downstream-model inputs."""
    # Keep dropout/BatchNorm and every other stateful layer frozen; gradients
    # still flow through the selected normalization affine parameters in eval mode.
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for inputs in batches:
        logits = model(inputs)
        probs = torch.softmax(logits, dim=-1)
        losses.append(-(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=-1).mean())
    if not losses:
        raise ValueError("TTA needs at least one non-empty unlabeled batch.")
    loss = torch.stack(losses).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("TTA entropy became non-finite.")
    loss.backward()
    for parameter in (p for group in optimizer.param_groups for p in group["params"]):
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise FloatingPointError("TTA normalization gradient is missing or non-finite.")
    optimizer.step()
    model.eval()
    return float(loss.detach().cpu())
