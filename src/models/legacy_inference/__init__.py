"""Legacy Inference Package and Frozen Contract for PECT-JEPA Historical Checkpoints.

Provides:
- load_legacy_jepa_inference: Loads exp60 (131D) and exp64 (133D) models
  with strict=True loading of the exact 60 tensor keys required for downstream feature extraction.
- Frozen Contract Enforcement (V08, V09):
  freeze_jepa_encoder, compute_module_state_sha256, assert_frozen_immutability,
  assert_optimizer_excludes_jepa, and FrozenJEPAContractGuard.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import torch
import torch.nn as nn

try:
    from ...configs.config import CrossConditionConfig
    from ...pipeline.model_types import FrozenViolationError
    from .legacy_tokenizer import LegacyDualDomainTokenizer
    from .legacy_jepa import LegacyInferenceJEPA
except (ImportError, ValueError):
    from src.configs.config import CrossConditionConfig
    try:
        from src.pipeline.model_types import FrozenViolationError
    except ImportError:
        class FrozenViolationError(RuntimeError):
            """Raised when frozen model parameters/buffers or optimizer constraints are violated."""
            pass
    from src.models.legacy_inference.legacy_tokenizer import (
        LegacyDualDomainTokenizer,
    )
    from src.models.legacy_inference.legacy_jepa import (
        LegacyInferenceJEPA,
    )

# Exact 60 tensor keys for downstream feature extraction (10 tokenizer + 50 context_encoder)
LEGACY_USED_KEYS_60: Tuple[str, ...] = (
    # Tokenizer (10 keys)
    "tokenizer.time_proj.weight",
    "tokenizer.time_proj.bias",
    "tokenizer.freq_proj.weight",
    "tokenizer.freq_proj.bias",
    "tokenizer.norm.weight",
    "tokenizer.norm.bias",
    "tokenizer.pos_mlp.0.weight",
    "tokenizer.pos_mlp.0.bias",
    "tokenizer.pos_mlp.2.weight",
    "tokenizer.pos_mlp.2.bias",
    # Context Encoder Block 0 (12 keys)
    "context_encoder.blocks.0.norm1.weight",
    "context_encoder.blocks.0.norm1.bias",
    "context_encoder.blocks.0.attn.qkv.weight",
    "context_encoder.blocks.0.attn.qkv.bias",
    "context_encoder.blocks.0.attn.proj.weight",
    "context_encoder.blocks.0.attn.proj.bias",
    "context_encoder.blocks.0.norm2.weight",
    "context_encoder.blocks.0.norm2.bias",
    "context_encoder.blocks.0.mlp.fc1.weight",
    "context_encoder.blocks.0.mlp.fc1.bias",
    "context_encoder.blocks.0.mlp.fc2.weight",
    "context_encoder.blocks.0.mlp.fc2.bias",
    # Context Encoder Block 1 (12 keys)
    "context_encoder.blocks.1.norm1.weight",
    "context_encoder.blocks.1.norm1.bias",
    "context_encoder.blocks.1.attn.qkv.weight",
    "context_encoder.blocks.1.attn.qkv.bias",
    "context_encoder.blocks.1.attn.proj.weight",
    "context_encoder.blocks.1.attn.proj.bias",
    "context_encoder.blocks.1.norm2.weight",
    "context_encoder.blocks.1.norm2.bias",
    "context_encoder.blocks.1.mlp.fc1.weight",
    "context_encoder.blocks.1.mlp.fc1.bias",
    "context_encoder.blocks.1.mlp.fc2.weight",
    "context_encoder.blocks.1.mlp.fc2.bias",
    # Context Encoder Block 2 (12 keys)
    "context_encoder.blocks.2.norm1.weight",
    "context_encoder.blocks.2.norm1.bias",
    "context_encoder.blocks.2.attn.qkv.weight",
    "context_encoder.blocks.2.attn.qkv.bias",
    "context_encoder.blocks.2.attn.proj.weight",
    "context_encoder.blocks.2.attn.proj.bias",
    "context_encoder.blocks.2.norm2.weight",
    "context_encoder.blocks.2.norm2.bias",
    "context_encoder.blocks.2.mlp.fc1.weight",
    "context_encoder.blocks.2.mlp.fc1.bias",
    "context_encoder.blocks.2.mlp.fc2.weight",
    "context_encoder.blocks.2.mlp.fc2.bias",
    # Context Encoder Block 3 (12 keys)
    "context_encoder.blocks.3.norm1.weight",
    "context_encoder.blocks.3.norm1.bias",
    "context_encoder.blocks.3.attn.qkv.weight",
    "context_encoder.blocks.3.attn.qkv.bias",
    "context_encoder.blocks.3.attn.proj.weight",
    "context_encoder.blocks.3.attn.proj.bias",
    "context_encoder.blocks.3.norm2.weight",
    "context_encoder.blocks.3.norm2.bias",
    "context_encoder.blocks.3.mlp.fc1.weight",
    "context_encoder.blocks.3.mlp.fc1.bias",
    "context_encoder.blocks.3.mlp.fc2.weight",
    "context_encoder.blocks.3.mlp.fc2.bias",
    # Context Encoder Final Norm (2 keys)
    "context_encoder.norm.weight",
    "context_encoder.norm.bias",
)


# ==============================================================================
# Frozen Contract Enforcement (Criteria V08, V09)
# ==============================================================================

def freeze_jepa_encoder(module: nn.Module) -> nn.Module:
    """Enforces absolute freezing on a JEPA encoder or inference module.

    1. Recursively sets module to eval() mode.
    2. Sets requires_grad = False on all parameters.
    3. Clears any residual gradients (param.grad = None).

    Args:
        module: PyTorch module (e.g. CrossConditionJEPA or LegacyInferenceJEPA).

    Returns:
        The frozen module (in-place modification).
    """
    module.eval()
    for param in module.parameters():
        param.requires_grad = False
        param.grad = None
    return module


def compute_module_state_sha256(module: nn.Module) -> str:
    """Computes a deterministic, cryptographic SHA256 checksum across all parameters and buffers.

    Traverses both sorted named_parameters() and sorted named_buffers() to guarantee complete
    cryptographic coverage, including non-persistent buffers (such as 'norm_coords' and 'k_grid'
    registered with persistent=False).

    For each tensor:
    - Moved to CPU
    - Ensured contiguous in memory
    - Parameter/buffer name and raw byte representation fed to SHA256.

    Args:
        module: PyTorch nn.Module.

    Returns:
        64-character lowercase hexadecimal SHA256 string.
    """
    hasher = hashlib.sha256()
    for name, param in sorted(module.named_parameters()):
        hasher.update(name.encode("utf-8"))
        if param is not None:
            hasher.update(param.detach().cpu().contiguous().numpy().tobytes())
    for name, buffer in sorted(module.named_buffers()):
        hasher.update(name.encode("utf-8"))
        if buffer is not None:
            hasher.update(buffer.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def assert_frozen_immutability(
    module: nn.Module,
    expected_hash: str,
    operation_name: str = "downstream_operation",
) -> None:
    """Asserts that module parameters and buffers have not suffered any mutation or gradient leakage.

    Enforces Criterion V08.
    Verifies:
    1. Training mode is inactive across the root module and all submodules.
    2. No parameter has requires_grad=True.
    3. No parameter has accumulated residual gradients (.grad is not None).
    4. Cryptographic SHA256 state hash matches expected_hash exactly.

    Args:
        module: The JEPA module being audited.
        expected_hash: 64-char SHA256 state string computed prior to the operation.
        operation_name: Human-readable description of the operation.

    Raises:
        FrozenViolationError: If current SHA256 != expected_hash, module is in training mode,
            any parameter requires_grad, or any parameter has non-null gradients.
    """
    # 1. Training mode check (ADV-03)
    if module.training:
        raise FrozenViolationError(
            f"Frozen Contract V08 Violated during '{operation_name}': "
            f"Module '{module.__class__.__name__}' is in training mode (training=True)! "
            f"Frozen modules must always remain in eval mode (module.eval())."
        )
    for mod_name, mod in module.named_modules():
        if mod.training:
            raise FrozenViolationError(
                f"Frozen Contract V08 Violated during '{operation_name}': "
                f"Submodule '{mod_name}' is in training mode (training=True)! "
                f"All submodules must remain in eval mode."
            )

    # 2. Parameters requires_grad and .grad check (ADV-04, ADV-07)
    for name, param in module.named_parameters():
        if param.requires_grad:
            raise FrozenViolationError(
                f"Frozen Contract V08 Violated during '{operation_name}': "
                f"Parameter '{name}' has requires_grad=True!"
            )
        if param.grad is not None:
            raise FrozenViolationError(
                f"Frozen Contract V08 Violated during '{operation_name}': "
                f"Parameter '{name}' has residual gradient (.grad is not None)! "
                f"Frozen parameters must never accumulate gradients."
            )

    # 3. Cryptographic hash check (ADV-01)
    current_hash = compute_module_state_sha256(module)
    if current_hash != expected_hash:
        raise FrozenViolationError(
            f"Frozen Contract V08 Violated during '{operation_name}'! "
            f"JEPA state hash mutated! "
            f"Expected: {expected_hash}, Actual: {current_hash}. "
            f"Zero-tolerance enforced: weights and buffers must be strictly immutable."
        )


def _get_storage_data_ptr(tensor: torch.Tensor) -> Optional[int]:
    """Helper to extract the underlying storage pointer of a tensor safely across PyTorch versions."""
    if tensor.numel() == 0:
        return None
    try:
        if hasattr(tensor, "untyped_storage"):
            storage = tensor.untyped_storage()
            return storage.data_ptr() if storage is not None else None
        if hasattr(tensor, "storage"):
            storage = tensor.storage()
            return storage.data_ptr() if storage is not None else None
    except Exception:
        pass
    return None


def assert_optimizer_excludes_jepa(
    optimizer: torch.optim.Optimizer,
    jepa_module: nn.Module,
) -> None:
    """Enforces Criterion V09: Downstream optimizer parameter containment isolation.

    Strictly verifies that NO parameter or buffer belonging to the JEPA module is present
    in any parameter group of the downstream optimizer.
    Defends against:
    - Direct object identity inclusion (id(p)).
    - Data memory pointer aliasing (p.data_ptr()).
    - Storage block sharing via slice/reshape views (storage().data_ptr()).

    Args:
        optimizer: torch.optim.Optimizer instance for downstream adapter, probe, or task head.
        jepa_module: The frozen JEPA module (e.g. LegacyInferenceJEPA or CrossConditionJEPA).

    Raises:
        FrozenViolationError: If any parameter or buffer from jepa_module is found inside the optimizer.
    """
    jepa_id_map: Dict[int, str] = {}
    jepa_data_ptr_map: Dict[int, str] = {}
    jepa_storage_ptr_map: Dict[int, str] = {}

    for name, p in list(jepa_module.named_parameters()) + list(jepa_module.named_buffers()):
        jepa_id_map[id(p)] = name
        if p is not None and p.numel() > 0:
            jepa_data_ptr_map[p.data_ptr()] = name
            s_ptr = _get_storage_data_ptr(p)
            if s_ptr is not None:
                jepa_storage_ptr_map[s_ptr] = name

    violations: List[Tuple[int, str, Tuple[int, ...], str]] = []
    for g_idx, group in enumerate(optimizer.param_groups):
        for p in group.get("params", []):
            p_id = id(p)
            matched_name: Optional[str] = None
            viol_type: str = ""

            if p_id in jepa_id_map:
                matched_name = jepa_id_map[p_id]
                viol_type = "direct_object_id"
            elif p.numel() > 0:
                p_data_ptr = p.data_ptr()
                if p_data_ptr in jepa_data_ptr_map:
                    matched_name = f"{jepa_data_ptr_map[p_data_ptr]} (data_ptr alias)"
                    viol_type = "aliased_data_ptr"
                else:
                    s_ptr = _get_storage_data_ptr(p)
                    if s_ptr is not None and s_ptr in jepa_storage_ptr_map:
                        matched_name = f"{jepa_storage_ptr_map[s_ptr]} (storage alias)"
                        viol_type = "shared_storage_ptr"

            if matched_name is not None:
                violations.append((g_idx, matched_name, tuple(p.shape), viol_type))

    if violations:
        raise FrozenViolationError(
            f"Frozen Contract V09 Violated: Downstream optimizer contains {len(violations)} "
            f"tensor(s) or aliased storage belonging to or sharing memory with the frozen JEPA encoder! "
            f"Violations: {violations}. "
            f"Downstream optimizer must be completely disjoint from JEPA parameters and buffers."
        )


class FrozenJEPAContractGuard:
    """Context manager and runtime guard that automatically verifies JEPA freezing around operations.

    Enforces immutability before and after the protected block.
    Guarantees exception safety: if an exception occurs within the block, the contract guard
    still verifies hash and immutability to ensure the model was not mutated prior to or during the error.

    Example:
        guard = FrozenJEPAContractGuard(jepa_model, "uda_step")
        with guard:
            # perform adapter forward, loss.backward(), and downstream_optimizer.step()
            pass
    """

    def __init__(self, jepa_module: nn.Module, operation_name: str = "unnamed_operation"):
        self.module = jepa_module
        self.operation_name = operation_name
        self.initial_hash: Optional[str] = None

    def __enter__(self) -> "FrozenJEPAContractGuard":
        freeze_jepa_encoder(self.module)
        self.initial_hash = compute_module_state_sha256(self.module)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.initial_hash is not None:
            try:
                assert_frozen_immutability(self.module, self.initial_hash, self.operation_name)
            except FrozenViolationError as fve:
                if exc_type is not None:
                    raise FrozenViolationError(
                        f"Exception safety violation in '{self.operation_name}': "
                        f"JEPA state mutated before/during exception ({exc_type.__name__}: {exc_val})! "
                        f"Underlying cause: {fve}"
                    ) from exc_val
                raise fve


# ==============================================================================
# Model Loading Factory
# ==============================================================================

def load_legacy_jepa_inference(
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    time_input_dim: Optional[int] = None,
    config: Optional[CrossConditionConfig] = None,
    contract_report: Optional[Dict[str, object]] = None,
) -> LegacyInferenceJEPA:
    """Loads a legacy JEPA checkpoint into a frozen LegacyInferenceJEPA instance.

    Auto-detects 131D vs 133D from checkpoint tensor shape and strictly loads
    the exact 60 keys required for downstream feature extraction.

    Args:
        checkpoint_path: Path to best_cross_condition_jepa.pt.
        device: Device to map model and weights to (default "cpu").
        time_input_dim: 131 for exp60, 133 for exp64. If None, auto-detected from checkpoint.
        config: Optional CrossConditionConfig (uses config from checkpoint if None).

    Returns:
        Frozen LegacyInferenceJEPA instance ready for extract_features().
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        full_sd = ckpt["model_state_dict"]
        if config is None and "config" in ckpt:
            config = ckpt["config"]
    elif isinstance(ckpt, dict):
        full_sd = ckpt
    else:
        raise ValueError(f"Unexpected checkpoint format from {path}: {type(ckpt)}")

    # Check for presence of required key to detect time_input_dim
    time_w_key = "tokenizer.time_proj.weight"
    if time_w_key not in full_sd:
        raise KeyError(f"Checkpoint {path} missing critical key: {time_w_key}")

    detected_time_dim = int(full_sd[time_w_key].shape[1])
    if time_input_dim is None:
        time_input_dim = detected_time_dim
    elif time_input_dim != detected_time_dim:
        raise ValueError(
            f"Requested time_input_dim={time_input_dim} does not match checkpoint time_input_dim={detected_time_dim}"
        )

    # Filter the exact 60 keys and verify completeness
    missing_keys = [k for k in LEGACY_USED_KEYS_60 if k not in full_sd]
    if missing_keys:
        raise KeyError(
            f"Checkpoint {path} missing {len(missing_keys)} required legacy keys: {missing_keys}"
        )

    legacy_sd = {k: full_sd[k] for k in LEGACY_USED_KEYS_60}

    # Instantiate model and load with strict=True
    model = LegacyInferenceJEPA(config=config, time_input_dim=time_input_dim)
    model.to(device)
    model.load_state_dict(legacy_sd, strict=True)
    model.freeze()
    freeze_jepa_encoder(model)

    if contract_report is not None:
        contract_report.clear()
        contract_report.update({
            "loader": "legacy_inference_strict_60_v1",
            "strict": True,
            "time_input_dim": int(time_input_dim),
            "checkpoint_state_key_count": len(full_sd),
            "active_extraction_key_count": len(LEGACY_USED_KEYS_60),
            "active_extraction_keys": list(LEGACY_USED_KEYS_60),
            "active_key_mapping": {key: key for key in LEGACY_USED_KEYS_60},
            "discarded_auxiliary_keys": sorted(set(full_sd) - set(LEGACY_USED_KEYS_60)),
            "output_dimension": int(model.config.embed_dim) * 2,
        })

    return model


__all__ = [
    "LegacyDualDomainTokenizer",
    "LegacyInferenceJEPA",
    "LEGACY_USED_KEYS_60",
    "load_legacy_jepa_inference",
    "freeze_jepa_encoder",
    "compute_module_state_sha256",
    "assert_frozen_immutability",
    "assert_optimizer_excludes_jepa",
    "FrozenJEPAContractGuard",
    "FrozenViolationError",
]
