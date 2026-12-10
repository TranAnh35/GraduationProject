"""Deterministic PECT shared warm-up and continuation trainer.

This runner consumes role-safe batch factories. It has no TDMS/annotation loader
and therefore cannot expand data access beyond the capabilities supplied by
the caller.
"""
from __future__ import annotations

from .progress import result_summary, model_label, progress, readable, set_context, transfer_label

import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

try:
    from ..configs.config import CrossConditionConfig
    from ..downstream.feature_uda import LatentFeatureUDAModel
    from ..pipeline.model_types import AlgorithmType, LatentAdapterConfig
    from ..models.adaptation.methods import compute_coral_step, compute_cdan_step, compute_dann_step, compute_erm_step
    from ..models.adaptation.models import DirectUDAModel
    from ..models.adaptation.schedules import compute_grl_alpha, get_cosine_schedule_with_warmup
    from ..models.legacy_inference import (
        FrozenJEPAContractGuard,
        assert_optimizer_excludes_jepa,
        compute_module_state_sha256,
        freeze_jepa_encoder,
    )
    from .artifacts import atomic_json
except ImportError:
    from configs.config import CrossConditionConfig
    from downstream.feature_uda import LatentFeatureUDAModel
    from pipeline.model_types import AlgorithmType, LatentAdapterConfig
    from models.adaptation.methods import compute_coral_step, compute_cdan_step, compute_dann_step, compute_erm_step
    from models.adaptation.models import DirectUDAModel
    from models.adaptation.schedules import compute_grl_alpha, get_cosine_schedule_with_warmup
    from models.legacy_inference import (
        FrozenJEPAContractGuard,
        assert_optimizer_excludes_jepa,
        compute_module_state_sha256,
        freeze_jepa_encoder,
    )
    from pipeline.artifacts import atomic_json


_DOMAIN_PREFIXES = ("domain_head.", "cdan_head.")
_CSV_FIELDS = (
    "phase", "family_id", "cohort", "algorithm", "source_role", "target_role",
    "source_group_id", "arm_id", "downstream_seed",
    "epoch", "batch", "batch_count", "update", "source_trace_fingerprint", "target_trace_fingerprint", "loss_cls", "loss_coral",
    "loss_domain", "total_loss", "lambda", "learning_rate", "grad_norm", "domain_grad_norm", "finite",
    "elapsed_seconds", "updates_per_second", "source_samples", "target_samples", "validation_pr_auc", "checkpoint_selected",
)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _stable_seed(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode("utf-8")).digest()[:8], "big")


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))


def _rng_state() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].detach().cpu())
    if state.get("torch_cuda") is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint has CUDA RNG state but CUDA is unavailable.")
        cuda_states = state["torch_cuda"]
        if isinstance(cuda_states, torch.Tensor):
            cuda_states = [cuda_states]
        if not isinstance(cuda_states, (list, tuple)) or any(
            not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 for value in cuda_states
        ):
            raise ValueError("PECT checkpoint CUDA RNG state must be a sequence of uint8 tensors.")
        # torch.load(map_location=device) remaps these byte states to CUDA, while
        # torch.cuda.set_rng_state_all expects CPU ByteTensors.
        torch.cuda.set_rng_state_all([value.detach().cpu() for value in cuda_states])


def _reconcile_metrics_csv(path: Path, completed_update: int, fieldnames: Sequence[str] = _CSV_FIELDS) -> None:
    """Make the append-only metrics log agree with the authoritative checkpoint.

    A process can be stopped after a CSV flush but before its next checkpoint.
    In that case the checkpoint cursor wins and the uncommitted CSV tail is
    discarded before training resumes.
    """
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(fieldnames):
            raise ValueError("PECT update CSV schema mismatch.")
        rows = list(reader)
    updates = [int(row["update"]) for row in rows]
    if len(updates) != len(set(updates)) or updates != sorted(updates):
        raise ValueError("PECT update CSV contains duplicate or unordered updates.")
    retained = [row for row in rows if int(row["update"]) <= int(completed_update)]
    if len(retained) == len(rows):
        return
    temp_path = path.with_name(path.name + ".tmp")
    try:
        with temp_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(retained)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".v4", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(value, temp_name)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _rotate_checkpoint(latest: Path, previous: Path) -> None:
    if latest.is_file():
        fd, temp_name = tempfile.mkstemp(prefix=".v4", suffix=".tmp", dir=previous.parent)
        os.close(fd)
        try:
            shutil.copyfile(latest, temp_name)
            os.replace(temp_name, previous)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)


def _load_resume_checkpoint(
    latest: Path, previous: Path, map_location: Any, expected_identity_sha: str,
    model: nn.Module,
) -> tuple[Mapping[str, Any], Path]:
    """Load latest, falling back to the previous atomic snapshot if unreadable."""
    errors = []
    for candidate in (latest, previous):
        if not candidate.is_file():
            continue
        try:
            value = torch.load(candidate, map_location=map_location, weights_only=False)
            if not isinstance(value, Mapping):
                raise ValueError("checkpoint payload is not a mapping")
            if value.get("checkpoint_kind") != "v4_phase_v1":
                raise ValueError("checkpoint kind is invalid")
            if value.get("training_identity_sha256") != expected_identity_sha:
                raise ValueError("training identity does not match this phase")
            for key in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "rng_state"):
                if not isinstance(value.get(key), Mapping):
                    raise ValueError(f"checkpoint {key} is missing or malformed")
            current = model.state_dict()
            candidate_state = value["model_state_dict"]
            if set(candidate_state) != set(current):
                raise ValueError("model state keys differ from the requested model")
            for key, tensor in current.items():
                saved_tensor = candidate_state[key]
                if not isinstance(saved_tensor, torch.Tensor) or saved_tensor.shape != tensor.shape:
                    raise ValueError(f"model state tensor is malformed: {key}")
            completed = int(value.get("completed_update", -1))
            if completed < 0 or int(value.get("source_cursor", -1)) != completed:
                raise ValueError("checkpoint update/sampler cursor is malformed")
            return value, candidate
        except Exception as exc:
            errors.append(f"{candidate.name}: {type(exc).__name__}: {exc}")
    detail = "; ".join(errors) or "no checkpoint files found"
    raise FileNotFoundError(f"PECT --resume found no readable latest/previous checkpoint ({detail}).")


def _batch_x(batch: Any, label: str) -> torch.Tensor:
    if isinstance(batch, Mapping):
        for key in ("x", "features", "h"):
            if key in batch:
                value = batch[key]
                if not isinstance(value, torch.Tensor):
                    value = torch.as_tensor(value)
                if value.ndim < 2 or value.shape[0] == 0:
                    raise ValueError(f"{label} batch tensor has an invalid shape: {tuple(value.shape)}")
                return value
        raise ValueError(f"{label} batch has no x/features/h tensor.")
    if isinstance(batch, (tuple, list)) and batch:
        return torch.as_tensor(batch[0])
    return torch.as_tensor(batch)


def _batch_y(batch: Any) -> torch.Tensor:
    if isinstance(batch, Mapping):
        for key in ("y", "labels", "label"):
            if key in batch:
                return torch.as_tensor(batch[key], dtype=torch.long)
        raise ValueError("Source training batch is missing source labels.")
    if isinstance(batch, (tuple, list)) and len(batch) >= 2:
        return torch.as_tensor(batch[1], dtype=torch.long)
    raise ValueError("Source training batch is missing source labels.")


def _trace(batch: Any, label: str) -> str:
    if not isinstance(batch, Mapping) or not batch.get("coordinate_trace_fingerprint"):
        raise ValueError(f"{label} PECT training batch must include a coordinate trace fingerprint.")
    return str(batch["coordinate_trace_fingerprint"])


def source_class_weights(masks: Sequence[np.ndarray], device: str | torch.device = "cpu") -> Tuple[torch.Tensor, Dict[str, int]]:
    """Compute N/(2*N_c) from S-fit masks only."""
    if not masks:
        raise ValueError("At least one S-fit annotation is required for source class weights.")
    positive = sum(int(np.count_nonzero(np.asarray(mask) > 0)) for mask in masks)
    total = sum(int(np.asarray(mask).size) for mask in masks)
    negative = total - positive
    if positive <= 0 or negative <= 0:
        raise ValueError("S-fit labels must contain both classes.")
    counts = torch.tensor([negative, positive], dtype=torch.float32, device=device)
    weights = counts.sum() / (2.0 * counts)
    return weights, {"negative": negative, "positive": positive, "total": total}


def make_model(
    family: str,
    algorithm: str = "source_only",
    *,
    direct_config: Optional[CrossConditionConfig] = None,
    adapter_config: Optional[LatentAdapterConfig] = None,
    architecture: str = "legacy",
) -> nn.Module:
    if architecture not in {"legacy", "pect_resnet", "matched_mlp"}:
        raise ValueError(f"Unsupported PECT architecture: {architecture}")
    if family == "direct":
        if algorithm not in {"source_only", "deep_coral", "dann", "cdan_multilinear"}:
            raise ValueError(f"Unsupported PECT direct algorithm: {algorithm}")
        return DirectUDAModel(direct_config or CrossConditionConfig(), algorithm=algorithm, architecture=architecture)
    if family in {"jepa_restricted", "jepa_full"}:
        if algorithm not in {"source_only", "deep_coral", "dann", "cdan_multilinear"}:
            raise ValueError(f"Unsupported PECT latent algorithm: {algorithm}")
        enum = AlgorithmType.from_str(algorithm)
        if adapter_config is None:
            adapter_config = (LatentAdapterConfig(hidden_dim=512, depth=4, architecture=architecture)
                              if architecture in {"pect_resnet", "matched_mlp"} else LatentAdapterConfig())
        if adapter_config.architecture != architecture:
            raise ValueError("Latent adapter architecture must match the requested model architecture.")
        return LatentFeatureUDAModel(adapter_config, algorithm=enum)
    raise ValueError(f"Unsupported PECT model family: {family}")


def model_from_payload(family: str, algorithm: str, payload: Mapping[str, Any]) -> nn.Module:
    """Old payloads keep the original constructor; new ones declare their architecture."""
    architecture = str(payload.get("model_architecture", "legacy"))
    adapter_values = payload.get("adapter_config")
    model = make_model(family, algorithm, architecture=architecture,
                       adapter_config=LatentAdapterConfig.from_dict(dict(adapter_values)) if adapter_values else None)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model


def branch_from_shared_warmup(
    warmup_model: nn.Module,
    family: str,
    algorithm: str,
    *,
    branch_seed: int,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """Clone common task weights strictly and initialize only declared DA heads."""
    seed_everything(branch_seed)
    if family == "direct":
        model = make_model(family, algorithm, direct_config=warmup_model.encoder.config,
                           architecture=getattr(warmup_model, "architecture", "legacy"))
    else:
        model = make_model(family, algorithm, adapter_config=warmup_model.adapter_config,
                           architecture=getattr(warmup_model, "architecture", "legacy"))
    copy_common_state(warmup_model, model)
    model.to(device)
    return model


def copy_common_state(warmup_model: nn.Module, model: nn.Module) -> None:
    """Load every common task tensor strictly while leaving only DA heads fresh."""
    source_state = warmup_model.state_dict()
    target_state = model.state_dict()
    common_target_keys = {key for key in target_state if not key.startswith(_DOMAIN_PREFIXES)}
    if set(source_state) != common_target_keys:
        missing = sorted(common_target_keys - set(source_state))
        unexpected = sorted(set(source_state) - common_target_keys)
        raise ValueError(f"Shared warm-up common-state mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}.")
    for key in common_target_keys:
        if source_state[key].shape != target_state[key].shape:
            raise ValueError(f"Shared warm-up tensor shape mismatch for {key}.")
        target_state[key] = source_state[key].detach().clone()
    model.load_state_dict(target_state, strict=True)


def train_phase(
    model: nn.Module,
    *,
    source_batch: Callable[[int], Mapping[str, Any]],
    phase: str,
    algorithm: str,
    update_count: int,
    training_identity: Mapping[str, Any],
    learning_rate: float,
    weight_decay: float,
    grad_clip: float,
    da_lambda: float,
    class_weights: torch.Tensor,
    device: str | torch.device,
    context: Optional[Mapping[str, Any]] = None,
    target_batch: Optional[Callable[[int], Mapping[str, Any]]] = None,
    frozen_jepa: nn.Module | None = None,
    checkpoint_dir: str | Path | None = None,
    checkpoint_interval: int = 100,
    resume: bool = False,
    final_state_path: str | Path | None = None,
    heartbeat_seconds: float = 15.0,
    progress_callback: Optional[Callable[[Mapping[str, Any]], None]] = None,
    validation_callback: Optional[Callable[[nn.Module, int, int], float | Mapping[str, Any]]] = None,
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float = 0.0,
    epoch_count: int | None = None,
    early_stopping_enabled: bool = False,
    early_stopping_min_epochs: int = 0,
    early_stopping_monitor: str = "source_validation_ap",
) -> Dict[str, Any]:
    """Run one fixed PECT phase, with deterministic streams and exact resume state."""
    if phase not in {"source_warmup", "source_only_continuation", "da_continuation"}:
        raise ValueError(f"Unsupported PECT training phase: {phase}")
    if algorithm not in {"source_only", "deep_coral", "dann", "cdan_multilinear"}:
        raise ValueError(f"Unsupported PECT algorithm: {algorithm}")
    if phase == "da_continuation" and (algorithm == "source_only" or target_batch is None):
        raise ValueError("DA continuation requires an adaptation algorithm and T-adapt provider.")
    if phase != "da_continuation" and algorithm != "source_only":
        raise ValueError("Warm-up and source-only continuation use algorithm=source_only.")
    if update_count <= 0 or learning_rate <= 0 or weight_decay < 0 or grad_clip <= 0 or da_lambda < 0:
        raise ValueError("Invalid PECT training budget or optimizer values.")
    if checkpoint_interval <= 0 or heartbeat_seconds <= 0 or heartbeat_seconds > 15:
        raise ValueError("Checkpoint interval must be positive and heartbeat must be in (0, 15] seconds.")
    if (early_stopping_patience is not None and early_stopping_patience <= 0) or early_stopping_min_delta < 0:
        raise ValueError("Early-stopping patience must be positive and min_delta non-negative.")
    if validation_callback is not None and early_stopping_patience is None:
        raise ValueError("Source-validation checkpoint selection requires configured early_stopping_patience.")
    if epoch_count is not None and epoch_count <= 0:
        raise ValueError("epoch_count must be positive when supplied.")
    if not isinstance(early_stopping_enabled, bool) or isinstance(early_stopping_min_epochs, bool) \
            or not isinstance(early_stopping_min_epochs, int) or early_stopping_min_epochs < 0:
        raise ValueError("Invalid early-stopping enabled/minimum-epochs settings.")
    if early_stopping_enabled and (validation_callback is None or early_stopping_patience is None):
        raise ValueError("Enabled early stopping requires source validation and patience.")
    if early_stopping_enabled and epoch_count is not None and early_stopping_min_epochs > epoch_count:
        raise ValueError("Early-stopping minimum epochs exceed the phase's epoch limit.")
    if not isinstance(early_stopping_monitor, str) or early_stopping_monitor not in {"source_validation_loss", "source_validation_ap"}:
        raise ValueError("Unsupported source-validation early-stopping monitor.")
    loss_monitor = early_stopping_monitor == "source_validation_loss"
    csv_fields = (_CSV_FIELDS + ("validation_loss", "validation_roc_auc", "validation_monitor", "validation_monitor_value")
                  if loss_monitor else _CSV_FIELDS)
    target_device = torch.device(device)
    model.to(target_device)
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("PECT training requires FP32 model parameters.")
    if frozen_jepa is not None:
        freeze_jepa_encoder(frozen_jepa)

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("PECT trainable model has no parameters requiring gradients.")
    domain_parameter_ids = {
        id(parameter)
        for name in ("domain_head", "cdan_head")
        for module in [getattr(model, name, None)]
        if isinstance(module, nn.Module)
        for parameter in module.parameters()
    }
    task_trainable = [parameter for parameter in trainable if id(parameter) not in domain_parameter_ids]
    domain_trainable = [parameter for parameter in trainable if id(parameter) in domain_parameter_ids]
    if not task_trainable:
        raise ValueError("PECT model has no common task parameters.")
    optimizer = torch.optim.AdamW(trainable, lr=float(learning_rate), weight_decay=float(weight_decay))
    if frozen_jepa is not None:
        assert_optimizer_excludes_jepa(optimizer, frozen_jepa)
    warmup_steps = int(update_count * 0.1) if phase == "source_warmup" else 0
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=update_count, min_lr_ratio=0.05,
    )
    context_data = dict(context or {})
    display_context = dict(Model=model_label(context_data.get("family_id", "model"), algorithm, context_data.get("downstream_seed")),
                           Task=readable(phase), Device=str(device), Architecture=readable(getattr(model, "architecture", "legacy")),
                           Transfer=transfer_label(context_data.get("arm_id", "")), File="")
    set_context(**display_context)
    identity = {
        **dict(training_identity),
        "phase": phase,
        "algorithm": algorithm,
        "update_count": int(update_count),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "grad_clip": float(grad_clip),
        "da_lambda": float(da_lambda),
        "stream_contract": "coordinate_trace_seed_v1",
        "selection_policy": (("source_selection_loss_v1" if loss_monitor else "source_selection_pr_auc_v1")
                             if validation_callback is not None else "none"),
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": float(early_stopping_min_delta),
        "epoch_count": epoch_count,
    }
    # Missing flags retain the old fixed-budget checkpoint identity.
    if early_stopping_enabled:
        identity.update(early_stopping_enabled=True, early_stopping_min_epochs=int(early_stopping_min_epochs))
    if loss_monitor:
        identity["early_stopping_monitor"] = early_stopping_monitor
    identity_sha = _sha(identity)
    out_dir = Path(checkpoint_dir).resolve() if checkpoint_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        identity_path = out_dir / "training_identity.json"
        if identity_path.is_file():
            existing_identity = json.loads(identity_path.read_text(encoding="utf-8"))
            if existing_identity != json.loads(_canonical(identity)):
                raise ValueError("Existing PECT training directory has a different immutable identity.")
        else:
            atomic_json(identity_path, identity)
    latest_path = out_dir / "latest.pt" if out_dir else None
    previous_path = out_dir / "previous.pt" if out_dir else None
    csv_path = out_dir / "metrics_update.csv" if out_dir else None

    start_update = 0
    best_validation_pr_auc: float | None = None
    best_validation_score = best_validation_loss = best_validation_roc_auc = None
    best_validation_update: int | None = None
    best_model_state: Dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    last_sampler_epoch = 0
    source_samples_seen = target_samples_seen = 0
    best_validation_epoch = None
    last_validation_pr_auc = None
    last_validation_loss = last_validation_roc_auc = None
    last_validated_epoch = 0
    if resume:
        if latest_path is None:
            raise FileNotFoundError("PECT --resume requires a checkpoint directory in the same phase root.")
        saved, restored_from = _load_resume_checkpoint(
            latest_path, previous_path, target_device, identity_sha, model,
        )
        if restored_from != latest_path:
            print(f"PECT resume: latest checkpoint unreadable; restoring {restored_from.name}.", flush=True)
            # Publish the recovered snapshot as latest before any subsequent rotation.
            # Otherwise the next save could rotate the corrupt file over the valid fallback.
            _atomic_torch_save(dict(saved), latest_path)
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        start_update = int(saved["completed_update"])
        best_validation_pr_auc = saved.get("best_validation_pr_auc")
        best_validation_score = saved.get("best_validation_score", best_validation_pr_auc)
        best_validation_loss = saved.get("best_validation_loss")
        best_validation_roc_auc = saved.get("best_validation_roc_auc")
        best_validation_update = saved.get("best_validation_update")
        best_model_state = saved.get("best_model_state_dict")
        epochs_without_improvement = int(saved.get("epochs_without_improvement", 0))
        last_sampler_epoch = int(saved.get("last_sampler_epoch", 0))
        source_samples_seen = int(saved.get("source_samples_seen", 0))
        target_samples_seen = int(saved.get("target_samples_seen", 0))
        best_validation_epoch = saved.get("best_validation_epoch")
        last_validation_pr_auc = saved.get("last_validation_pr_auc")
        last_validation_loss = saved.get("last_validation_loss")
        last_validation_roc_auc = saved.get("last_validation_roc_auc")
        last_validated_epoch = int(saved.get("last_validated_epoch", 0))
        if not 0 <= start_update <= update_count:
            raise ValueError("PECT checkpoint update lies outside the configured phase budget.")
        if saved.get("source_cursor") != start_update or saved.get("target_cursor") != (start_update if target_batch else None):
            raise ValueError("PECT resume sampler cursors disagree with completed update count.")
        for key, batch_factory in (("source_sampler_state", source_batch), ("target_sampler_state", target_batch)):
            state = saved.get(key)
            loader = getattr(batch_factory, "load_state_dict", None) if batch_factory is not None else None
            if state is not None:
                if not callable(loader):
                    raise ValueError(f"Checkpoint contains {key}, but configured batch factory cannot restore it.")
                loader(state)
        _restore_rng_state(saved["rng_state"])
    elif latest_path is not None and latest_path.exists():
        raise FileExistsError("PECT phase root already has checkpoints; use --resume or a new root.")

    if resume and csv_path is not None:
        _reconcile_metrics_csv(csv_path, start_update, csv_fields)

    if start_update == 0:
        rng_phase = "source_warmup" if phase == "source_warmup" else "source_continuation"
        seed_everything(_stable_seed(identity.get("source_group_id", ""), identity.get("downstream_seed", 0), rng_phase))

    def write_update(row: Mapping[str, Any]) -> None:
        if csv_path is None:
            return
        new_file = not csv_path.exists()
        with csv_path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=csv_fields, extrasaction="raise")
            if new_file:
                writer.writeheader()
            writer.writerow({key: row.get(key, "") for key in csv_fields})
            stream.flush()
            os.fsync(stream.fileno())

    def save_checkpoint(update: int, metrics: Mapping[str, Any], trace_ids: Mapping[str, Any]) -> None:
        if latest_path is None or previous_path is None:
            return
        _rotate_checkpoint(latest_path, previous_path)
        _atomic_torch_save({
            "checkpoint_kind": "v4_phase_v1",
            "model_architecture": getattr(model, "architecture", "legacy"),
            "adapter_config": model.adapter_config.to_dict() if hasattr(model, "adapter_config") else None,
            "training_identity_sha256": identity_sha,
            "training_identity": identity,
            "phase": phase,
            "algorithm": algorithm,
            "completed_update": int(update),
            "source_cursor": int(update),
            "target_cursor": int(update) if target_batch else None,
            "source_trace_fingerprint": trace_ids.get("source"),
            "target_trace_fingerprint": trace_ids.get("target"),
            "source_sampler_state": (source_batch.state_dict() if callable(getattr(source_batch, "state_dict", None)) else None),
            "target_sampler_state": (target_batch.state_dict() if target_batch is not None and callable(getattr(target_batch, "state_dict", None)) else None),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "rng_state": _rng_state(),
            "metrics": dict(metrics),
            "best_validation_pr_auc": best_validation_pr_auc,
            "best_validation_score": best_validation_score,
            "best_validation_loss": best_validation_loss,
            "best_validation_roc_auc": best_validation_roc_auc,
            "best_validation_update": best_validation_update,
            "best_model_state_dict": best_model_state,
            "epochs_without_improvement": epochs_without_improvement,
            "last_sampler_epoch": last_sampler_epoch,
            "source_samples_seen": source_samples_seen,
            "target_samples_seen": target_samples_seen,
            "best_validation_epoch": best_validation_epoch,
            "last_validation_pr_auc": last_validation_pr_auc,
            "last_validation_loss": last_validation_loss,
            "last_validation_roc_auc": last_validation_roc_auc,
            "last_validated_epoch": last_validated_epoch,
        }, latest_path)

    model.train()
    if frozen_jepa is not None:
        freeze_jepa_encoder(frozen_jepa)
    start_time = time.monotonic()
    last_heartbeat = start_time
    final_metrics: Dict[str, Any] = {}
    last_traces: Dict[str, Any] = {"source": None, "target": None}

    def stop_criterion_met() -> bool:
        return bool(validation_callback is not None and early_stopping_patience is not None
                    and (early_stopping_enabled or epoch_count is None)
                    and last_validated_epoch >= early_stopping_min_epochs
                    and epochs_without_improvement >= early_stopping_patience)
    if start_update:
        final_metrics = dict(saved.get("metrics", {}))
        last_traces = {"source": saved.get("source_trace_fingerprint"),
                       "target": saved.get("target_trace_fingerprint")}

    guard = FrozenJEPAContractGuard(frozen_jepa, f"v4_{phase}") if frozen_jepa is not None else None
    if guard is not None:
        guard.__enter__()
    update_bar = None
    epoch_loss_sum, epoch_loss_count, display_epoch = 0.0, 0, None
    source_samples_at_start = source_samples_seen
    try:
        # An interrupt rolls back to a committed snapshot, never a partially
        # updated live model paired with an earlier update/sampler cursor.
        if latest_path is not None and not resume:
            save_checkpoint(0, final_metrics, last_traces)
        actual_update_count = start_update
        updates_to_run = () if stop_criterion_met() else range(start_update + 1, update_count + 1)
        update_bar = progress(updates_to_run,
                              desc=readable(phase),
                              total=update_count, initial=start_update, unit="batch", context=display_context)
        for update in update_bar:
            source = source_batch(update)
            if source.get("sampler_epoch") is not None:
                last_sampler_epoch = int(source["sampler_epoch"])
                if last_sampler_epoch != display_epoch:
                    epoch_loss_sum, epoch_loss_count, display_epoch = 0.0, 0, last_sampler_epoch
                update_bar.set_epoch(last_sampler_epoch, epoch_count, int(source["sampler_batch"]) - 1,
                                     int(source["sampler_batch_count"]))
            source_trace = _trace(source, "Source")
            source_x = _batch_x(source, "Source").to(target_device, dtype=torch.float32)
            source_y = _batch_y(source).to(target_device, dtype=torch.long)
            if source_x.shape[0] != source_y.shape[0]:
                raise ValueError("Source x/y batch lengths do not match.")
            target_x = None
            target_trace = None
            if target_batch is not None:
                target = target_batch(update)
                if any(key in target for key in ("y", "labels", "label", "mask", "diameter", "gt")):
                    raise PermissionError("T-adapt batch must not contain target annotations or labels.")
                target_trace = _trace(target, "Target")
                target_x = _batch_x(target, "Target").to(target_device, dtype=torch.float32)

            current_lambda = 0.0
            optimizer.zero_grad(set_to_none=True)
            if phase != "da_continuation":
                loss, metrics = compute_erm_step(model, source_x, source_y, class_weights=class_weights.to(target_device))
            elif algorithm == "deep_coral":
                current_lambda = da_lambda
                loss, metrics = compute_coral_step(
                    model, source_x, source_y, target_x, da_coeff=current_lambda,
                    class_weights=class_weights.to(target_device), isolate_target_rng=True,
                    target_rng_seed=_stable_seed(identity.get("source_group_id"), identity.get("arm_id"), identity.get("downstream_seed"), "target_forward", update),
                )
            elif algorithm == "dann":
                current_lambda = da_lambda * compute_grl_alpha(update, update_count)
                loss, metrics = compute_dann_step(
                    model, source_x, source_y, target_x, da_coeff=current_lambda,
                    class_weights=class_weights.to(target_device), isolate_target_rng=True,
                    target_rng_seed=_stable_seed(identity.get("source_group_id"), identity.get("arm_id"), identity.get("downstream_seed"), "target_forward", update),
                )
            else:
                current_lambda = da_lambda * compute_grl_alpha(update, update_count)
                loss, metrics = compute_cdan_step(
                    model, source_x, source_y, target_x, da_coeff=current_lambda,
                    class_weights=class_weights.to(target_device), detach_probs=True,
                    isolate_target_rng=True,
                    target_rng_seed=_stable_seed(identity.get("source_group_id"), identity.get("arm_id"), identity.get("downstream_seed"), "target_forward", update),
                    entropy_conditioning=False,
                )

            if not torch.isfinite(loss):
                raise FloatingPointError(f"PECT non-finite {phase} loss at update {update}.")
            loss.backward()
            task_grad_norm = torch.nn.utils.clip_grad_norm_(task_trainable, max_norm=float(grad_clip))
            domain_grad_norm = (torch.nn.utils.clip_grad_norm_(domain_trainable, max_norm=float(grad_clip))
                                if domain_trainable else torch.zeros((), device=target_device))
            if not torch.isfinite(task_grad_norm) or not torch.isfinite(domain_grad_norm):
                raise FloatingPointError(f"PECT non-finite gradient norm at update {update}.")
            optimizer.step()
            scheduler.step()
            source_samples_seen += int(source_x.shape[0])
            target_samples_seen += int(target_x.shape[0]) if target_x is not None else 0
            elapsed = time.monotonic() - start_time
            final_metrics = {**metrics, "lambda": current_lambda, "learning_rate": float(optimizer.param_groups[0]["lr"]),
                             "grad_norm": float(task_grad_norm.detach().cpu()),
                             "domain_grad_norm": float(domain_grad_norm.detach().cpu()), "finite": True}
            last_traces = {"source": source_trace, "target": target_trace}
            loss_value = float(loss.detach().cpu())
            epoch_loss_sum += loss_value
            epoch_loss_count += 1
            validation_score: float | None = None
            selected_checkpoint = False
            if validation_callback is not None and source.get("sampler_epoch") is None:
                raise ValueError("Source-validation checkpoint selection requires grid-epoch sampler metadata.")
            if validation_callback is not None and source.get("sampler_epoch") is not None \
                    and source.get("sampler_batch") == source.get("sampler_batch_count"):
                update_bar.set_epoch(last_sampler_epoch, epoch_count, int(source["sampler_batch"]), int(source["sampler_batch_count"]))
                update_bar.set_postfix({"loss(batch)": f"{loss_value:.5g}",
                                       "loss(epoch)": f"{epoch_loss_sum / epoch_loss_count:.5g}", "validation": "running"}, refresh=False)
                set_context(Task="Source validation", File="")
                model.eval()
                try:
                    validation = validation_callback(model, int(source["sampler_epoch"]), int(update))
                finally:
                    model.train()
                    set_context(Task=readable(phase), File="")
                if not isinstance(validation, Mapping):
                    if loss_monitor:
                        raise TypeError("Loss-based selection requires a validation result containing loss, not an AP scalar.")
                    validation = {"ap": float(validation)}
                def optional_metric(key):
                    value = validation.get(key)
                    return float(value) if value is not None and np.isfinite(float(value)) else None
                last_validation_pr_auc = optional_metric("ap")
                last_validation_loss = optional_metric("loss")
                last_validation_roc_auc = optional_metric("roc_auc")
                validation_score = last_validation_loss if loss_monitor else last_validation_pr_auc
                if validation_score is None or (loss_monitor and validation_score < 0):
                    raise FloatingPointError(f"Invalid {early_stopping_monitor} at update {update}.")
                final_metrics.update(validation_loss=last_validation_loss, validation_ap=last_validation_pr_auc,
                                     validation_roc_auc=last_validation_roc_auc)
                last_validated_epoch = int(source["sampler_epoch"])
                improved = (best_validation_score is None or
                            (validation_score < best_validation_score - float(early_stopping_min_delta) if loss_monitor else
                             validation_score > best_validation_score + float(early_stopping_min_delta)))
                if improved:
                    best_validation_score = validation_score
                    best_validation_pr_auc = last_validation_pr_auc
                    best_validation_loss = last_validation_loss
                    best_validation_roc_auc = last_validation_roc_auc
                    best_validation_update = int(update)
                    best_validation_epoch = int(source["sampler_epoch"])
                    best_model_state = {key: value.detach().cpu().clone()
                                        for key, value in model.state_dict().items()}
                    epochs_without_improvement = 0
                    selected_checkpoint = True
                else:
                    epochs_without_improvement += 1
            write_update({
                **context_data,
                "phase": phase,
                "source_role": str(context_data.get("source_role", "source_fit")),
                "target_role": str(context_data.get("target_role", "target_adapt" if target_batch is not None else "")),
                "algorithm": algorithm,
                "epoch": source.get("sampler_epoch", ""),
                "batch": source.get("sampler_batch", ""),
                "batch_count": source.get("sampler_batch_count", ""),
                "update": update,
                "source_trace_fingerprint": source_trace,
                "target_trace_fingerprint": target_trace or "",
                "loss_cls": metrics.get("loss_cls", ""),
                "loss_coral": metrics.get("loss_coral", ""),
                "loss_domain": metrics.get("loss_domain", ""),
                "total_loss": float(loss.detach().cpu()),
                "lambda": current_lambda,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "grad_norm": float(task_grad_norm.detach().cpu()),
                "domain_grad_norm": float(domain_grad_norm.detach().cpu()),
                "finite": True,
                "elapsed_seconds": elapsed,
                "updates_per_second": update / max(elapsed, 1e-9),
                "source_samples": int(source_x.shape[0]),
                "target_samples": int(target_x.shape[0]) if target_x is not None else 0,
                "validation_pr_auc": last_validation_pr_auc if validation_score is not None and last_validation_pr_auc is not None else "",
                "validation_loss": last_validation_loss if validation_score is not None and last_validation_loss is not None else "",
                "validation_roc_auc": last_validation_roc_auc if validation_score is not None and last_validation_roc_auc is not None else "",
                "validation_monitor": early_stopping_monitor if validation_score is not None else "",
                "validation_monitor_value": validation_score if validation_score is not None else "",
                "checkpoint_selected": selected_checkpoint,
            })
            actual_update_count = int(update)
            update_bar.n = actual_update_count
            update_bar.update(0)
            display = {"loss(batch)": f"{loss_value:.5g}", "loss(epoch)": f"{epoch_loss_sum / epoch_loss_count:.5g}",
                       "cls": f"{float(metrics.get('loss_cls', 0.0)):.5g}",
                       "lr": f"{optimizer.param_groups[0]['lr']:.3g}", "grad": f"{final_metrics['grad_norm']:.3g}",
                       "samples/s": f"{(source_samples_seen - source_samples_at_start) / max(elapsed, 1e-9):.0f}"}
            if phase == "da_continuation":
                key = "loss_coral" if algorithm == "deep_coral" else "loss_domain"
                display["CORAL" if key == "loss_coral" else "domain"] = f"{float(metrics.get(key, 0.0)):.5g}"
                display["lambda"] = f"{current_lambda:.4g}"
            if source.get("sampler_epoch") is not None:
                update_bar.set_epoch(last_sampler_epoch, epoch_count, int(source["sampler_batch"]),
                                     int(source["sampler_batch_count"]))
            if last_validated_epoch:
                display["val_AP"] = f"{last_validation_pr_auc:.4f}" if last_validation_pr_auc is not None else "NA"
                display["val_ROC_AUC"] = f"{last_validation_roc_auc:.4f}" if last_validation_roc_auc is not None else "NA"
                if last_validation_loss is not None:
                    display["val_loss"] = f"{last_validation_loss:.5g}"
                display["best_loss" if loss_monitor else "best_AP"] = f"{best_validation_score:.5g}"
            update_bar.set_postfix(display, refresh=False)
            if source.get("sampler_epoch") is not None and source.get("sampler_batch") == source.get("sampler_batch_count"):
                summary_text = (f"{model_label(context_data.get('family_id', 'model'), algorithm, context_data.get('downstream_seed'))}"
                                f" | {readable(phase)} | Epoch {last_sampler_epoch}/{epoch_count or '?'}"
                                f" | mean loss={epoch_loss_sum / epoch_loss_count:.5g}")
                if validation_score is not None:
                    summary_text += " | " + " | ".join(f"{key}={display[key]}" for key in ("val_loss", "val_AP", "val_ROC_AUC", "best_loss" if loss_monitor else "best_AP") if key in display)
                    if selected_checkpoint:
                        summary_text += " | best checkpoint"
                if start_update and last_sampler_epoch == int(saved.get("last_sampler_epoch", 0)):
                    summary_text += " | loss measured since resume"
                result_summary(summary_text)
            epoch_selection_event = validation_score is not None
            if latest_path is not None and (update % checkpoint_interval == 0 or update == update_count or epoch_selection_event):
                save_checkpoint(update, final_metrics, last_traces)
            now = time.monotonic()
            if now - last_heartbeat >= heartbeat_seconds:
                if progress_callback is not None:
                    progress_callback({
                        "phase": phase, "update": int(update), "update_count": int(update_count),
                        "epoch": source.get("sampler_epoch"), "epoch_batch": source.get("sampler_batch"),
                        "epoch_batch_count": source.get("sampler_batch_count"),
                        "elapsed_seconds": float(elapsed), "loss": float(loss.detach().cpu()),
                        "heartbeat_unix": time.time(),
                        "status": "COMPLETE" if update == update_count else "RUNNING",
                    })
                last_heartbeat = now
            elif update == update_count and progress_callback is not None:
                progress_callback({
                    "phase": phase, "update": int(update), "update_count": int(update_count),
                    "epoch": source.get("sampler_epoch"), "batch": source.get("sampler_batch"),
                    "batch_count": source.get("sampler_batch_count"),
                    "elapsed_seconds": float(elapsed), "loss": float(loss.detach().cpu()),
                    "heartbeat_unix": time.time(), "status": "COMPLETE",
                })
            if validation_score is not None and stop_criterion_met() and update < update_count:
                result_summary(summary_text + f" | early stop: {epochs_without_improvement} epochs without improvement")
                update_bar.close()
                break
    except BaseException as exc:
        if update_bar is not None:
            update_bar.close(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED", error=str(exc))
        if isinstance(exc, KeyboardInterrupt):
            print("PECT interrupted: resume will restore the last committed checkpoint; uncommitted updates are discarded.", flush=True)
        raise
    finally:
        if update_bar is not None:
            update_bar.close()
        if guard is not None:
            guard.__exit__(None, None, None)

    if best_model_state is not None:
        model.load_state_dict(best_model_state, strict=True)
    early_stopped = actual_update_count < update_count and stop_criterion_met()
    if epoch_count is not None and last_sampler_epoch != epoch_count and not early_stopped:
        raise ValueError(f"Configured {epoch_count} complete epochs, but sampler reached {last_sampler_epoch}.")
    stopping_reason = "SOURCE_VALIDATION_PLATEAU" if early_stopped else "MAX_EPOCHS_REACHED" if epoch_count is not None else "UPDATE_BUDGET_REACHED"
    state_sha = compute_module_state_sha256(model)
    final_path = Path(final_state_path).resolve() if final_state_path is not None else None
    if final_path is not None:
        _atomic_torch_save({
            "checkpoint_kind": "v4_final_model_v1",
            "model_architecture": getattr(model, "architecture", "legacy"),
            "adapter_config": model.adapter_config.to_dict() if hasattr(model, "adapter_config") else None,
            "training_identity_sha256": identity_sha,
            "training_identity": identity,
            "model_state_dict": model.state_dict(),
            "model_state_sha256": state_sha,
            "completed_updates": actual_update_count,
            "metrics": final_metrics,
            "selection": {"metric": ("source_selection_weighted_cross_entropy" if loss_monitor else "source_selection_pixel_pr_auc") if validation_callback is not None else None,
                          "mode": "min" if loss_monitor else "max",
                          "best_value": best_validation_score, "selected_update": best_validation_update,
                          "epochs_completed": last_sampler_epoch,
                          "best_epoch": best_validation_epoch,
                          "configured_epochs": epoch_count,
                          "full_epoch_budget_required": epoch_count is not None and not early_stopping_enabled,
                          "last_validation_pr_auc": last_validation_pr_auc,
                          "last_validation_loss": last_validation_loss,
                          "last_validation_roc_auc": last_validation_roc_auc,
                          "selected_validation_ap": best_validation_pr_auc,
                          "selected_validation_loss": best_validation_loss,
                          "selected_validation_roc_auc": best_validation_roc_auc,
                          "early_stopping_monitor": early_stopping_monitor,
                          "early_stopping_patience": early_stopping_patience,
                          "early_stopping_enabled": early_stopping_enabled,
                          "early_stopping_min_epochs": early_stopping_min_epochs,
                          "early_stopped": early_stopped, "stopping_reason": stopping_reason},
            "source_samples_seen": source_samples_seen,
            "target_samples_seen": target_samples_seen,
        }, final_path)
    return {
        "status": "COMPLETE",
        "model_architecture": getattr(model, "architecture", "legacy"),
        "trainable_parameter_count": sum(parameter.numel() for parameter in trainable),
        "phase": phase,
        "algorithm": algorithm,
        "training_identity_sha256": identity_sha,
        "updates": actual_update_count,
        "resumed_from_update": start_update,
        "final_metrics": final_metrics,
        "model_state_sha256": state_sha,
        "last_source_trace_fingerprint": last_traces.get("source"),
        "last_target_trace_fingerprint": last_traces.get("target"),
        "final_state_path": str(final_path) if final_path else None,
        "checkpoint_dir": str(out_dir) if out_dir else None,
        "selection_metric": ("source_selection_weighted_cross_entropy" if loss_monitor else "source_selection_pixel_pr_auc") if validation_callback is not None else None,
        "selection_mode": "min" if loss_monitor else "max",
        "best_validation_score": best_validation_score,
        "best_validation_loss": best_validation_loss,
        "best_validation_roc_auc": best_validation_roc_auc,
        "best_validation_pr_auc": best_validation_pr_auc,
        "selected_update": best_validation_update,
        "epochs_completed": last_sampler_epoch,
        "configured_epochs": epoch_count,
        "best_epoch": best_validation_epoch,
        "last_validation_pr_auc": last_validation_pr_auc,
        "last_validation_loss": last_validation_loss,
        "last_validation_roc_auc": last_validation_roc_auc,
        "source_samples_seen": source_samples_seen,
        "target_samples_seen": target_samples_seen,
        "convergence_status": ("SOURCE_VALIDATION_PLATEAU_OBSERVED" if early_stopping_patience is not None
                               and epochs_without_improvement >= early_stopping_patience
                               else "NO_SOURCE_VALIDATION_PLATEAU_CONFIRMED"),
        "early_stopped": early_stopped,
        "early_stopping_enabled": early_stopping_enabled,
        "early_stopping_min_epochs": early_stopping_min_epochs,
        "early_stopping_monitor": early_stopping_monitor,
        "stopping_reason": stopping_reason,
    }


__all__ = [
    "seed_everything", "source_class_weights", "make_model", "branch_from_shared_warmup",
    "train_phase",
]
