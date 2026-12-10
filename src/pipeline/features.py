"""Pinned, content-addressed frozen JEPA extraction for PECT.

The loader consumes only the explicit cohort pin from ``PipelineConfig``. It never
selects a checkpoint based on downstream readouts or target results.
"""
from __future__ import annotations

from .paths import validate_run_root
from .progress import progress

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import torch
from torch import nn

try:
    from ..configs.config import CrossConditionConfig
    from ..data.topologies import get_spatial_topology_offsets
    from ..evaluation.checkpoint_registry import CheckpointRegistry
    from ..models.cross_condition_jepa import CrossConditionJEPA
    from ..models.legacy_inference import (
        FrozenJEPAContractGuard,
        assert_frozen_immutability,
        compute_module_state_sha256,
        freeze_jepa_encoder,
        load_legacy_jepa_inference,
    )
    from .config import PipelineConfig
except ImportError:
    from configs.config import CrossConditionConfig
    from data.topologies import get_spatial_topology_offsets
    from evaluation.checkpoint_registry import CheckpointRegistry
    from models.cross_condition_jepa import CrossConditionJEPA
    from models.legacy_inference import (
        FrozenJEPAContractGuard,
        assert_frozen_immutability,
        compute_module_state_sha256,
        freeze_jepa_encoder,
        load_legacy_jepa_inference,
    )
    from pipeline.config import PipelineConfig


FEATURE_RECIPE_VERSION = "jepa-extract-features-coordinate-v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value.lower()):
        raise ValueError(f"{label} must be a SHA256 hex digest.")
    return value.lower()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=".v4", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _inside(path: Path, parent: Path, label: str) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(parent.resolve())
    except ValueError as exc:
        raise ValueError(f"{label} escapes its authorized root: {resolved}") from exc
    return resolved


def _copy_content_addressed(source: Path, campaign_root: Path, expected_sha: str, expected_size: int) -> Path:
    root = campaign_root.resolve()
    target_dir = _inside(root / "artifacts" / "pretrained", root, "JEPA artifact directory")
    target_dir.mkdir(parents=True, exist_ok=True)
    destination = _inside(target_dir / f"{expected_sha}.pt", root, "JEPA checkpoint copy")
    if destination.is_file():
        if destination.stat().st_size != expected_size or sha256_file(destination) != expected_sha:
            raise ValueError(f"Existing content-addressed checkpoint is corrupt: {destination}")
        return destination

    fd, temp_name = tempfile.mkstemp(prefix=".v4", suffix=".tmp", dir=target_dir)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        shutil.copyfile(source, temp_path)
        if temp_path.stat().st_size != expected_size or sha256_file(temp_path) != expected_sha:
            raise ValueError("Copied JEPA checkpoint failed its pinned size/SHA256 verification.")
        os.replace(temp_path, destination)
        return destination
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _build_full_config(raw_config: Any) -> CrossConditionConfig:
    config = CrossConditionConfig()
    raw_data = vars(raw_config) if hasattr(raw_config, "__dict__") else raw_config
    if isinstance(raw_data, Mapping):
        allowed = set(vars(config))
        for key, value in raw_data.items():
            if key in allowed:
                if key == "star_radii" and isinstance(value, (list, tuple)):
                    value = tuple(int(item) for item in value)
                setattr(config, key, value)
    return config


@dataclass
class FrozenJEPA:
    cohort: str
    candidate_id: str
    checkpoint_sha256: str
    checkpoint_path: Path
    model: nn.Module
    state_sha256: str
    output_dimension: int
    contract: Dict[str, Any]
    extractor_recipe: Dict[str, Any]
    extractor_recipe_sha256: str

    def assert_frozen(self, operation: str) -> None:
        assert_frozen_immutability(self.model, self.state_sha256, operation)

    def extraction_manifest(self) -> Dict[str, Any]:
        return {
            "schema_version": "4.0",
            "cohort": self.cohort,
            "candidate_id": self.candidate_id,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_copy": str(self.checkpoint_path),
            "model_state_sha256": self.state_sha256,
            "output_dimension": self.output_dimension,
            "loader_contract": self.contract,
            "extractor_recipe": self.extractor_recipe,
            "extractor_recipe_sha256": self.extractor_recipe_sha256,
            "frozen": True,
        }


def load_pinned_frozen_jepa(
    config: PipelineConfig,
    cohort: str,
    *,
    project_root: str | Path,
    campaign_root: str | Path,
    device: str | torch.device = "cpu",
) -> FrozenJEPA:
    """Load one explicitly pinned cohort through its audited strict loader."""
    if cohort not in {"restricted", "full"}:
        raise ValueError("cohort must be restricted or full.")
    root = Path(project_root).resolve()
    campaign_value = Path(campaign_root).expanduser()
    campaign = validate_run_root(campaign_value if campaign_value.is_absolute() else root / campaign_value)
    pin = config.validate_pins()[cohort]
    registry = CheckpointRegistry()
    candidate = registry.get_candidate(pin["candidate_id"], verify_hash=True)
    if candidate.group.value != cohort or candidate.name != pin["candidate_id"]:
        raise ValueError("Pinned registry candidate identity/group changed after config validation.")
    if candidate.expected_sha256.lower() != pin["sha256"]:
        raise ValueError("Pinned registry SHA changed after config validation.")
    original = candidate.resolve_checkpoint_path(registry.runs_root)
    if not original.is_file() or original.stat().st_size != candidate.size_bytes:
        raise FileNotFoundError(f"Pinned checkpoint is missing or has an unexpected size: {original}")
    if sha256_file(original) != pin["sha256"]:
        raise ValueError("Original checkpoint bytes do not match the campaign pin.")

    copied = _copy_content_addressed(original, campaign, pin["sha256"], candidate.size_bytes)
    target_device = torch.device(device)
    contract: Dict[str, Any] = {
        "candidate_registry_name": candidate.name,
        "legacy_loader_required": bool(candidate.legacy_loader_required),
        "checkpoint_source_key_count": None,
        "active_extraction_key_count": None,
        "active_extraction_keys": [],
        "active_key_mapping": {},
        "discarded_auxiliary_keys": [],
        "strict": True,
    }
    if candidate.legacy_loader_required:
        model = load_legacy_jepa_inference(
            copied, device=target_device, time_input_dim=candidate.time_input_dim,
            contract_report=contract,
        )
    else:
        checkpoint = torch.load(copied, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("model_state_dict"), Mapping):
            raise ValueError("Pinned full JEPA checkpoint must contain model_state_dict.")
        state = checkpoint["model_state_dict"]
        cfg = _build_full_config(checkpoint.get("config"))
        model = CrossConditionJEPA(cfg)
        expected_state = model.state_dict()
        active_keys = sorted(
            key for key in expected_state
            if key.startswith("tokenizer.") or key.startswith("context_encoder.")
        )
        missing_active = sorted(set(active_keys) - set(state))
        if missing_active:
            raise KeyError(f"Full JEPA checkpoint misses active extraction keys: {missing_active[:12]}")
        model.load_state_dict(state, strict=True)
        model.to(target_device)
        contract.update({
            "loader": "cross_condition_jepa_strict_full_v1",
            "checkpoint_state_key_count": len(state),
            "active_extraction_key_count": len(active_keys),
            "active_extraction_keys": active_keys,
            "active_key_mapping": {key: key for key in active_keys},
            "discarded_auxiliary_keys": [],
            "strict_state_key_count": len(expected_state),
            "output_dimension": int(cfg.embed_dim) * 2,
            "config": {
                "embed_dim": int(cfg.embed_dim),
                "star_radii": list(cfg.star_radii),
                "tokenizer_arch": str(cfg.tokenizer_arch),
                "spatial_pool_mode": str(cfg.spatial_pool_mode),
                "global_bg_energy_anchor": bool(cfg.global_bg_energy_anchor),
            },
        })

    freeze_jepa_encoder(model)
    state_sha = compute_module_state_sha256(model)
    output_dimension = int(contract.get("output_dimension", int(model.config.embed_dim) * 2))
    if output_dimension != 128:
        raise ValueError(f"PECT latent contract requires 128D features, got {output_dimension}.")
    model_config = model.config
    recipe = {
        "recipe_version": FEATURE_RECIPE_VERSION,
        "candidate_id": candidate.name,
        "cohort": cohort,
        "checkpoint_sha256": pin["sha256"],
        "model_state_sha256": state_sha,
        "extract_method": "model.extract_features",
        "input_shape": [5, 5, 128],
        "output_dimension": output_dimension,
        "dtype": "float32",
        "topology": "concentric_star",
        "star_radii": list(getattr(model_config, "star_radii", (1, 3, 7))),
        "pooling": "legacy_mean" if candidate.legacy_loader_required else str(getattr(model_config, "spatial_pool_mode", "mean")),
        "bg_reference_input": "source-fixed-v1" if bool(getattr(model_config, "global_bg_energy_anchor", False)) else "not_consumed_by_checkpoint",
        "loader": contract["loader"],
    }
    recipe_sha = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return FrozenJEPA(
        cohort=cohort,
        candidate_id=candidate.name,
        checkpoint_sha256=pin["sha256"],
        checkpoint_path=copied,
        model=model,
        state_sha256=state_sha,
        output_dimension=output_dimension,
        contract=contract,
        extractor_recipe=recipe,
        extractor_recipe_sha256=recipe_sha,
    )


def _reflect(indices: np.ndarray, size: int) -> np.ndarray:
    result = np.asarray(indices, dtype=np.int64).copy()
    result[result < 0] *= -1
    high = result >= size
    result[high] = 2 * size - 2 - result[high]
    if np.any((result < 0) | (result >= size)):
        raise ValueError("Coordinate lies beyond single-reflection support.")
    return result


class FrozenFeatureMapExtractor:
    """Coordinate-matched 128D feature extraction without labels or target statistics."""

    def __init__(self, frozen: FrozenJEPA, *, batch_size: int = 512):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.frozen = frozen
        self.model = frozen.model
        self.device = next(self.model.parameters()).device
        self.batch_size = int(batch_size)
        config = self.model.config
        radii = tuple(int(value) for value in getattr(config, "star_radii", (1, 3, 7)))
        if len(radii) != 3:
            raise ValueError("Checkpoint topology must define exactly three star radii.")
        self.offsets = get_spatial_topology_offsets("concentric_star", star_radii=radii, grid_size=5)
        if self.offsets.shape != (25, 2) or tuple(self.offsets[0]) != (0, 0):
            raise ValueError("Checkpoint extraction topology must be centre-first 25-probe support.")

    @torch.inference_mode()
    def extract_coordinates(
        self,
        cscan: np.ndarray,
        rows: Sequence[int],
        cols: Sequence[int],
        *,
        bg_ref_energy: float | None = None,
    ) -> np.ndarray:
        scan = np.asarray(cscan, dtype=np.float32)
        row_values, col_values = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
        if scan.shape != (270, 270, 128) or not np.isfinite(scan).all():
            raise ValueError(f"Expected finite canonical 270x270x128 scan, got {scan.shape}.")
        if row_values.ndim != 1 or col_values.shape != row_values.shape or row_values.size == 0:
            raise ValueError("rows/cols must be matching, non-empty one-dimensional coordinates.")
        if np.any((row_values < 0) | (row_values >= 270) | (col_values < 0) | (col_values >= 270)):
            raise ValueError("Feature coordinates must be inside the canonical C-scan.")
        anchor_required = bool(getattr(self.model.config, "global_bg_energy_anchor", False))
        if anchor_required and (bg_ref_energy is None or not np.isfinite(float(bg_ref_energy))):
            raise ValueError("This pinned tokenizer requires a finite source-fixed background reference.")
        pad = int(np.max(np.abs(self.offsets)))
        padded = np.pad(scan, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        result = np.empty((row_values.size, self.frozen.output_dimension), dtype=np.float32)
        self.model.eval()
        batch_count = (row_values.size + self.batch_size - 1) // self.batch_size
        for start in progress(range(0, row_values.size, self.batch_size), total=batch_count,
                              desc="JEPA latent extraction", unit="batch", leave=False):
            end = min(start + self.batch_size, row_values.size)
            local_rows = row_values[start:end] + pad
            local_cols = col_values[start:end] + pad
            rr = local_rows[:, None] + self.offsets[None, :, 0]
            cc = local_cols[:, None] + self.offsets[None, :, 1]
            rr = _reflect(rr, 270 + 2 * pad)
            cc = _reflect(cc, 270 + 2 * pad)
            patches = padded[rr, cc].reshape(end - start, 5, 5, 128).copy()
            inputs = torch.from_numpy(patches).to(self.device, dtype=torch.float32)
            bg = None
            if anchor_required:
                bg = torch.full((end - start,), float(bg_ref_energy), dtype=torch.float32, device=self.device)
            output = self.model.extract_features(inputs, bg_ref_energy=bg)
            if output.ndim != 2 or output.shape != (end - start, self.frozen.output_dimension):
                raise ValueError(f"JEPA extraction returned unexpected shape {tuple(output.shape)}.")
            values = output.detach().cpu().float().numpy()
            if not np.isfinite(values).all():
                raise ValueError("JEPA extraction returned NaN/Inf features.")
            result[start:end] = values
        return result

    def extract_full_cscan(self, cscan: np.ndarray, *, bg_ref_energy: float | None = None) -> np.ndarray:
        rows, cols = np.indices((270, 270), dtype=np.int64)
        features = self.extract_coordinates(
            cscan, rows.reshape(-1), cols.reshape(-1), bg_ref_energy=bg_ref_energy,
        )
        return features.reshape(270, 270, self.frozen.output_dimension)


def cache_feature_map(
    features: np.ndarray,
    identity: Any,
    cache_root: str | Path,
) -> Dict[str, Any]:
    """Persist one immutable map under the complete PECT cache identity."""
    values = np.asarray(features, dtype=np.float32)
    if values.shape != tuple(identity.shape) or not np.isfinite(values).all():
        raise ValueError("Feature map shape/finiteness does not match its cache identity.")
    root = Path(cache_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    key = _canonical_sha(identity.key, "feature cache key")
    map_path = _inside(root / f"{key}.npy", root, "feature cache path")
    manifest_path = root / f"{key}.json"
    identity_payload = json.loads(json.dumps(identity.content_identity, sort_keys=True, ensure_ascii=False))
    if map_path.exists() or manifest_path.exists():
        if not map_path.is_file() or not manifest_path.is_file():
            raise ValueError("Feature cache map and manifest must exist together.")
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        if metadata.get("cache_identity") != identity_payload:
            raise ValueError("Existing feature cache does not match the requested identity/content.")
        return metadata
    fd, temp_name = tempfile.mkstemp(prefix=".v4", suffix=".npy.tmp", dir=root)
    os.close(fd)
    temp_map = Path(temp_name)
    try:
        with temp_map.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        feature_sha = sha256_file(temp_map)
        os.replace(temp_map, map_path)
    finally:
        if temp_map.exists():
            temp_map.unlink()
    metadata = {
        "schema_version": "4.0",
        "cache_key": key,
        "cache_identity": identity_payload,
        "feature_sha256": feature_sha,
        "shape": list(values.shape),
        "dtype": "float32",
        "contains_labels": False,
    }
    _atomic_json(manifest_path, metadata)
    return metadata


def load_feature_map(cache_root: str | Path, identity: Any) -> np.ndarray:
    root = Path(cache_root).resolve()
    key = _canonical_sha(identity.key, "feature cache key")
    map_path = _inside(root / f"{key}.npy", root, "feature cache path")
    manifest_path = _inside(root / f"{key}.json", root, "feature manifest path")
    if not map_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Feature cache map/manifest missing.")
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    identity_payload = json.loads(json.dumps(identity.content_identity, sort_keys=True, ensure_ascii=False))
    if metadata.get("cache_identity") != identity_payload:
        raise ValueError("Feature cache identity mismatch.")
    # Written maps are validated once at creation. Reopen without rehashing or
    # copying the entire scan on every method/seed/role change.
    values = np.load(map_path, mmap_mode="r", allow_pickle=False)
    if values.dtype != np.float32 or values.shape != tuple(identity.shape):
        raise ValueError("Cached feature map has invalid dtype or shape.")
    return values


def assert_optimizer_excludes_jepa(optimizer: torch.optim.Optimizer, frozen: FrozenJEPA) -> None:
    """Forward the existing audited optimizer-identity guard for PECT call sites."""
    from ..models.legacy_inference import assert_optimizer_excludes_jepa as _assert
    _assert(optimizer, frozen.model)


__all__ = [
    "FEATURE_RECIPE_VERSION", "FrozenJEPA", "FrozenFeatureMapExtractor",
    "load_pinned_frozen_jepa", "cache_feature_map", "load_feature_map",
    "assert_optimizer_excludes_jepa", "FrozenJEPAContractGuard", "sha256_file",
]
