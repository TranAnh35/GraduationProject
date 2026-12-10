"""Content-addressed native-head inference bundles for PECT."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

import torch
from torch import nn

try:
    from ...models.legacy_inference import compute_module_state_sha256
    from ...configs.config import CrossConditionConfig
    from ...models.legacy_inference import LegacyInferenceJEPA
    from ...models.cross_condition_jepa import CrossConditionJEPA
    from ...models.adaptation.models import DirectRawEncoder
    from ..features import FrozenJEPA
except ImportError:
    from models.legacy_inference import compute_module_state_sha256
    from configs.config import CrossConditionConfig
    from models.legacy_inference import LegacyInferenceJEPA
    from models.cross_condition_jepa import CrossConditionJEPA
    from models.adaptation.models import DirectRawEncoder
    from pipeline.features import FrozenJEPA


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=".v4", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(dict(value), stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _atomic_torch_save(path: Path, value: Mapping[str, torch.Tensor]) -> None:
    fd, temp_name = tempfile.mkstemp(prefix=".v4", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save({str(key): tensor.detach().cpu().contiguous() for key, tensor in value.items()}, temp_name)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def export_bundle(
    bundle_dir: str | Path,
    *,
    model_state: Mapping[str, torch.Tensor],
    family_id: str,
    algorithm: str,
    model_state_sha256: str,
    feature_contract: Mapping[str, Any],
    source_reference: Mapping[str, Any],
    calibration: Mapping[str, Any],
    provenance: Mapping[str, Any],
    sizing_reference: Mapping[str, Any] | None = None,
    sizing_feature_encoder_state: Mapping[str, torch.Tensor] | None = None,
    sizing_feature_encoder_contract: Mapping[str, Any] | None = None,
    model_architecture: str = "legacy",
    adapter_config: Mapping[str, Any] | None = None,
) -> Path:
    """Write a small, label-free bundle bound to the global frozen-JEPA pin."""
    target = Path(bundle_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    state_path = target / "native_model_state.pt"
    if state_path.exists():
        raise FileExistsError(f"PECT bundle already exists: {state_path}")
    state = {str(key): value.detach().cpu().contiguous() for key, value in model_state.items()}
    torch.save(state, state_path)
    sizing_record = None
    if sizing_reference is not None:
        if sizing_reference.get("schema_version") != "4.0" or sizing_reference.get("contains_ground_truth") is not False:
            raise ValueError("PECT bundle sizing reference must be a deployable label-free schema 4.0 record.")
        sizing_path = target / "fixed_sizing_reference.json"
        _atomic_json(sizing_path, sizing_reference)
        sizing_record = {
            "file": sizing_path.name,
            "sha256": _sha256_file(sizing_path),
            "reference_id": str(sizing_reference.get("reference_id", "")),
        }
    if not isinstance(sizing_feature_encoder_state, Mapping) or not isinstance(sizing_feature_encoder_contract, Mapping):
        raise ValueError("Portable PECT bundles require the exact fixed sizing feature encoder state and constructor contract.")
    encoder_state_path = target / "sizing_feature_encoder_state.pt"
    _atomic_torch_save(encoder_state_path, sizing_feature_encoder_state)
    encoder_record = {
        "file": encoder_state_path.name,
        "sha256": _sha256_file(encoder_state_path),
        "state_sha256": str(sizing_feature_encoder_contract.get("state_sha256", "")),
        "kind": str(sizing_feature_encoder_contract.get("kind", "")),
        "contract": dict(sizing_feature_encoder_contract),
    }
    if not encoder_record["state_sha256"] or encoder_record["kind"] not in {"direct_encoder", "jepa_frozen"}:
        raise ValueError("PECT sizing feature encoder contract is missing its kind or exact state identity.")
    manifest = {
        "schema_version": "4.0",
        "bundle_kind": "v4_native_head_v1",
        "family_id": family_id,
        "algorithm": algorithm,
        "model_architecture": model_architecture,
        "adapter_config": dict(adapter_config) if adapter_config else None,
        "model_state_sha256": str(model_state_sha256),
        "state_file": state_path.name,
        "state_file_sha256": _sha256_file(state_path),
        "feature_contract": dict(feature_contract),
        "source_reference": dict(source_reference),
        "calibration": dict(calibration),
        "sizing_reference": sizing_record,
        "sizing_feature_encoder": encoder_record,
        "provenance": dict(provenance),
        "contains_ground_truth": False,
        "contains_optimizer": False,
    }
    _atomic_json(target / "manifest.json", manifest)
    return target


def load_bundle(bundle_dir: str | Path, *, device: str | torch.device = "cpu"):
    """Verify bundle bytes and strictly restore the native model head/encoder."""
    target = Path(bundle_dir).resolve()
    manifest_path = target / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "4.0" or manifest.get("bundle_kind") != "v4_native_head_v1":
        raise ValueError("Unsupported PECT bundle manifest.")
    if manifest.get("contains_ground_truth") is not False or manifest.get("contains_optimizer") is not False:
        raise ValueError("PECT inference bundle must not contain labels or optimizer state.")
    state_path = (target / str(manifest.get("state_file", ""))).resolve()
    if state_path.parent != target or not state_path.is_file():
        raise ValueError("PECT bundle state path is missing or unsafe.")
    if _sha256_file(state_path) != manifest.get("state_file_sha256"):
        raise ValueError("PECT bundle model state hash mismatch.")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping):
        raise ValueError("PECT bundle native state is not a state dictionary.")
    try:
        from ..training import model_from_payload
    except ImportError:
        from pipeline.training import model_from_payload
    model = model_from_payload(str(manifest["family_id"]), str(manifest["algorithm"]),
                               {**manifest, "model_state_dict": state})
    if compute_module_state_sha256(model) != manifest.get("model_state_sha256"):
        raise ValueError("PECT bundled model tensors disagree with the locked model-state digest.")
    sizing_record = manifest.get("sizing_reference")
    if sizing_record is not None:
        sizing_path = (target / str(sizing_record.get("file", ""))).resolve()
        if sizing_path.parent != target or not sizing_path.is_file() or _sha256_file(sizing_path) != sizing_record.get("sha256"):
            raise ValueError("PECT bundle fixed sizing-reference file is missing or corrupt.")
        sizing = json.loads(sizing_path.read_text(encoding="utf-8"))
        if sizing.get("reference_id") != sizing_record.get("reference_id"):
            raise ValueError("PECT bundle sizing-reference identity mismatch.")
        manifest["sizing_reference_payload"] = sizing
    encoder_record = manifest.get("sizing_feature_encoder")
    if not isinstance(encoder_record, Mapping):
        raise ValueError("PECT portable bundle is missing its sizing feature encoder state.")
    encoder_state_path = (target / str(encoder_record.get("file", ""))).resolve()
    if (encoder_state_path.parent != target or not encoder_state_path.is_file()
            or _sha256_file(encoder_state_path) != encoder_record.get("sha256")):
        raise ValueError("PECT sizing feature encoder state is missing or corrupt.")
    encoder_state = torch.load(encoder_state_path, map_location="cpu", weights_only=True)
    if not isinstance(encoder_state, Mapping) or not encoder_state or any(not isinstance(value, torch.Tensor) for value in encoder_state.values()):
        raise ValueError("PECT sizing feature encoder payload must contain tensors only, without optimizer data.")
    manifest["sizing_feature_encoder_state_dict"] = encoder_state
    model.to(device).eval()
    return model, manifest


def load_sizing_feature_encoder(bundle_dir: str | Path, *, device: str | torch.device = "cpu"):
    """Strictly reconstruct the independent sizing feature encoder from a portable bundle."""
    target = Path(bundle_dir).resolve()
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    record = manifest.get("sizing_feature_encoder")
    if not isinstance(record, Mapping):
        raise ValueError("PECT bundle has no fixed sizing feature encoder contract.")
    state_path = (target / str(record.get("file", ""))).resolve()
    if state_path.parent != target or not state_path.is_file() or _sha256_file(state_path) != record.get("sha256"):
        raise ValueError("PECT sizing feature encoder state is missing or corrupt.")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    if not isinstance(state, Mapping) or any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("PECT sizing feature encoder file is not a tensor state dictionary.")
    contract = dict(record.get("contract", {}))
    config_values = dict(contract.get("model_config", {}))
    if isinstance(config_values.get("star_radii"), list):
        config_values["star_radii"] = tuple(int(value) for value in config_values["star_radii"])
    config = CrossConditionConfig(**config_values)
    kind = str(contract.get("kind"))
    if kind == "direct_encoder":
        model: nn.Module = DirectRawEncoder(config, architecture=str(contract.get("model_architecture", "legacy")))
    elif kind == "jepa_frozen":
        if contract.get("cohort") == "restricted":
            model = LegacyInferenceJEPA(config=config, time_input_dim=int(contract["time_input_dim"]))
        elif contract.get("cohort") == "full":
            model = CrossConditionJEPA(config)
        else:
            raise ValueError("PECT embedded JEPA feature encoder contract has an unknown cohort.")
    else:
        raise ValueError(f"Unsupported PECT sizing feature encoder kind: {kind}.")
    model.load_state_dict(state, strict=True)
    actual_sha = compute_module_state_sha256(model)
    if actual_sha != contract.get("state_sha256") or actual_sha != record.get("state_sha256"):
        raise ValueError("PECT sizing feature encoder tensor hash differs from its fixed source reference.")
    model.to(device).eval()
    model.requires_grad_(False)
    if kind == "jepa_frozen":
        recipe = dict(contract["extractor_recipe"])
        recipe_sha = str(contract["extractor_recipe_sha256"])
        return FrozenJEPA(
            cohort=str(contract["cohort"]), candidate_id=str(contract["candidate_id"]),
            checkpoint_sha256=str(contract["checkpoint_sha256"]), checkpoint_path=state_path,
            model=model, state_sha256=actual_sha, output_dimension=128,
            contract=dict(contract["loader_contract"]), extractor_recipe=recipe,
            extractor_recipe_sha256=recipe_sha,
        )
    return model


__all__ = ["export_bundle", "load_bundle", "load_sizing_feature_encoder"]
