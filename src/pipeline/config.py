"""Requested configuration for the frozen-JEPA research campaign."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Mapping


PROFILE = "reuse_frozen_jepa_v4"
SCHEMA_VERSION = "4.0"

TOP_LEVEL_KEYS = {
    "schema_version", "profile", "data_paths", "studies", "families",
    "algorithms", "downstream_seeds", "pretraining_enabled",
    "jepa_trainable", "checkpoint_policy", "pretrained_models",
    "pretraining_scope_audit", "signal_reference", "training",
    "source_diagnostics", "sizing", "geometry_controls", "deployment",
    "tta", "pilot", "progress", "report", "cleanup",
    "model_architecture",
}

_NESTED_KEYS = {
    "data_paths": {"raw_data_dir", "gt_dir", "transform_csv"},
    "training": {
        "device", "precision", "source_batch_size", "target_batch_size",
        "warmup_updates", "continuation_updates", "warmup_lr",
        "continuation_lr", "weight_decay", "grad_clip",
        "continuation_optimizer", "da_lambda", "cdan_entropy_conditioning",
        "development_grid", "checkpoint_interval_updates",
        "rolling_checkpoints_to_keep", "grid_stride", "warmup_epochs", "continuation_epochs",
        "early_stopping_patience", "early_stopping_min_delta",
        "early_stopping_enabled", "early_stopping_min_epochs",
        "early_stopping_monitor",
    },
    "source_diagnostics": {
        "enabled", "raw_signal_control", "random_encoder_diagnostic",
        "fit_extra_ttalp",
    },
    "sizing": {
        "enabled", "recipe", "roi_radii_pixels", "ridge_alphas",
        "max_group_folds", "main_success_tolerance_mm",
        "adapted_feature_sizer",
    },
    "geometry_controls": {"enabled"},
    "deployment": {"core_mode"},
    "tta": {
        "enabled", "directions", "variants", "modes", "initialization",
        "reset", "native_streaming_uda", "whitening_diagnostic",
        "candidate_learning_rates", "candidate_updates_per_scan", "candidate_batch_sizes",
    },
    "pilot": {"enabled", "run_target_scoring", "max_projected_campaign_hours"},
    "progress": {
        "enabled", "heartbeat_seconds", "non_tty_summary_seconds",
        "stream_worker_output",
    },
    "report": {
        "claim_scope", "docs_budget_bytes", "traceable_counts", "unverified_counts",
        "claim_boundary",
    },
    "cleanup": {"enabled"},
}

_STUDIES = {"axis_all_ordered_pairs", "compound_novelty_groups"}
_FAMILIES = {"direct", "jepa_restricted", "jepa_full"}
_ALGORITHMS = {"source_only", "deep_coral", "dann", "cdan_multilinear"}


class PipelineConfigError(ValueError):
    """Invalid or unsupported frozen-JEPA PECT configuration."""


def _strict_keys(value: Mapping[str, Any], allowed: set[str], label: str, optional: set[str] = frozenset()) -> None:
    unknown = set(value) - allowed
    missing = allowed - set(value) - optional
    if unknown:
        raise PipelineConfigError(f"Unknown {label} keys: {sorted(unknown)}")
    if missing:
        raise PipelineConfigError(f"Missing {label} keys: {sorted(missing)}")


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _require_bool(section: Mapping[str, Any], key: str) -> bool:
    value = section[key]
    if not _is_bool(value):
        raise PipelineConfigError(f"{key} must be a boolean.")
    return value


class PipelineConfig:
    """Validated, immutable-by-convention wrapper around the requested JSON."""

    def __init__(self, data: Mapping[str, Any]):
        if not isinstance(data, Mapping):
            raise PipelineConfigError("PECT config must be a JSON object.")
        self._data = copy.deepcopy(dict(data))
        self.validate()

    @classmethod
    def from_file(cls, path: str | Path) -> "PipelineConfig":
        with Path(path).open("r", encoding="utf-8-sig") as stream:
            value = json.load(stream)
        return cls(value)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PipelineConfig":
        return cls(data)

    @property
    def data(self) -> Dict[str, Any]:
        return copy.deepcopy(self._data)

    def validate(self) -> None:
        data = self._data
        _strict_keys(data, TOP_LEVEL_KEYS, "PECT config", optional={"model_architecture"})
        if data.get("model_architecture", "legacy") not in {"legacy", "pect_resnet", "matched_mlp"}:
            raise PipelineConfigError("model_architecture must be legacy, pect_resnet or matched_mlp.")
        if data["schema_version"] != SCHEMA_VERSION:
            raise PipelineConfigError(f"schema_version must be {SCHEMA_VERSION}.")
        if data["profile"] != PROFILE:
            raise PipelineConfigError(f"profile must be {PROFILE}.")

        paths = data["data_paths"]
        if not isinstance(paths, Mapping):
            raise PipelineConfigError("data_paths must be an object.")
        _strict_keys(paths, _NESTED_KEYS["data_paths"], "data_paths")
        for key, value in paths.items():
            if not isinstance(value, str) or not value.strip():
                raise PipelineConfigError(f"data_paths.{key} must be a non-empty string.")

        for key, allowed in (("studies", _STUDIES), ("families", _FAMILIES), ("algorithms", _ALGORITHMS)):
            values = data[key]
            if not isinstance(values, list) or not values:
                raise PipelineConfigError(f"{key} must be a non-empty list.")
            if any(not isinstance(v, str) for v in values):
                raise PipelineConfigError(f"Every {key} entry must be a string.")
            if len(values) != len(set(values)):
                raise PipelineConfigError(f"{key} entries must be unique.")
            unknown = set(values) - allowed
            if unknown:
                raise PipelineConfigError(f"Unsupported {key}: {sorted(unknown)}")
        if "direct" not in data["families"]:
            raise PipelineConfigError("families must retain the independent Direct UDA baseline.")
        if "source_only" not in data["algorithms"]:
            raise PipelineConfigError("algorithms must include source_only as the fixed source twin.")

        seeds = data["downstream_seeds"]
        if not isinstance(seeds, list) or not seeds:
            raise PipelineConfigError("downstream_seeds must be a non-empty list.")
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in seeds):
            raise PipelineConfigError("downstream_seeds must contain unique non-negative integers.")
        if len(seeds) != len(set(seeds)):
            raise PipelineConfigError("downstream_seeds must be unique.")
        # Campaign dimensions are requested explicitly by config. Keep validating
        # each value against the supported vocabulary above, but derive all job
        # counts from these selected families/methods/seeds rather than forcing
        # the historical full matrix.

        if _require_bool(data, "pretraining_enabled"):
            raise PipelineConfigError("PECT forbids JEPA pretraining; pretraining_enabled must be false.")
        if _require_bool(data, "jepa_trainable"):
            raise PipelineConfigError("PECT requires frozen JEPA encoders; jepa_trainable must be false.")
        if data["checkpoint_policy"] != "pinned_per_cohort":
            raise PipelineConfigError("checkpoint_policy must be pinned_per_cohort.")
        if data["signal_reference"] != "source-fixed-v1":
            raise PipelineConfigError("Only the audited source-fixed-v1 signal reference is supported.")
        if not isinstance(data["pretraining_scope_audit"], str) or not data["pretraining_scope_audit"].strip():
            raise PipelineConfigError("pretraining_scope_audit must be a non-empty project-relative path.")

        pins = data["pretrained_models"]
        required_cohorts = {"restricted" if family == "jepa_restricted" else "full"
                            for family in data["families"] if family != "direct"}
        if (not isinstance(pins, Mapping) or not set(pins).issubset({"restricted", "full"})
                or not required_cohorts.issubset(pins)):
            raise PipelineConfigError(
                "pretrained_models must define every selected JEPA cohort; unselected cohorts are optional."
            )
        for cohort, pin in pins.items():
            if not isinstance(pin, Mapping):
                raise PipelineConfigError(f"pretrained_models.{cohort} must be an object.")
            _strict_keys(pin, {"candidate_id", "sha256"}, f"pretrained_models.{cohort}")
            if not isinstance(pin["candidate_id"], str) or not pin["candidate_id"].strip():
                raise PipelineConfigError(f"pretrained_models.{cohort}.candidate_id must be non-empty.")
            if not isinstance(pin["sha256"], str) or not re.fullmatch(r"[0-9a-fA-F]{64}", pin["sha256"]):
                raise PipelineConfigError(f"pretrained_models.{cohort}.sha256 must be a 64-character SHA256.")
            pin["sha256"] = pin["sha256"].lower()

        for name, allowed in _NESTED_KEYS.items():
            if name == "data_paths":
                continue
            value = data[name]
            if not isinstance(value, Mapping):
                raise PipelineConfigError(f"{name} must be an object.")
            _strict_keys(value, allowed, name,
                         optional={"early_stopping_enabled", "early_stopping_min_epochs", "early_stopping_monitor"} if name == "training" else set())

        self._validate_training(data["training"])
        for section in ("source_diagnostics", "geometry_controls", "deployment", "tta", "pilot", "progress", "cleanup"):
            for key, value in data[section].items():
                if key in {"enabled", "raw_signal_control", "random_encoder_diagnostic", "fit_extra_ttalp",
                           "adapted_feature_sizer", "native_streaming_uda", "whitening_diagnostic",
                           "run_target_scoring", "stream_worker_output"}:
                    if not _is_bool(value):
                        raise PipelineConfigError(f"{section}.{key} must be a boolean.")

        sd = data["source_diagnostics"]
        if sd["fit_extra_ttalp"]:
            raise PipelineConfigError("Per-branch TTALP fitting is outside the PECT core.")
        sizing = data["sizing"]
        if sizing["recipe"] != "fixed_source_reference_cad_jitter":
            raise PipelineConfigError("Unsupported sizing recipe; expected fixed_source_reference_cad_jitter.")
        if not isinstance(sizing["roi_radii_pixels"], list) or not sizing["roi_radii_pixels"]:
            raise PipelineConfigError("sizing.roi_radii_pixels must be a non-empty list.")
        if not isinstance(sizing["ridge_alphas"], list) or not sizing["ridge_alphas"]:
            raise PipelineConfigError("sizing.ridge_alphas must be a non-empty list.")
        if data["deployment"]["core_mode"] != "offline_frozen":
            raise PipelineConfigError("The PECT core supports deployment.core_mode=offline_frozen only.")
        if data["tta"]["native_streaming_uda"]:
            raise PipelineConfigError("Native streaming CORAL/DANN/CDAN is outside this work order.")
        if data["tta"]["initialization"] != "source_only" or data["tta"]["reset"] not in {"episodic", "continual"}:
            raise PipelineConfigError("Unsupported TTA initialization/reset policy.")
        tta = data["tta"]
        if not isinstance(tta["modes"], list) or any(mode not in {"offline", "online"} for mode in tta["modes"]):
            raise PipelineConfigError("tta.modes must select offline and/or online.")
        if len(tta["modes"]) != len(set(tta["modes"])):
            raise PipelineConfigError("tta.modes entries must be unique.")
        if not isinstance(tta["variants"], list) or any(variant not in {"frozen", "affine"} for variant in tta["variants"]):
            raise PipelineConfigError("tta.variants must select frozen and/or affine.")
        if len(tta["variants"]) != len(set(tta["variants"])):
            raise PipelineConfigError("tta.variants entries must be unique.")
        for key in ("candidate_learning_rates", "candidate_updates_per_scan", "candidate_batch_sizes"):
            values = tta[key]
            if not isinstance(values, list) or not values:
                raise PipelineConfigError(f"tta.{key} must be a non-empty candidate list.")
            if len(values) != len(set(values)):
                raise PipelineConfigError(f"tta.{key} candidates must be unique.")
        if tta["enabled"]:
            if tta["reset"] != "episodic":
                raise PipelineConfigError("The implemented TTA benchmark requires episodic reset per scan.")
            if "frozen" not in tta["variants"] or "affine" not in tta["variants"]:
                raise PipelineConfigError("Enabled TTA must emit both frozen and affine variants.")
            if set(tta["modes"]) != {"offline", "online"}:
                raise PipelineConfigError("Enabled TTA must evaluate both offline and online modes.")
        for value in tta["candidate_learning_rates"]:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or value <= 0:
                raise PipelineConfigError("tta.candidate_learning_rates must contain finite positive values.")
        for key in ("candidate_updates_per_scan", "candidate_batch_sizes"):
            if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in tta[key]):
                raise PipelineConfigError(f"tta.{key} must contain positive integers.")
        if data["pilot"]["run_target_scoring"]:
            raise PipelineConfigError("The bounded pilot must not score target labels.")
        projected_hours_limit = data["pilot"]["max_projected_campaign_hours"]
        if projected_hours_limit is not None and (
                isinstance(projected_hours_limit, bool)
                or not isinstance(projected_hours_limit, (int, float))
                or not math.isfinite(float(projected_hours_limit))
                or float(projected_hours_limit) <= 0):
            raise PipelineConfigError("pilot.max_projected_campaign_hours must be null or a finite positive number.")
        for key in ("heartbeat_seconds", "non_tty_summary_seconds"):
            if data["progress"][key] <= 0 or data["progress"][key] > 15:
                raise PipelineConfigError(f"progress.{key} must be in (0, 15] seconds.")
        if data["report"]["claim_scope"] != "conditional_existing_dataset_da":
            raise PipelineConfigError("Unsupported report claim scope.")
        budget = data["report"]["docs_budget_bytes"]
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise PipelineConfigError("report.docs_budget_bytes must be a positive integer.")
        for key in ("traceable_counts", "unverified_counts"):
            value = data["report"][key]
            if not isinstance(value, list) or any(
                    not isinstance(item, str) or not item.strip() for item in value):
                raise PipelineConfigError(f"report.{key} must be a list of non-empty strings.")
        if set(data["report"]["traceable_counts"]) & set(data["report"]["unverified_counts"]):
            raise PipelineConfigError(
                "report counts cannot be listed as both traceable and unverified.")
        boundary = data["report"]["claim_boundary"]
        if not isinstance(boundary, list) or not boundary:
            raise PipelineConfigError("report.claim_boundary must be a non-empty list.")
        seen_claims: set[str] = set()
        for entry in boundary:
            if not isinstance(entry, Mapping) or set(entry) != {"claim", "missing", "gap"}:
                raise PipelineConfigError(
                    "report.claim_boundary entries need exactly claim/missing/gap.")
            for key in ("claim", "missing", "gap"):
                if not isinstance(entry[key], str) or not entry[key].strip():
                    raise PipelineConfigError(
                        f"report.claim_boundary.{key} must be a non-empty string.")
            if entry["claim"] in seen_claims:
                raise PipelineConfigError(
                    f"Duplicate claim in report.claim_boundary: {entry['claim']}")
            seen_claims.add(entry["claim"])

    @staticmethod
    def _validate_training(training: Mapping[str, Any]) -> None:
        if training["device"] != "cpu" and not str(training["device"]).startswith("cuda"):
            raise PipelineConfigError("training.device must be cpu, cuda, or cuda:<index>.")
        if training["precision"] != "fp32":
            raise PipelineConfigError("PECT core training precision is fixed to fp32.")
        positive_ints = ("source_batch_size", "target_batch_size", "warmup_updates",
                         "continuation_updates", "checkpoint_interval_updates",
                         "rolling_checkpoints_to_keep")
        for key in positive_ints:
            value = training[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise PipelineConfigError(f"training.{key} must be a positive integer.")
        for key in ("warmup_lr", "continuation_lr", "weight_decay", "grad_clip", "da_lambda"):
            value = training[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise PipelineConfigError(f"training.{key} must be a non-negative number.")
        if training["warmup_lr"] <= 0 or training["continuation_lr"] <= 0 or training["grad_clip"] <= 0:
            raise PipelineConfigError("Learning rates and grad_clip must be positive.")
        if training["continuation_optimizer"] != "reset_from_shared_warmup":
            raise PipelineConfigError("continuation_optimizer must be reset_from_shared_warmup.")
        if _require_bool(training, "cdan_entropy_conditioning") and "cdan_multilinear" in _ALGORITHMS:
            raise PipelineConfigError("Core CDAN entropy conditioning must remain OFF.")
        if _require_bool(training, "development_grid"):
            raise PipelineConfigError("PECT core does not expand a development grid.")
        if isinstance(training["grid_stride"], bool) or not isinstance(training["grid_stride"], int) or not 1 <= training["grid_stride"] <= 270:
            raise PipelineConfigError("Research training.grid_stride must be between 1 and 270; use --smoke for short random-sampling checks.")
        for key in ("warmup_epochs", "continuation_epochs"):
            if isinstance(training[key], bool) or not isinstance(training[key], int) or training[key] <= 0:
                raise PipelineConfigError(f"training.{key} must be a positive integer.")
        if training["grid_stride"] > 0 and (training["warmup_epochs"] < 5 or training["continuation_epochs"] < 30):
            raise PipelineConfigError("Research training requires at least 5 warm-up and 30 continuation epochs; use --smoke for short checks.")
        patience = training["early_stopping_patience"]
        if isinstance(patience, bool) or not isinstance(patience, int) or patience <= 0:
            raise PipelineConfigError("training.early_stopping_patience must be a positive integer.")
        min_delta = training["early_stopping_min_delta"]
        if isinstance(min_delta, bool) or not isinstance(min_delta, (int, float)) or not math.isfinite(float(min_delta)) or min_delta < 0:
            raise PipelineConfigError("training.early_stopping_min_delta must be a finite non-negative number.")
        if not isinstance(training.get("early_stopping_enabled", False), bool):
            raise PipelineConfigError("training.early_stopping_enabled must be a boolean.")
        monitor = training.get("early_stopping_monitor", "source_validation_ap")
        if not isinstance(monitor, str) or monitor not in {"source_validation_loss", "source_validation_ap"}:
            raise PipelineConfigError("early_stopping_monitor must be source_validation_loss or source_validation_ap.")
        minimum = training.get("early_stopping_min_epochs", 0)
        if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:
            raise PipelineConfigError("training.early_stopping_min_epochs must be a non-negative integer.")
        if training.get("early_stopping_enabled", False) and minimum > training["continuation_epochs"]:
            raise PipelineConfigError("Early-stopping minimum epochs must not exceed continuation_epochs.")

    def fingerprint(self) -> str:
        payload = json.dumps(self._data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return self.data

    def resolve_path(self, key: str, project_root: str | Path) -> Path:
        if key not in self._data["data_paths"]:
            raise KeyError(key)
        path = Path(self._data["data_paths"][key]).expanduser()
        return (path if path.is_absolute() else Path(project_root) / path).resolve()

    def validate_runtime(self) -> None:
        device = self._data["training"]["device"]
        if device.startswith("cuda"):
            try:
                import torch
            except ImportError as exc:
                raise PipelineConfigError("CUDA was requested but PyTorch is unavailable.") from exc
            if not torch.cuda.is_available():
                raise PipelineConfigError("CUDA was requested but no CUDA device is available; set training.device=cpu explicitly.")

    def validate_pins(self) -> Dict[str, Dict[str, str]]:
        """Validate configured registry identities without loading checkpoint tensors."""
        try:
            from evaluation.checkpoint_registry import CheckpointRegistry
        except ImportError:
            from src.evaluation.checkpoint_registry import CheckpointRegistry
        registry = CheckpointRegistry()
        locked: Dict[str, Dict[str, str]] = {}
        for cohort, requested in self._data["pretrained_models"].items():
            candidate = registry.get_candidate(requested["candidate_id"], verify_hash=False)
            if candidate.group.value != cohort:
                raise PipelineConfigError(
                    f"Pin {requested['candidate_id']} belongs to {candidate.group.value}, not {cohort}."
                )
            expected = candidate.expected_sha256.lower()
            if requested["sha256"] != expected:
                raise PipelineConfigError(
                    f"Pinned SHA mismatch for {cohort}/{candidate.name}: config={requested['sha256']} registry={expected}."
                )
            locked[cohort] = {
                "candidate_id": candidate.name,
                "sha256": expected,
                "run_dir": candidate.run_dir,
                "checkpoint_relpath": candidate.checkpoint_relpath,
                "epoch": str(candidate.epoch),
                "scope_evidence": candidate.scope.value,
            }
        return locked

