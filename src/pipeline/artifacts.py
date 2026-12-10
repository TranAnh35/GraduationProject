"""Metadata planning, preflight and artifact serialization."""
from __future__ import annotations

from .paths import validate_run_root

import csv
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

from .exposure import build_pretraining_exposure, verify_global_pins, write_exposure_tables
from .planner import expand_dag
from .inventory import build_inventory, resolve_project_path
from .protocols import build_roles
from .config import PipelineConfig
from .planner import _phase_updates


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _inventory_matches_data_paths(inventory: Mapping[str, Any], data_paths: Mapping[str, Any], root: Path) -> bool:
    """Allow reuse of the fixed local dataset inventory without rehashing every TDMS file."""
    if (inventory.get("raw_content_hashes_verified") is not True
            or int(inventory.get("scan_count", -1)) != 81
            or not isinstance(inventory.get("scans"), list)
            or len(inventory["scans"]) != 81):
        return False
    expected = {
        "raw_data_dir": resolve_project_path(str(data_paths["raw_data_dir"]), root),
        "gt_dir": resolve_project_path(str(data_paths["gt_dir"]), root),
        "transform_csv": resolve_project_path(str(data_paths["transform_csv"]), root),
    }
    return all(Path(str(inventory.get(key, ""))).resolve() == path
               for key, path in expected.items())


def _load_fixed_inventory(data_paths: Mapping[str, Any], root: Path, output: Path,
                          *, resume: bool) -> Dict[str, Any]:
    """Reuse the committed run inventory or local inventory cache for the fixed dataset."""
    candidates = [output / "inventory.json"] if resume else []
    candidates.append(root / ".pipeline_cache" / "inventory_v4.json")
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            with candidate.open("r", encoding="utf-8") as stream:
                cached = json.load(stream)
        except (OSError, ValueError):
            continue
        if _inventory_matches_data_paths(cached, data_paths, root):
            return dict(cached)
    inventory = build_inventory(data_paths, root)
    atomic_json(root / ".pipeline_cache" / "inventory_v4.json", inventory)
    return inventory


def atomic_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Keep the temporary basename short for deeply nested Windows experiment paths.
    descriptor, temp_name = tempfile.mkstemp(prefix=".v4", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False, default=_json_default)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__} as JSON.")


def write_role_membership(roles: Mapping[str, Any], path: str | Path) -> None:
    rows = []
    role_keys = (
        "source_fit_files", "source_selection_files", "source_calibration_files",
        "target_adapt_files", "target_query_files", "target_eval_files", "out_of_arm_files",
    )
    for arm in roles["arms"]:
        for role_key in role_keys:
            for scan_id in arm.get(role_key, []):
                rows.append({
                    "study_id": arm["study_id"], "arm_id": arm["arm_id"],
                    "source_group_id": arm["source_group_id"],
                    "role": role_key.removesuffix("_files"), "scan_id": scan_id,
                    "role_fingerprint": arm["role_fingerprint"],
                    "source_role_fingerprint": arm["source_role_fingerprint"],
                })
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    columns = ["study_id", "arm_id", "source_group_id", "role", "scan_id", "role_fingerprint", "source_role_fingerprint"]
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def build_matrix_budget(config: PipelineConfig, roles: Mapping[str, Any], dag: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    data = config.data
    families = len(data["families"])
    seeds = len(data["downstream_seeds"])
    algorithms = data["algorithms"]
    da_methods = [method for method in algorithms if method != "source_only"]
    groups = len(roles["source_groups"])
    arms = roles["arms"]
    warmups = groups * families * seeds
    source_final = groups * families * seeds
    da_final = len(arms) * families * len(da_methods) * seeds
    cells = len(arms) * families * len(algorithms) * seeds
    scan_predictions = sum(len(arm["target_eval_files"]) for arm in arms) * families * len(algorithms) * seeds
    if data["tta"]["enabled"]:
        tta_cells = len(arms) * families * seeds * len(data["tta"]["modes"])
        cells += tta_cells
        scan_predictions += (sum(len(arm["target_eval_files"]) for arm in arms)
                             * families * seeds * len(data["tta"]["modes"]))
        tta_candidate_count = (len(data["tta"]["candidate_learning_rates"])
                               * len(data["tta"]["candidate_updates_per_scan"])
                               * len(data["tta"]["candidate_batch_sizes"]))
        tta_selection_scans = (sum(len(group.get("source_selection_files", ()))
                                   for group in roles["source_groups"])
                               * families * seeds * tta_candidate_count)
    else:
        tta_selection_scans = 0
    source_groups = list(roles["source_groups"])
    groups_by_id = {str(group["source_group_id"]): group for group in source_groups}
    warmup_total_updates = sum(_phase_updates(data, group, "warmup") for group in source_groups) * families * seeds
    continuation_total_updates = sum(_phase_updates(data, group, "continuation") for group in source_groups) * families * seeds
    continuation_total_updates += sum(
        _phase_updates(data, groups_by_id[str(arm["source_group_id"])], "continuation")
        for arm in arms
    ) * families * len(da_methods) * seeds
    budget = {
        "schema_version": "4.0",
        "profile": "reuse_frozen_jepa_v4",
        "studies": data["studies"],
        "families": data["families"],
        "algorithms": algorithms,
        "downstream_seeds": data["downstream_seeds"],
        "source_groups": groups,
        "arms": len(arms),
        "pretraining_jobs": 0,
        "source_warmup_jobs": warmups,
        "source_only_continuation_jobs": source_final,
        "da_continuation_jobs": da_final,
        "source_only_final_states": source_final,
        "da_final_states": da_final,
        "final_downstream_states": source_final + da_final,
        "prediction_cells": cells,
        "scan_predictions": scan_predictions,
        "tta_modes": list(data["tta"]["modes"]) if data["tta"]["enabled"] else [],
        "tta_hyperparameter_selection_scan_predictions": tta_selection_scans,
        "optimizer_updates": warmup_total_updates + continuation_total_updates,
        "optimizer_updates_are_upper_bound": bool(data["training"].get("early_stopping_enabled", False)),
        "membership_counts": roles["coverage"],
        "raw_content_hashes_verified": bool(roles.get("raw_content_hashes_verified", False)),
        "dag_job_count": int(dag["job_count"]) if dag is not None else None,
        "dag_stage_counts": dict(dag["stage_counts"]) if dag is not None else {},
        "dag_job_count_reason": "Expanded deterministic stage graph; jobs are planned, not executed.",
        "status": "M0_COUNTS_ONLY",
    }
    return budget


def build_metadata_plan(config: PipelineConfig, inventory: Mapping[str, Any], roles: Mapping[str, Any]) -> Dict[str, Any]:
    dag = expand_dag(config, roles)
    budget = build_matrix_budget(config, roles, dag)
    config_fingerprint = config.fingerprint()
    plan = {
        "schema_version": "4.0",
        "profile": "reuse_frozen_jepa_v4",
        "plan_type": "V4_STAGING_METADATA_ONLY",
        "locked": False,
        "requested_config": config.to_dict(),
        "requested_config_fingerprint": config_fingerprint,
        "inventory_fingerprint": inventory["inventory_fingerprint"],
        "role_fingerprint": roles["role_fingerprint"],
        "source_groups": roles["source_groups"],
        "arms": roles["arms"],
        "matrix_budget": budget,
        "execution_supported": True,
        "execution_support_reason": "PECT source-training, DA, diagnostics, calibration, prediction, scoring, sizing, bundle, and report stages are routed by collect.",
        "dag": dag,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    plan["plan_fingerprint"] = _fingerprint({key: value for key, value in plan.items() if key != "created_utc"})
    return plan


def run_metadata_preflight(config: PipelineConfig, output_root: str | Path, *, resume: bool = False) -> Dict[str, Any]:
    """Inventory/role/pin/exposure audit. It does not open annotation files or load weights."""
    root = project_root()
    config.validate_runtime()
    expected_python = Path(r"C:\Users\tranl\miniconda3\envs\ndt\python.exe").resolve()
    actual_python = Path(sys.executable).resolve()
    python_pass = actual_python.as_posix().casefold() == expected_python.as_posix().casefold()
    kmp_pass = os.environ.get("KMP_DUPLICATE_LIB_OK") == "TRUE"
    if not python_pass:
        raise RuntimeError(f"PECT preflight requires {expected_python}; got {actual_python}.")
    if not kmp_pass:
        raise RuntimeError("KMP_DUPLICATE_LIB_OK must be TRUE before Python starts.")

    output = validate_run_root(output_root)
    output.mkdir(parents=True, exist_ok=True)
    existing_receipt = output / "preflight_receipt.json"
    if resume:
        if not existing_receipt.is_file():
            raise RuntimeError("PECT --resume requires an existing successful preflight receipt at the same root.")
        with existing_receipt.open("r", encoding="utf-8") as stream:
            previous_receipt = json.load(stream)
        if previous_receipt.get("status") != "PASS":
            raise RuntimeError("PECT --resume cannot continue from a missing or failed preflight receipt.")
        if previous_receipt.get("requested_config_fingerprint") != config.fingerprint():
            raise RuntimeError("PECT --resume rejected a changed requested config; use a new root.")
    inventory = _load_fixed_inventory(config.data["data_paths"], root, output, resume=resume)
    roles = build_roles(inventory, config.data["studies"])
    pin_lock = verify_global_pins(config)
    exposure = build_pretraining_exposure(config, inventory, roles, root)
    dag = expand_dag(config, roles)
    budget = build_matrix_budget(config, roles, dag)
    staging_plan = build_metadata_plan(config, inventory, roles)
    if (staging_plan.get("inventory_fingerprint") != inventory.get("inventory_fingerprint")
            or staging_plan.get("role_fingerprint") != roles.get("role_fingerprint")
            or staging_plan.get("matrix_budget") != budget):
        raise AssertionError("PECT metadata staging plan and preflight inventory/role/count identities diverged.")

    from .model_types import resolve_git_commit
    git_commit = resolve_git_commit(root)
    source_identity = previous_receipt.get("source_identity", git_commit) if resume else git_commit
    if resume:
        current_identities = {
            "inventory_fingerprint": inventory["inventory_fingerprint"],
            "role_fingerprint": roles["role_fingerprint"],
            "pin_lock_fingerprint": pin_lock["pin_lock_fingerprint"],
            "exposure_fingerprint": exposure["exposure_fingerprint"],
        }
        differences = {
            key: {"previous": previous_receipt.get(key), "current": value}
            for key, value in current_identities.items()
            if previous_receipt.get(key) != value
        }
        if differences:
            raise RuntimeError(f"PECT --resume rejected changed source/data/pin/role identity: {differences}")

    atomic_json(output / "requested_config.json", config.to_dict())
    atomic_json(output / "inventory.json", inventory)
    atomic_json(output / "roles.json", roles)
    atomic_json(output / "coverage.json", roles["coverage"])
    atomic_json(output / "pretrained_models.lock.json", pin_lock)
    atomic_json(output / "pretraining_exposure.json", exposure)
    atomic_json(output / "matrix_budget.json", budget)
    atomic_json(output / "dag.json", dag)
    atomic_json(output / "staging_plan.json", staging_plan)
    atomic_json(output / "environment.json", {
        "python": str(actual_python), "python_version": sys.version,
        "platform": platform.platform(), "device": config.data["training"]["device"],
        "kmp_duplicate_lib_ok": kmp_pass, "target_labels_opened": False,
    })
    atomic_json(output / "source_identity.json", {
        "source_identity": source_identity, "git_commit": git_commit,
    })
    atomic_json(output / "git_info.json", {"commit": git_commit, "dirty": None})
    write_role_membership(roles, output / "role_membership.csv")
    write_exposure_tables(exposure, output)
    preflight = {
        "status": "PASS",
        "profile": "reuse_frozen_jepa_v4",
        "requested_config_fingerprint": config.fingerprint(),
        "python": str(actual_python),
        "python_pass": python_pass,
        "platform": platform.platform(),
        "device": config.data["training"]["device"],
        "kmp_duplicate_lib_ok": kmp_pass,
        "environment": "PASS",
        "inventory_fingerprint": inventory["inventory_fingerprint"],
        "role_fingerprint": roles["role_fingerprint"],
        "pin_lock_fingerprint": pin_lock["pin_lock_fingerprint"],
        "exposure_fingerprint": exposure["exposure_fingerprint"],
        "source_identity": source_identity,
        "git_commit": git_commit,
        "target_labels_opened": False,
        "jepa_tensors_loaded": False,
        "gradient_work": False,
        "metadata_only": True,
        "matrix_budget_status": budget["status"],
        "staging_plan_fingerprint": staging_plan["plan_fingerprint"],
        "dag_job_count": dag["job_count"],
        "dag_stage_counts": dag["stage_counts"],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_json(output / "preflight_receipt.json", preflight)
    return preflight


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_json_default)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

