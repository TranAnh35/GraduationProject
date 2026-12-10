"""Command handlers for the single PECT research pipeline."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
from typing import Any, Dict, Mapping

from .inventory import build_inventory
from .protocols import build_roles
from .config import PROFILE, PipelineConfig
from .progress import ProgressDisplay, activity, progress
from rich.console import Console
from rich.file_proxy import FileProxy
from .artifacts import (
    atomic_json, build_metadata_plan, project_root, run_metadata_preflight,
    write_role_membership,
)


def _hash_json(value: Any) -> str:
    import hashlib
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _cleanup_smoke_cache(root: Path) -> None:
    """Drop regenerable data only when this root has no production work."""
    root = root.resolve()
    if any((root / marker).exists() for marker in (
        "pilot", "main", "jobs", "training_receipt.json", "final_receipt.json",
    )):
        print(f"Keeping shared cache for production/resume: {root / 'cache'}", flush=True)
        return
    for relative in ("cache", "artifacts/pretrained"):
        path = root / relative
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Smoke cleanup path escapes its run root: {path}")
        if path.is_dir():
            shutil.rmtree(path)
            print(f"Removed temporary smoke data: {path}", flush=True)


def _compact_status_summary(path: Path, value: Mapping[str, Any]) -> dict[str, Any]:
    """Keep status output useful for humans without printing full manifests or DAGs."""
    summary: dict[str, Any] = {
        key: item for key, item in value.items()
        if item is None or isinstance(item, (int, float, bool))
        or (isinstance(item, str) and len(item) <= 240 and key != "traceback")
    }
    for key in ("exception_type", "exception", "failed_stage"):
        if key in value and isinstance(value[key], (str, int, float, bool)):
            item = value[key]
            summary[key] = item[:240] if isinstance(item, str) else item
    if isinstance(value.get("traceback"), str):
        summary["traceback_tail"] = value["traceback"][-4000:]
    for key in ("dag_stage_counts", "tables", "counts", "membership_counts", "progress_counts"):
        item = value.get(key)
        if isinstance(item, Mapping):
            summary[key] = dict(item)

    budget = value.get("matrix_budget")
    if not isinstance(budget, Mapping) and path.name == "matrix_budget.json":
        budget = value
    if isinstance(budget, Mapping):
        budget_fields = (
            "status", "arms", "source_groups", "pretraining_jobs", "source_warmup_jobs",
            "source_only_continuation_jobs", "source_only_final_states", "da_continuation_jobs",
            "da_final_states", "final_downstream_states", "fixed_sizing_references",
            "prediction_cells", "scan_predictions", "tta_hyperparameter_selection_scan_predictions",
            "optimizer_updates", "dag_job_count",
            "raw_content_hashes_verified",
        )
        summary["matrix_budget"] = {key: budget[key] for key in budget_fields if key in budget}
        if isinstance(budget.get("membership_counts"), Mapping):
            summary["membership_counts"] = dict(budget["membership_counts"])
        if isinstance(budget.get("dag_stage_counts"), Mapping):
            summary["dag_stage_counts"] = dict(budget["dag_stage_counts"])

    if isinstance(value.get("arms"), list):
        summary["arm_count"] = len(value["arms"])
    if isinstance(value.get("source_groups"), list):
        summary["source_group_count"] = len(value["source_groups"])
    chains = value.get("smoke_chains")
    if isinstance(chains, list):
        summary["smoke_chain_count"] = len(chains)
        summary["smoke_complete_scan_pixels"] = sorted({
            int(chain.get("complete_scan_pixels", 0)) for chain in chains if isinstance(chain, Mapping)
        })
        summary["smoke_max_bundle_reload_probability_delta"] = max((
            float(chain.get("bundle_reload_max_abs_probability_delta", 0.0))
            for chain in chains if isinstance(chain, Mapping)
        ), default=None)
        summary["sizing_reference_count"] = len({
            str(chain.get("sizing_reference_id")) for chain in chains
            if isinstance(chain, Mapping) and chain.get("sizing_reference_id")
        })
    return summary


def _matching_pilot_report(root: Path, config: PipelineConfig, roles: Mapping[str, Any],
                           preflight: Mapping[str, Any]) -> Mapping[str, Any] | None:
    path = root / "pilot" / "pilot_report.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8"))
    from .pilot import _select_pilot_arms
    expected_final_states = (len(_select_pilot_arms(roles)) * len(config.data["families"])
                             * len(config.data["algorithms"]))
    expected = {
        "status": "PASS", "scope": "PILOT", "requested_config_fingerprint": config.fingerprint(),
        "source_identity": preflight.get("source_identity"),
        "pin_lock_fingerprint": preflight.get("pin_lock_fingerprint"),
        "training_final_states": expected_final_states, "expected_final_states": expected_final_states,
        "target_scoring": False,
    }
    differences = {key: {"expected": expected_value, "actual": value.get(key)}
                   for key, expected_value in expected.items() if value.get(key) != expected_value}
    if differences:
        raise ValueError(f"Existing PECT pilot receipt does not match this source/config/pin identity: {differences}")
    _verify_pilot_artifacts(root, config, roles)
    return value


def _enforce_projected_campaign_hours(config: PipelineConfig, pilot_report: Mapping[str, Any]) -> None:
    """Fail closed when a configured campaign cap cannot be checked from the pilot estimate."""
    limit = config.data["pilot"]["max_projected_campaign_hours"]
    if limit is None:
        return
    worksheet = pilot_report.get("resource_worksheet")
    projection = worksheet.get("walltime_projection") if isinstance(worksheet, Mapping) else None
    estimate = projection.get("projected_campaign_hours") if isinstance(projection, Mapping) else None
    if (isinstance(estimate, bool) or not isinstance(estimate, (int, float))
            or not math.isfinite(float(estimate))):
        reason = projection.get("reason", "resource worksheet is absent") if isinstance(projection, Mapping) else "resource worksheet is absent"
        raise ValueError(
            "PECT max_projected_campaign_hours cannot be enforced because the pilot's full campaign estimate is UNKNOWN: "
            f"{reason} Configure null for estimates only, or provide a pilot report with a complete numeric campaign estimate."
        )
    if float(estimate) > float(limit):
        raise ValueError(
            f"PECT projected campaign time {float(estimate):.3f} hours exceeds configured limit {float(limit):.3f} hours."
        )


def _verify_pilot_artifacts(root: Path, config: PipelineConfig, roles: Mapping[str, Any]) -> None:
    import csv
    import torch
    try:
        from ..models.legacy_inference import compute_module_state_sha256
        from ..pipeline.training import model_from_payload
    except ImportError:
        from models.legacy_inference import compute_module_state_sha256
        from pipeline.training import model_from_payload
    pilot_root = root / "pilot"
    limits = json.loads((pilot_root / "pilot_limits.json").read_text(encoding="utf-8"))
    budget = limits.get("training_budget", {})
    budget_kind = budget.get("kind") if isinstance(budget, Mapping) else None
    phase_update_counts = (budget.get("phase_update_counts_by_context", {})
                           if isinstance(budget, Mapping) else {})
    expected_updates = int(limits.get("warmup_updates", -1) or -1)
    from .pilot import _select_pilot_arms
    contexts = [str(arm["arm_id"]) for arm in _select_pilot_arms(roles)]
    expected_states = len(contexts) * len(config.data["families"]) * len(config.data["algorithms"])
    expected_source_states = len(contexts) * len(config.data["families"])
    expected_da_states = expected_source_states * sum(
        algorithm != "source_only" for algorithm in config.data["algorithms"]
    )
    if (limits.get("scope") != "PILOT" or limits.get("pilot_weights_reused_in_main") is not False
            or budget_kind not in {"configured_source_grid_epochs", "bounded_update_resource_probe"}
            or (budget_kind == "bounded_update_resource_probe" and
                (expected_updates <= 0 or int(limits.get("continuation_updates", -1)) != expected_updates))
            or (budget_kind == "configured_source_grid_epochs" and
                (not isinstance(phase_update_counts, Mapping) or not phase_update_counts))
            or limits.get("pilot_contexts") != contexts
            or limits.get("families") != config.data["families"]
            or limits.get("algorithms") != config.data["algorithms"]
            or limits.get("expected_final_states") != expected_states):
        raise ValueError("PECT production pilot limits do not match selected config/contexts.")
    for section in ("sampling", "source_head", "sizing"):
        if not isinstance(limits.get(section), Mapping):
            raise ValueError(f"PECT production pilot limits are missing the {section} resource scope.")
    if limits["sizing"].get("cross_validation_status") != "NOT_RUN":
        raise ValueError("PECT production pilot must declare that sizing cross-validation was not run.")
    report = json.loads((pilot_root / "pilot_report.json").read_text(encoding="utf-8"))
    worksheet = report.get("resource_worksheet")
    if not isinstance(worksheet, Mapping) or worksheet.get("schema_version") != "4.0":
        raise ValueError("PECT production pilot report is missing its resource worksheet.")
    if worksheet.get("sizing_cv", {}).get("seconds") != "UNKNOWN":
        raise ValueError("PECT production pilot must report unmeasured sizing CV time as UNKNOWN.")
    disk = worksheet.get("disk", {})
    if disk.get("estimated_main_disk_bytes") != "UNKNOWN":
        raise ValueError("PECT production pilot must mark unmeasured main disk usage as UNKNOWN.")
    final_paths = sorted((pilot_root / "jobs").rglob("final_model.pt"))
    if len(final_paths) != expected_source_states * 2 + expected_da_states:
        raise ValueError("PECT production pilot final-state count does not match selected config/contexts.")
    counts: Dict[str, int] = {"source_warmup": 0, "source_only_continuation": 0, "da_continuation": 0}
    for path in final_paths:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        identity = payload.get("training_identity")
        if not isinstance(identity, Mapping) or identity.get("scope") != "PILOT":
            raise ValueError(f"PECT pilot state has no bounded-scope training identity: {path}")
        phase = str(identity.get("phase", ""))
        context_id = str(identity.get("arm_id", ""))
        if not context_id:
            source_group_id = str(identity.get("source_group_id", ""))
            context_id = next((str(arm["arm_id"]) for arm in _select_pilot_arms(roles)
                               if str(arm["source_group_id"]) == source_group_id), "")
        planned_updates = (int(phase_update_counts.get(context_id, {}).get(phase, -1))
                           if budget_kind == "configured_source_grid_epochs" else expected_updates)
        completed_updates = int(payload.get("completed_updates", -1))
        if (phase not in counts or planned_updates <= 0 or completed_updates <= 0
                or completed_updates > planned_updates
                or int(identity.get("update_count", -1)) != planned_updates):
            raise ValueError(f"PECT pilot state has an invalid phase/update budget: {path}")
        counts[phase] += 1
        model = model_from_payload(str(identity["family_id"]), str(identity["algorithm"]), payload)
        if compute_module_state_sha256(model) != payload.get("model_state_sha256"):
            raise ValueError(f"PECT pilot model tensor hash mismatch: {path}")
        csv_path = path.parent / "checkpoints" / "metrics_update.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"PECT pilot update log is missing: {csv_path}")
        with csv_path.open("r", encoding="utf-8", newline="") as stream:
            update_rows = list(csv.DictReader(stream))
        if len(update_rows) != completed_updates:
            raise ValueError(f"PECT pilot update log does not match its committed update count: {csv_path}")
        validation_column = "validation_loss" if identity.get("early_stopping_monitor") == "source_validation_loss" else "validation_pr_auc"
        if budget_kind == "configured_source_grid_epochs" and not any(
                row.get(validation_column) not in {None, ""} for row in update_rows):
            raise ValueError(f"PECT grid pilot has no source-validation learning-curve points: {csv_path}")
        model.cpu()
        del model
    if counts != {"source_warmup": expected_source_states, "source_only_continuation": expected_source_states,
                  "da_continuation": expected_da_states}:
        raise ValueError(f"PECT pilot phase counts mismatch: {counts}")


def _lock_effective_plan(
    config: PipelineConfig, root: Path, inventory: Mapping[str, Any], roles: Mapping[str, Any],
    preflight: Mapping[str, Any], pilot_report: Mapping[str, Any],
) -> Dict[str, Any]:
    plan = build_metadata_plan(config, inventory, roles)
    identity = {
        "requested_config_fingerprint": config.fingerprint(),
        "source_identity": preflight.get("source_identity"),
        "inventory_fingerprint": preflight.get("inventory_fingerprint"),
        "role_fingerprint": preflight.get("role_fingerprint"),
        "pin_lock_fingerprint": preflight.get("pin_lock_fingerprint"),
        "exposure_fingerprint": preflight.get("exposure_fingerprint"),
        "git_commit": preflight.get("git_commit"),
        "pilot_report_sha256": _hash_json(pilot_report),
    }
    plan.update({
        "plan_type": "EFFECTIVE", "locked": True, "lock_identity": identity,
        "execution_supported": True,
        "pilot_limits": json.loads((root / "pilot" / "pilot_limits.json").read_text(encoding="utf-8")),
    })
    plan["plan_fingerprint"] = _hash_json({key: value for key, value in plan.items() if key != "plan_fingerprint"})
    atomic_json(root / "effective_plan.json", plan)
    return plan


def _ensure_production_pilot(
    config: PipelineConfig, root: Path, inventory: Mapping[str, Any], roles: Mapping[str, Any],
    preflight: Mapping[str, Any], *, resume: bool,
) -> Mapping[str, Any]:
    existing = _matching_pilot_report(root, config, roles, preflight)
    if existing is not None:
        return existing
    from .pilot import run_bounded_pilot
    report = run_bounded_pilot(
        config, root, inventory, roles, preflight,
        updates_per_phase=64, scope="PILOT", run_dense_prediction=True,
        run_smoke_integration=False, resume=resume,
    )
    committed = _matching_pilot_report(root, config, roles, preflight)
    if committed is None:
        raise RuntimeError("PECT production pilot returned without committing pilot_report.json.")
    return committed


def _run_main_collect(
    config: PipelineConfig, root: Path, inventory: Mapping[str, Any], roles: Mapping[str, Any],
    preflight: Mapping[str, Any], *, resume: bool, heartbeat: Any = None,
) -> Dict[str, Any]:
    def execute() -> Dict[str, Any]:
        stage = "production_pilot"
        try:
            if heartbeat is not None:
                heartbeat.set_stage(stage, "running_bounded_production_pilot")
            pilot = _ensure_production_pilot(config, root, inventory, roles, preflight, resume=resume)
            _enforce_projected_campaign_hours(config, pilot)
            stage = "effective_plan_lock"
            if heartbeat is not None:
                heartbeat.set_stage(stage, "binding_pilot_to_effective_plan")
            with activity("Finalize campaign plan"):
                effective = _lock_effective_plan(config, root, inventory, roles, preflight, pilot)
            stage = "main_training"
            if heartbeat is not None:
                heartbeat.set_stage(stage, "training_configured_final_states")
            from .runner import run_main_training
            training = run_main_training(config, root, inventory, roles, preflight, resume=resume)
            stage = "main_diagnostics_calibration_prediction_scoring_bundles"
            if heartbeat is not None:
                heartbeat.set_stage(stage, "running_locked_prediction_and_scoring")
            from .evaluation import run_main_evaluation
            evaluation = run_main_evaluation(config, root, inventory, roles, preflight, training, resume=resume)
        except BaseException as exc:
            status = "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED"
            failure = {
                "schema_version": "4.0", "scope": "MAIN", "status": status,
                "failed_stage": stage, "requested_config_fingerprint": config.fingerprint(),
                "source_identity": preflight.get("source_identity"),
                "pin_lock_fingerprint": preflight.get("pin_lock_fingerprint"),
                "exception_type": type(exc).__name__, "exception": str(exc),
                "traceback": traceback.format_exc(), "failed_unix": time.time(),
                "main_campaign_executed": stage in {"main_training", "main_diagnostics_calibration_prediction_scoring_bundles"},
            }
            atomic_json(root / "final_receipt.json", failure)
            atomic_json(root / "main_progress.json", {
                "schema_version": "4.0", "scope": "MAIN", "status": status,
                "failed_stage": stage, "detail": str(exc), "heartbeat_unix": time.time(),
                "pid": os.getpid(), "alive": False,
            })
            raise
        final = {
            "schema_version": "4.0", "scope": "MAIN", "status": "COMPLETE",
            "collection_status": evaluation.get("collection_status"),
            "requested_config_fingerprint": config.fingerprint(),
            "source_identity": preflight.get("source_identity"),
            "git_commit": preflight.get("git_commit"),
            "pin_lock_fingerprint": preflight.get("pin_lock_fingerprint"),
            "effective_plan_fingerprint": effective.get("plan_fingerprint"),
            "pilot_status": pilot.get("status"),
            "training_status": training.get("status"),
            "evaluation_status": evaluation.get("status"),
            "training_final_states": evaluation.get("training_final_states"),
            "expected_final_states": evaluation.get("expected_final_states"),
            "prediction_cells": evaluation.get("prediction_cells"),
            "expected_prediction_cells": evaluation.get("expected_prediction_cells"),
            "scan_predictions": evaluation.get("scan_predictions"),
            "expected_scan_predictions": evaluation.get("expected_scan_predictions"),
            "fixed_sizing_references": evaluation.get("fixed_sizing_references"),
            "expected_fixed_sizing_references": evaluation.get("expected_fixed_sizing_references"),
            "model_evaluation_complete": True,
            "scientific_review_state": "REVIEW_REQUIRED",
            "main_campaign_executed": True,
            "evaluation_report": str(root / "main" / "report.json"),
            "training_receipt": str(root / "training_receipt.json"),
            "completed_unix": time.time(),
        }
        atomic_json(root / "final_receipt.json", final)
        if heartbeat is not None:
            heartbeat.set_stage("knowledge_rebuild", "updating_project_knowledge_graph")
        import subprocess
        try:
            with activity("Build knowledge graph"):
                rebuilt = subprocess.run(
                    [sys.executable, "-B", "-m", "knowledge.build",
                     "--db", str(project_root() / "knowledge" / "graph.sqlite"),
                     "--v4-runs", str(root)],
                    cwd=str(project_root()), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", check=False,
                )
            print(rebuilt.stdout, flush=True)
            final["knowledge_rebuild"] = "COMPLETE" if rebuilt.returncode == 0 else "FAILED_RETRY_BUILD"
        except OSError as exc:
            print(f"Knowledge rebuild failed; campaign artifacts are preserved: {exc}", flush=True)
            final["knowledge_rebuild"] = "FAILED_RETRY_BUILD"
        atomic_json(root / "final_receipt.json", final)
        if heartbeat is not None:
            heartbeat.set_stage("complete", "final_receipt_committed")
        return final

    return execute()




def _resolve_spec(args: Any) -> Path:
    value = getattr(args, "spec", None)
    if value:
        path = Path(value).expanduser().resolve()
    else:
        from .paths import resolve_run_root
        stored = resolve_run_root(getattr(args, "root", None)) / "requested_config.json"
        reuse_stored = bool(getattr(args, "resume", False) or getattr(args, "lock", False))
        path = (stored if reuse_stored and stored.is_file()
                else project_root() / "configs" / "pipeline.json")
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    return path




def _resolve_root(root_arg: str | None) -> Path:
    from .paths import resolve_run_root
    return resolve_run_root(root_arg)




def handle_plan(args: Any) -> int:
    try:
        config_path = _resolve_spec(args)
        config = PipelineConfig.from_file(config_path)
        root = _resolve_root(getattr(args, "root", None))
        project = project_root()
        inventory = build_inventory(config.data["data_paths"], project, verify_raw_hashes=False)
        roles = build_roles(inventory, config.data["studies"])
        plan = build_metadata_plan(config, inventory, roles)
        root.mkdir(parents=True, exist_ok=True)
        atomic_json(root / "requested_config.json", config.to_dict())
        atomic_json(root / "inventory.json", inventory)
        atomic_json(root / "roles.json", roles)
        atomic_json(root / "coverage.json", roles["coverage"])
        atomic_json(root / "matrix_budget.json", plan["matrix_budget"])
        atomic_json(root / "staging_plan.json", plan)
        atomic_json(root / "dag.json", plan["dag"])
        write_role_membership(roles, root / "role_membership.csv")
        print(f"PECT metadata staging plan: {root / 'staging_plan.json'}")
        print(f"Profile: {config.data['profile']} | fingerprint: {config.fingerprint()}")
        print(f"Studies: {', '.join(config.data['studies'])}; arms={len(roles['arms'])}; source_groups={len(roles['source_groups'])}")
        for key in ("pretraining_jobs", "source_warmup_jobs", "source_only_final_states", "da_final_states",
                    "final_downstream_states", "prediction_cells", "scan_predictions",
                    "tta_hyperparameter_selection_scan_predictions", "optimizer_updates"):
            print(f"{key}: {plan['matrix_budget'][key]}")
        if getattr(args, "lock", False):
            previous = root / "preflight_receipt.json"
            preflight = run_metadata_preflight(config, root, resume=previous.is_file())
            inventory = json.loads((root / "inventory.json").read_text(encoding="utf-8"))
            roles = json.loads((root / "roles.json").read_text(encoding="utf-8"))
            pilot = _matching_pilot_report(root, config, roles, preflight)
            if pilot is None:
                raise RuntimeError("PECT --lock requires a completed matching production pilot under this root.")
            effective = _lock_effective_plan(config, root, inventory, roles, preflight, pilot)
            print(f"Effective PECT plan locked: {root / 'effective_plan.json'}")
            print(f"Effective fingerprint: {effective['plan_fingerprint']}")
            print("Status: PLAN_LOCKED; no main training or target evaluation was run.")
        else:
            print("Status: M0_COUNTS_ONLY; no training or model evaluation was run.")
        return 0
    except Exception as exc:
        print(f"PECT plan failed: {type(exc).__name__}: {exc}")
        return 1


class _TeeStream:
    def __init__(self, primary: Any, log_stream: Any):
        self.primary = primary
        self.log_stream = log_stream

    def write(self, text: str) -> int:
        written = self.primary.write(text)
        self.log_stream.write(text)
        self.log_stream.flush()
        return written

    def flush(self) -> None:
        self.primary.flush()
        self.log_stream.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.primary, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self.primary.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self.primary, "encoding", "utf-8")


class _CampaignProgress(ProgressDisplay):
    """Count completed stages, with model/file work beneath the fixed top bar."""
    def __init__(self, args=None, **kwargs):
        if getattr(args, "dry_run", False):
            stages = ("metadata_plan",)
        elif getattr(args, "selection_only", False):
            stages = ("metadata_preflight",)
        elif getattr(args, "pilot_only", False) or getattr(args, "smoke", False):
            stages = ("metadata_preflight", "bounded_pilot" if getattr(args, "pilot_only", False) else "real_data_smoke")
        else:
            stages = ("metadata_preflight", "production_pilot", "effective_plan_lock", "main_training",
                      "main_diagnostics_calibration_prediction_scoring_bundles", "knowledge_rebuild")
        super().__init__(stages=stages, **kwargs)
        self.start()


def handle_collect(args: Any) -> int:
    try:
        root = _resolve_root(getattr(args, "root", None))
        root.mkdir(parents=True, exist_ok=True)
    except Exception:
        return _handle_collect_logged(args)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    stdout_stream = (root / "stdout.log").open("a", encoding="utf-8", errors="backslashreplace", newline="")
    stderr_stream = (root / "stderr.log").open("a", encoding="utf-8", errors="backslashreplace", newline="")
    console = Console(file=original_stderr)
    # Rich frames bypass the tee; ordinary prints/tracebacks still go to both
    # the terminal (above the live region) and their plain UTF-8 log files.
    sys.stdout = _TeeStream(FileProxy(console, original_stdout), stdout_stream)
    sys.stderr = _TeeStream(FileProxy(console, original_stderr), stderr_stream)
    heartbeat = None
    try:
        heartbeat = _CampaignProgress(args, console=console, name=root.name, log_stream=stderr_stream)
        setattr(args, "_v4_heartbeat", heartbeat)
        result = _handle_collect_logged(args)
        heartbeat.close("COMPLETE" if result == 0 else "FAILED")
        return result
    except BaseException as exc:
        if heartbeat is not None:
            heartbeat.error = heartbeat.error or f"{type(exc).__name__}: {exc}"
            heartbeat.close("INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED")
        raise
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout, sys.stderr = original_stdout, original_stderr
        stdout_stream.close()
        stderr_stream.close()
        try:
            delattr(args, "_v4_heartbeat")
        except AttributeError:
            pass


def _handle_collect_logged(args: Any) -> int:
    selected = [
        bool(getattr(args, "selection_only", False)),
        bool(getattr(args, "pilot_only", False)),
        bool(getattr(args, "smoke", False)),
    ]
    if sum(selected) > 1:
        print("PECT collect modes --preflight-only, --pilot-only, and --smoke are mutually exclusive.")
        return 2
    try:
        if getattr(args, "dry_run", False):
            heartbeat = getattr(args, "_v4_heartbeat", None)
            if heartbeat is not None:
                heartbeat.set_stage("metadata_plan", "building_counts_only_plan")
            return handle_plan(args)
        config_path = _resolve_spec(args)
        config = PipelineConfig.from_file(config_path)
        root = _resolve_root(getattr(args, "root", None))
        resume = bool(getattr(args, "resume", False))
        if getattr(args, "selection_only", False):
            if resume:
                raise ValueError("PECT --resume is available only for the bounded pilot or smoke runner.")
            heartbeat = getattr(args, "_v4_heartbeat", None)
            if heartbeat is not None:
                heartbeat.set_stage("metadata_preflight", "hashing_raw_inventory_and_validating_roles")
            receipt = run_metadata_preflight(config, root, resume=False)
            print(f"PECT metadata preflight {receipt['status']}: {root / 'preflight_receipt.json'}")
            print("No target labels, JEPA tensors, optimizer, or gradients were opened.")
            return 0

        is_pilot = bool(getattr(args, "pilot_only", False))
        is_smoke = bool(getattr(args, "smoke", False))
        heartbeat = getattr(args, "_v4_heartbeat", None)
        if heartbeat is not None:
            heartbeat.set_stage("metadata_preflight", "hashing_raw_inventory_and_validating_roles")
        receipt = run_metadata_preflight(config, root, resume=resume)
        inventory = json.loads((root / "inventory.json").read_text(encoding="utf-8"))
        roles = json.loads((root / "roles.json").read_text(encoding="utf-8"))
        if not (is_pilot or is_smoke):
            final = _run_main_collect(
                config, root, inventory, roles, receipt, resume=resume, heartbeat=heartbeat,
            )
            print(
                f"PECT MAIN status={final['status']} states={final['training_final_states']}/{final['expected_final_states']} "
                f"cells={final['prediction_cells']}/{final['expected_prediction_cells']} "
                f"scans={final['scan_predictions']}/{final['expected_scan_predictions']}"
            )
            print(f"Final receipt: {root / 'final_receipt.json'}")
            print(f"Evaluation report: {root / 'main' / 'report.json'}")
            return 0 if final["status"] == "COMPLETE" else 1

        output_root = root / ("pilot" if is_pilot else "smoke")
        if output_root.exists() and any(output_root.iterdir()) and not resume:
            raise FileExistsError(f"Bounded PECT output already exists; pass --resume or choose a fresh root: {output_root}")

        from .pilot import run_bounded_pilot
        if heartbeat is not None:
            heartbeat.set_stage(
                "bounded_pilot" if is_pilot else "real_data_smoke",
                "running_bounded_training_and_prediction_chains",
            )
        device = str(config.data["training"]["device"])
        if getattr(args, "device", None) and str(args.device) != device:
            print(f"PECT device is pinned by config ({device}); CLI --device={args.device} is not applied.")
        runner_kwargs = dict(
            updates_per_phase=64 if is_pilot else 4,
            scope="PILOT" if is_pilot else "SMOKE",
            run_dense_prediction=is_pilot,
            run_smoke_integration=is_smoke,
            resume=resume,
        )
        report = run_bounded_pilot(config, root, inventory, roles, receipt, **runner_kwargs)

        report_path = output_root / ("pilot_report.json" if is_pilot else "smoke_report.json")
        print(f"PECT {report['scope']} status={report['status']}; states={report['training_final_states']}; updates={report['optimizer_updates']}")
        if is_pilot:
            print(f"Pilot report: {report_path}")
            return 0

        evidence_root = root / "smoke_evidence"
        evidence_root.mkdir(parents=True, exist_ok=True)
        atomic_json(evidence_root / "smoke_report.json", report)
        import hashlib
        atomic_json(evidence_root / "smoke_command.json", {
            "command": "python run_pipeline.py collect --spec <config> --root <campaign-root> --smoke",
            "requested_config_fingerprint": config.fingerprint(),
            "preflight_receipt": receipt,
            "report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        })
        artifact_index = []
        artifact_groups = (
            ("training_csv", "metrics_update.csv", None),
            ("prediction_manifests", "prediction_manifest.json", None),
            ("prediction_commit_markers", "prediction_commit.json", None),
            ("scores", "*_score.json", None),
            ("object_predictions", "objects.json", None),
            ("known_location_sizing_maps", "known_location_diameter_maps.npy", None),
            ("bundle_manifests", "manifest.json", "bundle"),
            ("bundle_sizing_references", "fixed_sizing_reference.json", "bundle"),
            ("bundle_feature_encoder_states", "sizing_feature_encoder_state.pt", "bundle"),
            ("fixed_sizing_references", "*.json", "sizing_references"),
            ("prediction_maps", "probabilities.npy", None),
        )
        for category, pattern, required_parent in artifact_groups:
            sources = sorted(output_root.rglob(pattern))
            for index, source in enumerate(sources):
                if required_parent and source.parent.name != required_parent:
                    continue
                relative = source.relative_to(output_root).as_posix()
                key = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:12]
                target = evidence_root / category / f"{index:03d}_{key}{source.suffix}"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                artifact_index.append({
                    "category": category, "source_relative_path": relative,
                    "evidence_file": str(target.relative_to(evidence_root).as_posix()),
                    "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                })
        atomic_json(evidence_root / "artifact_index.json", {"artifacts": artifact_index})
        smoke_path = output_root.resolve()
        expected_smoke_path = (root / "smoke").resolve()
        if smoke_path != expected_smoke_path or smoke_path.parent != root.resolve():
            raise RuntimeError(f"Refusing to remove unexpected smoke path: {smoke_path}")
        if smoke_path.exists():
            shutil.rmtree(smoke_path)
        if smoke_path.exists():
            raise RuntimeError(f"PECT smoke transient root could not be removed: {smoke_path}")
        _cleanup_smoke_cache(root)
        print(f"Smoke evidence: {evidence_root}; transient smoke root removed: {smoke_path}")
        return 0
    except Exception as exc:
        print(f"PECT collect failed: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1

def handle_status(args: Any) -> int:
    root = _resolve_root(getattr(args, "root", None))
    candidates = (
        root / "preflight_receipt.json", root / "staging_plan.json", root / "matrix_budget.json",
        root / "effective_plan.json", root / "main_progress.json", root / "training_receipt.json",
        root / "final_receipt.json", root / "pilot" / "pilot_report.json", root / "smoke" / "pilot_limits.json",
        root / "main" / "main_progress.json", root / "main" / "diagnostics" / "source_diagnostics_receipt.json",
        root / "main" / "report.json",
        root / "smoke_evidence" / "smoke_report.json", root / "reports" / "report.json",
    )
    found = False
    for path in candidates:
        if path.is_file():
            found = True
            with path.open("r", encoding="utf-8-sig") as stream:
                value = json.load(stream)
            if not isinstance(value, Mapping):
                print(json.dumps({"artifact": str(path), "status": "INVALID_NON_OBJECT"}, ensure_ascii=False))
                continue
            content = _compact_status_summary(path, value)
            print(json.dumps({"artifact": str(path), "summary": content}, indent=2, ensure_ascii=False))
    if not found:
        print(f"No pipeline plan or receipt found under {root}.")
        return 1
    return 0


def handle_report(args: Any) -> int:
    root = _resolve_root(getattr(args, "root", None))
    evidence_root = root / "smoke_evidence"
    smoke_path = evidence_root / "smoke_report.json"
    receipt_path = root / "final_receipt.json"
    preflight_path = root / "preflight_receipt.json"
    budget_path = root / "matrix_budget.json"
    main_report_path = root / "main" / "report.json"
    smoke = json.loads(smoke_path.read_text(encoding="utf-8")) if smoke_path.is_file() else None
    final_receipt = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.is_file() else None
    preflight = json.loads(preflight_path.read_text(encoding="utf-8")) if preflight_path.is_file() else None
    budget = json.loads(budget_path.read_text(encoding="utf-8")) if budget_path.is_file() else None
    main_report = json.loads(main_report_path.read_text(encoding="utf-8")) if main_report_path.is_file() else None
    if smoke is None and final_receipt is None and main_report is None:
        print(f"No completed PECT smoke evidence or main receipt exists under {root}.")
        return 1

    chains = list((smoke or {}).get("smoke_chains", []))
    report = {
        "schema_version": "4.0",
        "profile": "reuse_frozen_jepa_v4",
        "report_scope": "SMOKE_ONLY" if smoke is not None and final_receipt is None else "MAIN",
        "technical_status": (final_receipt or main_report or smoke or {}).get("status", "UNKNOWN"),
        "main_campaign_executed": bool((final_receipt or {}).get("main_campaign_executed", False)),
        "main_campaign_complete": (final_receipt or {}).get("status") == "COMPLETE",
        "requested_config_fingerprint": (final_receipt or main_report or smoke or preflight or {}).get("requested_config_fingerprint"),
        "source_identity": (final_receipt or main_report or smoke or preflight or {}).get("source_identity"),
        "git_commit": (final_receipt or smoke or preflight or {}).get("git_commit"),
        "pin_lock_fingerprint": (final_receipt or main_report or smoke or preflight or {}).get("pin_lock_fingerprint"),
        "preflight": preflight,
        "matrix_budget": budget,
        "main_summary": main_report,
        "smoke_summary": None,
        "claim_scope": "conditional_existing_dataset_da",
        "scientific_review_state": "NOT_ASSESSED_BY_IMPLEMENTATION_REPORT",
    }
    if smoke is not None:
        report["smoke_summary"] = {
            "status": smoke.get("status"), "training_final_states": smoke.get("training_final_states"),
            "optimizer_updates": smoke.get("optimizer_updates"), "target_scoring": smoke.get("target_scoring"),
            "chain_count": len(chains), "complete_scan_pixels": sorted({
                int(chain.get("complete_scan_pixels", 0)) for chain in chains
            }),
            "max_bundle_reload_probability_delta": max((
                float(chain.get("bundle_reload_max_abs_probability_delta", 0.0)) for chain in chains
            ), default=None),
            "chains": chains,
            "sizing_reference_ids": sorted({str(chain.get("sizing_reference_id")) for chain in chains
                                             if chain.get("sizing_reference_id")}),
            "sizing_chain_metrics": [{
                "family_id": chain.get("family_id"), "algorithm": chain.get("algorithm"),
                "sizing": chain.get("score_metrics", {}).get("sizing"),
                "known_location_sizing": chain.get("score_metrics", {}).get("known_location_sizing"),
            } for chain in chains],
            "max_sizing_reload_delta_mm": max((float(chain.get("sizing_reload_max_abs_delta_mm", 0.0))
                                                for chain in chains), default=None),
            "max_sizing_feature_reload_delta": max((float(chain.get("sizing_feature_reload_max_abs_delta", 0.0))
                                                     for chain in chains), default=None),
            "smoke_weights_reused_in_main": False,
        }
    output_arg = getattr(args, "output", None)
    output_path = Path(output_arg).expanduser().resolve() if output_arg else root / "reports"
    if output_path.suffix.casefold() == ".json":
        json_path = output_path
        report_dir = output_path.parent
    else:
        report_dir = output_path
        json_path = report_dir / "report.json"
    report_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(json_path, report)
    markdown_path = json_path.with_suffix(".md")
    lines = [
        "# PECT-JEPA campaign report", "",
        f"- Scope: `{report['report_scope']}`", f"- Technical status: `{report['technical_status']}`",
        f"- Main campaign executed: `{report['main_campaign_executed']}`",
        f"- Claim scope: `{report['claim_scope']}`", "",
    ]
    if smoke is not None:
        summary = report["smoke_summary"]
        lines.extend([
            "## Bounded smoke", "",
            f"- Final states: {summary['training_final_states']}/24",
            f"- Optimizer updates: {summary['optimizer_updates']}",
            f"- Complete prediction-score-bundle chains: {summary['chain_count']}/6",
            f"- Maximum bundle reload probability delta: {summary['max_bundle_reload_probability_delta']}",
            f"- Fixed sizing references: {len(summary['sizing_reference_ids'])}/3 families",
            f"- Maximum bundle sizing reload delta (mm): {summary['max_sizing_reload_delta_mm']}",
            f"- Maximum sizing feature reload delta: {summary['max_sizing_feature_reload_delta']}",
            "- Smoke scores are integration evidence, not main-campaign results.", "",
        ])
    if main_report is not None:
        lines.extend([
            "## Main campaign", "",
            f"- Technical status: {main_report.get('status')}",
            f"- Training states: {main_report.get('training_final_states')}/{main_report.get('expected_final_states')}",
            f"- Prediction cells: {main_report.get('prediction_cells')}/{main_report.get('expected_prediction_cells')}",
            f"- Scan predictions: {main_report.get('scan_predictions')}/{main_report.get('expected_scan_predictions')}",
            f"- Fixed sizing references: {main_report.get('fixed_sizing_references')}/{main_report.get('expected_fixed_sizing_references')}",
            f"- Source diagnostic spaces: {main_report.get('source_diagnostic_reference_spaces')}",
            "- Scientific review state: `REVIEW_REQUIRED`", "",
        ])
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"PECT report: {json_path}")
    print(f"Scope={report['report_scope']} status={report['technical_status']} main_campaign_executed={report['main_campaign_executed']}")
    return 0

