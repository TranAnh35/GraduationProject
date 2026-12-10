"""Resumable production training matrix for the frozen-JEPA PECT profile.

This module owns only source warm-up/source-only and target-adapt continuation
states. Calibration, locked prediction, scoring and portable bundle assembly
are separate downstream stages.
"""
from __future__ import annotations

from .progress import model_label, progress, set_context, set_work_progress, transfer_label

from .paths import validate_run_root

import hashlib
import json
from pathlib import Path
import re
import time
import traceback
from typing import Any, Dict, Mapping

import numpy as np
import torch

try:
    from ..models.legacy_inference import compute_module_state_sha256
    from ..pipeline.features import load_pinned_frozen_jepa, sha256_file
    from ..pipeline.runtime import ContextRuntime, resolve_arm_context, resolve_source_context
    from ..pipeline.providers import grid_epoch_update_count
    from ..pipeline.training import (
        branch_from_shared_warmup, make_model, model_from_payload, seed_everything, train_phase,
    )
    from .artifacts import atomic_json, project_root
except ImportError:
    from models.legacy_inference import compute_module_state_sha256
    from pipeline.features import load_pinned_frozen_jepa, sha256_file
    from pipeline.runtime import ContextRuntime, resolve_arm_context, resolve_source_context
    from pipeline.providers import grid_epoch_update_count
    from pipeline.training import branch_from_shared_warmup, make_model, model_from_payload, seed_everything, train_phase
    from pipeline.artifacts import atomic_json, project_root


def _slug(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    return f"{safe[:56]}_{hashlib.sha256(value.encode('utf-8')).hexdigest()[:8]}"


def _atomic_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = json.dumps(dict(value), sort_keys=True, ensure_ascii=False, default=str)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(record + "\n")
        stream.flush()


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _load_final_state(path: Path, family: str, algorithm: str, expected_identity: Mapping[str, Any]) -> tuple[torch.nn.Module, Dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"PECT completed phase has no immutable final state: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping) or payload.get("checkpoint_kind") != "v4_final_model_v1":
        raise ValueError(f"Unsupported PECT final state artifact: {path}")
    if payload.get("training_identity") != dict(expected_identity):
        raise ValueError(f"PECT completed state identity differs from the requested matrix cell: {path}")
    model = model_from_payload(family, algorithm, payload)
    actual_sha = compute_module_state_sha256(model)
    if actual_sha != payload.get("model_state_sha256"):
        raise ValueError(f"PECT final state tensor hash mismatch: {path}")
    return model, dict(payload)


def _expanded_training_identity(
    training_identity: Mapping[str, Any], phase: str, algorithm: str,
    update_count: int, config: Any,
) -> Dict[str, Any]:
    """Mirror the immutable identity assembled by train_phase."""
    training = config.data["training"]
    loss_monitor = training.get("early_stopping_monitor", "source_validation_ap") == "source_validation_loss"
    identity = {
        **dict(training_identity),
        "phase": phase,
        "algorithm": algorithm,
        "update_count": int(update_count),
        "learning_rate": float(training["warmup_lr"] if phase == "source_warmup"
                                else training["continuation_lr"]),
        "weight_decay": float(training["weight_decay"]),
        "grad_clip": float(training["grad_clip"]),
        "da_lambda": float(training["da_lambda"] if phase == "da_continuation" else 0.0),
        "stream_contract": "coordinate_trace_seed_v1",
        "selection_policy": ("source_selection_loss_v1" if loss_monitor else "source_selection_pr_auc_v1") if int(training["grid_stride"]) > 0 else "none",
        "early_stopping_patience": int(training["early_stopping_patience"]),
        "early_stopping_min_delta": float(training["early_stopping_min_delta"]),
        "epoch_count": (int(training["warmup_epochs"] if phase == "source_warmup" else training["continuation_epochs"])
                        if int(training["grid_stride"]) > 0 else None),
    }
    if phase != "source_warmup" and training.get("early_stopping_enabled", False):
        identity.update(early_stopping_enabled=True,
                        early_stopping_min_epochs=int(training.get("early_stopping_min_epochs", 0)))
    if loss_monitor:
        identity["early_stopping_monitor"] = "source_validation_loss"
    return identity


def _source_selection_validator(runtime: ContextRuntime, family: str, seed: int, device: str):
    """Fixed S-selection: macro-scan weighted CE, AP and ROC-AUC, never target labels."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    try:
        from .diagnostics import _scan_samples
    except ImportError:
        from pipeline.diagnostics import _scan_samples
    scan_ids = tuple(sorted(map(str, runtime.source_group.get("source_selection_files", ()))))
    features, labels, ledger = _scan_samples(
        runtime, family, "source_selection", scan_ids, int(seed), device=device,
        stage="source_validation", label_purpose="checkpoint_selection",
    )
    if not features.size or not labels.size:
        raise ValueError(f"Source-validation role has no usable samples for {runtime.source_group_id}/{family}.")
    slices = []
    cursor = 0
    for row in ledger:
        count = int(row.get("sampled_coordinates", 0))
        slices.append(slice(cursor, cursor + count))
        cursor += count
    if cursor != len(labels):
        raise AssertionError("Source-validation ledger does not cover its fixed feature set.")
    feature_tensor = torch.from_numpy(np.asarray(features, dtype=np.float32))
    labels_array = np.asarray(labels, dtype=np.int8)
    weights = torch.as_tensor(runtime.class_weights, dtype=torch.float32, device=device)
    if weights.shape != (2,) or not torch.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("Validation requires finite positive class weights fitted on source train.")
    sample_weights = weights.detach().cpu().numpy()[labels_array]

    def validate(model: torch.nn.Module, epoch: int, update: int) -> Dict[str, Any]:
        score_chunks, loss_chunks = [], []
        was_training = model.training
        model.eval()
        try:
            with torch.inference_mode():
                for start in progress(range(0, len(feature_tensor), 2048), desc="Source validation", unit="batch", leave=False):
                    x = feature_tensor[start:start + 2048].to(device=device, dtype=torch.float32)
                    y = torch.as_tensor(labels_array[start:start + 2048], dtype=torch.long, device=device)
                    logits = model(x)
                    if logits.shape != (len(y), 2) or not torch.isfinite(logits).all():
                        raise FloatingPointError("Source-validation logits must be finite binary class scores.")
                    losses = torch.nn.functional.cross_entropy(logits, y, weight=weights, reduction="none")
                    loss_chunks.append(losses.detach().cpu().numpy())
                    score_chunks.append((logits[:, 1] - logits[:, 0]).detach().cpu().numpy())
        finally:
            model.train(was_training)
        scores = np.concatenate(score_chunks)
        losses = np.concatenate(loss_chunks)
        per_scan, loss_values, ap_values, auc_values = [], [], [], []
        for scan_id, scan_slice in zip((str(row["scan_id"]) for row in ledger), slices):
            y_scan, score_scan = labels_array[scan_slice], scores[scan_slice]
            if not y_scan.size:
                continue
            loss = float(np.sum(losses[scan_slice], dtype=np.float64) / np.sum(sample_weights[scan_slice], dtype=np.float64))
            ap, auc = None, None
            if y_scan.size and np.unique(y_scan).size == 2:
                ap = float(average_precision_score(y_scan, score_scan))
                auc = float(roc_auc_score(y_scan, score_scan))
                ap_values.append(ap)
                auc_values.append(auc)
            loss_values.append(loss)
            per_scan.append({"scan_id": scan_id, "loss": loss, "ap": ap, "roc_auc": auc})
        if not loss_values or not np.isfinite(loss_values).all():
            raise ValueError("Source-validation weighted loss is empty or non-finite.")
        return {"loss": float(np.mean(loss_values)), "ap": float(np.mean(ap_values)) if ap_values else None,
                "roc_auc": float(np.mean(auc_values)) if auc_values else None,
                "loss_recipe": "source_fit_class_weighted_cross_entropy_macro_scan", "per_scan": per_scan}

    return validate


def _phase_identity(
    *, scope: str, config: Any, preflight: Mapping[str, Any], source_group_id: str,
    family: str, seed: int, runtime: ContextRuntime, algorithm: str,
    arm_id: str | None = None, extra: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    cohort = "restricted" if family == "jepa_restricted" else "full" if family == "jepa_full" else None
    result = {
        "scope": scope,
        "config_fingerprint": config.fingerprint(),
        "source_identity": preflight.get("source_identity"),
        "source_group_id": source_group_id,
        "arm_id": arm_id,
        "family_id": family,
        "algorithm": algorithm,
        "downstream_seed": int(seed),
        "jepa_sha256": runtime.frozen_models[cohort].checkpoint_sha256 if cohort else None,
        **runtime.role_fingerprints(),
        **dict(extra or {}),
    }
    return result


def _run_phase(
    *, root: Path, job_key: str, model: torch.nn.Module, source_batch: Any,
    target_batch: Any, phase: str, algorithm: str, update_count: int,
    training_identity: Mapping[str, Any], runtime: ContextRuntime,
    frozen_model: Any, config: Any, device: str, resume: bool,
    scope: str, context: Mapping[str, Any], completed_phase_count: int = 0,
    expected_phase_count: int = 0, validation_callback: Any = None,
) -> tuple[Path, Dict[str, Any]]:
    if getattr(model, "architecture", "legacy") != config.data.get("model_architecture", "legacy"):
        raise ValueError("Training model architecture differs from the requested campaign config.")
    job_root = root / "jobs" / _slug(job_key)
    receipt_path = job_root / "receipt.json"
    state_path = job_root / "final_model.pt"
    checkpoint_root = job_root / "checkpoints"
    identity_payload = dict(training_identity)
    expanded_identity = _expanded_training_identity(identity_payload, phase, algorithm, update_count, config)

    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("status") != "COMPLETE" or receipt.get("training_identity") != identity_payload:
            raise ValueError(f"PECT resume found a non-complete or mismatched job receipt: {receipt_path}")
        if receipt.get("final_state_sha256") != sha256_file(state_path):
            raise ValueError(f"PECT final-state artifact changed after COMPLETE receipt: {state_path}")
        restored, payload = _load_final_state(state_path, str(context["family_id"]), algorithm, expanded_identity)
        if payload.get("training_identity_sha256") != receipt.get("training_identity_sha256"):
            raise ValueError(f"PECT completion receipt identity hash differs from final state: {receipt_path}")
        summary = dict(receipt["summary"])
        summary["model_state_sha256"] = payload["model_state_sha256"]
        restored.cpu()
        del restored
        return state_path, summary

    if state_path.exists() or (checkpoint_root.exists() and any(checkpoint_root.iterdir())):
        if not resume:
            raise FileExistsError(f"PECT job artifacts exist without a matching completion receipt; use --resume or a fresh root: {job_root}")
    elif resume:
        # A new state is allowed under --resume only when the immutable phase identity has not been written.
        pass

    job_root.mkdir(parents=True, exist_ok=True)
    atomic_json(job_root / "job_state.json", {
        "status": "RUNNING", "job_key": job_key, "phase": phase,
        "training_identity": identity_payload, "started_unix": time.time(),
    })
    atomic_json(job_root / "progress.json", {
        "status": "RUNNING", "phase": phase, "job_key": job_key,
        "update": 0, "update_count": int(update_count), "heartbeat_unix": time.time(),
        "detail": "starting_training_phase",
    })
    def update_progress(row: Mapping[str, Any]) -> None:
        atomic_json(job_root / "progress.json", {
            **dict(row), "job_key": job_key, "scope": scope,
            "heartbeat_unix": time.time(), "detail": "training_update",
        })
        atomic_json(root / "main_progress.json", {
            "schema_version": "4.0", "scope": scope, "status": "RUNNING",
            "completed_phases": int(completed_phase_count),
            "expected_phases": int(expected_phase_count), "active_job": job_key,
            "active_phase": phase, "active_update": int(row.get("update", 0)),
            "active_update_count": int(row.get("update_count", update_count)),
            "heartbeat_unix": time.time(),
        })
    cohort = "restricted" if context.get("family_id") == "jepa_restricted" else "full" if context.get("family_id") == "jepa_full" else None
    try:
        summary = train_phase(
            model,
            source_batch=source_batch,
            phase=phase,
            algorithm=algorithm,
            update_count=int(update_count),
            training_identity=identity_payload,
            learning_rate=float(config.data["training"]["warmup_lr"] if phase == "source_warmup"
                                else config.data["training"]["continuation_lr"]),
            weight_decay=float(config.data["training"]["weight_decay"]),
            grad_clip=float(config.data["training"]["grad_clip"]),
            da_lambda=float(config.data["training"]["da_lambda"] if phase == "da_continuation" else 0.0),
            class_weights=runtime.class_weights,
            device=device,
            context={**dict(context), "job_key": job_key,
                     "source_role": "source_fit",
                     "target_role": "target_adapt" if target_batch is not None else ""},
            target_batch=target_batch,
            frozen_jepa=runtime.frozen_models[cohort].model if cohort else None,
            checkpoint_dir=checkpoint_root,
            checkpoint_interval=int(config.data["training"]["checkpoint_interval_updates"]),
            resume=bool(resume and any((checkpoint_root / name).is_file() for name in ("latest.pt", "previous.pt"))),
            final_state_path=state_path,
            progress_callback=update_progress,
            validation_callback=validation_callback,
            early_stopping_patience=int(config.data["training"]["early_stopping_patience"]),
            early_stopping_min_delta=float(config.data["training"]["early_stopping_min_delta"]),
            epoch_count=expanded_identity["epoch_count"],
            early_stopping_enabled=bool(phase != "source_warmup" and config.data["training"].get("early_stopping_enabled", False)),
            early_stopping_min_epochs=(int(config.data["training"].get("early_stopping_min_epochs", 0))
                                       if phase != "source_warmup" else 0),
            early_stopping_monitor=config.data["training"].get("early_stopping_monitor", "source_validation_ap"),
        )
        if summary.get("status") != "COMPLETE" or not state_path.is_file():
            raise RuntimeError(f"PECT phase did not commit a final model state: {job_key}")
        final_payload = torch.load(state_path, map_location="cpu", weights_only=False)
        if final_payload.get("training_identity") != expanded_identity:
            raise ValueError(f"PECT trainer committed an unexpected phase identity: {state_path}")
        receipt = {
            "schema_version": "4.0", "status": "COMPLETE", "job_key": job_key,
            "phase": phase, "algorithm": algorithm, "training_identity": identity_payload,
            "training_identity_sha256": summary["training_identity_sha256"],
            "final_state_path": str(state_path), "final_state_sha256": sha256_file(state_path),
            "model_state_sha256": summary["model_state_sha256"],
            "source_only_twin_job_key": context.get("source_only_twin_job_key"),
            "source_only_twin_state_sha256": context.get("source_only_twin_state_sha256"),
            "summary": summary, "completed_unix": time.time(),
        }
        atomic_json(receipt_path, receipt)
        atomic_json(job_root / "job_state.json", {
            "status": "COMPLETE", "job_key": job_key, "phase": phase,
            "training_identity_sha256": summary["training_identity_sha256"],
            "final_state_sha256": receipt["final_state_sha256"], "completed_unix": time.time(),
        })
        atomic_json(job_root / "progress.json", {
            "status": "COMPLETE", "phase": phase, "job_key": job_key,
            "update": int(summary.get("updates", update_count)), "update_count": int(update_count),
            "epochs_completed": summary.get("epochs_completed"), "configured_epochs": summary.get("configured_epochs"),
            "early_stopped": summary.get("early_stopped", False), "stopping_reason": summary.get("stopping_reason"),
            "heartbeat_unix": time.time(), "detail": "final_state_committed",
        })
        _atomic_jsonl(root / "events.jsonl", {"event": "job_complete", "job_key": job_key,
                                               "phase": phase, "receipt": str(receipt_path)})
        return state_path, summary
    except BaseException as exc:
        failed = {
            "schema_version": "4.0", "status": "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
            "job_key": job_key, "phase": phase, "training_identity": identity_payload,
            "exception_type": type(exc).__name__, "exception": str(exc),
            "traceback": traceback.format_exc(), "job_root": str(job_root), "failed_unix": time.time(),
        }
        atomic_json(job_root / "failure.json", failed)
        atomic_json(job_root / "job_state.json", failed)
        atomic_json(job_root / "progress.json", {
            "status": failed["status"], "phase": phase, "job_key": job_key,
            "heartbeat_unix": time.time(), "detail": str(exc),
        })
        _atomic_jsonl(root / "events.jsonl", {"event": "job_failed", "job_key": job_key,
                                               "phase": phase, "exception": str(exc)})
        raise
    finally:
        model.cpu()


def run_main_training(
    config: Any,
    root: str | Path,
    inventory: Mapping[str, Any],
    roles: Mapping[str, Any],
    preflight_receipt: Mapping[str, Any],
    *,
    resume: bool = False,
) -> Dict[str, Any]:
    """Execute the 90 shared warm-ups, 90 source twins, and 675 DA final states."""
    if preflight_receipt.get("status") != "PASS" or preflight_receipt.get("requested_config_fingerprint") != config.fingerprint():
        raise ValueError("PECT main training requires a successful preflight bound to the exact requested config.")
    campaign = Path(root).resolve()
    project = project_root().resolve()
    validate_run_root(campaign)
    effective_plan_path = campaign / "effective_plan.json"
    pilot_path = campaign / "pilot" / "pilot_report.json"
    if not effective_plan_path.is_file() or not pilot_path.is_file():
        raise FileNotFoundError("PECT main training requires a committed production pilot and effective-plan lock.")
    effective_plan = json.loads(effective_plan_path.read_text(encoding="utf-8"))
    pilot_report = json.loads(pilot_path.read_text(encoding="utf-8"))
    lock_identity = effective_plan.get("lock_identity", {})
    if (effective_plan.get("plan_type") != "EFFECTIVE" or effective_plan.get("locked") is not True
            or lock_identity.get("requested_config_fingerprint") != config.fingerprint()
            or lock_identity.get("source_identity") != preflight_receipt.get("source_identity")
            or lock_identity.get("pin_lock_fingerprint") != preflight_receipt.get("pin_lock_fingerprint")
            or lock_identity.get("role_fingerprint") != preflight_receipt.get("role_fingerprint")
            or lock_identity.get("pilot_report_sha256") != _canonical_hash(pilot_report)
            or pilot_report.get("scope") != "PILOT" or pilot_report.get("status") != "PASS"
            or pilot_report.get("target_scoring") is not False):
        raise ValueError("PECT main training rejected a missing, stale, or mismatched pilot/effective-plan lock.")
    device = str(config.data["training"]["device"])
    required_cohorts = sorted({"restricted" if family == "jepa_restricted" else "full"
                               for family in config.data["families"] if family != "direct"})
    frozen_models = {
        cohort: load_pinned_frozen_jepa(config, cohort, project_root=project,
                                        campaign_root=campaign, device=device)
        for cohort in progress(required_cohorts, desc="Load JEPA checkpoints", unit="checkpoint", leave=False)
    }
    source_groups = list(roles["source_groups"])
    arms = list(roles["arms"])
    if not source_groups or not arms:
        raise ValueError("PECT core training requires at least one source group and one transfer arm.")
    group_by_id = {str(group["source_group_id"]): group for group in source_groups}
    source_states: Dict[tuple[str, str, int], tuple[Path, Dict[str, Any]]] = {}
    warmup_states: Dict[tuple[str, str, int], tuple[Path, Dict[str, Any]]] = {}
    phase_summaries: list[Dict[str, Any]] = []
    started = time.monotonic()
    selected_families = tuple(config.data["families"])
    selected_algorithms = tuple(config.data["algorithms"])
    da_algorithms = tuple(value for value in selected_algorithms if value != "source_only")
    seeds = tuple(map(int, config.data["downstream_seeds"]))
    total_phases = (len(source_groups) * len(selected_families) * len(seeds) * 2
                    + len(arms) * len(selected_families) * len(seeds) * len(da_algorithms))
    completed_phases = 0

    def save_matrix_progress(detail: str) -> None:
        set_work_progress(completed_phases, total_phases, "Training jobs")
        atomic_json(campaign / "main_progress.json", {
            "schema_version": "4.0", "scope": "MAIN", "status": "RUNNING",
            "completed_phases": completed_phases, "expected_phases": total_phases,
            "elapsed_seconds": time.monotonic() - started, "detail": detail,
            "heartbeat_unix": time.time(),
        })

    # Source jobs are resolved from source_group_id alone and run once for all downstream arms.
    set_work_progress(0, total_phases, "Training jobs")
    for source_group in progress(source_groups, desc="Source groups", unit="group"):
        group_id = str(source_group["source_group_id"])
        grid_stride = int(config.data["training"]["grid_stride"])
        source_scan_count = len(source_group["source_fit_files"])
        warmup_update_budget = (grid_epoch_update_count(
            source_scan_count, grid_stride, int(config.data["training"]["source_batch_size"]),
            int(config.data["training"]["warmup_epochs"])) if grid_stride else
            int(config.data["training"]["warmup_updates"]))
        continuation_update_budget = (grid_epoch_update_count(
            source_scan_count, grid_stride, int(config.data["training"]["source_batch_size"]),
            int(config.data["training"]["continuation_epochs"])) if grid_stride else
            int(config.data["training"]["continuation_updates"]))
        runtime = ContextRuntime(
            config, inventory, source_group, None,
            project_root=project, campaign_root=campaign, device=device, frozen_models=frozen_models,
        )
        for family in selected_families:
            cohort = "restricted" if family == "jepa_restricted" else "full" if family == "jepa_full" else None
            for seed_value in config.data["downstream_seeds"]:
                seed = int(seed_value)
                set_context(Model=model_label(family, "source_only", seed), Source=transfer_label(group_id), File="", Transfer="",
                            JEPA="" if cohort is None else str(config.data["pretrained_models"][cohort]["candidate_id"]).split("_")[0] + " (frozen)")
                validation_callback = (_source_selection_validator(runtime, family, seed, device)
                                       if grid_stride > 0 else None)
                context = {"family_id": family, "cohort": cohort or "direct",
                           "source_group_id": group_id, "downstream_seed": seed}
                job_stub = f"source_groups/{_slug(group_id)}/{family}/seed{seed}"
                warmup_identity = _phase_identity(
                    scope="MAIN", config=config, preflight=preflight_receipt,
                    source_group_id=group_id, family=family, seed=seed,
                    runtime=runtime, algorithm="source_only", extra={"phase_contract": "source_warmup"},
                )
                seed_family = "matched_mlp" if config.data.get("model_architecture") == "matched_mlp" else family
                init_seed = int.from_bytes(hashlib.sha256(f"{group_id}|{seed_family}|{seed}|warmup".encode()).digest()[:8], "big")
                seed_everything(init_seed)
                warmup_model = make_model(family, "source_only", architecture=config.data.get("model_architecture", "legacy"))
                source_factory = runtime.batch_factory(
                    family, "source_fit", "source_warmup", seed, "source_warmup",
                    int(config.data["training"]["source_batch_size"]),
                    grid_stride=int(config.data["training"]["grid_stride"]),
                )
                warmup_path, warmup_summary = _run_phase(
                    root=campaign, job_key=f"{job_stub}/source_warmup", model=warmup_model,
                    source_batch=source_factory, target_batch=None, phase="source_warmup",
                    algorithm="source_only", update_count=warmup_update_budget,
                    training_identity=warmup_identity, runtime=runtime, frozen_model=None,
                    config=config, device=device, resume=resume, scope="MAIN", context=context,
                    completed_phase_count=completed_phases,
                    expected_phase_count=total_phases, validation_callback=validation_callback,
                )
                warmup_states[(group_id, family, seed)] = (warmup_path, warmup_summary)
                completed_phases += 1
                phase_summaries.append({"job_key": f"{job_stub}/source_warmup", "summary": warmup_summary})
                save_matrix_progress(f"complete source warm-up {group_id}/{family}/seed{seed}")
                runtime.release_memory_cache()

                warmup_payload = torch.load(warmup_path, map_location="cpu", weights_only=False)
                source_model = model_from_payload(family, "source_only", warmup_payload)
                source_identity = _phase_identity(
                    scope="MAIN", config=config, preflight=preflight_receipt,
                    source_group_id=group_id, family=family, seed=seed,
                    runtime=runtime, algorithm="source_only",
                    extra={"phase_contract": "source_only_continuation",
                           "warmup_state_sha256": warmup_payload["model_state_sha256"]},
                )
                source_factory = runtime.batch_factory(
                    family, "source_fit", "source_continuation", seed, "source_continuation",
                    int(config.data["training"]["source_batch_size"]),
                    grid_stride=int(config.data["training"]["grid_stride"]),
                )
                source_path, source_summary = _run_phase(
                    root=campaign, job_key=f"{job_stub}/source_only_continuation", model=source_model,
                    source_batch=source_factory, target_batch=None, phase="source_only_continuation",
                    algorithm="source_only", update_count=continuation_update_budget,
                    training_identity=source_identity, runtime=runtime, frozen_model=None,
                    config=config, device=device, resume=resume, scope="MAIN", context=context,
                    completed_phase_count=completed_phases,
                    expected_phase_count=total_phases, validation_callback=validation_callback,
                )
                source_states[(group_id, family, seed)] = (source_path, source_summary)
                completed_phases += 1
                phase_summaries.append({"job_key": f"{job_stub}/source_only_continuation", "summary": source_summary})
                save_matrix_progress(f"complete source-only twin {group_id}/{family}/seed{seed}")
                runtime.release_memory_cache()
        runtime.release_memory_cache()
        del runtime

    # Each DA branch clones the same warm-up; the source-only final is its paired twin.
    for arm_record in progress(arms, desc="UDA arms", unit="arm"):
        group, arm = resolve_arm_context(arms, source_groups, str(arm_record["arm_id"]))
        group_id, arm_id = str(group["source_group_id"]), str(arm["arm_id"])
        runtime = ContextRuntime(
            config, inventory, group, arm,
            project_root=project, campaign_root=campaign, device=device, frozen_models=frozen_models,
        )
        for family in selected_families:
            cohort = "restricted" if family == "jepa_restricted" else "full" if family == "jepa_full" else None
            for seed_value in config.data["downstream_seeds"]:
                seed = int(seed_value)
                validation_callback = (_source_selection_validator(runtime, family, seed, device)
                                       if grid_stride > 0 else None)
                warmup_path, warmup_summary = warmup_states[(group_id, family, seed)]
                warmup_payload = torch.load(warmup_path, map_location="cpu", weights_only=False)
                source_twin_path, source_twin_summary = source_states[(group_id, family, seed)]
                source_factory = runtime.batch_factory(
                    family, "source_fit", "source_continuation", seed, "source_continuation",
                    int(config.data["training"]["source_batch_size"]),
                    grid_stride=int(config.data["training"]["grid_stride"]),
                )
                target_factory = runtime.batch_factory(
                    family, "target_adapt", "da_continuation", seed, "target_adapt",
                    int(config.data["training"]["target_batch_size"]),
                    grid_stride=int(config.data["training"]["grid_stride"]),
                )
                continuation_update_budget = (grid_epoch_update_count(
                    len(group["source_fit_files"]), grid_stride,
                    int(config.data["training"]["source_batch_size"]),
                    int(config.data["training"]["continuation_epochs"])) if grid_stride else
                    int(config.data["training"]["continuation_updates"]))
                for algorithm in da_algorithms:
                    set_context(Model=model_label(family, algorithm, seed), Transfer=transfer_label(arm_id), File="", Source="",
                                JEPA="" if cohort is None else str(config.data["pretrained_models"][cohort]["candidate_id"]).split("_")[0] + " (frozen)")
                    seed_family = "matched_mlp" if config.data.get("model_architecture") == "matched_mlp" else family
                    branch_seed = int.from_bytes(hashlib.sha256(
                        f"{group_id}|{arm_id}|{seed_family}|{algorithm}|{seed}|domain_head".encode()
                    ).digest()[:8], "big")
                    warmup_model = model_from_payload(family, "source_only", warmup_payload)
                    model = branch_from_shared_warmup(
                        warmup_model, family, algorithm, branch_seed=branch_seed, device=device,
                    )
                    warmup_model.cpu()
                    del warmup_model
                    identity = _phase_identity(
                        scope="MAIN", config=config, preflight=preflight_receipt,
                        source_group_id=group_id, family=family, seed=seed,
                        runtime=runtime, algorithm=algorithm, arm_id=arm_id,
                        extra={
                            "phase_contract": "da_continuation",
                            "warmup_state_sha256": warmup_payload["model_state_sha256"],
                            "source_only_twin_state_sha256": source_twin_summary["model_state_sha256"],
                            "target_adapt_fingerprint": arm["raw_and_transform_fingerprints"]["target"],
                            "branch_seed": branch_seed,
                        },
                    )
                    job_key = f"jobs/{_slug(arm_id)}/{family}/seed{seed}/{algorithm}"
                    context = {"family_id": family, "cohort": cohort or "direct",
                               "source_group_id": group_id, "arm_id": arm_id,
                               "downstream_seed": seed, "algorithm": algorithm,
                               "source_only_twin_job_key": f"source_groups/{_slug(group_id)}/{family}/seed{seed}/source_only_continuation",
                               "source_only_twin_state_sha256": source_twin_summary["model_state_sha256"]}
                    state_path, summary = _run_phase(
                        root=campaign, job_key=job_key, model=model,
                        source_batch=source_factory, target_batch=target_factory,
                        phase="da_continuation", algorithm=algorithm,
                        update_count=continuation_update_budget,
                        training_identity=identity, runtime=runtime, frozen_model=None,
                        config=config, device=device, resume=resume, scope="MAIN", context=context,
                        completed_phase_count=completed_phases,
                        expected_phase_count=total_phases, validation_callback=validation_callback,
                    )
                    completed_phases += 1
                    phase_summaries.append({"job_key": job_key, "summary": summary,
                                            "source_only_twin_state_sha256": source_twin_summary["model_state_sha256"]})
                    save_matrix_progress(f"complete DA state {arm_id}/{family}/{algorithm}/seed{seed}")
                    runtime.release_memory_cache()
        runtime.release_memory_cache()
        del runtime

    if completed_phases != total_phases:
        raise AssertionError(f"PECT main training phase count={completed_phases}, expected {total_phases}.")
    receipt = {
        "schema_version": "4.0", "scope": "MAIN", "status": "TRAINING_COMPLETE",
        "requested_config_fingerprint": config.fingerprint(),
        "source_identity": preflight_receipt.get("source_identity"),
        "pin_lock_fingerprint": preflight_receipt.get("pin_lock_fingerprint"),
        "source_warmup_states": len(warmup_states), "source_only_final_states": len(source_states),
        "da_final_states": completed_phases - len(warmup_states) - len(source_states),
        "completed_training_phases": completed_phases,
        "expected_training_phases": total_phases,
        "completed_optimizer_updates": sum(int(item.get("summary", {}).get("updates", 0))
                                            for item in phase_summaries),
        "model_evaluation_complete": False,
        "main_campaign_claim": "TRAINING_ONLY_PENDING_CALIBRATION_PREDICTION_SCORING_REPORT",
        "elapsed_seconds": time.monotonic() - started,
        "phase_summaries": phase_summaries,
    }
    atomic_json(campaign / "training_receipt.json", receipt)
    atomic_json(campaign / "main_progress.json", {
        "schema_version": "4.0", "scope": "MAIN", "status": "TRAINING_COMPLETE",
        "completed_phases": completed_phases, "expected_phases": total_phases,
        "heartbeat_unix": time.time(), "detail": "training matrix committed",
    })
    for frozen in frozen_models.values():
        frozen.assert_frozen("main_v4_training_complete")
    return receipt


__all__ = ["run_main_training"]
