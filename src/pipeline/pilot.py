"""Bounded production-path PECT training pilot and prediction benchmark."""
from __future__ import annotations

from .paths import validate_run_root
from .progress import file_label, model_label, progress, readable, set_context, set_work_progress, transfer_label

import hashlib
import json
import os
from pathlib import Path
import re
import time
import ctypes
from ctypes import wintypes
from dataclasses import asdict
from typing import Any, Callable, Dict, Mapping

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

try:
    from ..pipeline.providers import CoordinateBatchProvider, CoordinateTrace, derive_rng_seed, grid_epoch_update_count, grid_schedule_sample_count, normalize_with_source_reference, validate_stage_access
    from ..pipeline.features import FrozenFeatureMapExtractor, load_pinned_frozen_jepa, sha256_file
    from ..pipeline.runtime import ContextRuntime
    from ..pipeline.training import branch_from_shared_warmup, make_model, model_from_payload, seed_everything, train_phase, _atomic_torch_save
    from ..pipeline.tta import prepare_entropy_tta, reset_entropy_tta, entropy_update
    from ..data.preprocessing import load_canonical_cscan_from_tdms
    from ..pipeline.deployment.bundle import export_bundle, load_bundle, load_sizing_feature_encoder
    from ..evaluation.metrics import compute_otsu_threshold, extract_candidates_from_scores
    from ..evaluation.score import score_prediction
    from ..pipeline.sizing import (
        FixedSizingReference, corrosion_objects_from_config, fit_fixed_sizing_reference,
    )
    from ..models.legacy_inference import compute_module_state_sha256
    from .artifacts import atomic_json, project_root
except ImportError:
    from pipeline.providers import CoordinateBatchProvider, CoordinateTrace, derive_rng_seed, grid_epoch_update_count, grid_schedule_sample_count, normalize_with_source_reference, validate_stage_access
    from pipeline.features import FrozenFeatureMapExtractor, load_pinned_frozen_jepa, sha256_file
    from pipeline.runtime import ContextRuntime
    from pipeline.training import branch_from_shared_warmup, make_model, model_from_payload, seed_everything, train_phase, _atomic_torch_save
    from pipeline.tta import prepare_entropy_tta, reset_entropy_tta, entropy_update
    from data.preprocessing import load_canonical_cscan_from_tdms
    from pipeline.deployment.bundle import export_bundle, load_bundle, load_sizing_feature_encoder
    from evaluation.metrics import compute_otsu_threshold, extract_candidates_from_scores
    from evaluation.score import score_prediction
    from pipeline.sizing import (
        FixedSizingReference, corrosion_objects_from_config, fit_fixed_sizing_reference,
    )
    from models.legacy_inference import compute_module_state_sha256
    from pipeline.artifacts import atomic_json, project_root


PILOT_ARM_IDS = ("sensor:Hall_Pot_Core->TMR", "compound:SWL")


def _select_pilot_arms(roles: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Pick at most one stable representative arm for each configured study."""
    by_id = {str(arm["arm_id"]): arm for arm in roles.get("arms", ())}
    selected = [by_id[arm_id] for arm_id in PILOT_ARM_IDS if arm_id in by_id]
    selected_studies = {str(arm["study_id"]) for arm in selected}
    for study in sorted({str(arm["study_id"]) for arm in roles.get("arms", ())} - selected_studies):
        candidates = [arm for arm in roles["arms"] if str(arm["study_id"]) == study]
        if candidates:
            selected.append(sorted(candidates, key=lambda arm: str(arm["arm_id"]))[0])
    if not selected:
        raise ValueError("PECT bounded execution has no transfer arms for the configured studies.")
    return selected


def _pilot_phase_update_counts(selected_arms: list[Mapping[str, Any]],
                               group_by_id: Mapping[str, Mapping[str, Any]],
                               training: Mapping[str, Any], *, grid_stride: int,
                               fallback_updates: int) -> dict[str, dict[str, int]]:
    """Resolve per-context phase budgets from exact grid epochs, or the short resource probe."""
    result: dict[str, dict[str, int]] = {}
    for arm in selected_arms:
        arm_id = str(arm["arm_id"])
        group = group_by_id[str(arm["source_group_id"])]
        if grid_stride > 0:
            result[arm_id] = {
                "source_warmup": grid_epoch_update_count(len(group["source_fit_files"]), grid_stride,
                    int(training["source_batch_size"]), int(training["warmup_epochs"])),
                "source_only_continuation": grid_epoch_update_count(len(group["source_fit_files"]), grid_stride,
                    int(training["source_batch_size"]), int(training["continuation_epochs"])),
                "da_continuation": grid_epoch_update_count(len(group["source_fit_files"]), grid_stride,
                    int(training["source_batch_size"]), int(training["continuation_epochs"])),
            }
        else:
            result[arm_id] = {phase: int(fallback_updates) for phase in
                ("source_warmup", "source_only_continuation", "da_continuation")}
    return result


def _slug(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.-")
    return f"{safe[:56]}_{hashlib.sha256(value.encode()).hexdigest()[:8]}"


def _directory_size(path: Path, *, exclude_names: tuple[str, ...] = ()) -> int:
    excluded = set(exclude_names)
    return sum(item.stat().st_size for item in path.rglob("*")
               if item.is_file() and item.name not in excluded) if path.exists() else 0


def _peak_process_working_set_bytes() -> int | None:
    """Return the Windows process peak working set, or None when unavailable."""
    if os.name != "nt":
        return None

    class _ProcessMemoryCountersEx(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    try:
        counters = _ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb,
        )
        value = int(counters.PeakWorkingSetSize) if ok else 0
        return value if value > 0 else None
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _pilot_resource_worksheet(
    *, runs: list[Dict[str, Any]], matrix_budget: Mapping[str, Any],
    source_batch_size: int, target_batch_size: int,
    main_warmup_updates: int, main_continuation_updates: int,
    cache_bytes: int, pilot_output_bytes: int,
    peak_gpu_memory_bytes: int | None, peak_cpu_memory_bytes: int | None,
    prediction: Mapping[str, Any] | None,
    phase_update_totals: Mapping[str, int] | None = None,
) -> Dict[str, Any]:
    """Summarize measured pilot work and count-based main projections without filling unknowns with zero."""
    phase_names = ("source_warmup", "source_only_continuation", "da_continuation")
    phase_measurements: Dict[str, Dict[str, Any]] = {}
    family_sampling: Dict[str, Dict[str, float]] = {}
    total_coordinate_views = 0
    total_direct_probe_patches = 0
    total_latent_feature_rows = 0
    for phase in phase_names:
        rows = [row for row in runs if row.get("phase") == phase]
        updates = sum(int(row.get("updates", 0)) for row in rows)
        elapsed = sum(float(row.get("wall_seconds", 0.0)) for row in rows)
        source_views = sum(int(row.get("source_samples_seen", int(row.get("updates", 0)) * int(source_batch_size))) for row in rows)
        target_views = sum(int(row.get("target_samples_seen", int(row.get("updates", 0)) * int(target_batch_size))) for row in rows) if phase == "da_continuation" else 0
        coordinate_views = source_views + target_views
        direct_rows = [row for row in rows if row.get("family_id") == "direct"]
        latent_rows = [row for row in rows if row.get("family_id") in {"jepa_restricted", "jepa_full"}]
        def views(items):
            return sum(int(row.get("source_samples_seen", int(row.get("updates", 0)) * int(source_batch_size)))
                       + (int(row.get("target_samples_seen", int(row.get("updates", 0)) * int(target_batch_size))) if phase == "da_continuation" else 0)
                       for row in items)
        direct_views, latent_views = views(direct_rows), views(latent_rows)
        direct_patches = direct_views * 25
        total_coordinate_views += coordinate_views
        total_direct_probe_patches += direct_patches
        total_latent_feature_rows += latent_views
        for family in dict.fromkeys(str(row.get("family_id")) for row in runs):
            family_rows = [row for row in rows if row.get("family_id") == family]
            family_views = views(family_rows)
            item = family_sampling.setdefault(family, {"coordinate_views": 0, "raw_probe_patches": 0, "latent_feature_rows": 0})
            item["coordinate_views"] += family_views
            if family == "direct":
                item["raw_probe_patches"] += family_views * 25
            else:
                item["latent_feature_rows"] += family_views
        phase_measurements[phase] = {
            "pilot_jobs": len(rows), "pilot_updates": updates,
            "measured_seconds": elapsed if rows else "UNKNOWN",
            "seconds_per_update": elapsed / updates if updates else "UNKNOWN",
            "source_coordinate_samples": source_views,
            "target_coordinate_samples": target_views,
            "coordinate_views": coordinate_views,
            "coordinate_views_per_second": coordinate_views / elapsed if elapsed > 0 else "UNKNOWN",
            "direct_raw_probe_patches": direct_patches,
            "latent_feature_rows": latent_views,
        }

    projected_jobs = {
        "source_warmup": int(matrix_budget.get("source_warmup_jobs", 0)),
        "source_only_continuation": int(matrix_budget.get("source_only_continuation_jobs", 0)),
        "da_continuation": int(matrix_budget.get("da_continuation_jobs", 0)),
    }
    projected_updates_per_job = {
        "source_warmup": int(main_warmup_updates),
        "source_only_continuation": int(main_continuation_updates),
        "da_continuation": int(main_continuation_updates),
    }
    projection_rows = []
    projected_training_seconds = 0.0
    projection_complete = True
    for phase in phase_names:
        measured_rate = phase_measurements[phase]["seconds_per_update"]
        planned_updates = (int(phase_update_totals[phase]) if phase_update_totals is not None
                           else projected_jobs[phase] * projected_updates_per_job[phase])
        if isinstance(measured_rate, (int, float)) and projected_jobs[phase] >= 0:
            projected_seconds: float | str = float(measured_rate) * planned_updates
            projected_training_seconds += projected_seconds
        else:
            projected_seconds = "UNKNOWN"
            projection_complete = False
        projection_rows.append({
            "phase": phase, "main_jobs": projected_jobs[phase],
            "updates_per_job": (planned_updates / projected_jobs[phase] if projected_jobs[phase] else 0),
            "projected_updates": planned_updates,
            "pilot_seconds_per_update": measured_rate,
            "projected_seconds": projected_seconds,
        })

    scan_predictions = matrix_budget.get("scan_predictions")
    prediction_seconds_per_scan = prediction.get("scan_prediction_seconds") if prediction else None
    projected_prediction_seconds: float | str = "UNKNOWN"
    if (isinstance(scan_predictions, int) and isinstance(prediction_seconds_per_scan, (int, float))
            and float(prediction_seconds_per_scan) > 0):
        projected_prediction_seconds = float(scan_predictions) * float(prediction_seconds_per_scan)
    sizing_cv = {
        "status": "NOT_RUN", "seconds": "UNKNOWN",
        "reason": "The bounded production pilot does not run sizing cross-validation.",
    }
    peak_gpu = int(peak_gpu_memory_bytes) if peak_gpu_memory_bytes and peak_gpu_memory_bytes > 0 else "UNKNOWN"
    peak_cpu = int(peak_cpu_memory_bytes) if peak_cpu_memory_bytes and peak_cpu_memory_bytes > 0 else "UNKNOWN"
    return {
        "schema_version": "4.0",
        "sampling_throughput": {
            "source_batch_size": int(source_batch_size), "target_batch_size": int(target_batch_size),
            "pilot_coordinate_views": total_coordinate_views,
            "coordinate_views_per_second": total_coordinate_views / sum(
                float(row["wall_seconds"]) for row in runs if row.get("phase") in phase_names
            ) if sum(float(row["wall_seconds"]) for row in runs if row.get("phase") in phase_names) > 0 else "UNKNOWN",
            "raw_direct_probe_patches": total_direct_probe_patches,
            "raw_direct_probe_patches_per_second": total_direct_probe_patches / sum(
                float(row["wall_seconds"]) for row in runs if row.get("phase") in phase_names
            ) if sum(float(row["wall_seconds"]) for row in runs if row.get("phase") in phase_names) > 0 else "UNKNOWN",
            "latent_feature_rows": total_latent_feature_rows,
            "family_breakdown": family_sampling,
            "counting_rule": "One coordinate is one sample; direct raw input contributes 25 probe patches per coordinate, frozen JEPA input contributes one latent feature row.",
        },
        "phase_measurements": phase_measurements,
        "source_head": {
            "status": "MEASURED",
            "measured_seconds": sum(float(phase_measurements[name]["measured_seconds"])
                                     for name in ("source_warmup", "source_only_continuation")),
            "warmup_and_source_only_continuation_seconds": sum(float(phase_measurements[name]["measured_seconds"])
                                                               for name in ("source_warmup", "source_only_continuation")),
        },
        "sizing_cv": sizing_cv,
        "memory": {
            "peak_gpu_allocated_bytes": peak_gpu,
            "peak_cpu_process_working_set_bytes": peak_cpu,
            "peak_cpu_measurement": "Windows process PeakWorkingSetSize" if peak_cpu != "UNKNOWN" else "UNKNOWN",
        },
        "disk": {
            "pilot_output_bytes_before_report": int(pilot_output_bytes),
            "campaign_cache_bytes": int(cache_bytes),
            "estimated_main_disk_bytes": "UNKNOWN",
            "estimated_main_disk_reason": "Production-sized checkpoint, prediction, and bundle storage was not measured by the bounded pilot.",
        },
        "walltime_projection": {
            "training_by_phase": projection_rows,
            "projected_main_train_seconds": projected_training_seconds if projection_complete else "UNKNOWN",
            "projected_main_train_hours": projected_training_seconds / 3600 if projection_complete else "UNKNOWN",
            "prediction_scan_count": int(scan_predictions) if isinstance(scan_predictions, int) else "UNKNOWN",
            "pilot_seconds_per_full_scan": prediction_seconds_per_scan if prediction_seconds_per_scan is not None else "UNKNOWN",
            "projected_prediction_seconds": projected_prediction_seconds,
            "projected_campaign_hours": "UNKNOWN",
            "projected_campaign_unknown_components": [
                "source feature extraction and diagnostics", "sizing cross-validation",
                "calibration, scoring, bundle assembly, and reporting",
            ],
            "reason": "A complete campaign estimate is unavailable while required phases above remain unmeasured.",
        },
    }


def _save_prob_map(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    with temp.open("wb") as stream:
        np.save(stream, np.asarray(values, dtype=np.float32), allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def _scan_ids_for_role(runtime: ContextRuntime, role: str) -> tuple[str, ...]:
    if role == "source_calibration":
        ids = tuple(sorted(map(str, runtime.source_group.get("source_calibration_files", ()))))
    elif role == "target_query":
        ids = tuple(sorted(map(str, runtime.arm.get("target_query_files", ()))))
    elif role == "target_eval":
        ids = tuple(sorted(map(str, runtime.arm.get("target_eval_files", ()))))
    else:
        raise ValueError(f"Unsupported locked inference role: {role}.")
    if not ids:
        raise ValueError(f"PECT inference role {role} is empty.")
    return ids


def _persist_online_batch_prediction(
    probability_map: np.memmap, stage_path: Path, journal_path: Path,
    *, batch_index: int, start: int, end: int, rows: np.ndarray, cols: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    """Persist this batch's pre-update predictions and journal before online learning."""
    values = np.ascontiguousarray(probabilities, dtype=np.float32)
    probability_map[rows[start:end], cols[start:end]] = values
    probability_map.flush()
    with stage_path.open("rb+") as staged:
        os.fsync(staged.fileno())
    record = {
        "batch": int(batch_index), "coordinate_start": int(start), "coordinate_end": int(end),
        "prediction_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        "prediction_persisted_before_update": True,
    }
    with journal_path.open("a", encoding="utf-8", newline="\n") as journal:
        journal.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        journal.flush()
        os.fsync(journal.fileno())


def _predict_complete_scan(
    *,
    runtime: ContextRuntime,
    family: str,
    role: str,
    scan_id: str,
    model: torch.nn.Module,
    uncached_input: bool = False,
    feature_encoder_override: Any = None,
    batch_size: int = 512,
    downstream_seed: int = 42,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    heartbeat_seconds: float = 15.0,
    tta_mode: str | None = None,
    tta_learning_rate: float | None = None,
    tta_updates: int = 0,
    episodic_reset: bool = True,
    tta_initial_state: Mapping[str, torch.Tensor] | None = None,
    online_prediction_dir: str | Path | None = None,
    tta_state_path: str | Path | None = None,
    ) -> tuple[np.ndarray, float]:
    if heartbeat_seconds <= 0 or heartbeat_seconds > 15.0:
        raise ValueError("PECT full-scan inference heartbeat must be in (0, 15] seconds.")
    if tta_mode not in {None, "offline", "online"}:
        raise ValueError("TTA mode must be offline, online, or None.")
    if tta_mode is not None and (tta_learning_rate is None or tta_learning_rate <= 0 or tta_updates <= 0):
        raise ValueError("Enabled TTA requires a positive tuned learning rate and update budget.")
    if tta_mode == "online" and online_prediction_dir is None:
        raise ValueError("Online TTA requires a durable per-batch prediction journal directory.")
    validate_stage_access(role, "locked_prediction" if role.startswith("target_") else "source_calibration",
                          model_locked=True)
    record = runtime.scan_by_id[scan_id]
    prediction_context = dict(Model=model_label(family, getattr(model, "algorithm", "source_only"), downstream_seed),
                              Task=(f"TTA {tta_mode}" if tta_mode else "Prediction") + " | " + readable(role),
                              File=file_label(scan_id, record["metadata"]))
    set_context(**prediction_context)
    if progress_callback is not None:
        progress_callback({"stage": "scan_input", "scan_id": scan_id, "detail": "resolving_role_scoped_input"})
    if uncached_input:
        canonical = load_canonical_cscan_from_tdms(
            str(record["path"]), transformer=runtime.transformer, normalization="none",
            allow_identity_fallback=False,
        )
        scan = normalize_with_source_reference(canonical, runtime.reference)
        if family == "direct":
            values = scan
        else:
            cohort = "restricted" if family == "jepa_restricted" else "full"
            frozen = feature_encoder_override or runtime.frozen_models[cohort]
            values = FrozenFeatureMapExtractor(frozen, batch_size=batch_size).extract_full_cscan(
                scan, bg_ref_energy=float(runtime.reference["bg_energy"]),
            )
    else:
        values = runtime.arrays_for(family, role)[scan_id]
    provider = CoordinateBatchProvider(
        role=role,
        stage="locked_prediction" if role.startswith("target_") else "source_calibration",
        scan_ids=[scan_id],
        scan_metadata={scan_id: record["metadata"]},
        arrays_by_id={scan_id: values},
        representation="raw_25x128" if family == "direct" else "latent_128",
        model_locked=True,
    )
    model.eval()
    online_stage_path: Path | None = None
    online_journal_path: Path | None = None
    if tta_mode == "online":
        trace_root = Path(online_prediction_dir)
        trace_root.mkdir(parents=True, exist_ok=True)
        online_stage_path = trace_root / "online_predictions_stage.npy"
        online_journal_path = trace_root / "online_prediction_journal.jsonl"
        if online_stage_path.exists() or online_journal_path.exists():
            raise FileExistsError(f"Online TTA trace already exists; clear/reconcile it before retry: {trace_root}")
        probability_map = np.lib.format.open_memmap(
            online_stage_path, mode="w+", dtype=np.float32, shape=(270, 270),
        )
    else:
        probability_map = np.empty((270, 270), dtype=np.float32)
    rows = np.arange(270 * 270, dtype=np.int64) // 270
    cols = np.arange(270 * 270, dtype=np.int64) % 270
    device = next(model.parameters()).device
    started = time.monotonic()
    last_progress = started
    batch_count = (rows.size + batch_size - 1) // batch_size
    source_model_state = (tta_initial_state if tta_initial_state is not None else
                          {key: value.detach().clone() for key, value in model.state_dict().items()}) \
        if tta_mode is not None and episodic_reset else None
    optimizer = None
    adapted_updates = 0
    last_entropy = None
    if tta_mode is not None:
        if source_model_state is not None:
            optimizer = reset_entropy_tta(model, dict(source_model_state), float(tta_learning_rate))
        else:
            optimizer = prepare_entropy_tta(model, float(tta_learning_rate))

    def input_batch(update: int, start: int, end: int) -> torch.Tensor:
        trace = CoordinateTrace(
            source_group_id=runtime.source_group_id,
            downstream_seed=int(downstream_seed),
            phase="locked_prediction" if role.startswith("target_") else "source_calibration",
            update=update,
            scan_ids=tuple(scan_id for _ in range(end - start)),
            rows=tuple(int(value) for value in rows[start:end]),
            cols=tuple(int(value) for value in cols[start:end]),
        )
        batch = provider.batch(trace, labels=False)
        return batch["x"].to(device=device, dtype=torch.float32)

    if tta_mode == "offline":
        assert optimizer is not None
        adapt_count = min(int(tta_updates), batch_count)
        adapt_indices = np.unique(np.linspace(0, batch_count - 1, num=adapt_count, dtype=np.int64))
        adapt_bar = progress(adapt_indices, desc="Offline TTA adaptation", unit="update", context=prediction_context)
        for update in adapt_bar:
            start = int(update) * batch_size
            end = min(start + batch_size, rows.size)
            last_entropy = entropy_update(model, optimizer, [input_batch(int(update), start, end)])
            adapt_bar.set_postfix({"entropy": f"{last_entropy:.5g}", "lr": f"{tta_learning_rate:.3g}"}, refresh=False)
            adapted_updates += 1

    prediction_bar = progress(range(0, rows.size, batch_size), total=batch_count,
                              desc="TTA prediction" if tta_mode else "Predict scan", unit="batch", context=prediction_context)
    for update, start in enumerate(prediction_bar):
            end = min(start + batch_size, rows.size)
            inputs = input_batch(update, start, end)
            with torch.no_grad():
                logits = model(inputs)
            probabilities = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            if tta_mode == "online":
                assert online_stage_path is not None and online_journal_path is not None
                _persist_online_batch_prediction(
                    probability_map, online_stage_path, online_journal_path,
                    batch_index=update, start=start, end=end, rows=rows, cols=cols,
                    probabilities=probabilities,
                )
            else:
                probability_map[rows[start:end], cols[start:end]] = probabilities
            if tta_mode == "online" and optimizer is not None and update < int(tta_updates):
                # The prediction and journal are flushed before learning from this observation.
                last_entropy = entropy_update(model, optimizer, [inputs])
                adapted_updates += 1
            now = time.monotonic()
            display_values = {"pixels": f"{end:,}/{rows.size:,}", "pixels/s": f"{end / max(now - started, 1e-9):.0f}"}
            if tta_mode is not None:
                display_values["adaptation"] = f"{adapted_updates}/{tta_updates} updates"
                if last_entropy is not None:
                    display_values["entropy"] = f"{last_entropy:.5g}"
            prediction_bar.set_postfix(display_values, refresh=False)
            if now - last_progress >= heartbeat_seconds:
                event = {"stage": "locked_prediction", "scan_id": scan_id,
                            "batch": update + 1, "batch_count": batch_count,
                            "coordinates_completed": end, "coordinates_expected": int(rows.size),
                            "elapsed_seconds": now - started, "detail": "dense_scan_inference"}
                if progress_callback is not None:
                    progress_callback(event)
                last_progress = now
    elapsed = time.monotonic() - started
    if tta_state_path is not None:
        if optimizer is None:
            raise ValueError("A TTA state artifact requires an adaptation optimizer.")
        _atomic_torch_save({
            "checkpoint_kind": "downstream_tta_scan_state", "family_id": family,
            "model_architecture": getattr(model, "architecture", "legacy"),
            "adapter_config": model.adapter_config.to_dict() if hasattr(model, "adapter_config") else None,
            "scan_id": scan_id, "tta_mode": tta_mode, "downstream_seed": int(downstream_seed),
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(), "adapted_updates": adapted_updates,
            "learning_rate": float(tta_learning_rate), "batch_size": int(batch_size),
            "reset": "episodic" if episodic_reset else "continual",
            "prediction_contract": "predict_before_same_batch_update" if tta_mode == "online" else "adapt_then_predict",
        }, Path(tta_state_path))
    if not np.isfinite(probability_map).all() or probability_map.shape != (270, 270):
        raise FloatingPointError("PECT complete-scan prediction contains invalid probabilities.")
    if progress_callback is not None:
        progress_callback({"stage": "locked_prediction", "scan_id": scan_id,
                           "batch": batch_count, "batch_count": batch_count,
                           "coordinates_completed": int(rows.size), "coordinates_expected": int(rows.size),
                           "elapsed_seconds": elapsed, "detail": "dense_scan_committed"})
    if tta_mode == "online":
        online_map = probability_map
        online_map.flush()
        probability_map = np.asarray(online_map).copy()
        online_map._mmap.close()
    return probability_map, elapsed


def _commit_prediction(
    *, runtime: ContextRuntime, scan_id: str, family: str, algorithm: str,
    scope: str, map_path: Path, probability_map: np.ndarray, model_state_sha256: str,
    threshold: float, object_threshold: float | None = None,
    object_predictions: list[Dict[str, Any]] | None = None,
    known_location_map: np.ndarray | None = None,
    sizing_reference: Mapping[str, Any] | None = None,
    downstream_seed: int = 42,
    target_role: str | None = None,
    extra_manifest: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    _save_prob_map(map_path, probability_map)
    map_path = map_path.resolve()
    manifest_path = map_path.parent / "prediction_manifest.json"
    rel_map = map_path.name
    manifest = {
        "schema_version": "4.0",
        "scope": scope,
        "study_id": runtime.arm.get("study_id", "SOURCE_ONLY"),
        "arm_id": runtime.arm_id,
        "source_group_id": runtime.source_group_id,
        "family_id": family,
        "algorithm": algorithm,
        "downstream_seed": int(downstream_seed),
        "scan_id": scan_id,
        "specimen": str(runtime.scan_by_id[scan_id]["metadata"]["specimen"]),
        "target_role": target_role or ("target_query" if scope == "SMOKE" else "target_eval"),
        "target_raw_sha256": str(runtime.scan_by_id[scan_id]["sha256"]),
        "model_state_sha256": model_state_sha256,
        "probability_map_path": rel_map,
        "probability_map_sha256": sha256_file(map_path),
        "probability_map_shape": list(probability_map.shape),
        "expected_pixels": 270 * 270,
        "prediction_pixels": int(probability_map.size),
        "model_locked": True,
        "prediction_committed": True,
        "decision_threshold": float(threshold),
        "target_labels_opened": False,
        "target_labels_scored": False,
        "coordinate_provider": "CoordinateBatchProvider/locked_prediction",
    }
    if extra_manifest:
        for key, value in extra_manifest.items():
            if key in manifest and manifest[key] != value:
                raise ValueError(f"PECT prediction provenance cannot override core field {key!r}.")
            manifest[key] = value
    if object_predictions is not None or sizing_reference is not None or known_location_map is not None:
        if object_predictions is None or object_threshold is None:
            raise ValueError("PECT object prediction commit requires candidates and a persisted operating threshold.")
        objects_path = map_path.parent / "objects.json"
        atomic_json(objects_path, {"schema_version": "4.0", "candidates": object_predictions})
        manifest.update({
            "objects_path": objects_path.name,
            "objects_sha256": sha256_file(objects_path),
            "candidate_generation": {"method": "local_maximum_nms", "minimum_separation_px": 7,
                                     "threshold_for_retention": 0.0, "below_operating_threshold_retained": True},
            "object_threshold": float(object_threshold),
            "object_threshold_recipe": {"method": "Otsu", "role": "source_calibration", "labels_used": False,
                                         "gaussian_sigma": 0.7},
            "objects_scored_match_tolerance_px": 15.0,
        })
        if sizing_reference is not None or known_location_map is not None:
            if sizing_reference is None or known_location_map is None:
                raise ValueError("PECT corrosion sizing commit requires both a fixed reference and known-location map.")
            known_path = map_path.parent / "known_location_diameter_maps.npy"
            _save_prob_map(known_path, known_location_map)
            manifest.update({
                "sizing_reference": dict(sizing_reference),
                "known_location_diameter_map_path": known_path.name,
                "known_location_diameter_map_sha256": sha256_file(known_path),
            })
    atomic_json(manifest_path, manifest)
    atomic_json(map_path.parent / "prediction_commit.json", {
        "schema_version": "4.0", "manifest_sha256": sha256_file(manifest_path),
        "probability_map_sha256": manifest["probability_map_sha256"],
        "prediction_committed": True,
    })
    return manifest


def _direct_feature_map(
    runtime: ContextRuntime,
    scan_id: str,
    model: torch.nn.Module,
    *,
    role: str,
    batch_size: int = 512,
) -> np.ndarray:
    """Extract the source-only Direct encoder's 128D map at every canonical centre."""
    stage = "sizing_reference" if role == "source_fit" else "source_calibration" if role == "source_calibration" else "locked_prediction"
    validate_stage_access(role, stage, model_locked=role in {"target_query", "target_eval"})
    record = runtime.scan_by_id[scan_id]
    set_context(File=file_label(scan_id, record["metadata"]), Task="Extract sizing features")
    signal = runtime._normalized_signal(scan_id)
    provider = CoordinateBatchProvider(
        role=role, stage=stage,
        scan_ids=[scan_id], scan_metadata={scan_id: record["metadata"]}, arrays_by_id={scan_id: signal},
        representation="raw_25x128", model_locked=role in {"target_query", "target_eval"},
    )
    rows = np.arange(270 * 270, dtype=np.int64) // 270
    cols = np.arange(270 * 270, dtype=np.int64) % 270
    device = next(model.parameters()).device
    output = np.empty((270, 270, 128), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for update, start in enumerate(progress(range(0, rows.size, batch_size),
                                               desc="Direct sizing features", unit="batch", leave=False)):
            end = min(start + batch_size, rows.size)
            trace = CoordinateTrace(
                source_group_id=runtime.source_group_id, downstream_seed=42,
                phase="sizing_reference" if role == "source_fit" else stage, update=update,
                scan_ids=tuple(scan_id for _ in range(end - start)),
                rows=tuple(int(value) for value in rows[start:end]),
                cols=tuple(int(value) for value in cols[start:end]),
            )
            batch = provider.batch(trace, labels=False)
            features = model.forward_features(batch["x"].to(device=device, dtype=torch.float32))
            output.reshape(-1, 128)[start:end] = features.detach().cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(output).all():
        raise FloatingPointError("PECT direct sizing feature map contains non-finite values.")
    return output


def _fit_smoke_sizing_references(
    *, config: Any, runtime: ContextRuntime, arm: Mapping[str, Any],
    final_models: Mapping[tuple[str, str, str], tuple[Path, Dict[str, Any]]],
    frozen_models: Mapping[str, Any], output_root: Path, families: tuple[str, ...],
) -> tuple[dict[str, FixedSizingReference], torch.nn.Module, dict[str, np.ndarray]]:
    """Fit one source-only sizing reference per family from real S-fit CAD/features."""
    cad_path = Path(config.resolve_path("gt_dir", runtime.project_root)) / "corrosion" / "corrosion_flaws_config.json"
    cad_config = json.loads(cad_path.read_text(encoding="utf-8"))
    objects = corrosion_objects_from_config(cad_config)
    source_ids = tuple(sorted(map(str, runtime.source_group["source_fit_files"])))
    corrosion_ids = [scan_id for scan_id in source_ids
                     if runtime.scan_by_id[scan_id]["metadata"]["specimen"] == "Corrosion"]
    if not corrosion_ids:
        raise ValueError("PECT fixed sizing reference requires source-fit Corrosion observations.")
    direct_state_path, _ = final_models[(runtime.arm_id, "direct", "source_only")]
    direct_payload = torch.load(direct_state_path, map_location="cpu", weights_only=False)
    direct_source_model = model_from_payload("direct", "source_only", direct_payload)
    direct_source_model.to(str(config.data["training"]["device"])).eval()
    sizing_refs: dict[str, FixedSizingReference] = {}
    sizing_maps: dict[str, np.ndarray] = {}
    reference_root = output_root / "sizing_references"
    reference_root.mkdir(parents=True, exist_ok=True)
    for family in families:
        feature_maps: dict[str, np.ndarray] = {}
        if family == "direct":
            feature_state_sha = compute_module_state_sha256(direct_source_model.encoder)
        else:
            cohort = "restricted" if family == "jepa_restricted" else "full"
            feature_state_sha = frozen_models[cohort].state_sha256
        for scan_id in corrosion_ids:
            if family == "direct":
                feature_maps[scan_id] = _direct_feature_map(
                    runtime, scan_id, direct_source_model, role="source_fit",
                )
            else:
                cohort = "restricted" if family == "jepa_restricted" else "full"
                feature_maps[scan_id] = runtime._feature_map(scan_id, cohort, "source_fit")
        reference = fit_fixed_sizing_reference(
            feature_maps,
            {scan_id: runtime.scan_by_id[scan_id]["metadata"] for scan_id in corrosion_ids},
            corrosion_ids, objects,
            family_id=family, feature_state_sha256=feature_state_sha,
        )
        if family == "direct":
            reference.audit["source_only_model_state_sha256"] = str(direct_payload["model_state_sha256"])
        reference.audit["source_group_id"] = runtime.source_group_id
        reference.audit["sizing_reference_scope"] = "one_source_group_shared_across_all_da_methods_targets_and_seeds"
        atomic_json(reference_root / f"{family.replace('jepa_', 'jepa-')}.json", reference.manifest())
        sizing_refs[family] = reference
        for scan_id in corrosion_ids:
            if family != "direct":
                cohort = "restricted" if family == "jepa_restricted" else "full"
                runtime._features.pop((scan_id, cohort), None)
        del feature_maps
    # Keep one role-safe target map per family for all smoke chains. These contain no annotations.
    target_id = _corrosion_scan_id(runtime, "target_query")
    if "direct" in families:
        sizing_maps["direct"] = _direct_feature_map(runtime, target_id, direct_source_model, role="target_query")
    for family in families:
        if family == "direct":
            continue
        cohort = "restricted" if family == "jepa_restricted" else "full"
        sizing_maps[family] = runtime._feature_map(target_id, cohort, "target_query")
    return sizing_refs, direct_source_model, sizing_maps


def _corrosion_scan_id(runtime: ContextRuntime, role: str) -> str:
    choices = _scan_ids_for_role(runtime, role)
    corrosion = [scan_id for scan_id in choices if runtime.scan_by_id[scan_id]["metadata"]["specimen"] == "Corrosion"]
    if not corrosion:
        raise ValueError(f"PECT {role} has no Corrosion scan for smoke integration.")
    return corrosion[0]


def _run_smoke_prediction_score_bundle_chains(
    *, config: Any, runtime: ContextRuntime, arm: Mapping[str, Any],
    final_models: Mapping[tuple[str, str, str], tuple[Path, Dict[str, Any]]],
    frozen_models: Mapping[str, Any], output_root: Path,
    families: tuple[str, ...], algorithms: tuple[str, ...],
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> list[Dict[str, Any]]:
    """Run six complete target-query chains with source-calibration thresholds."""
    target_id = _corrosion_scan_id(runtime, "target_query")
    calibration_id = _corrosion_scan_id(runtime, "source_calibration")
    gt_relative = {
        "Corrosion": "corrosion/corrosion_gt_mask.npy",
        "Rivet_v1": "rivet_v1/rivet_v1_gt_mask.npy",
        "Rivet_v2": "rivet_v2/rivet_v2_gt_mask.npy",
    }[runtime.scan_by_id[target_id]["metadata"]["specimen"]]
    gt_path = Path(config.resolve_path("gt_dir", runtime.project_root)) / gt_relative
    cad_path = Path(config.resolve_path("gt_dir", runtime.project_root)) / "corrosion" / "corrosion_flaws_config.json"
    sizing_refs, direct_sizing_model, sizing_maps = _fit_smoke_sizing_references(
        config=config, runtime=runtime, arm=arm, final_models=final_models,
        frozen_models=frozen_models, output_root=output_root, families=families,
    )
    chains: list[Dict[str, Any]] = []
    smoke_algorithms = tuple(value for value in ("source_only", "dann") if value in algorithms)
    if not smoke_algorithms:
        smoke_algorithms = algorithms[:1]
    expected_chains = len(families) * len(smoke_algorithms)
    for family in families:
        for algorithm in smoke_algorithms:
            chain_index = len(chains) + 1

            def report_progress(event: Mapping[str, Any]) -> None:
                if progress_callback is not None:
                    progress_callback({
                        **dict(event), "scope": "SMOKE", "arm_id": runtime.arm_id,
                        "family_id": family, "algorithm": algorithm, "downstream_seed": 42,
                        "chain_index": chain_index, "expected_chains": expected_chains,
                        "completed_chains": len(chains),
                    })

            state_path, training_summary = final_models[(runtime.arm_id, family, algorithm)]
            cohort = {"direct": None, "jepa_restricted": "restricted", "jepa_full": "full"}[family]
            payload = torch.load(state_path, map_location="cpu", weights_only=False)
            model = model_from_payload(family, algorithm, payload)
            model.to(str(config.data["training"]["device"]))
            report_progress({"stage": "source_calibration", "detail": "predicting_calibration_scan"})
            calibration_map, calibration_seconds = _predict_complete_scan(
                runtime=runtime, family=family, role="source_calibration", scan_id=calibration_id,
                model=model, progress_callback=report_progress,
            )
            threshold = float(compute_otsu_threshold(calibration_map))
            object_threshold = float(compute_otsu_threshold(gaussian_filter(calibration_map, sigma=0.7)))
            identity = {
                "family_id": family, "algorithm": algorithm, "cohort": cohort or "direct",
                "jepa_checkpoint_sha256": frozen_models[cohort].checkpoint_sha256 if cohort else None,
                "jepa_state_sha256": frozen_models[cohort].state_sha256 if cohort else None,
                "source_reference_id": runtime.reference["identity"],
                "transform_sha256": runtime.transform_sha256,
                "source_calibration_scan_id": calibration_id,
                "source_calibration_raw_sha256": runtime.scan_by_id[calibration_id]["sha256"],
                "source_calibration_threshold_method": "Otsu/no-labels",
                "source_calibration_threshold": threshold,
            }
            chain_dir = output_root / "chains" / _slug(runtime.arm_id) / _slug(family) / _slug(algorithm)
            report_progress({"stage": "bundle_export", "detail": "exporting_portable_bundle"})
            if family == "direct":
                sizing_encoder_state = direct_sizing_model.encoder.state_dict()
                sizing_encoder_contract = {
                    "kind": "direct_encoder", "family_id": family,
                    "state_sha256": sizing_refs[family].feature_state_sha256,
                    "model_config": asdict(direct_sizing_model.encoder.config),
                    "model_architecture": direct_sizing_model.architecture,
                    "source_only_model_state_sha256": str(sizing_refs[family].audit["source_only_model_state_sha256"]),
                }
                feature_encoder_descriptor = {
                    "kind": "direct_encoder",
                    "model_architecture": direct_sizing_model.architecture,
                    "state_sha256": sizing_refs[family].feature_state_sha256,
                    "model_config": sizing_encoder_contract["model_config"],
                }
            else:
                feature_encoder = frozen_models[cohort]
                sizing_encoder_state = feature_encoder.model.state_dict()
                sizing_encoder_contract = {
                    "kind": "jepa_frozen", "family_id": family, "cohort": cohort,
                    "candidate_id": feature_encoder.candidate_id,
                    "checkpoint_sha256": feature_encoder.checkpoint_sha256,
                    "state_sha256": feature_encoder.state_sha256,
                    "model_config": asdict(feature_encoder.model.config),
                    "time_input_dim": int(getattr(feature_encoder.model, "time_input_dim", 0)),
                    "loader_contract": feature_encoder.contract,
                    "extractor_recipe": feature_encoder.extractor_recipe,
                    "extractor_recipe_sha256": feature_encoder.extractor_recipe_sha256,
                }
                feature_encoder_descriptor = {
                    "kind": "jepa_frozen", "cohort": cohort,
                    "checkpoint_sha256": feature_encoder.checkpoint_sha256,
                    "state_sha256": feature_encoder.state_sha256,
                    "extractor_recipe_sha256": feature_encoder.extractor_recipe_sha256,
                    "embedded_state_file": "sizing_feature_encoder_state.pt",
                    "loader_contract": feature_encoder.contract,
                    "extractor_recipe": feature_encoder.extractor_recipe,
                }
            bundle_dir = export_bundle(
                chain_dir / "bundle",
                model_architecture=str(payload.get("model_architecture", "legacy")),
                adapter_config=payload.get("adapter_config"),
                model_state=payload["model_state_dict"], family_id=family, algorithm=algorithm,
                model_state_sha256=str(payload["model_state_sha256"]),
                feature_contract={
                    "representation": "raw_25x128" if family == "direct" else "latent_128",
                    "normalization": "source-fixed-v1", "feature_map_shape": [270, 270, 128],
                    "feature_state_sha256": sizing_refs[family].feature_state_sha256,
                    "embedded_feature_encoder": feature_encoder_descriptor,
                },
                source_reference=runtime.reference,
                calibration={"pixel_threshold": threshold, "fit_role": "source_calibration", "labels_used": False},
                provenance={
                    "scope": "SMOKE", "arm_id": runtime.arm_id, "source_group_id": runtime.source_group_id,
                    "downstream_seed": 42, "training_identity_sha256": training_summary["training_identity_sha256"],
                    **runtime.role_fingerprints(),
                },
                sizing_reference=sizing_refs[family].manifest(),
                sizing_feature_encoder_state=sizing_encoder_state,
                sizing_feature_encoder_contract=sizing_encoder_contract,
            )
            report_progress({"stage": "target_prediction", "detail": "predicting_complete_target_query_scan"})
            target_map, prediction_seconds = _predict_complete_scan(
                runtime=runtime, family=family, role="target_query", scan_id=target_id, model=model,
                progress_callback=report_progress,
            )
            pred_dir = chain_dir / "prediction"
            candidates = extract_candidates_from_scores(
                target_map, threshold=0.0, min_separation_px=7, scan_id=target_id,
            )
            raw_candidates = [candidate.to_dict() for candidate in candidates]
            sized_candidates = sizing_refs[family].predict(sizing_maps[family], raw_candidates)
            for row in sized_candidates:
                row["detected_at_operating_threshold"] = bool(float(row["score"]) >= object_threshold)
            known_raw, known_clipped = sizing_refs[family].known_location_maps(sizing_maps[family])
            pred_manifest = _commit_prediction(
                runtime=runtime, scan_id=target_id, family=family, algorithm=algorithm,
                scope="SMOKE", map_path=pred_dir / "probabilities.npy", probability_map=target_map,
                model_state_sha256=str(payload["model_state_sha256"]), threshold=threshold,
                object_threshold=object_threshold, object_predictions=sized_candidates,
                known_location_map=np.stack([known_raw, known_clipped]),
                sizing_reference=sizing_refs[family].manifest(),
            )
            # Commit marker binds a complete scan subset to the canonical T-eval membership.
            pred_manifest["expected_subset_manifest"] = {
                "kind": "smoke_explicit_target_subset", "original_role": "target_eval",
                "source_partition": "target_query", "scan_ids": [target_id],
                "expected_pixels_per_scan": 270 * 270,
                "is_subset_of_target_eval": target_id in set(map(str, arm["target_eval_files"])),
            }
            atomic_json(pred_dir / "prediction_manifest.json", pred_manifest)
            atomic_json(pred_dir / "prediction_commit.json", {
                "schema_version": "4.0",
                "manifest_sha256": sha256_file(pred_dir / "prediction_manifest.json"),
                "probability_map_sha256": pred_manifest["probability_map_sha256"],
                "prediction_committed": True,
            })
            if not pred_manifest["expected_subset_manifest"]["is_subset_of_target_eval"]:
                raise AssertionError("PECT smoke prediction scan is outside the arm's canonical T-eval.")
            report_progress({"stage": "artifact_scoring", "detail": "scoring_committed_prediction"})
            score = score_prediction(
                pred_dir / "prediction_manifest.json", gt_path,
                expected_role="target_query", allow_smoke=True,
                cad_config_path=cad_path,
                output_dir=output_root / "scores" / f"{family.replace('jepa_', '')[:1]}_{'so' if algorithm == 'source_only' else 'da'}",
            )
            # Reload task weights from the exported bundle; reconstruct all inputs from TDMS,
            # saved source normalization, and the same globally pinned frozen encoder.
            reloaded_model, bundle_manifest = load_bundle(
                bundle_dir, device=str(config.data["training"]["device"]),
            )
            loaded_sizing_encoder = load_sizing_feature_encoder(
                bundle_dir, device=str(config.data["training"]["device"]),
            )
            report_progress({"stage": "bundle_reload_prediction", "detail": "reloading_and_replaying_bundle"})
            reloaded_map, reload_seconds = _predict_complete_scan(
                runtime=runtime, family=family, role="target_query", scan_id=target_id,
                model=reloaded_model, uncached_input=True,
                feature_encoder_override=loaded_sizing_encoder if family != "direct" else None,
                progress_callback=report_progress,
            )
            delta = float(np.max(np.abs(reloaded_map - target_map)))
            if delta > 1e-6:
                raise AssertionError(f"PECT bundle reload changed probabilities by {delta}.")
            reloaded_sizer = FixedSizingReference.from_manifest(bundle_manifest["sizing_reference_payload"])
            reloaded_sizes = reloaded_sizer.predict(sizing_maps[family], raw_candidates)
            size_delta = max((abs(float(a["diameter_mm"]) - float(b["diameter_mm"]))
                              for a, b in zip(sized_candidates, reloaded_sizes)), default=0.0)
            if size_delta > 1e-6 or reloaded_sizer.reference_id != sizing_refs[family].reference_id:
                raise AssertionError(f"PECT bundle reload changed sizing output/identity (delta={size_delta}).")
            if family == "direct":
                reloaded_sizing_map = _direct_feature_map(
                    runtime, target_id, loaded_sizing_encoder, role="target_query",
                )
            else:
                canonical = load_canonical_cscan_from_tdms(
                    str(runtime.scan_by_id[target_id]["path"]), transformer=runtime.transformer,
                    normalization="none", allow_identity_fallback=False,
                )
                normalized = normalize_with_source_reference(canonical, runtime.reference)
                reloaded_sizing_map = FrozenFeatureMapExtractor(
                    loaded_sizing_encoder, batch_size=512,
                ).extract_full_cscan(normalized, bg_ref_energy=float(runtime.reference["bg_energy"]))
            feature_delta = float(np.max(np.abs(reloaded_sizing_map - sizing_maps[family])))
            if feature_delta > 1e-6:
                raise AssertionError(f"PECT portable sizing feature encoder changed map values by {feature_delta}.")
            chains.append({
                "arm_id": runtime.arm_id, "family_id": family, "algorithm": algorithm,
                "target_scan_id": target_id, "target_raw_sha256": runtime.scan_by_id[target_id]["sha256"],
                "source_calibration_scan_id": calibration_id, "source_calibration_seconds": calibration_seconds,
                "prediction_seconds": prediction_seconds, "bundle_reload_seconds": reload_seconds,
                "threshold": threshold, "prediction_manifest": str(pred_dir / "prediction_manifest.json"),
                "object_threshold": object_threshold, "sizing_reference_id": sizing_refs[family].reference_id,
                "sizing_candidate_count": len(sized_candidates), "sizing_reload_max_abs_delta_mm": size_delta,
                "sizing_feature_reload_max_abs_delta": feature_delta,
                "bundle_manifest": str(bundle_dir / "manifest.json"), "score_id": score["score_id"],
                "score_metrics": score["metrics"], "bundle_reload_max_abs_probability_delta": delta,
                "bundle_model_state_sha256": bundle_manifest["model_state_sha256"],
                "complete_scan_pixels": int(target_map.size),
            })
            report_progress({
                "stage": "smoke_chain_complete", "detail": "prediction_score_bundle_reload_verified",
                "completed_chains": len(chains), "expected_chains": 6,
            })
            model.cpu()
            reloaded_model.cpu()
            del model, reloaded_model
            if str(config.data["training"]["device"]).startswith("cuda"):
                torch.cuda.empty_cache()
    if "direct" in families and "source_only" in algorithms and "dann" in algorithms:
        direct_source = final_models[(runtime.arm_id, "direct", "source_only")][1]["model_state_sha256"]
        direct_dann = final_models[(runtime.arm_id, "direct", "dann")][1]["model_state_sha256"]
        if direct_source == direct_dann:
            raise AssertionError("Direct DANN and source-only native model states must be distinct in the smoke chain.")
        source_direct_encoder = str(sizing_refs["direct"].audit["source_only_model_state_sha256"])
        if source_direct_encoder == direct_dann:
            raise AssertionError("Direct DANN classifier must differ from its fixed source-only sizing encoder state.")
    if "direct" in families:
        direct_sizing_model.cpu()
        del direct_sizing_model
    return chains


def run_bounded_pilot(
    config: Any,
    root: str | Path,
    inventory: Mapping[str, Any],
    roles: Mapping[str, Any],
    preflight_receipt: Mapping[str, Any],
    *,
    updates_per_phase: int = 64,
    scope: str = "PILOT",
    run_dense_prediction: bool = True,
    run_smoke_integration: bool = False,
    resume: bool = False,
) -> Dict[str, Any]:
    """Train the two fixed contexts through shared production components only."""
    if scope not in {"PILOT", "SMOKE"}:
        raise ValueError("Bounded PECT execution scope must be PILOT or SMOKE.")
    if run_smoke_integration and scope != "SMOKE":
        raise ValueError("Prediction/score/bundle integration is reserved for the SMOKE scope.")
    if updates_per_phase <= 0:
        raise ValueError("updates_per_phase must be positive.")
    selected_families = tuple(map(str, config.data["families"]))
    selected_algorithms = tuple(map(str, config.data["algorithms"]))
    selected_cohorts = sorted({"restricted" if family == "jepa_restricted" else "full"
                               for family in selected_families if family != "direct"})
    project = project_root().resolve()
    campaign = Path(root).resolve()
    validate_run_root(campaign)
    if preflight_receipt.get("status") != "PASS" or preflight_receipt.get("requested_config_fingerprint") != config.fingerprint():
        raise ValueError("PECT bounded execution requires a matching successful preflight receipt.")
    group_by_id = {str(group["source_group_id"]): group for group in roles["source_groups"]}
    selected_arms = _select_pilot_arms(roles)
    training = config.data["training"]
    pilot_grid_stride = int(training["grid_stride"]) if scope == "PILOT" else 0
    phase_update_counts = _pilot_phase_update_counts(
        selected_arms, group_by_id, training, grid_stride=pilot_grid_stride,
        fallback_updates=updates_per_phase,
    )
    for arm in selected_arms:
        arm_id = str(arm["arm_id"])
        if arm_id == "sensor:Hall_Pot_Core->TMR" and arm["counts"]["target_adapt"] != 21:
            raise ValueError("Sensor pilot context must retain exactly 21 target-adapt scans.")
        if arm_id == "compound:SWL" and arm["counts"]["target_adapt"] != 3:
            raise ValueError("Compound SWL pilot must retain its exact three target scans.")

    device = str(config.data["training"]["device"])
    frozen_models: Dict[str, Any] = {}
    for cohort in progress(selected_cohorts, desc="Load JEPA checkpoints", unit="checkpoint", leave=False):
        frozen_models[cohort] = load_pinned_frozen_jepa(
            config, cohort, project_root=project, campaign_root=campaign, device=device,
        )
    # Feature extraction and each model phase are serialized on the single GPU slot.
    torch.cuda.reset_peak_memory_stats() if str(device).startswith("cuda") else None
    output_root = campaign / "pilot" if scope == "PILOT" else campaign / "smoke"
    output_root.mkdir(parents=True, exist_ok=True)
    source_sample_counts = {
        str(arm["arm_id"]): {
            phase: (grid_schedule_sample_count(len(group_by_id[str(arm["source_group_id"])]["source_fit_files"]),
                                              pilot_grid_stride, int(training["source_batch_size"]), count)
                    if pilot_grid_stride else count * int(training["source_batch_size"]))
            for phase, count in phase_update_counts[str(arm["arm_id"])].items()
        } for arm in selected_arms
    }
    target_sample_counts = {
        str(arm["arm_id"]): (grid_schedule_sample_count(len(arm["target_adapt_files"]), pilot_grid_stride,
                                                     int(training["target_batch_size"]),
                                                     phase_update_counts[str(arm["arm_id"])]["da_continuation"])
                            if pilot_grid_stride else int(updates_per_phase) * int(training["target_batch_size"]))
        for arm in selected_arms
    }
    limits = {
        "schema_version": "4.0",
        "scope": scope,
        "pilot_contexts": [str(arm["arm_id"]) for arm in selected_arms],
        "families": list(selected_families),
        "algorithms": list(selected_algorithms),
        "downstream_seed": 42,
        "warmup_updates": (int(updates_per_phase) if not pilot_grid_stride else None),
        "continuation_updates": (int(updates_per_phase) if not pilot_grid_stride else None),
        "training_budget": {
            "kind": "configured_source_grid_epochs" if pilot_grid_stride else "bounded_update_resource_probe",
            "grid_stride": pilot_grid_stride,
            "warmup_epochs": int(training["warmup_epochs"]) if pilot_grid_stride else None,
            "continuation_epochs": int(training["continuation_epochs"]) if pilot_grid_stride else None,
            "selection_metric": ("source_selection_weighted_cross_entropy" if training.get("early_stopping_monitor") == "source_validation_loss"
                                 else "source_selection_mean_pixel_pr_auc") if pilot_grid_stride else None,
            "phase_update_counts_by_context": phase_update_counts,
        },
        "samples_per_epoch": 256 if updates_per_phase == 4 else None,
        "batch_size": int(config.data["training"]["source_batch_size"]),
        "target_batch_size": int(config.data["training"]["target_batch_size"]),
        "sampling": {
            "source_batch_size": int(config.data["training"]["source_batch_size"]),
            "target_batch_size": int(config.data["training"]["target_batch_size"]),
            "updates_per_phase": (int(updates_per_phase) if not pilot_grid_stride else "PER_CONTEXT_GRID_EPOCHS"),
            "samples_per_epoch": 256 if updates_per_phase == 4 else "NOT_APPLICABLE",
            "source_coordinate_samples_per_phase": (int(updates_per_phase) * int(training["source_batch_size"])
                if not pilot_grid_stride else {key: value["source_only_continuation"] for key, value in source_sample_counts.items()}),
            "source_coordinate_samples_by_phase": source_sample_counts,
            "target_coordinate_samples_per_da_phase": (int(updates_per_phase) * int(training["target_batch_size"])
                if not pilot_grid_stride else target_sample_counts),
        },
        "source_head": {
            "downstream_seed": 42,
            "warmup_updates_per_shared_source_group_family": (int(updates_per_phase) if not pilot_grid_stride else
                {key: value["source_warmup"] for key, value in phase_update_counts.items()}),
            "source_only_continuation_updates_per_cell": (int(updates_per_phase) if not pilot_grid_stride else
                {key: value["source_only_continuation"] for key, value in phase_update_counts.items()}),
            "expected_shared_warmup_states": len(selected_families),
            "expected_source_only_final_states": len(selected_families),
            "expected_da_final_states": len(selected_families) * sum(a != "source_only" for a in selected_algorithms),
            "pilot_weights_reused_in_main": False,
        },
        "sizing": {
            "cross_validation_status": "NOT_RUN",
            "max_group_folds": int(config.data["sizing"]["max_group_folds"]),
            "reason": "The bounded production pilot does not run sizing cross-validation.",
        },
        "expected_warmup_states": len(selected_arms) * len(selected_families),
        "expected_source_only_final_states": len(selected_arms) * len(selected_families),
        "expected_da_final_states": len(selected_arms) * len(selected_families) * sum(a != "source_only" for a in selected_algorithms),
        "expected_final_states": len(selected_arms) * len(selected_families) * len(selected_algorithms),
        "target_scoring": bool(scope == "SMOKE" and run_smoke_integration),
        "pilot_weights_reused_in_main": False,
    }
    atomic_json(output_root / "pilot_limits.json", limits)
    group_ids = {arm["arm_id"]: arm["source_group_id"] for arm in selected_arms}
    runtimes = {
        arm["arm_id"]: ContextRuntime(
            config, inventory, group_by_id[str(arm["source_group_id"])], arm,
            project_root=project, campaign_root=campaign, device=device, frozen_models=frozen_models,
        )
        for arm in progress(selected_arms, desc="Prepare pilot data", unit="arm", leave=False)
    }

    runs: list[Dict[str, Any]] = []
    final_models: Dict[tuple[str, str, str], tuple[Path, Dict[str, Any]]] = {}
    start_campaign = time.monotonic()

    def resume_phase(checkpoint_dir: Path) -> bool:
        if not resume:
            return False
        latest = checkpoint_dir / "latest.pt"
        previous = checkpoint_dir / "previous.pt"
        identity = checkpoint_dir / "training_identity.json"
        if identity.exists() and not latest.exists() and not previous.exists():
            raise ValueError(f"PECT resume found training identity without a resumable checkpoint: {checkpoint_dir}")
        return latest.is_file() or previous.is_file()

    display_phase_total = len(selected_arms) * len(selected_families) * (2 + sum(a != "source_only" for a in selected_algorithms))
    set_work_progress(0, display_phase_total, f"{scope.title()} training jobs")

    def phase_progress(phase_root: Path, arm_id: str, family_id: str, algorithm_id: str):
        def update(row: Mapping[str, Any]) -> None:
            atomic_json(phase_root / "progress.json", {
                **dict(row), "scope": scope, "arm_id": arm_id,
                "family_id": family_id, "algorithm": algorithm_id,
                "heartbeat_unix": time.time(),
            })
        return update

    for arm in progress(selected_arms, desc=f"{scope.title()} contexts", unit="arm"):
        arm_id = str(arm["arm_id"])
        group_id = str(arm["source_group_id"])
        runtime = runtimes[arm_id]
        phase_updates = phase_update_counts[arm_id]
        context_slug = _slug(arm_id)
        for family in selected_families:
            set_context(Model=model_label(family, "source_only", 42), Transfer=transfer_label(arm_id),
                        File="", JEPA="" if family == "direct" else str(config.data["pretrained_models"]["restricted" if family == "jepa_restricted" else "full"]["candidate_id"]).split("_")[0] + " (frozen)")
            cohort = None if family == "direct" else ("restricted" if family == "jepa_restricted" else "full")
            validation_callback = None
            if pilot_grid_stride > 0:
                try:
                    from .runner import _source_selection_validator
                except ImportError:
                    from pipeline.runner import _source_selection_validator
                validation_callback = _source_selection_validator(runtime, family, 42, device)
            seed_family = "matched_mlp" if config.data.get("model_architecture") == "matched_mlp" else family
            init_seed = int.from_bytes(hashlib.sha256(f"{group_id}|{seed_family}|42|warmup".encode()).digest()[:8], "big")
            seed_everything(init_seed)
            warmup_model = make_model(family, "source_only", architecture=config.data.get("model_architecture", "legacy"))
            warmup_root = output_root / "jobs" / context_slug / _slug(family) / "seed42" / "source_warmup"
            source_warmup = runtime.batch_factory(
                family, "source_fit", "source_warmup", 42, "source_warmup",
                int(config.data["training"]["source_batch_size"]),
                grid_stride=pilot_grid_stride,
            )
            started = time.monotonic()
            warmup_summary = train_phase(
                warmup_model,
                source_batch=source_warmup,
                phase="source_warmup",
                algorithm="source_only",
                update_count=phase_updates["source_warmup"],
                training_identity={
                    "scope": scope, "config_fingerprint": config.fingerprint(),
                    "source_identity": preflight_receipt.get("source_identity"),
                    "source_group_id": group_id, "family_id": family, "downstream_seed": 42,
                    **runtime.role_fingerprints(),
                    "jepa_sha256": frozen_models[cohort].checkpoint_sha256 if cohort else None,
                },
                learning_rate=float(config.data["training"]["warmup_lr"]),
                weight_decay=float(config.data["training"]["weight_decay"]),
                grad_clip=float(config.data["training"]["grad_clip"]),
                da_lambda=0.0,
                class_weights=runtime.class_weights,
                device=device,
                context={"family_id": family, "cohort": cohort or "direct", "source_group_id": group_id,
                         "arm_id": arm_id, "downstream_seed": 42},
                frozen_jepa=frozen_models[cohort].model if cohort else None,
                checkpoint_dir=warmup_root / "checkpoints",
                checkpoint_interval=int(config.data["training"]["checkpoint_interval_updates"]),
                resume=resume_phase(warmup_root / "checkpoints"),
                final_state_path=warmup_root / "final_model.pt",
                progress_callback=phase_progress(warmup_root, arm_id, family, "source_only"),
                validation_callback=validation_callback,
                early_stopping_patience=int(training["early_stopping_patience"]) if validation_callback else None,
                early_stopping_min_delta=float(training["early_stopping_min_delta"]),
                epoch_count=int(training["warmup_epochs"]) if pilot_grid_stride else None,
                early_stopping_monitor=training.get("early_stopping_monitor", "source_validation_ap"),
            )
            warmup_seconds = time.monotonic() - started
            set_work_progress(len(runs) + 1, display_phase_total, f"{scope.title()} training jobs")
            warmup_state = {key: value.detach().cpu().clone() for key, value in warmup_model.state_dict().items()}
            warmup_model.cpu()
            del warmup_model
            runs.append({"arm_id": arm_id, "family_id": family, "cohort": cohort or "direct",
                         "phase": "source_warmup", "algorithm": "source_only", **warmup_summary,
                         "wall_seconds": warmup_seconds})

            source_phase = runtime.batch_factory(
                family, "source_fit", "source_continuation", 42, "source_continuation",
                int(config.data["training"]["source_batch_size"]),
                grid_stride=pilot_grid_stride,
            )
            source_model = make_model(family, "source_only", architecture=config.data.get("model_architecture", "legacy"))
            source_model.load_state_dict(warmup_state, strict=True)
            source_root = output_root / "jobs" / context_slug / _slug(family) / "seed42" / "source_only"
            started = time.monotonic()
            source_summary = train_phase(
                source_model,
                source_batch=source_phase,
                phase="source_only_continuation",
                algorithm="source_only",
                update_count=phase_updates["source_only_continuation"],
                training_identity={
                    "scope": scope, "config_fingerprint": config.fingerprint(),
                    "source_identity": preflight_receipt.get("source_identity"),
                    "source_group_id": group_id, "family_id": family, "downstream_seed": 42,
                    **runtime.role_fingerprints(),
                    "warmup_state_sha256": warmup_summary["model_state_sha256"],
                    "jepa_sha256": frozen_models[cohort].checkpoint_sha256 if cohort else None,
                },
                learning_rate=float(config.data["training"]["continuation_lr"]),
                weight_decay=float(config.data["training"]["weight_decay"]),
                grad_clip=float(config.data["training"]["grad_clip"]),
                da_lambda=0.0,
                class_weights=runtime.class_weights,
                device=device,
                context={"family_id": family, "cohort": cohort or "direct", "source_group_id": group_id,
                         "arm_id": arm_id, "downstream_seed": 42, "algorithm": "source_only"},
                frozen_jepa=frozen_models[cohort].model if cohort else None,
                checkpoint_dir=source_root / "checkpoints",
                checkpoint_interval=int(config.data["training"]["checkpoint_interval_updates"]),
                resume=resume_phase(source_root / "checkpoints"),
                final_state_path=source_root / "final_model.pt",
                progress_callback=phase_progress(source_root, arm_id, family, "source_only"),
                validation_callback=validation_callback,
                early_stopping_patience=int(training["early_stopping_patience"]) if validation_callback else None,
                early_stopping_min_delta=float(training["early_stopping_min_delta"]),
                epoch_count=int(training["continuation_epochs"]) if pilot_grid_stride else None,
                early_stopping_enabled=bool(validation_callback and training.get("early_stopping_enabled", False)),
                early_stopping_min_epochs=int(training.get("early_stopping_min_epochs", 0)) if validation_callback else 0,
                early_stopping_monitor=training.get("early_stopping_monitor", "source_validation_ap"),
            )
            source_seconds = time.monotonic() - started
            set_work_progress(len(runs) + 1, display_phase_total, f"{scope.title()} training jobs")
            runs.append({"arm_id": arm_id, "family_id": family, "cohort": cohort or "direct",
                         "phase": "source_only_continuation", "algorithm": "source_only", **source_summary,
                         "wall_seconds": source_seconds})
            final_models[(arm_id, family, "source_only")] = (source_root / "final_model.pt", source_summary)
            source_model.cpu()
            del source_model

            target_phase = runtime.batch_factory(
                family, "target_adapt", "da_continuation", 42, "target_adapt",
                int(config.data["training"]["target_batch_size"]),
                grid_stride=pilot_grid_stride,
            )
            for algorithm in (value for value in selected_algorithms if value != "source_only"):
                branch_seed = derive_rng_seed(group_id, 42, "domain_head", 0) ^ int.from_bytes(
                    hashlib.sha256(f"{arm_id}|{seed_family}|{algorithm}".encode()).digest()[:4], "big"
                )
                warmup_copy = make_model(family, "source_only", architecture=config.data.get("model_architecture", "legacy"))
                warmup_copy.load_state_dict(warmup_state, strict=True)
                da_model = branch_from_shared_warmup(
                    warmup_copy, family, algorithm, branch_seed=branch_seed, device=device,
                )
                del warmup_copy
                da_root = output_root / "jobs" / context_slug / _slug(family) / "seed42" / _slug(algorithm)
                started = time.monotonic()
                da_summary = train_phase(
                    da_model,
                    source_batch=source_phase,
                    phase="da_continuation",
                    algorithm=algorithm,
                    update_count=phase_updates["da_continuation"],
                    training_identity={
                        "scope": scope, "config_fingerprint": config.fingerprint(),
                        "source_identity": preflight_receipt.get("source_identity"),
                        "source_group_id": group_id, "arm_id": arm_id, "family_id": family,
                        "algorithm": algorithm, "downstream_seed": 42,
                        **runtime.role_fingerprints(),
                        "warmup_state_sha256": warmup_summary["model_state_sha256"],
                        "jepa_sha256": frozen_models[cohort].checkpoint_sha256 if cohort else None,
                        "target_adapt_fingerprint": arm["raw_and_transform_fingerprints"]["target"],
                    },
                    learning_rate=float(config.data["training"]["continuation_lr"]),
                    weight_decay=float(config.data["training"]["weight_decay"]),
                    grad_clip=float(config.data["training"]["grad_clip"]),
                    da_lambda=float(config.data["training"]["da_lambda"]),
                    class_weights=runtime.class_weights,
                    device=device,
                    context={"family_id": family, "cohort": cohort or "direct", "source_group_id": group_id,
                             "arm_id": arm_id, "downstream_seed": 42, "algorithm": algorithm},
                    target_batch=target_phase,
                    frozen_jepa=frozen_models[cohort].model if cohort else None,
                    checkpoint_dir=da_root / "checkpoints",
                    checkpoint_interval=int(config.data["training"]["checkpoint_interval_updates"]),
                    resume=resume_phase(da_root / "checkpoints"),
                    final_state_path=da_root / "final_model.pt",
                    progress_callback=phase_progress(da_root, arm_id, family, algorithm),
                    validation_callback=validation_callback,
                    early_stopping_patience=int(training["early_stopping_patience"]) if validation_callback else None,
                    early_stopping_min_delta=float(training["early_stopping_min_delta"]),
                    epoch_count=int(training["continuation_epochs"]) if pilot_grid_stride else None,
                    early_stopping_enabled=bool(validation_callback and training.get("early_stopping_enabled", False)),
                    early_stopping_min_epochs=int(training.get("early_stopping_min_epochs", 0)) if validation_callback else 0,
                    early_stopping_monitor=training.get("early_stopping_monitor", "source_validation_ap"),
                )
                da_seconds = time.monotonic() - started
                set_work_progress(len(runs) + 1, display_phase_total, f"{scope.title()} training jobs")
                runs.append({"arm_id": arm_id, "family_id": family, "cohort": cohort or "direct",
                             "phase": "da_continuation", "algorithm": algorithm, **da_summary,
                             "wall_seconds": da_seconds})
                final_models[(arm_id, family, algorithm)] = (da_root / "final_model.pt", da_summary)
                da_model.cpu()
                del da_model

    prediction = None
    if run_dense_prediction:
        selected = next((arm for arm in selected_arms if arm["arm_id"] == "sensor:Hall_Pot_Core->TMR"), None)
        if selected is None:
            selected = selected_arms[0]
        runtime = runtimes[str(selected["arm_id"])]
        source_path, source_summary = final_models[(str(selected["arm_id"]), "direct", "source_only")]
        payload = torch.load(source_path, map_location="cpu", weights_only=False)
        model = model_from_payload("direct", "source_only", payload)
        model.to(device)
        target_id = _corrosion_scan_id(runtime, "target_eval")
        probability_map, prediction_seconds = _predict_complete_scan(
            runtime=runtime, family="direct", role="target_eval", scan_id=target_id, model=model,
        )
        artifact_dir = output_root / "predictions" / _slug(runtime.arm_id)
        map_path = artifact_dir / f"{_slug(target_id)}.probabilities.npy"
        _save_prob_map(map_path, probability_map)
        prediction = {
            "schema_version": "4.0", "scope": "PILOT_NO_TARGET_SCORING",
            "arm_id": runtime.arm_id, "family_id": "direct", "algorithm": "source_only",
            "scan_id": target_id, "target_role": "target_eval",
            "target_raw_sha256": str(runtime.scan_by_id[target_id]["sha256"]),
            "model_state_sha256": str(payload["model_state_sha256"]),
            "probability_map_path": str(map_path), "probability_map_sha256": sha256_file(map_path),
            "probability_map_shape": list(probability_map.shape), "prediction_pixels": int(probability_map.size),
            "target_labels_opened": False, "target_labels_scored": False,
            "scan_prediction_seconds": prediction_seconds,
            "pixels_per_second": float(probability_map.size / max(prediction_seconds, 1e-9)),
            "source_only_twin_training_identity_sha256": source_summary["training_identity_sha256"],
        }
        del model
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    smoke_chains = []
    integration_progress_path = output_root / "jobs" / "integration" / "progress.json"

    def smoke_integration_progress(event: Mapping[str, Any]) -> None:
        stage = str(event.get("stage", "smoke_integration"))
        atomic_json(integration_progress_path, {
            **dict(event), "schema_version": "4.0", "scope": "SMOKE",
            "status": str(event.get("status", "RUNNING")), "stage": stage, "phase": stage,
            "pid": os.getpid(), "alive": True, "heartbeat_unix": time.time(),
            "stdout_log": str(campaign / "stdout.log"), "stderr_log": str(campaign / "stderr.log"),
        })

    if run_smoke_integration:
        selected = next((arm for arm in selected_arms if arm["arm_id"] == "sensor:Hall_Pot_Core->TMR"), None)
        if selected is None:
            selected = selected_arms[0]
        smoke_chains = _run_smoke_prediction_score_bundle_chains(
            config=config, runtime=runtimes[str(selected["arm_id"])], arm=selected,
            final_models=final_models, frozen_models=frozen_models, output_root=output_root,
            families=selected_families, algorithms=selected_algorithms,
            progress_callback=smoke_integration_progress,
        )
        smoke_integration_progress({
            "stage": "smoke_complete", "status": "COMPLETE",
            "detail": "all_prediction_score_bundle_chains_committed",
            "completed_chains": len(smoke_chains),
            "expected_chains": len(selected_families) * max(1, len(tuple(a for a in ("source_only", "dann") if a in selected_algorithms))),
        })

    all_update_summaries = [row for row in runs if row["phase"] in {"source_warmup", "source_only_continuation", "da_continuation"}]
    updates_total = sum(int(row["updates"]) for row in all_update_summaries)
    seconds_total = sum(float(row["wall_seconds"]) for row in all_update_summaries)
    cache_bytes = _directory_size(campaign / "cache")
    budget_path = campaign / "matrix_budget.json"
    if not budget_path.is_file():
        raise FileNotFoundError("PECT pilot resource projection requires the preflight matrix_budget.json.")
    matrix_budget = json.loads(budget_path.read_text(encoding="utf-8"))
    from .planner import _phase_updates
    families_and_seeds = len(config.data["families"]) * len(config.data["downstream_seeds"])
    da_count = sum(method != "source_only" for method in config.data["algorithms"])
    main_phase_updates = {
        "source_warmup": sum(_phase_updates(config.data, group, "warmup") for group in roles["source_groups"]) * families_and_seeds,
        "source_only_continuation": sum(_phase_updates(config.data, group, "continuation") for group in roles["source_groups"]) * families_and_seeds,
        "da_continuation": sum(_phase_updates(config.data, group_by_id[str(arm["source_group_id"])], "continuation")
                               for arm in roles["arms"]) * families_and_seeds * da_count,
    }
    peak_cuda_bytes = int(torch.cuda.max_memory_allocated()) if str(device).startswith("cuda") else None
    resource_worksheet = _pilot_resource_worksheet(
        runs=runs, matrix_budget=matrix_budget,
        source_batch_size=int(config.data["training"]["source_batch_size"]),
        target_batch_size=int(config.data["training"]["target_batch_size"]),
        main_warmup_updates=int(config.data["training"]["warmup_updates"]),
        main_continuation_updates=int(config.data["training"]["continuation_updates"]),
        cache_bytes=cache_bytes,
        pilot_output_bytes=_directory_size(output_root, exclude_names=("pilot_report.json", "smoke_report.json")),
        peak_gpu_memory_bytes=peak_cuda_bytes,
        peak_cpu_memory_bytes=_peak_process_working_set_bytes(),
        prediction=prediction,
        phase_update_totals=main_phase_updates,
    )
    projected_train_hours = resource_worksheet["walltime_projection"]["projected_main_train_hours"]
    report = {
        "schema_version": "4.0",
        "status": "PASS",
        "scope": scope,
        "requested_config_fingerprint": config.fingerprint(),
        "source_identity": preflight_receipt.get("source_identity"),
        "git_commit": preflight_receipt.get("git_commit"),
        "pin_lock_fingerprint": preflight_receipt.get("pin_lock_fingerprint"),
        "contexts": [str(arm["arm_id"]) for arm in selected_arms],
        "training_final_states": len(final_models),
        "expected_final_states": len(selected_arms) * len(selected_families) * len(selected_algorithms),
        "optimizer_updates": updates_total,
        "measured_train_seconds": seconds_total,
        "seconds_per_update": seconds_total / max(1, updates_total),
        "projected_main_train_hours": projected_train_hours,
        "projection_excludes": ["source feature extraction", "source diagnostics", "sizing CV", "calibration", "scoring", "bundle build", "reporting"],
        "cache_bytes": cache_bytes,
        "peak_cuda_memory_bytes": peak_cuda_bytes if peak_cuda_bytes and peak_cuda_bytes > 0 else "UNKNOWN",
        "resource_worksheet": resource_worksheet,
        "target_scoring": bool(smoke_chains),
        "prediction_benchmark": prediction,
        "smoke_chains": smoke_chains,
        "runs": runs,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    expected_final_states = len(selected_arms) * len(selected_families) * len(selected_algorithms)
    if len(final_models) != expected_final_states:
        raise AssertionError(f"Bounded PECT {scope} wrote {len(final_models)} final states; expected {expected_final_states}.")
    smoke_algorithms = tuple(a for a in ("source_only", "dann") if a in selected_algorithms) or selected_algorithms[:1]
    expected_smoke_chains = len(selected_families) * len(smoke_algorithms)
    if run_smoke_integration and len(smoke_chains) != expected_smoke_chains:
        raise AssertionError(f"PECT smoke wrote {len(smoke_chains)} prediction-score-bundle chains; expected {expected_smoke_chains}.")
    report_path = output_root / "pilot_report.json" if scope == "PILOT" else output_root / "smoke_report.json"
    atomic_json(report_path, report)
    return report


__all__ = ["run_bounded_pilot", "PILOT_ARM_IDS"]
