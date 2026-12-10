"""Deterministic source-group DAG expansion for the frozen-JEPA PECT core."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Mapping, Sequence

try:
    from .providers import grid_epoch_update_count
except ImportError:
    from pipeline.providers import grid_epoch_update_count


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _phase_updates(data: Mapping[str, Any], group: Mapping[str, Any], phase: str) -> int:
    training = data["training"]
    stride = int(training["grid_stride"])
    if not stride:
        key = "warmup_updates" if phase == "warmup" else "continuation_updates"
        return int(training[key])
    epochs = int(training["warmup_epochs"] if phase == "warmup" else training["continuation_epochs"])
    return grid_epoch_update_count(len(group["source_fit_files"]), stride,
                                   int(training["source_batch_size"]), epochs)


def expand_dag(config: Any, roles: Mapping[str, Any]) -> Dict[str, Any]:
    """Expand all core jobs and their immutable dependencies without executing them."""
    data = config.data if hasattr(config, "data") else dict(config)
    families: Sequence[str] = data["families"]
    algorithms: Sequence[str] = data["algorithms"]
    seeds: Sequence[int] = data["downstream_seeds"]
    groups = list(roles["source_groups"])
    arms = list(roles["arms"])
    group_by_id = {str(group["source_group_id"]): group for group in groups}
    if len(group_by_id) != len(groups):
        raise ValueError("PECT source-group IDs must be unique.")
    arm_by_id = {str(arm["arm_id"]): arm for arm in arms}
    if len(arm_by_id) != len(arms):
        raise ValueError("PECT arm IDs must be unique.")

    jobs: Dict[str, Dict[str, Any]] = {}
    validation_roles = (lambda group: {"source_selection_files": group["source_selection_files"]}
                        if int(data["training"]["grid_stride"]) > 0 else {})
    validation_contract = ({"checkpoint_selection": "mean_source_selection_pixel_pr_auc",
                            "validation_frequency": "every_source_epoch",
                            "target_inputs": False, "target_labels": False}
                           if int(data["training"]["grid_stride"]) > 0 else {})

    def add(stage: str, identity: Mapping[str, Any], dependencies: Iterable[str] = (), **extra: Any) -> str:
        deps = sorted(set(dependencies))
        missing = [dependency for dependency in deps if dependency not in jobs]
        if missing:
            raise ValueError(f"DAG job {stage} references missing dependencies: {missing}")
        payload = {"schema_version": "4.0", "stage": stage, **dict(identity)}
        job_id = f"{stage}:{_digest(payload)[:20]}"
        if job_id in jobs:
            raise ValueError(f"Duplicate PECT DAG job identity: {job_id}")
        jobs[job_id] = {
            "job_id": job_id,
            **payload,
            "dependencies": deps,
            "access_contract": extra.pop("access_contract", {}),
            **extra,
        }
        return job_id

    preflight = add("metadata_preflight", {"profile": "reuse_frozen_jepa_v4"},
                    access_contract={"target_labels": False, "jepa_tensors": False})
    pin_jobs: Dict[str, str] = {}
    for cohort, pin in sorted(data["pretrained_models"].items()):
        pin_jobs[cohort] = add("pin_integrity", {"cohort": cohort, "candidate_id": pin["candidate_id"], "sha256": pin["sha256"]},
                               [preflight], access_contract={"checkpoint_tensor_load": False})

    reference_jobs: Dict[str, str] = {}
    for source_group in groups:
        source_group_id = str(source_group["source_group_id"])
        reference_jobs[source_group_id] = add(
            "source_reference",
            {"source_group_id": source_group_id, "source_role_fingerprint": source_group["source_role_fingerprint"],
             "reference_id": "source-fixed-v1"},
            [preflight],
            role_ids={"source_fit_files": source_group["source_fit_files"]},
            access_contract={"target_inputs": False, "labels": False},
        )

    source_feature_jobs: Dict[tuple[str, str], str] = {}
    required_cohorts = sorted({"restricted" if family == "jepa_restricted" else "full"
                               for family in families if family != "direct"})
    for source_group in groups:
        source_group_id = str(source_group["source_group_id"])
        for cohort in required_cohorts:
            source_feature_jobs[(source_group_id, cohort)] = add(
                "source_latent_features",
                {"source_group_id": source_group_id, "cohort": cohort,
                 "source_role_fingerprint": source_group["source_role_fingerprint"]},
                [reference_jobs[source_group_id], pin_jobs[cohort]],
                role_ids={"source_fit_files": source_group["source_fit_files"]},
                access_contract={"allowed_roles": ["source_fit"], "labels": False},
            )

    target_feature_jobs: Dict[tuple[str, str], str] = {}
    for arm in arms:
        arm_id = str(arm["arm_id"])
        source_group_id = str(arm["source_group_id"])
        for cohort in required_cohorts:
            target_feature_jobs[(arm_id, cohort)] = add(
                "target_adapt_features",
                {"arm_id": arm_id, "source_group_id": source_group_id, "cohort": cohort,
                 "role_fingerprint": arm["role_fingerprint"]},
                [reference_jobs[source_group_id], pin_jobs[cohort]],
                role_ids={"target_adapt_files": arm["target_adapt_files"]},
                access_contract={"allowed_roles": ["target_adapt"], "target_labels": False},
            )

    warmups: Dict[tuple[str, str, int], str] = {}
    source_finals: Dict[tuple[str, str, int], str] = {}
    for source_group in groups:
        group_id = str(source_group["source_group_id"])
        for family in families:
            feature_deps = []
            if family == "jepa_restricted":
                feature_deps = [source_feature_jobs[(group_id, "restricted")]]
            elif family == "jepa_full":
                feature_deps = [source_feature_jobs[(group_id, "full")]]
            for seed in seeds:
                identity = {"source_group_id": group_id, "family_id": family,
                            "downstream_seed": int(seed),
                            "source_role_fingerprint": source_group["source_role_fingerprint"]}
                warmups[(group_id, family, int(seed))] = add(
                    "source_warmup", identity,
                    [reference_jobs[group_id], *feature_deps],
                    role_ids={"source_fit_files": source_group["source_fit_files"],
                              **validation_roles(source_group)},
                    stream_ids={"source": _digest([group_id, int(seed), "source_warmup"]),
                                "target": None},
                    updates=_phase_updates(data, source_group, "warmup"),
                    access_contract={"source_labels": True, "target_inputs": False,
                                     **validation_contract},
                )
                source_finals[(group_id, family, int(seed))] = add(
                    "source_only_continuation", identity,
                    [warmups[(group_id, family, int(seed))]],
                    role_ids={"source_fit_files": source_group["source_fit_files"],
                              **validation_roles(source_group)},
                    stream_ids={"source": _digest([group_id, int(seed), "source_continuation"]),
                                "target": None},
                    updates=_phase_updates(data, source_group, "continuation"),
                    optimizer_policy="reset_from_shared_warmup",
                    access_contract={"source_labels": True, "target_inputs": False,
                                     **validation_contract},
                )

    da_finals: Dict[tuple[str, str, str, int], str] = {}
    for arm in arms:
        arm_id = str(arm["arm_id"])
        group_id = str(arm["source_group_id"])
        for family in families:
            feature_deps = []
            cohort = None
            if family == "jepa_restricted":
                cohort = "restricted"
                feature_deps = [source_feature_jobs[(group_id, cohort)], target_feature_jobs[(arm_id, cohort)]]
            elif family == "jepa_full":
                cohort = "full"
                feature_deps = [source_feature_jobs[(group_id, cohort)], target_feature_jobs[(arm_id, cohort)]]
            for seed in seeds:
                warmup_id = warmups[(group_id, family, int(seed))]
                for algorithm in algorithms:
                    if algorithm == "source_only":
                        continue
                    identity = {"arm_id": arm_id, "source_group_id": group_id,
                                "family_id": family, "algorithm": algorithm,
                                "downstream_seed": int(seed),
                                "role_fingerprint": arm["role_fingerprint"],
                                "source_role_fingerprint": arm["source_role_fingerprint"]}
                    da_finals[(arm_id, family, algorithm, int(seed))] = add(
                        "da_continuation", identity,
                        [warmup_id, *feature_deps],
                        role_ids={"source_fit_files": arm["source_fit_files"],
                                  **validation_roles(group_by_id[group_id]),
                                  "target_adapt_files": arm["target_adapt_files"]},
                        stream_ids={"source": _digest([group_id, int(seed), "source_continuation"]),
                                    "target": _digest([group_id, arm_id, int(seed), "target_adapt"])},
                        updates=_phase_updates(data, group_by_id[group_id], "continuation"),
                        optimizer_policy="reset_from_shared_warmup",
                        access_contract={"source_labels": True, "target_roles": ["target_adapt"],
                                         "target_labels": False, "query_or_eval_inputs": False,
                                         **validation_contract},
                    )

    sizer_jobs: Dict[tuple[str, str, int | None], str] = {}
    for source_group in groups:
        group_id = str(source_group["source_group_id"])
        for family in families:
            family_seeds: Sequence[int | None] = seeds if family == "direct" else (None,)
            for seed in family_seeds:
                if family == "direct":
                    model_dep = source_finals[(group_id, family, int(seed))]
                else:
                    cohort = "restricted" if family == "jepa_restricted" else "full"
                    model_dep = source_feature_jobs[(group_id, cohort)]
                sizer_jobs[(group_id, family, seed)] = add(
                    "fixed_sizing_reference",
                    {"source_group_id": group_id, "family_id": family, "downstream_seed": seed,
                     "recipe": "fixed_source_reference_cad_jitter"},
                    [model_dep, reference_jobs[group_id]],
                    role_ids={"source_fit_files": source_group["source_fit_files"]},
                    access_contract={"annotation_role": "source_fit", "specimen_scope": ["Corrosion"],
                                     "target_inputs": False, "target_labels": False},
                )

    final_state_jobs: Dict[tuple[str, str, str, int], str] = {}
    calibration_jobs: Dict[tuple[str, str, str, int], str] = {}
    for group_id, family, seed in source_finals:
        state_identity = {"source_group_id": group_id, "family_id": family,
                          "algorithm": "source_only", "downstream_seed": seed}
        final_state_jobs[(group_id, family, "source_only", seed)] = source_finals[(group_id, family, seed)]
        calibration_jobs[(group_id, family, "source_only", seed)] = add(
            "source_calibration", state_identity,
            [source_finals[(group_id, family, seed)]],
            role_ids={"source_calibration_files": group_by_id[group_id]["source_calibration_files"]},
            access_contract={"source_inputs": True, "labels": False, "target_inputs": False},
        )
    for arm in arms:
        arm_id = str(arm["arm_id"])
        group_id = str(arm["source_group_id"])
        for family in families:
            for seed in seeds:
                for algorithm in algorithms:
                    if algorithm == "source_only":
                        continue
                    state_id = da_finals[(arm_id, family, algorithm, int(seed))]
                    key = (arm_id, family, algorithm, int(seed))
                    final_state_jobs[key] = state_id
                    calibration_jobs[key] = add(
                        "source_calibration",
                        {"arm_id": arm_id, "source_group_id": group_id, "family_id": family,
                         "algorithm": algorithm, "downstream_seed": int(seed),
                         "role_fingerprint": arm["role_fingerprint"]},
                        [state_id],
                        role_ids={"source_calibration_files": arm["source_calibration_files"]},
                        access_contract={"source_inputs": True, "labels": False, "target_inputs": False},
                    )

    tta_selection_jobs: Dict[tuple[str, str, int], str] = {}
    if config.data["tta"]["enabled"]:
        for group_id, family, seed in source_finals:
            selection_key = (group_id, family, int(seed))
            tta_selection_jobs[selection_key] = add(
                "tta_hyperparameter_selection",
                {"source_group_id": group_id, "family_id": family,
                 "algorithm": "source_only", "downstream_seed": int(seed),
                 "candidate_learning_rates": config.data["tta"]["candidate_learning_rates"],
                 "candidate_batch_sizes": config.data["tta"]["candidate_batch_sizes"],
                 "candidate_updates_per_scan": config.data["tta"]["candidate_updates_per_scan"]},
                [source_finals[(group_id, family, int(seed))],
                 calibration_jobs[(group_id, family, "source_only", int(seed))]],
                role_ids={"source_selection_files": group_by_id[group_id]["source_selection_files"],
                          "source_calibration_files": group_by_id[group_id]["source_calibration_files"]},
                access_contract={"selection_inputs": "source_selection_only", "labels": "after_prediction_commit",
                                 "target_inputs": False, "initial_state": "source_only", "jepa_trainable": False},
            )

    predictions = []
    scoring = []
    for arm in arms:
        arm_id = str(arm["arm_id"])
        group_id = str(arm["source_group_id"])
        for family in families:
            for algorithm in algorithms:
                for seed in seeds:
                    key = (group_id, family, algorithm, int(seed)) if algorithm == "source_only" else (arm_id, family, algorithm, int(seed))
                    model_job = final_state_jobs[key]
                    calibration_job = calibration_jobs[key]
                    size_seed = int(seed) if family == "direct" else None
                    dependencies = [model_job, calibration_job, sizer_jobs[(group_id, family, size_seed)]]
                    cohort = "restricted" if family == "jepa_restricted" else "full" if family == "jepa_full" else None
                    if cohort:
                        dependencies.append(pin_jobs[cohort])
                    prediction_id = add(
                        "locked_prediction",
                        {"arm_id": arm_id, "source_group_id": group_id, "family_id": family,
                         "algorithm": algorithm, "downstream_seed": int(seed),
                         "role_fingerprint": arm["role_fingerprint"]},
                        dependencies,
                        role_ids={"target_eval_files": arm["target_eval_files"],
                                  "target_query_files": arm["target_query_files"]},
                        access_contract={"target_inputs": ["target_eval", "target_query"],
                                         "target_labels": False, "model_locked": True},
                    )
                    score_id = add(
                        "artifact_scoring",
                        {"prediction_job_id": prediction_id, "arm_id": arm_id,
                         "family_id": family, "algorithm": algorithm, "downstream_seed": int(seed)},
                        [prediction_id],
                        role_ids={"target_eval_files": arm["target_eval_files"]},
                        access_contract={"target_labels": "after_prediction_commit_only", "model_loading": False},
                    )
                    predictions.append(prediction_id)
                    scoring.append(score_id)
                    if config.data["tta"]["enabled"] and algorithm == "source_only":
                        for mode in config.data["tta"]["modes"]:
                            tta_dependencies = dependencies + [tta_selection_jobs[(group_id, family, int(seed))]]
                            tta_prediction_id = add(
                                "tta_prediction",
                                {"arm_id": arm_id, "source_group_id": group_id, "family_id": family,
                                 "algorithm": "source_only", "evaluation_variant": f"affine_{mode}",
                                 "mode": mode, "downstream_seed": int(seed),
                                 "role_fingerprint": arm["role_fingerprint"]},
                                tta_dependencies,
                                role_ids={"target_eval_files": arm["target_eval_files"]},
                                access_contract={"target_inputs": ["target_eval"], "target_labels": False,
                                                 "initial_state": "source_only_per_scan", "adaptable": "downstream_head_norm_only",
                                                 "jepa_trainable": False, "episodic_reset": True,
                                                 "prediction_order": "online predicts before update",
                                                 "information_boundary": "complete scan features available before coordinate batches"},
                            )
                            tta_score_id = add(
                                "artifact_scoring",
                                {"prediction_job_id": tta_prediction_id, "arm_id": arm_id,
                                 "family_id": family, "algorithm": "source_only",
                                 "evaluation_variant": f"affine_{mode}", "downstream_seed": int(seed)},
                                [tta_prediction_id],
                                role_ids={"target_eval_files": arm["target_eval_files"]},
                                access_contract={"target_labels": "after_prediction_commit_only", "model_loading": False},
                            )
                            predictions.append(tta_prediction_id)
                            scoring.append(tta_score_id)

    stage_counts: Dict[str, int] = {}
    for job in jobs.values():
        stage_counts[job["stage"]] = stage_counts.get(job["stage"], 0) + 1
    expected = {
        "source_warmup": len(groups) * len(families) * len(seeds),
        "source_only_continuation": len(groups) * len(families) * len(seeds),
        "da_continuation": len(arms) * len(families) * sum(a != "source_only" for a in algorithms) * len(seeds),
        "fixed_sizing_reference": len(groups) * (len(families) +
            sum(f == "direct" for f in families) * (len(seeds) - 1)),
        "locked_prediction": len(arms) * len(families) * len(algorithms) * len(seeds),
        "artifact_scoring": len(arms) * len(families) * len(algorithms) * len(seeds),
    }
    if config.data["tta"]["enabled"]:
        expected["tta_hyperparameter_selection"] = len(source_finals)
        expected["tta_prediction"] = len(arms) * len(families) * len(seeds) * len(config.data["tta"]["modes"])
        expected["artifact_scoring"] += expected["tta_prediction"]
    for stage, count in expected.items():
        if stage_counts.get(stage, 0) != count:
            raise AssertionError(f"PECT DAG {stage} count={stage_counts.get(stage, 0)}, expected {count}.")

    for job in jobs.values():
        for dependency in job["dependencies"]:
            if dependency not in jobs:
                raise AssertionError(f"Dangling PECT DAG dependency: {job['job_id']} -> {dependency}")
    return {
        "schema_version": "4.0",
        "profile": "reuse_frozen_jepa_v4",
        "jobs": list(jobs.values()),
        "job_count": len(jobs),
        "stage_counts": dict(sorted(stage_counts.items())),
        "prediction_job_ids": predictions,
        "scoring_job_ids": scoring,
        "status": "DAG_EXPANDED_NOT_EXECUTED",
        "execution_supported": False,
    }


__all__ = ["expand_dag"]
