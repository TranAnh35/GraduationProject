"""Fixed-reference source readouts and geometry controls for PECT."""
from __future__ import annotations

from .progress import activity, model_label, progress, set_context, transfer_label

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

try:
    from ..models.legacy_inference import compute_module_state_sha256
    from ..pipeline.features import load_pinned_frozen_jepa
    from ..pipeline.runner import _slug
    from ..pipeline.providers import CoordinateTrace
    from ..pipeline.runtime import ContextRuntime
    from ..pipeline.training import model_from_payload
    from .artifacts import atomic_json, project_root
except ImportError:
    from models.legacy_inference import compute_module_state_sha256
    from pipeline.features import load_pinned_frozen_jepa
    from pipeline.runner import _slug
    from pipeline.providers import CoordinateTrace
    from pipeline.runtime import ContextRuntime
    from pipeline.training import model_from_payload
    from pipeline.artifacts import atomic_json, project_root


FEATURE_CAPS = {"positive_per_scan": 2048, "negative_per_scan": 4096}
RAW_CAPS = {"positive_per_scan": 256, "negative_per_scan": 512}
NORMAL_MEMORY_CAP = 8192
FEATURE_SELECTION_GRID_STRIDE = 5
RAW_SELECTION_GRID_STRIDE = 9
KNN_REFERENCE_SAMPLE_CAP = 1024
KNN_QUERY_SAMPLE_CAP = 2048


def _seed(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()[:8], "big")


def _artifact_hashes(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "source_diagnostics_receipt.json":
            result[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _sample_indices(labels: np.ndarray, *, role: str, group_id: str, scan_id: str, seed: int,
                    raw_control: bool = False) -> np.ndarray:
    if role == "source_selection":
        stride = RAW_SELECTION_GRID_STRIDE if raw_control else FEATURE_SELECTION_GRID_STRIDE
        rows = np.arange(0, 270, stride, dtype=np.int64)
        cols = np.arange(0, 270, stride, dtype=np.int64)
        return (rows[:, None] * 270 + cols[None, :]).reshape(-1)
    rng = np.random.default_rng(_seed(group_id, scan_id, seed, role, "v4_source_diagnostics"))
    caps = RAW_CAPS if raw_control else FEATURE_CAPS
    selected: list[np.ndarray] = []
    for label, cap in ((1, caps["positive_per_scan"]), (0, caps["negative_per_scan"])):
        candidates = np.flatnonzero(labels == label)
        count = min(int(cap), int(candidates.size))
        if count:
            selected.append(rng.choice(candidates, size=count, replace=False))
    if not selected:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate(selected).astype(np.int64, copy=False))


def _metrics(y: np.ndarray, score: np.ndarray) -> dict[str, Any]:
    target = np.asarray(y, dtype=np.int8).reshape(-1)
    values = np.asarray(score, dtype=np.float64).reshape(-1)
    support = {"positive": int(np.sum(target == 1)), "negative": int(np.sum(target == 0)), "total": int(target.size)}
    result: dict[str, Any] = {"support": support, "prevalence": float(np.mean(target)) if target.size else None}
    if target.size == 0 or support["positive"] == 0 or support["negative"] == 0 or not np.isfinite(values).all():
        result.update({"status": "NA", "reason": "EMPTY_OR_SINGLE_CLASS_OR_NONFINITE_SUPPORT", "average_precision": None, "roc_auc": None})
        return result
    result.update({"status": "FINITE", "average_precision": float(average_precision_score(target, values)),
                   "roc_auc": float(roc_auc_score(target, values))})
    return result


def _trace_batch(runtime: ContextRuntime, family: str, role: str, scan_id: str, indices: np.ndarray,
                 seed: int, *, raw_control: bool = False, stage: str = "source_diagnostics",
                 label_purpose: str = "source_diagnostic") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = (indices // 270).astype(np.int64)
    cols = (indices % 270).astype(np.int64)
    provider = runtime.provider(family, role, stage)
    trace = CoordinateTrace(
        source_group_id=runtime.source_group_id, downstream_seed=int(seed),
        phase="source_diagnostics", update=0,
        scan_ids=tuple(scan_id for _ in range(len(indices))),
        rows=tuple(map(int, rows)), cols=tuple(map(int, cols)),
    )
    batch = provider.batch(trace, labels=True, label_purpose=label_purpose)
    x = batch["x"].detach().cpu().numpy().astype(np.float32, copy=False)
    y = batch["y"].detach().cpu().numpy().astype(np.int8, copy=False).reshape(-1)
    if raw_control:
        x = x.reshape(x.shape[0], -1)
    return x, y, indices


def _valid_source_sample_batch(x: np.ndarray, y: np.ndarray) -> bool:
    """Accept latent vectors, flattened raw controls, and either Direct raw patch layout."""
    values = np.asarray(x)
    labels = np.asarray(y).reshape(-1)
    valid_shape = (values.ndim == 2
                   or (values.ndim == 3 and tuple(values.shape[1:]) == (25, 128))
                   or (values.ndim == 4 and tuple(values.shape[1:3]) == (5, 5)
                       and values.shape[3] == 128))
    return bool(valid_shape and values.shape[0] == labels.size
                and np.isfinite(values).all() and np.isfinite(labels).all())


def _scan_samples(runtime: ContextRuntime, family: str, role: str, scan_ids: tuple[str, ...], seed: int,
                  *, raw_control: bool = False, encoder: torch.nn.Module | None = None,
                  device: str = "cpu", stage: str = "source_diagnostics",
                  label_purpose: str = "source_diagnostic") -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ledger: list[dict[str, Any]] = []
    for scan_id in scan_ids:
        role_name = "source_fit" if role == "source_fit" else "source_selection"
        mask = runtime.annotation_resolver.resolve(scan_id, role=role_name, purpose="source_diagnostic")
        flat_y = np.asarray(mask, dtype=np.uint8).reshape(-1)
        indices = _sample_indices(flat_y, role=role_name, group_id=runtime.source_group_id,
                                  scan_id=scan_id, seed=seed, raw_control=raw_control)
        if not indices.size:
            ledger.append({"scan_id": scan_id, "role": role_name, "sampled_coordinates": 0,
                           "positive": 0, "negative": 0, "reason": "NO_VALID_CLASS_SUPPORT"})
            continue
        x, y, _ = _trace_batch(runtime, family, role_name, scan_id, indices, seed,
                                raw_control=raw_control, stage=stage, label_purpose=label_purpose)
        if encoder is not None and not raw_control:
            encoder.eval()
            with torch.inference_mode():
                features = encoder.forward_features(torch.from_numpy(x).to(device=device, dtype=torch.float32))
            x = features.detach().cpu().numpy().astype(np.float32, copy=False)
        if not _valid_source_sample_batch(x, y):
            raise FloatingPointError(f"PECT source diagnostic received invalid samples: {scan_id}")
        xs.append(x)
        ys.append(y)
        ledger.append({"scan_id": scan_id, "role": role_name, "sampled_coordinates": int(y.size),
                       "positive": int(np.sum(y == 1)), "negative": int(np.sum(y == 0)),
                       "sampling_caps": RAW_CAPS if raw_control else FEATURE_CAPS if role_name == "source_fit" else {
                           "fixed_grid_stride": FEATURE_SELECTION_GRID_STRIDE,
                           "coordinates_per_scan": int(indices.size),
                       }})
    if not xs:
        return np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.int8), ledger
    return np.concatenate(xs), np.concatenate(ys), ledger


def _effective_rank(features: np.ndarray) -> dict[str, Any]:
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or not np.isfinite(x).all():
        return {"status": "NA", "reason": "INSUFFICIENT_OR_NONFINITE_FEATURES", "effective_rank": None}
    variance = np.var(x, axis=0)
    covariance = np.cov(x, rowvar=False)
    eig = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
    total = float(eig.sum())
    probs = eig / total if total > 0 else np.zeros_like(eig)
    effective_rank = float(np.exp(-np.sum(probs[probs > 0] * np.log(probs[probs > 0])))) if total > 0 else 0.0
    return {"status": "FINITE", "variance_mean": float(np.mean(variance)),
            "variance_min": float(np.min(variance)), "variance_max": float(np.max(variance)),
            "effective_rank": effective_rank, "constant_feature_count": int(np.sum(variance <= 1e-12))}


def _normal_scores(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray,
                   group_id: str, seed: int) -> dict[str, Any]:
    normal = np.asarray(train_x[train_y == 0], dtype=np.float64)
    if normal.shape[0] > NORMAL_MEMORY_CAP:
        rng = np.random.default_rng(_seed(group_id, seed, "normal_memory_cap"))
        normal = normal[np.sort(rng.choice(normal.shape[0], NORMAL_MEMORY_CAP, replace=False))]
    if normal.shape[0] < 2 or not test_x.size:
        return {"memory_cap": NORMAL_MEMORY_CAP, "source_normal_count": int(normal.shape[0]),
                "mahalanobis": {"status": "NA", "reason": "INSUFFICIENT_SOURCE_NORMALS"},
                "knn": {"status": "NA", "reason": "INSUFFICIENT_SOURCE_NORMALS"}}
    try:
        estimator = LedoitWolf().fit(normal)
        delta = np.asarray(test_x, dtype=np.float64) - estimator.location_
        maha = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", delta, estimator.precision_, delta), 0.0))
        maha_row = _metrics(test_y, maha)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        maha_row = {"status": "NA", "reason": f"COVARIANCE_FIT_FAILED:{type(exc).__name__}"}
    knn_reference = normal
    if len(knn_reference) > KNN_REFERENCE_SAMPLE_CAP:
        rng = np.random.default_rng(_seed(group_id, seed, "knn_reference_sample"))
        knn_reference = knn_reference[np.sort(rng.choice(len(knn_reference), KNN_REFERENCE_SAMPLE_CAP, replace=False))]
    query_indices = np.arange(len(test_x), dtype=np.int64)
    if len(query_indices) > KNN_QUERY_SAMPLE_CAP:
        rng = np.random.default_rng(_seed(group_id, seed, "knn_query_sample"))
        query_indices = np.sort(rng.choice(len(query_indices), KNN_QUERY_SAMPLE_CAP, replace=False))
    knn = np.empty(len(query_indices), dtype=np.float64)
    for start in range(0, len(query_indices), 256):
        selected = query_indices[start:start + 256]
        distance = cdist(np.asarray(test_x[selected], dtype=np.float64), knn_reference, metric="euclidean")
        knn[start:start + len(distance)] = np.min(distance, axis=1)
    return {"source_normal_ids": "S-fit only", "source_normal_count": int(normal.shape[0]),
            "memory_cap": NORMAL_MEMORY_CAP, "mahalanobis": maha_row,
            "knn_reference_sample_count": int(len(knn_reference)),
            "knn_query_sample_count": int(len(query_indices)), "knn_reference_sample_cap": KNN_REFERENCE_SAMPLE_CAP,
            "knn_query_sample_cap": KNN_QUERY_SAMPLE_CAP,
            "knn": _metrics(test_y[query_indices], knn)}


def _load_source_model(campaign: Path, group_id: str, family: str, seed: int, device: str):
    job_key = f"source_groups/{_slug(group_id)}/{family}/seed{seed}/source_only_continuation"
    state_path = campaign / "jobs" / _slug(job_key) / "final_model.pt"
    payload = torch.load(state_path, map_location="cpu", weights_only=False)
    model = model_from_payload(family, "source_only", payload)
    if compute_module_state_sha256(model) != payload.get("model_state_sha256"):
        raise ValueError(f"PECT source diagnostic state hash mismatch: {state_path}")
    return model.to(device).eval(), payload, state_path


def _geometry_diagnostics(runtime: ContextRuntime, group_id: str, seed: int) -> dict[str, Any]:
    source_ids = tuple(sorted(map(str, runtime.source_fit_ids)))
    selection_ids = tuple(sorted(map(str, runtime.source_group.get("source_selection_files", ()))))
    fit_x, fit_y, fit_ledger = [], [], []
    for scan_id in source_ids:
        mask = runtime.annotation_resolver.resolve(scan_id, role="source_fit", purpose="source_diagnostic")
        indices = _sample_indices(np.asarray(mask).reshape(-1), role="source_fit", group_id=group_id,
                                  scan_id=scan_id, seed=seed)
        rows, cols = indices // 270, indices % 270
        coordinates = np.column_stack([rows / 270.0, cols / 270.0, (rows / 270.0) ** 2,
                                       (cols / 270.0) ** 2, (rows * cols) / float(270 * 270)])
        fit_x.append(coordinates.astype(np.float32))
        fit_y.append(np.asarray(mask).reshape(-1)[indices].astype(np.int8))
        fit_ledger.append({"scan_id": scan_id, "sample_count": int(len(indices))})
    train_x, train_y = np.concatenate(fit_x), np.concatenate(fit_y)
    coord_model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced",
                                                                      solver="lbfgs", max_iter=1000))
    coord_model.fit(train_x, train_y)
    coord_rows = []
    for scan_id in selection_ids:
        mask = runtime.annotation_resolver.resolve(scan_id, role="source_selection", purpose="source_diagnostic")
        indices = _sample_indices(np.asarray(mask).reshape(-1), role="source_selection", group_id=group_id,
                                  scan_id=scan_id, seed=seed)
        rows, cols = indices // 270, indices % 270
        coords = np.column_stack([rows / 270.0, cols / 270.0, (rows / 270.0) ** 2,
                                  (cols / 270.0) ** 2, (rows * cols) / float(270 * 270)])
        score = coord_model.decision_function(coords)
        coord_rows.append({"scan_id": scan_id, "metadata": runtime.scan_by_id[scan_id]["metadata"],
                           "metrics": _metrics(np.asarray(mask).reshape(-1)[indices], score)})
    specimens = sorted({str(runtime.scan_by_id[scan_id]["metadata"]["specimen"]) for scan_id in source_ids})
    templates: dict[str, np.ndarray] = {}
    for specimen in specimens:
        masks = [runtime.annotation_resolver.resolve(scan_id, role="source_fit", purpose="source_diagnostic")
                 for scan_id in source_ids if str(runtime.scan_by_id[scan_id]["metadata"]["specimen"]) == specimen]
        templates[specimen] = np.mean(np.stack(masks).astype(np.float32), axis=0)
    template_rows = []
    for scan_id in selection_ids:
        specimen = str(runtime.scan_by_id[scan_id]["metadata"]["specimen"])
        mask = runtime.annotation_resolver.resolve(scan_id, role="source_selection", purpose="source_diagnostic")
        indices = _sample_indices(np.asarray(mask).reshape(-1), role="source_selection", group_id=group_id,
                                  scan_id=scan_id, seed=seed)
        template_rows.append({"scan_id": scan_id, "specimen": specimen,
                              "metrics": _metrics(np.asarray(mask).reshape(-1)[indices], templates[specimen].reshape(-1)[indices])})
    return {
        "coordinate_lr": {"recipe": "[r/H,c/W,r2,c2,rc] + LR(C1)", "source_fit_ledger": fit_ledger,
                          "source_selection": coord_rows},
        "source_specimen_template": {"recipe": "mean S-fit mask by known specimen",
                                     "known_specimen_assumption": True, "source_fit_ids": list(source_ids),
                                     "source_selection": template_rows},
    }


def run_source_diagnostics(
    config: Any, campaign_root: str | Path, inventory: Mapping[str, Any], roles: Mapping[str, Any],
    preflight_receipt: Mapping[str, Any], training_receipt: Mapping[str, Any], *, resume: bool = False,
) -> dict[str, Any]:
    if training_receipt.get("status") != "TRAINING_COMPLETE":
        raise ValueError("PECT source diagnostics require a completed training matrix.")
    if preflight_receipt.get("status") != "PASS" or preflight_receipt.get("requested_config_fingerprint") != config.fingerprint():
        raise ValueError("PECT source diagnostics require matching preflight identities.")
    campaign = Path(campaign_root).resolve()
    output = campaign / "main" / "diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    receipt_path = output / "source_diagnostics_receipt.json"
    receipt_identity = {"config_fingerprint": config.fingerprint(), "source_identity": training_receipt["source_identity"],
                        "role_fingerprint": preflight_receipt["role_fingerprint"],
                        "pin_lock_fingerprint": preflight_receipt["pin_lock_fingerprint"]}
    if receipt_path.is_file():
        previous = json.loads(receipt_path.read_text(encoding="utf-8"))
        if previous.get("identity") != receipt_identity or previous.get("artifact_sha256") != _artifact_hashes(output):
            raise ValueError("PECT source diagnostic receipt identity mismatch.")
        return previous
    if output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(f"Partial PECT source diagnostics exist; pass --resume: {output}")
    project, device = project_root().resolve(), str(config.data["training"]["device"])
    required_cohorts = sorted({"restricted" if family == "jepa_restricted" else "full"
                               for family in config.data["families"] if family != "direct"})
    frozen = {cohort: load_pinned_frozen_jepa(config, cohort, project_root=project,
                                               campaign_root=campaign, device=device)
               for cohort in progress(required_cohorts, desc="Load JEPA checkpoints", unit="checkpoint", leave=False)}
    exposure = json.loads((campaign / "pretraining_exposure.json").read_text(encoding="utf-8"))
    exposure_by_scan = {(str(row["scan_id"]), str(row["cohort"])): row for row in exposure.get("by_scan", [])}
    diagnostic_rows: list[dict[str, Any]] = []
    geometry_rows: list[dict[str, Any]] = []
    for group in progress(roles["source_groups"], desc="Source diagnostics", unit="group"):
        group_id = str(group["source_group_id"])
        runtime = ContextRuntime(config, inventory, group, None, project_root=project,
                                   campaign_root=campaign, device=device, frozen_models=frozen)
        geometry = _geometry_diagnostics(runtime, group_id, int(config.data["downstream_seeds"][0]))
        atomic_json(output / "geometry" / f"{_slug(group_id)}.json", {"source_group_id": group_id, **geometry})
        geometry_rows.append({"source_group_id": group_id, **geometry})
        raw_control_reference: dict[str, Any] | None = None
        raw_control_seed = int(config.data["downstream_seeds"][0])
        for family in config.data["families"]:
            set_context(Model=model_label(family), Source=transfer_label(group_id), Task="Source diagnostics", File="")
            if family == "direct":
                cohort = None
                seeds: list[int | None] = list(map(int, config.data["downstream_seeds"]))
            else:
                cohort = "restricted" if family == "jepa_restricted" else "full"
                seeds = [None]
            for seed_value in seeds:
                seed = int(seed_value if seed_value is not None else config.data["downstream_seeds"][0])
                model = None
                feature_state_sha = frozen[cohort].state_sha256 if cohort else None
                model_state_sha = None
                state_path = None
                if family == "direct":
                    model, payload, state_path = _load_source_model(campaign, group_id, family, seed, device)
                    feature_state_sha = compute_module_state_sha256(model.encoder)
                    model_state_sha = payload["model_state_sha256"]
                try:
                    train_x, train_y, fit_ledger = _scan_samples(
                        runtime, family, "source_fit", tuple(sorted(map(str, group["source_fit_files"]))), seed,
                        encoder=model,
                        device=device,
                    )
                    select_x, select_y, selection_ledger = _scan_samples(
                        runtime, family, "source_selection", tuple(sorted(map(str, group["source_selection_files"]))), seed,
                        encoder=model,
                        device=device,
                    )
                    train_valid = train_x.shape[0] and np.unique(train_y).size == 2
                    readout: dict[str, Any]
                    if train_valid:
                        estimator = make_pipeline(StandardScaler(), LogisticRegression(
                            C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000,
                        ))
                        with activity("Fit source LR"):
                            estimator.fit(train_x, train_y)
                        train_scores = estimator.decision_function(train_x)
                        selection_scores = estimator.decision_function(select_x) if select_x.size else np.empty(0)
                        readout = {
                            "status": "FINITE", "recipe": "StandardScaler+LR(C=1,class_weight=balanced,solver=lbfgs,max_iter=1000)",
                            "source_fit": _metrics(train_y, train_scores),
                            "source_selection": _metrics(select_y, selection_scores),
                        }
                        selection_by_scan = []
                        cursor = 0
                        for entry in selection_ledger:
                            n = int(entry["sampled_coordinates"])
                            scan_ids = tuple(sorted(map(str, group["source_selection_files"])))
                            scan_id = str(entry["scan_id"])
                            y_scan = select_y[cursor:cursor + n]
                            s_scan = selection_scores[cursor:cursor + n]
                            cursor += n
                            exposure_row = exposure_by_scan.get((scan_id, cohort or ""), {})
                            selection_by_scan.append({
                                **entry, "metadata": runtime.scan_by_id[scan_id]["metadata"],
                                "pretraining_membership_status": exposure_row.get("pretrain_membership_status", "NOT_APPLICABLE"),
                                "metrics": _metrics(y_scan, s_scan),
                            })
                        readout["source_selection_by_scan"] = selection_by_scan
                        readout["source_fit_feature_rank_variance"] = _effective_rank(train_x)
                    else:
                        readout = {"status": "NA", "reason": "SOURCE_FIT_HAS_NO_TWO_CLASS_SUPPORT",
                                   "source_fit": _metrics(train_y, np.zeros_like(train_y, dtype=np.float32)),
                                   "source_selection": _metrics(select_y, np.zeros_like(select_y, dtype=np.float32))}
                    normal = _normal_scores(train_x, train_y, select_x, select_y, group_id, seed) if train_x.size else {
                        "memory_cap": NORMAL_MEMORY_CAP, "source_normal_count": 0,
                        "mahalanobis": {"status": "NA", "reason": "NO_SOURCE_FIT_FEATURES"},
                        "knn": {"status": "NA", "reason": "NO_SOURCE_FIT_FEATURES"},
                    }
                    row = {
                        "source_group_id": group_id, "family_id": family, "cohort": cohort or "direct",
                        "downstream_seed": seed_value, "feature_state_sha256": feature_state_sha,
                        "source_only_model_state_sha256": model_state_sha, "source_only_state_path": str(state_path) if state_path else None,
                        "source_reference_id": runtime.reference["identity"],
                        "role_fingerprint": group["source_role_fingerprint"],
        "sampling": {"source_fit_caps": FEATURE_CAPS,
                     "source_selection_grid_stride": FEATURE_SELECTION_GRID_STRIDE,
                     "source_selection_coordinates_per_scan": len(range(0, 270, FEATURE_SELECTION_GRID_STRIDE)) ** 2,
                                     "coordinate_seed_contract": "source_group_scan_downstream_seed_role_v1"},
                        "fit_ledger": fit_ledger, "selection_ledger": selection_ledger,
                        "native_feature_readout": readout, "normal_only": normal,
                        "representation_transfer_context": {
                            "pretraining_scope_record": exposure.get("scope_records", {}).get(cohort, {}) if cohort else None,
                            "source_group_id": group_id,
                            "source_exposure": [exposure_by_scan.get((scan_id, cohort or ""), {})
                                                for scan_id in sorted(map(str, group["source_fit_files"]))],
                            "target_input_used": False, "target_labels_used": False,
                        },
                    }
                    if raw_control_reference is None:
                        raw_x, raw_y, raw_ledger = _scan_samples(
                            runtime, "direct", "source_fit", tuple(sorted(map(str, group["source_fit_files"]))), raw_control_seed,
                            raw_control=True,
                        )
                        raw_test_x, raw_test_y, raw_test_ledger = _scan_samples(
                            runtime, "direct", "source_selection", tuple(sorted(map(str, group["source_selection_files"]))), raw_control_seed,
                            raw_control=True,
                        )
                        if raw_x.size and np.unique(raw_y).size == 2 and raw_test_x.size:
                            raw_model = make_pipeline(StandardScaler(), LogisticRegression(
                                C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000,
                            ))
                            raw_model.fit(raw_x, raw_y)
                            raw_readout = {"status": "FINITE", "representation": "raw_25x128_centre_flattened",
                                       "coordinate_seed": raw_control_seed, "sampling_caps": RAW_CAPS,
                                       "source_selection_grid_stride": RAW_SELECTION_GRID_STRIDE,
                                       "source_selection_coordinates_per_scan": len(range(0, 270, RAW_SELECTION_GRID_STRIDE)) ** 2,
                                           "source_fit": _metrics(raw_y, raw_model.decision_function(raw_x)),
                                           "source_selection": _metrics(raw_test_y, raw_model.decision_function(raw_test_x)),
                                           "source_fit_ledger": raw_ledger, "source_selection_ledger": raw_test_ledger}
                        else:
                            raw_readout = {"status": "NA", "reason": "RAW_CONTROL_SUPPORT_INSUFFICIENT",
                                           "coordinate_seed": raw_control_seed, "sampling_caps": RAW_CAPS,
                                           "source_selection_grid_stride": RAW_SELECTION_GRID_STRIDE,
                                           "source_selection_coordinates_per_scan": len(range(0, 270, RAW_SELECTION_GRID_STRIDE)) ** 2,
                                           "source_fit_ledger": raw_ledger, "source_selection_ledger": raw_test_ledger}
                        raw_control_reference = raw_readout
                        del raw_x, raw_y, raw_ledger, raw_test_x, raw_test_y, raw_test_ledger
                        if "raw_model" in locals():
                            del raw_model
                    row["raw_centre_waveform_lr_control"] = dict(raw_control_reference)
                    path = output / "spaces" / _slug(group_id) / family / f"seed{seed if family == 'direct' else 'pure_frozen'}" / "source_diagnostics.json"
                    atomic_json(path, row)
                    diagnostic_rows.append(row)
                finally:
                    if model is not None:
                        model.cpu()
                        del model
                    runtime.release_memory_cache()
        runtime.release_memory_cache()
        del runtime
    csv_path = output / "source_diagnostics_summary.csv"
    rows = []
    for row in diagnostic_rows:
        native = row["native_feature_readout"]
        normal = row["normal_only"]
        rows.append({
            "source_group_id": row["source_group_id"], "family_id": row["family_id"],
            "cohort": row["cohort"], "downstream_seed": row["downstream_seed"],
            "feature_state_sha256": row["feature_state_sha256"],
            "source_fit_ap": (native.get("source_fit") or {}).get("average_precision"),
            "source_fit_auc": (native.get("source_fit") or {}).get("roc_auc"),
            "source_selection_ap": (native.get("source_selection") or {}).get("average_precision"),
            "source_selection_auc": (native.get("source_selection") or {}).get("roc_auc"),
            "mahalanobis_selection_ap": (normal.get("mahalanobis") or {}).get("average_precision"),
            "knn_selection_ap": (normal.get("knn") or {}).get("average_precision"),
            "readout_status": native.get("status"),
            "raw_control_status": row["raw_centre_waveform_lr_control"].get("status"),
        })
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    expected_spaces = len(roles["source_groups"]) * (
        (len(config.data["downstream_seeds"]) if "direct" in config.data["families"] else 0)
        + sum(family != "direct" for family in config.data["families"])
    )
    expected_geometry = len(roles["source_groups"])
    receipt = {
        "schema_version": "4.0", "scope": "MAIN", "status": "COMPLETE", "identity": receipt_identity,
        "fixed_reference_space_count": len(diagnostic_rows), "expected_fixed_reference_space_count": expected_spaces,
        "geometry_control_group_count": len(geometry_rows), "expected_geometry_control_group_count": expected_geometry,
        "normal_memory_cap": NORMAL_MEMORY_CAP, "source_fit_caps": FEATURE_CAPS,
        "raw_control_caps": RAW_CAPS, "raw_source_selection_grid_stride": RAW_SELECTION_GRID_STRIDE,
        "source_selection_grid_stride": FEATURE_SELECTION_GRID_STRIDE,
        "target_inputs_used": False, "target_labels_used": False,
        "summary_csv": str(csv_path), "artifact_sha256": _artifact_hashes(output),
    }
    if (receipt["fixed_reference_space_count"] != expected_spaces
            or receipt["geometry_control_group_count"] != expected_geometry):
        raise AssertionError("PECT source diagnostics did not produce the configured spaces and geometry controls.")
    atomic_json(receipt_path, receipt)
    return receipt


__all__ = ["run_source_diagnostics"]
