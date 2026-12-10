"""Resumable source calibration, locked prediction, scoring and bundles for PECT."""
from __future__ import annotations

from .progress import activity, model_label, progress, set_context, set_work_progress, show_scores, transfer_label

import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import time
from dataclasses import asdict
from typing import Any, Dict, Mapping

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

try:
    from ..pipeline.deployment.bundle import export_bundle, load_bundle
    from ..evaluation.metrics import compute_otsu_threshold, extract_candidates_from_scores
    from ..evaluation.score import score_prediction
    from ..models.legacy_inference import compute_module_state_sha256
    from ..pipeline.diagnostics import run_source_diagnostics
    from ..pipeline.features import FrozenFeatureMapExtractor, load_pinned_frozen_jepa, sha256_file
    from ..pipeline.runner import _slug
    from ..pipeline.pilot import _commit_prediction, _direct_feature_map, _predict_complete_scan
    from ..pipeline.runtime import ContextRuntime, resolve_arm_context
    from ..pipeline.sizing import FixedSizingReference, corrosion_objects_from_config, fit_fixed_sizing_reference
    from ..pipeline.training import model_from_payload
    from .artifacts import atomic_json, project_root
except ImportError:
    from pipeline.deployment.bundle import export_bundle, load_bundle
    from evaluation.metrics import compute_otsu_threshold, extract_candidates_from_scores
    from evaluation.score import score_prediction
    from models.legacy_inference import compute_module_state_sha256
    from pipeline.diagnostics import run_source_diagnostics
    from pipeline.features import FrozenFeatureMapExtractor, load_pinned_frozen_jepa, sha256_file
    from pipeline.runner import _slug
    from pipeline.pilot import _commit_prediction, _direct_feature_map, _predict_complete_scan
    from pipeline.runtime import ContextRuntime, resolve_arm_context
    from pipeline.sizing import FixedSizingReference, corrosion_objects_from_config, fit_fixed_sizing_reference
    from pipeline.training import model_from_payload
    from pipeline.artifacts import atomic_json, project_root


def _hash_json(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _source_job_key(group_id: str, family: str, seed: int) -> str:
    return f"source_groups/{_slug(group_id)}/{family}/seed{seed}/source_only_continuation"


def _da_job_key(arm_id: str, family: str, seed: int, algorithm: str) -> str:
    return f"jobs/{_slug(arm_id)}/{family}/seed{seed}/{algorithm}"


def _checkpoint_metadata(config: Any, family: str) -> dict[str, str]:
    architecture = str(config.data.get("model_architecture", "legacy"))
    if family == "direct":
        return {"checkpoint_candidate_id": "INDEPENDENT_DIRECT_BACKBONE",
                "pretraining_scope": "not_applicable_direct", "model_architecture": architecture}
    cohort = "restricted" if family == "jepa_restricted" else "full"
    return {"checkpoint_candidate_id": config.data["pretrained_models"][cohort]["candidate_id"],
            "pretraining_scope": cohort, "model_architecture": architecture}


def _detection_candidates(probability_map: np.ndarray, scan_id: str) -> list[dict[str, Any]]:
    """Keep the same confidence-ranked candidate pool for frozen, UDA and TTA."""
    return [candidate.to_dict() for candidate in extract_candidates_from_scores(
        probability_map, threshold=0.0, min_separation_px=7, scan_id=scan_id)]


def _state_path(campaign: Path, job_key: str) -> Path:
    return campaign / "jobs" / _slug(job_key) / "final_model.pt"


def _load_committed_state(campaign: Path, job_key: str, family: str, algorithm: str):
    job_root = campaign / "jobs" / _slug(job_key)
    state_path, receipt_path = job_root / "final_model.pt", job_root / "receipt.json"
    if not state_path.is_file() or not receipt_path.is_file():
        raise FileNotFoundError(f"PECT final state/receipt is missing for {job_key}.")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("status") != "COMPLETE" or receipt.get("final_state_sha256") != sha256_file(state_path):
        raise ValueError(f"PECT training receipt or final state is incomplete/corrupt: {job_root}")
    payload = torch.load(state_path, map_location="cpu", weights_only=False)
    if (payload.get("checkpoint_kind") != "v4_final_model_v1"
            or payload.get("model_state_sha256") != receipt.get("model_state_sha256")
            or payload.get("training_identity_sha256") != receipt.get("training_identity_sha256")):
        raise ValueError(f"PECT final state does not match its completion receipt: {state_path}")
    model = model_from_payload(family, algorithm, payload)
    if compute_module_state_sha256(model) != payload["model_state_sha256"]:
        raise ValueError(f"PECT model tensor identity mismatch: {state_path}")
    return state_path, receipt, payload, model


def _load_cad(config: Any, project: Path):
    path = Path(config.resolve_path("gt_dir", project)) / "corrosion" / "corrosion_flaws_config.json"
    return path, corrosion_objects_from_config(json.loads(path.read_text(encoding="utf-8")))


def _save_reference(path: Path, reference: FixedSizingReference) -> None:
    value = reference.manifest()
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("reference_id") != value["reference_id"]:
            raise ValueError(f"PECT fixed sizing reference changed under an existing identity: {path}")
    else:
        atomic_json(path, value)


def _sizing_key(group_id: str, family: str, seed: int | None) -> tuple[str, str, int | None]:
    return str(group_id), str(family), None if family != "direct" else int(seed)  # type: ignore[arg-type]


def _fit_main_sizing_references(
    *, config: Any, campaign: Path, evaluation_root: Path, inventory: Mapping[str, Any],
    source_groups: list[Mapping[str, Any]], frozen_models: Mapping[str, Any], device: str,
) -> tuple[dict[tuple[str, str, int | None], FixedSizingReference], dict[tuple[str, str, int | None], dict[str, Any]]]:
    project = project_root().resolve()
    cad_path, cad_objects = _load_cad(config, project)
    references: dict[tuple[str, str, int | None], FixedSizingReference] = {}
    encoders: dict[tuple[str, str, int | None], dict[str, Any]] = {}
    output = evaluation_root / "sizing_references"
    output.mkdir(parents=True, exist_ok=True)
    for group in source_groups:
        group_id = str(group["source_group_id"])
        runtime = ContextRuntime(config, inventory, group, None, project_root=project,
                                   campaign_root=campaign, device=device, frozen_models=frozen_models)
        fit_ids = tuple(sorted(map(str, group["source_fit_files"])))
        corrosion_ids = [scan_id for scan_id in fit_ids
                         if str(runtime.scan_by_id[scan_id]["metadata"]["specimen"]) == "Corrosion"]
        metadata = {scan_id: runtime.scan_by_id[scan_id]["metadata"] for scan_id in fit_ids}
        if not corrosion_ids:
            raise ValueError(f"Source group has no Corrosion S-fit scans for required sizing: {group_id}")
        for family in config.data["families"]:
            seeds: list[int | None] = list(map(int, config.data["downstream_seeds"])) if family == "direct" else [None]
            for seed in seeds:
                ref_path = output / _slug(group_id) / family / (f"seed{seed}" if seed is not None else "pure_frozen") / "fixed_sizing_reference.json"
                if family == "direct":
                    key = _sizing_key(group_id, family, seed)
                    job_key = _source_job_key(group_id, family, int(seed))
                    state_path, _, payload, source_model = _load_committed_state(campaign, job_key, family, "source_only")
                    source_model.to(device).eval()
                    feature_state_sha = compute_module_state_sha256(source_model.encoder)
                    encoder_state = {name: tensor.detach().cpu().clone()
                                     for name, tensor in source_model.encoder.state_dict().items()}
                    encoder_contract = {
                        "kind": "direct_encoder", "family_id": family, "state_sha256": feature_state_sha,
                        "model_config": asdict(source_model.encoder.config),
                        "model_architecture": source_model.architecture,
                        "source_only_model_state_sha256": str(payload["model_state_sha256"]),
                        "source_only_state_path": str(state_path),
                    }
                else:
                    key = _sizing_key(group_id, family, None)
                    cohort = "restricted" if family == "jepa_restricted" else "full"
                    frozen = frozen_models[cohort]
                    feature_state_sha = frozen.state_sha256
                    encoder_state = {name: tensor.detach().cpu().clone()
                                     for name, tensor in frozen.model.state_dict().items()}
                    encoder_contract = {
                        "kind": "jepa_frozen", "family_id": family, "cohort": cohort,
                        "candidate_id": frozen.candidate_id, "checkpoint_sha256": frozen.checkpoint_sha256,
                        "state_sha256": frozen.state_sha256,
                        "model_config": asdict(frozen.model.config),
                        "time_input_dim": int(getattr(frozen.model, "time_input_dim", 0)),
                        "loader_contract": frozen.contract,
                        "extractor_recipe": frozen.extractor_recipe,
                        "extractor_recipe_sha256": frozen.extractor_recipe_sha256,
                    }
                if ref_path.is_file():
                    reference = FixedSizingReference.from_manifest(json.loads(ref_path.read_text(encoding="utf-8")))
                    audit = reference.audit
                    if (reference.family_id != family or reference.feature_state_sha256 != feature_state_sha
                            or audit.get("source_group_id") != group_id
                            or audit.get("source_reference_id") != runtime.reference["identity"]
                            or audit.get("cad_config_sha256") != sha256_file(cad_path)
                            or sorted(map(str, audit.get("source_fit_scan_ids", []))) != sorted(corrosion_ids)):
                        raise ValueError(f"Cached PECT fixed sizing reference identity mismatch: {ref_path}")
                else:
                    if family == "direct":
                        feature_maps = {scan_id: _direct_feature_map(runtime, scan_id, source_model, role="source_fit")
                                        for scan_id in corrosion_ids}
                    else:
                        feature_maps = {scan_id: runtime._feature_map(scan_id, cohort, "source_fit")
                                        for scan_id in corrosion_ids}
                    reference = fit_fixed_sizing_reference(
                        feature_maps, metadata, fit_ids, cad_objects,
                        family_id=family, feature_state_sha256=feature_state_sha,
                    )
                    reference.audit.update({
                        "source_group_id": group_id,
                        "source_reference_id": runtime.reference["identity"],
                        "downstream_seed": seed,
                        "sizing_reference_scope": "fixed_before_da_shared_across_all_targets_and_methods",
                        "cad_config_sha256": sha256_file(cad_path),
                    })
                    _save_reference(ref_path, reference)
                    del feature_maps
                if family == "direct":
                    source_model.cpu()
                    del source_model
                references[key] = reference
                encoders[key] = {
                    "state": encoder_state, "contract": encoder_contract,
                    "descriptor": {
                        "kind": encoder_contract["kind"], "family_id": family,
                        "state_sha256": feature_state_sha,
                        **({"cohort": encoder_contract["cohort"],
                            "checkpoint_sha256": encoder_contract["checkpoint_sha256"],
                            "extractor_recipe_sha256": encoder_contract["extractor_recipe_sha256"],
                            "embedded_state_file": "sizing_feature_encoder_state.pt",
                            "loader_contract": encoder_contract["loader_contract"],
                            "extractor_recipe": encoder_contract["extractor_recipe"]}
                           if family != "direct" else {"model_config": encoder_contract["model_config"]}),
                    },
                    "path": str(ref_path),
                }
                if family != "direct" and ref_path.is_file():
                    for scan_id in corrosion_ids:
                        runtime._features.pop((scan_id, "restricted" if family == "jepa_restricted" else "full"), None)
        runtime.release_memory_cache()
        del runtime
    return references, encoders


def _bundle_path(root: Path, arm_id: str, group_id: str, family: str, algorithm: str, seed: int) -> Path:
    if algorithm == "source_only":
        parent = root / "bundles" / "source_groups" / _slug(group_id) / family / f"seed{seed}"
    else:
        parent = root / "bundles" / "arms" / _slug(arm_id) / family / f"seed{seed}"
    return parent / algorithm / "bundle"


def _create_or_verify_bundle(
    *, bundle_dir: Path, model: torch.nn.Module, payload: Mapping[str, Any], family: str,
    algorithm: str, source_reference: Mapping[str, Any], calibration: Mapping[str, Any],
    provenance: Mapping[str, Any], sizing: FixedSizingReference, encoder: Mapping[str, Any],
) -> Path:
    if bundle_dir.joinpath("manifest.json").is_file():
        restored, manifest = load_bundle(bundle_dir, device="cpu")
        if (manifest.get("model_state_sha256") != payload.get("model_state_sha256")
                or manifest.get("provenance", {}).get("training_identity_sha256") != provenance.get("training_identity_sha256")
                or manifest.get("sizing_reference", {}).get("reference_id") != sizing.reference_id):
            raise ValueError(f"Existing PECT bundle identity mismatch: {bundle_dir}")
        restored.cpu()
        del restored
        return bundle_dir
    if bundle_dir.exists() and any(bundle_dir.iterdir()):
        raise FileExistsError(f"PECT partial bundle exists without a manifest: {bundle_dir}")
    return export_bundle(
        bundle_dir, model_state=payload["model_state_dict"], family_id=family, algorithm=algorithm,
        model_architecture=str(payload.get("model_architecture", "legacy")),
        adapter_config=payload.get("adapter_config"),
        model_state_sha256=str(payload["model_state_sha256"]),
        feature_contract={
            "representation": "raw_25x128" if family == "direct" else "latent_128",
            "normalization": "source-fixed-v1", "feature_map_shape": [270, 270, 128],
            "feature_state_sha256": sizing.feature_state_sha256,
            "embedded_feature_encoder": encoder["descriptor"],
        },
        source_reference=source_reference, calibration=calibration, provenance=provenance,
        sizing_reference=sizing.manifest(), sizing_feature_encoder_state=encoder["state"],
        sizing_feature_encoder_contract=encoder["contract"],
    )


def _thresholds_for_state(
    *, config: Any, campaign: Path, output_root: Path, runtime: ContextRuntime,
    family: str, algorithm: str, seed: int, model: torch.nn.Module,
    payload: Mapping[str, Any], sizing: FixedSizingReference, sizing_encoder: Mapping[str, Any],
    exposure_by_scan: Mapping[tuple[str, str], Mapping[str, Any]],
    identity: Mapping[str, Any], resume: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    group_id = runtime.source_group_id
    calibration_ids = tuple(sorted(map(str, runtime.source_group.get("source_calibration_files", ()))))
    if not calibration_ids:
        raise ValueError(f"PECT source calibration role is empty for {group_id}.")
    context_slug = _slug(group_id) if algorithm == "source_only" else _slug(runtime.arm_id)
    calibration_root = output_root / "calibration" / context_slug / family / f"seed{seed}" / algorithm
    receipt_path = calibration_root / "calibration.json"
    expected_identity = {
        **dict(identity), "source_calibration_scan_ids": list(calibration_ids),
        "source_calibration_raw_sha256": {scan_id: runtime.scan_by_id[scan_id]["sha256"] for scan_id in calibration_ids},
        "sizing_reference_id": sizing.reference_id,
    }
    if receipt_path.is_file():
        value = json.loads(receipt_path.read_text(encoding="utf-8"))
        if value.get("identity") != expected_identity or value.get("identity_sha256") != _hash_json(expected_identity):
            raise ValueError(f"PECT source-calibration identity mismatch: {receipt_path}")
        for row in value.get("predictions", []):
            manifest_path = calibration_root / row["scan_id"] / "prediction_manifest.json"
            commit_path = manifest_path.parent / "prediction_commit.json"
            if not manifest_path.is_file() or not commit_path.is_file():
                raise FileNotFoundError(f"PECT source-calibration prediction is incomplete: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            commit = json.loads(commit_path.read_text(encoding="utf-8"))
            if commit.get("manifest_sha256") != sha256_file(manifest_path) or manifest.get("calibration_identity_sha256") != value["identity_sha256"]:
                raise ValueError(f"PECT source-calibration prediction identity/hash mismatch: {manifest_path}")
            map_path = manifest_path.parent / str(manifest.get("probability_map_path", ""))
            if not map_path.is_file() or sha256_file(map_path) != manifest.get("probability_map_sha256"):
                raise ValueError(f"PECT source-calibration probability map is corrupt: {map_path}")
        if sorted(row["scan_id"] for row in value.get("predictions", [])) != list(calibration_ids):
            raise ValueError(f"PECT source-calibration receipt has incomplete prediction coverage: {receipt_path}")
        for row in value.get("retention_scores", []):
            score_path = calibration_root / row["scan_id"] / "scores" / f"{str(row['score_id'])[:16]}_score.json"
            if not score_path.is_file():
                raise FileNotFoundError(f"PECT source-retention score receipt is missing: {score_path}")
        if sorted(row["scan_id"] for row in value.get("retention_scores", [])) != list(calibration_ids):
            raise ValueError(f"PECT source-retention receipt has incomplete score coverage: {receipt_path}")
        return value, list(value.get("retention_scores", []))
    if calibration_root.exists() and any(calibration_root.iterdir()) and not resume:
        raise FileExistsError(f"Incomplete PECT calibration artifacts exist; pass --resume: {calibration_root}")
    calibration_root.mkdir(parents=True, exist_ok=True)
    score_maps: dict[str, np.ndarray] = {}
    elapsed: dict[str, float] = {}
    for scan_id in calibration_ids:
        score_maps[scan_id], elapsed[scan_id] = _predict_complete_scan(
            runtime=runtime, family=family, role="source_calibration", scan_id=scan_id,
            model=model, downstream_seed=seed,
        )
    pixel_threshold = float(compute_otsu_threshold(np.concatenate([score_maps[key].ravel() for key in calibration_ids])))
    smoothed = [gaussian_filter(score_maps[key], sigma=0.7) for key in calibration_ids]
    object_threshold = float(compute_otsu_threshold(np.concatenate([value.ravel() for value in smoothed])))
    retention: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    project = project_root().resolve()
    cad_path = Path(config.resolve_path("gt_dir", project)) / "corrosion" / "corrosion_flaws_config.json"
    for scan_id in calibration_ids:
        scan_dir = calibration_root / scan_id
        candidates = extract_candidates_from_scores(score_maps[scan_id], threshold=0.0,
                                                     min_separation_px=7, scan_id=scan_id)
        candidate_rows = [candidate.to_dict() for candidate in candidates]
        known_map = None
        sizing_payload = None
        if str(runtime.scan_by_id[scan_id]["metadata"]["specimen"]) == "Corrosion":
            if family == "direct":
                sizing_feature_map = _direct_feature_map(runtime, scan_id, sizing_encoder["model"], role="source_calibration")
            else:
                cohort = "restricted" if family == "jepa_restricted" else "full"
                sizing_feature_map = runtime._feature_map(scan_id, cohort, "source_calibration")
            candidate_rows = sizing.predict(sizing_feature_map, candidate_rows)
            raw, clipped = sizing.known_location_maps(sizing_feature_map)
            known_map = np.stack([raw, clipped])
            sizing_payload = sizing.manifest()
        manifest = _commit_prediction(
            runtime=runtime, scan_id=scan_id, family=family, algorithm=algorithm, scope="MAIN",
            map_path=scan_dir / "probabilities.npy", probability_map=score_maps[scan_id],
            model_state_sha256=str(payload["model_state_sha256"]), threshold=pixel_threshold,
            object_threshold=object_threshold, object_predictions=candidate_rows,
            known_location_map=known_map, sizing_reference=sizing_payload,
            downstream_seed=seed, target_role="source_calibration",
            extra_manifest={
                "calibration_identity_sha256": _hash_json(expected_identity),
                "source_role_fingerprint": runtime.source_group["source_role_fingerprint"],
                "target_labels_opened": False, "calibration_labels_used": False,
                "runtime_access_ledger": {"source_calibration_scan_id": scan_id,
                                           "source_calibration_role": "source_calibration",
                                           "target_roles_read": []},
            },
        )
        predictions.append({"scan_id": scan_id, "manifest_sha256": sha256_file(scan_dir / "prediction_manifest.json"),
                            "probability_map_sha256": manifest["probability_map_sha256"],
                            "prediction_seconds": elapsed[scan_id]})
        scored = score_prediction(
            scan_dir / "prediction_manifest.json",
            Path(config.resolve_path("gt_dir", project)) / {
                "Corrosion": "corrosion/corrosion_gt_mask.npy", "Rivet_v1": "rivet_v1/rivet_v1_gt_mask.npy",
                "Rivet_v2": "rivet_v2/rivet_v2_gt_mask.npy",
            }[runtime.scan_by_id[scan_id]["metadata"]["specimen"]],
            expected_role="source_calibration",
            cad_config_path=cad_path if sizing_payload is not None else None,
            output_dir=scan_dir / "scores",
        )
        retention.append({"scan_id": scan_id, "score_id": scored["score_id"], "metrics": scored["metrics"],
                          "calibration_identity_sha256": _hash_json(expected_identity)})
        del score_maps[scan_id]
    result = {
        "schema_version": "4.0", "scope": "MAIN", "status": "COMPLETE",
        "identity": expected_identity, "identity_sha256": _hash_json(expected_identity),
        "pixel_threshold": pixel_threshold, "object_threshold": object_threshold,
        "object_threshold_recipe": {"method": "Otsu", "gaussian_sigma": 0.7, "labels_used": False},
        "pixel_threshold_recipe": {"method": "Otsu", "labels_used": False},
        "source_calibration_scan_ids": list(calibration_ids), "predictions": predictions,
        "retention_scores": retention, "model_state_sha256": payload["model_state_sha256"],
        "sizing_reference_id": sizing.reference_id,
    }
    atomic_json(receipt_path, result)
    return result, retention


def _extract_sizing_map(runtime: ContextRuntime, family: str, scan_id: str, encoder: Mapping[str, Any]) -> np.ndarray:
    if family == "direct":
        return _direct_feature_map(runtime, scan_id, encoder["model"], role="target_eval")
    cohort = "restricted" if family == "jepa_restricted" else "full"
    return runtime._feature_map(scan_id, cohort, "target_eval")


def _predict_cell(
    *, config: Any, campaign: Path, output_root: Path, runtime: ContextRuntime,
    arm: Mapping[str, Any], family: str, algorithm: str, seed: int,
    model: torch.nn.Module, payload: Mapping[str, Any], training_receipt: Mapping[str, Any],
    sizing: FixedSizingReference, sizing_encoder_record: Mapping[str, Any],
    calibration: Mapping[str, Any], bundle_dir: Path, exposure_by_scan: Mapping[tuple[str, str], Mapping[str, Any]],
    resume: bool,
) -> list[dict[str, Any]]:
    project = project_root().resolve()
    scan_ids = tuple(sorted(map(str, arm["target_eval_files"])))
    if not scan_ids:
        raise ValueError(f"PECT target_eval role is empty for {arm['arm_id']}.")
    model_hash = str(payload["model_state_sha256"])
    cell_root = output_root / "predictions" / _slug(str(arm["arm_id"])) / family / algorithm / f"seed{seed}"
    cell_receipt_path = cell_root / "cell_receipt.json"
    expected_cell_identity = {
        "config_fingerprint": config.fingerprint(),
        "source_identity": training_receipt["source_identity"],
        "training_identity_sha256": payload["training_identity_sha256"],
        "model_state_sha256": model_hash, "source_group_id": runtime.source_group_id,
        "arm_id": str(arm["arm_id"]), "family_id": family, "algorithm": algorithm,
        "downstream_seed": seed, "target_eval_scan_ids": list(scan_ids),
        "target_eval_raw_sha256": {scan_id: runtime.scan_by_id[scan_id]["sha256"] for scan_id in scan_ids},
        "source_reference_id": runtime.reference["identity"],
        "sizing_reference_id": sizing.reference_id,
        "calibration_identity_sha256": calibration["identity_sha256"],
        "bundle_manifest_sha256": sha256_file(bundle_dir / "manifest.json"),
    }
    if cell_receipt_path.is_file():
        receipt = json.loads(cell_receipt_path.read_text(encoding="utf-8"))
        if (receipt.get("identity") != expected_cell_identity
                or sorted(map(str, receipt.get("completed_scan_ids", []))) != list(scan_ids)
                or int(receipt.get("complete_scan_count", -1)) != len(scan_ids)):
            raise ValueError(f"PECT completed prediction cell identity mismatch: {cell_receipt_path}")
        result_rows = []
        for scan_id in scan_ids:
            scan_dir = cell_root / scan_id
            manifest_path = scan_dir / "prediction_manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(f"PECT committed prediction is missing: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("cell_identity_sha256") != _hash_json(expected_cell_identity):
                raise ValueError(f"PECT prediction manifest identity mismatch: {manifest_path}")
            gt_path = Path(config.resolve_path("gt_dir", project)) / {
                "Corrosion": "corrosion/corrosion_gt_mask.npy", "Rivet_v1": "rivet_v1/rivet_v1_gt_mask.npy",
                "Rivet_v2": "rivet_v2/rivet_v2_gt_mask.npy",
            }[runtime.scan_by_id[scan_id]["metadata"]["specimen"]]
            cad_path = Path(config.resolve_path("gt_dir", project)) / "corrosion" / "corrosion_flaws_config.json"
            scored = score_prediction(manifest_path, gt_path, expected_role="target_eval",
                                         cad_config_path=cad_path if manifest.get("sizing_reference") else None,
                                         output_dir=scan_dir / "scores")
            result_rows.append({"scan_id": scan_id, "score_id": scored["score_id"], "metrics": scored["metrics"],
                                "prediction_seconds": float(manifest.get("prediction_seconds", 0.0)),
                                "prediction_manifest": str(manifest_path)})
        return result_rows
    if cell_root.exists() and any(cell_root.iterdir()) and not resume:
        raise FileExistsError(f"PECT incomplete prediction cell exists; pass --resume: {cell_root}")
    cell_root.mkdir(parents=True, exist_ok=True)
    result_rows: list[dict[str, Any]] = []
    gt_root = Path(config.resolve_path("gt_dir", project))
    cad_path = gt_root / "corrosion" / "corrosion_flaws_config.json"
    heartbeat_path = output_root / "main_progress.json"
    heartbeat_started = time.monotonic()
    last_heartbeat = 0.0

    def prediction_progress(event: Mapping[str, Any]) -> None:
        nonlocal last_heartbeat
        now = time.monotonic()
        if now - last_heartbeat < 5.0:
            return
        previous = {}
        if heartbeat_path.is_file():
            try:
                previous = json.loads(heartbeat_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previous = {}
        atomic_json(heartbeat_path, {
            **{key: previous.get(key) for key in (
                "completed_prediction_cells", "expected_prediction_cells",
                "completed_scan_predictions", "expected_scan_predictions",
            )},
            "schema_version": "4.0", "scope": "MAIN", "status": "RUNNING",
            "pid": os.getpid(), "alive": True, "stage": event.get("stage", "locked_prediction"),
            "study_id": arm.get("study_id"), "arm_id": arm["arm_id"],
            "source_group_id": runtime.source_group_id, "family_id": family,
            "algorithm": algorithm, "downstream_seed": seed, "scan_id": event.get("scan_id"),
            "batch": event.get("batch"), "batch_count": event.get("batch_count"),
            "coordinates_completed": event.get("coordinates_completed"),
            "coordinates_expected": event.get("coordinates_expected"),
            "elapsed_seconds": time.monotonic() - heartbeat_started,
            "last_progress_age_seconds": 0.0, "heartbeat_unix": time.time(),
            "detail": event.get("detail"),
            "stdout_log": str(campaign / "stdout.log"), "stderr_log": str(campaign / "stderr.log"),
        })
        last_heartbeat = now

    for scan_id in progress(scan_ids, desc="Target scans", unit="file"):
        scan_dir = cell_root / scan_id
        manifest_path = scan_dir / "prediction_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("cell_identity_sha256") != _hash_json(expected_cell_identity):
                raise ValueError(f"PECT partial prediction has a different identity: {manifest_path}")
            map_rel = Path(str(manifest.get("probability_map_path", "")))
            map_path = (manifest_path.parent / map_rel).resolve()
            if map_rel.is_absolute() or ".." in map_rel.parts or map_path.parent != manifest_path.parent:
                raise ValueError(f"PECT partial prediction map path is unsafe: {manifest_path}")
            if not map_path.is_file() or sha256_file(map_path) != manifest.get("probability_map_sha256"):
                raise ValueError(f"PECT partial prediction map is missing or corrupt: {map_path}")
            commit_path = scan_dir / "prediction_commit.json"
            if not commit_path.is_file() and resume:
                atomic_json(commit_path, {
                    "schema_version": "4.0", "manifest_sha256": sha256_file(manifest_path),
                    "probability_map_sha256": manifest["probability_map_sha256"], "prediction_committed": True,
                })
            elif not commit_path.is_file():
                raise FileNotFoundError(f"PECT prediction has a manifest but no commit marker: {commit_path}")
            else:
                commit = json.loads(commit_path.read_text(encoding="utf-8"))
                if (commit.get("manifest_sha256") != sha256_file(manifest_path)
                        or commit.get("probability_map_sha256") != manifest.get("probability_map_sha256")):
                    raise ValueError(f"PECT partial prediction commit does not match its artifacts: {commit_path}")
            prediction_seconds = 0.0
        else:
            probability_map, prediction_seconds = _predict_complete_scan(
                runtime=runtime, family=family, role="target_eval", scan_id=scan_id,
                model=model, downstream_seed=seed, progress_callback=prediction_progress,
            )
            candidate_rows = _detection_candidates(probability_map, scan_id)
            known_map, sizing_payload = None, None
            if str(runtime.scan_by_id[scan_id]["metadata"]["specimen"]) == "Corrosion":
                sizing_feature_map = _extract_sizing_map(runtime, family, scan_id, sizing_encoder_record)
                candidate_rows = sizing.predict(sizing_feature_map, candidate_rows)
                raw_known, clipped_known = sizing.known_location_maps(sizing_feature_map)
                known_map, sizing_payload = np.stack([raw_known, clipped_known]), sizing.manifest()
            exposure = exposure_by_scan.get((scan_id, "restricted" if family == "jepa_restricted" else "full")) if family != "direct" else None
            manifest = _commit_prediction(
                runtime=runtime, scan_id=scan_id, family=family, algorithm=algorithm, scope="MAIN",
                map_path=scan_dir / "probabilities.npy", probability_map=probability_map,
                model_state_sha256=model_hash, threshold=float(calibration["pixel_threshold"]),
                object_threshold=float(calibration["object_threshold"]), object_predictions=candidate_rows,
                known_location_map=known_map, sizing_reference=sizing_payload,
                downstream_seed=seed, target_role="target_eval",
                extra_manifest={
                    "panel": "target_eval_full", "study_id": str(arm["study_id"]),
                    "source_reference_id": runtime.reference["identity"],
                    "source_role_fingerprint": runtime.source_group["source_role_fingerprint"],
                    "role_fingerprint": runtime.arm["role_fingerprint"],
                    "cell_identity_sha256": _hash_json(expected_cell_identity),
                    "training_identity_sha256": payload["training_identity_sha256"],
                    "jepa_checkpoint_sha256": runtime.frozen_models[
                        "restricted" if family == "jepa_restricted" else "full"
                    ].checkpoint_sha256 if family != "direct" else None,
                    "pretraining_exposure": dict(exposure or {}),
                    "prediction_seconds": prediction_seconds,
                    "runtime_access_ledger": {
                        "source_fit_ids_used_for_training": list(runtime.source_fit_ids),
                        "target_adapt_ids_used_for_training": list(runtime.target_adapt_ids) if algorithm != "source_only" else [],
                        "prediction_role": "target_eval", "prediction_scan_id": scan_id,
                        "target_labels_opened": False, "target_labels_used_for_fit_or_selection": False,
                    },
                    "bundle_manifest_sha256": expected_cell_identity["bundle_manifest_sha256"],
                },
            )
        gt_path = gt_root / {
            "Corrosion": "corrosion/corrosion_gt_mask.npy", "Rivet_v1": "rivet_v1/rivet_v1_gt_mask.npy",
            "Rivet_v2": "rivet_v2/rivet_v2_gt_mask.npy",
        }[runtime.scan_by_id[scan_id]["metadata"]["specimen"]]
        with activity("Score saved prediction"):
            scored = score_prediction(
                manifest_path, gt_path, expected_role="target_eval",
                cad_config_path=cad_path if str(runtime.scan_by_id[scan_id]["metadata"]["specimen"]) == "Corrosion" else None,
                output_dir=scan_dir / "scores",
            )
        show_scores(scan_id, scored["metrics"])
        result_rows.append({"scan_id": scan_id, "score_id": scored["score_id"],
                            "metrics": scored["metrics"],
                            "prediction_seconds": float(manifest.get("prediction_seconds", prediction_seconds)),
                            "prediction_manifest": str(manifest_path)})
    result = {"schema_version": "4.0", "status": "COMPLETE", "identity": expected_cell_identity,
              "identity_sha256": _hash_json(expected_cell_identity), "expected_scan_ids": list(scan_ids),
              "completed_scan_ids": [row["scan_id"] for row in result_rows],
              "score_ids": [row["score_id"] for row in result_rows],
              "complete_scan_count": len(result_rows), "expected_scan_count": len(scan_ids),
              "bundle_manifest_sha256": expected_cell_identity["bundle_manifest_sha256"]}
    atomic_json(cell_receipt_path, result)
    return result_rows


def _select_tta_hyperparameters(
    *, config: Any, output_root: Path, runtime: ContextRuntime, family: str, seed: int,
    model: torch.nn.Module, payload: Mapping[str, Any], calibration: Mapping[str, Any],
    resume: bool,
) -> dict[str, Any]:
    """Select one offline episodic TTA setting using only held-out source-selection scans."""
    tta = config.data["tta"]
    scan_ids = tuple(sorted(map(str, runtime.source_group.get("source_selection_files", ()))))
    if not scan_ids:
        raise ValueError(f"TTA source selection role is empty for {runtime.source_group_id}.")
    candidates = [
        {"learning_rate": float(lr), "updates_per_scan": int(updates), "batch_size": int(batch)}
        for lr, updates, batch in itertools.product(
            tta["candidate_learning_rates"], tta["candidate_updates_per_scan"], tta["candidate_batch_sizes"])
    ]
    candidates.sort(key=lambda item: (item["learning_rate"], item["updates_per_scan"], item["batch_size"]))
    identity = {
        "schema_version": "4.0", "config_fingerprint": config.fingerprint(),
        "source_group_id": runtime.source_group_id, "family_id": family, "algorithm": "source_only",
        "downstream_seed": seed, "source_model_state_sha256": payload["model_state_sha256"],
        "source_selection_scan_ids": list(scan_ids),
        "source_selection_raw_sha256": {sid: runtime.scan_by_id[sid]["sha256"] for sid in scan_ids},
        "source_calibration_identity_sha256": calibration["identity_sha256"],
        "candidate_grid": candidates, "selection_metric": "mean_source_selection_pixel_pr_auc",
        "selection_mode": "offline_episodic",
    }
    selection_root = output_root / "tta_selection" / _slug(runtime.source_group_id) / family / f"seed{seed}"
    receipt_path = selection_root / "selection.json"
    if receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("identity") != identity or receipt.get("status") != "COMPLETE":
            raise ValueError(f"PECT TTA source-selection receipt identity mismatch: {receipt_path}")
        chosen = receipt.get("selected_parameters")
        if chosen not in candidates:
            raise ValueError(f"PECT TTA selection receipt has invalid chosen parameters: {receipt_path}")
        return {**chosen, "selection_receipt": str(receipt_path),
                "selection_identity_sha256": _hash_json(identity),
                "selection_score": receipt["selected_mean_pr_auc"]}
    if selection_root.exists() and any(selection_root.iterdir()) and not resume:
        raise FileExistsError(f"Incomplete PECT TTA source-selection artifacts exist; pass --resume: {selection_root}")
    selection_root.mkdir(parents=True, exist_ok=True)
    gt_root = Path(config.resolve_path("gt_dir", project_root().resolve()))
    candidates_result = []
    source_state = {key: value.detach().cpu().clone() for key, value in payload["model_state_dict"].items()}
    for parameters in progress(candidates, desc="TTA source selection", unit="candidate"):
        set_context(TTA=f"LR={parameters['learning_rate']:.3g} | updates={parameters['updates_per_scan']} | batch={parameters['batch_size']}")
        candidate_id = _hash_json(parameters)[:16]
        scan_results = []
        for scan_id in progress(scan_ids, desc="Source validation scans", unit="file", leave=False):
            scan_dir = selection_root / "candidates" / candidate_id / scan_id
            manifest_path = scan_dir / "prediction_manifest.json"
            prediction_identity = {"selection_identity_sha256": _hash_json(identity),
                                   "candidate_id": candidate_id, "scan_id": scan_id}
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                commit_path = scan_dir / "prediction_commit.json"
                if (manifest.get("tta_selection_prediction_identity") != _hash_json(prediction_identity)
                        or not commit_path.is_file()):
                    raise ValueError(f"PECT TTA source-selection prediction is incomplete or mismatched: {manifest_path}")
                commit = json.loads(commit_path.read_text(encoding="utf-8"))
                if commit.get("manifest_sha256") != sha256_file(manifest_path):
                    raise ValueError(f"PECT TTA source-selection commit mismatch: {commit_path}")
            else:
                def selection_progress(event: Mapping[str, Any]) -> None:
                    progress_path = output_root / "main_progress.json"
                    previous = {}
                    if progress_path.is_file():
                        try:
                            previous = json.loads(progress_path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            previous = {}
                    atomic_json(progress_path, {
                        **{key: previous.get(key) for key in (
                            "completed_prediction_cells", "expected_prediction_cells",
                            "completed_scan_predictions", "expected_scan_predictions")},
                        "schema_version": "4.0", "scope": "MAIN", "status": "RUNNING",
                        "pid": os.getpid(), "alive": True, "stage": "tta_source_selection",
                        "source_group_id": runtime.source_group_id, "family_id": family,
                        "algorithm": "source_only", "downstream_seed": seed,
                        "scan_id": scan_id, "candidate_id": candidate_id,
                        "batch": event.get("batch"), "batch_count": event.get("batch_count"),
                        "coordinates_completed": event.get("coordinates_completed"),
                        "coordinates_expected": event.get("coordinates_expected"),
                        "heartbeat_unix": time.time(), "detail": event.get("detail"),
                    })
                probability_map, elapsed = _predict_complete_scan(
                    runtime=runtime, family=family, role="source_selection", scan_id=scan_id,
                    model=model, downstream_seed=seed, tta_mode="offline",
                    tta_learning_rate=parameters["learning_rate"],
                    tta_updates=parameters["updates_per_scan"], batch_size=parameters["batch_size"],
                    episodic_reset=True, tta_initial_state=source_state,
                    progress_callback=selection_progress,
                )
                manifest = _commit_prediction(
                    runtime=runtime, scan_id=scan_id, family=family,
                    algorithm="source_only_tta_source_selection", scope="MAIN",
                    map_path=scan_dir / "probabilities.npy", probability_map=probability_map,
                    model_state_sha256=compute_module_state_sha256(model),
                    threshold=float(calibration["pixel_threshold"]), downstream_seed=seed,
                    target_role="source_selection", extra_manifest={
                        "tta_selection_prediction_identity": _hash_json(prediction_identity),
                        "source_model_state_sha256": payload["model_state_sha256"],
                        "tta_parameters": parameters, "tta_mode": "offline",
                        "tta_reset": "source_only_weights_and_fresh_adam_per_scan",
                        "tta_prediction_seconds": elapsed,
                        "source_selection_labels_used_before_prediction": False,
                    },
                )
            gt_path = gt_root / {
                "Corrosion": "corrosion/corrosion_gt_mask.npy", "Rivet_v1": "rivet_v1/rivet_v1_gt_mask.npy",
                "Rivet_v2": "rivet_v2/rivet_v2_gt_mask.npy",
            }[runtime.scan_by_id[scan_id]["metadata"]["specimen"]]
            with activity("Score source validation"):
                scored = score_prediction(manifest_path, gt_path, expected_role="source_selection",
                                          output_dir=scan_dir / "scores")
            show_scores(scan_id, scored["metrics"])
            pr_auc = scored["metrics"].get("pr_auc")
            scan_results.append({"scan_id": scan_id, "score_id": scored["score_id"],
                                 "pr_auc": pr_auc, "score_path": str(scan_dir / "scores" / f"{scored['score_id'][:16]}_score.json")})
        valid_scores = [float(row["pr_auc"]) for row in scan_results if row["pr_auc"] is not None]
        mean_pr_auc = float(np.mean(valid_scores)) if valid_scores else None
        candidates_result.append({"candidate_id": candidate_id, "parameters": parameters,
                                  "scan_scores": scan_results, "mean_pr_auc": mean_pr_auc,
                                  "scored_scan_count": len(valid_scores)})
    reportable = [row for row in candidates_result if row["mean_pr_auc"] is not None]
    if not reportable:
        raise ValueError(f"No TTA candidate has reportable source-selection PR-AUC: {selection_root}")
    selected = max(reportable, key=lambda row: (
        row["mean_pr_auc"], -row["parameters"]["learning_rate"],
        -row["parameters"]["updates_per_scan"], -row["parameters"]["batch_size"]))
    receipt = {"schema_version": "4.0", "status": "COMPLETE", "identity": identity,
               "identity_sha256": _hash_json(identity), "source_selection_labels_scored_after_prediction": True,
               "target_labels_used_for_fit_or_selection": False,
               "selection_rule": "maximize mean source_selection PR-AUC over all source_selection scans; ties choose smaller LR, fewer updates, smaller batch",
               "candidate_results": candidates_result,
               "selected_parameters": selected["parameters"],
               "selected_candidate_id": selected["candidate_id"],
               "selected_mean_pr_auc": selected["mean_pr_auc"],
               "source_selection_scan_ids": list(scan_ids)}
    atomic_json(receipt_path, receipt)
    # Candidate adaptation must not contaminate the paired frozen baseline.
    model.load_state_dict(source_state, strict=True)
    model.eval()
    return {**selected["parameters"], "selection_receipt": str(receipt_path),
            "selection_identity_sha256": receipt["identity_sha256"],
            "selection_score": selected["mean_pr_auc"]}


def _predict_tta_cell(
    *, config: Any, output_root: Path, runtime: ContextRuntime, arm: Mapping[str, Any],
    family: str, seed: int, model: torch.nn.Module, payload: Mapping[str, Any],
    sizing: FixedSizingReference, sizing_encoder_record: Mapping[str, Any],
    calibration: Mapping[str, Any], tta_settings: Mapping[str, Any],
    exposure_by_scan: Mapping[tuple[str, str], Mapping[str, Any]],
    resume: bool = False,
) -> list[dict[str, Any]]:
    """Run source-only episodic TTA and commit each variant beside frozen predictions."""
    tta = config.data["tta"]
    project = project_root().resolve()
    gt_root = Path(config.resolve_path("gt_dir", project))
    cad_path = gt_root / "corrosion" / "corrosion_flaws_config.json"
    source_state = {key: value.detach().cpu().clone() for key, value in payload["model_state_dict"].items()}
    rows: list[dict[str, Any]] = []
    for mode in tta["modes"]:
        set_context(Task=f"TTA {mode}")
        for scan_id in progress(sorted(map(str, arm["target_eval_files"])), desc=f"TTA {mode} scans", unit="file"):
            scan_dir = output_root / "predictions" / "tta" / mode / _slug(str(arm["arm_id"])) / family / f"seed{seed}" / scan_id
            manifest_path = scan_dir / "prediction_manifest.json"
            identity = {
                "config_fingerprint": config.fingerprint(), "source_model_state_sha256": payload["model_state_sha256"],
                "arm_id": str(arm["arm_id"]), "family_id": family, "seed": seed,
                "scan_id": scan_id, "mode": mode, "updates_per_scan": int(tta_settings["updates_per_scan"]),
                "learning_rate": float(tta_settings["learning_rate"]), "raw_sha256": runtime.scan_by_id[scan_id]["sha256"],
                "batch_size": int(tta_settings["batch_size"]),
                "selection_identity_sha256": tta_settings["selection_identity_sha256"],
            }
            online_stage_path = scan_dir / "online_predictions_stage.npy"
            online_journal_path = scan_dir / "online_prediction_journal.jsonl"
            tta_state_path = scan_dir / "downstream_tta_state.pt"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                commit_path = scan_dir / "prediction_commit.json"
                if manifest.get("tta_identity_sha256") != _hash_json(identity) or not commit_path.is_file():
                    raise ValueError(f"PECT TTA prediction identity/commit mismatch: {manifest_path}")
                commit = json.loads(commit_path.read_text(encoding="utf-8"))
                if commit.get("manifest_sha256") != sha256_file(manifest_path):
                    raise ValueError(f"PECT TTA commit checksum mismatch: {commit_path}")
                if not tta_state_path.is_file() or manifest.get("tta_state_path") != tta_state_path.name:
                    raise ValueError(f"PECT TTA prediction has no saved downstream state: {scan_dir}")
                if mode == "online":
                    trace = manifest.get("online_prediction_trace", {})
                    if (trace.get("journal_sha256") != sha256_file(online_journal_path)
                            or trace.get("stage_map_sha256") != sha256_file(online_stage_path)):
                        raise ValueError(f"PECT online TTA prediction journal/stage map mismatch: {scan_dir}")
            else:
                if mode == "online" and (online_stage_path.exists() or online_journal_path.exists()):
                    if not resume:
                        raise FileExistsError(f"Incomplete online TTA trace exists; pass --resume: {scan_dir}")
                    online_stage_path.unlink(missing_ok=True)
                    online_journal_path.unlink(missing_ok=True)
                if scan_dir.exists() and any(scan_dir.iterdir()) and not resume:
                    raise FileExistsError(f"Incomplete TTA scan output exists; pass --resume: {scan_dir}")
                scan_dir.mkdir(parents=True, exist_ok=True)
                def tta_progress(event: Mapping[str, Any]) -> None:
                    path = output_root / "main_progress.json"
                    previous = {}
                    if path.is_file():
                        try:
                            previous = json.loads(path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            previous = {}
                    atomic_json(path, {
                        **{key: previous.get(key) for key in (
                            "completed_prediction_cells", "expected_prediction_cells",
                            "completed_scan_predictions", "expected_scan_predictions")},
                        "schema_version": "4.0", "scope": "MAIN", "status": "RUNNING",
                        "pid": os.getpid(), "alive": True, "stage": "tta_" + str(event.get("stage", "prediction")),
                        "study_id": arm.get("study_id"), "arm_id": arm["arm_id"],
                        "source_group_id": runtime.source_group_id, "family_id": family,
                        "algorithm": "source_only", "evaluation_variant": f"affine_{mode}",
                        "downstream_seed": seed, "scan_id": scan_id,
                        "batch": event.get("batch"), "batch_count": event.get("batch_count"),
                        "coordinates_completed": event.get("coordinates_completed"),
                        "coordinates_expected": event.get("coordinates_expected"),
                        "heartbeat_unix": time.time(), "detail": event.get("detail"),
                    })
                probability_map, prediction_seconds = _predict_complete_scan(
                    runtime=runtime, family=family, role="target_eval", scan_id=scan_id,
                    model=model, downstream_seed=seed, tta_mode=mode,
                    tta_learning_rate=float(tta_settings["learning_rate"]),
                    tta_updates=int(tta_settings["updates_per_scan"]), batch_size=int(tta_settings["batch_size"]),
                    episodic_reset=True,
                    tta_initial_state=source_state,
                    progress_callback=tta_progress,
                    online_prediction_dir=scan_dir if mode == "online" else None,
                    tta_state_path=tta_state_path,
                )
                candidates = _detection_candidates(probability_map, scan_id)
                known_map, sizing_payload = None, None
                if str(runtime.scan_by_id[scan_id]["metadata"]["specimen"]) == "Corrosion":
                    sizing_map = _extract_sizing_map(runtime, family, scan_id, sizing_encoder_record)
                    candidates = sizing.predict(sizing_map, candidates)
                    raw, clipped = sizing.known_location_maps(sizing_map)
                    known_map, sizing_payload = np.stack([raw, clipped]), sizing.manifest()
                exposure = exposure_by_scan.get((scan_id, "restricted" if family == "jepa_restricted" else "full")) if family != "direct" else None
                adapted_hash = compute_module_state_sha256(model)
                manifest = _commit_prediction(
                    runtime=runtime, scan_id=scan_id, family=family, algorithm="source_only_tta_affine",
                    scope="MAIN", map_path=scan_dir / "probabilities.npy", probability_map=probability_map,
                    model_state_sha256=adapted_hash, threshold=float(calibration["pixel_threshold"]),
                    object_threshold=float(calibration["object_threshold"]), object_predictions=candidates,
                    known_location_map=known_map, sizing_reference=sizing_payload, downstream_seed=seed,
                    target_role="target_eval", extra_manifest={
                        "evaluation_variant": f"affine_{mode}", "tta_mode": mode,
                        "tta_identity_sha256": _hash_json(identity), "source_model_state_sha256": payload["model_state_sha256"],
                        "tta_learning_rate": float(tta_settings["learning_rate"]),
                        "tta_updates_per_scan": int(tta_settings["updates_per_scan"]),
                        "tta_batch_size": int(tta_settings["batch_size"]),
                        "tta_selection_identity_sha256": tta_settings["selection_identity_sha256"],
                        "tta_selection_score": tta_settings["selection_score"],
                        "tta_reset": "source_only_weights_and_fresh_adam_per_scan",
                        "tta_parameters_updated": [name for name, parameter in model.named_parameters() if parameter.requires_grad],
                        "model_architecture": getattr(model, "architecture", "legacy"),
                        "tta_state_path": tta_state_path.name,
                        "tta_state_meaning": "final downstream state; online predictions use the recorded evolving states, not this single final state",
                        "tta_prediction_order": "coordinate batches row-major; online batch map and fsynced journal precede same-batch update",
                        "tta_information_boundary": "scan-level; complete scan features are materialized before batches; this is not pixel-streaming",
                        "online_prediction_trace": ({
                            "journal_path": str(online_journal_path.name),
                            "journal_sha256": sha256_file(online_journal_path),
                            "stage_map_path": str(online_stage_path.name),
                            "stage_map_sha256": sha256_file(online_stage_path),
                            "batch_count": len(online_journal_path.read_text(encoding="utf-8").splitlines()),
                            "record_contract": "prediction map flushed and fsynced; journal fsynced before same-batch entropy update",
                        } if mode == "online" else None),
                        "prediction_seconds": prediction_seconds,
                        "pretraining_exposure": dict(exposure or {}),
                        "runtime_access_ledger": {"prediction_role": "target_eval", "prediction_scan_id": scan_id,
                            "target_labels_opened": False, "target_labels_used_for_fit_or_selection": False},
                    },
                )
                atomic_json(scan_dir / "prediction_commit.json", {
                    "schema_version": "4.0", "manifest_sha256": sha256_file(manifest_path),
                    "probability_map_sha256": manifest["probability_map_sha256"], "prediction_committed": True,
                })
            gt_path = gt_root / {
                "Corrosion": "corrosion/corrosion_gt_mask.npy", "Rivet_v1": "rivet_v1/rivet_v1_gt_mask.npy",
                "Rivet_v2": "rivet_v2/rivet_v2_gt_mask.npy",
            }[runtime.scan_by_id[scan_id]["metadata"]["specimen"]]
            with activity("Score TTA prediction"):
                scored = score_prediction(manifest_path, gt_path, expected_role="target_eval",
                    cad_config_path=cad_path if manifest.get("sizing_reference") else None, output_dir=scan_dir / "scores")
            show_scores(scan_id, scored["metrics"])
            rows.append({"scan_id": scan_id, "score_id": scored["score_id"], "metrics": scored["metrics"],
                         "prediction_seconds": float(manifest.get("prediction_seconds", 0.0)),
                         "evaluation_variant": f"affine_{mode}"})
    return rows


def _flatten_numbers(value: Mapping[str, Any], prefix: str = "") -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            result.update(_flatten_numbers(item, name))
        elif item is None:
            result[name] = None
        elif isinstance(item, (int, float, np.number)) and np.isfinite(float(item)):
            result[name] = float(item)
    return result


def _sizing_status_fields(metrics: Mapping[str, Any]) -> dict[str, str]:
    """Retain non-numeric sizing availability and reason in result tables."""
    fields: dict[str, str] = {}
    for name in ("sizing", "known_location_sizing"):
        record = metrics.get(name)
        if not isinstance(record, Mapping):
            continue
        for key in ("status", "reason"):
            if key in record:
                fields[f"{name}.{key}"] = str(record[key])
    return fields


def _is_reportable_comparison_metric(name: str) -> bool:
    """Exclude thresholds/counts/flags; retain performance and sizing outcomes."""
    key = name.casefold()
    if any(part in key for part in ("threshold", "count", "detected", "missed", "boolean", "is_")):
        return False
    return any(part in key for part in (
        "average_precision", ".ap", "_ap", "auc", "iou", "dice", "froc", "recall",
        "r2", "mae", "rmse", "sizing_success", "success_rate", "max_f1",
    ))


def _write_condition_tables(table: Path, rows: list[dict[str, Any]], metadata_fields: set[str]) -> int:
    """Macro scans within each condition/seed, then give each seed equal weight."""
    dimensions = ("study_id", "arm_id", "source_group_id", "family_id", "model_architecture", "algorithm", "panel", "evaluation_variant")
    groups: dict[tuple, list[float | None]] = {}
    for row in rows:
        for condition in ("sensor", "waveform", "liftoff", "specimen"):
            if row.get(condition) is None:
                continue
            for metric, value in row.items():
                if metric in metadata_fields or not _is_reportable_comparison_metric(metric):
                    continue
                key = tuple(row.get(name) for name in dimensions) + (
                    int(row.get("downstream_seed", 0)), condition, row[condition], metric)
                groups.setdefault(key, []).append(value)
    output, seed_groups = [], {}
    for key, values in groups.items():
        valid = [float(value) for value in values if value is not None and np.isfinite(value)]
        seed, condition, level, metric = key[-4:]
        record = {**dict(zip(dimensions, key[:-4])), "aggregation": "condition_scan_macro",
                  "downstream_seed": seed, "condition": condition, "condition_value": level,
                  "metric": metric, "scan_count": len(values), "valid_scan_count": len(valid),
                  "mean": float(np.mean(valid)) if valid else None,
                  "std_scan": float(np.std(valid, ddof=0)) if valid else None,
                  "oracle_target_metric": metric.casefold().endswith("max_f1")}
        output.append(record)
        seed_groups.setdefault(key[:-4] + (condition, level, metric), []).append(record)
    for key, records in seed_groups.items():
        valid = [row["mean"] for row in records if row["mean"] is not None]
        condition, level, metric = key[-3:]
        output.append({**dict(zip(dimensions, key[:-3])), "aggregation": "condition_seed_macro",
                       "condition": condition, "condition_value": level, "metric": metric,
                       "seed_count": len(records), "valid_seed_count": len(valid),
                       "mean": float(np.mean(valid)) if valid else None,
                       "std_seed": float(np.std(valid, ddof=0)) if valid else None,
                       "oracle_target_metric": metric.casefold().endswith("max_f1")})
    columns = sorted({key for row in output for key in row}) or ["condition", "condition_value", "metric", "mean"]
    for filename, subset in (("condition_metrics.csv", output),
                             ("liftoff_metrics.csv", [row for row in output if row["condition"] == "liftoff"])):
        with (table / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(subset)
    return len(output)


def _write_score_tables(output_root: Path, rows: list[dict[str, Any]]) -> dict[str, int]:
    table = output_root / "reports"
    table.mkdir(parents=True, exist_ok=True)
    flat_rows = []
    index: dict[tuple[str, str, str, str, str, int, str, str, str], dict[str, Any]] = {}
    for row in rows:
        keys = {key: row.get(key) for key in ("study_id", "arm_id", "source_group_id", "family_id", "algorithm",
                                                "downstream_seed", "scan_id", "panel", "evaluation_variant", "prediction_seconds", "score_id",
                                                "checkpoint_candidate_id", "pretraining_scope", "model_architecture",
                                                "downstream_head_policy", "source_fit_files", "target_eval_files",
                                                "sensor", "waveform", "liftoff", "specimen")}
        keys["evaluation_variant"] = keys["evaluation_variant"] or "frozen"
        flat = {**keys, **_flatten_numbers(row["metrics"]), **_sizing_status_fields(row["metrics"])}
        flat_rows.append(flat)
        identity = (keys["study_id"], keys["arm_id"], keys["source_group_id"], keys["family_id"],
                    keys["algorithm"], int(keys["downstream_seed"]), keys["scan_id"], keys["panel"],
                    keys["evaluation_variant"])
        if identity in index:
            raise ValueError(f"Duplicate PECT scan-metric identity cannot be paired: {identity}")
        index[identity] = flat
    columns = sorted({key for row in flat_rows for key in row})
    architecture_by_family = {row["family_id"]: row.get("model_architecture") for row in flat_rows}
    with (table / "scan_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat_rows)
    cost_groups: dict[tuple[str, str, str, str, str, int, str, str], list[float]] = {}
    for row in flat_rows:
        value = row.get("prediction_seconds")
        if value is None or value == "":
            continue
        seconds = float(value)
        if not np.isfinite(seconds) or seconds < 0:
            raise ValueError("PECT prediction cost must be finite and non-negative.")
        key = (row["study_id"], row["arm_id"], row["source_group_id"], row["family_id"],
               row["algorithm"], int(row["downstream_seed"]), row["panel"], row["evaluation_variant"])
        cost_groups.setdefault(key, []).append(seconds)
    cost_rows = []
    for (study, arm, source_group, family, algorithm, seed, panel, variant), values in cost_groups.items():
        cost_rows.append({"study_id": study, "arm_id": arm, "source_group_id": source_group,
                          "model_architecture": architecture_by_family.get(family),
                          "family_id": family, "algorithm": algorithm, "downstream_seed": seed,
                          "panel": panel, "evaluation_variant": variant, "scan_count": len(values),
                          "total_prediction_seconds": float(np.sum(values)),
                          "mean_prediction_seconds_per_scan": float(np.mean(values)),
                          "std_prediction_seconds_per_scan": float(np.std(values, ddof=0))})
    cost_columns = ["study_id", "arm_id", "source_group_id", "family_id", "model_architecture", "algorithm", "downstream_seed",
                    "panel", "evaluation_variant", "scan_count", "total_prediction_seconds",
                    "mean_prediction_seconds_per_scan", "std_prediction_seconds_per_scan"]
    with (table / "prediction_costs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=cost_columns)
        writer.writeheader()
        writer.writerows(cost_rows)
    delta_rows = []
    metadata_fields = {"study_id", "arm_id", "source_group_id", "family_id", "algorithm",
                       "downstream_seed", "scan_id", "panel", "evaluation_variant", "prediction_seconds", "score_id",
                       "checkpoint_candidate_id", "pretraining_scope", "model_architecture", "downstream_head_policy",
                       "source_fit_files", "target_eval_files",
                       "sensor", "waveform", "liftoff", "specimen",
                       "sizing.status", "sizing.reason", "known_location_sizing.status",
                       "known_location_sizing.reason"}
    for identity, adapted in index.items():
        study, arm, source_group, family, algorithm, seed, scan, panel, variant = identity
        if algorithm == "source_only" and variant == "frozen":
            continue
        source_identity = (study, arm, source_group, family, "source_only", seed, scan, panel, "frozen")
        source = index.get(source_identity)
        if source is None:
            raise ValueError(f"PECT paired comparison has no exact source-only twin row: {source_identity}")
        adapted_metrics = {key for key in set(adapted) - metadata_fields if _is_reportable_comparison_metric(key)}
        source_metrics = {key for key in set(source) - metadata_fields if _is_reportable_comparison_metric(key)}
        for metric in sorted(adapted_metrics | source_metrics):
            source_value, adapted_value = source.get(metric), adapted.get(metric)
            valid = source_value is not None and adapted_value is not None
            lower_better = any(part in metric.casefold() for part in ("mae", "rmse", "false_alarm", "fp_per_scan", "error"))
            delta = float(source_value - adapted_value if lower_better else adapted_value - source_value) if valid else None
            delta_rows.append({"study_id": study, "arm_id": arm, "source_group_id": source_group,
                               "model_architecture": architecture_by_family.get(family),
                               "family_id": family, "algorithm": algorithm, "downstream_seed": seed,
                               "scan_id": scan, "panel": panel, "evaluation_variant": variant, "metric": metric,
                               "twin_value": source_value, "adapted_value": adapted_value,
                               "signed_gain_positive_is_better": delta,
                               "pair_status": "FINITE" if valid else "NA",
                               "reason": ("" if valid else "BOTH_NA" if source_value is None and adapted_value is None
                                          else "BASELINE_NA" if source_value is None else "ADAPTED_NA"),
                               "oracle_target_metric": metric.casefold().endswith("max_f1")})
    delta_columns = ["study_id", "arm_id", "source_group_id", "family_id", "model_architecture", "algorithm",
                     "downstream_seed", "scan_id", "panel", "evaluation_variant", "metric", "twin_value",
                     "adapted_value", "signed_gain_positive_is_better", "pair_status", "reason", "oracle_target_metric"]
    with (table / "paired_scan_deltas.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=delta_columns)
        writer.writeheader()
        writer.writerows(delta_rows)
    for panel in ("target_adapt", "target_query"):
        panel_rows = [row for row in flat_rows if row["panel"] == panel]
        panel_columns = sorted({key for row in panel_rows for key in row})
        with (table / f"{panel}_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=panel_columns)
            writer.writeheader()
            writer.writerows(panel_rows)
    per_arm: dict[tuple[str, str, str, str, str, int, str, str, str], list[float | None]] = {}
    for row in flat_rows:
        for metric, value in row.items():
            if metric in metadata_fields or not _is_reportable_comparison_metric(metric):
                continue
            per_arm.setdefault((row["study_id"], row["arm_id"], row["source_group_id"], row["family_id"],
                                row["algorithm"], int(row["downstream_seed"]), row["panel"],
                                row["evaluation_variant"], metric), []).append(float(value) if value is not None else None)
    aggregates = []
    for (study, arm, source_group, family, algorithm, seed, panel, variant, metric), values in per_arm.items():
        valid = [value for value in values if value is not None]
        aggregates.append({"aggregation": "arm_scan_macro", "study_id": study, "arm_id": arm,
                           "source_group_id": source_group, "family_id": family, "algorithm": algorithm,
                           "downstream_seed": seed, "panel": panel, "evaluation_variant": variant,
                           "metric": metric, "scan_count": len(values), "valid_scan_count": len(valid),
                           "mean": float(np.mean(valid)) if valid else None,
                           "std_scan": float(np.std(valid, ddof=0)) if valid else None})
    a_axis_values: dict[tuple[str, str, str, int, str, str, str, str], list[float]] = {}
    for row in aggregates:
        if row["study_id"] != "AXIS":
            continue
        axis = str(row["arm_id"]).split(":", 1)[0]
        a_axis_values.setdefault((axis, row["family_id"], row["algorithm"], row["downstream_seed"], row["metric"],
                                  str(row["aggregation"]), str(row.get("panel", "")),
                                  str(row.get("evaluation_variant", "frozen"))), []).append(row["mean"])
    for (axis, family, algorithm, seed, metric, _, panel, variant), values in a_axis_values.items():
        valid = [value for value in values if value is not None]
        aggregates.append({"aggregation": "A_equal_direction_macro", "study_id": "AXIS", "axis": axis,
                           "family_id": family, "algorithm": algorithm, "downstream_seed": seed,
                           "panel": panel, "evaluation_variant": variant, "metric": metric,
                           "direction_count": len(values), "valid_direction_count": len(valid),
                           "mean": float(np.mean(valid)) if valid else None,
                           "std_direction": float(np.std(valid, ddof=0)) if valid else None})
    by_seed: dict[tuple[str, str, str, str, str, str, str, str], list[float]] = {}
    for row in aggregates:
        if row["aggregation"] != "arm_scan_macro":
            continue
        by_seed.setdefault((row["study_id"], row["arm_id"], row["source_group_id"], row["family_id"],
                            row["algorithm"], row["panel"], row["evaluation_variant"], row["metric"]), []).append(row["mean"])
    for (study, arm, source_group, family, algorithm, panel, variant, metric), values in by_seed.items():
        valid = [value for value in values if value is not None]
        aggregates.append({"aggregation": "seed_macro", "study_id": study, "arm_id": arm,
                           "source_group_id": source_group, "family_id": family, "algorithm": algorithm,
                           "panel": panel, "evaluation_variant": variant, "metric": metric, "seed_count": len(values),
                           "valid_seed_count": len(valid), "mean": float(np.mean(valid)) if valid else None,
                           "std_seed": float(np.std(valid, ddof=0)) if valid else None})
    for row in aggregates:
        row["model_architecture"] = architecture_by_family.get(row["family_id"])
    aggregate_columns = sorted({key for row in aggregates for key in row})
    with (table / "aggregate_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=aggregate_columns)
        writer.writeheader()
        writer.writerows(aggregates)
    condition_count = _write_condition_tables(table, flat_rows, metadata_fields)
    return {"scan_metric_rows": len(flat_rows), "paired_delta_rows": len(delta_rows),
            "aggregate_metric_rows": len(aggregates), "prediction_cost_rows": len(cost_rows),
            "condition_metric_rows": condition_count}


def _write_source_retention_table(output_root: Path, rows: list[dict[str, Any]]) -> int:
    path = output_root / "reports" / "source_retention.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = []
    for row in rows:
        fields = {key: row.get(key) for key in (
            "study_id", "arm_id", "source_group_id", "family_id", "algorithm", "downstream_seed",
            "scan_id", "score_id", "calibration_identity_sha256",
        )}
        flat.append({**fields, **_flatten_numbers(row.get("metrics", {}))})
    columns = sorted({key for row in flat for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        if columns:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(flat)
    return len(flat)


def _commit_and_score_readout(*, runtime: ContextRuntime, scan_id: str, family: str,
                              readout_kind: str, map_path: Path, score_map: np.ndarray,
                              model_state_sha256: str, threshold: float, seed: int,
                              provenance: Mapping[str, Any], gt_path: Path) -> dict[str, Any]:
    manifest = _commit_prediction(runtime=runtime, scan_id=scan_id, family=family,
        algorithm=readout_kind, scope="MAIN", map_path=map_path, probability_map=score_map,
        model_state_sha256=model_state_sha256, threshold=threshold, downstream_seed=seed,
        target_role="target_eval", extra_manifest={**dict(provenance), "target_labels_opened": False,
            "runtime_access_ledger": {"prediction_role": "target_eval", "target_labels_opened": False}})
    manifest_path = map_path.parent / "prediction_manifest.json"
    with activity("Score saved readout"):
        scored = score_prediction(manifest_path, gt_path, expected_role="target_eval",
                                  output_dir=map_path.parent / "scores")
    show_scores(scan_id, scored["metrics"])
    return {"manifest": manifest, "scored": scored}


def _nearest_source_normal_distance(query: np.ndarray, reference: np.ndarray,
                                    chunk_size: int = 256) -> np.ndarray:
    """Return 1-NN Euclidean distance using only source-normal reference features."""
    query = np.asarray(query, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if query.ndim != 2 or reference.ndim != 2 or query.shape[1] != reference.shape[1]:
        raise ValueError("1-NN readout expects 2D query/reference features with matching dimensions.")
    if len(reference) == 0 or chunk_size <= 0:
        raise ValueError("1-NN readout requires source-normal references and a positive chunk size.")
    distances = np.empty(len(query), dtype=np.float64)
    for start in progress(range(0, len(query), chunk_size), desc="Nearest-normal distance", unit="batch", leave=False):
        block = query[start:start + chunk_size]
        distances[start:start + len(block)] = np.min(cdist(block, reference, metric="euclidean"), axis=1)
    return distances


def _run_frozen_jepa_readouts(*, config: Any, campaign: Path, output_root: Path,
                              inventory: Mapping[str, Any], groups: list[Mapping[str, Any]],
                              arms: list[Mapping[str, Any]], frozen_models: Mapping[str, Any],
                              device: str) -> list[dict[str, Any]]:
    """Fit source-only JEPA probes, commit target score maps, then invoke the scorer."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.covariance import LedoitWolf
    from .diagnostics import _scan_samples

    gt_root = Path(config.resolve_path("gt_dir", project_root().resolve()))
    gt_names = {"Corrosion": "corrosion/corrosion_gt_mask.npy",
                "Rivet_v1": "rivet_v1/rivet_v1_gt_mask.npy",
                "Rivet_v2": "rivet_v2/rivet_v2_gt_mask.npy"}
    records: list[dict[str, Any]] = []
    group_by_id = {str(g["source_group_id"]): g for g in groups}
    for arm in progress(arms, desc="Frozen JEPA readout arms", unit="arm"):
        group = group_by_id[str(arm["source_group_id"])]
        for family in (f for f in config.data["families"] if f.startswith("jepa_")):
            cohort = "restricted" if family == "jepa_restricted" else "full"
            runtime = ContextRuntime(config, inventory, group, arm, project_root=project_root().resolve(),
                                     campaign_root=campaign, device=device, frozen_models=frozen_models)
            fit_ids = tuple(sorted(map(str, group["source_fit_files"])))
            calibration_ids = tuple(sorted(map(str, group["source_calibration_files"])))
            seed = int(config.data["downstream_seeds"][0])
            x_fit, y_fit, _ = _scan_samples(runtime, family, "source_fit", fit_ids, seed,
                                             device=device, label_purpose="source_diagnostic")
            source_normal = np.asarray(x_fit[y_fit == 0], dtype=np.float64)
            if len(source_normal) > 10000:
                rng = np.random.default_rng(seed)
                source_normal = source_normal[np.sort(rng.choice(len(source_normal), 10000, replace=False))]
            cohort_sha = str(frozen_models[cohort].checkpoint_sha256)
            fitted: dict[str, Any] = {}
            if len(np.unique(y_fit)) == 2:
                scaler = StandardScaler().fit(x_fit)
                with activity("Fit frozen JEPA LR"):
                    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500,
                                             random_state=seed).fit(scaler.transform(x_fit), y_fit)
                fitted["source_defect_classification"] = (scaler, clf)
            if len(source_normal) >= 2:
                with activity("Fit source-normal covariance"):
                    fitted["normal_only_mahalanobis"] = LedoitWolf().fit(source_normal)
                knn_reference = source_normal
                if len(knn_reference) > 1024:
                    rng = np.random.default_rng(seed)
                    knn_reference = knn_reference[np.sort(rng.choice(len(knn_reference), 1024, replace=False))]
                fitted["normal_only_1nn"] = knn_reference
            if not fitted:
                continue
            for kind, head in fitted.items():
                set_context(Model=model_label(family, kind, seed), Task="Frozen JEPA readout",
                            Transfer=transfer_label(str(arm["arm_id"])), File="")
                calibrate = []
                for scan_id in calibration_ids:
                    fmap = np.asarray(runtime._feature_map(scan_id, cohort, "source_calibration"), dtype=np.float32)
                    xx = fmap.reshape(-1, fmap.shape[-1])
                    if kind == "source_defect_classification":
                        calibrate.append(head[1].predict_proba(head[0].transform(xx))[:, 1])
                    elif kind == "normal_only_mahalanobis":
                        delta = xx.astype(np.float64) - head.location_
                        calibrate.append(np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", delta, head.precision_, delta), 0.0)))
                    else:
                        calibrate.append(_nearest_source_normal_distance(xx, head))
                threshold = float(compute_otsu_threshold(np.concatenate(calibrate)))
                head_hash = _hash_json({"kind": kind, "checkpoint_sha256": cohort_sha,
                    "fit_ids": fit_ids, "calibration_ids": calibration_ids,
                    "params": ({"coef": head[1].coef_.tolist(), "intercept": head[1].intercept_.tolist(),
                                "mean": head[0].mean_.tolist(), "scale": head[0].scale_.tolist()}
                               if kind == "source_defect_classification" else
                               {"source_normal_reference_sha256": hashlib.sha256(
                                   np.ascontiguousarray(head).view(np.uint8)).hexdigest(),
                                "source_normal_reference_count": int(len(head))}
                               if kind == "normal_only_1nn" else
                               {"location": head.location_.tolist(), "precision": head.precision_.tolist()})})
                for scan_id in progress(sorted(map(str, arm["target_eval_files"])),
                                        desc="Readout evaluation", unit="file"):
                    scan = runtime.scan_by_id[scan_id]
                    panel = ("target_adapt" if scan_id in set(map(str, arm["target_adapt_files"]))
                             else "target_query" if scan_id in set(map(str, arm["target_query_files"]))
                             else "target_eval_full")
                    fmap = np.asarray(runtime._feature_map(scan_id, cohort, "target_eval"), dtype=np.float32)
                    xx = fmap.reshape(-1, fmap.shape[-1])
                    if kind == "source_defect_classification":
                        scores = head[1].predict_proba(head[0].transform(xx))[:, 1]
                    elif kind == "normal_only_mahalanobis":
                        delta = xx.astype(np.float64) - head.location_
                        scores = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", delta, head.precision_, delta), 0.0))
                    else:
                        scores = _nearest_source_normal_distance(xx, head)
                    score_map = scores.reshape(270, 270).astype(np.float32)
                    out = output_root / "readouts" / _slug(str(arm["arm_id"])) / family / kind / _slug(scan_id)
                    result = _commit_and_score_readout(runtime=runtime, scan_id=scan_id, family=family,
                        readout_kind=kind, map_path=out / "probabilities.npy", score_map=score_map,
                        model_state_sha256=head_hash, threshold=threshold, seed=seed, gt_path=
                        gt_root / gt_names[str(scan["metadata"]["specimen"])], provenance={
                            "readout_kind": kind, "fit_role": "source_fit",
                            "source_defect_labels_used": kind == "source_defect_classification",
                            "normal_only_fit": kind.startswith("normal_only_"),
                            "source_fit_scan_ids": list(fit_ids), "source_calibration_scan_ids": list(calibration_ids),
                            "encoder_checkpoint_sha256": cohort_sha})
                    scored = result["scored"]
                    records.append({"study_id": str(arm["study_id"]), "arm_id": str(arm["arm_id"]),
                                    "source_group_id": runtime.source_group_id, "family_id": family,
                                    "readout_kind": kind, "fit_role": "source_fit", "scan_id": scan_id,
                                    "panel": panel,
                                     "downstream_seed": seed, **scan["metadata"],
                                    "score_id": scored["score_id"], "threshold": threshold,
                                    "metrics": scored["metrics"]})
            runtime.release_memory_cache()
    readout_root = output_root / "readouts"
    readout_root.mkdir(parents=True, exist_ok=True)
    flat = [{key: row.get(key) for key in ("study_id", "arm_id", "source_group_id", "family_id",
            "readout_kind", "fit_role", "scan_id", "panel", "score_id", "threshold", "downstream_seed",
            "sensor", "waveform", "liftoff", "specimen")} | _flatten_numbers(row["metrics"])
            for row in records]
    columns = sorted({key for row in flat for key in row})
    with (readout_root / "scan_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flat)
    for panel in ("target_adapt", "target_query"):
        panel_rows = [row for row in flat if row["panel"] == panel]
        panel_columns = sorted({key for row in panel_rows for key in row})
        with (readout_root / f"{panel}_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=panel_columns)
            writer.writeheader()
            writer.writerows(panel_rows)
    condition_rows = [{**row, "algorithm": row["readout_kind"], "evaluation_variant": "frozen"} for row in flat]
    _write_condition_tables(readout_root, condition_rows, set())
    atomic_json(readout_root / "report.json", {"schema_version": "1.0", "target_labels_used_for_fit_or_selection": False,
                                               "scored_predictions": len(records), "records": records})
    return records


def run_main_evaluation(
    config: Any, campaign_root: str | Path, inventory: Mapping[str, Any], roles: Mapping[str, Any],
    preflight_receipt: Mapping[str, Any], training_receipt: Mapping[str, Any], *, resume: bool = False,
) -> Dict[str, Any]:
    """Complete the configured locked prediction/scoring matrix and bundles."""
    if (training_receipt.get("status") != "TRAINING_COMPLETE"
            or not isinstance(training_receipt.get("completed_training_phases"), int)
            or training_receipt.get("completed_training_phases") != training_receipt.get("expected_training_phases")):
        raise ValueError("PECT main evaluation requires all configured source/DA phases to be committed.")
    if preflight_receipt.get("status") != "PASS" or preflight_receipt.get("requested_config_fingerprint") != config.fingerprint():
        raise ValueError("PECT main evaluation requires the matching successful source/pin/exposure preflight.")
    campaign = Path(campaign_root).resolve()
    evaluation_root = campaign / "main"
    project = project_root().resolve()
    device = str(config.data["training"]["device"])
    output_root = evaluation_root
    output_root.mkdir(parents=True, exist_ok=True)
    diagnostics_receipt = run_source_diagnostics(
        config, campaign, inventory, roles, preflight_receipt, training_receipt, resume=resume,
    )
    exposure_record = json.loads((campaign / "pretraining_exposure.json").read_text(encoding="utf-8"))
    exposure_by_scan = {
        (str(row["scan_id"]), str(row["cohort"])): row for row in exposure_record.get("by_scan", [])
    }
    required_cohorts = sorted({"restricted" if family == "jepa_restricted" else "full"
                               for family in config.data["families"] if family != "direct"})
    frozen_models = {
        cohort: load_pinned_frozen_jepa(config, cohort, project_root=project,
                                        campaign_root=campaign, device=device)
        for cohort in progress(required_cohorts, desc="Load JEPA checkpoints", unit="checkpoint", leave=False)
    }
    sizing_refs, sizing_encoders = _fit_main_sizing_references(
        config=config, campaign=campaign, evaluation_root=evaluation_root, inventory=inventory,
        source_groups=list(roles["source_groups"]), frozen_models=frozen_models, device=device,
    )
    arms = list(roles["arms"])
    groups = list(roles["source_groups"])
    group_by_id = {str(group["source_group_id"]): group for group in groups}
    prediction_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    base_cells = len(roles["arms"]) * len(config.data["families"]) * len(config.data["algorithms"]) * len(config.data["downstream_seeds"])
    tta_cells = (len(roles["arms"]) * len(config.data["downstream_seeds"])
                 * len(config.data["families"]) * len(config.data["tta"]["modes"])
                 if config.data["tta"]["enabled"] else 0)
    expected_cells = base_cells + tta_cells
    scan_count = sum(len(arm["target_eval_files"]) for arm in roles["arms"])
    expected_scan_total = scan_count * (
        len(config.data["families"]) * len(config.data["algorithms"]) * len(config.data["downstream_seeds"])
        + (len(config.data["families"]) * len(config.data["downstream_seeds"])
           * len(config.data["tta"]["modes"])
           if config.data["tta"]["enabled"] else 0)
    )
    seen_calibration_identities: set[str] = set()
    completed_cells = 0
    set_work_progress(0, expected_cells, "UDA / TTA cells")
    started = time.monotonic()
    for arm_row in progress(arms, desc="Evaluate arms", unit="arm"):
        group, arm = resolve_arm_context(arms, groups, str(arm_row["arm_id"]))
        arm_id, group_id = str(arm["arm_id"]), str(group["source_group_id"])
        runtime = ContextRuntime(config, inventory, group, arm, project_root=project,
                                   campaign_root=campaign, device=device, frozen_models=frozen_models)
        for family in config.data["families"]:
            for seed_value in config.data["downstream_seeds"]:
                seed = int(seed_value)
                reference_key = _sizing_key(group_id, family, seed if family == "direct" else None)
                sizing = sizing_refs[reference_key]
                sizing_encoder = sizing_encoders[reference_key]
                if family == "direct":
                    source_encoder_path = _state_path(campaign, _source_job_key(group_id, family, seed))
                    source_encoder_payload = torch.load(source_encoder_path, map_location="cpu", weights_only=False)
                    source_encoder_model = model_from_payload(family, "source_only", source_encoder_payload)
                    sizing_encoder = {**sizing_encoder, "model": source_encoder_model.to(device).eval()}
                else:
                    sizing_encoder = {**sizing_encoder, "model": frozen_models["restricted" if family == "jepa_restricted" else "full"]}
                for algorithm in config.data["algorithms"]:
                    set_context(Model=model_label(family, algorithm, seed), Transfer=transfer_label(arm_id),
                                Task="Calibration and evaluation", File="", Source="",
                                JEPA="" if family == "direct" else str(config.data["pretrained_models"]["restricted" if family == "jepa_restricted" else "full"]["candidate_id"]).split("_")[0] + " (frozen)")
                    source_only = algorithm == "source_only"
                    job_key = _source_job_key(group_id, family, seed) if source_only else _da_job_key(arm_id, family, seed, algorithm)
                    state_path, state_receipt, payload, model = _load_committed_state(campaign, job_key, family, algorithm)
                    if not source_only:
                        twin_path = _state_path(campaign, _source_job_key(group_id, family, seed))
                        twin_payload = torch.load(twin_path, map_location="cpu", weights_only=False)
                        if (state_receipt.get("source_only_twin_state_sha256") != twin_payload.get("model_state_sha256")
                                or payload.get("training_identity", {}).get("source_only_twin_state_sha256") != twin_payload.get("model_state_sha256")):
                            raise ValueError(f"PECT DA state is not paired to the exact committed source-only twin: {state_path}")
                    if source_only:
                        model_record = {"scope": "MAIN", "family_id": family, "algorithm": algorithm,
                                        "source_group_id": group_id, "downstream_seed": seed}
                    else:
                        model_record = {"scope": "MAIN", "family_id": family, "algorithm": algorithm,
                                        "source_group_id": group_id, "arm_id": arm_id, "downstream_seed": seed,
                                        "source_only_twin_state_sha256": state_receipt.get("source_only_twin_state_sha256")}
                    identity = {
                        **model_record, "config_fingerprint": config.fingerprint(),
                        "source_identity": training_receipt["source_identity"],
                        "training_identity_sha256": payload["training_identity_sha256"],
                        "model_state_sha256": payload["model_state_sha256"],
                        **runtime.role_fingerprints(),
                        "source_reference_id": runtime.reference["identity"],
                    }
                    if source_only:
                        # A source-only state is shared by every target arm in its source group.
                        identity.update({
                            "role_fingerprint": str(group["source_role_fingerprint"]),
                            "target_raw_fingerprint": "NO_TARGET_ROLE",
                        })
                        calibration_runtime = ContextRuntime(
                            config, inventory, group, None, project_root=project,
                            campaign_root=campaign, device=device, frozen_models=frozen_models,
                        )
                    else:
                        calibration_runtime = runtime
                    calibration, retention = _thresholds_for_state(
                        config=config, campaign=campaign, output_root=output_root, runtime=calibration_runtime,
                        family=family, algorithm=algorithm, seed=seed, model=model, payload=payload,
                        sizing=sizing, sizing_encoder=sizing_encoder, exposure_by_scan=exposure_by_scan,
                        identity=identity, resume=resume,
                    )
                    tta_settings = None
                    if config.data["tta"]["enabled"] and source_only:
                        tta_settings = _select_tta_hyperparameters(
                            config=config, output_root=output_root, runtime=calibration_runtime,
                            family=family, seed=seed, model=model, payload=payload,
                            calibration=calibration, resume=resume,
                        )
                    if source_only:
                        calibration_runtime.release_memory_cache()
                        del calibration_runtime
                    if calibration["identity_sha256"] not in seen_calibration_identities:
                        calibration_rows.extend({"study_id": arm["study_id"],
                                                 "arm_id": "SOURCE_GROUP_SHARED" if source_only else arm_id,
                                                 "source_group_id": group_id, "family_id": family,
                                                 "algorithm": algorithm, "downstream_seed": seed, **record}
                                                for record in retention)
                        seen_calibration_identities.add(calibration["identity_sha256"])
                    encoder = sizing_encoders[reference_key]
                    bundle_dir = _bundle_path(evaluation_root, arm_id, group_id, family, algorithm, seed)
                    provenance = {
                        **identity,
                        "training_identity_sha256": payload["training_identity_sha256"],
                        "training_state_path": str(state_path),
                        "training_receipt_sha256": sha256_file(state_path.parent / "receipt.json"),
                        "source_only_twin_state_sha256": state_receipt.get("source_only_twin_state_sha256")
                        if not source_only else payload["model_state_sha256"],
                        "source_only_twin_job_key": _source_job_key(group_id, family, seed),
                        "pin_lock_fingerprint": preflight_receipt.get("pin_lock_fingerprint"),
                    }
                    _create_or_verify_bundle(
                        bundle_dir=bundle_dir, model=model, payload=payload, family=family, algorithm=algorithm,
                        source_reference=runtime.reference,
                        calibration={key: calibration[key] for key in (
                            "identity_sha256", "pixel_threshold", "object_threshold", "source_calibration_scan_ids",
                            "pixel_threshold_recipe", "object_threshold_recipe")},
                        provenance=provenance, sizing=sizing, encoder=encoder,
                    )
                    model.eval()
                    model.to(device)
                    cell_rows = _predict_cell(
                        config=config, campaign=campaign, output_root=output_root, runtime=runtime,
                        arm=arm, family=family, algorithm=algorithm, seed=seed, model=model,
                        payload=payload, training_receipt=training_receipt, sizing=sizing,
                        sizing_encoder_record=sizing_encoder, calibration=calibration, bundle_dir=bundle_dir,
                        exposure_by_scan=exposure_by_scan, resume=resume,
                    )
                    for row in cell_rows:
                        scan_id = str(row["scan_id"])
                        panel = ("target_adapt" if scan_id in set(map(str, arm["target_adapt_files"]))
                                 else "target_query" if scan_id in set(map(str, arm["target_query_files"]))
                                 else "target_eval_full")
                        prediction_rows.append({
                            "study_id": str(arm["study_id"]), "arm_id": arm_id,
                            "source_group_id": group_id, "family_id": family, "algorithm": algorithm,
                            "downstream_seed": seed, "scan_id": scan_id,
                            "panel": panel, "prediction_seconds": row.get("prediction_seconds", 0.0),
                            "score_id": row["score_id"], "metrics": row["metrics"],
                            **_checkpoint_metadata(config, family),
                            **runtime.scan_by_id[scan_id]["metadata"],
                            "downstream_head_policy": "newly_trained_per_checkpoint_and_source_fit",
                            "source_fit_files": json.dumps(sorted(map(str, arm["source_fit_files"])), separators=(",", ":")),
                            "target_eval_files": json.dumps(sorted(map(str, arm["target_eval_files"])), separators=(",", ":")),
                        })
                    if config.data["tta"]["enabled"] and source_only:
                        tta_rows = _predict_tta_cell(
                            config=config, output_root=output_root, runtime=runtime, arm=arm,
                            family=family, seed=seed, model=model, payload=payload, sizing=sizing,
                            sizing_encoder_record=sizing_encoder, calibration=calibration,
                            tta_settings=tta_settings,
                            exposure_by_scan=exposure_by_scan,
                            resume=resume,
                        )
                        for row in tta_rows:
                            scan_id = str(row["scan_id"])
                            panel = ("target_adapt" if scan_id in set(map(str, arm["target_adapt_files"]))
                                     else "target_query" if scan_id in set(map(str, arm["target_query_files"]))
                                     else "target_eval_full")
                            prediction_rows.append({
                                "study_id": str(arm["study_id"]), "arm_id": arm_id,
                                "source_group_id": group_id, "family_id": family,
                                "algorithm": "source_only", "evaluation_variant": row["evaluation_variant"],
                                "downstream_seed": seed, "scan_id": scan_id, "panel": panel,
                                "prediction_seconds": row.get("prediction_seconds", 0.0),
                                "score_id": row["score_id"], "metrics": row["metrics"],
                                **_checkpoint_metadata(config, family),
                                **runtime.scan_by_id[scan_id]["metadata"],
                                "downstream_head_policy": "newly_trained_per_checkpoint_and_source_fit",
                                "source_fit_files": json.dumps(sorted(map(str, arm["source_fit_files"])), separators=(",", ":")),
                                "target_eval_files": json.dumps(sorted(map(str, arm["target_eval_files"])), separators=(",", ":")),
                            })
                        completed_cells += len(config.data["tta"]["modes"])
                    completed_cells += 1
                    set_work_progress(completed_cells, expected_cells, "UDA / TTA cells")
                    progress_path = evaluation_root / "main_progress.json"
                    atomic_json(progress_path, {
                        "schema_version": "4.0", "scope": "MAIN", "status": "RUNNING",
                        "pid": os.getpid(), "alive": True, "stage": "cell_committed",
                        "completed_prediction_cells": completed_cells, "expected_prediction_cells": expected_cells,
                        "completed_scan_predictions": len(prediction_rows),
                        "expected_scan_predictions": expected_scan_total, "last_cell": f"{arm_id}/{family}/{algorithm}/seed{seed}",
                        "heartbeat_unix": time.time(),
                    })
                    model.cpu()
                    del model
                    runtime.release_memory_cache()
                if family == "direct":
                    source_encoder_model.cpu()
                    del source_encoder_model
        runtime.release_memory_cache()
        del runtime
    expected_prediction_cells = expected_cells
    if completed_cells != expected_prediction_cells:
        raise AssertionError(f"PECT prediction cell count={completed_cells}; expected {expected_prediction_cells}.")
    expected_scan_count = expected_scan_total
    if len(prediction_rows) != expected_scan_count:
        raise AssertionError(f"PECT scan prediction count={len(prediction_rows)}; expected {expected_scan_count}.")
    tta_selection_receipt_count = len(list((output_root / "tta_selection").rglob("selection.json"))) if config.data["tta"]["enabled"] else 0
    expected_tta_selection_receipts = (len(groups) * len(config.data["families"])
                                       * len(config.data["downstream_seeds"]) if config.data["tta"]["enabled"] else 0)
    if tta_selection_receipt_count != expected_tta_selection_receipts:
        raise AssertionError(
            f"PECT TTA source-selection receipt count={tta_selection_receipt_count}; "
            f"expected {expected_tta_selection_receipts}."
        )
    with activity("Aggregate result tables"):
        table_counts = _write_score_tables(output_root, prediction_rows)
    readout_rows = _run_frozen_jepa_readouts(
        config=config, campaign=campaign, output_root=output_root, inventory=inventory,
        groups=groups, arms=arms, frozen_models=frozen_models, device=device,
    )
    table_counts["frozen_jepa_readout_rows"] = len(readout_rows)
    table_counts["source_retention_rows"] = _write_source_retention_table(output_root, calibration_rows)
    report = {
        "schema_version": "4.0", "scope": "MAIN", "status": "COMPLETE",
        "collection_status": "TECHNICAL_COMPLETE_REVIEW_REQUIRED",
        "scientific_review_state": "REVIEW_REQUIRED",
        "requested_config_fingerprint": config.fingerprint(),
        "source_identity": training_receipt["source_identity"],
        "pin_lock_fingerprint": preflight_receipt.get("pin_lock_fingerprint"),
        "training_final_states": (int(training_receipt.get("source_only_final_states", 0))
                                  + int(training_receipt.get("da_final_states", 0))),
        "expected_final_states": (int(training_receipt.get("source_only_final_states", 0))
                                  + int(training_receipt.get("da_final_states", 0))),
        "prediction_cells": completed_cells, "expected_prediction_cells": expected_prediction_cells,
        "scan_predictions": len(prediction_rows), "expected_scan_predictions": expected_scan_count,
        "fixed_sizing_references": len(sizing_refs), "expected_fixed_sizing_references": len(sizing_refs),
        "source_diagnostic_reference_spaces": diagnostics_receipt["fixed_reference_space_count"],
        "expected_source_diagnostic_reference_spaces": diagnostics_receipt["expected_fixed_reference_space_count"],
        "geometry_control_source_groups": diagnostics_receipt["geometry_control_group_count"],
        "calibration_state_count": len({row["calibration_identity_sha256"] for row in calibration_rows}),
        "source_retention_scan_scores": len(calibration_rows),
        "paired_comparison_rows": table_counts["paired_delta_rows"],
        "source_calibration_receipt_count": len(list((output_root / "calibration").rglob("calibration.json"))),
        "bundle_count": len(list((output_root / "bundles").rglob("manifest.json"))),
        "prediction_manifest_count": len(list((output_root / "predictions").rglob("prediction_manifest.json"))),
        "tta_enabled": bool(config.data["tta"]["enabled"]),
        "tta_hyperparameter_selection_receipt_count": tta_selection_receipt_count,
        "expected_tta_hyperparameter_selection_receipt_count": expected_tta_selection_receipts,
        "tta_selection_metric": "mean source_selection pixel PR-AUC",
        "tta_parameters_selected_before_target_evaluation": True,
        "source_diagnostics_receipt": diagnostics_receipt,
        "frozen_jepa_readout_rows": len(readout_rows),
        "frozen_jepa_readout_report": str(output_root / "readouts" / "report.json"),
        "optimizer_updates": training_receipt.get("completed_optimizer_updates"),
        "target_labels_used_for_fit_or_selection": False,
        "main_campaign_executed": True,
        "elapsed_seconds": time.monotonic() - started,
        "tables": table_counts,
        "report_path": str(output_root / "report.json"),
    }
    atomic_json(output_root / "report.json", report)
    atomic_json(output_root / "main_progress.json", {
        "schema_version": "4.0", "scope": "MAIN", "status": "COMPLETE",
        "pid": os.getpid(), "alive": False, "stage": "complete",
        "completed_prediction_cells": completed_cells, "expected_prediction_cells": expected_prediction_cells,
        "completed_scan_predictions": len(prediction_rows), "expected_scan_predictions": expected_scan_count,
        "heartbeat_unix": time.time(), "detail": "main prediction and scoring matrix committed",
    })
    return report


__all__ = ["run_main_evaluation"]
