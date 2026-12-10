"""Pure V4 artifact scoring; imports no model, optimizer, or training code."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Mapping

import numpy as np

try:
    from .metrics import (
        GroundTruthObject, ObjectCandidate, PureEvaluator,
        compute_confidence_ranked_object_ap, compute_froc_curve,
    )
    from ..pipeline.sizing import corrosion_objects_from_config, score_object_sizing
except ImportError:
    from evaluation.metrics import (
        GroundTruthObject, ObjectCandidate, PureEvaluator,
        compute_confidence_ranked_object_ap, compute_froc_curve,
    )
    from pipeline.sizing import corrosion_objects_from_config, score_object_sizing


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
            json.dump(dict(value), stream, indent=2, sort_keys=True, ensure_ascii=False, default=str)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def score_prediction(
    prediction_manifest: str | Path,
    ground_truth_path: str | Path,
    *,
    expected_role: str,
    allow_smoke: bool = False,
    cad_config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Score a committed, complete scan prediction after the prediction lock."""
    manifest_path = Path(prediction_manifest).resolve()
    gt_path = Path(ground_truth_path).resolve()
    if expected_role not in {"target_query", "target_eval", "source_calibration", "source_selection"}:
        raise ValueError("PECT scoring accepts only committed source_selection/source_calibration/target artifacts.")
    if not manifest_path.is_file() or not gt_path.is_file():
        raise FileNotFoundError("Committed V4 prediction and explicit ground-truth files are required.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    commit_path = manifest_path.parent / "prediction_commit.json"
    if not commit_path.is_file():
        raise ValueError("PECT prediction has no final commit marker.")
    commit = json.loads(commit_path.read_text(encoding="utf-8"))
    if (commit.get("schema_version") != "4.0" or commit.get("prediction_committed") is not True
            or commit.get("manifest_sha256") != _sha256_file(manifest_path)):
        raise ValueError("PECT prediction manifest was modified after its commit marker.")
    if manifest.get("schema_version") != "4.0" or manifest.get("prediction_committed") is not True:
        raise ValueError("PECT scorer requires a committed schema 4.0 prediction manifest.")
    if manifest.get("target_role") != expected_role or manifest.get("model_locked") is not True:
        raise PermissionError("Prediction role/lock does not authorize this V4 scoring request.")
    if expected_role in {"source_selection", "source_calibration"} and manifest.get("scope") != "MAIN":
        raise PermissionError("Source-role scoring requires committed MAIN source predictions.")
    if manifest.get("scope") == "SMOKE":
        subset = manifest.get("expected_subset_manifest")
        if not allow_smoke or not isinstance(subset, Mapping):
            raise PermissionError("The production scorer rejects smoke artifacts unless the explicit smoke subset is enabled.")
        if subset.get("kind") != "smoke_explicit_target_subset" or subset.get("scan_ids") != [manifest.get("scan_id")]:
            raise ValueError("Malformed V4 smoke expected-subset manifest.")
    elif manifest.get("scope") not in {"MAIN", "STANDALONE"}:
        raise ValueError(f"Unsupported V4 prediction scope for scoring: {manifest.get('scope')!r}.")
    if manifest.get("scope") == "STANDALONE" and expected_role != "target_eval":
        raise PermissionError("Standalone V4 bundles can only be scored as target_eval predictions.")
    if manifest.get("target_labels_opened") is not False or manifest.get("target_labels_scored") is not False:
        raise ValueError("Prediction manifest must certify that target labels were not opened before commit.")
    expected_pixels = int(manifest.get("expected_pixels", -1))
    if expected_pixels != 270 * 270 or manifest.get("prediction_pixels") != expected_pixels:
        raise ValueError("PECT main scorer rejects partial/smoke-subset or zero-filled predictions.")
    rel = Path(str(manifest.get("probability_map_path", "")))
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("PECT prediction map path must be local to its manifest directory.")
    map_path = (manifest_path.parent / rel).resolve()
    if map_path.parent != manifest_path.parent or not map_path.is_file():
        raise ValueError("PECT prediction map is missing or escapes its artifact directory.")
    map_sha = _sha256_file(map_path)
    if map_sha != manifest.get("probability_map_sha256"):
        raise ValueError("PECT probability-map content hash mismatch.")
    if commit.get("probability_map_sha256") != map_sha:
        raise ValueError("PECT prediction commit marker does not bind the probability-map bytes.")
    score_map = np.load(map_path, mmap_mode="r", allow_pickle=False)
    gt_mask = np.load(gt_path, mmap_mode="r", allow_pickle=False)
    if score_map.shape != (270, 270) or gt_mask.shape != (270, 270):
        raise ValueError("PECT scorer requires full 270x270 score and annotation maps.")
    if score_map.dtype != np.float32 or not np.isfinite(score_map).all() or not np.isfinite(gt_mask).all():
        raise ValueError("PECT score and annotation arrays must be finite; scores must be float32.")
    threshold = manifest.get("decision_threshold")
    if threshold is None or not np.isfinite(float(threshold)):
        raise ValueError("PECT scorer requires a persisted source-calibrated threshold; target Otsu is forbidden.")

    metrics = PureEvaluator.evaluate_scan(
        np.asarray(score_map), np.asarray(gt_mask), threshold=float(threshold), scan_id=str(manifest["scan_id"]),
    )
    object_rel = manifest.get("objects_path")
    sizing_ref = manifest.get("sizing_reference")
    if object_rel is not None or sizing_ref is not None:
        if not isinstance(object_rel, str):
            raise ValueError("PECT object predictions require a committed local candidate artifact.")
        has_sizing = isinstance(sizing_ref, Mapping)
        object_path = Path(object_rel)
        if object_path.is_absolute() or ".." in object_path.parts:
            raise ValueError("PECT object prediction path must be local to the prediction manifest.")
        object_path = (manifest_path.parent / object_path).resolve()
        if object_path.parent != manifest_path.parent or not object_path.is_file():
            raise ValueError("PECT committed object prediction artifact is missing or unsafe.")
        object_sha = _sha256_file(object_path)
        if object_sha != manifest.get("objects_sha256"):
            raise ValueError("PECT committed object prediction hash mismatch.")
        object_record = json.loads(object_path.read_text(encoding="utf-8"))
        candidates_raw = object_record.get("candidates")
        if not isinstance(candidates_raw, list):
            raise ValueError("PECT object prediction artifact must contain a candidate list.")
        candidates = [dict(row) for row in candidates_raw]
        for row in candidates:
            for key in ("x", "y", "score", "raw_diameter_mm", "diameter_mm"):
                if key in {"raw_diameter_mm", "diameter_mm"} and not has_sizing:
                    continue
                if key not in row or row[key] is None or not np.isfinite(float(row[key])):
                    raise ValueError(f"PECT object candidate lacks finite {key}.")
        object_threshold = float(manifest["object_threshold"])
        objects = [ObjectCandidate(x=float(row["x"]), y=float(row["y"]), score=float(row["score"]),
                                   scan_id=str(manifest["scan_id"])) for row in candidates]
        if has_sizing and cad_config_path is not None:
            cad_path = Path(cad_config_path).resolve()
        else:
            cad_path = None
        if has_sizing and (cad_path is None or not cad_path.is_file()):
            raise FileNotFoundError("PECT corrosion sizing requires the explicit post-commit CAD config path.")
        if cad_path is not None:
            cad_config = json.loads(cad_path.read_text(encoding="utf-8"))
            cad_objects = corrosion_objects_from_config(cad_config)
            gt_objects = [GroundTruthObject(id=obj.physical_object_id, x=obj.x, y=obj.y,
                                            diameter_mm=obj.diameter_mm, radius_px=2.0,
                                            scan_id=str(manifest["scan_id"])) for obj in cad_objects]
        else:
            from .metrics import extract_objects_from_mask
            gt_objects = extract_objects_from_mask(np.asarray(gt_mask), min_area_px=1, scan_id=str(manifest["scan_id"]))
            cad_objects = ()
        metrics["object_ap"] = compute_confidence_ranked_object_ap(
            {str(manifest["scan_id"]): objects}, {str(manifest["scan_id"]): gt_objects},
            tolerance_distance=15.0,
        )
        froc = compute_froc_curve(
            {str(manifest["scan_id"]): objects}, {str(manifest["scan_id"]): gt_objects},
            milestones=(0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
            tolerance_distance=15.0, n_thresholds=100,
        )
        metrics["object_froc"] = {
            **froc.to_dict(),
            "threshold_grid_convention": "at_most_100_unique_candidate_score_percentiles_0_to_100",
        }
        if has_sizing:
            metrics["sizing"] = score_object_sizing(
                cad_objects, candidates, operating_threshold=object_threshold,
                source_median_mm=float(sizing_ref["source_median_mm"]),
            )
        else:
            metrics["sizing"] = {"status": "NA", "reason": "NON_CORROSION_OR_NO_FIXED_SIZING_REFERENCE"}
        known_rel = manifest.get("known_location_diameter_map_path")
        known_sha = manifest.get("known_location_diameter_map_sha256")
        if known_rel is not None:
            if not cad_objects:
                raise ValueError("PECT known-location sizing map requires Corrosion CAD objects.")
            known_path = Path(str(known_rel))
            if known_path.is_absolute() or ".." in known_path.parts:
                raise ValueError("PECT known-location sizing path must be local to the prediction manifest.")
            known_path = (manifest_path.parent / known_path).resolve()
            if known_path.parent != manifest_path.parent or not known_path.is_file() or _sha256_file(known_path) != known_sha:
                raise ValueError("PECT known-location sizing artifact is missing or corrupt.")
            known = np.load(known_path, mmap_mode="r", allow_pickle=False)
            if known.shape != (2, 270, 270) or known.dtype != np.float32 or not np.isfinite(known).all():
                raise ValueError("PECT known-location sizing map must be finite float32 [2,270,270].")
            raw_known = [float(known[0, int(round(obj.y)), int(round(obj.x))]) for obj in cad_objects]
            clip_known = [float(known[1, int(round(obj.y)), int(round(obj.x))]) for obj in cad_objects]
            raw_errors = np.abs(np.asarray(raw_known) - np.asarray([obj.diameter_mm for obj in cad_objects]))
            clip_errors = np.abs(np.asarray(clip_known) - np.asarray([obj.diameter_mm for obj in cad_objects]))
            metrics["known_location_sizing"] = {
                "raw_mae_mm": float(raw_errors.mean()), "raw_rmse_mm": float(np.sqrt(np.mean(raw_errors**2))),
                "clipped_mae_mm": float(clip_errors.mean()), "clipped_rmse_mm": float(np.sqrt(np.mean(clip_errors**2))),
                "valid_count": len(cad_objects), "target_cad_opened_after_prediction_commit": True,
            }
    result_dir = Path(output_dir).resolve() if output_dir else manifest_path.parent / "scores"
    result_dir.mkdir(parents=True, exist_ok=True)
    manifest_sha = _sha256_file(manifest_path)
    receipt = {
        "schema_version": "4.0",
        "score_id": hashlib.sha256(f"{manifest_sha}|{map_sha}|{_sha256_file(gt_path)}".encode()).hexdigest(),
        "prediction_manifest_sha256": manifest_sha,
        "probability_map_sha256": map_sha,
        "ground_truth_sha256": _sha256_file(gt_path),
        "scan_id": manifest["scan_id"],
        "target_role": expected_role,
        "annotation_role": expected_role,
        "target_labels_opened_by_predictor": False,
        "target_labels_opened_by_scorer": expected_role in {"target_query", "target_eval"},
        "source_labels_opened_by_scorer": expected_role in {"source_selection", "source_calibration"},
        "model_loaded": False,
        "optimizer_loaded": False,
        "metrics": metrics,
    }
    _atomic_json(result_dir / f"{receipt['score_id'][:16]}_score.json", receipt)
    return receipt


__all__ = ["score_prediction"]
